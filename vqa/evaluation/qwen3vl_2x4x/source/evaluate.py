import argparse
from collections import Counter, defaultdict
import fcntl
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback


def save_json(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


def pick_gpu():
    text = subprocess.check_output(['nvidia-smi', '--query-gpu=index,name,memory.total,memory.free,utilization.gpu', '--format=csv,noheader,nounits'], text=True)
    rows = []
    for line in text.splitlines():
        index, name, total, free, util = [s.strip() for s in line.split(',')]
        rows.append({'index': int(index), 'name': name, 'total_mib': int(total), 'free_mib': int(free), 'utilization': int(util)})
    eligible = [r for r in rows if r['free_mib'] > 34000 and r['utilization'] < 15]
    return max(eligible, key=lambda r: r['free_mib']) if eligible else None


def build_prompt(row):
    letters = [k for k, v in row['options'].items() if v]
    return ('请结合图片内容回答下面的单选题。\n'
            + '你必须只输出一个大写字母：' + '、'.join(letters) + '，不要输出其它内容。\n'
            + '问题：' + row['question'] + '\n选项：\n'
            + '\n'.join(k + '. ' + row['options'][k] for k in letters))


def aggregate(results):
    summary = {}
    for factor in (2, 4):
        rows = [r for r in results.values() if r['factor'] == factor]
        tasks = {}
        for task in sorted({r['task_type'] for r in rows}):
            group = [r for r in rows if r['task_type'] == task]
            correct = sum(r['correct'] for r in group)
            tasks[task] = {'count': len(group), 'correct': correct, 'accuracy': correct / len(group)}
        correct = sum(r['correct'] for r in rows)
        summary[str(factor)] = {'count': len(rows), 'total': 1563, 'correct': correct,
                                'accuracy': correct / len(rows) if rows else None,
                                'mean_inference_sec': sum(r['inference_sec'] for r in rows) / len(rows) if rows else None,
                                'mean_wall_sec': sum(r['wall_sec'] for r in rows) / len(rows) if rows else None,
                                'by_task': tasks}
    pairs = [(results[(2, rid)], results[(4, rid)]) for f, rid in results if f == 2 and (4, rid) in results]
    summary['paired'] = {'count': len(pairs), 'both_correct': sum(a['correct'] and b['correct'] for a, b in pairs),
                         'only_2x_correct': sum(a['correct'] and not b['correct'] for a, b in pairs),
                         'only_4x_correct': sum(not a['correct'] and b['correct'] for a, b in pairs),
                         'both_wrong': sum(not a['correct'] and not b['correct'] for a, b in pairs)}
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--model', required=True)
    args = ap.parse_args()
    out = Path(args.out)
    lock = (out / 'evaluation.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    status = {'status': 'waiting_for_gpu', 'pid': os.getpid(), 'completed': 0, 'total': 3126}
    save_json(out / 'evaluation_status.json', status)
    gpu = pick_gpu()
    while gpu is None:
        time.sleep(20)
        gpu = pick_gpu()
    os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu['index'])
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
    import warnings
    warnings.filterwarnings('ignore', message='.*pynvml.*')
    import torch
    import transformers
    from PIL import Image
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    torch.set_num_threads(4)
    torch.manual_seed(42)
    torch.cuda.set_per_process_memory_fraction((gpu['free_mib'] - 2000) / gpu['total_mib'])
    status.update(status='loading_model', gpu=gpu)
    save_json(out / 'evaluation_status.json', status)
    started = time.perf_counter()
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    assert processor.image_processor.size == {'longest_edge': 16777216, 'shortest_edge': 65536}
    model = Qwen3VLForConditionalGeneration.from_pretrained(args.model, dtype=torch.bfloat16,
        attn_implementation='sdpa', device_map={'': 0}, local_files_only=True).eval()
    model.config.use_cache = False
    load_time = time.perf_counter() - started
    # Match the original evaluator: sum probabilities of all tokens decoding to A/B/C/D after stripping whitespace.
    choice_ids = {letter: [] for letter in 'ABCD'}
    for token_id in range(len(processor.tokenizer)):
        decoded = processor.tokenizer.decode([token_id]).strip()
        if decoded in choice_ids:
            choice_ids[decoded].append(token_id)
    assert all(choice_ids.values())
    save_json(out / 'run_config.json', {'model': args.model, 'gpu': gpu, 'dtype': 'bfloat16', 'attention': 'sdpa',
        'torch': torch.__version__, 'transformers': transformers.__version__, 'pixel_cap': processor.image_processor.size,
        'model_load_sec': load_time, 'use_cache': False, 'logits_to_keep': 1,
        'selection': 'Original evaluator next-token letter mass, whitespace variants summed, argmax A-D.',
        'prompt_policy': 'Original Chinese multiple-choice prompt, question text/coordinates scaled to externally resized image.',
        'choice_token_ids': choice_ids,
        'source_hashes': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (out / 'source').glob('*.py')}})
    results = {}
    for factor in (2, 4):
        path = out / ('predictions_scale_' + str(factor) + '.jsonl')
        if path.is_file():
            for line in path.read_text().splitlines():
                r = json.loads(line)
                results[(factor, r['id'])] = r
    datasets = {}
    for factor in (2, 4):
        datasets[factor] = {r['id']: r for r in map(json.loads, (out / ('questions_scale_' + str(factor) + '.jsonl')).read_text().splitlines())}
    smoke_ids = [1, 1266, 707, 924, 251, 451, 607, 773]
    smoke = [(f, rid) for rid in smoke_ids for f in (4, 2)]
    jobs = smoke + [(f, rid) for rid in sorted(datasets[2]) for f in (4, 2) if (f, rid) not in smoke]
    handles = {f: (out / ('predictions_scale_' + str(f) + '.jsonl')).open('a', buffering=1) for f in (2, 4)}
    wall_started = time.perf_counter()
    for factor, rid in jobs:
        if (factor, rid) in results:
            continue
        row = datasets[factor][rid]
        status.update(status='running', phase='smoke' if (factor, rid) in smoke else 'full', current_id=rid,
                      current_factor=factor, completed=len(results), elapsed_sec=time.perf_counter() - wall_started,
                      metrics=aggregate(results))
        save_json(out / 'evaluation_status.json', status)
        for p in row['images']:
            while not Path(p).is_file():
                time.sleep(3)
        images = []
        inputs = outputs = None
        try:
            t0 = time.perf_counter()
            for p in row['images']:
                with Image.open(p) as im:
                    images.append(im.convert('RGB'))
            prompt = build_prompt(row)
            message = [{'role': 'user', 'content': [{'type': 'image'} for _ in images] + [{'type': 'text', 'text': prompt}]}]
            text = processor.apply_chat_template(message, tokenize=False, add_generation_prompt=True)
            inputs = processor(text=[text], images=images, return_tensors='pt')
            grid = inputs['image_grid_thw'].tolist()
            effective = [[g[2] * 16, g[1] * 16] for g in grid]
            image_tokens = [g[0] * g[1] * g[2] // 4 for g in grid]
            input_tokens = inputs['input_ids'].shape[1]
            assert (inputs['input_ids'] == model.config.image_token_id).sum().item() == sum(image_tokens)
            inputs = inputs.to('cuda:0')
            prep_sec = time.perf_counter() - t0
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            infer_start = time.perf_counter()
            with torch.inference_mode():
                outputs = model(**inputs, use_cache=False, logits_to_keep=1)
            torch.cuda.synchronize()
            infer_sec = time.perf_counter() - infer_start
            logits = outputs.logits[0, -1].float()
            probs = torch.softmax(logits, dim=-1)
            letter_mass = {letter: probs[ids].sum().item() for letter, ids in choice_ids.items()}
            choice = max(letter_mass, key=letter_mass.get)
            record = {'id': rid, 'factor': factor, 'task_type': row['task_type'], 'answer': row['answer'],
                      'prediction': choice, 'correct': choice == row['answer'], 'valid_option': choice in row['options'],
                      'choice_probs': letter_mass, 'source_image_paths': row['source_image_paths'],
                      'external_image_size': row['input_image_size'], 'effective_image_sizes': effective,
                      'image_grid_thw': grid, 'image_tokens': image_tokens, 'input_tokens': input_tokens,
                      'preprocess_sec': prep_sec, 'inference_sec': infer_sec, 'wall_sec': time.perf_counter() - t0,
                      'cuda_peak_mib': torch.cuda.max_memory_allocated() / 1048576,
                      'prompt_sha256': hashlib.sha256(prompt.encode()).hexdigest()}
            handles[factor].write(json.dumps(record, ensure_ascii=False) + '\n')
            results[(factor, rid)] = record
            save_json(out / 'summary.json', aggregate(results))
            print(json.dumps({'completed': len(results), 'total': 3126, 'id': rid, 'factor': factor,
                              'correct': record['correct'], 'inference_sec': round(infer_sec, 2),
                              'wall_sec': round(record['wall_sec'], 2), 'cuda_peak_mib': round(record['cuda_peak_mib']),
                              'effective_image_sizes': effective}, ensure_ascii=False), flush=True)
        except Exception:
            with (out / 'errors.jsonl').open('a') as error_log:
                error_log.write(json.dumps({'id': rid, 'factor': factor, 'error': traceback.format_exc()}) + '\n')
            status.update(status='failed', error=traceback.format_exc(), completed=len(results), metrics=aggregate(results))
            save_json(out / 'evaluation_status.json', status)
            raise
        finally:
            for im in images:
                im.close()
            del inputs, outputs
            gc.collect()
            torch.cuda.empty_cache()
    assert len(results) == 3126
    for f in (2, 4):
        assert {rid for factor, rid in results if factor == f} == set(datasets[f])
    status.update(status='complete', completed=len(results), elapsed_sec=time.perf_counter() - wall_started,
                  metrics=aggregate(results))
    save_json(out / 'evaluation_status.json', status)
    save_json(out / 'summary.json', aggregate(results))
    print('EVALUATION_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
