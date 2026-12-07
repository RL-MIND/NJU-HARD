import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import re
import time
import warnings

from PIL import Image

warnings.simplefilter('ignore', Image.DecompressionBombWarning)
BOX = re.compile(r'\[[^\[\]\n]+\]')


def save_json(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


def prepare_image(job):
    root, out, rel = map(Path, job)
    started = time.perf_counter()
    results = []
    with Image.open(root / rel) as source:
        source.load()
        assert source.size == (12768, 9564), (rel, source.size)
        for factor in (2, 4):
            target = out / 'images' / ('scale_' + str(factor)) / rel.with_suffix('.png')
            target.parent.mkdir(parents=True, exist_ok=True)
            dims = (source.width // factor, source.height // factor)
            if target.is_file():
                with Image.open(target) as previous:
                    assert previous.size == dims
            else:
                resized = source.resize(dims, Image.Resampling.LANCZOS)
                tmp = target.with_suffix('.png.tmp')
                resized.save(tmp, format='PNG', compress_level=1)
                tmp.replace(target)
                resized.close()
            results.append({'factor': factor, 'path': str(target), 'size': dims,
                            'bytes': target.stat().st_size})
    return {'source': str(rel), 'elapsed_sec': time.perf_counter() - started, 'outputs': results}


def rescale_text(text, factor):
    def replace(match):
        try:
            coords = json.loads(match.group())
        except ValueError:
            return match.group()
        if isinstance(coords, list) and len(coords) == 4 and all(isinstance(x, (int, float)) for x in coords):
            return json.dumps([round(x / factor) for x in coords])
        return match.group()
    text = BOX.sub(replace, text)
    return re.sub(r'12768\s*[x×]\s*9564', f'{12768 // factor} x {9564 // factor}', text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=8)
    args = ap.parse_args()
    root, out = Path(args.root), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    source = root / 'final/json/all_questions_merged.jsonl'
    records = [json.loads(s) for s in source.read_text().splitlines() if s.strip()]
    excluded = [r['id'] for r in records if not r.get('question') or not r.get('options') or not r.get('answer')]
    records = [r for r in records if r['id'] not in excluded]
    assert len(records) == 1563 and excluded == [476, 496]
    for record in records:
        assert record['answer'] in record['options']
    paths = sorted({ 'dataset/' + r[k].split('/dataset/', 1)[1]
                     for r in records for k in ('image', 'image_1', 'image_2', 'image_3') if r.get(k) })
    assert len(paths) == 854
    for rel in paths:
        assert (root / rel).is_file(), rel
    for factor in (2, 4):
        transformed = []
        for record in records:
            item = {k: v for k, v in record.items() if k not in ('raw_output', 'error')}
            rels = ['dataset/' + record[k].split('/dataset/', 1)[1]
                    for k in ('image', 'image_1', 'image_2', 'image_3') if record.get(k)]
            item['images'] = [str(out / 'images' / ('scale_' + str(factor)) / Path(p).with_suffix('.png')) for p in rels]
            for k in ('image', 'image_1', 'image_2', 'image_3'):
                item.pop(k, None)
            item['source_image_paths'] = rels
            item['question'] = rescale_text(record['question'], factor)
            item['options'] = {k: rescale_text(v, factor) for k, v in record['options'].items()}
            if item.get('reference_bbox'):
                item['reference_bbox'] = [round(x / factor) for x in item['reference_bbox']]
            item['factor'] = factor
            item['input_image_size'] = [12768 // factor, 9564 // factor]
            transformed.append(item)
        (out / ('questions_scale_' + str(factor) + '.jsonl')).write_text(''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in transformed))
    manifest = {'status': 'preparing_images', 'source_root': str(root), 'source_qa_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
                'questions': len(records), 'excluded_ids': excluded, 'unique_images': len(paths),
                'factors': [2, 4], 'resampling': 'Pillow LANCZOS', 'format': 'lossless PNG',
                'coordinate_policy': 'Scale every numeric xyxy box in questions, options, and reference_bbox; nearest integer. Update resolution text.',
                'processor_policy': 'Preserve pretrained default pixel cap 16777216 and min pixels 65536; record actual image_grid_thw.',
                'workers': args.workers, 'completed': 0, 'total': len(paths)}
    save_json(out / 'preparation_status.json', manifest)
    started = time.perf_counter()
    # Prepare the smoke-test image sets first, including three-image questions.
    smoke_ids = [1, 251, 451, 607, 707, 773, 924, 1266]
    priority = []
    for rid in smoke_ids:
        record = next(r for r in records if r['id'] == rid)
        for k in ('image', 'image_1', 'image_2', 'image_3'):
            if record.get(k):
                rel = 'dataset/' + record[k].split('/dataset/', 1)[1]
                if rel not in priority:
                    priority.append(rel)
    paths = priority + [p for p in paths if p not in priority]
    with (out / 'image_manifest.jsonl').open('a') as journal:
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(prepare_image, (str(root), str(out), p)) for p in paths]
            for count, future in enumerate(concurrent.futures.as_completed(futures), 1):
                result = future.result()
                journal.write(json.dumps(result) + '\n')
                journal.flush()
                if count % 10 == 0 or count == len(paths):
                    manifest.update(completed=count, elapsed_sec=time.perf_counter() - started)
                    save_json(out / 'preparation_status.json', manifest)
                    print(json.dumps({'prepared': count, 'total': len(paths), 'elapsed_sec': round(manifest['elapsed_sec'], 1)}), flush=True)
    manifest.update(status='complete', elapsed_sec=time.perf_counter() - started)
    save_json(out / 'preparation_status.json', manifest)


if __name__ == '__main__':
    main()
