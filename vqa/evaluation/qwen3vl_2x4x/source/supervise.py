"""Monitor this run's own workers, restart from saved outputs on failure, and audit completion."""
from collections import Counter, defaultdict
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

from evaluate import save_json, aggregate

OUT = Path(sys.argv[1])
ROOT = '/data1/yunkai/VIG_Group/zhumeiyi/HARD'


def alive(pid):
    try:
        state = Path('/proc/' + str(pid) + '/stat').read_text().rsplit(')', 1)[1].split()[0]
        return state != 'Z'
    except (FileNotFoundError, ProcessLookupError):
        return False


def launch(kind):
    if kind == 'preparation':
        cmd = ['/home/dangyunkai/miniconda3/bin/python', '-u', str(OUT / 'source/prepare.py'), '--root', ROOT, '--out', str(OUT), '--workers', '8']
    else:
        cmd = ['/home/dangyunkai/miniconda3/envs/vlm/bin/python', '-u', str(OUT / 'source/evaluate.py'), '--out', str(OUT), '--model', '/data1/yunkai/VIG_Group/models/Qwen3-VL-8B-Instruct']
    with (OUT / (kind + '.log')).open('a') as log:
        p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
    (OUT / (kind + '.pid')).write_text(str(p.pid) + '\n')
    return p.pid


def main():
    lock = (OUT / 'supervisor.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    retries = Counter()
    while True:
        snapshots = {}
        for kind in ('preparation', 'evaluation'):
            status_file = OUT / (kind + '_status.json')
            info = json.loads(status_file.read_text()) if status_file.exists() else {'status': 'starting'}
            pid = int((OUT / (kind + '.pid')).read_text().strip())
            if info['status'] != 'complete' and not alive(pid):
                if retries[kind] >= 2:
                    save_json(OUT / 'run_status.json', {'status': 'failed', 'worker': kind, 'retries': dict(retries), 'details': info})
                    return
                retries[kind] += 1
                pid = launch(kind)
                print('RESTART', kind, pid, flush=True)
            snapshots[kind] = {k: info[k] for k in ('status', 'completed', 'total', 'phase', 'current_id', 'current_factor') if k in info}
        done = all(s.get('status') == 'complete' for s in snapshots.values())
        save_json(OUT / 'run_status.json', {'status': 'complete' if done else 'running',
            'updated_at': datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(), 'workers': snapshots, 'retries': dict(retries)})
        if done:
            results = {}
            raw = {r['id']: r for r in map(json.loads, (Path(ROOT) / 'final/json/all_questions_merged.jsonl').read_text().splitlines())
                   if r.get('question') and r.get('options') and r.get('answer')}
            for factor in (2, 4):
                rows = list(map(json.loads, (OUT / ('predictions_scale_' + str(factor) + '.jsonl')).read_text().splitlines()))
                assert len(rows) == 1563 and len({r['id'] for r in rows}) == 1563
                assert {r['id'] for r in rows} == set(raw)
                assert Counter(r['task_type'] for r in rows) == Counter(r['task_type'] for r in raw.values())
                for r in rows:
                    assert r['answer'] == raw[r['id']]['answer']
                    assert r['correct'] == (r['prediction'] == r['answer'])
                    assert len(r['image_grid_thw']) == len(r['source_image_paths'])
                    assert r['prediction'] in 'ABCD'
                    results[(factor, r['id'])] = r
            summary = aggregate(results)
            save_json(OUT / 'summary.json', summary)
            save_json(OUT / 'completion_audit.json', {'status': 'passed', 'records': len(results), 'questions_per_factor': 1563,
                'factors': [2, 4], 'excluded_source_ids': [476, 496], 'source_question_ids_and_answers_match': True,
                'question_ids_unique': True, 'all_task_counts_match': True})
            report = ['Qwen3-VL-8B-Instruct — HARD', 'Default processor pixel cap retained: 16777216.',
                      '1563 valid questions per resolution; source IDs 476 and 496 excluded.', '']
            for factor in (2, 4):
                s = summary[str(factor)]
                report.append(f'{factor}x: {s["correct"]}/{s["count"]}, accuracy={s["accuracy"]:.4%}')
                for task, m in s['by_task'].items():
                    report.append(f'  {task}: {m["correct"]}/{m["count"]}, {m["accuracy"]:.4%}')
            (OUT / 'results.txt').write_text('\n'.join(report) + '\n')
            print('RUN_COMPLETE', flush=True)
            return
        time.sleep(30)


if __name__ == '__main__':
    main()
