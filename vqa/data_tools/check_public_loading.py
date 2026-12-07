#!/usr/bin/env python3
"""One-shot anonymous checks of the deduplicated repositories.

Run on nju with the qwen3vl Python environment after the first image commit:
  python check_public_loading.py both

Only GET/HEAD requests are made. Never loads the images configuration or downloads
original-image shards. Writes reports and a separate validation cache, never the
package, README, ready marker, or uploader state. No polling or automatic retries.
"""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from urllib.parse import quote

WORK = Path('/data1/yunkai/zhumeiyi/HARD/hub_deduplicated_20260916')
REPOS = {'hf': 'RL-MIND/NJU-HARD',
         'modelscope': 'KAIWANG/NJU-HARD'}
PREVIEW_IDS = [1, 251, 451, 607, 707, 773, 924, 1266]
IMAGE_COLUMNS = ('image_1', 'image_2', 'image_3')
SMALL_DOWNLOAD_LIMIT = 32 * 1024 * 1024


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def safe_error(exc):
    text = re.sub(r'https?://[^\s\"\'<>]+', '<url>', str(exc))
    text = re.sub(r'(?i)(authorization|cookie|token|signature|credential)(\s*[:=]\s*)[^\s,;]+',
                  r'\1\2<redacted>', text)
    return text[:400]


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def configure_network(proxy):
    # Set this before importing either datasets or huggingface_hub.
    os.environ['HF_HUB_DISABLE_IMPLICIT_TOKEN'] = '1'
    os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
    os.environ['HF_DATASETS_DISABLE_PROGRESS_BARS'] = '1'
    for key in ('http_proxy', 'https_proxy', 'HTTP_PROXY', 'HTTPS_PROXY',
                'all_proxy', 'ALL_PROXY'):
        os.environ[key] = proxy
    import requests
    from requests.adapters import HTTPAdapter

    def session_factory():
        session = requests.Session()
        session.trust_env = False  # Do not use .netrc, ambient auth, or cookies.
        session.proxies.update({'http': proxy, 'https': proxy})
        session.mount('https://', HTTPAdapter(max_retries=0))
        session.mount('http://', HTTPAdapter(max_retries=0))
        return session

    import huggingface_hub
    if hasattr(huggingface_hub, 'set_client_factory'):
        import httpx
        huggingface_hub.set_client_factory(lambda: httpx.Client(
            proxy=proxy, follow_redirects=True, timeout=120, trust_env=False))
    else:
        huggingface_hub.configure_http_backend(backend_factory=session_factory)
    return session_factory()


class Reader:
    def __init__(self, session, timeout):
        self.session, self.timeout = session, timeout

    def get(self, url, params=None, limit=4 * 1024 * 1024):
        with self.session.get(url, params=params, stream=True,
                              timeout=(15, self.timeout)) as response:
            response.raise_for_status()
            length = response.headers.get('Content-Length')
            require(not length or int(length) <= limit, 'Response exceeds download limit')
            raw = bytearray()
            for block in response.iter_content(64 * 1024):
                require(len(raw) + len(block) <= limit, 'Response exceeds download limit')
                raw.extend(block)
            return bytes(raw)

    def json(self, url, params=None):
        return json.loads(self.get(url, params))

    def ms_data(self, url, params=None):
        body = self.json(url, params)
        require(body.get('Code') in (200, '200') and body.get('Success') is not False,
                'ModelScope API did not report success')
        return body.get('Data')


def validate_card(raw):
    import yaml
    text = raw.decode('utf-8')
    require(text.startswith('---\n'), 'README YAML header missing')
    metadata = yaml.safe_load(text.split('---', 2)[1])
    require(metadata.get('license') == 'unknown', 'README license is not unknown')
    configs = metadata.get('configs', [])
    by_name = {entry['config_name']: entry for entry in configs}
    require(set(by_name) == {'questions', 'images', 'preview'}, 'Unexpected README configs')
    require([entry['config_name'] for entry in configs if entry.get('default')] == ['questions'],
            'questions must be the only default config')
    expected = {'questions': ('unsplit', 'questions/*.parquet'),
                'images': ('unsplit', 'images/*.parquet'),
                'preview': ('sample', 'preview/vqa_preview.parquet')}
    for name, (split, path) in expected.items():
        require(by_name[name]['data_files'] == [{'split': split, 'path': path}],
                'Unexpected config data_files: ' + name)
    return {'license': metadata['license'], 'configs': list(by_name),
            'default_config': 'questions', 'sha256': sha(raw)}


def expected_artifacts(work):
    import pyarrow.parquet as pq
    package = work / 'package'
    require((work / 'ready.json').exists(), 'Local builder ready marker not present')
    questions = pq.read_table(package / 'questions/unsplit-00000-of-00001.parquet').to_pylist()
    preview = pq.read_table(package / 'preview/vqa_preview.parquet').to_pylist()
    source = read_jsonl(package / 'provenance/original_images.sha256.jsonl')
    manifest = {row['path']: row for row in source}
    require(len(manifest) == 854, 'Unexpected original image manifest count')
    require(len(questions) == 1563 and len(preview) == 8, 'Unexpected local row counts')
    shards = {row['path']: row for row in
              read_jsonl(package / 'provenance/image_shards.sha256.jsonl')}
    return package, questions, preview, manifest, shards


def verify_uploaded_shards(tree, expected):
    uploaded = {name: value for name, value in tree.items()
                if name.startswith('images/') and name.endswith('.parquet')}
    require(set(uploaded).issubset(expected), 'Remote contains unrecognized original image shard')
    for name, item in uploaded.items():
        require(item.get('size') == expected[name]['size'], 'Remote shard size mismatch: ' + name)
        require(item.get('sha256') == expected[name]['sha256'], 'Remote shard SHA256 mismatch: ' + name)
    return {'uploaded_shards': len(uploaded), 'expected_shards': len(expected),
            'uploaded_parquet_bytes': sum(item['size'] for item in uploaded.values()),
            'uploaded_sha256_and_sizes_match': True,
            'all_original_shards_present': set(uploaded) == set(expected),
            'original_shard_payloads_downloaded': 0}


def raw_preview(dataset):
    from datasets import Image, Sequence
    dataset = dataset.cast_column('images', Sequence(Image(decode=False)))
    for column in IMAGE_COLUMNS:
        dataset = dataset.cast_column(column, Image(decode=False))
    return list(dataset)


def validate_rows(questions, preview, expected_questions, expected_preview, manifest):
    require(questions == expected_questions, 'Public questions differ from the local package')
    require(len(questions) == len({row['question_id'] for row in questions}) == 1563,
            'Question count or uniqueness failed')
    references = []
    for row in questions:
        expected_ids = [manifest[path]['sha256'] for path in row['source_image_paths']]
        require(row['image_ids'] == expected_ids, 'Question image_ids/source SHA order mismatch')
        require(len(expected_ids) == row['num_images'], 'Question image count mismatch')
        references.extend(expected_ids)
    require(len(references) == 2571 and len(set(references)) == 854, 'Image reference closure mismatch')
    require(preview == expected_preview, 'Public preview fields or thumbnail bytes differ from local package')
    require([row['question_id'] for row in preview] == PREVIEW_IDS, 'Preview sample IDs changed')
    by_id = {row['question_id']: row for row in questions}
    for row in preview:
        require(row['preview_only'] is True, 'Preview-only flag missing')
        for key in ('image_ids', 'source_image_paths', 'question', 'options', 'answer',
                    'answer_text', 'task_type', 'num_images'):
            require(row[key] == by_id[row['question_id']][key], 'Preview reference mismatch: ' + key)
        for i, image in enumerate(row['images'], 1):
            require(image['bytes'] == row['image_' + str(i)]['bytes'], 'Preview image order mismatch')
    return {'questions': len(questions), 'preview_rows': len(preview),
            'unique_original_image_ids': len(set(references)), 'ordered_image_references': len(references),
            'questions_exact_local_match': True, 'preview_exact_local_match': True,
            'image_ids_match_original_sha256_in_source_order': True}


def image_columns(features):
    if isinstance(features, list):
        features = {item['name']: item.get('type', {}) for item in features}
    return {name: (features or {}).get(name, {}).get('_type') for name in IMAGE_COLUMNS}


def viewer_check(platform, reader, repo):
    # Viewer readiness is independent of successful Parquet loading.
    result = {'ready': False, 'public_requests_only': True}
    try:
        if platform == 'hf':
            checks = []
            for config, split in [('questions', 'unsplit'), ('preview', 'sample')]:
                try:
                    body = reader.json('https://datasets-server.huggingface.co/first-rows',
                                       {'dataset': repo, 'config': config, 'split': split})
                    rows = [entry.get('row', {}) for entry in body.get('rows', [])]
                    item = {'config': config, 'returned_rows': len(rows), 'ready': bool(rows)}
                    if config == 'preview':
                        types = image_columns(body.get('features'))
                        item['image_column_types'] = types
                        item['ready'] = (len(rows) == 8 and
                            [row.get('question_id') for row in rows] == PREVIEW_IDS and
                            all(value == 'Image' for value in types.values()) and
                            all(row.get('preview_only') is True for row in rows))
                    checks.append(item)
                except Exception as exc:
                    checks.append({'config': config, 'ready': False, 'error': safe_error(exc)})
            result.update(checks=checks, ready=all(item['ready'] for item in checks))
        else:
            owner, name = repo.split('/')
            base = 'https://www.modelscope.cn/api/v1/datasets'
            status = reader.ms_data(base + '/preview/status', {'Owner': owner, 'Name': name}) or {}
            code = status.get('status')
            result['generation'] = {'status': code, 'state':
                {0: 'queued', 1: 'running', 2: 'succeeded', 3: 'failed', 6: 'stopped'}.get(code, 'unknown')}
            subsets = reader.ms_data(base + '/subsets/' + repo, {'Version': 'master'})
            entries = subsets if isinstance(subsets, list) else []
            result['subsets'] = [{'subset': item.get('Subset'), 'split': item.get('Split')}
                                 for item in entries]
            chosen = next((item for item in entries if item.get('Subset') == 'preview'
                           and item.get('Split') == 'sample'), None)
            if chosen:
                body = reader.json(base + '/preview', {'Owner': owner, 'Name': name,
                    'Revision': 'master', 'Subset': 'preview', 'Split': 'sample',
                    'PageSize': 8, 'PageNumber': 1})
                rows = []
                for entry in body.get('Data') or []:
                    content = entry.get('Content', entry)
                    rows.append(json.loads(content) if isinstance(content, str) else content)
                types = image_columns(chosen.get('Features'))
                result.update(returned_rows=len(rows), image_column_types=types)
                result['ready'] = (code == 2 and len(rows) == 8 and
                    [row.get('question_id') for row in rows] == PREVIEW_IDS and
                    all(value == 'Image' for value in types.values()) and
                    all(row.get('preview_only') is True for row in rows))
    except Exception as exc:
        result['error'] = safe_error(exc)
    return result


def check_hf(args, reader, expected):
    from huggingface_hub import HfApi
    from huggingface_hub.hf_api import RepoFile
    from datasets import load_dataset
    package, expected_questions, expected_preview, manifest, shards = expected
    repo = REPOS['hf']
    api = HfApi(endpoint='https://huggingface.co', token=False)
    info = api.repo_info(repo, repo_type='dataset', timeout=args.timeout)
    require(info.private is False, 'Hugging Face repository is not public')
    revision = info.sha
    tree = {}
    for item in api.list_repo_tree(repo, repo_type='dataset', recursive=True, revision=revision):
        if isinstance(item, RepoFile):
            lfs = item.lfs
            digest = lfs.get('sha256') if isinstance(lfs, dict) else getattr(lfs, 'sha256', None)
            tree[item.path] = {'size': item.size, 'sha256': digest}
    report = {'repo': repo, 'public': True, 'revision': revision,
              'image_shards': verify_uploaded_shards(tree, shards)}
    raw = reader.get(f'https://huggingface.co/datasets/{repo}/resolve/{revision}/README.md')
    report['card'] = validate_card(raw)
    if report['image_shards']['uploaded_shards'] == 0:
        return dict(report, status='pending_images', loading_attempted=False)
    # Resolve only these two small configs, never config="images".
    cache = str(args.work / 'public_validation_cache/hf')
    questions = load_dataset(repo, 'questions', split='unsplit', revision=revision,
                             token=False, cache_dir=cache)
    preview = load_dataset(repo, 'preview', split='sample', revision=revision,
                           token=False, cache_dir=cache)
    report['loading'] = validate_rows(list(questions), raw_preview(preview),
                                     expected_questions, expected_preview, manifest)
    report.update(status='passed', loading_attempted=True,
                  loading_method='anonymous load_dataset(repo, config, revision=pinned_commit)')
    return report


def check_modelscope(args, reader, expected):
    from datasets import load_dataset
    package, expected_questions, expected_preview, manifest, shards = expected
    repo = REPOS['modelscope']
    base = 'https://www.modelscope.cn/api/v1/datasets/'
    data = reader.ms_data(base + repo)
    # Record this enum separately: anonymous APIs can expose a different value
    # from the authenticated SDK. Actual anonymous file access is tested below.
    visibility = data.get('Visibility')
    ident = data['Id']
    tree, seen = {}, set()
    for page in range(1, 101):
        data = reader.ms_data(base + str(ident) + '/repo/tree',
            {'Revision': 'master', 'Root': '/', 'Recursive': 'True',
             'PageNumber': page, 'PageSize': 100})
        entries = data['Files']
        signature = tuple((item['Path'], item['Type']) for item in entries)
        require(not signature or signature not in seen, 'ModelScope tree pagination repeated')
        seen.add(signature)
        for item in entries:
            if item['Type'] != 'tree':
                path = item['Path'].lstrip('/')
                tree[path] = {'size': int(item['Size']), 'sha256': item.get('Sha256')}
        if len(entries) < 100:
            break
    else:
        raise RuntimeError('ModelScope tree pagination exceeded safety limit')
    report = {'repo': repo, 'revision': 'master',
              'anonymous_metadata_access': True,
              'visibility_check': {'observed': visibility, 'uploader_expected': 5,
                                   'matches_uploader_value': visibility in (5, '5')},
              'image_shards': verify_uploaded_shards(tree, shards)}
    endpoint = base + repo + '/repo'
    raw = reader.get(endpoint, {'Revision': 'master', 'FilePath': 'README.md'})
    report['card'] = validate_card(raw)
    if report['image_shards']['uploaded_shards'] == 0:
        return dict(report, status='pending_images', loading_attempted=False)
    cache = args.work / 'public_validation_cache/modelscope'
    downloads = []
    paths = sorted(p.relative_to(package).as_posix() for folder in ('questions', 'preview')
                   for p in (package / folder).glob('*.parquet'))
    require(paths and all(path in tree for path in paths), 'Small Parquet files not all public yet')
    for path in paths:
        # Restrict downloads to the two tiny configs and cap every response.
        local = package / path
        require(local.stat().st_size <= SMALL_DOWNLOAD_LIMIT, 'Unexpected large small-config file')
        raw = reader.get(endpoint, {'Revision': 'master', 'FilePath': path}, SMALL_DOWNLOAD_LIMIT)
        require(len(raw) == local.stat().st_size, 'ModelScope raw file size mismatch: ' + path)
        digest = sha(raw)
        require(digest == sha(local.read_bytes()), 'ModelScope raw file SHA256 mismatch: ' + path)
        dest = cache / 'downloaded' / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(raw)
        downloads.append({'path': path, 'size': len(raw), 'sha256': digest, 'matches_package': True})
    loaded = {}
    for config, split in [('questions', 'unsplit'), ('preview', 'sample')]:
        files = [str(cache / 'downloaded' / path) for path in paths if path.startswith(config + '/')]
        loaded[config] = load_dataset('parquet', data_files={split: files}, split=split,
                                      cache_dir=str(cache / 'datasets'))
    report['loading'] = validate_rows(list(loaded['questions']), raw_preview(loaded['preview']),
                                     expected_questions, expected_preview, manifest)
    report.update(status='passed', loading_attempted=True, downloaded_files=downloads,
                  anonymous_file_access_and_loading_verified=True,
                  loading_method='anonymous raw Parquet download, SHA256 match, local load_dataset')
    return report


def summary_text(report):
    lines = ['# 去重版公开加载验证', '', '检查时间：' + report['checked_at_utc'], '',
             '匿名只读检查；未下载原图分片。加载通过不代表原图已全部上传或网页预览已生成。', '']
    for platform, result in report['platforms'].items():
        shards = result.get('image_shards', {})
        load = result.get('loading', {})
        lines.append(f'- {platform}: {result["status"]}; '
            f'问答 {load.get("questions", "未加载")}; 预览样例 {load.get("preview_rows", "未加载")}; '
            f'原图分片 {shards.get("uploaded_shards", "未知")}/{shards.get("expected_shards", "未知")}; '
            f'网页预览 ready={result.get("viewer", {}).get("ready", False)}。')
        if result.get('error'):
            lines.append('  ' + result['error'])
    return '\n'.join(lines) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('platform', nargs='?', default='both', choices=('both', 'hf', 'modelscope'))
    parser.add_argument('--work', type=Path, default=WORK)
    parser.add_argument('--proxy', default='http://127.0.0.1:7890')
    parser.add_argument('--timeout', type=float, default=120)
    parser.add_argument('--skip-viewer', action='store_true')
    args = parser.parse_args()
    output = args.work / 'public_loading_validation.json'
    summary = args.work / 'public_loading_validation_summary.md'
    report = {'checked_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
              'read_only': True, 'anonymous': True, 'original_shard_payloads_downloaded': 0,
              'status': 'pending', 'platforms': {}}
    try:
        session = configure_network(args.proxy)
        reader = Reader(session, args.timeout)
        expected = expected_artifacts(args.work)
        platforms = ('hf', 'modelscope') if args.platform == 'both' else (args.platform,)
        for platform in platforms:
            try:
                checker = check_hf if platform == 'hf' else check_modelscope
                result = checker(args, reader, expected)
            except Exception as exc:
                result = {'repo': REPOS[platform], 'status': 'failed',
                          'error_type': type(exc).__name__, 'error': safe_error(exc)}
            if not args.skip_viewer:
                result['viewer'] = viewer_check(platform, reader, REPOS[platform])
            report['platforms'][platform] = result
        statuses = [item['status'] for item in report['platforms'].values()]
        report['status'] = ('passed' if all(value == 'passed' for value in statuses)
                            else 'failed' if 'failed' in statuses else 'pending_images')
    except Exception as exc:
        report.update(status='failed', error_type=type(exc).__name__, error=safe_error(exc))
    atomic_json(output, report)
    summary.write_text(summary_text(report))
    compact = {'status': report['status'], 'report': str(output), 'summary': str(summary),
               'platforms': {key: {'status': value['status'], 'loading': value.get('loading'),
                   'image_shards': value.get('image_shards'),
                   'viewer_ready': value.get('viewer', {}).get('ready', False),
                   'error': value.get('error')} for key, value in report['platforms'].items()}}
    if report.get('error'):
        compact['error'] = report['error']
    print(json.dumps(compact, ensure_ascii=False), flush=True)
    return 0 if report['status'] == 'passed' else 2


if __name__ == '__main__':
    sys.exit(main())
