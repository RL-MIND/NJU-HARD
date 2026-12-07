#!/usr/bin/env python3
"""Publish the validated NJU-HARD package and its bilingual dataset cards.

Run on nju: python upload_deduplicated.py {hf,modelscope}
This script never creates repositories, deletes remote files, or uses legacy
cleanup markers. Both readiness documents must pass before credentials are read.
"""

import argparse
import fcntl
import hashlib
import json
import os
import re
import shutil
import tempfile
import time
from pathlib import Path, PurePosixPath


WORK = Path('/data1/yunkai/zhumeiyi/HARD/hub_deduplicated_20260916')
PACKAGE = WORK / 'package'
AUTH = Path('/data1/yunkai/zhumeiyi/HARD/hub_upload_20260916/auth')
REPOS = {
    'hf': 'RL-MIND/NJU-HARD',
    'modelscope': 'KAIWANG/NJU-HARD',
}
PROXY = 'http://127.0.0.1:7890'
COUNTS = ('shards', 'questions', 'images', 'image_bytes')
SOURCE_COUNTS = {'questions': 1563, 'images': 854, 'image_bytes': 87637348481}
MANIFEST = 'provenance/image_shards.sha256.jsonl'
BANNER_MARKER = '<!-- HARD-VQA-DEDUPLICATED-UPLOAD-IN-PROGRESS -->'
CARD_LANGUAGES = {'README.md': 'en', 'README_ZH.md': 'zh'}
CHUNK_BYTES = 8 * 1024 * 1024


class ContractError(RuntimeError):
    """A local readiness/integrity error that must not be retried as networking."""


class PublicRepoError(RuntimeError):
    """The target is not an existing, confirmed-public dataset repository."""


class RemoteVerificationError(RuntimeError):
    pass


def configure_network():
    for key in ('http_proxy', 'https_proxy', 'HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY'):
        os.environ[key] = PROXY
    os.environ.update({
        'HF_HUB_DISABLE_PROGRESS_BARS': '1',
        'HF_HUB_ETAG_TIMEOUT': '60',
        'HF_HUB_DOWNLOAD_TIMEOUT': '120',
        'HF_HUB_DISABLE_XET': '0',
        'HF_XET_HIGH_PERFORMANCE': '0',
        # Names supported by the installed hf_xet==1.1.9.
        'HF_XET_MAX_CONCURRENT_UPLOADS': '2',
        'HF_XET_MAX_CONCURRENT_FILE_INGESTION': '2',
        'HF_XET_CLIENT_RETRY_MAX_ATTEMPTS': '8',
        'HF_XET_CLIENT_RETRY_MAX_DURATION_MS': '900000',
    })


def timestamp():
    return time.strftime('%Y-%m-%dT%H:%M:%S%z')


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.tmp.{os.getpid()}')
    try:
        with temporary.open('w', encoding='utf-8') as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def load_json(path):
    try:
        value = json.loads(path.read_text(encoding='utf-8'))
    except (ValueError, OSError) as exc:
        raise ContractError(f'Cannot read valid JSON: {path.name}') from exc
    if not isinstance(value, dict):
        raise ContractError(f'Expected JSON object: {path.name}')
    return value


def relative_path(value):
    if not isinstance(value, str) or not value or '\\' in value:
        raise ContractError('Invalid package-relative path')
    path = PurePosixPath(value)
    if path.is_absolute() or '..' in path.parts or path.as_posix() != value:
        raise ContractError('Noncanonical package-relative path')
    return value


def positive_integer(value):
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def fingerprint(path):
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


def file_hashes(path):
    before = fingerprint(path)
    sha256 = hashlib.sha256()
    git_sha1 = hashlib.sha1(b'blob ' + str(before[2]).encode() + b'\0')
    size = 0
    with path.open('rb') as stream:
        while block := stream.read(CHUNK_BYTES):
            size += len(block)
            sha256.update(block)
            git_sha1.update(block)
    if fingerprint(path) != before or size != before[2]:
        raise ContractError(f'File changed while hashing: {path.name}')
    return {'size': size, 'sha256': sha256.hexdigest(), 'blob_id': git_sha1.hexdigest()}


def package_files(package):
    files = {}
    for path in package.rglob('*'):
        relative = path.relative_to(package)
        # upload_folder can create its resumable-transfer cache inside this folder.
        if '.cache' in relative.parts:
            continue
        if path.is_symlink():
            raise ContractError(f'Unexpected package symlink: {relative}')
        if path.is_file():
            if path.name.endswith('.tmp') or '.tmp.' in path.name:
                raise ContractError(f'Unfinished temporary package file: {relative}')
            files[relative.as_posix()] = path
    return files


class Snapshot:
    def __init__(self, work, package):
        self.work = work
        self.package = package
        self.plan = load_json(work / 'plan.json')
        ready = load_json(work / 'ready.json')
        validation = load_json(work / 'independent_validation.json')
        if ready.get('ready') is not True or validation.get('status') != 'passed':
            raise ContractError('Both strict readiness gates must pass')
        for key in COUNTS:
            if not positive_integer(self.plan.get(key)) or ready.get(key) != self.plan[key]:
                raise ContractError(f'Ready/plan count mismatch: {key}')
            if key in validation and validation[key] != self.plan[key]:
                raise ContractError(f'Independent validation count mismatch: {key}')
        for key, expected in SOURCE_COUNTS.items():
            if self.plan[key] != expected:
                raise ContractError(f'Unexpected source count: {key}')
        self.controls = {
            path: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (work / 'plan.json', work / 'ready.json', work / 'independent_validation.json')
        }
        self.records = {}
        image_ids = set()
        self.record_controls = {}
        for path in sorted((work / 'image_shards').glob('*.json')):
            record = load_json(path)
            name = relative_path(record.get('path'))
            if not name.startswith('images/') or not name.endswith('.parquet'):
                raise ContractError('Image shard path must be images/*.parquet')
            if name in self.records:
                raise ContractError(f'Duplicate image shard record: {name}')
            if not positive_integer(record.get('size')) or not positive_integer(record.get('rows')):
                raise ContractError(f'Invalid image shard size/rows: {name}')
            if not isinstance(record.get('sha256'), str) or not re.fullmatch('[0-9a-f]{64}', record['sha256']):
                raise ContractError(f'Invalid image shard SHA256: {name}')
            identifiers = record.get('image_ids')
            if not isinstance(identifiers, list) or len(identifiers) != record['rows']:
                raise ContractError(f'Image IDs/row count mismatch: {name}')
            for identifier in identifiers:
                if not isinstance(identifier, (str, int)) or isinstance(identifier, bool) or identifier == '':
                    raise ContractError(f'Invalid image ID: {name}')
                # Treat numeric/string representations as the same identifier.
                key = str(identifier)
                if key in image_ids:
                    raise ContractError(f'Repeated image ID in image shards: {name}')
                image_ids.add(key)
            self.records[name] = record
            self.record_controls[path] = hashlib.sha256(path.read_bytes()).hexdigest()
        if len(self.records) != self.plan['shards'] or len(image_ids) != self.plan['images']:
            raise ContractError('Image shard count or unique image count differs from plan')
        if sum(record['rows'] for record in self.records.values()) != self.plan['images']:
            raise ContractError('Total image rows differs from plan')
        self.files = package_files(package)
        image_files = {name for name in self.files if name.startswith('images/')}
        if image_files != set(self.records):
            raise ContractError('Package image files differ from the complete shard inventory')
        for required in ('README.md', '.gitattributes', MANIFEST):
            if required not in self.files:
                raise ContractError(f'Missing required package file: {required}')
        manifest = {}
        try:
            for line in self.files[MANIFEST].read_text(encoding='utf-8').splitlines():
                if not line.strip():
                    continue
                record = json.loads(line)
                name = relative_path(record.get('path'))
                if name in manifest:
                    raise ContractError('Duplicate path in image shard checksum manifest')
                manifest[name] = record
        except (ValueError, AttributeError) as exc:
            raise ContractError('Invalid image shard checksum manifest') from exc
        if set(manifest) != set(self.records):
            raise ContractError('Checksum manifest and image shard record paths differ')
        for name, record in self.records.items():
            for key in ('path', 'size', 'sha256'):
                if manifest[name].get(key) != record[key]:
                    raise ContractError(f'Checksum manifest mismatch: {name} ({key})')
            for key in ('rows', 'image_ids'):
                if key in manifest[name] and manifest[name][key] != record[key]:
                    raise ContractError(f'Optional manifest field mismatch: {name} ({key})')
            if self.files[name].stat().st_size != record['size']:
                raise ContractError(f'Image shard size differs from manifest: {name}')
        self.fingerprints = {name: fingerprint(path) for name, path in self.files.items()}
        self.expected = {}
        for name, path in self.files.items():
            if name in self.records:
                record = self.records[name]
                self.expected[name] = {'size': record['size'], 'sha256': record['sha256'], 'blob_id': None}
            else:
                self.expected[name] = file_hashes(path)
        for name in CARD_LANGUAGES:
            if name in self.files and BANNER_MARKER in self.files[name].read_text(encoding='utf-8'):
                raise ContractError(f'The final package {name} must not contain the upload banner')
        self.hashed_images = set()
        self.check_unchanged()

    def check_unchanged(self):
        current = package_files(self.package)
        if set(current) != set(self.files):
            raise ContractError('Ready package inventory changed')
        for name, path in current.items():
            if fingerprint(path) != self.fingerprints[name]:
                raise ContractError(f'Ready package file changed: {name}')
        for path, digest in {**self.controls, **self.record_controls}.items():
            if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                raise ContractError(f'Readiness/manifest control changed: {path.name}')
        if set((self.work / 'image_shards').glob('*.json')) != set(self.record_controls):
            raise ContractError('Ready image shard record inventory changed')

    def check_upload_images(self, names):
        self.check_unchanged()
        for name in names:
            if name in self.hashed_images:
                continue
            hashes = file_hashes(self.files[name])
            if hashes['sha256'] != self.records[name]['sha256']:
                raise ContractError(f'Image shard content differs from SHA256 manifest: {name}')
            self.expected[name]['blob_id'] = hashes['blob_id']
            self.hashed_images.add(name)
        self.check_unchanged()


def matching(remote, expected):
    if remote is None or remote.get('size') != expected['size']:
        return False
    if remote.get('sha256'):
        return remote['sha256'].lower() == expected['sha256']
    return bool(expected.get('blob_id') and remote.get('blob_id') == expected['blob_id'])


def verification(remote, expected, platform):
    issues, checked = [], []
    for name, wanted in sorted(expected.items()):
        found = remote.get(name)
        if not matching(found, wanted):
            issue = 'missing' if found is None else 'size mismatch' if found.get('size') != wanted['size'] else 'hash mismatch or unavailable'
            issues.append({'path': name, 'error': issue})
        else:
            algorithm = 'sha256' if found.get('sha256') else 'git-blob-sha1'
            checked.append({'path': name, 'size': found['size'], 'algorithm': algorithm,
                            'hash': found.get('sha256') or found.get('blob_id')})
    generated = ({'dataset_infos.json'} & set(remote)) if platform == 'modelscope' else set()
    extras = sorted(set(remote) - set(expected) - generated)
    if extras:
        issues.append({'error': 'unexpected repository files', 'paths': extras})
    return issues, checked, sorted(generated)


def bounded_requests_session():
    import requests

    class BoundedSession(requests.Session):
        def request(self, *args, **kwargs):
            if kwargs.get('timeout') is None:
                kwargs['timeout'] = (15, 120)
            return super().request(*args, **kwargs)

    session = BoundedSession()
    session.proxies.update({'http': PROXY, 'https': PROXY})
    return session


def make_backend(platform):
    repo = REPOS[platform]
    if platform == 'hf':
        import huggingface_hub
        from huggingface_hub import HfApi
        from huggingface_hub.hf_api import RepoFile

        if hasattr(huggingface_hub, 'configure_http_backend'):
            huggingface_hub.configure_http_backend(backend_factory=bounded_requests_session)
        else:
            import httpx
            huggingface_hub.set_client_factory(
                lambda: httpx.Client(proxy=PROXY, follow_redirects=True, timeout=120))
        api = HfApi(endpoint='https://huggingface.co', token=(AUTH / 'hf_token').read_text().strip())

        class Backend:
            def assert_public(self):
                if api.repo_info(repo, repo_type='dataset', timeout=60).private is not False:
                    raise PublicRepoError('Hugging Face dataset is not confirmed public')

            def tree(self):
                result = {}
                for item in api.list_repo_tree(repo, repo_type='dataset', recursive=True, revision='main'):
                    if not isinstance(item, RepoFile):
                        continue
                    lfs = item.lfs
                    sha = lfs.get('sha256') if isinstance(lfs, dict) else getattr(lfs, 'sha256', None)
                    result[item.path] = {'size': item.size, 'sha256': sha, 'blob_id': item.blob_id}
                return result

            def upload(self, paths, message, folder):
                api.upload_folder(repo_id=repo, repo_type='dataset', folder_path=folder,
                                  allow_patterns=paths, commit_message=message, revision='main')

        return Backend()

    from modelscope.hub.api import HubApi, ModelScopeConfig

    ModelScopeConfig.path_credential = str(AUTH / 'modelscope')
    api = HubApi()
    original_request = api.session.request

    def request_with_timeout(*args, **kwargs):
        if kwargs.get('timeout') is None:
            kwargs['timeout'] = (15, 120)
        return original_request(*args, **kwargs)

    api.session.request = request_with_timeout
    namespace, dataset = repo.split('/')
    ident, _ = api.get_dataset_id_and_type(dataset, namespace)

    def get_data(suffix='', params=None):
        # Dataset details use namespace/name; the repository tree uses numeric Id.
        route = repo if not suffix else str(ident)
        response = api.session.get(api.endpoint + f'/api/v1/datasets/{route}' + suffix,
                                   params=params, cookies=ModelScopeConfig.get_cookies(), timeout=(15, 60))
        response.raise_for_status()
        payload = response.json()
        if payload.get('Code') != 200 or payload.get('Success') is False:
            raise RuntimeError('ModelScope API business error')
        return payload.get('Data')

    class Backend:
        def assert_public(self):
            data = get_data()
            if not isinstance(data, dict) or data.get('Visibility') not in (5, '5'):
                raise PublicRepoError('ModelScope dataset is not confirmed public')

        def tree(self):
            result = {}
            seen_pages = set()
            for page in range(1, 10001):
                data = get_data('/repo/tree', {'Revision': 'master', 'Root': '/', 'Recursive': 'True',
                                               'PageNumber': page, 'PageSize': 100})
                if not isinstance(data, dict) or not isinstance(data.get('Files'), list):
                    raise RuntimeError('Invalid ModelScope tree response')
                files = data['Files']
                signature = tuple((str(item.get('Path')), str(item.get('Type'))) for item in files)
                if signature and signature in seen_pages:
                    raise RuntimeError('ModelScope tree pagination repeated a page')
                seen_pages.add(signature)
                for item in files:
                    if item.get('Type') == 'tree':
                        continue
                    name = relative_path(item['Path'].lstrip('/'))
                    value = {'size': int(item['Size']), 'sha256': item.get('Sha256'), 'blob_id': item.get('BlobId')}
                    if name in result and result[name] != value:
                        raise RuntimeError('ModelScope tree changed during pagination')
                    result[name] = value
                if len(files) < 100:
                    return result
            raise RuntimeError('ModelScope tree pagination did not finish')

        def upload(self, paths, message, folder):
            api.upload_folder(repo_id=repo, repo_type='dataset', folder_path=folder,
                              allow_patterns=paths, max_workers=8, revision='master', commit_message=message)

    return Backend()


def card_with_banner(text, plan, language='en'):
    if language == 'en':
        notice = ('> **Upload in progress:** this release is incomplete until all '
                  f'{plan["shards"]} original-resolution image shards listed in `{MANIFEST}` are present and verified. '
                  'Each source image is stored once. The `preview` configuration contains browsing thumbnails only.')
    elif language == 'zh':
        notice = ('> **上传进行中：** 本仓库尚未完整上传；只有 '
                  f'`{MANIFEST}` 中列出的全部 {plan["shards"]} 个原始分辨率图片分片均已上传并通过校验后，'
                  '才算完成。每张原图仅存储一次，`preview` 配置仅包含用于浏览的缩略图。')
    else:
        raise ContractError('Unsupported dataset card language')
    banner = '\n' + BANNER_MARKER + '\n' + notice + '\n\n'
    # Keep the dataset card YAML as the first block.
    start = 0
    if text.startswith('---\n'):
        close = re.search(r'(?m)^---\s*$', text[4:])
        if close is None:
            raise ContractError('Unclosed README YAML front matter')
        start = 4 + close.end()
    heading = re.search(r'(?m)^# NJU-HARD(?:\n|$)', text[start:])
    if heading is None:
        raise ContractError('README must contain the exact NJU-HARD title')
    insertion = start + heading.end()
    return text[:insertion] + banner + text[insertion:]


class Runner:
    def __init__(self, platform, work=WORK, package=PACKAGE, max_failures=30, poll_seconds=15):
        self.platform = platform
        self.repo = REPOS[platform]
        self.work = work
        self.package = package
        self.max_failures = max_failures
        self.poll_seconds = poll_seconds
        self.failures = 0
        self.high_water = 0

    def status(self, phase, **values):
        data = {'platform': self.platform, 'repo': self.repo, 'phase': phase,
                'updated_at': timestamp(), **values}
        atomic_json(self.work / f'{self.platform}_status.json', data)
        print(json.dumps(data, ensure_ascii=False), flush=True)

    def progress(self, count):
        if count > self.high_water:
            self.high_water = count
            self.failures = 0

    def wait_ready(self):
        while True:
            paths = [self.work / name for name in ('plan.json', 'ready.json', 'independent_validation.json')]
            missing = [path.name for path in paths if not path.is_file()]
            if not missing:
                ready, validation = load_json(paths[1]), load_json(paths[2])
                if validation.get('status') in ('failed', 'error'):
                    raise ContractError('Independent validation failed; upload is blocked')
                if ready.get('ready') is True and validation.get('status') == 'passed':
                    return Snapshot(self.work, self.package)
            self.status('waiting_for_readiness', missing=missing)
            time.sleep(self.poll_seconds)

    def report(self, snapshot, remote, phase):
        issues, checked, generated = verification(remote, snapshot.expected, self.platform)
        report = {'status': 'passed' if not issues else 'failed', 'platform': self.platform, 'repo': self.repo,
                  'phase': phase, 'checked_files': len(checked), 'expected_files': len(snapshot.files),
                  **{key: snapshot.plan[key] for key in COUNTS},
                  'image_shard_bytes': sum(record['size'] for record in snapshot.records.values()),
                  'platform_generated_files': generated, 'issues': issues, 'verified_files': checked,
                  'completed_at': timestamp()}
        atomic_json(self.work / f'{self.platform}_verification.json', report)
        return report

    def run_once(self, snapshot):
        snapshot.check_unchanged()
        backend = make_backend(self.platform)
        backend.assert_public()
        remote = backend.tree()
        completed = {name for name in snapshot.records if matching(remote.get(name), snapshot.expected[name])}
        self.progress(len(completed))
        issues, _, _ = verification(remote, snapshot.expected, self.platform)
        if not issues:
            report = self.report(snapshot, remote, 'final')
            self.status('complete', completed_shards=len(completed), checked_files=report['checked_files'],
                        **{key: snapshot.plan[key] for key in COUNTS})
            return
        initial = sorted(name for name in snapshot.files if not name.startswith('images/'))
        cards = [name for name in CARD_LANGUAGES if name in snapshot.files]
        with tempfile.TemporaryDirectory(prefix=f'{self.platform}-dedup-card-', dir=self.work) as directory:
            staging = Path(directory)
            for name in initial:
                target = staging / name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(snapshot.files[name], target)
            staging_expected = dict(snapshot.expected)
            for name in cards:
                card = staging / name
                card.write_text(card_with_banner(card.read_text(encoding='utf-8'), snapshot.plan,
                                                 language=CARD_LANGUAGES[name]), encoding='utf-8')
                staging_expected[name] = file_hashes(card)
            changed = [name for name in initial if not matching(remote.get(name), staging_expected[name])]
            if changed:
                self.status('uploading_initial_metadata', completed_shards=len(completed), files=len(changed))
                backend.upload(changed, 'Publish deduplicated VQA questions, preview, and upload status', staging)
            while len(completed) < snapshot.plan['shards']:
                batch = sorted(set(snapshot.records) - completed)[:4]
                self.status('hashing_image_shards', completed_shards=len(completed),
                            total_shards=snapshot.plan['shards'], current_batch=batch)
                snapshot.check_upload_images(batch)
                self.status('uploading', completed_shards=len(completed), total_shards=snapshot.plan['shards'],
                            completed_bytes=sum(snapshot.records[name]['size'] for name in completed),
                            current_batch=batch)
                backend.upload(batch, f'Upload deduplicated image shards ({len(completed) + 1}-'
                               f'{len(completed) + len(batch)}/{snapshot.plan["shards"]})', snapshot.package)
                snapshot.check_unchanged()
                remote = backend.tree()
                newly_verified = {name for name in snapshot.records
                                  if matching(remote.get(name), snapshot.expected[name])}
                self.progress(len(newly_verified))
                if not set(batch) <= newly_verified:
                    raise RemoteVerificationError('Uploaded batch is not yet size/SHA256 verified remotely')
                completed = newly_verified
            # Verify the complete upload before removing its public in-progress notice.
            snapshot.check_unchanged()
            backend.assert_public()
            self.status('verifying_before_final_card', completed_shards=len(completed))
            remote = backend.tree()
            issues, _, _ = verification(remote, staging_expected, self.platform)
            if issues:
                atomic_json(self.work / f'{self.platform}_verification.json', {
                    'status': 'failed', 'platform': self.platform, 'repo': self.repo,
                    'phase': 'before_final_card', 'issues': issues, 'completed_at': timestamp()})
                raise RemoteVerificationError('Remote verification failed; upload banner remains')
        self.status('uploading_final_metadata', completed_shards=len(completed))
        backend.upload(cards, 'Finalize verified complete NJU-HARD dataset cards', snapshot.package)
        snapshot.check_unchanged()
        backend.assert_public()
        self.status('verifying', completed_shards=len(completed))
        report = self.report(snapshot, backend.tree(), 'final')
        if report['issues']:
            raise RemoteVerificationError('Final full repository size/hash verification failed')
        self.status('complete', completed_shards=len(completed), checked_files=report['checked_files'],
                    **{key: snapshot.plan[key] for key in COUNTS})

    def run(self):
        snapshot = self.wait_ready()
        while True:
            try:
                self.run_once(snapshot)
                return
            except (ContractError, PublicRepoError):
                raise
            except Exception as exc:
                self.failures += 1
                response = getattr(exc, 'response', None)
                values = {'attempt': self.failures, 'max_failures': self.max_failures,
                          'completed_shards': self.high_water, 'error_type': type(exc).__name__}
                if response is not None:
                    values['http_status'] = getattr(response, 'status_code', None)
                self.status('failed' if self.failures >= self.max_failures else 'retrying', **values)
                # Never print SDK exception bodies, credentials, or signed object-store URLs.
                if self.failures >= self.max_failures:
                    raise RemoteVerificationError('Consecutive failure budget exhausted') from None
                time.sleep(min(60 * self.failures, 600))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('platform', choices=tuple(REPOS))
    parser.add_argument('--max-failures', type=int, default=30)
    parser.add_argument('--poll-seconds', type=int, default=15)
    args = parser.parse_args()
    if args.max_failures < 1 or args.poll_seconds < 1:
        parser.error('max-failures and poll-seconds must be positive')
    configure_network()
    WORK.mkdir(parents=True, exist_ok=True)
    runner = Runner(args.platform, max_failures=args.max_failures, poll_seconds=args.poll_seconds)
    with (WORK / f'{args.platform}_upload.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit('An uploader for this platform is already running') from None
        try:
            runner.run()
        except Exception as exc:
            detail = str(exc) if isinstance(exc, (ContractError, PublicRepoError, RemoteVerificationError)) else None
            runner.status('failed', error_type=type(exc).__name__, detail=detail,
                          completed_shards=runner.high_water)
            raise SystemExit(1) from None


if __name__ == '__main__':
    main()
