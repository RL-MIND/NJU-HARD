#!/usr/bin/env python3
"""Independent read-only validation of the deduplicated VQA artifact.

Only this script's reports and validation cache are written. The ready marker,
builder records, source files, and dataset payload are never modified.
"""
import argparse
import collections
import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path('/data1/yunkai/zhumeiyi/HARD')
OLD = ROOT/'hub_upload_20260916'
WORK = ROOT/'hub_deduplicated_20260916'
PACKAGE = WORK/'package'
WHEEL = OLD/'validation_cache/datasets_compat/datasets-3.6.0-py3-none-any.whl'


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2)+'\n')
    temp.replace(path)


def sha_bytes(raw):
    return hashlib.sha256(raw).hexdigest()


def source_paths(row):
    return ['dataset/'+row[key].split('/dataset/', 1)[1]
            for key in ('image', 'image_1', 'image_2', 'image_3') if row.get(key)]


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def version_validation(version):
    if version == '3.6.0':
        sys.path.insert(0, str(WHEEL))
    import datasets
    import pyarrow.parquet as pq
    from datasets import Features, Image, load_dataset
    check(datasets.__version__ == version, 'Unexpected Datasets version')
    files = sorted(PACKAGE.rglob('*.parquet'))
    totals = collections.Counter()
    for path in files:
        pf = pq.ParquetFile(path)
        features = Features.from_arrow_schema(pf.schema_arrow)
        check(features.arrow_schema.equals(pf.schema_arrow, check_metadata=False),
              'Feature/Arrow schema mismatch: '+str(path.relative_to(PACKAGE)))
        hf = json.loads(pf.schema_arrow.metadata[b'huggingface'])
        check('"_type": "List"' not in json.dumps(hf), 'Non-legacy List metadata')
        totals[path.relative_to(PACKAGE).parts[0]] += pf.metadata.num_rows
    cache = str(WORK/'validation_cache'/('hf_'+version))
    questions = load_dataset('parquet', data_files=str(PACKAGE/'questions/*.parquet'),
                             split='train', cache_dir=cache)
    check(len(questions) == 1563, 'HF questions row count')
    question_digest = sha_bytes(json.dumps(list(questions), ensure_ascii=False,
                                           sort_keys=True).encode())
    preview = load_dataset('parquet', data_files=str(PACKAGE/'preview/*.parquet'),
                           split='train', streaming=True, cache_dir=cache)
    preview = preview.cast_column('images', datasets.Sequence(Image(decode=False)))
    for name in ('image_1', 'image_2', 'image_3'):
        preview = preview.cast_column(name, Image(decode=False))
    preview_rows = list(preview)
    check(len(preview_rows) == 8, 'HF preview row count')
    questions_by_id = {r['question_id']: r for r in questions}
    for row in preview_rows:
        original = questions_by_id[row['question_id']]
        for key in ('image_ids', 'source_image_paths', 'question', 'options', 'answer',
                    'answer_text', 'task_type', 'num_images'):
            check(row[key] == original[key], 'Preview QA/reference mismatch '+key)
        check(len(row['images']) == row['num_images'], 'Preview image order length')
        for i, image in enumerate(row['images'], 1):
            check(image['bytes'] == row['image_'+str(i)]['bytes'],
                  'Preview top-level image order')
    sample_plan = json.loads((WORK/'validation_cache/sample_plan.json').read_text())
    sample_ids = set(sample_plan['image_ids'])
    images = load_dataset('parquet',
        data_files=[str(PACKAGE/p) for p in sample_plan['shards']], split='train',
        streaming=True, cache_dir=cache, filters=[('image_id', 'in', sorted(sample_ids))])
    images = images.cast_column('image', Image(decode=False))
    hashes = {}
    for row in images:
        ident = row['image_id']
        check(ident not in hashes, 'Duplicate sampled image ID')
        check(row['image']['path'] is None, 'Unexpected external image path')
        check(len(row['image']['bytes']) == row['byte_count'], 'Sample image size')
        digest = sha_bytes(row['image']['bytes'])
        check(digest == ident == row['sha256'], 'Sample image SHA mismatch')
        hashes[ident] = digest
    check(set(hashes) == sample_ids, 'HF sample image references incomplete')
    reconstructed = []
    for ident in sample_plan['question_ids']:
        q = questions_by_id[ident]
        actual = [hashes[i] for i in q['image_ids']]
        check(actual == q['image_ids'], 'HF sample reconstructed order')
        reconstructed.append({'question_id': ident, 'task_type': q['task_type'],
                              'num_images': q['num_images'], 'image_ids': actual})
    result = {'status': 'passed', 'datasets_version': version,
              'all_parquet_schemas_checked': len(files),
              'parquet_row_totals': dict(totals),
              'questions_loaded': len(questions), 'preview_loaded': len(preview_rows),
              'questions_digest_sha256': question_digest,
              'hf_streaming_sample_images': len(hashes),
              'hf_streaming_sample_image_sha256_passed': True,
              'hf_reconstructed_questions': reconstructed}
    write_json(WORK/'validation_cache'/('datasets_'+version+'_validation.json'), result)
    print(json.dumps({'phase': 'datasets_validation_complete', 'version': version,
                      'sample_images': len(hashes)}), flush=True)


def main():
    import pyarrow.parquet as pq
    from PIL import Image as PILImage
    PILImage.MAX_IMAGE_PIXELS = None
    started = time.monotonic()
    deadline = started+1800
    while not (WORK/'ready.json').exists():
        check(time.monotonic() < deadline, 'Builder ready marker timeout')
        status = json.loads((WORK/'build_status.json').read_text())
        print(json.dumps({'phase': 'waiting_for_ready', 'builder': status}), flush=True)
        time.sleep(30)
    ready_raw = (WORK/'ready.json').read_bytes()
    ready = json.loads(ready_raw)
    check(ready['ready'] is True, 'Builder ready flag')
    print(json.dumps({'phase': 'independent_metadata_validation'}), flush=True)
    source = {r['id']: r for r in read_jsonl(ROOT/'final/json/all_questions_merged.jsonl')}
    portable = read_jsonl(OLD/'package/annotations/vqa.jsonl')
    old_manifest = read_jsonl(OLD/'native_package/provenance/original_images.sha256.jsonl')
    manifest = read_jsonl(PACKAGE/'provenance/original_images.sha256.jsonl')
    check(manifest == old_manifest, 'Original image manifest changed')
    by_path = {r['path']: r for r in manifest}
    by_sha = {r['sha256']: r for r in manifest}
    check(len(manifest) == len(by_path) == len(by_sha) == 854, 'Image manifest uniqueness')
    expected_questions = []
    for row in portable:
        original = source[row['question_id']]
        check(source_paths(original) == row['images'], 'Authoritative image order changed')
        for key in ('question', 'options', 'answer', 'task_type'):
            check(row[key] == original[key], 'Authoritative QA changed: '+key)
        check(row['reference_bbox'] == original.get('reference_bbox', []), 'Source bbox changed')
        check(row['answer_text'] == original['options'][original['answer']], 'Answer text changed')
        expected = {k: v for k, v in row.items() if k not in ('images', 'options')}
        expected['source_image_paths'] = row['images']
        expected['image_ids'] = [by_path[p]['sha256'] for p in row['images']]
        expected['options'] = {k: row['options'].get(k) for k in ('A', 'B', 'C', 'D')}
        expected_questions.append(expected)
    questions = pq.read_table(PACKAGE/'questions/unsplit-00000-of-00001.parquet').to_pylist()
    check(questions == expected_questions, 'Question table is not exact ordered source transformation')
    check(len(questions) == len({r['question_id'] for r in questions}) == 1563, 'Question ID uniqueness')
    check(set(source)-{r['question_id'] for r in questions} == {476, 496}, 'Excluded IDs changed')
    references = [ident for row in questions for ident in row['image_ids']]
    check(len(references) == 2571 and set(references) == set(by_sha), 'Reference closure')
    for row in questions:
        check(len(row['image_ids']) == len(row['source_image_paths']) == row['num_images'], 'Reference lengths')
    check([(r['question_id'], r['quality_flags']) for r in questions if r['quality_flags']]
          == [(597, ['duplicate_option_text'])], 'Quality flag preservation')
    shards = read_jsonl(PACKAGE/'provenance/image_shards.sha256.jsonl')
    index = read_jsonl(PACKAGE/'provenance/image_index.jsonl')
    check(len(shards) == ready['shards'], 'Shard manifest count')
    check({r['path'] for r in shards} == {str(p.relative_to(PACKAGE)) for p in (PACKAGE/'images').glob('*.parquet')},
          'Shard files/manifest membership mismatch')
    actual_index = []
    total_parquet = 0
    images_meta = []
    for shard in shards:
        path = PACKAGE/shard['path']
        check(path.stat().st_size == shard['size'], 'Shard file size mismatch')
        record = json.loads((WORK/'image_shards'/(path.stem.split('-')[1]+'.json')).read_text())
        check(record == shard, 'Builder journal/manifest mismatch')
        pf = pq.ParquetFile(path)
        check(pf.num_row_groups == pf.metadata.num_rows == shard['rows'], 'One image per row group')
        check(all(pf.metadata.row_group(i).num_rows == 1 for i in range(pf.num_row_groups)), 'Row group size')
        rows = pf.read(columns=['image_id', 'source_image_paths', 'sha256', 'width',
                                'height', 'byte_count', 'image.path']).to_pylist()
        check([r['image_id'] for r in rows] == shard['image_ids'], 'Image rows/manifest order')
        for i, row in enumerate(rows):
            expected = by_sha[row['image_id']]
            check(row['sha256'] == expected['sha256'], 'Image SHA/ID mismatch')
            check(row['source_image_paths'] == [expected['path']], 'Image source paths')
            check(row['byte_count'] == expected['size'], 'Image byte count')
            check(row['image']['path'] is None, 'Image embeds external path')
            original = ROOT/expected['path']
            st = original.stat()
            check(st.st_size == expected['size'] and st.st_mtime_ns == expected['mtime_ns'], 'Original file stat changed')
            with PILImage.open(original) as image:
                check(image.format == 'JPEG' and image.size == (row['width'], row['height']) == (12768, 9564), 'Original JPEG dimensions')
            actual_index.append({'image_id': row['image_id'],
                'source_image_paths': row['source_image_paths'], 'byte_count': row['byte_count'],
                'shard': shard['path'], 'row_in_shard': i,
                'row_in_images_dataset': len(actual_index)})
        images_meta.extend(rows)
        total_parquet += shard['size']
    check(len(images_meta) == len({r['image_id'] for r in images_meta}) == 854, 'Image row uniqueness')
    check(actual_index == index, 'Random-access image index mismatch')
    check(sum(r['byte_count'] for r in images_meta) == 87637348481, 'Unique original bytes total')
    check(total_parquet == ready['image_parquet_bytes'], 'Image Parquet bytes total')
    check(sum(p.stat().st_size for p in PACKAGE.rglob('*.parquet')) == ready['parquet_bytes'], 'Total Parquet bytes')
    build_validation = json.loads((PACKAGE/'provenance/build_validation.json').read_text())
    check(build_validation['status'] == 'passed' and build_validation['original_jpeg_sha256_before_write']
          and build_validation['original_jpeg_sha256_after_readback'], 'Builder full JPEG hash coverage')
    samples = []
    seen_tasks, seen_counts, seen_scenes = set(), set(), set()
    for row in questions:
        if row['task_type'] not in seen_tasks or row['num_images'] not in seen_counts or row['scene'] not in seen_scenes:
            samples.append(row)
            seen_tasks.add(row['task_type']); seen_counts.add(row['num_images']); seen_scenes.add(row['scene'])
    check(len(seen_tasks) == 8 and seen_counts == {1, 2, 3}, 'Sample task/image-count coverage')
    selected_ids = sorted({ident for row in samples for ident in row['image_ids']})
    image_index = {r['image_id']: r for r in index}
    sample_plan = {'question_ids': [r['question_id'] for r in samples],
        'image_ids': selected_ids,
        'shards': sorted({image_index[i]['shard'] for i in selected_ids})}
    write_json(WORK/'validation_cache/sample_plan.json', sample_plan)
    version_results = []
    for version in ('3.6.0', '5.0.0'):
        subprocess.run([sys.executable, __file__, '--version-validation', version], check=True)
        version_results.append(json.loads((WORK/'validation_cache'/('datasets_'+version+'_validation.json')).read_text()))
    check(version_results[0]['questions_digest_sha256'] == version_results[1]['questions_digest_sha256'],
          'Datasets versions disagree about question values')
    check((WORK/'ready.json').read_bytes() == ready_raw, 'Ready marker changed during validation')
    now = datetime.datetime.now(datetime.timezone.utc).isoformat()
    public = {'status': 'passed', 'validated_at_utc': now,
        'validation_kind': 'independent full metadata and source QA audit plus sampled embedded JPEG hashes',
        'questions': 1563, 'unique_original_images': 854, 'ordered_image_references': 2571,
        'unique_original_jpeg_bytes': 87637348481, 'image_parquet_files': len(shards),
        'image_parquet_bytes': total_parquet, 'parquet_bytes': ready['parquet_bytes'],
        'all_question_fields_equal_to_authoritative_source': True,
        'options_representation': 'Source option keys and values unchanged; absent C/D are nullable struct fields.',
        'all_ordered_image_ids_match_source_paths': True, 'all_image_references_resolve': True,
        'all_images_are_referenced': True, 'image_id_is_full_sha256': True,
        'image_rows_unique': True, 'one_original_image_per_row_group': True,
        'all_image_metadata_and_original_jpeg_headers_verified': True,
        'all_image_index_rows_verified': True, 'excluded_question_ids': [476, 496],
        'quality_flagged_question_ids': [597],
        'full_payload_validation_evidence': {
            'source': 'provenance/build_validation.json',
            'coverage': 'Builder hashes every source JPEG before writing and every embedded JPEG after reading back.',
            'independent_scope': 'This audit rechecks all metadata and source headers, and independently hashes sampled embedded JPEGs through both Datasets versions; it does not repeat a full 87 GB payload scan.'},
        'samples': {'question_ids': sample_plan['question_ids'], 'unique_images': len(selected_ids),
                    'tasks': sorted(seen_tasks), 'image_counts': sorted(seen_counts), 'scenes': sorted(seen_scenes)},
        'datasets_compatibility': version_results,
        'elapsed_seconds': round(time.monotonic()-started, 2)}
    check(not any(s in json.dumps(public) for s in ('/data1/', '/home/', '/Users/')), 'Absolute server path in public report')
    write_json(PACKAGE/'provenance/independent_validation.json', public)
    internal = dict(public, source_root=str(ROOT), package_root=str(PACKAGE),
                    validator_script=str(Path(__file__).resolve()))
    write_json(WORK/'independent_validation.json', internal)
    print(json.dumps({'phase': 'independent_validation_complete', 'status': 'passed',
                      'sample_questions': len(samples), 'sample_images': len(selected_ids),
                      'image_parquet_bytes': total_parquet}), flush=True)


if __name__ == '__main__':
    os.environ['HF_HUB_DISABLE_PROGRESS_BARS'] = '1'
    parser = argparse.ArgumentParser()
    parser.add_argument('--version-validation', choices=['3.6.0', '5.0.0'])
    args = parser.parse_args()
    if args.version_validation:
        version_validation(args.version_validation)
    else:
        try:
            main()
        except BaseException as exc:
            write_json(WORK/'independent_validation.json', {
                'status': 'failed', 'error_type': type(exc).__name__, 'error': str(exc)})
            raise
