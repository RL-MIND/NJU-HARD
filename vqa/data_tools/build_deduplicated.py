#!/usr/bin/env python3
"""Build an HF-native image table plus lossless ordered VQA references."""
import concurrent.futures
import hashlib
import io
import json
import os
import shutil
import time
from pathlib import Path

OLD = Path('/data1/yunkai/zhumeiyi/HARD/hub_upload_20260916')
WORK = Path('/data1/yunkai/zhumeiyi/HARD/hub_deduplicated_20260916')
PACKAGE = WORK/'package'
SOURCE = OLD/'package'
MAX_IMAGE_BYTES = 512*1024*1024

def atomic_json(path, data):
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(data,indent=2,ensure_ascii=False))
    tmp.replace(path)

def sha_file(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda:stream.read(8*1024*1024),b''):
            h.update(chunk)
    return h.hexdigest()

def compatible(table):
    metadata=dict(table.schema.metadata or {})
    hf=json.loads(metadata[b'huggingface'])
    def convert(value):
        if isinstance(value,dict):
            return {k:('Sequence' if k=='_type' and v=='List' else convert(v)) for k,v in value.items()}
        if isinstance(value,list):return [convert(v) for v in value]
        return value
    metadata[b'huggingface']=json.dumps(convert(hf)).encode()
    return table.replace_schema_metadata(metadata)

def image_features():
    from datasets import Features,Image,Sequence,Value
    return Features({'image_id':Value('string'),'image':Image(),
      'source_image_paths':Sequence(Value('string')),'sha256':Value('string'),
      'width':Value('int32'),'height':Value('int32'),'byte_count':Value('int64')})

def question_features():
    from datasets import Features,Sequence,Value
    return Features({'question_id':Value('int32'),'image_ids':Sequence(Value('string')),
      'source_image_paths':Sequence(Value('string')),'num_images':Value('int32'),
      'task_type':Value('string'),'question':Value('string'),
      'options':{k:Value('string') for k in ['A','B','C','D']},
      'answer':Value('string'),'answer_text':Value('string'),
      'reference_bbox':Sequence(Value('int64')),'scene':Value('string'),
      'sequence':Value('string'),'quality_flags':Sequence(Value('string'))})

def build_shard(job):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from PIL import Image as PILImage
    PILImage.MAX_IMAGE_PIXELS=None
    number,total,items=job
    relative=f'images/unsplit-{number:05d}-of-{total:05d}.parquet'
    dest=PACKAGE/relative
    record_path=WORK/'image_shards'/f'{number:05d}.json'
    if dest.exists() and record_path.exists():
        record=json.loads(record_path.read_text())
        if dest.stat().st_size==record['size'] and sha_file(dest)==record['sha256']:
            return record
    rows=[]
    for item in items:
        path=SOURCE/item['source_image_paths'][0]
        stat=path.stat()
        assert stat.st_size==item['size'] and stat.st_mtime_ns==item['mtime_ns']
        raw=path.read_bytes()
        assert hashlib.sha256(raw).hexdigest()==item['image_id']
        with PILImage.open(io.BytesIO(raw)) as im:
            width,height=im.size
            assert im.format=='JPEG'
        assert (width,height)==(12768,9564)
        rows.append({'image_id':item['image_id'],'image':{'bytes':raw,'path':None},
          'source_image_paths':item['source_image_paths'],'sha256':item['image_id'],
          'width':width,'height':height,'byte_count':len(raw)})
    table=pa.Table.from_pylist(rows,schema=image_features().arrow_schema)
    temp=dest.with_suffix('.parquet.tmp')
    pq.write_table(compatible(table),temp,compression='zstd',compression_level=1,
                   use_dictionary=False,row_group_size=1)
    # Re-read every embedded original; validate identity, exact bytes, and ordering.
    decoded=pq.read_table(temp).to_pylist()
    assert len(decoded)==len(items)
    for actual,expected in zip(decoded,items):
        assert actual['image_id']==expected['image_id']
        assert actual['source_image_paths']==expected['source_image_paths']
        assert actual['image']['path'] is None
        assert len(actual['image']['bytes'])==expected['size']
        assert hashlib.sha256(actual['image']['bytes']).hexdigest()==expected['image_id']
    digest=sha_file(temp)
    temp.replace(dest)
    record={'path':relative,'size':dest.stat().st_size,'sha256':digest,
            'rows':len(rows),'image_ids':[r['image_id'] for r in rows]}
    atomic_json(record_path,record)
    return record

def main():
    import pyarrow as pa
    import pyarrow.parquet as pq
    os.environ['HF_HUB_DISABLE_PROGRESS_BARS']='1'
    for name in ['images','questions','preview','provenance']:(PACKAGE/name).mkdir(parents=True,exist_ok=True)
    (WORK/'image_shards').mkdir(parents=True,exist_ok=True)
    source_rows=[json.loads(s) for s in (SOURCE/'annotations/vqa.jsonl').read_text().splitlines()]
    manifest=[json.loads(s) for s in (SOURCE/'manifests/images.sha256.jsonl').read_text().splitlines()]
    by_path={r['path']:r for r in manifest}
    used={p for r in source_rows for p in r['images']}
    assert len(source_rows)==1563 and len(by_path)==854 and used==set(by_path)
    by_sha={}
    for record in manifest:
        ident=record['sha256']
        if ident not in by_sha:
            by_sha[ident]={'image_id':ident,'size':record['size'],
                          'mtime_ns':record['mtime_ns'],'source_image_paths':[]}
        assert by_sha[ident]['size']==record['size']
        by_sha[ident]['source_image_paths'].append(record['path'])
    for item in by_sha.values():item['source_image_paths'].sort()
    assert len(by_sha)==854
    images=sorted(by_sha.values(),key=lambda x:x['source_image_paths'][0])
    questions=[]
    for source in source_rows:
        row={k:source[k] for k in question_features() if k not in ['image_ids','source_image_paths','options']}
        row.update(image_ids=[by_path[p]['sha256'] for p in source['images']],
                   source_image_paths=source['images'],
                   options={k:source['options'].get(k) for k in ['A','B','C','D']})
        assert len(row['image_ids'])==row['num_images']
        questions.append(row)
    assert sum(len(r['image_ids']) for r in questions)==2571
    assert {i for r in questions for i in r['image_ids']}==set(by_sha)
    qpath=PACKAGE/'questions/unsplit-00000-of-00001.parquet'
    pq.write_table(compatible(pa.Table.from_pylist(questions,schema=question_features().arrow_schema)),
                   qpath,compression='zstd',row_group_size=128)
    assert pq.read_table(qpath).to_pylist()==questions
    preview=pq.read_table(OLD/'native_package/preview/vqa_preview.parquet')
    by_question={q['question_id']:q for q in questions}
    preview=preview.append_column('image_ids',pa.array(
        [by_question[i]['image_ids'] for i in preview.column('question_id').to_pylist()],
        type=pa.list_(pa.string())))
    meta=dict(preview.schema.metadata or {})
    hf=json.loads(meta[b'huggingface'])
    hf['info']['features']['image_ids']={'feature':{'dtype':'string','_type':'Value'},'_type':'Sequence'}
    meta[b'huggingface']=json.dumps(hf).encode()
    preview=compatible(preview.replace_schema_metadata(meta))
    pq.write_table(preview,PACKAGE/'preview/vqa_preview.parquet',compression='zstd')
    shutil.copy2(SOURCE/'annotations/rejected.jsonl',PACKAGE/'provenance/excluded_records.jsonl')
    shutil.copy2(SOURCE/'manifests/images.sha256.jsonl',PACKAGE/'provenance/original_images.sha256.jsonl')
    (PACKAGE/'.gitattributes').write_text('*.parquet filter=lfs diff=lfs merge=lfs -text\n')
    groups=[];current=[];size=0
    for item in images:
        if current and size+item['size']>MAX_IMAGE_BYTES:
            groups.append(current);current=[];size=0
        current.append(item);size+=item['size']
    if current:groups.append(current)
    plan={'shards':len(groups),'questions':len(questions),'images':len(images),
          'image_bytes':sum(i['size'] for i in images),'image_references':2571,
          'files':[f'images/unsplit-{i:05d}-of-{len(groups):05d}.parquet' for i in range(len(groups))]}
    assert plan['image_bytes']==87637348481
    atomic_json(WORK/'plan.json',plan)
    index=[];global_row=0
    for shard,group in enumerate(groups):
        for row,item in enumerate(group):
            index.append({'image_id':item['image_id'],'source_image_paths':item['source_image_paths'],
              'byte_count':item['size'],'shard':plan['files'][shard],
              'row_in_shard':row,'row_in_images_dataset':global_row})
            global_row+=1
    (PACKAGE/'provenance/image_index.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in index))
    reports=[];started=time.monotonic()
    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as pool:
        futures=[pool.submit(build_shard,(i,len(groups),g)) for i,g in enumerate(groups)]
        for future in concurrent.futures.as_completed(futures):
            reports.append(future.result())
            status={'phase':'building','completed_shards':len(reports),'total_shards':len(groups),
              'completed_bytes':sum(r['size'] for r in reports),'elapsed_seconds':round(time.monotonic()-started,1)}
            atomic_json(WORK/'build_status.json',status)
            print(json.dumps(status),flush=True)
    reports.sort(key=lambda r:r['path'])
    assert sum(r['rows'] for r in reports)==854
    assert [i for r in reports for i in r['image_ids']]==[i['image_id'] for i in images]
    (PACKAGE/'provenance/image_shards.sha256.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in reports))
    stats={'questions':1563,'images':854,'image_references':2571,'source_images':3549,
      'image_bytes':plan['image_bytes'],'shards':plan['shards'],
      'image_parquet_bytes':sum(r['size'] for r in reports),
      'parquet_bytes':sum(p.stat().st_size for p in PACKAGE.rglob('*.parquet')),
      'split':'unsplit','format':'Hugging Face native Parquet questions and deduplicated Image table',
      'image_id':'SHA-256 of the complete original JPEG bytes',
      'deduplication':'Each unique original JPEG is embedded exactly once in the images table.',
      'serialized_sequence_feature':'Sequence (compatible with Datasets 3.6 and newer)',
      'excluded_ids':[476,496],'quality_flagged_ids':[597],
      'tasks':json.loads((SOURCE/'statistics.json').read_text())['tasks']}
    atomic_json(PACKAGE/'statistics.json',stats)
    validation={'status':'passed','questions':1563,'images':854,'ordered_image_references':2571,
      'all_images_referenced':True,'all_references_resolve':True,'original_jpeg_sha256_before_write':True,
      'original_jpeg_sha256_after_readback':True,'source_jpeg_bytes_preserved':True,
      'question_metadata_roundtrip_identical':True,'image_row_group_size':1}
    atomic_json(PACKAGE/'provenance/build_validation.json',validation)
    atomic_json(WORK/'ready.json',{'ready':True,**stats})
    atomic_json(WORK/'build_status.json',{'phase':'complete','completed_shards':len(reports),
      'total_shards':len(reports),'completed_bytes':stats['image_parquet_bytes'],
      'elapsed_seconds':round(time.monotonic()-started,1)})
    print(json.dumps({'phase':'complete',**stats}),flush=True)

if __name__=='__main__':main()
