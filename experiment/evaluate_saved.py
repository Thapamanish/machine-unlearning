"""Audit saved checkpoints on validation, or evaluate a previously sealed list on test."""
import argparse
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'scripts'), str(ROOT/'upstream/MachineUnlearning'), str(ROOT)]
os.environ.setdefault('TF_DETERMINISTIC_OPS','1')
os.environ.setdefault('MPLBACKEND','Agg')
import numpy as np
import tensorflow as tf
from tf_runtime import configure
from experiment.evaluation_metrics import classification
from Applications.Poisoning.model import get_VGG_CIFAR10

PIN='10fadb2dc1ac0128b56b4450907c4affb508a8f2'
CIFAR_SHA='6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce'
EXPECTED=ROOT/'configs/audit/expected.json'
METHODS={'poisoned','retraining','fine_tuning','random','class_aware'}

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def within(path):
    p=(ROOT/path).resolve()
    if not p.is_relative_to((ROOT/'runs').resolve()): raise ValueError('Artifact path outside runs')
    return p

def upstream_check():
    up=ROOT/'upstream/MachineUnlearning'
    rev=subprocess.check_output(['git','-C',str(up),'rev-parse','HEAD'],text=True).strip()
    if rev!=PIN or subprocess.check_output(['git','-C',str(up),'status','--porcelain'],text=True).strip(): raise ValueError('Unexpected/modified upstream')

def load_batch(archive, name):
    # Pickle is loaded only from the exact official archive, after SHA-256 verification.
    member=archive.getmember('cifar-10-batches-py/'+name)
    with archive.extractfile(member) as f: data=pickle.load(io.BytesIO(f.read()),encoding='bytes')
    x=np.asarray(data[b'data'],dtype=np.uint8).reshape(-1,3,32,32).transpose(0,2,3,1)
    y=np.asarray(data[b'labels'],dtype=np.int64)
    return x,y

def dataset(archive_path, part):
    if not archive_path.is_file() or sha(archive_path)!=CIFAR_SHA: raise ValueError('Missing CIFAR archive or SHA-256 mismatch')
    with tarfile.open(archive_path,'r:gz') as tar:
        batches=[load_batch(tar,f'data_batch_{i}') for i in range(1,6)] if part=='validation' else [load_batch(tar,'test_batch')]
    x=np.concatenate([b[0] for b in batches]);y=np.concatenate([b[1] for b in batches])
    expected=50000 if part=='validation' else 10000
    if len(y)!=expected or np.bincount(y,minlength=10).tolist()!=[expected//10]*10: raise ValueError('Unexpected dataset size/class counts')
    return x,y

def entries_check(entries):
    ids=[e['id'] for e in entries]
    expected={f'{c}_{r}_{s}' for c in ('balanced','imbalanced') for r in (10,50) for s in (42,43,44,45)}
    if len(ids)!=16 or len(set(ids))!=16 or set(ids)!=expected: raise ValueError('Unexpected/duplicate experiment IDs')
    paths=[]
    for e in entries:
        if e['id']!=f"{e['condition']}_{e['rate']}_{e['seed']}" or e['config']['epochs']!=20: raise ValueError('Invalid entry identity/config')
        if {m['method'] for m in e['models']}!=METHODS or len(e['models'])!=5: raise ValueError('Missing/duplicate methods')
        paths.extend(m['path'] for m in e['models'])
    if len(paths)!=len(set(paths)): raise ValueError('Duplicate checkpoint paths')

def audit(output, archive_path):
    upstream_check(); definition=json.loads(EXPECTED.read_text());entries=definition['entries'];entries_check(entries)
    runtime=configure(); tf.keras.utils.set_random_seed(42)
    images,labels=dataset(archive_path,'validation'); checked=[]; failures=[]
    for entry in entries:
        try:
            manifest=within(entry['manifest'])
            if sha(manifest)!=entry['manifest_sha256']: raise ValueError('Manifest SHA mismatch')
            d=np.load(manifest,allow_pickle=False);train=d['train_ids'];val=d['validation_ids'];clean=d['clean_labels'];poisoned=d['poisoned_labels'];flips=d['poison_local_ids']; c=entry['config']
            if len(np.unique(train))!=len(train) or len(np.unique(val))!=len(val) or np.intersect1d(train,val).size: raise ValueError('Invalid split')
            if np.any(train<0) or np.any(train>=50000) or np.any(val<0) or np.any(val>=50000): raise ValueError('Out-of-range train/validation index')
            if not np.array_equal(labels[train],clean) or not np.array_equal(np.sort(np.flatnonzero(clean!=poisoned)),np.sort(flips)): raise ValueError('Labels/poison mismatch')
            if len(np.unique(flips))!=c['poison_count'] or not np.all(clean[flips]==3) or not np.all(poisoned[flips]==5): raise ValueError('Unexpected poison count or target')
            counts=np.bincount(clean,minlength=10); expected_target=c['train_target_balanced'] if entry['condition']=='balanced' else c['train_target_imbalanced']
            if counts.tolist()!=[expected_target if i==3 else c['train_per_majority_class'] for i in range(10)] or np.bincount(labels[val],minlength=10).tolist()!=[c['validation_per_class']]*10: raise ValueError('Unexpected class counts')
            model=get_VGG_CIFAR10(lr_init=c['learning_rate'],dense_units=c['dense_units'])
            models=[]
            for item in entry['models']:
                path=within(item['path'])
                if sha(path)!=item['sha256']: raise ValueError(item['method']+' checkpoint SHA mismatch')
                model.load_weights(str(path))
                pred=model.predict(images[val].astype('float32'),batch_size=128,verbose=0).argmax(1)
                metrics=classification(labels[val],pred)
                if metrics['confusion_matrix']!=item['validation']['confusion_matrix']: raise ValueError(item['method']+' validation confusion mismatch')
                models.append({'method':item['method'],'path':item['path'],'sha256':item['sha256'],'validation':metrics})
            checked.append({'id':entry['id'],'condition':entry['condition'],'rate':entry['rate'],'seed':entry['seed'],'manifest':entry['manifest'],'manifest_sha256':entry['manifest_sha256'],'config':c,'models':models})
            print('PASS',entry['id'],flush=True)
            tf.keras.backend.clear_session()
        except Exception as exc:
            failures.append({'id':entry['id'],'error':type(exc).__name__+': '+str(exc)})
            print('FAIL',entry['id'],failures[-1]['error'],flush=True)
            tf.keras.backend.clear_session()
    result={'status':'passed' if len(checked)==16 and not failures else 'failed','checked_sets':len(checked),'checked_models':sum(len(x['models']) for x in checked),'failures':failures,'archive_sha256':CIFAR_SHA,'expected_sha256':sha(EXPECTED),'evaluator_sha256':sha(Path(__file__)),'metrics_code_sha256':sha(ROOT/'experiment/evaluation_metrics.py'),'upstream_commit':PIN,'runtime':runtime,'timestamp_utc':datetime.now(timezone.utc).isoformat(),'test_evaluated':False,'entries':checked}
    output.mkdir(parents=True,exist_ok=False)
    (output/'metrics_audit.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('entries','runtime')},indent=2))
    if failures: raise SystemExit(1)

def final_test(seal, output, archive_path):
    audit_record=json.loads(seal.read_text())
    if audit_record['status']!='passed' or audit_record['checked_sets']!=16 or audit_record['checked_models']!=80 or audit_record['test_evaluated']: raise ValueError('Validation audit not passed')
    if audit_record['expected_sha256']!=sha(EXPECTED) or audit_record['evaluator_sha256']!=sha(Path(__file__)) or audit_record['metrics_code_sha256']!=sha(ROOT/'experiment/evaluation_metrics.py'): raise ValueError('Evaluator/definition changed after audit')
    if audit_record['archive_sha256']!=CIFAR_SHA: raise ValueError('Unexpected sealed dataset')
    entries_check(audit_record['entries']); upstream_check()
    for e in audit_record['entries']:
        if sha(within(e['manifest']))!=e['manifest_sha256']: raise ValueError('Manifest changed since audit')
        for m in e['models']:
            if sha(within(m['path']))!=m['sha256']: raise ValueError('Checkpoint changed since audit')
    # Exclusive creation prevents accidental reruns into the same output folder.
    output.mkdir(parents=True,exist_ok=False)
    runtime=configure(); tf.keras.utils.set_random_seed(42)
    images,labels=dataset(archive_path,'test')
    rows=[]
    for e in audit_record['entries']:
        model=get_VGG_CIFAR10(lr_init=e['config']['learning_rate'],dense_units=e['config']['dense_units'])
        for item in e['models']:
            model.load_weights(str(within(item['path'])))
            predictions=model.predict(images.astype('float32'),batch_size=128,verbose=0).argmax(1)
            result=classification(labels,predictions)
            rows.append({'id':e['id'],'method':item['method'],'checkpoint_sha256':item['sha256'],'metrics':result,'predictions':predictions.tolist()})
        tf.keras.backend.clear_session()
    result={'status':'completed','audit_sha256':sha(seal),'archive_sha256':CIFAR_SHA,'timestamp_utc':datetime.now(timezone.utc).isoformat(),'runtime':runtime,'same_test_examples_across_seeds':True,'results':rows}
    (output/'metrics_test.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--phase',choices=['validation-audit','final-test'],required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--seal',type=Path)
    p.add_argument('--archive',type=Path,default=Path.home()/'.keras/datasets/cifar-10-batches-py.tar.gz')
    a=p.parse_args()
    if a.phase=='validation-audit':audit(a.output,a.archive)
    else:
        if not a.seal: p.error('--seal required for final-test')
        final_test(a.seal,a.output,a.archive)
if __name__=='__main__': main()
