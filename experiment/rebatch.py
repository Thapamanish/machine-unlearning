"""Compare two repair samplers from a previously saved poisoned checkpoint."""
import argparse, hashlib, json, os, subprocess, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'upstream/MachineUnlearning'),str(ROOT)]
os.environ.setdefault('TF_DETERMINISTIC_OPS','1'); os.environ.setdefault('MPLBACKEND','Agg')
import numpy as np
import tensorflow as tf
from tf_runtime import configure
from Applications.Poisoning.model import get_VGG_CIFAR10
from Applications.Poisoning.unlearn.core import approx_retraining
from experiment.sampling import select
PIN='10fadb2dc1ac0128b56b4450907c4affb508a8f2'
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--batch-size',type=int,default=32);p.add_argument('--rounds',type=int,default=2);a=p.parse_args()
if a.batch_size<=0 or a.rounds<=0: raise ValueError('Invalid budget')
prior=json.loads((a.source/'metrics.json').read_text()); c=prior['config']; seed=prior['seed']
up=ROOT/'upstream/MachineUnlearning'
if prior['status']!='completed' or prior['upstream_commit']!=PIN or subprocess.check_output(['git','-C',str(up),'rev-parse','HEAD'],text=True).strip()!=PIN or subprocess.check_output(['git','-C',str(up),'status','--porcelain'],text=True).strip(): raise ValueError('Unexpected upstream or source')
manifest=a.source/'manifest.npz'; checkpoint=a.source/'poisoned.weights.h5'
if sha(manifest)!=prior['manifest_sha256']: raise ValueError('Manifest hash mismatch')
ckpt_sha=sha(checkpoint); d=np.load(manifest,allow_pickle=False); train=d['train_ids']; val=d['validation_ids']; clean=d['clean_labels']; poisoned=d['poisoned_labels']; flips=d['poison_local_ids']
if len(np.unique(train))!=len(train) or len(np.unique(val))!=len(val) or np.intersect1d(train,val).size or not np.array_equal(np.sort(np.flatnonzero(clean!=poisoned)),np.sort(flips)): raise ValueError('Invalid split or poison indices')
a.output.mkdir(parents=True,exist_ok=False); runtime=configure();tf.keras.utils.set_random_seed(seed)
(images,labels),test=tf.keras.datasets.cifar10.load_data();del test;labels=labels.reshape(-1)
if not np.array_equal(labels[train],clean): raise ValueError('Training labels mismatch')
x=images[train].astype('float32');vx=images[val].astype('float32');vy=labels[val];y=tf.keras.utils.to_categorical(clean,10)
model=get_VGG_CIFAR10(lr_init=c['learning_rate'],dense_units=c['dense_units']);model.load_weights(str(checkpoint));initial=model.get_weights()
def evaluate():
 pred=model.predict(vx,batch_size=128,verbose=0).argmax(1);cm=np.zeros((10,10),dtype=int);np.add.at(cm,(vy,pred),1);recall=cm.diagonal()/cm.sum(axis=1)
 return {'accuracy':float(np.mean(pred==vy)),'macro_recall':float(recall.mean()),'target_recall':float(recall[c['target_class']]),'per_class_recall':recall.tolist(),'confusion_matrix':cm.tolist()}
before=evaluate()
if before['confusion_matrix']!=prior['results']['poisoned']['confusion_matrix']: raise ValueError('Checkpoint does not reproduce source validation')
result={'status':'completed','sampler_version':'minimum_fraction_v1','condition':prior['condition'],'seed':seed,'config':c,'budget':{'batch_size':a.batch_size,'rounds':a.rounds,'maximum_draws':a.batch_size*a.rounds},'source_manifest_sha256':sha(manifest),'source_checkpoint_sha256':ckpt_sha,'source_validation_matches':True,'upstream_commit':PIN,'runtime':runtime,'poisoned':before,'methods':{}}
for mode in ['random','class_aware']:
 model.set_weights(initial);trace=[];draws=[];start=time.perf_counter()
 for step in range(a.rounds):
  pred=model.predict(x,batch_size=128,verbose=0).argmax(1);errors=np.flatnonzero(pred!=clean)
  selected=select(errors.tolist(),clean,a.batch_size,c['target_class'],c['target_fraction'],seed*1000+step,mode=='class_aware')
  if not selected: trace.append({'round':step+1,'pool':0,'draws':0});break
  old=tf.keras.utils.to_categorical(pred[selected],10)
  weights,diverged=approx_retraining(model,tf.constant(x[selected]),tf.constant(old),tf.constant(x[selected]),tf.constant(y[selected]),order=1,tau=c['tau'])
  if diverged or not all(np.isfinite(w).all() for w in weights): raise RuntimeError('Diverged')
  model.set_weights(weights);draws.extend(selected)
  trace.append({'round':step+1,'pool':int(len(errors)),'draws':len(selected),'target_draws':int(np.sum(clean[selected]==c['target_class'])),'indices':selected})
 elapsed=time.perf_counter()-start;out=a.output/(mode+'.weights.h5');model.save_weights(str(out))
 result['methods'][mode]={'validation':evaluate(),'trace':trace,'total_draws':len(draws),'unique_draws':len(set(draws)),'repair_seconds':elapsed,'checkpoint_sha256':sha(out)}
result['limitations']=['validation selected training schedule','two-round upper bound; actual counts may differ','not certified forgetting','timing sensitive to method order']
(a.output/'metrics.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print(json.dumps(result,indent=2))
