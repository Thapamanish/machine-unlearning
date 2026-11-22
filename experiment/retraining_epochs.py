"""Validation learning curve for corrected-data retraining; no test evaluation."""
import argparse, hashlib, json, os, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'upstream/MachineUnlearning'))
os.environ.setdefault('TF_DETERMINISTIC_OPS', '1')
import numpy as np
import tensorflow as tf
from tf_runtime import configure
from Applications.Poisoning.model import get_VGG_CIFAR10

p=argparse.ArgumentParser(); p.add_argument('--source', type=Path, required=True); p.add_argument('--output', type=Path, required=True); p.add_argument('--epochs', type=int, default=20); a=p.parse_args()
prior=json.loads((a.source/'metrics.json').read_text()); c=prior['config']; seed=prior['seed']
manifest=a.source/'manifest.npz'
if hashlib.sha256(manifest.read_bytes()).hexdigest()!=prior['manifest_sha256']: raise ValueError('Manifest mismatch')
a.output.mkdir(parents=True, exist_ok=False); configure(); tf.keras.utils.set_random_seed(seed)
d=np.load(manifest,allow_pickle=False); train=d['train_ids']; val=d['validation_ids']; clean=d['clean_labels']
(images, labels), test=tf.keras.datasets.cifar10.load_data(); del test; labels=labels.reshape(-1)
assert np.array_equal(labels[train],clean) and not np.intersect1d(train,val).size
x=images[train].astype('float32'); vx=images[val].astype('float32'); vy=labels[val]; y=tf.keras.utils.to_categorical(clean,10)
class ValidationRecall(tf.keras.callbacks.Callback):
 def __init__(self): super().__init__(); self.rows=[]
 def on_epoch_end(self, epoch, logs=None):
  pred=self.model.predict(vx,batch_size=128,verbose=0).argmax(1); cm=np.zeros((10,10),dtype=int); np.add.at(cm,(vy,pred),1); recall=cm.diagonal()/cm.sum(1)
  self.rows.append({'epoch':epoch+1,'cat_recall':float(recall[c['target_class']]),'macro_recall':float(recall.mean()),'accuracy':float(np.mean(pred==vy)),'loss':float(logs['loss'])})
  print('validation_epoch',json.dumps(self.rows[-1]),flush=True)
callback=ValidationRecall(); model=get_VGG_CIFAR10(lr_init=c['learning_rate'],dense_units=c['dense_units']); start=time.perf_counter()
model.fit(x,y,epochs=a.epochs,batch_size=c['training_batch_size'],callbacks=[callback],verbose=2)
result={'status':'completed','condition':prior['condition'],'seed':seed,'source_manifest_sha256':prior['manifest_sha256'],'epochs':a.epochs,'validation_curve':callback.rows,'wall_seconds_including_validation':time.perf_counter()-start,'final_test_evaluated':False,'limitations':['validation examined each epoch','one seed per condition','not a convergence proof']}
(a.output/'metrics.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
