import os,sys,json,time
from pathlib import Path
os.environ['OPENBLAS_NUM_THREADS']='2'
r=Path(__file__).resolve().parents[1];sys.path.insert(0,str(r))
import numpy as np
from PIL import Image,ImageOps
from core import load_model,features,predict
from detection_backend import MODEL
rows=json.loads((r/'data/manifest.json').read_text(encoding='utf8'));ims=np.load(r/'data/images96.npz')['images']
imgs=[Image.fromarray(ims[x['id']]) for x in rows if x['split']=='test']
def run(im):
 if name=='YOLO':
  a=ImageOps.pad(im,(224,224),method=Image.Resampling.BILINEAR,color=(114,114,114))
  o=MODEL.predict(a,imgsz=224,conf=.25,iou=.5,agnostic_nms=True,device='cpu',verbose=False)[0]
  return int(o.boxes.cls[o.boxes.conf.argmax()]) if len(o.boxes) else -1
 a=np.asarray(im.resize((96,96),Image.Resampling.BILINEAR))
 return int(predict(m,features(a)[None,:])[0].argmax())
data={}
for name,file in zip(['GNB','Softmax','MLP','YOLO'],['gnb.npz','Softmax_42.npz','MLP_both_42.npz','yolo/deployed.pt']):
 path=r/'results'/file
 if name!='YOLO':m=load_model(path)
 for im in imgs[:10]:run(im)
 ms=[];pred=[]
 for im in imgs:
  t=time.perf_counter();pred.append(run(im));ms.append((time.perf_counter()-t)*1000)
 print(name,np.mean(ms),1000/np.mean(ms),path.stat().st_size,flush=True)
 data[name]=dict(mean=float(np.mean(ms)),fps=1000/float(np.mean(ms)),mb=path.stat().st_size/1e6,pred=pred,ms=ms)
(r/'results/benchmark.json').write_text(json.dumps(data))
