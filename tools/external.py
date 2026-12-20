from pathlib import Path
import sys,json,hashlib,csv
from PIL import Image,ImageOps
import numpy as np
r=Path(__file__).resolve().parents[1];sys.path.insert(0,str(r))
from app import infer,IMAGES,ZH
src=r/'external'
records=json.loads((src/'sources.json').read_text(encoding='utf8'))
cache={hashlib.sha256(x.tobytes()).hexdigest() for x in IMAGES}
for a in records:
 f=src/a['file'];assert hashlib.sha256(f.read_bytes()).hexdigest()==a['sha256']
 with Image.open(f) as im:rgb=ImageOps.exif_transpose(im).convert('RGB')
 assert hashlib.sha256(rgb.resize((96,96),Image.Resampling.BILINEAR).tobytes()).hexdigest() not in cache
 rgb.thumbnail((1600,1600),Image.Resampling.BILINEAR)
 o=infer(np.asarray(rgb));a.update(label=ZH[a['ref']],YOLO=o['original_decision'],MLP=o['baseline_decision'],boxes=len(o['detections']))
 print(a['file'],a['label'],a['YOLO'],a['MLP'],a['boxes'])
for key in ['YOLO','MLP']:print(key,sum(v[key]==v['label'] for v in records))
with (r/'results/external.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.DictWriter(f,fieldnames=records[0]);w.writeheader();w.writerows(records)

import os
with Image.open(src/'opencv.jpg') as im:rgb=ImageOps.exif_transpose(im).convert('RGB')
rgb.thumbnail((1600,1600),Image.Resampling.BILINEAR)
check={}
for alpha,sigma in [(1,0),(.5,3)]:
 o=infer(np.asarray(rgb),alpha,sigma)
 check[str(alpha)]={k:o[k] for k in ['decision','detections','alpha','sigma']}
 print(o['decision'],len(o['detections']),max(o['changed']))
 (r/'results'/('opencv_'+str(alpha)+'.png')).write_bytes(__import__('base64').b64decode(o['image'].split(',')[-1]))
(r/'results/opencv.json').write_text(json.dumps(check,ensure_ascii=False,indent=2),encoding='utf8')

