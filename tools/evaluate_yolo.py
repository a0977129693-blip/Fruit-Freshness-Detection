from pathlib import Path
import json,time,sys,statistics,argparse
import numpy as np
from PIL import Image,ImageOps,ImageDraw,ImageFont
from ultralytics import YOLO
import torch
torch.set_num_threads(2)
BASE=Path(__file__).resolve().parents[1];ROOT=BASE
sys.path.insert(0,str(ROOT))
from core import features,predict,load_model,degrade,ZH
ART=ROOT/'results/yolo';ART.mkdir(parents=True,exist_ok=True)
ROWS=json.loads((ROOT/'data/manifest.json').read_text(encoding='utf-8'));IMS=np.load(ROOT/'data/images96.npz')['images']
IDS=[r['id'] for r in ROWS if r['split']=='test'];Y=np.array([ROWS[i]['target'] for i in IDS])
def classification(y,p):
    cm=np.zeros((6,7),int)
    for a,b in zip(y,p):cm[int(a),int(b) if b>=0 else 6]+=1
    tp=np.array([cm[i,i] for i in range(6)]);pr=np.divide(tp,cm[:,:6].sum(0),out=np.zeros(6,float),where=cm[:,:6].sum(0)>0);re=tp/cm.sum(1);f=np.divide(2*pr*re,pr+re,out=np.zeros(6,float),where=pr+re>0)
    return {'accuracy':float(tp.sum()/len(y)),'macro_precision':float(pr.mean()),'macro_recall':float(re.mean()),'macro_f1':float(f.mean()),'false_fresh_rate':float(cm[3:,:3].sum()/cm[3:].sum()),'reject_rate':float(cm[:,6].sum()/len(y)),'confusion_matrix':cm.tolist(),'per_class_f1':f.tolist(),'predictions':list(map(int,p))}
def annotate(im,res):
    im=im.copy();d=ImageDraw.Draw(im)
    for b in res.boxes:
        box=b.xyxy[0].cpu().tolist(); c=int(b.cls); score=float(b.conf)
        d.rectangle(box,outline=(20,145,70) if c<3 else (210,65,35),width=max(2,im.width//150));d.text((box[0]+2,box[1]+2),f'{res.names[c]} {score:.2f}',fill='black',stroke_width=1,stroke_fill='white')
    return im
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--runs-root',default='yolo_runs');ap.add_argument('--output-dir',default='results/yolo');args=ap.parse_args()
    global ART
    ART=ROOT/args.output_dir;ART.mkdir(parents=True,exist_ok=True)
    runs=[]
    conditions={'clean':(1,0),'brightness_0.5':(.5,0),'blur_3':(1,3),'combined':(.5,3)}
    for seed in [42,43,44]:
        weight=ROOT/args.runs_root/f'detect_{seed}/weights/best.pt'
        if not weight.exists() or not (weight.parent.parent/'training_walltime.json').exists():continue
        model=YOLO(str(weight)); val=model.val(data=str(ROOT/'yolo_data/data.yaml'),split='test',imgsz=224,batch=4,device='cpu',workers=0,plots=True,project=str(ART),name=f'test_{seed}',exist_ok=True,verbose=False)
        run={'seed':seed,'weight':str(weight.relative_to(ROOT)),'detection':{k:float(v) for k,v in val.results_dict.items()},'test':{}}
        run['per_class_ap50']=val.box.ap50.tolist()
        run['per_class_ap']=val.box.ap.tolist()
        run['model_mb']=weight.stat().st_size/1e6
        for name,(alpha,sigma) in conditions.items():
            ims=[Image.fromarray(degrade(np.asarray(ImageOps.pad(Image.fromarray(IMS[i]),(224,224),method=Image.Resampling.BILINEAR,color=(114,114,114))),alpha,sigma*224/96)) for i in IDS]
            outputs=model.predict(ims,imgsz=224,batch=16,conf=.25,iou=.5,agnostic_nms=True,device='cpu',verbose=False)
            ps=[int(o.boxes.cls[o.boxes.conf.argmax()]) if len(o.boxes) else -1 for o in outputs]
            run['test'][name]=classification(Y,ps)
        # Already seen diagnostic cases: excluded from all training/selection, not a field benchmark.
        run['diagnostic']=[]
        for n,target in [(1,0),(2,3)]:
            im=ImageOps.exif_transpose(Image.open(ROOT/'diagnostics'/f'images ({n}).jfif')).convert('RGB')
            im=ImageOps.pad(im,(224,224),method=Image.Resampling.BILINEAR,color=(114,114,114))
            out=model.predict(im,imgsz=224,conf=.25,iou=.5,agnostic_nms=True,device='cpu',verbose=False)[0]
            pred=int(out.boxes.cls[out.boxes.conf.argmax()]) if len(out.boxes) else -1
            run['diagnostic'].append({'file':f'images ({n}).jfif','target':target,'prediction':pred,'boxes':out.boxes.data.cpu().tolist()})
            if seed==42:annotate(im,out).save(ART/f'diagnostic_{n}.jpg')
        if seed==42:
            times=[]
            for i in IDS[:30]:
                im=Image.fromarray(IMS[i]);t=time.perf_counter();model.predict(im,imgsz=224,conf=.25,device='cpu',verbose=False);times.append((time.perf_counter()-t)*1000)
            run['latency_cpu_ms']={'n':30,'mean':statistics.mean(times),'p95':float(np.percentile(times,95)),'scope':'PIL RGB input to detection result; excludes HTTP/upload/render; CPU warmed'}
        runs.append(run)
        (ART/'evaluation.json').write_text(json.dumps({'runs':runs,'annotation_limitation':'AP refers to automatically proposed boxes visually reviewed by AI, not independent human ground truth. Single box covers a fruit or same-class fruit group.','external_limitation':'Two user-provided diagnostic images already examined; no independent field accuracy claim.'},ensure_ascii=False,indent=2),encoding='utf-8')
        print('EVALUATED',seed,run['detection'],run['test']['clean']['macro_f1'],run['diagnostic'],flush=True)
if __name__=='__main__':main()
