"""Train actual six-class YOLO detection; source split retained, external examples excluded."""
from pathlib import Path
import argparse,json,time,os
os.environ['YOLO_AUTOINSTALL']='false'
from ultralytics import YOLO
import torch

BASE=Path(__file__).resolve().parents[1]
ROOT=BASE
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--seeds',default='42,43,44');ap.add_argument('--epochs',type=int,default=35);ap.add_argument('--runs-root',default='yolo_runs');args=ap.parse_args()
    torch.set_num_threads(6)
    print('TORCH',torch.__version__,'CUDA',torch.cuda.is_available(),flush=True)
    for seed in map(int,args.seeds.split(',')):
        output=ROOT/args.runs_root/f'detect_{seed}'
        if (output/'weights/best.pt').exists():
            print('Existing run, preserving',output,flush=True);continue
        start=time.time()
        model=YOLO(str(ROOT/'pretrained/yolov8n.pt'))
        model.train(data=str(ROOT/'yolo_data/data.yaml'),epochs=args.epochs,imgsz=224,batch=16,
            device=0 if torch.cuda.is_available() else 'cpu',workers=0,amp=False,freeze=10,
            seed=seed,deterministic=True,optimizer='AdamW',lr0=.001,patience=10,
            hsv_h=.015,hsv_s=.3,hsv_v=.3,degrees=10,translate=.1,scale=.4,
            mosaic=.5,close_mosaic=5,mixup=0,fliplr=.5,plots=True,cache=False,
            project=str(ROOT/args.runs_root),name=f'detect_{seed}',exist_ok=False,
            pretrained=True,verbose=False)
        (output/'training_walltime.json').write_text(json.dumps({'seed':seed,'seconds':time.time()-start,'torch':torch.__version__,'cuda':torch.cuda.is_available(),'hardware':torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'},indent=2))
        print('FINISHED SEED',seed,'SECONDS',time.time()-start,flush=True)
if __name__=='__main__':main()
