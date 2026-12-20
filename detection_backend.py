"""Six-class YOLO detector. No photo-specific overrides or label swapping."""
from pathlib import Path
from threading import Lock
from PIL import Image,ImageOps,ImageDraw,ImageFont
import numpy as np
import torch
from ultralytics import YOLO
from core import degrade,ZH

ROOT=Path(__file__).resolve().parent
torch.set_num_threads(2)
MODEL=YOLO(str(ROOT/'results/yolo/deployed.pt'))
LOCK=Lock()
FONT_PATH=Path('C:/Windows/Fonts/msjh.ttc')
FONT=ImageFont.truetype(str(FONT_PATH),13) if FONT_PATH.exists() else ImageFont.load_default()
def detect(a,alpha=1.,sigma=0.):
    # Preserve aspect ratio and source detail to 224, before simulated degradation.
    im=ImageOps.pad(Image.fromarray(a),(224,224),method=Image.Resampling.BILINEAR,color=(114,114,114))
    prepared=degrade(np.asarray(im),alpha,sigma*224/96)
    with LOCK:
        result=MODEL.predict(Image.fromarray(prepared),imgsz=224,conf=.25,iou=.5,agnostic_nms=True,device='cpu',verbose=False)[0]
    scores=np.zeros(6);boxes=[];rendered=Image.fromarray(prepared);draw=ImageDraw.Draw(rendered)
    for box in result.boxes:
        c=int(box.cls.item());score=float(box.conf.item());xyxy=box.xyxy[0].cpu().tolist()
        scores[c]=max(scores[c],score);boxes.append({'class_id':c,'label':ZH[c],'score':score,'xyxy':xyxy})
        color='#177447' if c<3 else '#b73d29';draw.rectangle(xyxy,outline=color,width=2)
        x,y=xyxy[:2];text=f'{ZH[c]} {score:.0%}';y=max(0,y-18)
        draw.rectangle((x,y,min(224,x+125),y+18),fill='white');draw.text((x,y),text,font=FONT,fill=color)
    top=max(boxes,key=lambda b:b['score']) if boxes else None
    return {'scores':scores.tolist(),'boxes':boxes,'decision':top['label'] if top else '未偵測到可辨識水果','image_array':np.asarray(rendered),'count':len(boxes)}
