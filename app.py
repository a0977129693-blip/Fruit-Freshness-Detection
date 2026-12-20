"""Local image classification prototype. No uploaded images are saved."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
from pathlib import Path
from http.server import ThreadingHTTPServer,BaseHTTPRequestHandler
from io import BytesIO
import base64,json,time,sys
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from core import features,degrade,predict,load_model,ZH

ROOT=Path(__file__).resolve().parent
WEB_FILE=ROOT/os.environ.get('FRUIT_WEB_FILE','web/index.html')
USE_YOLO=(ROOT/'results/yolo/deployed.pt').exists()
if not USE_YOLO: raise RuntimeError('Missing results/yolo/deployed.pt')
if USE_YOLO:
    from detection_backend import detect
MODEL=load_model(ROOT/'results/MLP_both_42.npz')
with np.load(ROOT/'data/images96.npz') as _loaded:
    IMAGES=_loaded['images']
ROWS=json.loads((ROOT/'data/manifest.json').read_text(encoding='utf-8'))
SAMPLES=[next(r['id'] for r in ROWS if r['split']=='test' and r['target']==c) for c in range(6)]
Image.MAX_IMAGE_PIXELS=20000000

def png(a):
    b=BytesIO(); Image.fromarray(a).save(b,format='PNG'); return 'data:image/png;base64,'+base64.b64encode(b.getvalue()).decode()

def infer(a,alpha=1.,sigma=0.):
    if USE_YOLO:
        start=time.perf_counter()
        original=detect(a)
        changed=original if alpha==1 and sigma==0 else detect(a,alpha,sigma)
        small=np.asarray(Image.fromarray(a).resize((96,96),Image.Resampling.BILINEAR))
        baseline=predict(MODEL,features(small)[None,:])[0]
        adjusted=baseline if alpha==1 and sigma==0 else predict(MODEL,features(degrade(small,alpha,sigma))[None,:])[0]
        return {'labels':ZH,'original':original['scores'],'changed':changed['scores'],
                'image':png(changed['image_array']),'original_image':png(original['image_array']),
                'decision':changed['decision'],'original_decision':original['decision'],
                'detections':changed['boxes'],'counts':[sum(b['class_id']==i for b in changed['boxes']) for i in range(6)],
                'original_detections':original['boxes'],
                'mlp':{'original':baseline.tolist(),'changed':adjusted.tolist()},
                'baseline_decision':ZH[int(baseline.argmax())],'alpha':alpha,'sigma':sigma,
                'milliseconds':(time.perf_counter()-start)*1000,'model':'YOLOv8n 六類物件偵測（seed 42）','engine':'yolo'}
    start=time.perf_counter(); changed=degrade(a,alpha,sigma)
    pr=predict(MODEL,np.array([features(a),features(changed)]))
    return {'labels':ZH,'original':pr[0].tolist(),'changed':pr[1].tolist(),'image':png(changed),
            'milliseconds':(time.perf_counter()-start)*1000,'model':'MLP + 亮度與模糊增強（seed 42）'}

class Handler(BaseHTTPRequestHandler):
    protocol_version='HTTP/1.1'
    def reply(self,status,obj):
        raw=json.dumps(obj,ensure_ascii=False).encode(); self.send_response(status); self.send_header('Content-Type','application/json; charset=utf-8'); self.send_header('Content-Length',str(len(raw))); self.send_header('Connection','close' if self.close_connection else 'keep-alive'); self.end_headers(); self.wfile.write(raw); self.wfile.flush()
    def do_GET(self):
        if self.path in ['/','/index.html']:
            raw=WEB_FILE.read_bytes(); self.send_response(200); self.send_header('Content-Type','text/html; charset=utf-8'); self.send_header('Content-Length',str(len(raw))); self.end_headers(); self.wfile.write(raw); self.wfile.flush()
        elif self.path=='/samples': self.reply(200,[{'id':i,'label':ZH[ROWS[i]['target']],'image':png(IMAGES[i])} for i in SAMPLES])
        elif self.path=='/health': self.reply(200,{'engine':'yolo' if USE_YOLO else 'mlp','ready':True})
        else: self.reply(404,{'error':'找不到頁面'})
    def do_POST(self):
        if self.path!='/predict': return self.reply(404,{'error':'找不到功能'})
        try:
            n=int(self.headers.get('Content-Length','0'))
            if n<=0 or n>11000000:
                self.close_connection=True
                return self.reply(413,{'error':'請使用小於 8 MB 的影像'})
            body=json.loads(self.rfile.read(n)); alpha=float(body.get('alpha',1)); sigma=float(body.get('sigma',0))
            if not (.3<=alpha<=1 and 0<=sigma<=5): raise ValueError('退化參數超出範圍')
            if 'sample' in body:
                i=int(body['sample'])
                if i not in SAMPLES: raise ValueError('無效的範例編號')
                a=IMAGES[i]
            else:
                encoded=body['image'].split(',',1)[-1]; raw=base64.b64decode(encoded,validate=True)
                if len(raw)>8000000: raise ValueError('影像超過 8 MB')
                with Image.open(BytesIO(raw)) as im:
                    if im.format not in ['JPEG','PNG','WEBP']: raise ValueError('請選擇 JPG、PNG 或 WebP')
                    rgb=ImageOps.exif_transpose(im).convert('RGB')
                    if USE_YOLO:
                        rgb.thumbnail((1600,1600),Image.Resampling.BILINEAR)
                        a=np.asarray(rgb)
                    else:
                        a=np.asarray(rgb.resize((96,96),Image.Resampling.BILINEAR))
            self.reply(200,infer(a,alpha,sigma))
        except (ValueError,KeyError,TypeError,UnidentifiedImageError,Image.DecompressionBombError) as e:
            self.reply(400,{'error':'無法讀取輸入，請換一張有效影像或檢查參數。'})
    def log_message(self,*args): pass

if __name__=='__main__':
    port=int(sys.argv[1]) if len(sys.argv)>1 else 8765
    print(f'水果影像實驗室 http://127.0.0.1:{port} （Ctrl+C 結束）',flush=True)
    ThreadingHTTPServer(('127.0.0.1',port),Handler).serve_forever()
