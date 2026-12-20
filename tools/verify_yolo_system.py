from pathlib import Path
import sys,json,http.client,base64,time,statistics,os
import numpy as np
from PIL import Image
BASE=Path(__file__).resolve().parents[1];ROOT=BASE;sys.path.insert(0,str(ROOT))
os.environ['FRUIT_WEB_FILE']='web/index.html'
PORT=0
CONNECTION=None
def req(path,body=None):
    global CONNECTION
    headers={'User-Agent':'FruitProjectVerifier/1.0','Connection':'keep-alive'}
    if body is not None:headers['Content-Type']='application/json'
    if CONNECTION is None:CONNECTION=http.client.HTTPConnection('127.0.0.1',PORT,timeout=30)
    CONNECTION.request('GET' if body is None else 'POST',path,body=json.dumps(body).encode() if body is not None else None,headers=headers);r=CONNECTION.getresponse();raw=r.read();return r.status,raw
def main():
    global CONNECTION,PORT
    import threading
    from app import Handler,ThreadingHTTPServer
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
    PORT=server.server_port
    thread=threading.Thread(target=server.serve_forever,daemon=True)
    thread.start()
    tests=[]
    def check(name,ok):
        tests.append({'test':name,'passed':bool(ok)})
        print(name,bool(ok),flush=True)
        if not ok:raise AssertionError(name)
    try:
        st,raw=req('/health');check('YOLO model loaded',st==200 and json.loads(raw)['engine']=='yolo')
        st,raw=req('/');check('YOLO frontend present',st==200 and 'YOLO'.encode() in raw and '下載本次辨識 CSV'.encode() in raw)
        st,raw=req('/samples');samples=json.loads(raw);check('six examples',st==200 and len(samples)==6)
        for s in samples:
            st,raw=req('/predict',{'sample':s['id'],'alpha':1,'sigma':0});o=json.loads(raw)
            check(f"sample {s['id']} structured detection",st==200 and len(o['changed'])==6 and 'detections' in o and o['engine']=='yolo')
            check(f"sample {s['id']} original equals unchanged",o['original']==o['changed'] and o['decision']==o['original_decision'])
        diagnostics=[];times=[]
        for n,target in [(1,'新鮮蘋果'),(2,'腐爛蘋果')]:
            raw=((ROOT/'diagnostics')/f'images ({n}).jfif').read_bytes();body={'image':base64.b64encode(raw).decode(),'alpha':1,'sigma':0};t=time.perf_counter();st,raw=req('/predict',body);times.append((time.perf_counter()-t)*1000);o=json.loads(raw)
            check(f'JFIF {n} accepted',st==200 and o['engine']=='yolo')
            diagnostics.append({'file':f'images ({n}).jfif','reference':target,'decision':o['decision'],'baseline':o['baseline_decision'],'boxes':o['detections'],'milliseconds':times[-1]})
        st,raw=req('/predict',{'sample':samples[0]['id'],'alpha':.5,'sigma':3});o=json.loads(raw);check('degradation parameters round trip',st==200 and o['alpha']==.5 and o['sigma']==3)
        check('box counts agree',sum(o['counts'])==len(o['detections']))
        for body in [{'image':'invalid!'}, {'sample':999999},{'sample':samples[0]['id'],'alpha':-1}]:
            check('invalid input rejected '+str(len(tests)),req('/predict',body)[0]==400)
        check('missing route 404',req('/missing')[0]==404)
        # HTTP round-trip including request, image decode, models, PNG serialization. Excludes browser render and internet path.
        raw=((ROOT/'diagnostics')/'images (1).jfif').read_bytes();body={'image':base64.b64encode(raw).decode(),'alpha':.5,'sigma':3}
        req('/predict',body);lat=[]
        for _ in range(20):
            t=time.perf_counter();status,_=req('/predict',body);lat.append((time.perf_counter()-t)*1000);assert status==200
        result={'tests':tests,'passed':sum(t['passed'] for t in tests),'total':len(tests),'diagnostic':diagnostics,'http_latency_ms':{'n':20,'mean':statistics.mean(lat),'p95':float(np.percentile(lat,95)),'scope':'localhost HTTP round-trip with uploaded JFIF; includes decode, preprocessing, original and changed YOLO, old MLP, PNG and JSON; excludes browser rendering and Funnel internet network'},'human_feedback':'user-managed, not evaluated'}
        (ROOT/'results/yolo/latest_check.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(result,ensure_ascii=False,indent=2))
    finally:
        if CONNECTION:CONNECTION.close()
        CONNECTION=None
        server.shutdown()
        server.server_close()
        thread.join()
if __name__=='__main__':main()
