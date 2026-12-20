"""Run all experiments. Model selection uses validation only, never test."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
os.environ.setdefault('OMP_NUM_THREADS','2')
from pathlib import Path
import json,time,hashlib,platform,sys
import numpy as np
from core import *

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'; OUT.mkdir(exist_ok=True)
CONDITIONS={'clean':(1,0),'dark_0.7':(.7,0),'dark_0.5':(.5,0),'dark_0.3':(.3,0),
            'blur_1.5':(1,1.5),'blur_3':(1,3),'blur_5':(1,5),'combined':(.5,3)}

def main():
    started=time.time(); data=np.load(ROOT/'data/images96.npz'); images=data['images']; y=data['labels']
    rows=json.loads((ROOT/'data/manifest.json').read_text(encoding='utf-8'))
    ids={s:np.array([r['id'] for r in rows if r['split']==s]) for s in ['train','val','test']}
    cache=ROOT/'data/features.npz'
    if cache.exists():
        with np.load(cache) as f: feats={k:f[k] for k in f.files}
    else:
        feats={}
        for name,(a,s) in CONDITIONS.items():
            feats[name]=np.array([features(degrade(im,a,s)) for im in images]); print('features',name,flush=True)
        for variant in ['geometry','brightness','blur','both']:
            rng=np.random.default_rng(2026); batch=[]
            for i in ids['train']:
                im=images[i]; batch.append(features(im))
                for geom in [np.fliplr(im),np.rot90(im)]:
                    a=float(rng.uniform(.4,1)); s=float(rng.uniform(.5,2))
                    batch.append(features(degrade(geom,a if variant in ['brightness','both'] else 1,s if variant in ['blur','both'] else 0)))
            feats['train_'+variant]=np.array(batch); print('augmentation',variant,flush=True)
        np.savez_compressed(cache,**feats)
    xv=feats['clean'][ids['val']]; yv=y[ids['val']]; yt=np.repeat(y[ids['train']],3)
    x=feats['train_geometry']; selections=[]; best=-1
    for smooth in [.01,.1,1.]:
        m=fit_gnb(x,yt,smooth); v=metrics(yv,predict(m,xv).argmax(1))['macro_f1']; selections.append({'model':'GNB','smoothing':smooth,'val_f1':v})
        if v>best: best=v; gnb=m; smoothbest=smooth
    save_model(OUT/'gnb.npz',gnb)
    best=-1
    for l2 in [.001,.01]:
        m,info=fit_network(x,yt,xv,yv,hidden=0,l2=l2); v=info['best_val_macro_f1']; selections.append({'model':'Softmax','l2':l2,'val_f1':v})
        if v>best: best=v; softl2=l2
    best=-1
    for hidden in [32,64]:
        for l2 in [.001,.01]:
            m,info=fit_network(x,yt,xv,yv,hidden=hidden,l2=l2); v=info['best_val_macro_f1']; selections.append({'model':'MLP','hidden':hidden,'l2':l2,'val_f1':v})
            print('tuning',hidden,l2,v,flush=True)
            if v>best: best=v; mlphidden=hidden; mlpl2=l2
    (OUT/'selection.json').write_text(json.dumps({'candidates':selections,'selected':{'GNB':smoothbest,'Softmax_l2':softl2,'MLP_hidden':mlphidden,'MLP_l2':mlpl2},'criterion':'clean validation macro F1; seed42; fixed for ablations'},indent=2),encoding='utf-8')
    result={'protocol':{'split_seed':42,'training_seeds':[42,43,44],'test_originals':len(ids['test']),
                       'train_originals':len(ids['train']),'train_rows':len(yt),'conditions':CONDITIONS,
                       'note':'Seeds measure optimization variance on one fixed split; GNB is deterministic and evaluated once.'},'runs':[]}
    for name,variant,hidden,l2 in [('GNB','geometry',None,0),('Softmax','geometry',0,softl2),
             ('MLP_geometry','geometry',mlphidden,mlpl2),('MLP_brightness','brightness',mlphidden,mlpl2),
             ('MLP_blur','blur',mlphidden,mlpl2),('MLP_both','both',mlphidden,mlpl2)]:
        for seed in ([42] if name=='GNB' else [42,43,44]):
            start=time.perf_counter()
            if name=='GNB': m=fit_gnb(x,yt,smoothbest); info={'best_val_macro_f1':metrics(yv,predict(m,xv).argmax(1))['macro_f1']}
            else: m,info=fit_network(feats['train_'+variant],yt,xv,yv,seed=seed,hidden=hidden,l2=l2)
            elapsed=time.perf_counter()-start
            if name!='GNB': save_model(OUT/(name+'_'+str(seed)+'.npz'),m)
            run={'name':name,'seed':seed,'train_seconds':elapsed,'training':info,'test':{}}
            for cond in CONDITIONS:
                p=predict(m,feats[cond][ids['test']]).argmax(1)
                run['test'][cond]=metrics(y[ids['test']],p)
                run['test'][cond]['predictions']=p.tolist()
            result['runs'].append(run)
            (OUT/'results.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
            print(name,seed,'clean',round(run['test']['clean']['macro_f1'],4),'combined',round(run['test']['combined']['macro_f1'],4),'sec',round(elapsed,1),flush=True)
    result['environment']={'python':sys.version,'numpy':np.__version__,'platform':platform.platform(),'cpu_count':os.cpu_count(),'seconds':time.time()-started,
                           'source_hashes':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [ROOT/'core.py',Path(__file__),ROOT/'prepare_data.py']}}
    result['completed_at']=time.strftime('%Y-%m-%dT%H:%M:%S%z')
    (OUT/'results.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print('COMPLETE',result['environment']['seconds'],flush=True)

if __name__=='__main__': main()
