from pathlib import Path
import numpy as np,json,csv,sys,statistics as S
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
r=Path(__file__).resolve().parents[1];res=r/'results';o=res/'chapter4';o.mkdir(exist_ok=True)
def read(f):return json.loads(f.read_text(encoding='utf8'))
def save(name,rows):
 with (o/(name+'.csv')).open('w',newline='',encoding='utf-8-sig') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
tr=read(res/'results.json')['runs'];yo=read(res/('yolo_reproduced' if '--new' in sys.argv else 'yolo')/'evaluation.json')['runs']
assert len(tr)==16 and len(yo)==3
ids=[v['id'] for v in read(r/'data/manifest.json') if v['split']=='test']
data=np.load(r/'data/images96.npz');y=data['labels'][ids];a=data['images'][ids];labels=['Apple','Banana','Orange','Rot apple','Rot banana','Rot orange']
rows=[];per=[];ap=[]
for run in tr+yo:
 m=run.get('name','YOLO');seed=run['seed']
 if m=='YOLO':ap.append(dict(seed=seed,**run['detection']))
 for k,t in run['test'].items():
  pred=np.array(t['predictions']);cm=np.zeros((6,7),int);np.add.at(cm,(y,pred),1)
  tp=cm.diagonal();P=tp/np.maximum(1,cm[:,:6].sum(0));R=tp/cm.sum(1);F=2*P*R/np.maximum(P+R,1e-14)
  assert abs(F.mean()-t['macro_f1'])<1e-7
  row=dict(model=m,seed=seed,condition=k,accuracy=tp.sum()/len(y),precision=P.mean(),recall=R.mean(),F1=F.mean(),FFR=cm[3:,:3].sum()/128,miss=cm[:,6].sum()/227,train_seconds=run.get('train_seconds',''))
  assert abs(row['FFR']-t['false_fresh_rate'])<1e-7
  rows.append(row)
  if k=='clean' and seed==42 and m in ['MLP_both','YOLO']:
   for j in range(6):per.append(dict(model=m,label=labels[j],precision=P[j],recall=R[j],F1=F[j],support=cm[j].sum(),AP50=run.get('per_class_ap50',['']*6)[j]))
   fig,ax=plt.subplots(figsize=(8,5));ax.imshow(cm,cmap='Greens')
   for (i,j),v in np.ndenumerate(cm):ax.text(j,i,str(v),ha='center',va='center',color='white' if v>26 else 'black')
   ax.set_xticks(range(7),labels+['Miss'],rotation=25);ax.set_yticks(range(6),labels);ax.set(xlabel='Predicted',ylabel='Reference',title=m+' | seed 42');fig.tight_layout();fig.savefig(o/(m+'_matrix.png'));plt.close(fig)
   if m=='MLP_both':
    fig,axs=plt.subplots(2,3,figsize=(10,7))
    for ax,i in zip(axs.flat,list(np.flatnonzero(y==pred)[:2])+list(np.flatnonzero(y!=pred)[:4])):
     ax.imshow(a[i]);ax.axis('off');ax.set_title(f'{ids[i]}: {labels[y[i]]} / {labels[pred[i]]}')
    fig.tight_layout();fig.savefig(o/'cases_true_pred.png');plt.close(fig)
save('runs',rows);save('classes',per);save('detection',ap)
summary=[]
for m,k in dict.fromkeys((v['model'],v['condition'])for v in rows):
 group=[v for v in rows if v['model']==m and v['condition']==k];line=dict(model=m,condition=k)
 for key in ['accuracy','precision','recall','F1','FFR','miss','train_seconds']:
  vs=[x[key]for x in group if x[key]!='']
  if vs:line[key]=S.mean(vs);line[key+'_sd']=S.stdev(vs) if len(vs)>1 else ''
 summary.append(line)
save('summary',summary)
for axis,keys in [('Brightness',['clean','dark_0.7','dark_0.5','dark_0.3']),('Blur',['clean','blur_1.5','blur_3','blur_5'])]:
 for metric in ['FFR','F1']:
  fig,ax=plt.subplots(figsize=(8,4))
  for m in ['GNB','Softmax','MLP_geometry','MLP_both']:
   v={x['condition']:x[metric] for x in summary if x['model']==m}
   ax.plot([k.split('_')[-1] for k in keys],[v[k] for k in keys],marker='o',label=m)
  ax.set(xlabel=axis,ylabel=metric,ylim=(-.02,1.02));ax.grid(alpha=.2);ax.legend(loc='center left',bbox_to_anchor=(1,0.5));fig.tight_layout();fig.savefig(o/(axis+'_'+metric+'.png'),dpi=175);plt.close(fig)
print(len(rows),'validated')

with (o/'detection.csv').open(encoding='utf-8-sig') as fp:
 det=list(csv.DictReader(fp))
save('detection_stats',[dict(metric=k,mean=S.mean(float(x[k])for x in det),sd=S.stdev(float(x[k])for x in det)) for k in det[0] if k!='seed'])
bench=read(res/'benchmark.json')
save('timing',[dict(model=k,ms=S.mean(x['ms']),n=len(x['ms']),MiB=x['mb']*1e6/2**20)for k,x in bench.items()])
with (res/'external.csv').open(encoding='utf-8-sig') as fp:
 photos=list(csv.DictReader(fp))
groups=[]
for label in dict.fromkeys(x['label'] for x in photos):
 group=[x for x in photos if x['label']==label]
 groups.append(dict(label=label,n=len(group),**{k:sum(x[k]==label for x in group)for k in ('YOLO','MLP')}))
save('external_summary',groups)
