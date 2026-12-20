"""Portable NumPy models and precisely specified image features."""
import numpy as np

CLASSES=['freshapples','freshbanana','freshoranges','rottenapples','rottenbanana','rottenoranges']
ZH=['新鮮蘋果','新鮮香蕉','新鮮柳橙','腐爛蘋果','腐爛香蕉','腐爛柳橙']
UNIFORM=[i for i in range(256) if sum(((i>>b)&1)!=((i>>((b+1)%8))&1) for b in range(8))<=2]
LUT=np.full(256,58,dtype=int)
for i,c in enumerate(UNIFORM): LUT[c]=i

def degrade(a,alpha=1.,sigma=0.):
    x=a.astype(np.float32)
    if sigma>0:
        radius=int(np.ceil(3*sigma)); k=np.arange(-radius,radius+1,dtype=np.float32)
        k=np.exp(-k*k/(2*sigma*sigma)); k/=k.sum()
        p=np.pad(x,((0,0),(radius,radius),(0,0)),mode='edge')
        x=sum(k[i]*p[:,i:i+x.shape[1]] for i in range(len(k)))
        p=np.pad(x,((radius,radius),(0,0),(0,0)),mode='edge')
        x=sum(k[i]*p[i:i+x.shape[0]] for i in range(len(k)))
    return np.floor(np.clip(x*alpha,0,255)+.5).astype(np.uint8)

def features(a):
    x=a.astype(np.float32)/255.; r,g,b=x.transpose(2,0,1)
    mx=x.max(2); mn=x.min(2); d=mx-mn; h=np.zeros_like(mx)
    nz=d>0
    m=nz&(mx==r); h[m]=np.mod((g[m]-b[m])/d[m],6)
    m=nz&(mx!=r)&(mx==g); h[m]=(b[m]-r[m])/d[m]+2
    m=nz&(mx!=r)&(mx!=g); h[m]=(r[m]-g[m])/d[m]+4
    h/=6.; s=np.divide(d,mx,out=np.zeros_like(mx),where=mx>0)
    hi=np.minimum((h*8).astype(int),7); si=np.minimum((s*8).astype(int),7); vi=np.minimum((mx*8).astype(int),7)
    hist=np.bincount((hi*64+si*8+vi).ravel(),minlength=512)/mx.size
    # LBP: 8 surrounding grid pixels, clockwise from upper-left; >= center.
    gray=np.floor((.299*r+.587*g+.114*b)*255+.5)
    c=gray[1:-1,1:-1]; code=np.zeros(c.shape,dtype=np.uint8)
    for bit,(dy,dx) in enumerate([(-1,-1),(-1,0),(-1,1),(0,1),(1,1),(1,0),(1,-1),(0,-1)]):
        code|=(gray[1+dy:gray.shape[0]-1+dy,1+dx:gray.shape[1]-1+dx]>=c).astype(np.uint8)<<bit
    lbp=np.bincount(LUT[code].ravel(),minlength=59)/c.size
    return np.sqrt(np.r_[hist,lbp]).astype(np.float32)

def metrics(y,p):
    cm=np.zeros((6,6),int); np.add.at(cm,(y,p),1)
    tp=np.diag(cm); support=cm.sum(1); pred=cm.sum(0)
    pr=np.divide(tp,pred,out=np.zeros(6,float),where=pred>0)
    re=np.divide(tp,support,out=np.zeros(6,float),where=support>0)
    f=np.divide(2*pr*re,pr+re,out=np.zeros(6,float),where=pr+re>0)
    return {'accuracy':float(tp.sum()/len(y)),'macro_precision':float(pr.mean()),'macro_recall':float(re.mean()),
            'macro_f1':float(f.mean()),'false_fresh_rate':float(cm[3:,:3].sum()/cm[3:,:].sum()),
            'confusion_matrix':cm.tolist(),'per_class_precision':pr.tolist(),'per_class_recall':re.tolist(),
            'per_class_f1':f.tolist(),'support':support.tolist()}

def fit_scaler(x): return x.mean(0),np.maximum(x.std(0),.001)
def scale(x,mu,sd): return np.clip((x-mu)/sd,-8,8)
def softmax(x):
    a=np.exp(x-x.max(1,keepdims=True)); return a/a.sum(1,keepdims=True)

def predict(model,x):
    x=scale(x,model['mu'],model['sd'])
    if model['kind']=='gnb':
        scores=-.5*((x[:,None,:]-model['means'][None,:,:])**2/model['var'][None,:,:]+np.log(model['var'])[None,:,:]).sum(2)+model['prior']
        return softmax(scores)
    if model['kind']=='mlp': x=np.maximum(0,x@model['W1']+model['b1'])
    return softmax(x@model['W2']+model['b2'])

def fit_gnb(x,y,smoothing):
    mu,sd=fit_scaler(x); x=scale(x,mu,sd)
    return {'kind':'gnb','mu':mu,'sd':sd,'means':np.array([x[y==c].mean(0) for c in range(6)]),
            'var':np.array([x[y==c].var(0)+smoothing for c in range(6)]),'prior':np.log(np.bincount(y,minlength=6)/len(y))}

def fit_network(x,y,xv,yv,seed=42,hidden=64,l2=.001,max_epochs=150,patience=18):
    rng=np.random.default_rng(seed); mu,sd=fit_scaler(x); x=scale(x,mu,sd)
    model={'kind':'mlp' if hidden else 'softmax','mu':mu,'sd':sd}
    if hidden:
        model.update(W1=(rng.normal(size=(x.shape[1],hidden))*np.sqrt(2/x.shape[1])).astype(np.float32),b1=np.zeros(hidden,np.float32))
    model.update(W2=(rng.normal(size=(hidden or x.shape[1],6))*.03).astype(np.float32),b2=np.zeros(6,np.float32))
    keys=[k for k in model if k.startswith(('W','b'))]; mom={k:np.zeros_like(model[k]) for k in keys}; vel={k:np.zeros_like(model[k]) for k in keys}
    weights=len(y)/(6*np.bincount(y,minlength=6)); best=-1.; bestmodel=None; wait=0; t=0; hist=[]
    for epoch in range(max_epochs):
        order=rng.permutation(len(y)); loss=0.
        for start in range(0,len(y),64):
            ids=order[start:start+64]; xb=x[ids]; yy=y[ids]
            a=np.maximum(0,xb@model['W1']+model['b1']) if hidden else xb
            p=softmax(a@model['W2']+model['b2']); w=weights[yy]
            loss+=float((-np.log(np.maximum(p[np.arange(len(ids)),yy],1e-8))*w).sum())
            p[np.arange(len(ids)),yy]-=1; p*=w[:,None]/len(ids)
            grad={'W2':a.T@p+l2*model['W2'],'b2':p.sum(0)}
            if hidden:
                da=(p@model['W2'].T)*(a>0)
                grad.update(W1=xb.T@da+l2*model['W1'],b1=da.sum(0))
            t+=1
            for k in keys:
                mom[k]=.9*mom[k]+.1*grad[k]; vel[k]=.999*vel[k]+.001*grad[k]**2
                model[k]-=.003*(mom[k]/(1-.9**t))/(np.sqrt(vel[k]/(1-.999**t))+1e-8)
        score=metrics(yv,predict(model,xv).argmax(1))['macro_f1']; hist.append({'epoch':epoch+1,'loss':loss/len(y),'val_macro_f1':score})
        if score>best+1e-7:
            best=score; bestmodel={k:v.copy() if isinstance(v,np.ndarray) else v for k,v in model.items()}; wait=0; bestepoch=epoch+1
        else: wait+=1
        if wait>=patience: break
    return bestmodel,{'history':hist,'best_epoch':bestepoch,'best_val_macro_f1':best}

def save_model(path,model): np.savez_compressed(path,**model)
def load_model(path):
    with np.load(path,allow_pickle=False) as a: return {k:a[k].item() if a[k].ndim==0 else a[k] for k in a.files}
