from pathlib import Path
import json, numpy as np
from PIL import Image,ImageDraw

BASE=Path(__file__).resolve().parents[1]
ROOT=BASE
from tempfile import mkdtemp
scratch=ROOT/'work'
scratch.mkdir(parents=True,exist_ok=True)
OUT=Path(mkdtemp(prefix='candidate_',dir=scratch))
rows=json.loads((ROOT/'data/manifest.json').read_text(encoding='utf-8'))
images=np.load(ROOT/'data/images96.npz')['images']
audit=[]
for row,a in zip(rows,images):
    split=row['split']; (OUT/'images'/split).mkdir(parents=True,exist_ok=True); (OUT/'labels'/split).mkdir(parents=True,exist_ok=True)
    # Candidate foreground box. This is a weak annotation, not an original human ground truth.
    x=a.astype(float); sat=x.max(2)-x.min(2)
    mask=(x.min(2)<205)&((sat>25)|(x.max(2)<160))
    yy,xx=np.where(mask)
    if len(xx)<60: box=[0,0,96,96]
    else: box=[max(0,int(xx.min())-2),max(0,int(yy.min())-2),min(96,int(xx.max())+3),min(96,int(yy.max())+3)]
    l,t,r,b=box
    Image.fromarray(a).save(OUT/'images'/split/f"{row['id']:04d}.png")
    (OUT/'labels'/split/f"{row['id']:04d}.txt").write_text(f"{row['target']} {(l+r)/192:.6f} {(t+b)/192:.6f} {(r-l)/96:.6f} {(b-t)/96:.6f}\n")
    audit.append({'id':row['id'],'split':split,'target':row['target'],'box_xyxy':box,'method':'foreground_threshold_weak_box','review':'pending'})
names=['freshapples','freshbanana','freshoranges','rottenapples','rottenbanana','rottenoranges']
(OUT/'data.yaml').write_text('train: images/train\nval: images/val\ntest: images/test\nnames:\n'+''.join(f'  {i}: {n}\n' for i,n in enumerate(names)),encoding='utf-8')
(OUT/'annotation_audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
sheetdir=OUT/'box_review'
sheetdir.mkdir(parents=True,exist_ok=True)
for split in ['train','val','test']:
    selected=[x for x in audit if x['split']==split]
    for page in range(0,len(selected),60):
        canvas=Image.new('RGB',(1000,720),'white'); d=ImageDraw.Draw(canvas)
        for j,item in enumerate(selected[page:page+60]):
            ox=(j%10)*100; oy=(j//10)*120
            canvas.paste(Image.fromarray(images[item['id']]),(ox,oy));l,t,r,b=item['box_xyxy']
            d.rectangle((ox+l,oy+t,ox+r-1,oy+b-1),outline='blue',width=1);d.text((ox,oy+97),f"{item['id']} c{item['target']}",fill='black')
        canvas.save(sheetdir/f'{split}_{page//60:02d}.jpg')
print('Prepared',len(audit),'weak boxes. Review sheets:',sheetdir)
