"""Audit original source images; split before augmentation (no ML dependency)."""
from pathlib import Path
from collections import Counter, defaultdict
import argparse, hashlib, json, platform, re, random, time
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
CLASSES = ['freshapples','freshbanana','freshoranges','rottenapples','rottenbanana','rottenoranges']
PREFIX = re.compile(r'^(rotated_by_\d+_|saltandpepper_|translation_|vertical_flip_)')

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--data', default='dataset')
    args=ap.parse_args(); data=Path(args.data); out=ROOT/'data'; out.mkdir(exist_ok=True)
    groups=defaultdict(list); count=Counter(); rows=[]; seen={}; duplicates=[]; images=[]
    for part in ['train','test']:
        for label in CLASSES:
            for p in sorted((data/part/label).glob('*.png')):
                base=PREFIX.sub('',p.name); groups[(label,base)].append(p)
                count[label]+=1
    for (label,base), paths in sorted(groups.items()):
        orig=[p for p in paths if not PREFIX.match(p.name)]
        if len(orig)!=1: raise ValueError(f'Expected exactly one original: {label}/{base}: {len(orig)}')
        p=orig[0]
        with Image.open(p) as im:
            rgb=im.convert('RGB'); sha=hashlib.sha256(rgb.size[0].to_bytes(4,'little')+rgb.size[1].to_bytes(4,'little')+rgb.tobytes()).hexdigest()
            arr=np.asarray(rgb.resize((96,96),Image.Resampling.BILINEAR)).copy()
            size=list(rgb.size)
        if sha in seen:
            old=seen[sha]
            if old['label']!=label: raise ValueError('Conflicting labels for identical pixels')
            duplicates.append({'kept':old['source'],'removed':str(p),'sha256_pixels':sha}); continue
        row={'id':len(rows),'label':label,'target':CLASSES.index(label),'source':str(p),'source_group':label+'/'+base,
             'sha256_file':hashlib.sha256(p.read_bytes()).hexdigest(),'sha256_pixels':sha,'size':size,'provided_variants':len(paths)}
        rows.append(row); images.append(arr); seen[sha]=row
    rng=random.Random(42)
    for label in CLASSES:
        ids=[r['id'] for r in rows if r['label']==label]; rng.shuffle(ids)
        n=round(len(ids)*.15)
        for part,partids in [('train',ids[:-2*n]),('val',ids[-2*n:-n]),('test',ids[-n:])]:
            for i in partids: rows[i]['split']=part
    sets={s:{r['sha256_pixels'] for r in rows if r['split']==s} for s in ['train','val','test']}
    assert not(sets['train']&sets['test'] or sets['train']&sets['val'] or sets['val']&sets['test'])
    audit={'created':time.strftime('%Y-%m-%dT%H:%M:%S%z'),'source_root':str(data),'classes':CLASSES,
           'source_file_counts':dict(count),'source_files':sum(count.values()),'source_groups':len(groups),
           'variants_per_source':dict(Counter(map(len,groups.values()))),'unique_originals':len(rows),
           'exact_pixel_duplicates_removed':duplicates,'split_seed':42,'size':[96,96],
           'split_counts':{s:dict(Counter(r['label'] for r in rows if r['split']==s)) for s in sets},
           'pixel_hash_overlap':0,'limitation':'Source groups are not verified physical fruit identities; perceptual near duplicates may remain.'}
    np.savez_compressed(out/'images96.npz',images=np.array(images),labels=np.array([r['target'] for r in rows]))
    (out/'manifest.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8')
    (out/'audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(audit,ensure_ascii=False,indent=2))

if __name__=='__main__': main()
