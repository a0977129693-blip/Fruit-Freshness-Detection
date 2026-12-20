from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app import infer, IMAGES, SAMPLES
d=infer(IMAGES[SAMPLES[0]],0.5,3)
print('亮度 0.5，模糊 3')
for key,title in [('original','原圖'),('changed','調整後')]:
    scores=d['mlp'][key]
    print(title,'YOLO',d['original_decision' if key=='original' else 'decision'],'MLP',d['labels'][scores.index(max(scores))])
    print('MLP',dict(zip(d['labels'],[round(v,4) for v in scores])))
