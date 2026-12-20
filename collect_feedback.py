"""Aggregate actual participant files only; never synthesize responses."""
from pathlib import Path
import json,statistics
ROOT=Path(__file__).resolve().parent
folder=ROOT/'feedback'; folder.mkdir(exist_ok=True)
rows=[]; seen=set()
for p in sorted(folder.glob('feedback_*.json')):
    r=json.loads(p.read_text(encoding='utf-8'))
    uid=r['anonymous_id'].strip()
    if not uid or uid in seen: raise ValueError('Empty or duplicate participant ID: '+p.name)
    scores=r['scores']
    if len(scores)!=5 or any(type(s)!=int or not 1<=s<=5 for s in scores): raise ValueError('Invalid scores: '+p.name)
    if r.get('completed_predictions',0)<1: raise ValueError('No completed trial: '+p.name)
    seen.add(uid); rows.append(r)
out={'participant_files':len(rows),'minimum_five_files':len(rows)>=5,
     'note':'These are self-reported participant files. The group must confirm that each file represents a different real participant. This custom five-point questionnaire is not SUS.',
     'question_means':[statistics.mean(r['scores'][i] for r in rows) for i in range(5)] if rows else [],
     'responses':rows}
(ROOT/'results/feedback_summary.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(out,ensure_ascii=False,indent=2))
