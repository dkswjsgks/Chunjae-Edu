from pathlib import Path
import csv
from collections import Counter, defaultdict
from math import log1p
import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score, accuracy_score
from sklearn.model_selection import train_test_split

out = Path(__file__).resolve().parent
root = out.parents[3]
def read(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

skills = defaultdict(set)
for row in read(out.parent/'C-results/문항_KC.csv'):
    if row['kc_id']:
        skills[row['item_id']].add(row['kc_id'])
groups = {r['item_id']:r['knowledge_name'] for r in read(root/'분석 데이터/문항.csv')}
import json
items_meta = {r['item_id']:r for r in read(root/'분석 데이터/문항.csv')}
split = read(out/'문항분할.csv')
train = {r['item_id'] for r in split if r['용도']=='학습'}
test = set(skills)-train
assert len(train)==400 and len(test)==74
cuts=(0.70,0.80,0.90)
by_option={c:{} for c in cuts}
by_item={c:defaultdict(set) for c in cuts}
for opt in read(out.parent/'판정LLM_502문항_쌍별일치도/선지별_비교.csv'):
    key=opt['option_row_id']
    for c in cuts:
        if opt['result'] and float(opt['score'])>=c:
            tags=set(opt['result'].split(';'))
            by_option[c][key]=tags
            by_item[c][key.split(':',1)[0]].update(tags)
blanks=defaultdict(list)
for v in read(root/'분석 데이터/빈칸응답.csv'):
    if v['token_origin']=='observed' and v['grading_status']=='incorrect':
        blanks[v['attempt_id']].append(v)
history={c:Counter() for c in cuts}
features_mc={c:[] for c in cuts}
rows = [r for r in read(root/'분석 데이터/풀이.csv') if r['item_id'] in skills]
rows.sort(key=lambda r:(r['student_id'],r['test_completed_at'],r['test_id'],int(r['item_order'] or 0),r['attempt_id']))
counts=Counter(); seen=set(); base=[]; practice=[]; labels=[]; mask=[]
for r in rows:
    s,i=r['student_id'],r['item_id']
    if (s,i) in seen:continue
    seen.add((s,i))
    if r['regraded_correctness'] not in ('Y','N'):continue
    tags=skills[i]; weight=1/len(tags)
    feat={'학생_'+s:1.0, **{'KC_'+k:weight for k in tags}}
    base.append(feat)
    practice.append({**feat, **{'연습_'+k:weight*log1p(counts[s,k]) for k in tags}})
    for c in cuts:
        relevant=by_item[c][i]
        # A common coefficient pools evidence for rarely selected distractors.
        hits=sum(history[c][s,t] for t in relevant)
        features_mc[c].append({**practice[-1],'관련오개념_누적':log1p(hits)})
    if i in train and r['regraded_correctness']=='N':
        meta=items_meta[i]
        if meta['item_form']=='5지 선택':
            keys=[i+':'+v for v in (json.loads(r['response_normalized']) or []) if isinstance(v,str)]
        else:
            multi=int(meta['answer_expected_count'] or 1)>1
            keys=[i+':'+('칸'+v['blank_index']+'=' if multi else '')+v['response_token_normalized'] for v in blanks[r['attempt_id']]]
        for c in cuts:
            observed=set().union(*(by_option[c].get(key,set()) for key in keys))
            history[c].update((s,t) for t in observed)
    labels.append(int(r['regraded_correctness']=='Y'));mask.append(i in train)
    if i in train:
        counts.update((s,k) for k in tags)
y=np.array(labels);mask=np.array(mask)
print('학습·평가 응답',mask.sum(),(~mask).sum(),'정답률',y[mask].mean(),y[~mask].mean())
with (out/'쌍별Q_성능.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.writer(f);w.writerow(['모형','학습 응답','평가 응답','로그손실','AUC','정확도'])
    for name,features in [('기준 AFM',practice)]+[(f'AFM + 쌍별Q {c:.2f}',features_mc[c]) for c in cuts]:
        pred=np.full((~mask).sum(),y[mask].mean())
        if features is not None:
            vec=DictVectorizer()
            x=vec.fit_transform([v for v,m in zip(features,mask) if m])
            model=LogisticRegression(C=1,max_iter=1000,solver='lbfgs').fit(x,y[mask])
            pred=model.predict_proba(vec.transform([v for v,m in zip(features,mask) if not m]))[:,1]
        metrics=[log_loss(y[~mask],pred),roc_auc_score(y[~mask],pred),accuracy_score(y[~mask],pred>=.5)]
        w.writerow([name,int(mask.sum()),int((~mask).sum()),*metrics]);print(name,metrics)
