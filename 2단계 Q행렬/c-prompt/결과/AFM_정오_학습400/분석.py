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
items = sorted(skills)
train, test = train_test_split(items, train_size=400, random_state=42, stratify=[groups[i] for i in items])
train = set(train)
test = set(test)
assert len(test)==74 and train.isdisjoint(test)
with (out/'문항분할.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.writer(f);w.writerow(['item_id','지식','용도'])
    w.writerows((i,groups[i],'학습' if i in train else '평가') for i in items)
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
    labels.append(int(r['regraded_correctness']=='Y'));mask.append(i in train)
    if i in train:
        counts.update((s,k) for k in tags)
y=np.array(labels);mask=np.array(mask)
print('학습·평가 응답',mask.sum(),(~mask).sum(),'정답률',y[mask].mean(),y[~mask].mean())
with (out/'성능.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.writer(f);w.writerow(['모형','학습 응답','평가 응답','로그손실','AUC','정확도'])
    for name,features in [('학습 정답률',None),('학생+KC',base),('학생+KC+KC별 과거 연습',practice)]:
        pred=np.full((~mask).sum(),y[mask].mean())
        if features is not None:
            vec=DictVectorizer()
            x=vec.fit_transform([v for v,m in zip(features,mask) if m])
            model=LogisticRegression(C=1,max_iter=1000,solver='lbfgs').fit(x,y[mask])
            pred=model.predict_proba(vec.transform([v for v,m in zip(features,mask) if not m]))[:,1]
        metrics=[log_loss(y[~mask],pred),roc_auc_score(y[~mask],pred),accuracy_score(y[~mask],pred>=.5)]
        w.writerow([name,int(mask.sum()),int((~mask).sum()),*metrics]);print(name,metrics)
