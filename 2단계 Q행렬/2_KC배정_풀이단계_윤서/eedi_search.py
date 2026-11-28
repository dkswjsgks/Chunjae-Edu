"""
Eedi 원본(외부 자료/Eedi)의 KC(construct)와 오개념을 문장 임베딩으로 검색한다. 우리 사전에 없는 Eedi 항목도 후보가 된다.

  search(kind, queries, k)   kind="kc" | "mc". 질의 문장마다 가까운 항목 k개 → [[{id, name_en, name_ko, score}, ...], ...]

범위: Eedi SubjectName="Number" (도형·대수·통계 제외). ID는 사전 규칙대로 KC-E<ConstructId>, MC-E<MisconceptionId>.
임베딩: OpenAI text-embedding-3-small. 색인은 _cache/eedi_<kind>.npz에 저장하고 원문이 바뀌면 다시 만든다.
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "공통"))

import data_io  # noqa: E402
import paths  # noqa: E402

EMBED_MODEL = "text-embedding-3-small"
SUBJECT = "Number"
CACHE_DIR = HERE / "_cache"
_INDEX = {}


def _items(kind):
    """kind별 검색 대상 표: id, name_en, name_ko(우리 사전에 번역이 있으면)"""
    if kind == "kc":
        c = pd.read_csv(paths.EEDI / "construct-map.csv", dtype=str)
        c = c[c.SubjectName == SUBJECT].drop_duplicates("ConstructId")
        t = pd.DataFrame({"id": "KC-E" + c.ConstructId, "name_en": c.ConstructName,
                          "context": c.TopicName + " > " + c.SubTopicName})
        ko = data_io.load_dictionary("KC").drop_duplicates("kc_id").set_index("kc_id").kc_name_ko
    else:
        m = pd.read_csv(paths.EEDI / "misconception-map.csv", dtype=str)
        m = m[m.SubjectName == SUBJECT].drop_duplicates("MisconceptionId")
        t = pd.DataFrame({"id": "MC-E" + m.MisconceptionId, "name_en": m.MisconceptionName,
                          "context": m.TopicName + " > " + m.SubTopicName})
        ko = data_io.load_dictionary("오개념").drop_duplicates("misconception_id").set_index("misconception_id").name_ko
    t["name_ko"] = t.id.map(ko).fillna("")
    return t.reset_index(drop=True)


def _embed(texts):
    from openai import OpenAI
    import os
    client = OpenAI(base_url=os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1")
    out = []
    for i in range(0, len(texts), 500):
        r = client.embeddings.create(model=EMBED_MODEL, input=texts[i:i + 500])
        out += [d.embedding for d in r.data]
    v = np.array(out, dtype=np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def _index(kind):
    if kind in _INDEX:
        return _INDEX[kind]
    t = _items(kind)
    texts = (t.name_en + " (" + t.context + ")").tolist()
    key = hashlib.sha256(json.dumps([EMBED_MODEL, texts], ensure_ascii=False).encode()).hexdigest()[:16]
    f = CACHE_DIR / f"eedi_{kind}_{key}.npz"
    if f.exists():
        vecs = np.load(f)["vecs"]
    else:
        vecs = _embed(texts)
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(f, vecs=vecs)
    _INDEX[kind] = (t, vecs)
    return _INDEX[kind]


def _embed_queries(queries):
    """질의 임베딩을 캐시한다. 같은 문장도 API가 매번 조금 다른 벡터를 줘서 후보 순서가 바뀌고, 그러면 LLM 호출도 새로 생긴다"""
    d = CACHE_DIR / "queries"
    d.mkdir(parents=True, exist_ok=True)
    files = [d / (hashlib.sha256(f"{EMBED_MODEL}|{q}".encode()).hexdigest()[:24] + ".npy") for q in queries]
    todo = [i for i, f in enumerate(files) if not f.exists()]
    if todo:
        for i, v in zip(todo, _embed([queries[i] for i in todo])):
            np.save(files[i], v)
    return np.stack([np.load(f) for f in files])


def search(kind, queries, k=15):
    t, vecs = _index(kind)
    q = _embed_queries(list(queries))
    sims = q @ vecs.T
    out = []
    for row in sims:
        top = np.argsort(-row)[:k]
        out.append([{"id": t.id[i], "name_en": t.name_en[i], "name_ko": t.name_ko[i], "score": round(float(row[i]), 3)}
                    for i in top])
    return out
