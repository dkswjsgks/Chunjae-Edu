"""
[2단계 Q행렬 / KC 배정 3번: 풀이 단계 기반 (윤서)] 해설로 풀이 단계를 쓰고, 단계마다 Eedi KC를 검색해 고른다.
오답 선지마다 어느 단계에서 어긋났는지 추정하고, 그 잘못을 문장으로 Eedi 오개념에서 검색해 고른다.

실행 (레포 루트에서):
  python "2단계 Q행렬/2_KC배정_풀이단계_윤서/run.py" --limit 10        # 시험 실행: 앞 10문항
  python "2단계 Q행렬/2_KC배정_풀이단계_윤서/run.py"
  python "2단계 Q행렬/2_KC배정_풀이단계_윤서/run.py" --steps-run <make_steps 실행ID> --repeat 1   # 풀이 고정

입력: 분석 데이터/문항.csv, 문항 입력자료(jsonl), 2단계 선지표, 외부 자료/Eedi (Number 영역)
출력: 결과/<실행ID>/
  풀이검사.csv     item_id, solution_ok(최종 답이 정답과 같은가), final_answer, expected, n_steps
  문항_KC.csv      item_id, kc_id, kc_group, step_index, step, in_candidates (2_문항KC배정과 같은 열) + skill_en, confidence, none_reason
  선지_진단.csv    오답 선지마다 어긋난 단계, 바르게 쓴 KC(그 앞 단계), 어긋난 단계 KC, 추정 과정, 오개념, 확신도
  Q_선지.csv       행 = 선지(선지표 ID), 열 = KC + 오개념, 값 0/1. 정답 선지는 모든 단계 KC, 오답 선지는 어긋난 단계 앞의 KC + 고른 오개념
  검색후보.csv     단계·오답마다 검색된 Eedi 후보와 유사도 (근거 확인용)
프롬프트: 같은 폴더 prompt.md

규칙
  - 후보는 Eedi Number 영역 전체에서 검색한다(eedi_search.py). 보충목록.csv(Eedi에 없는 수 분류 KC·오개념)는
    KC: Eedi에서 "후보에 없음"인 단계만 한 번 더 고를 때 / 오개념: 처음부터 Eedi 후보와 함께 보여준다.
    출처는 문항_KC.csv의 source, 선지_진단.csv의 mc_source(Eedi/보충)
  - 정답 키가 확정되지 않은 문항은 뺀다.
  - steps_run을 주면 make_steps.py가 만든 풀이단계.jsonl을 읽고 풀이 호출을 하지 않는다. 문항도 그 파일에 있는 것만
    (해설 없는 문항 포함). 정답 불일치(solution_ok=False)와 제외(exclude) 문항은 돌리지 않는다. steps_run이 없으면 예전처럼 실행마다 해설로 풀이를 새로 만들고, 해설 없는 문항은 뺀다.
  - 풀이의 최종 답이 정답과 다르면(solution_ok=False) 그 문항의 KC·오답 진단은 채택하지 않는다(파일에는 남긴다).
"""

import json
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "공통"))
sys.path.insert(0, str(HERE.parent))  # mapping_common.py

import pandas as pd  # noqa: E402

import data_io  # noqa: E402
import eedi_search  # noqa: E402
import llm_client  # noqa: E402
import mapping_common as mc  # noqa: E402
import paths  # noqa: E402
import settings  # noqa: E402

# ── 실험 설정. 명령줄 --키 값으로 바꿀 수 있다 ──────────
CONFIG = {
    "provider": "openai",
    "model": "gpt-6-luna",
    "prompt_file": "prompt.md",
    "prompt_stage": 2,                   # 1 목록만 / 2 +원칙 / 3 +원칙+예시
    "kc_k": 15,                          # 단계마다 보여줄 KC 후보 수 (질의 3개 검색 결과를 합친 뒤)
    "mc_k": 20,                          # 오답마다 보여줄 오개념 후보 수 (질의 3개 검색 결과를 합친 뒤)
    "version": "v2",                     # 실행 ID에 붙는 판 이름. v2: 질의 3개 검색 + 비슷한 후보 중 고르는 기준
    "option_table_run": None,            # 1_build_option_table 실행 ID (None이면 최신)
    "steps_run": None,                   # make_steps.py 실행 ID. 주면 그 풀이 단계를 쓴다(풀이 고정)
    "knowledge": settings.TARGET_KNOWLEDGE,
    "supplement": 1,                     # 1이면 Eedi에서 "후보에 없음"일 때 보충목록.csv로 한 번 더 고른다
    "repeat": 0,                         # 반복 실행 번호. 0이 기본, 1·2·…로 주면 같은 설정을 캐시 없이 새로 호출한다(안정성 측정)
    "limit": 0,                          # 0이면 전체. 시험 실행용으로 앞에서부터 n문항만
    "workers": 8,
}

CACHE_DIR = HERE / "_cache"
EXCLUDED_KEY_STATUS = {"blocked_source_defect", "unresolved"}
CONFIDENCE = ["High", "Medium", "Low"]

_obj = lambda props: {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}
_str, _num = {"type": "string"}, {"type": "number"}
_list = {"type": "array", "items": _str}
OUTPUT_SCHEMA = {
    "solve": _obj({"steps": {"type": "array", "items": _obj({"text": _str, "skill_en": _str, "skill_en_alt": _list})},
                   "final_answer": _list}),
    "kc": _obj({"steps": {"type": "array", "items": _obj({
        "step_index": {"type": "integer"}, "kc_ids": _list,
        "confidence": {"type": "string", "enum": CONFIDENCE},
        "none_reason": {"type": "string", "enum": ["", "수학 기능 없음", "후보에 없음"]}})}}),
    "diagnose": _obj({"diverge_step": {"type": "integer"}, "trace": _str, "error_ko": _str, "error_en": _str, "error_en_alt": _list,
                      "guess_prob": _num}),
    "mc": _obj({"misconception_ids": _list, "confidence": {"type": "string", "enum": CONFIDENCE},
                "none_reason": {"type": "string", "enum": ["", "찍기", "단순 실수", "문제 오독", "후보에 없음"]}}),
}


# ---------------------------------------------------------------- 정답 대조
_FRAC = re.compile(r"\\d?frac\{([^{}]*)\}\{([^{}]*)\}")


def _norm(tok):
    s = str(tok).strip().replace("−", "-").replace("\\left", "").replace("\\right", "")
    s = s.replace("\\(", "").replace("\\)", "").strip("$")
    circled = re.search(r"[①②③④⑤]", s)
    if circled:   # "② 0"처럼 선지 번호에 값을 붙여 쓴 경우
        return circled.group()
    stripped = re.sub(r"[가-힣]+", "", s).replace(" ", "")   # "B 선수" → "B"
    s = stripped or s.replace(" ", "")   # 한글뿐인 답("교환법칙")은 그대로 비교한다. 지우면 모든 한글 답이 같아진다
    s = _FRAC.sub(r"(\1)/(\2)", s)
    v = mc.to_value(s)
    return v if v is not None else s.lower()


def _split_fracs(tokens):
    """분자·분모를 칸 두 개로 받는 문항: "\\frac{86}{21}" 하나를 ["86", "21"]로"""
    out = []
    for t in tokens:
        m = _FRAC.search(str(t).replace("\\(", "").replace("\\)", ""))
        out += [m.group(1), m.group(2)] if m else [t]
    return out


def answer_ok(final_answer, key):
    """LLM 최종 답(값 목록)이 허용 정답 벡터 중 하나와 같은가. 순서형은 순서까지, 무순·복수선택은 묶음으로 비교"""
    raw = [t for t in final_answer if str(t).strip()]
    for tokens in (raw, _split_fracs(raw)):
        got = [_norm(t) for t in tokens]
        for v in key["expected_vectors"]:
            want = [_norm(t) for t in v]
            if key.get("mode") == "ordered" and got == want:
                return True
            if key.get("mode") != "ordered" and Counter(map(str, got)) == Counter(map(str, want)):
                return True
    return False


# ---------------------------------------------------------------- 호출
def _chat(cfg, section, schema, **vars):
    p = llm_client.load_prompt(HERE / cfg["prompt_file"], cfg["prompt_stage"], **vars)
    return llm_client.chat(cfg["provider"], p["system"], p[section], schema=OUTPUT_SCHEMA[schema],
                           model=cfg["model"], cache_dir=CACHE_DIR, sample=cfg["repeat"])["parsed"]


_SUP = {}


def _supplement(kind):
    """보충목록.csv: Eedi에 없는 수 분류 KC·오개념. Eedi 검색에서 "후보에 없음"일 때만 후보로 보여준다"""
    if kind not in _SUP:
        t = pd.read_csv(HERE / "보충목록.csv", dtype=str)
        _SUP[kind] = [{"id": r.id, "name_en": r.name_en, "name_ko": r.name_ko} for r in t[t.kind == kind].itertuples()]
    return _SUP[kind]


def _multi_search(kind, queries, k):
    """같은 뜻을 다른 말로 쓴 질의 여러 개로 검색해 합친다(항목별 최고 유사도 순으로 k개).
    질의 하나만 쓰면 표현이 조금만 달라도 후보가 크게 바뀌어 실행마다 다른 오개념을 고르게 된다"""
    queries = [q for q in dict.fromkeys(q.strip() for q in queries if q) if q]
    if not queries:
        return []
    best = {}
    for res in eedi_search.search(kind, queries, k):
        for c in res:
            if c["id"] not in best or c["score"] > best[c["id"]]["score"]:
                best[c["id"]] = c
    return sorted(best.values(), key=lambda c: -c["score"])[:k]


def _cand_lines(cands):
    return "\n".join(f"{c['id']} | {c['name_en']} | {c['name_ko']}" for c in cands)


def run_item(cfg, packet, wrong_rows, fixed=None):
    item_id = packet["item_id"]
    base = mc.item_vars(packet, wrong_rows[0] if wrong_rows else _dummy_row())
    v = {k: base[k] for k in ("question", "options", "answer", "explanation")}
    out = {"solve": None, "kc_rows": [], "diag_rows": [], "cand_rows": []}

    if fixed:   # make_steps.py가 만든 풀이 (정답 대조도 그때 한 결과)
        solve, ok = fixed, bool(fixed["solution_ok"])
    else:
        solve = _chat(cfg, "user", "solve", **v)
        ok = answer_ok(solve["final_answer"], packet["answer_key"])
    steps = solve["steps"]
    out["solve"] = {"item_id": item_id, "solution_ok": ok, "final_answer": json.dumps(solve["final_answer"], ensure_ascii=False),
                    "expected": json.dumps(packet["answer_key"]["expected_vectors"], ensure_ascii=False),
                    "n_steps": len(steps), "source": fixed.get("source", "") if fixed else "해설"}

    # 단계마다 KC 검색 → 선택
    found = {i: _multi_search("kc", [s["skill_en"]] + s.get("skill_en_alt", []), cfg["kc_k"])
             for i, s in enumerate(steps, 1) if s["skill_en"].strip()}
    blocks = []
    for i, s in enumerate(steps, 1):
        cands = found.get(i, [])
        out["cand_rows"] += [{"item_id": item_id, "option_row_id": "", "kind": "kc", "step_index": i, "rank": r + 1,
                              "id": c["id"], "score": c["score"]} for r, c in enumerate(cands)]
        blocks.append(f"[{i}단계] {s['text']}\n" + (_cand_lines(cands) if cands else "(수학 기능 없음: 후보 없음)"))
    picked = _chat(cfg, "KC선택", "kc", **v, steps_with_candidates="\n\n".join(blocks))["steps"]
    by_step = {p["step_index"]: p for p in picked}
    chosen = {}   # 단계 → (KC 목록, 선택 결과, 출처, 버린 ID)
    for i in range(1, len(steps) + 1):
        p = by_step.get(i, {"kc_ids": [], "confidence": "Low", "none_reason": "후보에 없음"})
        valid = {c["id"] for c in found.get(i, [])}
        chosen[i] = ([k for k in p["kc_ids"] if k in valid], p, "Eedi", [x for x in p["kc_ids"] if x not in valid])

    # Eedi에서 못 고른 단계만 보충 목록으로 한 번 더
    sup = _supplement("kc") if cfg["supplement"] else []
    miss = [i for i, s in enumerate(steps, 1) if s["skill_en"].strip() and not chosen[i][0]
            and (chosen[i][1]["none_reason"] or "후보에 없음") == "후보에 없음"]
    if sup and miss:
        blocks = [f"[{i}단계] {steps[i - 1]['text']}\n" + _cand_lines(sup) for i in miss]
        again = {p["step_index"]: p for p in _chat(cfg, "KC선택", "kc", **v, steps_with_candidates="\n\n".join(blocks))["steps"]}
        valid = {c["id"] for c in sup}
        for i in miss:
            p = again.get(i)
            if p and any(k in valid for k in p["kc_ids"]):
                chosen[i] = ([k for k in p["kc_ids"] if k in valid], p, "보충", chosen[i][3])
        out["cand_rows"] += [{"item_id": item_id, "option_row_id": "", "kind": "kc보충", "step_index": i, "rank": r + 1,
                              "id": c["id"], "score": ""} for i in miss for r, c in enumerate(sup)]

    step_kcs = {}
    for i, s in enumerate(steps, 1):
        ids, p, src, dropped = chosen[i]
        step_kcs[i] = ids
        for k in ids or [""]:
            out["kc_rows"].append({"item_id": item_id, "kc_id": k, "kc_group": "", "step_index": i, "step": s["text"],
                                   "in_candidates": "" if not k else 1, "skill_en": s["skill_en"],
                                   "confidence": p["confidence"] if k else "",
                                   "none_reason": "" if k else (p["none_reason"] or "후보에 없음"),
                                   "source": src if k else "", "dropped_ids": ";".join(dropped)})

    # 오답 선지마다 어긋난 단계 → 오개념 검색 → 선택
    step_text = "\n".join(f"{i}. {s['text']} (KC: {', '.join(step_kcs[i]) or '-'})" for i, s in enumerate(steps, 1))
    for row in wrong_rows:
        tv = mc.item_vars(packet, row)
        d = _chat(cfg, "오답진단", "diagnose", **v, steps=step_text, target_option=tv["target_option"],
                  n_chosen=tv["n_chosen"], wrong_share=tv["wrong_share"])
        k = d["diverge_step"] if 1 <= d["diverge_step"] <= len(steps) else 0
        cands = _multi_search("mc", [d["error_en"]] + d.get("error_en_alt", []), cfg["mc_k"]) or             _multi_search("mc", [d["error_ko"] or d["trace"] or str(row.option_value)], cfg["mc_k"])
        out["cand_rows"] += [{"item_id": item_id, "option_row_id": row.option_row_id, "kind": "mc", "step_index": k,
                              "rank": r + 1, "id": c["id"], "score": c["score"]} for r, c in enumerate(cands)]
        mv = dict(question=v["question"], target_option=tv["target_option"],
                  diverge_text=steps[k - 1]["text"] if k else "(어느 단계와도 관계없음)", trace=d["trace"],
                  error_ko=d["error_ko"])
        sup = _supplement("mc") if cfg["supplement"] else []   # 오개념은 보충 목록을 Eedi 후보와 함께 보여준다
        m = _chat(cfg, "오개념선택", "mc", **mv, misconception_candidates=_cand_lines(cands),
                  supplement_candidates=_cand_lines(sup) if sup else "(없음)")
        valid = {c["id"] for c in cands + sup}
        ids = [x for x in m["misconception_ids"] if x in valid]
        src = ("보충" if ids[0].startswith("MC-N") else "Eedi") if ids else ""
        out["diag_rows"].append({
            "option_row_id": row.option_row_id, "item_id": item_id, "option_value": row.option_value,
            "n_chosen": row.n_chosen, "diverge_step": k,
            "kc_correct": ";".join(dict.fromkeys(x for j in range(1, k) for x in step_kcs[j])) if k else "",
            "kc_error": ";".join(step_kcs.get(k, [])), "trace": d["trace"],
            "trace_reproduced": mc.reproduces(d["trace"], row.option_value), "error_ko": d["error_ko"],
            "error_en": d["error_en"], "guess_prob": d["guess_prob"], "misconception_ids": ";".join(ids),
            "mc_confidence": m["confidence"] if ids else "", "mc_source": src, "none_reason": "" if ids else (m["none_reason"] or "후보에 없음"),
            "top_candidate": cands[0]["id"], "top_score": cands[0]["score"]})
    return out


def _dummy_row():
    return pd.Series({"option_label": "", "option_value": "", "is_correct": "1", "n_chosen": "", "wrong_share": "",
                      "blank_index": ""})


# ---------------------------------------------------------------- Q행렬
def q_matrix(options, solve, kc_rows, diag):
    """행 = 선지표의 선지, 열 = KC + 오개념. solution_ok인 문항만"""
    ok = set(solve.loc[solve.solution_ok, "item_id"])
    item_kcs = kc_rows[kc_rows.kc_id != ""].groupby("item_id").kc_id.apply(lambda s: list(dict.fromkeys(s)))
    dg = diag.set_index("option_row_id")
    long = []
    for r in options[options.item_id.isin(ok)].itertuples():
        if str(r.is_correct) == "1":
            long += [(r.option_row_id, k, 1) for k in item_kcs.get(r.item_id, [])]
        elif r.option_row_id in dg.index:
            d = dg.loc[r.option_row_id]
            long += [(r.option_row_id, k, 1) for k in filter(None, str(d.kc_correct).split(";"))]
            long += [(r.option_row_id, m, 1) for m in filter(None, str(d.misconception_ids).split(";"))]
    q = mc.to_wide(pd.DataFrame(long, columns=["option_row_id", "attribute_id", "value"]), fill=0)
    return q.reindex(options[options.item_id.isin(ok)].option_row_id, fill_value=0)


def main():
    cfg = data_io.parse_config(CONFIG)
    for key in ("limit", "workers", "supplement", "repeat"):
        cfg[key] = int(cfg[key])
    rep = f"-r{cfg['repeat']}" if cfg["repeat"] else ""
    fs = "-fs" if cfg.get("steps_run") else ""
    run = data_io.new_run(HERE, f"2-KC3-윤서-{cfg['version']}{fs}-{cfg['model']}-p{cfg['prompt_stage']}{rep}", cfg)
    items = data_io.load_items(cfg["knowledge"])
    items = items[~items.answer_key_status.isin(EXCLUDED_KEY_STATUS)]
    fixed = {}
    if cfg.get("steps_run"):
        with open(HERE / "결과" / cfg["steps_run"] / "풀이단계.jsonl", encoding="utf-8") as f:
            fixed = {r["item_id"]: r for r in map(json.loads, f)   # 정답 불일치·제외 문항은 돌리지 않는다
                     if r.get("steps") and r["solution_ok"] and not r.get("exclude")}
        items = items[items.item_id.isin(set(fixed))]
    else:
        items = items[items.explanation_text.str.strip() != ""]
    if cfg["limit"]:
        items = items.head(cfg["limit"])
    packets = data_io.load_item_packets(set(items.item_id))
    opt_dir = (paths.STAGE2 / "결과" / cfg["option_table_run"] if cfg.get("option_table_run")
               else data_io.latest_run(paths.STAGE2, "2-1-선지표"))
    options = data_io._csv(opt_dir / "선지표.csv")
    cfg["option_table_run"] = opt_dir.name   # 실제로 쓴 선지표를 기록한다(vote.py가 같은 선지표를 쓴다)
    (run.dir / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    options = options[(options.excluded == "0") & (options.option_type != "기타") & options.item_id.isin(set(items.item_id))]
    wrong = {i: list(g.itertuples()) for i, g in options[options.is_correct == "0"].groupby("item_id")}

    def one(item_id):
        try:
            return run_item(cfg, packets[item_id], wrong.get(item_id, []), fixed.get(item_id)), None
        except Exception as e:  # 한 문항이 실패해도 나머지는 계속한다. 다시 실행하면 캐시된 호출은 건너뛴다
            return None, {"item_id": item_id, "error": f"{type(e).__name__}: {e}"}

    ids = [i for i in items.item_id if i in packets]
    eedi_search.search("kc", ["warm up"], 1), eedi_search.search("mc", ["warm up"], 1)   # 색인을 먼저 만든다(스레드 경합 방지)
    with ThreadPoolExecutor(max_workers=cfg["workers"]) as pool:
        results = list(pool.map(one, ids))
    done = [r for r, _ in results if r]
    errors = pd.DataFrame([e for _, e in results if e], columns=["item_id", "error"])
    solve = pd.DataFrame([r["solve"] for r in done])
    kc_rows = pd.DataFrame([x for r in done for x in r["kc_rows"]])
    diag = pd.DataFrame([x for r in done for x in r["diag_rows"]])
    cands = pd.DataFrame([x for r in done for x in r["cand_rows"]])

    for name, df in (("풀이검사", solve), ("문항_KC", kc_rows), ("선지_진단", diag), ("검색후보", cands), ("오류", errors)):
        df.to_csv(run.dir / f"{name}.csv", index=False, encoding="utf-8-sig")
    q_matrix(options, solve, kc_rows, diag).to_csv(run.dir / "Q_선지.csv", encoding="utf-8-sig")

    okd = diag[diag.item_id.isin(set(solve.loc[solve.solution_ok, "item_id"]))] if len(diag) else diag
    metrics = {
        "n_items": len(ids), "n_errors": len(errors), "solution_ok": int(solve.solution_ok.sum()) if len(solve) else 0,
        "kc_steps_with_kc": f"{(kc_rows.kc_id != '').sum()}/{len(kc_rows)}" if len(kc_rows) else "",
        "kc_confidence": kc_rows[kc_rows.kc_id != ""].confidence.value_counts().to_dict() if len(kc_rows) else {},
        "n_wrong_options": len(okd),
        "wrong_with_mc": int((okd.misconception_ids != "").sum()) if len(okd) else 0,
        "mc_confidence": okd[okd.misconception_ids != ""].mc_confidence.value_counts().to_dict() if len(okd) else {},
        "none_reason": okd.none_reason.value_counts().to_dict() if len(okd) else {},
        "kc_source": kc_rows[kc_rows.kc_id != ""].source.value_counts().to_dict() if len(kc_rows) else {},
        "mc_source": okd[okd.misconception_ids != ""].mc_source.value_counts().to_dict() if len(okd) else {},
    }
    print(json.dumps(metrics, ensure_ascii=False, indent=1))
    data_io.finish_run(run, metrics, note=f"KC배정 3번 풀이단계(윤서) {cfg['model']}" + (f" 풀이고정 {cfg['steps_run']}" if fs else ""))


if __name__ == "__main__":
    main()
