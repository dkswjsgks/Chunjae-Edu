"""
[2단계 Q행렬 / KC 배정 3번: 풀이 단계 기반 (윤서)] 해설로 풀이 단계를 쓰고, 단계마다 Eedi KC를 검색해 고른다.
오답 선지마다 어느 단계에서 어긋났는지 추정하고, 그 잘못을 문장으로 Eedi 오개념에서 검색해 고른다.

실행 (레포 루트에서):
  python "2단계 Q행렬/c-prompt/run_cprompt.py" --limit 5

입력: 분석 데이터/문항.csv, 문항 입력자료(jsonl), 2단계 선지표, 외부 자료/Eedi (Number 영역)
출력: 결과/<실행ID>/
  풀이검사.csv     item_id, solution_ok(최종 답이 정답과 같은가), final_answer, expected, n_steps
  문항_KC.csv      item_id, kc_id, kc_group, step_index, step, in_candidates (2_문항KC배정과 같은 열) + skill_en, confidence, none_reason
  선지_진단.csv    오답 선지마다 어긋난 단계, 바르게 쓴 KC(그 앞 단계), 어긋난 단계 KC, 추정 과정, 오개념, 확신도
  Q_선지.csv       행 = 선지(선지표 ID), 열 = KC + 오개념, 값 0/1. 정답 선지는 모든 단계 KC, 오답 선지는 어긋난 단계 앞의 KC + 고른 오개념
  검색후보.csv     단계·오답마다 Eedi 검색 후보와 보충 후보 (Eedi 유사도 포함)
프롬프트: SV/1-1.S.Zeroshot, KV/1-2.K.Zeroshot+Conf, MV/1.1.M.Zeroshot

규칙
  - KC는 Eedi 검색 상위 15개와 보충목록.csv 후보를 함께 보여주고 한 번에 고른다.
    오개념은 Eedi 검색 상위 20개와 보충목록.csv 후보를 함께 보여주고 한 번에 고른다.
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
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
HERE = SCRIPT_DIR.parent / "2_KC배정_풀이단계_윤서"
sys.path.insert(0, str(HERE.parents[1] / "공통"))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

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
    "model": "gpt-5.6-luna",
    "prompt_files": {
        "solve": "SV/1-1.S.Zeroshot",
        "kc": "KV/1-2.K.Zeroshot+Conf",
        "diagnose": "MV/1.1.M.Zeroshot",
        "mc": "MV/1.1.M.Zeroshot",
    },
    "solve_prompt": "",                  # 비면 prompt_files["solve"] 사용
    "solve_examples": "",                # 비면 예시 없음. 지정하면 ## 예시를 추가
    "kc_prompt": "",                     # 비면 prompt_files["kc"] 사용
    "kc_examples": "",                   # 지정하면 KC 프롬프트에 예시 파일을 추가한다
    "prompt_stage": 2,                   # 1 목록만 / 2 +원칙 / 3 +원칙+예시
    "kc_k": 15,                          # 단계마다 보여줄 KC 후보 수 (질의 3개 검색 결과를 합친 뒤)
    "mc_k": 20,                          # 오답마다 보여줄 오개념 후보 수 (질의 3개 검색 결과를 합친 뒤)
    "version": "c-prompt-v2",
    "option_table_run": None,            # 1_build_option_table 실행 ID (None이면 최신)
    "steps_run": None,                   # make_steps.py 실행 ID. 주면 그 풀이 단계를 쓴다(풀이 고정)
    "knowledge": settings.TARGET_KNOWLEDGE,
    "supplement": 1,                     # 1이면 보충목록.csv 후보를 Eedi 후보와 함께 제시한다
    "repeat": 0,                         # 반복 실행 번호. 0이 기본, 1·2·…로 주면 같은 설정을 캐시 없이 새로 호출한다(안정성 측정)
    "limit": 5,                          # c-prompt 시험 실행: 앞에서부터 최대 5문항
    "per_knowledge_limit": 0,            # 지식마다 앞에서부터 최대 N문항. 0이면 제한 없음
    "include_low_kc": True,               # Low 확신도 KC를 결과에 포함할지 여부
    "workers": 8,
}

CACHE_DIR = HERE / "_cache"
EXCLUDED_KEY_STATUS = {"blocked_source_defect", "unresolved"}
CONFIDENCE = ["", "High", "Medium", "Low"]

_obj = lambda props: {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}
_str, _num = {"type": "string"}, {"type": "number"}
_list = {"type": "array", "items": _str}
_skill_alt = {"type": "array", "items": _str, "minItems": 2, "maxItems": 2}
OUTPUT_SCHEMA = {
    "solve": _obj({"steps": {"type": "array", "items": _obj({"text": _str, "skill_en": _str, "skill_en_alt": _skill_alt})},
                   "final_answer": _list}),
    "kc": _obj({"steps": {"type": "array", "items": _obj({
        "step_index": {"type": "integer"},
        "kc_selections": {"type": "array", "items": _obj({
            "kc_id": _str,
            "confidence": {"type": "string", "enum": CONFIDENCE},
        })},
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
    prompt_file = cfg.get("solve_prompt") if schema == "solve" and cfg.get("solve_prompt") else cfg["prompt_files"][schema]
    if schema == "kc" and cfg.get("kc_prompt"):
        prompt_file = cfg["kc_prompt"]
    p = llm_client.load_prompt(SCRIPT_DIR / prompt_file, cfg["prompt_stage"], **vars)
    if schema == "solve" and cfg.get("solve_examples"):
        text = (SCRIPT_DIR / cfg["solve_examples"]).read_text(encoding="utf-8")
        examples = text.split("## 예시", 1)[1].strip() if "## 예시" in text else text.strip()
        p["system"] += "\n\n[예시]\n" + examples
    if schema == "kc" and cfg.get("kc_examples"):
        examples = (SCRIPT_DIR / cfg["kc_examples"]).read_text(encoding="utf-8").strip()
        if not examples:
            raise ValueError(f"KC 예시 파일이 비어 있음: {cfg['kc_examples']}")
        p["system"] += "\n\n[예시]\n" + examples
    output_schema = OUTPUT_SCHEMA[schema]
    if schema == "mc" and prompt_file == "MV/1.5.M.Zeroshot":
        support = _obj({"id": _str, "paths": {"type": "array", "items": {"type": "integer", "enum": [1, 2, 3]}}})
        output_schema = _obj({**output_schema["properties"], "supporting_paths": {"type": "array", "items": support}})
    return llm_client.chat(cfg["provider"], p["system"], p[section], schema=output_schema,
                           model=cfg["model"], cache_dir=CACHE_DIR, sample=cfg["repeat"])["parsed"]


_SUP = {}


def _supplement(kind):
    """Eedi 후보와 함께 제시할 보충 KC·오개념 목록"""
    if kind not in _SUP:
        t = pd.read_csv(SCRIPT_DIR / "보충목록.csv", dtype=str)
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
    kc_supplement = _supplement("kc") if cfg["supplement"] else []
    candidate_pools = {}
    blocks = []
    for i, s in enumerate(steps, 1):
        eedi_cands = found.get(i, [])
        eedi_ids = {c["id"] for c in eedi_cands}
        extra_cands = [c for c in kc_supplement if c["id"] not in eedi_ids] if s["skill_en"].strip() else []
        cands = eedi_cands + extra_cands
        candidate_pools[i] = cands
        out["cand_rows"] += [{"item_id": item_id, "option_row_id": "", "kind": "kc", "step_index": i, "rank": r + 1,
                              "id": c["id"], "score": c["score"]} for r, c in enumerate(eedi_cands)]
        out["cand_rows"] += [{"item_id": item_id, "option_row_id": "", "kind": "kc보충", "step_index": i, "rank": r + 1,
                              "id": c["id"], "score": ""} for r, c in enumerate(extra_cands)]
        blocks.append(f"[{i}단계] {s['text']}\n" + (_cand_lines(cands) if cands else "(수학 기능 없음: 후보 없음)"))
    picked = _chat(cfg, "user", "kc", **v, steps_with_candidates="\n\n".join(blocks))["steps"]
    by_step = {p["step_index"]: p for p in picked}
    chosen = {}   # 단계 → (KC 목록, 선택 결과, 출처별 KC, KC별 확신도, 버린 ID)
    for i in range(1, len(steps) + 1):
        p = by_step.get(i, {"kc_selections": [], "none_reason": "후보에 없음"})
        valid = {c["id"] for c in candidate_pools[i]}
        eedi_ids = {c["id"] for c in found.get(i, [])}
        selections = [x for x in p["kc_selections"]
                      if x["kc_id"] in valid and (cfg["include_low_kc"] or x["confidence"] != "Low")]
        ids = [x["kc_id"] for x in selections]
        sources = {k: "Eedi" if k in eedi_ids else "보충" for k in ids}
        confidences = {x["kc_id"]: x["confidence"] for x in selections}
        chosen[i] = (ids, p, sources, confidences, [x["kc_id"] for x in p["kc_selections"] if x["kc_id"] not in valid])

    step_kcs = {}
    for i, s in enumerate(steps, 1):
        ids, p, sources, confidences, dropped = chosen[i]
        step_kcs[i] = ids
        for k in ids or [""]:
            out["kc_rows"].append({"item_id": item_id, "kc_id": k, "kc_group": "", "step_index": i, "step": s["text"],
                                   "in_candidates": "" if not k else 1, "skill_en": s["skill_en"],
                                   "confidence": confidences.get(k, "") if k else "",
                                   "none_reason": "" if k else (p["none_reason"] or "후보에 없음"),
                                   "source": sources.get(k, "") if k else "", "dropped_ids": ";".join(dropped)})

    # 오답 선지마다 어긋난 단계 → 오개념 검색 → 선택
    step_text = "\n".join(f"{i}. {s['text']} (KC: {', '.join(step_kcs[i]) or '-'})" for i, s in enumerate(steps, 1))
    for row in wrong_rows:
        tv = mc.item_vars(packet, row)
        d = _chat(cfg, "user", "diagnose", **v, steps=step_text, target_option=tv["target_option"],
                  n_chosen=tv["n_chosen"], wrong_share=tv["wrong_share"])
        k = d["diverge_step"] if 1 <= d["diverge_step"] <= len(steps) else 0
        cands = _multi_search("mc", [d["error_en"]] + d.get("error_en_alt", []), cfg["mc_k"]) or             _multi_search("mc", [d["error_ko"] or d["trace"] or str(row.option_value)], cfg["mc_k"])
        # 통합 대상 오개념은 검색 순위를 유지하면서 대표 후보 하나로 제시한다.
        canonical_candidates = {}
        for candidate in cands:
            if candidate["id"] in {"MC-E24999", "MC-E25177"}:
                candidate = dict(candidate, id="MC-E15880",
                                 name_en="Ignores the negative signs when adding positive and negative numbers",
                                 name_ko="양수와 음수를 더할 때 음수의 부호를 무시한다")
            elif candidate["id"] in {"MC-E22356", "MC-E23634"}:
                candidate = dict(candidate, id="MC-E27503",
                                 name_en="Confuses the direction of the inequality when comparing negative numbers",
                                 name_ko="음수를 비교할 때 부등호 방향을 혼동한다")
            elif candidate["id"] == "MC-E21198":
                candidate = dict(candidate, id="MC-E18945",
                                 name_en="Confuses the direction of greater than and less than relationships (in words)",
                                 name_ko="말로 제시된 대소 관계의 방향을 반대로 해석한다")
            elif candidate["id"] in {"MC-E16011", "MC-E27023"}:
                representative = {"MC-E16011": "MC-E15038", "MC-E27023": "MC-E15522"}[candidate["id"]]
                preferred = next((entry for entry in cands if entry["id"] == representative), candidate)
                candidate = dict(preferred, id=representative, score=candidate["score"])
            canonical_candidates.setdefault(candidate["id"], candidate)
        cands = list(canonical_candidates.values())
        out["cand_rows"] += [{"item_id": item_id, "option_row_id": row.option_row_id, "kind": "mc", "step_index": k,
                              "rank": r + 1, "id": c["id"], "score": c["score"]} for r, c in enumerate(cands)]
        mv = dict(question=v["question"], options=v["options"], answer=v["answer"], target_option=tv["target_option"],
                  diverge_text=steps[k - 1]["text"] if k else "(어느 단계와도 관계없음)", trace=d["trace"],
                  error_ko=d["error_ko"])
        sup = _supplement("mc") if cfg["supplement"] else []
        eedi_ids = {c["id"] for c in cands}
        extra_sup = [c for c in sup if c["id"] not in eedi_ids]
        out["cand_rows"] += [{"item_id": item_id, "option_row_id": row.option_row_id, "kind": "mc보충", "step_index": k,
                              "rank": r + 1, "id": c["id"], "score": ""} for r, c in enumerate(extra_sup)]
        m = _chat(cfg, "오개념선택", "mc", **mv, misconception_candidates=_cand_lines(cands),
                  supplement_candidates=_cand_lines(extra_sup) if extra_sup else "(없음)")
        valid = {c["id"] for c in cands + extra_sup}
        ids = [x for x in m["misconception_ids"] if x in valid]
        src = ("보충" if all(x.startswith("MC-N") for x in ids) else "Eedi") if ids else ""
        out["diag_rows"].append({
            "option_row_id": row.option_row_id, "item_id": item_id, "option_value": row.option_value,
            "n_chosen": row.n_chosen, "diverge_step": k,
            "kc_correct": ";".join(dict.fromkeys(x for j in range(1, k) for x in step_kcs[j])) if k else "",
            "kc_error": ";".join(step_kcs.get(k, [])), "trace": d["trace"],
            "trace_reproduced": mc.reproduces(d["trace"], row.option_value), "error_ko": d["error_ko"],
            "error_en": d["error_en"], "guess_prob": d["guess_prob"], "misconception_ids": ";".join(ids),
            "mc_confidence": m["confidence"] if ids else "", "mc_source": src, "none_reason": "" if ids else (m["none_reason"] or "후보에 없음"),
            "top_candidate": cands[0]["id"], "top_score": cands[0]["score"]})
        if "supporting_paths" in m:
            out["diag_rows"][-1]["supporting_paths"] = json.dumps(m["supporting_paths"])
    return out


def _dummy_row():
    return pd.Series({"option_label": "", "option_value": "", "is_correct": "1", "n_chosen": "", "wrong_share": "",
                      "blank_index": ""})


# ---------------------------------------------------------------- Q행렬
def q_matrix(options, solve, kc_rows, diag):
    """행 = 선지표의 선지, 열 = KC + 오개념. solution_ok인 문항만"""
    if solve.empty or "solution_ok" not in solve:
        return pd.DataFrame(index=options.option_row_id)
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
    for key in ("limit", "per_knowledge_limit", "workers", "supplement", "repeat"):
        cfg[key] = int(cfg[key])
    cfg["include_low_kc"] = bool(cfg["include_low_kc"])
    rep = f"-r{cfg['repeat']}" if cfg["repeat"] else ""
    fs = "-fs" if cfg.get("steps_run") else ""
    run = data_io.new_run(SCRIPT_DIR, f"2-KC3-윤서-{cfg['version']}{fs}-{cfg['model']}-p{cfg['prompt_stage']}{rep}", cfg)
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
    if cfg["per_knowledge_limit"]:
        items = items.groupby("knowledge_name", sort=False, group_keys=False).head(cfg["per_knowledge_limit"])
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
    print("Eedi KC·오개념 임베딩 색인 준비 중...", flush=True)
    eedi_search.search("kc", ["warm up"], 1), eedi_search.search("mc", ["warm up"], 1)   # 색인을 먼저 만든다(스레드 경합 방지)
    print(f"문항 처리 시작: {len(ids)}개", flush=True)
    with ThreadPoolExecutor(max_workers=cfg["workers"]) as pool:
        futures = {pool.submit(one, item_id): item_id for item_id in ids}
        results_by_id = {}
        for completed, future in enumerate(as_completed(futures), 1):
            item_id = futures[future]
            result = future.result()
            results_by_id[item_id] = result
            status = "오류" if result[1] else "완료"
            print(f"[{completed}/{len(ids)}] 문항 {item_id}: {status}", flush=True)
        results = [results_by_id[item_id] for item_id in ids]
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
