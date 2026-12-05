"""
[KC 배정 3번 (윤서) / 풀이 단계 고정] 문항마다 풀이 단계를 한 번만 만들어 파일로 남긴다.
run.py --steps-run <이 실행ID>로 주면 run.py는 풀이를 새로 만들지 않고 이 파일을 읽어 KC 선택부터 한다.
그래서 반복 실행(--repeat 1, 2, …)끼리 단계가 같고, 단계마다 KC를 다수결할 수 있다(vote.py).

실행 (레포 루트에서):
  python "2단계 Q행렬/2_KC배정_풀이단계_윤서/make_steps.py" --limit 10             # 시험
  python "2단계 Q행렬/2_KC배정_풀이단계_윤서/make_steps.py"                        # 5개 지식 전체
  python "2단계 Q행렬/2_KC배정_풀이단계_윤서/make_steps.py" --source direct --sample 50
      # 검증용: 해설 있는 문항 50개를 해설·정답 없이 풀게 한다. 같은 문항의 해설 풀이와 run.py 결과(KC)를 비교한다

입력: 분석 데이터/문항.csv, 문항 입력자료(jsonl)
출력: 결과/2-KC3-윤서-steps-<모델>-<날짜>-<번호>/
  풀이단계.jsonl  문항 한 줄: item_id, knowledge, source(해설/직접), solution_ok, final_answer, expected, attempts, steps
                  사람이 단계를 고치면 그 줄에 "edited": true를 붙인다 (run.py는 고친 내용을 그대로 쓴다)
  풀이검사.csv    문항마다 source, solution_ok, attempts, n_steps
  검토목록.csv    사람이 볼 문항. 정답 불일치 / 해설 없음(직접 풀이) 전부 / 지식마다 무작위 review_n개

규칙
  - source=auto: 해설이 있으면 해설을 따라 풀이(prompt.md ## user, 정답·해설을 보여 줌),
    없으면 정답·해설 없이 직접 풀이(## 풀이직접) 후 정답 키와 대조한다
  - 최종 답이 정답과 다르면 다른 샘플 번호로 최대 retries번 다시 만든다. 그래도 다르면 solution_ok=False로 남기고
    검토목록에 넣는다. run.py는 solution_ok=False 문항의 KC·오답 진단을 채택하지 않는다
  - 정답과 맞은 풀이의 단계 문장은 fix_steps.clean_text로 정리한다(해설 오타 지적·검토 의견 삭제, 평서체)
  - 정답 키가 확정되지 않은 문항(blocked_source_defect, unresolved)은 뺀다
"""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "공통"))
sys.path.insert(0, str(HERE.parent))  # mapping_common.py

import pandas as pd  # noqa: E402

import data_io  # noqa: E402
import llm_client  # noqa: E402
import mapping_common as mc  # noqa: E402
import settings  # noqa: E402
from fix_steps import clean_text  # noqa: E402
from run import CACHE_DIR, EXCLUDED_KEY_STATUS, OUTPUT_SCHEMA, _dummy_row, answer_ok  # noqa: E402

CONFIG = {
    "provider": "openai",
    "model": "gpt-6.1-terra",
    "prompt_file": "prompt.md",
    "prompt_stage": 2,
    "knowledge": settings.TARGET_KNOWLEDGE,
    "source": "auto",       # auto: 해설 있으면 해설 풀이, 없으면 직접 풀이 / direct: 모두 직접 풀이(검증용)
    "only_missing": 0,      # 1이면 해설 없는 문항만 (시험·재생성용)
    "sample": 0,            # 0이면 전체. n이면 해설 있는 문항에서 무작위 n개 (source=direct 검증용)
    "retries": 2,           # 정답과 다를 때 다시 만드는 횟수
    "review_n": 10,         # 지식마다 검토목록에 넣을 무작위 문항 수
    "seed": 0,
    "limit": 0,
    "workers": 8,
}


def solve_item(cfg, packet, direct):
    v = mc.item_vars(packet, _dummy_row())
    p = llm_client.load_prompt(HERE / cfg["prompt_file"], cfg["prompt_stage"],
                               **{k: v[k] for k in ("question", "options", "answer", "explanation")})
    section = "풀이직접" if direct else "user"
    first = None
    for attempt in range(cfg["retries"] + 1):
        out = llm_client.chat(cfg["provider"], p["system"], p[section], schema=OUTPUT_SCHEMA["solve"],
                              model=cfg["model"], cache_dir=CACHE_DIR, sample=attempt)["parsed"]
        ok = answer_ok(out["final_answer"], packet["answer_key"])
        first = first or out
        if ok:
            return out, True, attempt + 1
    return first, False, cfg["retries"] + 1


def main():
    cfg = data_io.parse_config(CONFIG)
    for key in ("only_missing", "sample", "retries", "review_n", "seed", "limit", "workers"):
        cfg[key] = int(cfg[key])
    tag = "-direct" if cfg["source"] == "direct" else ""
    run = data_io.new_run(HERE, f"2-KC3-윤서-steps{tag}-{cfg['model']}", cfg)

    items = data_io.load_items(cfg["knowledge"])
    items = items[~items.answer_key_status.isin(EXCLUDED_KEY_STATUS)]
    has_expl = items.explanation_text.str.strip() != ""
    if cfg["only_missing"]:
        items = items[~has_expl]
    elif cfg["sample"]:
        items = items[has_expl].sample(n=min(cfg["sample"], int(has_expl.sum())), random_state=cfg["seed"])
    if cfg["limit"]:
        items = items.head(cfg["limit"])
    packets = data_io.load_item_packets(set(items.item_id))
    meta = items.set_index("item_id")

    def one(item_id):
        direct = cfg["source"] == "direct" or not meta.loc[item_id, "explanation_text"].strip()
        try:
            out, ok, n = solve_item(cfg, packets[item_id], direct)
        except Exception as e:  # 다시 실행하면 캐시된 호출은 건너뛴다
            return None, {"item_id": item_id, "error": f"{type(e).__name__}: {e}"}
        return {"item_id": item_id, "knowledge": meta.loc[item_id, "knowledge_name"],
                "source": "직접" if direct else "해설", "solution_ok": ok, "attempts": n,
                "final_answer": out["final_answer"], "expected": packets[item_id]["answer_key"]["expected_vectors"],
                "steps": [{**s, "text": clean_text(s["text"])} for s in out["steps"]] if ok else out["steps"],
                "model": cfg["model"]}, None

    ids = [i for i in items.item_id if i in packets]
    with ThreadPoolExecutor(max_workers=cfg["workers"]) as pool:
        results = list(pool.map(one, ids))
    rows = [r for r, _ in results if r]
    errors = pd.DataFrame([e for _, e in results if e], columns=["item_id", "error"])

    with open(run.dir / "풀이단계.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    check = pd.DataFrame([{"item_id": r["item_id"], "knowledge": r["knowledge"], "source": r["source"],
                           "solution_ok": r["solution_ok"], "attempts": r["attempts"], "n_steps": len(r["steps"])}
                          for r in rows])
    check.to_csv(run.dir / "풀이검사.csv", index=False, encoding="utf-8-sig")
    errors.to_csv(run.dir / "오류.csv", index=False, encoding="utf-8-sig")

    # 검토목록: 정답 불일치, 직접 풀이, 지식별 무작위 표본
    reason = {}
    for r in rows:
        if not r["solution_ok"]:
            reason[r["item_id"]] = "정답 불일치"
        elif r["source"] == "직접" and cfg["source"] != "direct":
            reason[r["item_id"]] = "해설 없음(직접 풀이)"
    rest = check[~check.item_id.isin(reason)]
    for _, g in rest.groupby("knowledge"):
        for i in g.sample(n=min(cfg["review_n"], len(g)), random_state=cfg["seed"]).item_id:
            reason[i] = "표본 검토"
    by_id = {r["item_id"]: r for r in rows}
    review = pd.DataFrame([{
        "item_id": i, "reason": why, "knowledge": by_id[i]["knowledge"], "source": by_id[i]["source"],
        "question": meta.loc[i, "question_text"], "expected": json.dumps(by_id[i]["expected"], ensure_ascii=False),
        "final_answer": json.dumps(by_id[i]["final_answer"], ensure_ascii=False),
        "steps": "\n".join(f"{k}. {s['text']} [{s['skill_en'] or '-'}]" for k, s in enumerate(by_id[i]["steps"], 1)),
        "ok": "", "memo": ""} for i, why in reason.items()])
    review.to_csv(run.dir / "검토목록.csv", index=False, encoding="utf-8-sig")

    metrics = {"n_items": len(ids), "n_errors": len(errors),
               "source": check.source.value_counts().to_dict() if len(check) else {},
               "solution_ok": int(check.solution_ok.sum()) if len(check) else 0,
               "ok_by_source": check.groupby("source").solution_ok.mean().round(3).to_dict() if len(check) else {},
               "retried": int((check.attempts > 1).sum()) if len(check) else 0,
               "review": review.reason.value_counts().to_dict() if len(review) else {}}
    print(json.dumps(metrics, ensure_ascii=False, indent=1))
    data_io.finish_run(run, metrics, note=f"KC배정 3번 풀이단계 고정 {cfg['model']}")


if __name__ == "__main__":
    main()
