"""
[KC 배정 3번 (윤서) / 풀이 단계 정리] make_steps.py가 만든 풀이단계.jsonl을 LLM 없이 고친다.

실행 (레포 루트에서):
  python "2단계 Q행렬/2_KC배정_풀이단계_윤서/fix_steps.py" <steps 실행ID>

하는 일
  1. 정답 대조를 다시 한다 (run.answer_ok를 고친 뒤 이미 만든 풀이에 적용)
  2. 단계 문장(text)에서 풀이가 아닌 말을 지운다. 테라는 해설의 오타("해설의 등호는 오기이다"),
     그림 설명과의 차이, "다만 … 증명은 아니다" 같은 검토 의견을 단계 문장에 섞어 쓴다.
     이 문장은 KC 선택·오답 진단 프롬프트에 그대로 들어가므로 뺀다. 해설 없는 문항에서 가끔 나오는 경어체(~입니다)는 ~이다로 바꾼다
  3. EXCLUDE의 문항에 exclude=true와 이유를 붙인다. run.py는 solution_ok=False이거나 exclude인 문항을 돌리지 않는다

원본은 풀이단계_원본.jsonl로 한 번만 남기고(이미 있으면 그대로 둔다), 바뀐 문장은 정리기록.csv에 남긴다.
make_steps.py도 새로 만들 때 clean_text를 같은 방식으로 적용한다.
"""

import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "공통"))
sys.path.insert(0, str(HERE.parent))

import pandas as pd  # noqa: E402

import data_io  # noqa: E402

# 사람이 보고 뺀 문항 (정답과 일치하지만 풀이를 믿기 어려운 것)
EXCLUDE = {
    "40770437": "문항에 식이 없어(그림 설명 없음) 해설 문장만으로 답을 고름",
    "40770211": "해설은 A를 양의 정수로, 그림 설명은 0을 포함한 정수로 봄. 정답 키 확인 필요",
    "40771626": "해설은 교환법칙(①), 그림 설명의 화살표는 결합법칙(②)을 가리킴. 정답 키 확인 필요",
}

POLITE = [("입니다", "이다"), ("큽니다", "크다"), ("작습니다", "작다"), ("합니다", "한다"), ("됩니다", "된다"),
          ("습니다", "다"), ("주세요", "준다")]
NOTE = re.compile(r"해설의|해설에서 |해설 첫|해설에 나열|오기|오타|다만|증명|잘못 적은|잘못 옮긴|바로잡|다른 표기|오류이다"
                  r"|제시되지 않아|그림 설명|알맞은 부등호가 없다|채울 수 없다")


def clean_text(t):
    """단계 문장에서 해설·그림에 대한 검토 의견을 지우고 경어체를 평서체로 바꾼다"""
    s = t
    for a, b in POLITE:
        s = s.replace(a, b)
    s = re.sub(r"\s*\((해설|해설의)[^()]*\)", "", s)                                   # (해설의 … 오타이다.)
    s = re.sub(r"해설[^.,]*?(오기|오타)(이므로|로 보고|로 보며|로 보아),\s*", "", s)       # 해설의 a=6은 오기이므로, …
    s = re.sub(r"(으)?며, 해설[^.]*\.", "다.", s)                                        # …옳지 않으며, 해설의 … 오기이다.
    s = re.sub(r"해설(에 따르면|에 따라|과 같이|에서 비교한|에 따른) ?", "", s)
    keep = [x for x in re.split(r"(?<=[.])\s+", s.strip()) if not NOTE.search(x)]
    return " ".join(keep).strip()


def main():
    from run import answer_ok
    run_dir = HERE / "결과" / sys.argv[1]
    path, orig = run_dir / "풀이단계.jsonl", run_dir / "풀이단계_원본.jsonl"
    if not orig.exists():
        orig.write_bytes(path.read_bytes())
    rows = [json.loads(line) for line in open(orig, encoding="utf-8")]
    packets = data_io.load_item_packets({r["item_id"] for r in rows})

    log = []
    for r in rows:
        ok = answer_ok(r["final_answer"], packets[r["item_id"]]["answer_key"])
        if ok != r["solution_ok"]:
            log.append({"item_id": r["item_id"], "step_index": "", "before": f"solution_ok={r['solution_ok']}",
                        "after": f"solution_ok={ok}"})
            r["solution_ok"] = ok
        if r["item_id"] in EXCLUDE:
            r["exclude"], r["exclude_reason"] = True, EXCLUDE[r["item_id"]]
        if not r["solution_ok"] or r.get("exclude"):
            continue
        for i, s in enumerate(r["steps"], 1):
            c = clean_text(s["text"])
            if c != s["text"]:
                log.append({"item_id": r["item_id"], "step_index": i, "before": s["text"], "after": c})
                s["text"], r["edited"] = c, True

    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    pd.DataFrame(log, columns=["item_id", "step_index", "before", "after"]).to_csv(
        run_dir / "정리기록.csv", index=False, encoding="utf-8-sig")
    check = pd.DataFrame([{"item_id": r["item_id"], "knowledge": r["knowledge"], "source": r["source"],
                           "solution_ok": r["solution_ok"], "exclude": bool(r.get("exclude")),
                           "exclude_reason": r.get("exclude_reason", ""), "attempts": r["attempts"],
                           "n_steps": len(r["steps"]), "edited": bool(r.get("edited"))} for r in rows])
    check.to_csv(run_dir / "풀이검사.csv", index=False, encoding="utf-8-sig")
    used = check[check.solution_ok & ~check.exclude]
    print(json.dumps({"items": len(check), "solution_ok": int(check.solution_ok.sum()), "excluded": int(check.exclude.sum()),
                      "used": len(used), "used_by_source": used.source.value_counts().to_dict(),
                      "edited_items": int(used.edited.sum()),
                      "edited_steps": sum(1 for x in log if x["step_index"] != "")}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
