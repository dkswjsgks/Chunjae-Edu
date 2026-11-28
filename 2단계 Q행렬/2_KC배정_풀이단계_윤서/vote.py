"""
[KC 배정 3번 (윤서) / 다수결] 같은 설정으로 여러 번 돌린 run.py 결과에서, 절반 넘게(3회면 2회 이상) 나온 KC·오개념만 채택한다.
luna가 같은 오답을 볼 때마다 진단을 다르게 해서, 한 번 돌린 결과는 실행마다 1위 오개념이 45% 정도 바뀐다.

실행 (레포 루트에서):
  python "2단계 Q행렬/2_KC배정_풀이단계_윤서/vote.py" <실행ID> <실행ID> <실행ID>

입력: 결과/<실행ID>/ 의 풀이검사.csv, 문항_KC.csv, 선지_진단.csv + 공통 선지표
출력: 결과/2-KC3-윤서-vote<n>-<날짜>-<번호>/
  문항_KC.csv    문항 × KC. n_runs(나온 실행 수), source(Eedi/보충). 단계는 실행마다 나뉘는 방식이 달라 문항 단위로 합친다
  선지_진단.csv  오답 선지마다 채택된 오개념, 바르게 쓴 KC, 실행별 오개념(근거), 오개념이 없으면 이유
  Q_선지.csv     행 = 선지, 열 = KC + 오개념. 정답 선지 = 문항 KC, 오답 선지 = 바르게 쓴 KC + 오개념

규칙
  - 문항: 풀이 정답 대조를 과반 실행에서 통과한 문항만
  - DROP_KC의 KC는 세지 않는다 (보충 목록에서 뺀 자체 KC. 이미 돌린 실행에 남아 있는 배정을 지운다)
  - 오개념이 채택되지 않은 오답의 이유: 실행들의 이유(찍기·단순 실수·문제 오독·후보에 없음)가 과반이면 그 이유, 아니면 "결과 갈림"
"""

import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "공통"))

import pandas as pd  # noqa: E402

import data_io  # noqa: E402
import paths  # noqa: E402

DROP_KC = {"KC-N006", "KC-N008", "KC-N014", "KC-N015", "KC-N016"}


def _ids(x):
    return [i for i in str(x).split(";") if i and i != "nan" and i not in DROP_KC]


def _load(run_id):
    d = HERE / "결과" / run_id
    s = pd.read_csv(d / "풀이검사.csv")
    k = pd.read_csv(d / "문항_KC.csv", dtype={"kc_id": str})
    g = pd.read_csv(d / "선지_진단.csv", dtype={"misconception_ids": str, "kc_correct": str})
    k = k[k.kc_id.notna() & ~k.kc_id.isin(DROP_KC)]
    return {"ok": set(s.loc[s.solution_ok, "item_id"]), "kc": k, "diag": g.set_index("option_row_id")}


def main():
    run_ids = sys.argv[1:]
    if len(run_ids) < 2:
        sys.exit("실행 ID를 2개 이상 준다")
    need = len(run_ids) // 2 + 1
    R = [_load(r) for r in run_ids]
    items = {i for i, n in Counter(i for r in R for i in r["ok"]).items() if n >= need}

    # 문항 KC: 문항마다 실행별 KC 집합을 모아 과반
    kc_rows = []
    for item in sorted(items):
        sets = [set(r["kc"].loc[r["kc"].item_id == item, "kc_id"]) for r in R]
        for kc, n in Counter(k for s in sets for k in s).items():
            if n >= need:
                kc_rows.append({"item_id": item, "kc_id": kc, "n_runs": n,
                                "source": "보충" if kc.startswith("KC-N") else "Eedi"})
    kc_df = pd.DataFrame(kc_rows, columns=["item_id", "kc_id", "n_runs", "source"])

    # 오답 선지: 오개념·바르게 쓴 KC 과반
    opts = sorted(set.intersection(*[set(r["diag"].index) for r in R]))
    diag_rows = []
    for o in opts:
        rows = [r["diag"].loc[o] for r in R]
        if rows[0].item_id not in items:
            continue
        mc = [m for m, n in Counter(m for x in rows for m in set(_ids(x.misconception_ids))).items() if n >= need]
        kc_ok = [k for k, n in Counter(k for x in rows for k in set(_ids(x.kc_correct))).items() if n >= need]
        reasons = Counter(str(x.none_reason) for x in rows if not _ids(x.misconception_ids) and str(x.none_reason) != "nan")
        top = reasons.most_common(1)
        none = "" if mc else (top[0][0] if top and top[0][1] >= need else "결과 갈림")
        diag_rows.append({
            "option_row_id": o, "item_id": rows[0].item_id, "option_value": rows[0].option_value,
            "n_chosen": rows[0].n_chosen, "misconception_ids": ";".join(sorted(mc)),
            "mc_source": ("보충" if all(m.startswith("MC-N") for m in mc) else "Eedi") if mc else "",
            "kc_correct": ";".join(sorted(kc_ok)), "none_reason": none,
            "runs_misconception": " | ".join(";".join(_ids(x.misconception_ids)) or "-" for x in rows),
            "runs_error_ko": " | ".join(str(x.error_ko) for x in rows)})
    diag = pd.DataFrame(diag_rows)

    run = data_io.new_run(HERE, f"2-KC3-윤서-vote{len(run_ids)}", {"runs": run_ids, "need": need,
                                                                   "drop_kc": sorted(DROP_KC)})
    kc_df.to_csv(run.dir / "문항_KC.csv", index=False, encoding="utf-8-sig")
    diag.to_csv(run.dir / "선지_진단.csv", index=False, encoding="utf-8-sig")

    # Q행렬
    options = data_io._csv(data_io.latest_run(paths.STAGE2, "2-1-선지표") / "선지표.csv")
    options = options[(options.excluded == "0") & (options.option_type != "기타")]
    options = options[options.item_id.astype(int).isin(items)]
    item_kcs = kc_df.groupby("item_id").kc_id.apply(list)
    dg = diag.set_index("option_row_id")
    long = []
    for r in options.itertuples():
        if r.is_correct == "1":
            long += [(r.option_row_id, k) for k in item_kcs.get(int(r.item_id), [])]
        elif r.option_row_id in dg.index:
            x = dg.loc[r.option_row_id]
            long += [(r.option_row_id, k) for k in _ids(x.kc_correct) + _ids(x.misconception_ids)]
    cols = sorted({a for _, a in long})
    q = pd.DataFrame(0, index=options.option_row_id, columns=cols)
    for o, a in long:
        q.loc[o, a] = 1
    q.to_csv(run.dir / "Q_선지.csv", encoding="utf-8-sig")

    has = diag.misconception_ids != ""
    metrics = {"runs": run_ids, "items": len(items), "item_kc_pairs": len(kc_df),
               "items_without_kc": len(items - set(kc_df.item_id)),
               "kc_source": kc_df.source.value_counts().to_dict(),
               "n_wrong_options": len(diag), "wrong_with_mc": int(has.sum()),
               "mc_source": diag.loc[has, "mc_source"].value_counts().to_dict(),
               "none_reason": diag.loc[~has, "none_reason"].value_counts().to_dict()}
    print(json.dumps(metrics, ensure_ascii=False, indent=1))
    data_io.finish_run(run, metrics, note="KC배정 3번 다수결")


if __name__ == "__main__":
    main()
