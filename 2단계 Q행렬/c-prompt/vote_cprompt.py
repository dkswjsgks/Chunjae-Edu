"""
[KC 배정 3번 (윤서) / 다수결] 같은 설정으로 여러 번 돌린 run.py 결과에서, 절반 넘게(3회면 2회 이상) 나온 KC·오개념만 채택한다.
luna가 같은 오답을 볼 때마다 진단을 다르게 해서, 한 번 돌린 결과는 실행마다 1위 오개념이 45% 정도 바뀐다.

실행 (레포 루트에서):
  python "2단계 Q행렬/c-prompt/vote_cprompt.py" <실행ID> <실행ID>

입력은 run_cprompt.py가 생성한 실행 결과 폴더를 사용한다.

입력: 결과/<실행ID>/ 의 풀이검사.csv, 문항_KC.csv, 선지_진단.csv + 공통 선지표
출력: 결과/2-KC3-윤서-vote<n>-<날짜>-<번호>/
  문항_KC.csv    문항 × KC. n_runs(나온 실행 수), source(Eedi/보충).
                 풀이 고정 실행(run.py --steps-run이 모두 같음)이면 문항 × 단계 × KC로 단계마다 다수결하고 step_index, step 열이 붙는다.
                 아니면 단계가 실행마다 달라 문항 단위로 합친다
  선지_진단.csv  오답 선지마다 채택된 오개념, 바르게 쓴 KC, 실행별 오개념(근거), 오개념이 없으면 이유.
                 풀이 고정이면 어긋난 단계(diverge_step)도 다수결하고, 바르게 쓴 KC = 그 앞 단계들의 다수결 KC,
                 틀린 KC(kc_error) = 그 단계의 다수결 KC. 어긋난 단계가 갈리면 diverge_step=-1, 바르게 쓴 KC는 실행별 과반
  Q_선지.csv     행 = 선지, 열 = KC + 오개념. 정답 선지 = 문항 KC, 오답 선지 = 바르게 쓴 KC + 오개념

규칙
  - 문항: 풀이 정답 대조를 과반 실행에서 통과한 문항만
  - DROP_KC의 KC는 세지 않는다 (보충 목록에서 뺀 자체 KC. 이미 돌린 실행에 남아 있는 배정을 지운다)
  - 선지표는 실행들의 config.json에 적힌 option_table_run (모두 같을 때). 없으면 최신 선지표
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

DROP_KC = {"KC-N006", "KC-N014", "KC-N015", "KC-N016"}


def _ids(x):
    return [i for i in str(x).split(";") if i and i != "nan" and i not in DROP_KC]


def _load(run_id):
    d = HERE / "결과" / run_id
    s = pd.read_csv(d / "풀이검사.csv")
    k = pd.read_csv(d / "문항_KC.csv", dtype={"kc_id": str})
    if "confidence" not in k:
        k["confidence"] = ""
    g = pd.read_csv(d / "선지_진단.csv", dtype={"misconception_ids": str, "kc_correct": str})
    k = k[k.kc_id.notna() & ~k.kc_id.isin(DROP_KC)]
    cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
    return {"ok": set(s.loc[s.solution_ok, "item_id"]), "kc": k, "diag": g.set_index("option_row_id"),
            "steps_run": cfg.get("steps_run"), "option_table_run": cfg.get("option_table_run")}


def _majority(values, need):
    """가장 많이 나온 값이 need번 이상이면 그 값, 아니면 None"""
    top = Counter(values).most_common(1)
    return top[0][0] if top and top[0][1] >= need else None


def main():
    run_ids = sys.argv[1:]
    if len(run_ids) < 2:
        sys.exit("실행 ID를 2개 이상 준다")
    need = len(run_ids) // 2 + 1
    R = [_load(r) for r in run_ids]
    items = {i for i, n in Counter(i for r in R for i in r["ok"]).items() if n >= need}

    steps_runs = {r["steps_run"] for r in R}
    fixed = len(steps_runs) == 1 and None not in steps_runs   # 모든 실행이 같은 고정 풀이를 썼는가

    # 문항 KC: 풀이 고정이면 단계마다, 아니면 문항마다 실행별 KC 집합을 모아 과반
    kc_rows, step_kc, step_agree = [], {}, []
    for item in sorted(items):
        if fixed:
            texts = {}
            for r in R:
                for x in r["kc"][r["kc"].item_id == item].itertuples():
                    texts.setdefault(int(x.step_index), x.step)
            for i in sorted(texts):
                sets = [dict(zip(r["kc"].loc[(r["kc"].item_id == item) & (r["kc"].step_index == i), "kc_id"],
                                 r["kc"].loc[(r["kc"].item_id == item) & (r["kc"].step_index == i), "confidence"]))
                        for r in R]
                step_agree.append(all(s == sets[0] for s in sets))
                won = sorted(k for k, n in Counter(k for s in sets for k in s).items() if n >= need)
                step_kc[(item, i)] = won
                kc_rows += [{"item_id": item, "step_index": i, "step": texts[i], "kc_id": k,
                             "n_runs": sum(k in s for s in sets),
                             "confidence": Counter([s[k] for s in sets if k in s and str(s[k]) != "nan"]).most_common(1)[0][0]
                             if any(k in s and str(s[k]) != "nan" for s in sets) else "",
                             "source": "보충" if k.startswith("KC-N") else "Eedi"}
                            for k in won]
        else:
            sets = [dict(zip(r["kc"].loc[r["kc"].item_id == item, "kc_id"],
                             r["kc"].loc[r["kc"].item_id == item, "confidence"])) for r in R]
            for kc, n in Counter(k for s in sets for k in s).items():
                if n >= need:
                    confidences = [s[kc] for s in sets if kc in s and str(s[kc]) != "nan"]
                    confidence = Counter(confidences).most_common(1)[0][0] if confidences else ""
                    kc_rows.append({"item_id": item, "kc_id": kc, "n_runs": n,
                                    "confidence": confidence,
                                    "source": "보충" if kc.startswith("KC-N") else "Eedi"})
    cols = ["item_id", "step_index", "step", "kc_id", "n_runs", "confidence", "source"] if fixed else ["item_id", "kc_id", "n_runs", "confidence", "source"]
    kc_df = pd.DataFrame(kc_rows, columns=cols)

    # 오답 선지: 오개념·바르게 쓴 KC 과반
    opts = sorted(set.intersection(*[set(r["diag"].index) for r in R]))
    diag_rows = []
    for o in opts:
        rows = [r["diag"].loc[o] for r in R]
        if rows[0].item_id not in items:
            continue
        mc = [m for m, n in Counter(m for x in rows for m in set(_ids(x.misconception_ids))).items() if n >= need]
        kc_ok = [k for k, n in Counter(k for x in rows for k in set(_ids(x.kc_correct))).items() if n >= need]
        step, kc_err = "", []
        if fixed:
            k = _majority([int(x.diverge_step) for x in rows], need)
            step = -1 if k is None else k
            if k:   # 1 이상: 그 앞 단계들의 다수결 KC = 바르게 쓴 KC, 그 단계의 다수결 KC = 틀린 KC
                kc_ok = list(dict.fromkeys(c for j in range(1, k) for c in step_kc.get((rows[0].item_id, j), [])))
                kc_err = step_kc.get((rows[0].item_id, k), [])
            elif k == 0:
                kc_ok = []
        reasons = Counter(str(x.none_reason) for x in rows if not _ids(x.misconception_ids) and str(x.none_reason) != "nan")
        top = reasons.most_common(1)
        none = "" if mc else (top[0][0] if top and top[0][1] >= need else "결과 갈림")
        diag_rows.append({
            "option_row_id": o, "item_id": rows[0].item_id, "option_value": rows[0].option_value,
            "n_chosen": rows[0].n_chosen, "misconception_ids": ";".join(sorted(mc)),
            "mc_source": ("보충" if all(m.startswith("MC-N") for m in mc) else "Eedi") if mc else "",
            "diverge_step": step, "runs_diverge_step": " | ".join(str(x.diverge_step) for x in rows) if fixed else "",
            "kc_correct": ";".join(sorted(kc_ok)), "kc_error": ";".join(kc_err), "none_reason": none,
            "runs_misconception": " | ".join(";".join(_ids(x.misconception_ids)) or "-" for x in rows),
            "runs_error_ko": " | ".join(str(x.error_ko) for x in rows)})
    diag = pd.DataFrame(diag_rows)

    opt_runs = {r["option_table_run"] for r in R}
    opt_run = opt_runs.pop() if len(opt_runs) == 1 and None not in opt_runs else None
    fs = "-fs" if fixed else ""
    run = data_io.new_run(HERE, f"2-KC3-윤서-vote{len(run_ids)}{fs}", {"runs": run_ids, "need": need,
                                                                       "drop_kc": sorted(DROP_KC), "steps_run": steps_runs.pop() if fixed else None,
                                                                       "option_table_run": opt_run})
    kc_df.to_csv(run.dir / "문항_KC.csv", index=False, encoding="utf-8-sig")
    diag.to_csv(run.dir / "선지_진단.csv", index=False, encoding="utf-8-sig")

    # Q행렬
    opt_dir = paths.STAGE2 / "결과" / opt_run if opt_run else data_io.latest_run(paths.STAGE2, "2-1-선지표")
    options = data_io._csv(opt_dir / "선지표.csv")
    options = options[(options.excluded == "0") & (options.option_type != "기타")]
    options = options[options.item_id.astype(int).isin(items)]
    item_kcs = kc_df.groupby("item_id").kc_id.apply(lambda x: list(dict.fromkeys(x)))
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
    if fixed:   # 풀이 고정일 때만: 단계 KC가 모든 실행에서 같은 비율, 어긋난 단계가 갈린 오답 수
        metrics["step_kc_all_agree"] = round(sum(step_agree) / len(step_agree), 3) if step_agree else None
        metrics["diverge_step_split"] = int((diag.diverge_step == -1).sum()) if len(diag) else 0
    print(json.dumps(metrics, ensure_ascii=False, indent=1))
    data_io.finish_run(run, metrics, note="KC배정 3번 다수결")


if __name__ == "__main__":
    main()
