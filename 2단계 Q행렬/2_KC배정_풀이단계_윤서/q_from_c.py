"""
[KC 배정 3번 최종 / C 실험2 → Q행렬] C(프롬프트 개선)의 최종 결과로 후보 Q행렬 9개를 만든다. LLM을 부르지 않는다.

최종 = C 실험2: 최종 프롬프트(SV4 테라 + KV1-2·MV1.4 Fewshot luna)로 3회 실행 →
  KC·어긋난 단계는 다수결(C-results), 오개념은 3회의 오류 설명이 같은지 판정 LLM이 0~1로 매기고
  일치도가 기준 이상인 쌍의 설명으로 한 번 검색해 고른 것(판정LLM_502문항_쌍별일치도/선지별_비교.csv, 기준 0.70으로 실행됨)

실행 (레포 루트에서, c-prompt 브랜치의 결과 폴더가 있어야 한다):
  python "2단계 Q행렬/2_KC배정_풀이단계_윤서/q_from_c.py"
  python "2단계 Q행렬/2_KC배정_풀이단계_윤서/q_from_c.py" --c-dir <c-prompt 결과 폴더>

출력: 결과/2-KC3-C실험2-<날짜>-<번호>/
  Q_v1_이진_j0.7.csv  Q_v1_이진_j0.8.csv  Q_v1_이진_j0.9.csv
  Q_v2_확률_j*.csv     Q_v3_세값_j*.csv      → 버전 3개 × 판정 일치도 기준 3개 = 후보 9개
  선지_진단.csv        오답 선지마다 채택 오개념(0.70), 판정 점수, 바르게 쓴 KC, 틀린 KC, 대표 오류 설명, 미배정 이유
  후보에없음_선지.csv  3회 설명은 일치했지만 맞는 오개념 후보가 없던 오답 (다음 보충 사전용)

값 정하는 규칙 (행 = 선지, 열 = KC 다음 오개념, 9개 모두 같은 행·열)
  일치도 기준 j: 판정 점수가 j 이상인 오답만 오개념을 붙인다. 0.70 결과를 점수로 걸러 0.8·0.9를 만든다
    (가장 일치하는 쌍으로 검색하므로 기준이 바뀌어도 고르는 오개념은 같다. C가 보고한 929·918·869개와 같게 나온다)
  v1 이진  정답 선지: 문항의 다수결 KC = 1. 오답 선지: 바르게 쓴 KC(어긋난 단계 앞) = 1, 오개념 = 1
  v2 확률  KC = 그 단계에서 그 KC를 고른 실행 비율(n_runs/3). 오개념 = 3회 설명 중 서로 일치한 설명의 비율
           (세 쌍 모두 기준 이상이면 1, 아니면 0.67). 해당없음 = 1 - 오개념 값 (오개념이 없으면 1)
  v3 세값  v1의 1은 1, 오답 선지의 어긋난 단계 KC = 0 (앞 단계에서 바르게 쓴 KC는 1 유지), 나머지 빈칸 = 무관
"""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "공통"))

import pandas as pd  # noqa: E402

import data_io  # noqa: E402

CONFIG = {
    "c_dir": str(HERE.parent / "c-prompt" / "결과"),
    "thresholds": "0.7,0.8,0.9",
}
DROP_KC = {"KC-N006", "KC-N014", "KC-N015", "KC-N016"}


def _csv(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def _ids(x):
    return [i for i in str(x).split(";") if i and i not in DROP_KC]


def _order(cols):
    cols = set(cols)
    return sorted(c for c in cols if c.startswith("KC")) + \
        sorted(c for c in cols if not c.startswith("KC") and c != "해당없음") + (["해당없음"] if "해당없음" in cols else [])


def main():
    cfg = data_io.parse_config(CONFIG)
    c_dir = Path(cfg["c_dir"])
    ths = [float(t) for t in str(cfg["thresholds"]).split(",")]
    kc = _csv(c_dir / "C-results" / "문항_KC.csv")
    kc = kc[(kc.kc_id != "") & ~kc.kc_id.isin(DROP_KC)]
    diag = _csv(c_dir / "C-results" / "선지_진단.csv").set_index("option_row_id")
    judge = _csv(c_dir / "판정LLM_502문항_쌍별일치도" / "선지별_비교.csv").set_index("option_row_id")
    rows = list(_csv(c_dir / "C-results" / "Q_선지.csv").iloc[:, 0])
    wrong = set(diag.index)

    item_kcs = kc.groupby("item_id").kc_id.apply(lambda s: list(dict.fromkeys(s))).to_dict()
    kc_share = {(r.item_id, r.kc_id): max(int(r.n_runs) / 3, 0) for r in kc.itertuples()}
    for r in kc.itertuples():   # 같은 KC가 여러 단계에 있으면 큰 값
        kc_share[(r.item_id, r.kc_id)] = max(kc_share[(r.item_id, r.kc_id)], int(r.n_runs) / 3)

    score = pd.to_numeric(judge.score, errors="coerce")
    pair = judge[["score_12", "score_13", "score_23"]].apply(pd.to_numeric, errors="coerce")

    def mc_of(o, t):
        if o not in judge.index or judge.loc[o, "result"] == "" or not score[o] >= t:
            return [], 0.0
        share = 1.0 if (pair.loc[o] >= t).all() else 0.67
        return _ids(judge.loc[o, "result"]), share

    # 열: 모든 기준에서 나올 수 있는 KC·오개념
    attrs = {k for ks in item_kcs.values() for k in ks}
    attrs |= {k for o in wrong for k in _ids(diag.loc[o, "kc_correct"]) + _ids(diag.loc[o, "kc_error"])}
    attrs |= {m for o in wrong for m in mc_of(o, min(ths))[0]}
    cols = _order(attrs)

    run = data_io.new_run(HERE, "2-KC3-C실험2", {**cfg, "source": "c-prompt 결과/C-results + 판정LLM_502문항_쌍별일치도"})
    summary = {}
    for t in ths:
        q1 = pd.DataFrame(0, index=rows, columns=cols)
        q2 = pd.DataFrame(0.0, index=rows, columns=cols + ["해당없음"])
        q3 = pd.DataFrame("", index=rows, columns=cols)
        for o in rows:
            item = o.split(":")[0]
            if o not in wrong:
                for k in item_kcs.get(item, []):
                    q1.loc[o, k], q2.loc[o, k], q3.loc[o, k] = 1, kc_share[(item, k)], "1"
                continue
            x = diag.loc[o]
            ok = _ids(x.kc_correct)
            for k in ok:
                q1.loc[o, k], q2.loc[o, k], q3.loc[o, k] = 1, kc_share.get((item, k), 1.0), "1"
            for k in set(_ids(x.kc_error)) - set(ok):
                q3.loc[o, k] = "0"
            mcs, share = mc_of(o, t)
            for m in mcs:
                q1.loc[o, m], q2.loc[o, m], q3.loc[o, m] = 1, share, "1"
            q2.loc[o, "해당없음"] = round(1 - share, 2) if mcs else 1.0
        tag = f"j{t:g}"
        q1.to_csv(run.dir / f"Q_v1_이진_{tag}.csv", encoding="utf-8-sig", index_label="option_row_id")
        q2.round(2).to_csv(run.dir / f"Q_v2_확률_{tag}.csv", encoding="utf-8-sig", index_label="option_row_id")
        q3.to_csv(run.dir / f"Q_v3_세값_{tag}.csv", encoding="utf-8-sig", index_label="option_row_id")
        summary[tag] = sum(1 for o in wrong if mc_of(o, t)[0])

    # 선지_진단: 0.70 기준 최종
    t0 = min(ths)
    out = []
    for o in sorted(wrong):
        x, j = diag.loc[o], judge.loc[o] if o in judge.index else None
        mcs, share = mc_of(o, t0)
        passed = j is not None and j.status == "허용"
        why = "" if mcs else ("후보에 없음" if passed else "설명 갈림")
        out.append({"option_row_id": o, "item_id": x.item_id, "knowledge": j.knowledge if j is not None else "",
                    "option_value": x.option_value, "n_chosen": x.n_chosen, "misconception_ids": ";".join(mcs),
                    "judge_score": j.score if j is not None else "", "mc_agreement": share if mcs else "",
                    "diverge_step": x.diverge_step, "kc_correct": x.kc_correct, "kc_error": x.kc_error,
                    "error_ko": j.error if j is not None else "", "none_reason": why,
                    "exp1_misconception_ids": x.misconception_ids, "runs_misconception": x.runs_misconception})
    diag_out = pd.DataFrame(out)
    diag_out.to_csv(run.dir / "선지_진단.csv", index=False, encoding="utf-8-sig")
    miss = diag_out[diag_out.none_reason == "후보에 없음"].assign(
        n=lambda d: pd.to_numeric(d.n_chosen, errors="coerce")).sort_values(["knowledge", "n"], ascending=[True, False])
    miss.drop(columns="n")[["option_row_id", "knowledge", "item_id", "option_value", "n_chosen", "judge_score",
                            "diverge_step", "kc_error", "error_ko"]].to_csv(run.dir / "후보에없음_선지.csv", index=False,
                                                                          encoding="utf-8-sig")
    kc.to_csv(run.dir / "문항_KC.csv", index=False, encoding="utf-8-sig")

    metrics = {"rows": len(rows), "attributes": len(cols), "n_wrong_options": len(wrong),
               "wrong_with_mc_by_threshold": summary,
               "none_reason_0.7": diag_out.loc[diag_out.misconception_ids == "", "none_reason"].value_counts().to_dict(),
               "items_with_kc": len(item_kcs), "item_kc_pairs": int(kc[["item_id", "kc_id"]].drop_duplicates().shape[0])}
    print(json.dumps(metrics, ensure_ascii=False, indent=1))
    data_io.finish_run(run, metrics, note="KC배정 3번 최종: C 실험2(판정 LLM 0.70) 결과로 Q행렬 9개")


if __name__ == "__main__":
    main()
