"""
[KC 배정 3번 (윤서) / Q행렬 세 버전] vote.py 결과에서 Q행렬을 버전1 이진·버전2 확률·버전3 세값 형식으로 만든다. LLM을 부르지 않는다.
3_버전1_이진, 3_버전2_확률, 3_버전3_세값과 같은 모양(행 = 선지, 열 = KC 다음 오개념)이라 D 평가에 바로 넣을 수 있다.

실행 (레포 루트에서):
  python "2단계 Q행렬/2_KC배정_풀이단계_윤서/q_versions.py" <vote 실행ID>

입력: 결과/<vote 실행ID>/ 의 문항_KC.csv, 선지_진단.csv, Q_선지.csv, config.json(runs)
      결과/<runs의 각 실행ID>/ 의 문항_KC.csv, 선지_진단.csv (실행별 득표를 세려고)
출력: 결과/<vote 실행ID>/ 에 덧붙인다
  Q_v1_이진.csv   다수결로 채택된 것 = 1, 나머지 0 (Q_선지.csv와 같은 값, 열만 세 버전과 맞춤)
  Q_v2_확률.csv   그 선지에 그 KC·오개념을 붙인 실행의 비율 (3회면 0, 0.33, 0.67, 1)
                  "해당없음" 열 = 오답 선지에서 오개념을 하나도 안 고른 실행의 비율 (3_버전2_확률의 none_prob 자리)
  Q_v3_세값.csv   1 = 이 선지를 고르려면 있어야 함 / 0 = 없어야 함 / 빈칸 = 무관 (DiBello 외 2015)
  Q_v*_conf-Medium.csv, Q_v*_conf-High.csv
                  확신도 변형. 오개념 열은 오개념선택 확신도(mc_confidence)가 그 등급 이상인 실행의 표만 센다
                  (v1·v3은 그래도 과반이면 유지, 아니면 0/빈칸. v2는 그 표의 비율). KC 열과 행·열 모양은 그대로
                  → 버전 3개 × 확신도 3개(전부·Medium 이상·High만) = 후보 Q행렬 9개
  후보에없음_선지.csv  B(보충 사전)용. 다수결 이유가 "후보에 없음"인 오답 선지. 지식별, 고른 학생 많은 순.
                  runs_error_ko = 실행 3회의 오답 원인 추정 (보충 오개념 이름을 정할 때 쓴다). 문항 원문은 넣지 않는다

값 정하는 규칙
  정답 선지   v1·v3: 문항의 다수결 KC = 1.  v2: 실행마다 문항에 붙은 KC(단계 전체)의 비율
  오답 선지   v1·v3: 바르게 쓴 KC(어긋난 단계 앞의 다수결 KC) = 1, 다수결 오개념 = 1
              v3만: 어긋난 단계의 KC(kc_error) = 0. 이 학생은 그 단계를 못 해서 이 오답을 골랐다고 본다.
                    단 같은 KC가 앞 단계에서 바르게 쓰였으면(kc_correct에도 있으면) 1로 둔다
              v2: 실행마다 그 실행의 kc_correct, misconception_ids에 있었는지의 비율
  어긋난 단계가 갈렸거나(-1) 찍기(0)면 kc_error가 없으므로 v3의 0도 없다
  실행 하나가 그 선지를 못 돌렸으면(오류) v2 비율은 돌린 실행 수로 나눈다
"""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

import pandas as pd  # noqa: E402

from vote import DROP_KC, _ids  # noqa: E402

CONFIDENCE = ["Low", "Medium", "High"]
CONF_LEVELS = ["Medium", "High"]   # 확신도 변형을 만들 기준 (그 등급 이상만 센다)


def _csv(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def _order(cols):
    """KC 먼저, 오개념 다음, 해당없음 마지막 (mapping_common.to_wide와 같은 순서)"""
    cols = set(cols)
    kc = sorted(c for c in cols if c.startswith("KC"))
    rest = sorted(c for c in cols if not c.startswith("KC") and c != "해당없음")
    return kc + rest + (["해당없음"] if "해당없음" in cols else [])


def main():
    vote_dir = HERE / "결과" / sys.argv[1]
    runs = json.loads((vote_dir / "config.json").read_text(encoding="utf-8"))["runs"]
    q1 = pd.read_csv(vote_dir / "Q_선지.csv", dtype=str, index_col=0)
    rows = list(q1.index)
    correct = {o for o in rows if o not in set(_csv(vote_dir / "선지_진단.csv").option_row_id)}

    # ── 버전1 이진: 다수결 결과 그대로
    q1 = q1.astype(int)

    # ── 버전2 확률: 실행별 득표
    item_of = lambda o: o.split(":")[0]
    votes, n_runs = {}, {}
    for run_id in runs:
        d = HERE / "결과" / run_id
        kc = _csv(d / "문항_KC.csv")
        kc = kc[(kc.kc_id != "") & ~kc.kc_id.isin(DROP_KC)]
        item_kcs = kc.groupby("item_id").kc_id.apply(set).to_dict()
        diag = _csv(d / "선지_진단.csv").set_index("option_row_id")
        done_items = set(_csv(d / "풀이검사.csv").item_id)
        for o in rows:
            if o in correct:
                if item_of(o) not in done_items:
                    continue
                got = item_kcs.get(item_of(o), set())
            else:
                if o not in diag.index:
                    continue
                x = diag.loc[o]
                mcs = _ids(x.misconception_ids)
                got = set(_ids(x.kc_correct)) | set(mcs) | (set() if mcs else {"해당없음"})
            n_runs[o] = n_runs.get(o, 0) + 1
            for a in got:
                votes[(o, a)] = votes.get((o, a), 0) + 1
    cols2 = _order(set(q1.columns) | {a for _, a in votes})
    q2 = pd.DataFrame(0.0, index=q1.index, columns=cols2)
    for (o, a), n in votes.items():
        q2.loc[o, a] = round(n / n_runs[o], 2)

    # ── 버전3 세값: 1 / 0 / 빈칸
    cols = _order(set(cols2) - {"해당없음"})
    q3 = pd.DataFrame("", index=q1.index, columns=cols)
    for o in rows:
        for a in q1.columns[q1.loc[o] == 1]:
            q3.loc[o, a] = "1"
    vdiag = _csv(vote_dir / "선지_진단.csv").set_index("option_row_id")
    for o in rows:
        if o in correct or o not in vdiag.index:
            continue
        x = vdiag.loc[o]
        for a in set(_ids(x.kc_error)) - set(_ids(x.kc_correct)):
            if a not in q3.columns:
                q3[a] = ""
            q3.loc[o, a] = "0"
    q3 = q3[_order(q3.columns)]

    # 세 버전의 열을 맞춘다 (v2의 해당없음 열만 추가)
    q1 = q1.reindex(columns=cols, fill_value=0)
    q2 = q2.reindex(columns=_order(set(q3.columns) | {"해당없음"}), fill_value=0.0)
    q1.to_csv(vote_dir / "Q_v1_이진.csv", encoding="utf-8-sig")
    q2.to_csv(vote_dir / "Q_v2_확률.csv", encoding="utf-8-sig")
    q3.to_csv(vote_dir / "Q_v3_세값.csv", encoding="utf-8-sig")

    # ── 확신도 변형: 오개념 표는 확신도가 level 이상인 실행의 표만 센다. KC 열은 그대로 (3_버전2_확률의 Q_conf-와 같은 방식)
    need = len(runs) // 2 + 1
    mc_cols = [c for c in q3.columns if not c.startswith("KC")]
    conf_info = {}
    for level in CONF_LEVELS:
        keep = CONFIDENCE.index(level)
        conf_votes = {}
        for run_id in runs:
            diag = _csv(HERE / "결과" / run_id / "선지_진단.csv").set_index("option_row_id")
            for o in rows:
                if o in correct or o not in diag.index:
                    continue
                x = diag.loc[o]
                if x.mc_confidence in CONFIDENCE and CONFIDENCE.index(x.mc_confidence) >= keep:
                    for m in _ids(x.misconception_ids):
                        conf_votes[(o, m)] = conf_votes.get((o, m), 0) + 1
        c1, c2, c3 = q1.copy(), q2.copy(), q3.copy()
        c2[mc_cols] = 0.0
        for (o, m), n in conf_votes.items():
            if m in c2.columns:
                c2.loc[o, m] = round(n / n_runs[o], 2)
        ones = c1[mc_cols].stack()
        for o, m in ones[ones == 1].index:
            if conf_votes.get((o, m), 0) < need:
                c1.loc[o, m] = 0
                c3.loc[o, m] = ""
        c1.to_csv(vote_dir / f"Q_v1_이진_conf-{level}.csv", encoding="utf-8-sig")
        c2.to_csv(vote_dir / f"Q_v2_확률_conf-{level}.csv", encoding="utf-8-sig")
        c3.to_csv(vote_dir / f"Q_v3_세값_conf-{level}.csv", encoding="utf-8-sig")
        conf_info[level] = int((c1[mc_cols] == 1).values.sum())

    # ── B(보충 사전)용: 후보에 맞는 오개념이 없어 비어 버린 오답 선지
    cfg = json.loads((vote_dir / "config.json").read_text(encoding="utf-8"))
    vd = vdiag.reset_index()
    missing = vd[vd.none_reason == "후보에 없음"]
    if cfg.get("steps_run"):
        know = _csv(HERE / "결과" / cfg["steps_run"] / "풀이검사.csv")[["item_id", "knowledge"]]
        missing = missing.merge(know, on="item_id", how="left")
    else:
        missing = missing.assign(knowledge="")
    missing = missing.assign(n_chosen=pd.to_numeric(missing.n_chosen, errors="coerce")).sort_values(
        ["knowledge", "n_chosen"], ascending=[True, False])
    missing[["option_row_id", "knowledge", "item_id", "option_value", "n_chosen", "diverge_step", "kc_error",
             "runs_misconception", "runs_error_ko"]].to_csv(vote_dir / "후보에없음_선지.csv", index=False, encoding="utf-8-sig")

    attr = [c for c in q3.columns]
    print(json.dumps({
        "missing_options": len(missing),
        "mc_ones_by_conf": {"all": int((q1[mc_cols] == 1).values.sum()), **conf_info},
        "rows": len(rows), "correct_rows": len(correct), "attributes": len(attr),
        "v1_ones": int(q1.values.sum()),
        "v2_nonzero": int((q2[attr] > 0).values.sum()),
        "v2_values": pd.Series(q2[attr].values.ravel()).loc[lambda s: s > 0].value_counts().sort_index().to_dict(),
        "v3_ones": int((q3 == "1").values.sum()), "v3_zeros": int((q3 == "0").values.sum()),
    }, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
