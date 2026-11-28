"""Fit and evaluate a pooled AFM model on a student-level time split."""

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
HISTORY_PATH = ROOT / "데이터 전처리" / "전처리 결과" / "학습자 풀이 이력_전처리.csv"
Q_PATHS = {
    "baseline": ROOT / "Q" / "qmat_baseline.csv",
    "zeroshot": ROOT / "Q" / "qmat_zeroshot.csv",
    "fewshot": ROOT / "Q" / "qmat_fewshot.csv",
    "cot": ROOT / "Q" / "qmat_cot.csv",
}
OUTPUT_ROOT = HERE / "results"

EXPECTED = {
    "common_items": 164,
    "valid_attempts": 3694,
    "train_attempts": 2926,
    "test_attempts": 768,
    "test_students": 194,
}
REG_C = 1.0
MAX_ITER = 300
SOLVER = "lbfgs"


def read_item_ids(path):
    frame = pd.read_csv(
        path, usecols=["item_id"], dtype={"item_id": "string"},
        keep_default_na=False,
    )
    ids = frame["item_id"]
    if ids.eq("").any() or ids.duplicated().any():
        raise ValueError(f"{path}에 비어 있거나 중복된 item_id가 있습니다.")
    return set(ids)


def load_inputs(q_model):
    item_sets = {name: read_item_ids(path) for name, path in Q_PATHS.items()}
    common_items = set.intersection(*item_sets.values())

    q_frame = pd.read_csv(
        Q_PATHS[q_model], dtype={"item_id": "string"},
        keep_default_na=False,
    )
    q_columns = [column for column in q_frame.columns if column != "item_id"]
    if not q_columns:
        raise ValueError(f"{q_model} Q-matrix에 feature 열이 없습니다.")
    q_values = q_frame[q_columns].apply(pd.to_numeric, errors="raise")
    if q_values.isna().any().any() or not q_values.isin([0, 1]).all().all():
        raise ValueError(f"{q_model} Q-matrix feature는 결측 없는 0/1 값이어야 합니다.")
    q_values.index = q_frame["item_id"]
    q_values.index.name = "item_id"
    q = q_values.loc[q_values.index.isin(common_items)]

    usecols = [
        "attempt_id", "student_id", "item_id", "test_completed_at",
        "regraded_correctness",
    ]
    attempts = pd.read_csv(
        HISTORY_PATH,
        usecols=usecols,
        dtype={column: "string" for column in usecols},
        keep_default_na=False,
    )
    attempts = attempts[
        attempts["item_id"].isin(common_items)
        & attempts["regraded_correctness"].isin(["Y", "N"])
    ].copy()
    if attempts.empty:
        raise ValueError("공통 문항의 채점 가능한 응답이 없습니다.")
    required_ids = ["attempt_id", "student_id", "item_id", "test_completed_at"]
    if attempts[required_ids].eq("").any().any():
        raise ValueError("선택된 응답에 필수 ID 또는 완료 시각이 비어 있습니다.")
    if attempts["attempt_id"].duplicated().any():
        raise ValueError("선택된 응답의 attempt_id가 비어 있거나 중복됩니다.")

    attempts["_time"] = pd.to_datetime(attempts["test_completed_at"], errors="coerce")
    if attempts["_time"].isna().any():
        raise ValueError("test_completed_at을 날짜·시각으로 변환할 수 없는 응답이 있습니다.")
    attempts["y"] = attempts["regraded_correctness"].eq("Y").astype(np.int8)
    attempts = attempts.sort_values(
        ["student_id", "_time", "attempt_id"], kind="mergesort"
    ).reset_index(drop=True)

    if not set(attempts["item_id"]).issubset(q.index):
        raise ValueError(f"이력에 {q_model} Q-matrix가 없는 문항이 있습니다.")
    return attempts, q, common_items, q_columns


def load_frozen_split(attempts, split_path):
    columns = ["attempt_id", "student_id", "item_id", "test_completed_at", "split"]
    frozen = pd.read_csv(
        split_path,
        usecols=columns,
        dtype={column: "string" for column in columns},
        keep_default_na=False,
    )
    if frozen["attempt_id"].duplicated().any():
        raise ValueError("고정 split 파일의 attempt_id가 중복됩니다.")
    if not frozen["split"].isin(["train", "test"]).all():
        raise ValueError("고정 split 파일의 split 값은 train 또는 test여야 합니다.")

    metadata = columns[:-1]
    comparison = attempts[metadata].merge(
        frozen[metadata],
        on="attempt_id",
        how="outer",
        validate="one_to_one",
        indicator=True,
        suffixes=("_source", "_split"),
    )
    if not comparison["_merge"].eq("both").all():
        raise ValueError("고정 split과 현재 유효 응답의 attempt_id 집합이 다릅니다.")
    for column in metadata[1:]:
        if not comparison[f"{column}_source"].eq(comparison[f"{column}_split"]).all():
            raise ValueError(f"고정 split의 {column} 값이 원본 이력과 다릅니다.")

    split_by_attempt = frozen.set_index("attempt_id")["split"]
    result = attempts.copy()
    result["split"] = result["attempt_id"].map(split_by_attempt)
    if result["split"].isna().any():
        raise ValueError("유효 응답 중 고정 split에 포함되지 않은 attempt_id가 있습니다.")
    return result


def assign_time_split(attempts):
    split = pd.Series("train", index=attempts.index, dtype="string")
    evaluation_students = set()
    eligible_students = 0

    for student_id, student_rows in attempts.groupby("student_id", sort=False):
        if len(student_rows) < 4:
            continue
        group_sizes = student_rows.groupby("_time", sort=True).size()
        if len(group_sizes) < 2:
            continue

        eligible_students += 1
        sizes = group_sizes.to_numpy(dtype=int)
        candidate_boundaries = []
        for boundary in range(1, len(sizes)):
            train_count = int(sizes[:boundary].sum())
            test_count = len(student_rows) - train_count
            distance = abs(4 * test_count - len(student_rows))
            candidate_boundaries.append((distance, -train_count, boundary))
        boundary = min(candidate_boundaries)[2]
        first_test_time = group_sizes.index[boundary]
        test_indices = student_rows.index[student_rows["_time"] >= first_test_time]
        split.loc[test_indices] = "test"
        evaluation_students.add(student_id)

    result = attempts.copy()
    result["split"] = split
    return result, eligible_students, evaluation_students


def attempt_matrices(attempts, q):
    """Return item Q values and earlier training practice counts, excluding ties."""
    qa = q.reindex(attempts["item_id"]).to_numpy(dtype=float)
    opportunities = np.zeros_like(qa)
    student_ids = attempts["student_id"].to_numpy()
    times = attempts["_time"].to_numpy()
    start = 0
    count = len(attempts)

    for end in range(1, count + 1):
        if end == count or student_ids[end] != student_ids[start]:
            cumulative = np.zeros(qa.shape[1])
            index = start
            while index < end:
                next_index = index + 1
                while next_index < end and times[next_index] == times[index]:
                    next_index += 1
                opportunities[index:next_index] = cumulative
                cumulative += qa[index:next_index].sum(axis=0)
                index = next_index
            start = end
    return qa, opportunities


def evaluation_matrices(training, evaluation, q):
    """Use only the student's training history before their first evaluation time."""
    evaluation = evaluation.reset_index(drop=True)
    qa = q.reindex(evaluation["item_id"]).to_numpy(dtype=float)
    opportunities = np.zeros_like(qa)

    for student_id, positions in evaluation.groupby("student_id", sort=False).indices.items():
        first_test_time = evaluation.iloc[positions]["_time"].min()
        prior = training[
            (training["student_id"] == student_id)
            & (training["_time"] < first_test_time)
        ]
        if prior.empty:
            raise ValueError(
                f"평가 학생 {student_id}에게 평가 시작보다 이른 학습 이력이 없습니다."
            )
        prior_q = q.reindex(prior["item_id"]).to_numpy(dtype=float)
        opportunities[positions] = prior_q.sum(axis=0)
    return qa, opportunities


def design_matrix(attempts, qa, opportunities, student_index):
    student_columns = attempts["student_id"].map(student_index)
    if student_columns.isna().any():
        raise ValueError("평가 학생 중 학습용 학생 feature가 없는 학생이 있습니다.")
    rows = np.arange(len(attempts))
    students = sparse.csr_matrix(
        (
            np.ones(len(attempts)),
            (rows, student_columns.to_numpy(dtype=int)),
        ),
        shape=(len(attempts), len(student_index)),
    )
    practice = np.log1p(opportunities) * qa
    return sparse.hstack(
        [students, sparse.csr_matrix(qa), sparse.csr_matrix(practice)],
        format="csr",
    )


def score_predictions(y_true, probabilities):
    probabilities = np.clip(probabilities, 1e-6, 1 - 1e-6)
    logloss = float(
        -np.mean(
            y_true * np.log(probabilities)
            + (1 - y_true) * np.log(1 - probabilities)
        )
    )
    auc = (
        float(roc_auc_score(y_true, probabilities))
        if np.unique(y_true).size == 2 else None
    )
    return auc, logloss


def write_json(path, value):
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--q-model", choices=Q_PATHS, default="baseline")
    parser.add_argument("--split-file", type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    started = time.perf_counter()
    attempts, q, common_items, q_columns = load_inputs(args.q_model)
    if args.split_file:
        split_attempts = load_frozen_split(attempts, args.split_file)
        eligible_students = int(
            split_attempts.loc[split_attempts["split"] == "test", "student_id"].nunique()
        )
        evaluation_students = set(
            split_attempts.loc[split_attempts["split"] == "test", "student_id"]
        )
    else:
        split_attempts, eligible_students, evaluation_students = assign_time_split(attempts)
    training = split_attempts[split_attempts["split"] == "train"].copy()
    evaluation = split_attempts[split_attempts["split"] == "test"].copy()
    if training.empty or evaluation.empty:
        raise ValueError("학습 또는 평가 데이터가 비어 있습니다.")

    train_ids = set(training["attempt_id"])
    test_ids = set(evaluation["attempt_id"])
    overlap = train_ids & test_ids
    if overlap:
        raise ValueError(f"학습·평가 attempt_id가 겹칩니다: {len(overlap)}건")
    if evaluation["student_id"].nunique() != len(evaluation_students):
        raise ValueError("평가 학생 수가 분할 단계의 평가 학생 수와 다릅니다.")

    training = training.sort_values(
        ["student_id", "_time", "attempt_id"], kind="mergesort"
    ).reset_index(drop=True)
    evaluation = evaluation.sort_values(
        ["student_id", "_time", "attempt_id"], kind="mergesort"
    ).reset_index(drop=True)
    train_last_time = training.groupby("student_id")["_time"].max()
    test_first_time = evaluation.groupby("student_id")["_time"].min()
    if not test_first_time.index.isin(train_last_time.index).all():
        raise ValueError("학습 이력이 없는 평가 학생이 있습니다.")
    if not (train_last_time.loc[test_first_time.index] < test_first_time).all():
        raise ValueError("평가 구간보다 strictly earlier한 학습 기록이 없는 학생이 있습니다.")

    qa_train, opp_train = attempt_matrices(training, q)
    qa_eval, opp_eval = evaluation_matrices(training, evaluation, q)
    student_index = {
        student_id: index
        for index, student_id in enumerate(training["student_id"].drop_duplicates())
    }
    x_train = design_matrix(training, qa_train, opp_train, student_index)
    x_eval = design_matrix(evaluation, qa_eval, opp_eval, student_index)
    y_train = training["y"].to_numpy(dtype=np.int8)

    model = LogisticRegression(C=REG_C, max_iter=MAX_ITER, solver=SOLVER)
    model.fit(x_train, y_train)
    probabilities = model.predict_proba(x_eval)[:, 1]
    if len(probabilities) != len(evaluation) or not np.isfinite(probabilities).all():
        raise ValueError("평가 응답별 예측 확률을 빠짐없이 계산하지 못했습니다.")
    training_probabilities = np.clip(
        model.predict_proba(x_train)[:, 1], 1e-15, 1 - 1e-15
    )
    training_log_likelihood = float(
        np.sum(
            y_train * np.log(training_probabilities)
            + (1 - y_train) * np.log(1 - training_probabilities)
        )
    )
    parameter_count = int(model.coef_.size + model.intercept_.size)
    aic = float(2 * parameter_count - 2 * training_log_likelihood)
    bic = float(
        np.log(len(y_train)) * parameter_count - 2 * training_log_likelihood
    )

    predictions = evaluation[
        ["attempt_id", "student_id", "item_id", "test_completed_at", "y"]
    ].rename(columns={"y": "y_true"})
    predictions["p_correct"] = probabilities
    if predictions["attempt_id"].duplicated().any():
        raise ValueError("평가 예측 CSV에 중복된 attempt_id가 있습니다.")
    if set(predictions["attempt_id"]) != test_ids:
        raise ValueError("예측된 attempt_id가 평가 split과 일치하지 않습니다.")
    if len(predictions) != len(evaluation):
        raise ValueError("평가 응답마다 예측 확률이 정확히 하나씩 없습니다.")

    y_true = predictions["y_true"].to_numpy(dtype=np.int8)
    auc, logloss = score_predictions(y_true, probabilities)
    rmse = float(np.sqrt(np.mean((y_true - probabilities) ** 2)))
    output_dir = args.output_dir or (
        OUTPUT_ROOT / datetime.now().strftime("run-%Y%m%d-%H%M%S")
    )
    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir
    output_dir.mkdir(parents=True, exist_ok=False)

    split_output = split_attempts[
        ["attempt_id", "student_id", "item_id", "test_completed_at", "split"]
    ]
    split_output.to_csv(
        output_dir / "attempt_split.csv", index=False, encoding="utf-8-sig"
    )
    predictions.to_csv(
        output_dir / "evaluation_predictions.csv", index=False, encoding="utf-8-sig"
    )
    elapsed_seconds = time.perf_counter() - started

    actual_counts = {
        "common_items": len(common_items),
        "valid_attempts": len(attempts),
        "train_attempts": len(training),
        "test_attempts": len(evaluation),
        "test_students": int(evaluation["student_id"].nunique()),
    }
    count_differences = {
        name: {"expected": expected, "actual": actual_counts[name]}
        for name, expected in EXPECTED.items()
        if actual_counts[name] != expected
    }
    checks = {
        "train_test_attempt_id_overlap": len(overlap),
        "all_evaluation_students_have_earlier_training": True,
        "evaluation_prediction_rows_match_test_attempts": len(predictions) == len(evaluation),
        "evaluation_probabilities_finite_and_in_range": bool(
            np.isfinite(probabilities).all()
            and ((probabilities >= 0) & (probabilities <= 1)).all()
        ),
    }
    summary = {
        "inputs": {
            "history": str(HISTORY_PATH.relative_to(ROOT)),
            "q_model": args.q_model,
            "q_matrix": str(Q_PATHS[args.q_model].relative_to(ROOT)),
            "frozen_split": str(args.split_file.resolve().relative_to(ROOT))
            if args.split_file else None,
            "q_matrices_for_common_items": {
                name: str(path.relative_to(ROOT)) for name, path in Q_PATHS.items()
            },
            "q_features": q_columns,
        },
        "counts": {
            **actual_counts,
            "eligible_split_students": eligible_students,
            "evaluation_correct": int(y_true.sum()),
            "evaluation_incorrect": int(len(y_true) - y_true.sum()),
        },
        "expected_counts": EXPECTED,
        "count_differences": count_differences,
        "metrics": {
            "auc": auc,
            "rmse": rmse,
            "logloss": logloss,
            "aic": aic,
            "bic": bic,
        },
        "information_criteria_method": {
            "data": "training split",
            "log_likelihood": training_log_likelihood,
            "observations": len(y_train),
            "nominal_parameter_count": parameter_count,
            "caveat": (
                "AIC/BIC are nominal-count approximations because the fitted "
                "logistic regression uses L2 regularization."
            ),
        },
        "afm_settings": {
            "models": 1,
            "features": [
                "student_id one-hot",
                f"{args.q_model} Q values",
                "log1p(earlier practice count) multiplied by current Q",
            ],
            "regularization": "L2 (scikit-learn LogisticRegression default)",
            "C": REG_C,
            "solver": SOLVER,
            "max_iter": MAX_ITER,
            "fit_intercept": True,
            "training_practice_history": "training responses with strictly earlier timestamps only; same-time ties excluded",
            "evaluation_practice_history": "training history strictly before each student's first evaluation timestamp; evaluation responses never added",
        },
        "execution_seconds": round(elapsed_seconds, 3),
        "checks": checks,
    }
    write_json(output_dir / "summary.json", summary)

    print(f"AFM output: {output_dir}")
    print(f"Counts: {actual_counts}")
    print(
        f"Metrics: AUC={auc}, RMSE={rmse:.6f}, logloss={logloss:.6f}, "
        f"AIC={aic:.3f}, BIC={bic:.3f}"
    )
    print(f"Execution: {elapsed_seconds:.2f} seconds")
    if count_differences:
        print(f"Expected-count differences: {count_differences}")
    else:
        print("Expected counts matched.")


if __name__ == "__main__":
    main()
