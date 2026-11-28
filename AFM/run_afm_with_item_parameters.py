"""Re-run the four AFM Q-matrix models with item difficulty/discrimination."""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression

from run_baseline_afm import (
    EXPECTED,
    HISTORY_PATH,
    Q_PATHS,
    REG_C,
    ROOT,
    SOLVER,
    MAX_ITER,
    attempt_matrices,
    design_matrix,
    evaluation_matrices,
    load_frozen_split,
    load_inputs,
    score_predictions,
    write_json,
)


HERE = Path(__file__).resolve().parent
OUTPUT_ROOT = HERE / "results_with_item_difficulty_discrimination"
SPLIT_PATH = HERE / "results" / "baseline" / "attempt_split.csv"
ITEM_PATH = ROOT / "분석 데이터" / "문항.csv"
MODEL_NAMES = ("baseline", "zeroshot", "fewshot", "cot")


def load_item_features(common_items):
    columns = ["item_id", "difficulty_label", "discrimination_label"]
    items = pd.read_csv(
        ITEM_PATH,
        usecols=columns,
        dtype={column: "string" for column in columns},
        keep_default_na=False,
    )
    if items["item_id"].duplicated().any():
        raise ValueError(f"{ITEM_PATH}에 중복 item_id가 있습니다.")
    common = items[items["item_id"].isin(common_items)].copy()
    if set(common["item_id"]) != set(common_items):
        raise ValueError("공통 문항 중 문항 속성 파일에서 찾지 못한 item_id가 있습니다.")
    if common[["difficulty_label", "discrimination_label"]].eq("").any().any():
        raise ValueError("공통 문항에 난이도 또는 변별도 라벨이 비어 있습니다.")

    common = common.set_index("item_id")
    difficulty_categories = sorted(common["difficulty_label"].unique())
    discrimination_categories = sorted(common["discrimination_label"].unique())
    difficulty_values = common["difficulty_label"].astype(
        pd.CategoricalDtype(categories=difficulty_categories)
    )
    discrimination_values = common["discrimination_label"].astype(
        pd.CategoricalDtype(categories=discrimination_categories)
    )
    difficulty = pd.get_dummies(
        difficulty_values,
        prefix="difficulty",
        dtype=np.uint8,
    )
    discrimination = pd.get_dummies(
        discrimination_values,
        prefix="discrimination",
        dtype=np.uint8,
    )
    features = pd.concat([difficulty, discrimination], axis=1)
    if (
        not features.index.equals(common.index)
        or features.isna().any().any()
        or not features.isin([0, 1]).all().all()
    ):
        raise ValueError("난이도·변별도 one-hot 특성 생성에 실패했습니다.")
    return common, features, difficulty_categories, discrimination_categories


def add_item_features(matrix, attempts, item_features):
    item_attributes = item_features.reindex(attempts["item_id"])
    if item_attributes.isna().any().any():
        raise ValueError("일부 응답의 문항 난이도·변별도 특성이 없습니다.")
    return sparse.hstack(
        [matrix, sparse.csr_matrix(item_attributes.to_numpy(dtype=float))],
        format="csr",
    )


def validate_previous_afm_predictions(model_name, evaluation):
    path = HERE / "results" / model_name / "evaluation_predictions.csv"
    if not path.is_file():
        return {
            "file_found": False,
            "attempt_ids_match": None,
            "y_true_match": None,
        }
    previous = pd.read_csv(
        path,
        usecols=["attempt_id", "y_true"],
        dtype={"attempt_id": "string"},
    )
    if previous["attempt_id"].duplicated().any():
        raise ValueError(f"{path}에 중복 attempt_id가 있습니다.")
    expected = (
        evaluation.set_index("attempt_id")["y"].sort_index().astype(np.int8)
    )
    observed = (
        previous.set_index("attempt_id")["y_true"]
        .sort_index()
        .astype(np.int8)
    )
    if not expected.index.equals(observed.index):
        raise ValueError(f"{model_name} 기존 AFM 평가 attempt_id가 다릅니다.")
    if not expected.equals(observed):
        raise ValueError(f"{model_name} 기존 AFM 평가 y_true가 다릅니다.")
    return {
        "file_found": True,
        "attempt_ids_match": True,
        "y_true_match": True,
        "path": str(path.relative_to(ROOT)),
    }


def fit_and_evaluate(
    model_name,
    attempts,
    q,
    q_columns,
    item_metadata,
    item_features,
    split,
):
    started = time.perf_counter()
    training = split[split["split"] == "train"].copy()
    evaluation = split[split["split"] == "test"].copy()
    if training.empty or evaluation.empty:
        raise ValueError(f"{model_name}: 학습 또는 평가 데이터가 비어 있습니다.")

    overlap = set(training["attempt_id"]) & set(evaluation["attempt_id"])
    if overlap:
        raise ValueError(f"{model_name}: 학습·평가 attempt_id가 {len(overlap)}건 겹칩니다.")
    training = training.sort_values(
        ["student_id", "_time", "attempt_id"], kind="mergesort"
    ).reset_index(drop=True)
    evaluation = evaluation.sort_values(
        ["student_id", "_time", "attempt_id"], kind="mergesort"
    ).reset_index(drop=True)
    train_last_time = training.groupby("student_id")["_time"].max()
    test_first_time = evaluation.groupby("student_id")["_time"].min()
    if not test_first_time.index.isin(train_last_time.index).all():
        raise ValueError(f"{model_name}: 학습 이력이 없는 평가 학생이 있습니다.")
    if not (train_last_time.loc[test_first_time.index] < test_first_time).all():
        raise ValueError(f"{model_name}: 평가 시작보다 앞선 학습 기록이 없습니다.")

    qa_train, opportunities_train = attempt_matrices(training, q)
    qa_eval, opportunities_eval = evaluation_matrices(
        training, evaluation, q
    )
    student_index = {
        student_id: index
        for index, student_id in enumerate(training["student_id"].drop_duplicates())
    }
    x_train = design_matrix(
        training, qa_train, opportunities_train, student_index
    )
    x_eval = design_matrix(
        evaluation, qa_eval, opportunities_eval, student_index
    )
    x_train = add_item_features(x_train, training, item_features)
    x_eval = add_item_features(x_eval, evaluation, item_features)
    if x_train.shape[1] != x_eval.shape[1]:
        raise ValueError(f"{model_name}: 학습·평가 feature 차원이 다릅니다.")

    y_train = training["y"].to_numpy(dtype=np.int8)
    model = LogisticRegression(C=REG_C, max_iter=MAX_ITER, solver=SOLVER)
    model.fit(x_train, y_train)
    probabilities = model.predict_proba(x_eval)[:, 1]
    if (
        len(probabilities) != len(evaluation)
        or not np.isfinite(probabilities).all()
        or ((probabilities < 0) | (probabilities > 1)).any()
    ):
        raise ValueError(f"{model_name}: 평가 정답 확률이 유효하지 않습니다.")

    predictions = evaluation[
        ["attempt_id", "student_id", "item_id", "test_completed_at", "y"]
    ].rename(columns={"y": "y_true"})
    predictions["p_correct"] = probabilities
    predictions["q_matrix"] = model_name
    predictions["difficulty_label"] = predictions["item_id"].map(
        item_metadata["difficulty_label"]
    )
    predictions["discrimination_label"] = predictions["item_id"].map(
        item_metadata["discrimination_label"]
    )
    if (
        predictions["attempt_id"].duplicated().any()
        or set(predictions["attempt_id"]) != set(evaluation["attempt_id"])
    ):
        raise ValueError(f"{model_name}: 평가 예측 ID가 평가 split과 다릅니다.")

    y_true = predictions["y_true"].to_numpy(dtype=np.int8)
    auc, logloss = score_predictions(y_true, probabilities)
    rmse = float(np.sqrt(np.mean((y_true - probabilities) ** 2)))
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
    counts = {
        "common_items": len(q.index),
        "valid_attempts": len(attempts),
        "train_attempts": len(training),
        "test_attempts": len(evaluation),
        "test_students": int(evaluation["student_id"].nunique()),
        "evaluation_correct": int(y_true.sum()),
        "evaluation_incorrect": int(len(y_true) - y_true.sum()),
    }
    metrics = {
        "auc": auc,
        "rmse": rmse,
        "logloss": logloss,
        "aic": aic,
        "bic": bic,
    }
    summary = {
        "inputs": {
            "history": str(HISTORY_PATH.relative_to(ROOT)),
            "q_matrix": str(Q_PATHS[model_name].relative_to(ROOT)),
            "item_metadata": str(ITEM_PATH.relative_to(ROOT)),
            "frozen_split": str(SPLIT_PATH.relative_to(ROOT)),
        },
        "counts": counts,
        "q_features": q_columns,
        "item_attribute_features": {
            "encoding": "one-hot categorical labels; no ordinal spacing assumed",
            "difficulty_categories": sorted(
                item_metadata["difficulty_label"].unique()
            ),
            "discrimination_categories": sorted(
                item_metadata["discrimination_label"].unique()
            ),
            "feature_columns": list(item_features.columns),
            "feature_count": int(item_features.shape[1]),
            "items_with_complete_labels": int(len(item_features)),
        },
        "metrics": metrics,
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
                f"{model_name} Q values",
                "log1p(earlier practice count) multiplied by current Q",
                "difficulty_label one-hot",
                "discrimination_label one-hot",
            ],
            "regularization": "L2 (scikit-learn LogisticRegression default)",
            "C": REG_C,
            "solver": SOLVER,
            "max_iter": MAX_ITER,
            "fit_intercept": True,
            "training_practice_history": (
                "training responses with strictly earlier timestamps only; "
                "same-time ties excluded"
            ),
            "evaluation_practice_history": (
                "training history strictly before each student's first "
                "evaluation timestamp; evaluation responses never added"
            ),
        },
        "item_attribute_coefficients": {
            str(name): float(value)
            for name, value in zip(
                [
                    f"item_attribute:{column}"
                    for column in item_features.columns
                ],
                model.coef_[0][-item_features.shape[1] :],
            )
        },
        "execution_seconds": round(time.perf_counter() - started, 3),
        "checks": {
            "train_test_attempt_id_overlap": len(overlap),
            "all_evaluation_students_have_earlier_training": True,
            "item_attributes_complete_for_all_common_items": True,
            "evaluation_prediction_rows_match_test_attempts": (
                len(predictions) == len(evaluation)
            ),
            "evaluation_probabilities_finite_and_in_range": bool(
                np.isfinite(probabilities).all()
                and ((probabilities >= 0) & (probabilities <= 1)).all()
            ),
        },
    }
    return predictions, metrics, summary


def main():
    if OUTPUT_ROOT.exists():
        raise FileExistsError(
            f"결과 폴더가 이미 있습니다. 기존 파일을 보존합니다: {OUTPUT_ROOT}"
        )

    split_reference = pd.read_csv(
        SPLIT_PATH, dtype="string", keep_default_na=False
    )
    output_rows = []
    model_summaries = {}

    for model_name in MODEL_NAMES:
        attempts, q, common_items, q_columns = load_inputs(model_name)
        item_metadata, item_features, difficulty_categories, discrimination_categories = (
            load_item_features(common_items)
        )
        if len(item_metadata) != EXPECTED["common_items"]:
            raise ValueError("문항 속성이 포함된 공통 문항 수가 예상과 다릅니다.")
        if len(item_features) == 0:
            raise ValueError("난이도·변별도 one-hot 특성이 비어 있습니다.")

        split = load_frozen_split(attempts, SPLIT_PATH)
        split_columns = [
            "attempt_id",
            "student_id",
            "item_id",
            "test_completed_at",
            "split",
        ]
        left = split_reference[split_columns].sort_values(
            "attempt_id"
        ).reset_index(drop=True)
        right = split[split_columns].sort_values(
            "attempt_id"
        ).reset_index(drop=True)
        if not left.equals(right):
            raise ValueError(f"{model_name}: 기존 고정 split과 일치하지 않습니다.")

        training = split[split["split"] == "train"]
        evaluation = split[split["split"] == "test"]
        if (
            len(training) != EXPECTED["train_attempts"]
            or len(evaluation) != EXPECTED["test_attempts"]
            or evaluation["student_id"].nunique() != EXPECTED["test_students"]
        ):
            raise ValueError(f"{model_name}: 고정 split의 건수가 예상과 다릅니다.")
        afm_validation = validate_previous_afm_predictions(
            model_name, evaluation
        )

        predictions, metrics, summary = fit_and_evaluate(
            model_name,
            attempts,
            q,
            q_columns,
            item_metadata,
            item_features,
            split,
        )
        summary["item_attribute_features"]["difficulty_categories"] = (
            difficulty_categories
        )
        summary["item_attribute_features"]["discrimination_categories"] = (
            discrimination_categories
        )
        summary["previous_afm_prediction_comparison"] = afm_validation
        summary["expected_counts"] = EXPECTED

        result_dir = OUTPUT_ROOT / model_name
        result_dir.mkdir(parents=True, exist_ok=False)
        split[split_columns].to_csv(
            result_dir / "attempt_split.csv",
            index=False,
            encoding="utf-8-sig",
        )
        predictions.to_csv(
            result_dir / "evaluation_predictions.csv",
            index=False,
            encoding="utf-8-sig",
        )
        write_json(result_dir / "summary.json", summary)

        output_rows.append(
            {
                "q_matrix": model_name,
                "common_items": len(common_items),
                "train_attempts": len(training),
                "test_attempts": len(evaluation),
                "test_students": int(evaluation["student_id"].nunique()),
                "auc": metrics["auc"],
                "rmse": metrics["rmse"],
                "logloss": metrics["logloss"],
                "aic": metrics["aic"],
                "bic": metrics["bic"],
                "execution_seconds": summary["execution_seconds"],
            }
        )
        model_summaries[model_name] = summary
        print(
            f"{model_name}: AUC={metrics['auc']:.4f}, "
            f"RMSE={metrics['rmse']:.4f}, Logloss={metrics['logloss']:.4f}, "
            f"AIC={metrics['aic']:.2f}, BIC={metrics['bic']:.2f}"
        )

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    comparison = pd.DataFrame(output_rows)
    comparison.to_csv(
        OUTPUT_ROOT / "comparison_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )
    write_json(
        OUTPUT_ROOT / "run_summary.json",
        {
            "q_matrices": list(MODEL_NAMES),
            "frozen_split": str(SPLIT_PATH.relative_to(ROOT)),
            "item_metadata": str(ITEM_PATH.relative_to(ROOT)),
            "common_item_count": EXPECTED["common_items"],
            "item_attribute_encoding": (
                "one-hot categorical labels for difficulty_label and "
                "discrimination_label"
            ),
            "afm_settings": {
                "regularization": "L2 (default)",
                "C": REG_C,
                "solver": SOLVER,
                "max_iter": MAX_ITER,
                "fit_intercept": True,
                "item_features_added": True,
            },
            "model_summaries": model_summaries,
        },
    )


if __name__ == "__main__":
    main()
