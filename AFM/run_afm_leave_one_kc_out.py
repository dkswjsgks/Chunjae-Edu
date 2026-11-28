"""Fit an AFM model and one-KC-at-a-time ablations on the frozen split."""

import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression

from run_afm_with_item_parameters import (
    ITEM_PATH,
    add_item_features,
    load_item_features,
)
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
MODEL_NAME = "fewshot"  # Change to "zeroshot" or "cot" to switch Q-matrices.
EXPECTED_KC_COUNTS = {"zeroshot": 39, "fewshot": 48, "cot": 52}
OUTPUT_DIR = HERE / f"repeat_{MODEL_NAME}"
OUTPUT_PREFIX = "new_"
OUTPUT_FILENAMES = (
    "new_attempt_split.csv",
    "new_evaluation_predictions.csv",
    "new_kc_ablation_metrics.csv",
    "new_summary.json",
    "new_report.md",
)
SPLIT_PATH = HERE / "results" / "baseline" / "attempt_split.csv"
REFERENCE_DIR = (
    HERE / "results_with_item_difficulty_discrimination" / MODEL_NAME
)
BOOTSTRAP_SEED = 20261125
BOOTSTRAP_VALID_REPLICATES = 2000


def auc_layout(probabilities):
    order = np.argsort(probabilities, kind="mergesort")
    sorted_probabilities = probabilities[order]
    starts = np.r_[
        0,
        np.flatnonzero(sorted_probabilities[1:] != sorted_probabilities[:-1]) + 1,
    ]
    return order, starts


def weighted_auc(y_true, row_weights, layout):
    positive_total = float(np.sum(row_weights * y_true))
    negative_total = float(np.sum(row_weights * (1 - y_true)))
    if positive_total == 0 or negative_total == 0:
        return None

    order, starts = layout
    sorted_weights = row_weights[order]
    sorted_y = y_true[order]
    positive_by_score = np.add.reduceat(sorted_weights * sorted_y, starts)
    negative_by_score = np.add.reduceat(
        sorted_weights * (1 - sorted_y), starts
    )
    negatives_below = np.cumsum(negative_by_score) - negative_by_score
    wins_and_ties = np.sum(
        positive_by_score * (negatives_below + 0.5 * negative_by_score)
    )
    return float(wins_and_ties / (positive_total * negative_total))


def fit_and_predict(
    q, training, evaluation, student_index, y_train, y_test, item_features
):
    qa_train, opportunities_train = attempt_matrices(training, q)
    qa_eval, opportunities_eval = evaluation_matrices(
        training, evaluation, q
    )
    x_train = design_matrix(
        training, qa_train, opportunities_train, student_index
    )
    x_eval = design_matrix(
        evaluation, qa_eval, opportunities_eval, student_index
    )
    x_train = add_item_features(x_train, training, item_features)
    x_eval = add_item_features(x_eval, evaluation, item_features)
    if x_train.shape[1] != x_eval.shape[1]:
        raise ValueError("학습·평가 feature 차원이 다릅니다.")

    model = LogisticRegression(C=REG_C, max_iter=MAX_ITER, solver=SOLVER)
    model.fit(x_train, y_train)
    probabilities = model.predict_proba(x_eval)[:, 1]
    if (
        len(probabilities) != len(evaluation)
        or not np.isfinite(probabilities).all()
        or ((probabilities < 0) | (probabilities > 1)).any()
    ):
        raise ValueError("평가 응답별 정답 확률이 유효하지 않습니다.")

    auc, logloss = score_predictions(y_test, probabilities)
    rmse = float(np.sqrt(np.mean((y_test - probabilities) ** 2)))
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
    metrics = {
        "auc": auc,
        "rmse": rmse,
        "logloss": logloss,
        "aic": float(2 * parameter_count - 2 * training_log_likelihood),
        "bic": float(
            np.log(len(y_train)) * parameter_count
            - 2 * training_log_likelihood
        ),
    }
    return probabilities, metrics, {
        "training_log_likelihood": training_log_likelihood,
        "nominal_parameter_count": parameter_count,
        "training_feature_dimension": int(x_train.shape[1]),
        "evaluation_feature_dimension": int(x_eval.shape[1]),
        "active_kc_count_in_training": int(np.count_nonzero(qa_train.sum(axis=0))),
        "inactive_kcs_retained": [
            str(column)
            for column, active in zip(q.columns, qa_train.sum(axis=0) > 0)
            if not active
        ],
    }


def main():
    started = time.perf_counter()
    existing_outputs = [
        name for name in OUTPUT_FILENAMES if (OUTPUT_DIR / name).exists()
    ]
    if existing_outputs:
        raise FileExistsError(
            f"새 실행 결과 파일이 이미 있습니다. 기존 파일을 보존합니다: "
            f"{existing_outputs}"
        )

    if MODEL_NAME not in EXPECTED_KC_COUNTS:
        raise ValueError(f"지원하지 않는 MODEL_NAME입니다: {MODEL_NAME}")
    attempts, q_original, common_items, kc_columns = load_inputs(MODEL_NAME)
    item_metadata, item_features, difficulty_categories, discrimination_categories = (
        load_item_features(common_items)
    )
    if len(item_features) != EXPECTED["common_items"]:
        raise ValueError("공통 문항 난이도·변별도 특성이 모두 필요합니다.")
    if len(kc_columns) != EXPECTED_KC_COUNTS[MODEL_NAME] or not all(
        column.startswith("KC-") for column in kc_columns
    ):
        raise ValueError(
            f"{MODEL_NAME} Q-matrix의 KC 열 수가 예상과 다릅니다: "
            f"{len(kc_columns)}"
        )

    split_attempts = load_frozen_split(attempts, SPLIT_PATH)
    training = split_attempts[split_attempts["split"] == "train"].copy()
    evaluation = split_attempts[split_attempts["split"] == "test"].copy()
    training = training.sort_values(
        ["student_id", "_time", "attempt_id"], kind="mergesort"
    ).reset_index(drop=True)
    evaluation = evaluation.sort_values(
        ["student_id", "_time", "attempt_id"], kind="mergesort"
    ).reset_index(drop=True)
    if len(common_items) != EXPECTED["common_items"]:
        raise ValueError(f"공통 문항 수가 예상과 다릅니다: {len(common_items)}")
    if len(attempts) != EXPECTED["valid_attempts"]:
        raise ValueError(f"유효 응답 수가 예상과 다릅니다: {len(attempts)}")
    if len(training) != EXPECTED["train_attempts"]:
        raise ValueError(f"학습 응답 수가 예상과 다릅니다: {len(training)}")
    if len(evaluation) != EXPECTED["test_attempts"]:
        raise ValueError(f"평가 응답 수가 예상과 다릅니다: {len(evaluation)}")
    if evaluation["student_id"].nunique() != EXPECTED["test_students"]:
        raise ValueError("평가 학생 수가 예상과 다릅니다.")
    if training["attempt_id"].isin(evaluation["attempt_id"]).any():
        raise ValueError("학습·평가 attempt_id가 겹칩니다.")

    first_test_time = evaluation.groupby("student_id")["_time"].min()
    last_train_time = training.groupby("student_id")["_time"].max()
    if not first_test_time.index.isin(last_train_time.index).all():
        raise ValueError("평가 학생 중 학습 이력이 없는 학생이 있습니다.")
    if not (last_train_time.loc[first_test_time.index] < first_test_time).all():
        raise ValueError("평가 시작보다 이른 학습 기록이 없는 학생이 있습니다.")

    y_train = training["y"].to_numpy(dtype=np.int8)
    y_test = evaluation["y"].to_numpy(dtype=np.int8)
    if int(y_test.sum()) != 430 or len(y_test) - int(y_test.sum()) != 338:
        raise ValueError("평가 정답·오답 수가 예상과 다릅니다.")
    student_index = {
        student_id: index
        for index, student_id in enumerate(training["student_id"].drop_duplicates())
    }

    reference_split = pd.read_csv(
        REFERENCE_DIR / "attempt_split.csv",
        dtype={
            "attempt_id": "string",
            "student_id": "string",
            "item_id": "string",
            "test_completed_at": "string",
            "split": "string",
        },
        keep_default_na=False,
    )
    split_columns = [
        "attempt_id",
        "student_id",
        "item_id",
        "test_completed_at",
        "split",
    ]
    frozen_split = pd.read_csv(
        SPLIT_PATH, dtype="string", keep_default_na=False
    )
    saved_split = split_attempts[split_columns].copy()
    frozen_split = frozen_split.sort_values("attempt_id").reset_index(drop=True)
    reference_split = reference_split.sort_values("attempt_id").reset_index(drop=True)
    saved_split = saved_split.sort_values("attempt_id").reset_index(drop=True)
    if not frozen_split[split_columns].equals(reference_split[split_columns]):
        raise ValueError(
            f"기존 {MODEL_NAME} split이 Baseline 고정 split과 다릅니다."
        )
    if not frozen_split[split_columns].equals(saved_split[split_columns]):
        raise ValueError("읽어온 split이 Baseline 고정 split과 다릅니다.")

    original_probabilities, original_metrics, original_fit = fit_and_predict(
        q_original,
        training,
        evaluation,
        student_index,
        y_train,
        y_test,
        item_features,
    )
    original_predictions = pd.DataFrame(
        {
            "model_id": f"{MODEL_NAME}_original",
            "removed_kc": "",
            "attempt_id": evaluation["attempt_id"].astype("string"),
            "student_id": evaluation["student_id"].astype("string"),
            "item_id": evaluation["item_id"].astype("string"),
            "test_completed_at": evaluation["test_completed_at"].astype(
                "string"
            ),
            "y_true": y_test,
            "p_correct": original_probabilities,
            "q_matrix": MODEL_NAME,
            "difficulty_label": evaluation["item_id"].map(
                item_metadata["difficulty_label"]
            ),
            "discrimination_label": evaluation["item_id"].map(
                item_metadata["discrimination_label"]
            ),
        }
    )
    prediction_frames = [original_predictions]
    ablation_metrics = []

    for run_number, kc in enumerate(kc_columns, start=1):
        q_reduced = q_original.drop(columns=[kc]).copy()
        expected_columns = [column for column in kc_columns if column != kc]
        if q_reduced.columns.tolist() != expected_columns:
            raise ValueError(f"{kc} 제외 Q-matrix 열이 예상과 다릅니다.")

        probabilities, metrics, fit_details = fit_and_predict(
            q_reduced,
            training,
            evaluation,
            student_index,
            y_train,
            y_test,
            item_features,
        )
        if len(training) != EXPECTED["train_attempts"] or len(evaluation) != EXPECTED["test_attempts"]:
            raise ValueError("KC 제거 중 학습·평가 응답 수가 변경됐습니다.")
        model_id = f"{MODEL_NAME}_without_{kc}"
        prediction_frames.append(
            pd.DataFrame(
                {
                    "model_id": model_id,
                    "removed_kc": kc,
                    "attempt_id": evaluation["attempt_id"].astype("string"),
                    "student_id": evaluation["student_id"].astype("string"),
                    "item_id": evaluation["item_id"].astype("string"),
                    "test_completed_at": evaluation[
                        "test_completed_at"
                    ].astype("string"),
                    "y_true": y_test,
                    "p_correct": probabilities,
                    "q_matrix": MODEL_NAME,
                    "difficulty_label": evaluation["item_id"].map(
                        item_metadata["difficulty_label"]
                    ),
                    "discrimination_label": evaluation["item_id"].map(
                        item_metadata["discrimination_label"]
                    ),
                }
            )
        )

        row = {
            "model_id": model_id,
            "removed_kc": kc,
            "original_kc_count": len(kc_columns),
            "kc_count_in_model_input": len(q_reduced.columns),
            "active_kc_count_in_training": fit_details[
                "active_kc_count_in_training"
            ],
        }
        for metric in ("auc", "rmse", "logloss", "aic", "bic"):
            row[f"original_{metric}"] = original_metrics[metric]
            row[f"without_kc_{metric}"] = metrics[metric]
            row[f"delta_{metric}"] = metrics[metric] - original_metrics[metric]
        row.update(
            {
                "delta_auc_ci95_lower": None,
                "delta_auc_ci95_upper": None,
                "training_log_likelihood": fit_details[
                    "training_log_likelihood"
                ],
                "nominal_parameter_count": fit_details[
                    "nominal_parameter_count"
                ],
                "training_feature_dimension": fit_details[
                    "training_feature_dimension"
                ],
                "inactive_kcs_retained": "|".join(
                    fit_details["inactive_kcs_retained"]
                ),
            }
        )
        ablation_metrics.append(row)
        print(f"Fitted {run_number}/{len(kc_columns)}: {kc}")

    predictions = pd.concat(prediction_frames, ignore_index=True)
    expected_prediction_rows = (1 + len(kc_columns)) * len(evaluation)
    if len(predictions) != expected_prediction_rows:
        raise ValueError(
            f"예측 행 수가 {expected_prediction_rows}가 아닙니다: {len(predictions)}"
        )
    if predictions.duplicated(["model_id", "attempt_id"]).any():
        raise ValueError("모델별 attempt_id 예측이 중복됩니다.")
    prediction_counts = predictions.groupby("model_id")["attempt_id"].nunique()
    expected_model_ids = {f"{MODEL_NAME}_original"} | {
        f"{MODEL_NAME}_without_{kc}" for kc in kc_columns
    }
    if set(prediction_counts.index) != expected_model_ids:
        raise ValueError(
            f"{MODEL_NAME} 원본과 {len(kc_columns)}개 KC 제거 모델이 "
            "모두 생성되지 않았습니다."
        )
    if not prediction_counts.eq(len(evaluation)).all():
        raise ValueError("모든 모델이 평가 응답 768건을 예측하지 않았습니다.")

    reference_predictions = pd.read_csv(
        REFERENCE_DIR / "evaluation_predictions.csv",
        dtype={
            "attempt_id": "string",
            "student_id": "string",
            "item_id": "string",
        },
    )
    reference_aligned = reference_predictions.set_index("attempt_id").reindex(
        evaluation["attempt_id"].astype("string")
    )
    original_aligned = original_predictions.set_index("attempt_id").reindex(
        evaluation["attempt_id"].astype("string")
    )
    for column in ("student_id", "item_id", "y_true"):
        if not reference_aligned[column].astype(str).equals(
            original_aligned[column].astype(str)
        ):
            raise ValueError(
                f"기존 {MODEL_NAME} 원본 예측의 {column}이 일치하지 않습니다."
            )

    metadata = original_predictions.set_index("attempt_id").sort_index()
    for model_id in sorted(expected_model_ids - {f"{MODEL_NAME}_original"}):
        candidate = predictions[predictions["model_id"] == model_id].set_index(
            "attempt_id"
        ).sort_index()
        if not candidate.index.equals(metadata.index):
            raise ValueError(f"{model_id}의 평가 attempt_id가 원본과 다릅니다.")
        for column in ("student_id", "item_id", "y_true"):
            if not candidate[column].astype(str).equals(metadata[column].astype(str)):
                raise ValueError(f"{model_id}의 평가 {column}이 원본과 다릅니다.")

    reference_probabilities = reference_aligned["p_correct"].to_numpy(dtype=float)
    if not np.allclose(
        original_probabilities, reference_probabilities, rtol=0, atol=1e-12
    ):
        raise ValueError(
            f"새 {MODEL_NAME} 원본 모델 예측이 저장된 결과와 다릅니다."
        )

    evaluation_ids = evaluation["attempt_id"].astype("string").tolist()
    y_aligned = evaluation.set_index("attempt_id").loc[
        evaluation_ids, "y"
    ].to_numpy(dtype=np.int8)
    prediction_matrix = predictions.pivot(
        index="attempt_id", columns="model_id", values="p_correct"
    ).reindex(evaluation_ids)
    model_order = [f"{MODEL_NAME}_original"] + [
        f"{MODEL_NAME}_without_{kc}" for kc in kc_columns
    ]
    probability_arrays = {
        model_id: prediction_matrix[model_id].to_numpy(dtype=float)
        for model_id in model_order
    }
    auc_layouts = {
        model_id: auc_layout(probabilities)
        for model_id, probabilities in probability_arrays.items()
    }

    test_weights = np.ones(len(y_aligned), dtype=np.int64)
    for model_id in model_order:
        custom_auc = weighted_auc(
            y_aligned, test_weights, auc_layouts[model_id]
        )
        sklearn_auc = roc_auc_score(y_aligned, probability_arrays[model_id])
        if not np.isclose(custom_auc, sklearn_auc, atol=1e-12, rtol=0):
            raise ValueError("Bootstrap AUC 계산 검증에 실패했습니다.")

    student_ids = evaluation["student_id"].astype("string").to_numpy()
    unique_students = pd.Index(student_ids).unique()
    student_codes = pd.Categorical(
        student_ids, categories=unique_students, ordered=True
    ).codes
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    bootstrap_deltas = np.empty(
        (BOOTSTRAP_VALID_REPLICATES, len(kc_columns)), dtype=float
    )
    valid_replicates = 0
    skipped_single_class = 0
    while valid_replicates < BOOTSTRAP_VALID_REPLICATES:
        sampled_students = rng.integers(
            0, len(unique_students), size=len(unique_students)
        )
        student_multiplicity = np.bincount(
            sampled_students, minlength=len(unique_students)
        )
        row_weights = student_multiplicity[student_codes]
        if (
            np.sum(row_weights * y_aligned) == 0
            or np.sum(row_weights * (1 - y_aligned)) == 0
        ):
            skipped_single_class += 1
            continue

        auc_original = weighted_auc(
            y_aligned, row_weights, auc_layouts[f"{MODEL_NAME}_original"]
        )
        for index, kc in enumerate(kc_columns):
            auc_without = weighted_auc(
                y_aligned,
                row_weights,
                auc_layouts[f"{MODEL_NAME}_without_{kc}"],
            )
            bootstrap_deltas[valid_replicates, index] = (
                auc_without - auc_original
            )
        valid_replicates += 1
        if valid_replicates % 500 == 0:
            print(f"Bootstrap valid replicates: {valid_replicates}")

    ci_lower, ci_upper = np.percentile(
        bootstrap_deltas, [2.5, 97.5], axis=0
    )
    results = pd.DataFrame(ablation_metrics)
    results["delta_auc_ci95_lower"] = ci_lower
    results["delta_auc_ci95_upper"] = ci_upper
    results["delta_auc_ci95_contains_zero"] = (
        (results["delta_auc_ci95_lower"] <= 0)
        & (results["delta_auc_ci95_upper"] >= 0)
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    split_attempts[
        ["attempt_id", "student_id", "item_id", "test_completed_at", "split"]
    ].to_csv(
        OUTPUT_DIR / f"{OUTPUT_PREFIX}attempt_split.csv",
        index=False,
        encoding="utf-8-sig",
    )
    predictions.to_csv(
        OUTPUT_DIR / f"{OUTPUT_PREFIX}evaluation_predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )
    results.to_csv(
        OUTPUT_DIR / f"{OUTPUT_PREFIX}kc_ablation_metrics.csv",
        index=False,
        encoding="utf-8-sig",
    )

    summary = {
        "analysis": f"{MODEL_NAME} AFM leave-one-KC-out exploratory ablation",
        "inputs": {
            "history": str(HISTORY_PATH.relative_to(ROOT)),
            "model_name": MODEL_NAME,
            "q_matrix": str(Q_PATHS[MODEL_NAME].relative_to(ROOT)),
            "item_metadata": str(ITEM_PATH.relative_to(ROOT)),
            "common_item_reference_matrices": {
                name: str(path.relative_to(ROOT)) for name, path in Q_PATHS.items()
            },
            "frozen_split": str(SPLIT_PATH.relative_to(ROOT)),
        },
        "counts": {
            "common_items": len(common_items),
            "q_matrix_rows": int(len(pd.read_csv(Q_PATHS[MODEL_NAME]))),
            "input_kc_columns": len(kc_columns),
            "valid_attempts": len(attempts),
            "train_attempts": len(training),
            "test_attempts": len(evaluation),
            "test_students": int(evaluation["student_id"].nunique()),
            "evaluation_correct": int(y_test.sum()),
            "evaluation_incorrect": int(len(y_test) - y_test.sum()),
            "models": 1 + len(kc_columns),
            "kc_removal_models": len(kc_columns),
            "prediction_rows": len(predictions),
        },
        "expected_counts": {
            **EXPECTED,
            "input_kc_columns": EXPECTED_KC_COUNTS[MODEL_NAME],
            "models": 1 + EXPECTED_KC_COUNTS[MODEL_NAME],
            "prediction_rows": (
                1 + EXPECTED_KC_COUNTS[MODEL_NAME]
            ) * EXPECTED["test_attempts"],
        },
        "original_model": {
            "model_id": f"{MODEL_NAME}_original",
            "metrics": original_metrics,
            "fit_details": original_fit,
        },
        "afm_settings": {
            "model": "sklearn LogisticRegression",
            "regularization": "L2 (default)",
            "C": REG_C,
            "solver": SOLVER,
            "max_iter": MAX_ITER,
            "fit_intercept": True,
            "features": [
                "student_id one-hot",
                f"current {MODEL_NAME} Q values",
                "log1p(earlier practice count) multiplied by current Q",
                "difficulty_label one-hot",
                "discrimination_label one-hot",
            ],
            "item_attribute_features": {
                "encoding": "one-hot categorical labels; no ordinal spacing assumed",
                "difficulty_categories": difficulty_categories,
                "discrimination_categories": discrimination_categories,
                "feature_columns": list(item_features.columns),
                "feature_count": int(item_features.shape[1]),
                "items_with_complete_labels": int(len(item_features)),
            },
            "training_practice_history": (
                "only training responses with strictly earlier timestamps; "
                "same-time ties excluded"
            ),
            "evaluation_practice_history": (
                "training responses strictly before each student's first "
                "evaluation timestamp; evaluation responses never added"
            ),
            "inactive_kc_columns": (
                "retained in the model input; no KC columns are automatically dropped"
            ),
        },
        "bootstrap": {
            "unit": "student",
            "paired": True,
            "confidence_level": 0.95,
            "seed": BOOTSTRAP_SEED,
            "valid_replicates": valid_replicates,
            "skipped_single_class_replicates": skipped_single_class,
            "ci_method": "percentile 2.5th and 97.5th percentiles of paired delta AUC",
            "same_student_sample_for_all_models": True,
            "multiple_comparison_adjustment": "none; exploratory intervals",
        },
        "information_criteria_method": {
            "data": "training split",
            "caveat": (
                "AIC/BIC are nominal-parameter-count approximations because "
                "the logistic regression is L2-regularized."
            ),
        },
        "execution_seconds": round(time.perf_counter() - started, 3),
        "checks": {
            "split_matches_baseline_and_saved_model_split": True,
            "train_test_attempt_id_overlap": 0,
            "all_evaluation_students_have_earlier_training": True,
            "each_model_predicts_every_evaluation_attempt_once": True,
            "prediction_rows_equal_model_count_times_768": len(predictions)
            == (
                1 + EXPECTED_KC_COUNTS[MODEL_NAME]
            ) * EXPECTED["test_attempts"],
            "all_removal_models_drop_exactly_one_original_kc": len(results)
            == len(kc_columns),
            "new_original_predictions_match_saved_model": True,
            "valid_bootstrap_replicates_equal_2000": (
                valid_replicates == BOOTSTRAP_VALID_REPLICATES
            ),
        },
        "results_csv": f"{OUTPUT_PREFIX}kc_ablation_metrics.csv",
        "predictions_csv": f"{OUTPUT_PREFIX}evaluation_predictions.csv",
    }
    write_json(OUTPUT_DIR / f"{OUTPUT_PREFIX}summary.json", summary)

    print(f"Output: {OUTPUT_DIR}")
    print(
        f"Models: {summary['counts']['models']}; predictions: "
        f"{summary['counts']['prediction_rows']}"
    )
    print(
        f"Bootstrap: {valid_replicates} valid, "
        f"{skipped_single_class} skipped; seed={BOOTSTRAP_SEED}"
    )
    print(f"Execution: {summary['execution_seconds']:.2f} seconds")


if __name__ == "__main__":
    main()
