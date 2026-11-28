"""Train basic NeuralCDM models on the frozen AFM split."""

import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import log_loss, roc_auc_score
from torch import nn
from torch.nn import functional as F


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
AFM_DIR = ROOT / "AFM"
sys.path.insert(0, str(AFM_DIR))

from run_baseline_afm import (  # noqa: E402
    EXPECTED,
    Q_PATHS,
    load_frozen_split,
    load_inputs,
)


OUTPUT_ROOT = HERE
ITEM_PATH = ROOT / "분석 데이터" / "문항.csv"
MODEL_NAMES = ("baseline", "zeroshot", "fewshot", "cot")
SEEDS = (42, 123, 2025)
EMBEDDING_DIM = 32
HIDDEN_DIM = 64
EPOCHS = 100
BATCH_SIZE = 256
LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.00001
GRAD_CLIP_NORM = 5.0
DEVICE = torch.device("cpu")
UNKNOWN_LABEL = "unknown"


class NeuralCDM(nn.Module):
    def __init__(
        self,
        student_count,
        item_count,
        kc_count,
        embedding_dim,
        hidden_dim,
        initial_correct_rate,
    ):
        super().__init__()
        self.student_embedding = nn.Embedding(student_count, embedding_dim)
        self.item_embedding = nn.Embedding(item_count, embedding_dim)
        self.student_mastery = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, kc_count),
        )
        self.item_difficulty = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, kc_count),
        )
        self.item_discrimination = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, kc_count),
        )
        self.student_bias = nn.Embedding(student_count, 1)
        self.item_bias = nn.Embedding(item_count, 1)
        self.global_bias = nn.Parameter(
            torch.tensor(
                math.log(initial_correct_rate / (1 - initial_correct_rate)),
                dtype=torch.float32,
            )
        )

        nn.init.normal_(self.student_embedding.weight, mean=0.0, std=0.1)
        nn.init.normal_(self.item_embedding.weight, mean=0.0, std=0.1)
        nn.init.zeros_(self.student_bias.weight)
        nn.init.zeros_(self.item_bias.weight)

    def forward(self, student_ids, item_ids, q_values):
        student_latent = self.student_embedding(student_ids)
        item_latent = self.item_embedding(item_ids)
        mastery = torch.sigmoid(self.student_mastery(student_latent))
        difficulty = torch.sigmoid(self.item_difficulty(item_latent))
        discrimination = 2.0 * torch.sigmoid(
            self.item_discrimination(item_latent)
        )
        concept_response = torch.sigmoid(
            5.0 * (mastery - difficulty) * discrimination
        )

        kc_counts = q_values.sum(dim=1, keepdim=True)
        mean_concept_response = (
            q_values * concept_response
        ).sum(dim=1, keepdim=True) / kc_counts.clamp_min(1.0)
        knowledge_logit = 4.0 * (mean_concept_response - 0.5)
        knowledge_logit = torch.where(
            kc_counts > 0, knowledge_logit, torch.zeros_like(knowledge_logit)
        )
        return (
            knowledge_logit
            + self.student_bias(student_ids)
            + self.item_bias(item_ids)
            + self.global_bias
        ).squeeze(1)

    @torch.no_grad()
    def predict_proba(self, student_ids, item_ids, q_values):
        return torch.sigmoid(self(student_ids, item_ids, q_values))


class ItemLabelNeuralCDM(NeuralCDM):
    def __init__(
        self,
        student_count,
        item_count,
        kc_count,
        embedding_dim,
        hidden_dim,
        initial_correct_rate,
        difficulty_category_count,
        discrimination_category_count,
    ):
        super().__init__(
            student_count=student_count,
            item_count=item_count,
            kc_count=kc_count,
            embedding_dim=embedding_dim,
            hidden_dim=hidden_dim,
            initial_correct_rate=initial_correct_rate,
        )
        self.difficulty_effects = nn.Parameter(
            torch.zeros(difficulty_category_count, dtype=torch.float32)
        )
        self.discrimination_effects = nn.Parameter(
            torch.zeros(discrimination_category_count, dtype=torch.float32)
        )

    def forward(
        self,
        student_ids,
        item_ids,
        q_values,
        difficulty_codes,
        discrimination_codes,
    ):
        return (
            super().forward(student_ids, item_ids, q_values)
            + self.difficulty_effects[difficulty_codes]
            + self.discrimination_effects[discrimination_codes]
        )

    @torch.no_grad()
    def predict_proba(
        self,
        student_ids,
        item_ids,
        q_values,
        difficulty_codes,
        discrimination_codes,
    ):
        return torch.sigmoid(
            self(
                student_ids,
                item_ids,
                q_values,
                difficulty_codes,
                discrimination_codes,
            )
        )


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def attach_item_labels(attempts, common_items):
    labels = pd.read_csv(
        ITEM_PATH,
        usecols=["item_id", "difficulty_label", "discrimination_label"],
        dtype={
            "item_id": "string",
            "difficulty_label": "string",
            "discrimination_label": "string",
        },
        keep_default_na=False,
    )
    source_row_count = len(labels)
    blank_item_ids = int(labels["item_id"].eq("").sum())
    blank_difficulty_labels = int(labels["difficulty_label"].str.strip().eq("").sum())
    blank_discrimination_labels = int(
        labels["discrimination_label"].str.strip().eq("").sum()
    )
    source_ids = labels.loc[labels["item_id"].ne(""), "item_id"]
    duplicate_count = int(source_ids.duplicated().sum())
    if duplicate_count:
        raise ValueError(f"{ITEM_PATH} contains duplicate item_id values.")

    labels = labels.loc[labels["item_id"].ne("")].set_index("item_id")
    item_labels = {}
    for item_id in common_items:
        row = labels.loc[item_id] if item_id in labels.index else None
        item_labels[item_id] = {
            "difficulty_label": (
                str(row["difficulty_label"]).strip() if row is not None else ""
            )
            or UNKNOWN_LABEL,
            "discrimination_label": (
                str(row["discrimination_label"]).strip() if row is not None else ""
            )
            or UNKNOWN_LABEL,
        }

    mapped = attempts.copy()
    attempt_ids = mapped["attempt_id"].reset_index(drop=True)
    for column in ("difficulty_label", "discrimination_label"):
        lookup = {item: values[column] for item, values in item_labels.items()}
        mapped[column] = mapped["item_id"].map(lookup)
    if len(mapped) != len(attempts) or not mapped["attempt_id"].reset_index(
        drop=True
    ).equals(attempt_ids):
        raise ValueError("Label mapping changed the response rows.")
    if mapped[["difficulty_label", "discrimination_label"]].isna().any().any():
        raise ValueError("Label mapping left a response without a category.")

    counts = {
        "source_item_rows": int(source_row_count),
        "source_blank_item_ids": blank_item_ids,
        "source_duplicate_item_ids": duplicate_count,
        "source_blank_difficulty_labels": blank_difficulty_labels,
        "source_blank_discrimination_labels": blank_discrimination_labels,
        "qmatrix_common_items": int(len(common_items)),
        "items_unmatched_in_item_csv": int(
            sum(item not in labels.index for item in common_items)
        ),
        "items_with_unknown_difficulty": int(
            sum(
                value["difficulty_label"] == UNKNOWN_LABEL
                for value in item_labels.values()
            )
        ),
        "items_with_unknown_discrimination": int(
            sum(
                value["discrimination_label"] == UNKNOWN_LABEL
                for value in item_labels.values()
            )
        ),
        "responses_with_unknown_difficulty": int(
            mapped["difficulty_label"].eq(UNKNOWN_LABEL).sum()
        ),
        "responses_with_unknown_discrimination": int(
            mapped["discrimination_label"].eq(UNKNOWN_LABEL).sum()
        ),
    }
    return mapped, item_labels, counts


def categorical_codes(items, item_labels, column):
    categories = sorted({item_labels[item][column] for item in items})
    category_index = {category: index for index, category in enumerate(categories)}
    by_item = np.array(
        [category_index[item_labels[item][column]] for item in items],
        dtype=np.int64,
    )
    return categories, by_item


def add_label_tensors(tensor_tuple, difficulty_by_item, discrimination_by_item):
    student_ids, item_ids, q_values, y_values = tensor_tuple
    difficulty_codes = torch.as_tensor(
        difficulty_by_item, dtype=torch.long, device=DEVICE
    )
    discrimination_codes = torch.as_tensor(
        discrimination_by_item, dtype=torch.long, device=DEVICE
    )
    return (
        student_ids,
        item_ids,
        q_values,
        difficulty_codes[item_ids],
        discrimination_codes[item_ids],
        y_values,
    )


def prepare_tensor_inputs(attempts, training, evaluation, q):
    train_students = sorted(training["student_id"].unique())
    student_index = {student_id: index for index, student_id in enumerate(train_students)}
    if not set(evaluation["student_id"]).issubset(student_index):
        raise ValueError("평가 학생 중 학습 데이터에 없는 학생이 있습니다.")

    item_ids = sorted(q.index.astype(str))
    item_index = {item_id: index for index, item_id in enumerate(item_ids)}
    if not set(attempts["item_id"]).issubset(item_index):
        raise ValueError("풀이 이력의 문항 중 Q-matrix에 없는 문항이 있습니다.")

    q_by_item = q.reindex(item_ids).to_numpy(dtype=np.float32)

    def encode(frame):
        student_ids = frame["student_id"].map(student_index)
        item_ids_encoded = frame["item_id"].map(item_index)
        if student_ids.isna().any() or item_ids_encoded.isna().any():
            raise ValueError("학생 또는 문항 ID 인코딩에 실패했습니다.")
        student_tensor = torch.tensor(
            np.array(student_ids.to_numpy(dtype=np.int64), copy=True),
            dtype=torch.long,
            device=DEVICE,
        )
        item_tensor = torch.tensor(
            np.array(item_ids_encoded.to_numpy(dtype=np.int64), copy=True),
            dtype=torch.long,
            device=DEVICE,
        )
        q_tensor = torch.tensor(
            np.array(q_by_item, dtype=np.float32, copy=True),
            dtype=torch.float32,
            device=DEVICE,
        )
        y_tensor = torch.as_tensor(
            np.array(frame["y"].to_numpy(dtype=np.float32), copy=True),
            dtype=torch.float32,
            device=DEVICE,
        )
        return student_tensor, item_tensor, q_tensor[item_tensor], y_tensor

    return (
        len(train_students),
        len(item_ids),
        q_by_item,
        encode(training),
        encode(evaluation),
        student_index,
        item_index,
    )


def train_one_seed(
    seed,
    student_count,
    item_count,
    kc_count,
    difficulty_categories,
    discrimination_categories,
    train_tensors,
    evaluation_tensors,
):
    started = time.perf_counter()
    set_seed(seed)
    torch_generator = torch.Generator(device="cpu")
    torch_generator.manual_seed(seed)

    (
        train_student_ids,
        train_item_ids,
        train_q,
        train_difficulty,
        train_discrimination,
        train_y,
    ) = train_tensors
    (
        eval_student_ids,
        eval_item_ids,
        eval_q,
        eval_difficulty,
        eval_discrimination,
        eval_y,
    ) = evaluation_tensors
    model = ItemLabelNeuralCDM(
        student_count=student_count,
        item_count=item_count,
        kc_count=kc_count,
        embedding_dim=EMBEDDING_DIM,
        hidden_dim=HIDDEN_DIM,
        initial_correct_rate=float(train_y.mean().item()),
        difficulty_category_count=len(difficulty_categories),
        discrimination_category_count=len(discrimination_categories),
    ).to(DEVICE)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    first_epoch_loss = None
    final_epoch_loss = None
    model.train()
    for epoch in range(EPOCHS):
        order = torch.randperm(len(train_y), generator=torch_generator)
        weighted_loss = 0.0
        for start in range(0, len(order), BATCH_SIZE):
            batch = order[start : start + BATCH_SIZE].to(DEVICE)
            logits = model(
                train_student_ids[batch],
                train_item_ids[batch],
                train_q[batch],
                train_difficulty[batch],
                train_discrimination[batch],
            )
            loss = F.binary_cross_entropy_with_logits(logits, train_y[batch])
            if not torch.isfinite(loss):
                raise ValueError(f"seed={seed}, epoch={epoch + 1}: loss가 유한하지 않습니다.")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
            optimizer.step()
            weighted_loss += float(loss.detach().item()) * len(batch)
        epoch_loss = weighted_loss / len(train_y)
        if epoch == 0:
            first_epoch_loss = epoch_loss
        final_epoch_loss = epoch_loss

    model.eval()
    with torch.no_grad():
        train_logits = model(
            train_student_ids,
            train_item_ids,
            train_q,
            train_difficulty,
            train_discrimination,
        )
        training_negative_log_likelihood = float(
            F.binary_cross_entropy_with_logits(
                train_logits, train_y, reduction="sum"
            ).item()
        )
        if not math.isfinite(training_negative_log_likelihood):
            raise ValueError(f"seed={seed}: 학습 negative log-likelihood가 유한하지 않습니다.")
        probabilities = (
            model.predict_proba(
                eval_student_ids,
                eval_item_ids,
                eval_q,
                eval_difficulty,
                eval_discrimination,
            )
            .detach()
            .cpu()
            .numpy()
        )
    y_true = eval_y.detach().cpu().numpy().astype(np.int8)
    if (
        len(probabilities) != len(y_true)
        or not np.isfinite(probabilities).all()
        or ((probabilities < 0) | (probabilities > 1)).any()
    ):
        raise ValueError(f"seed={seed}: 평가 정답 확률이 유효하지 않습니다.")

    trainable_parameter_count = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    training_observation_count = len(train_y)
    training_log_likelihood = -training_negative_log_likelihood
    aic = 2 * trainable_parameter_count - 2 * training_log_likelihood
    bic = (
        math.log(training_observation_count) * trainable_parameter_count
        - 2 * training_log_likelihood
    )
    elapsed_seconds = time.perf_counter() - started
    metrics = {
        "seed": seed,
        "auc": float(roc_auc_score(y_true, probabilities)),
        "rmse": float(np.sqrt(np.mean((y_true - probabilities) ** 2))),
        "logloss": float(
            log_loss(y_true, probabilities, labels=[0, 1])
        ),
        "aic": float(aic),
        "bic": float(bic),
        "training_log_likelihood": training_log_likelihood,
        "trainable_parameter_count": trainable_parameter_count,
        "training_observation_count": training_observation_count,
        "first_epoch_train_loss": first_epoch_loss,
        "final_epoch_train_loss": final_epoch_loss,
        "execution_seconds": round(elapsed_seconds, 3),
    }

    zero_q_mask = eval_q.sum(dim=1).eq(0).detach().cpu().numpy()
    zero_q_probabilities = probabilities[zero_q_mask]
    zero_q_check = {
        "zero_kc_evaluation_responses": int(zero_q_mask.sum()),
        "zero_kc_probabilities_finite_and_in_range": bool(
            np.isfinite(zero_q_probabilities).all()
            and ((zero_q_probabilities >= 0) & (zero_q_probabilities <= 1)).all()
        ),
        "zero_kc_probability_min": (
            float(zero_q_probabilities.min()) if len(zero_q_probabilities) else None
        ),
        "zero_kc_probability_max": (
            float(zero_q_probabilities.max()) if len(zero_q_probabilities) else None
        ),
    }
    return probabilities, metrics, zero_q_check


def validate_afm_predictions(model_name, evaluation):
    path = AFM_DIR / "results" / model_name / "evaluation_predictions.csv"
    if not path.is_file():
        return {"file_found": False, "attempt_ids_match": None, "y_true_match": None}

    afm = pd.read_csv(
        path,
        usecols=["attempt_id", "y_true"],
        dtype={"attempt_id": "string"},
    )
    if afm["attempt_id"].duplicated().any():
        raise ValueError(f"{path}에 중복된 평가 attempt_id가 있습니다.")
    expected = evaluation.set_index("attempt_id")["y"].sort_index().astype(np.int8)
    observed = (
        afm.set_index("attempt_id")["y_true"]
        .sort_index()
        .astype(np.int8)
    )
    if not expected.index.equals(observed.index):
        raise ValueError(f"{model_name} AFM 평가 attempt_id가 일치하지 않습니다.")
    if not expected.equals(observed):
        raise ValueError(f"{model_name} AFM 평가 y_true가 일치하지 않습니다.")
    return {
        "file_found": True,
        "attempt_ids_match": True,
        "y_true_match": True,
        "path": str(path.relative_to(ROOT)),
    }


def summarize_metric(seed_metrics, metric_name):
    values = seed_metrics[metric_name].to_numpy(dtype=float)
    return {
        "mean": float(values.mean()),
        "std": float(values.std(ddof=1)),
    }


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    split_path = AFM_DIR / "results" / "baseline" / "attempt_split.csv"
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    for model_name in MODEL_NAMES:
        attempts, q, common_items, kc_columns = load_inputs(model_name)
        split_attempts = load_frozen_split(attempts, split_path)
        split_attempts, item_labels, label_counts = attach_item_labels(
            split_attempts, common_items
        )
        training = split_attempts[split_attempts["split"] == "train"].copy()
        evaluation = split_attempts[split_attempts["split"] == "test"].copy()
        training = training.sort_values(
            ["student_id", "_time", "attempt_id"], kind="mergesort"
        ).reset_index(drop=True)
        evaluation = evaluation.sort_values(
            ["student_id", "_time", "attempt_id"], kind="mergesort"
        ).reset_index(drop=True)

        actual_counts = {
            "common_items": len(common_items),
            "valid_attempts": len(attempts),
            "train_attempts": len(training),
            "test_attempts": len(evaluation),
            "test_students": int(evaluation["student_id"].nunique()),
        }
        count_differences = {
            key: {"expected": expected, "actual": actual_counts[key]}
            for key, expected in EXPECTED.items()
            if actual_counts[key] != expected
        }
        if count_differences:
            raise ValueError(f"{model_name} 데이터 수가 예상과 다릅니다: {count_differences}")
        if training["attempt_id"].isin(evaluation["attempt_id"]).any():
            raise ValueError(f"{model_name} 학습·평가 attempt_id가 겹칩니다.")
        if evaluation["student_id"].nunique() != EXPECTED["test_students"]:
            raise ValueError(f"{model_name} 평가 학생 수가 예상과 다릅니다.")

        afm_match = validate_afm_predictions(model_name, evaluation)
        train_items = set(training["item_id"])
        evaluation_items = set(evaluation["item_id"])
        unseen_evaluation_items = evaluation_items - train_items
        if unseen_evaluation_items:
            unseen_evaluation_attempts = int(
                evaluation["item_id"].isin(unseen_evaluation_items).sum()
            )
        else:
            unseen_evaluation_attempts = 0

        q_zero_items = set(q.index[q.sum(axis=1).eq(0)].astype(str))
        evaluation_zero_items = evaluation_items & q_zero_items
        zero_q_evaluation_attempts = int(
            evaluation["item_id"].astype(str).isin(evaluation_zero_items).sum()
        )
        (
            student_count,
            item_count,
            q_by_item,
            train_tensors,
            evaluation_tensors,
            student_index,
            item_index,
        ) = prepare_tensor_inputs(attempts, training, evaluation, q)
        if len(item_index) != len(q_by_item) or len(student_index) != training["student_id"].nunique():
            raise ValueError(f"{model_name} 학생·문항 인덱스 수가 일치하지 않습니다.")
        items = sorted(q.index.astype(str))
        difficulty_categories, difficulty_by_item = categorical_codes(
            items, item_labels, "difficulty_label"
        )
        discrimination_categories, discrimination_by_item = categorical_codes(
            items, item_labels, "discrimination_label"
        )
        train_tensors = add_label_tensors(
            train_tensors, difficulty_by_item, discrimination_by_item
        )
        evaluation_tensors = add_label_tensors(
            evaluation_tensors, difficulty_by_item, discrimination_by_item
        )

        result_dir = OUTPUT_ROOT / model_name
        if result_dir.exists() and any(result_dir.iterdir()):
            raise FileExistsError(
                f"결과 폴더가 비어 있지 않습니다. 기존 결과를 보존합니다: {result_dir}"
            )
        result_dir.mkdir(parents=True, exist_ok=True)
        split_attempts[
            ["attempt_id", "student_id", "item_id", "test_completed_at", "split"]
        ].to_csv(
            result_dir / "attempt_split.csv",
            index=False,
            encoding="utf-8-sig",
        )

        seed_metric_rows = []
        prediction_frames = []
        zero_q_checks = []
        model_started = time.perf_counter()
        for seed in SEEDS:
            probabilities, metrics, zero_q_check = train_one_seed(
                seed=seed,
                student_count=student_count,
                item_count=item_count,
                kc_count=len(kc_columns),
                difficulty_categories=difficulty_categories,
                discrimination_categories=discrimination_categories,
                train_tensors=train_tensors,
                evaluation_tensors=evaluation_tensors,
            )
            if zero_q_check["zero_kc_evaluation_responses"] != zero_q_evaluation_attempts:
                raise ValueError(f"{model_name} seed={seed}: Q=0 평가 행 수가 다릅니다.")
            zero_q_checks.append(zero_q_check)
            seed_metric_rows.append(metrics)

            frame = evaluation[
                ["attempt_id", "student_id", "item_id"]
            ].copy()
            frame["y_true"] = evaluation["y"].to_numpy(dtype=np.int8)
            frame["p_correct"] = probabilities
            frame["q_matrix"] = model_name
            frame["seed"] = seed
            frame["difficulty_label"] = evaluation["difficulty_label"].to_numpy()
            frame["discrimination_label"] = evaluation[
                "discrimination_label"
            ].to_numpy()
            prediction_frames.append(frame)

        seed_metrics = pd.DataFrame(seed_metric_rows)
        predictions = pd.concat(prediction_frames, ignore_index=True)
        expected_prediction_rows = len(SEEDS) * len(evaluation)
        if len(predictions) != expected_prediction_rows:
            raise ValueError(f"{model_name} 예측 행 수가 예상과 다릅니다.")
        if predictions.duplicated(["seed", "attempt_id"]).any():
            raise ValueError(f"{model_name} 예측에 seed별 중복 attempt_id가 있습니다.")
        prediction_counts = predictions.groupby("seed")["attempt_id"].nunique()
        if not prediction_counts.eq(len(evaluation)).all():
            raise ValueError(f"{model_name}의 seed별 평가 예측 수가 다릅니다.")
        if (
            not np.isfinite(predictions["p_correct"]).all()
            or not predictions["p_correct"].between(0, 1).all()
        ):
            raise ValueError(f"{model_name} 예측 확률에 유효하지 않은 값이 있습니다.")

        seed_metrics.to_csv(
            result_dir / "seed_metrics.csv", index=False, encoding="utf-8-sig"
        )
        predictions[
            [
                "attempt_id",
                "student_id",
                "item_id",
                "y_true",
                "p_correct",
                "difficulty_label",
                "discrimination_label",
                "q_matrix",
                "seed",
            ]
        ].to_csv(
            result_dir / "evaluation_predictions.csv",
            index=False,
            encoding="utf-8-sig",
        )

        zero_q_unique_eval_items = len(evaluation_zero_items)
        summary = {
            "q_matrix": model_name,
            "q_matrix_path": str(Q_PATHS[model_name].relative_to(ROOT)),
            "split_path": str(split_path.relative_to(ROOT)),
            "counts": {
                **actual_counts,
                "kc_columns": len(kc_columns),
                "evaluation_correct": int(evaluation["y"].sum()),
                "evaluation_incorrect": int(
                    len(evaluation) - evaluation["y"].sum()
                ),
                "evaluation_unique_items": len(evaluation_items),
                "evaluation_items_unseen_in_training": len(
                    unseen_evaluation_items
                ),
                "evaluation_attempts_on_unseen_items": unseen_evaluation_attempts,
                "evaluation_items_with_all_zero_kc": zero_q_unique_eval_items,
                "evaluation_attempts_on_all_zero_kc_items": (
                    zero_q_evaluation_attempts
                ),
                "models": len(SEEDS),
                "prediction_rows": len(predictions),
            },
            "expected_counts": EXPECTED,
            "afm_prediction_comparison": afm_match,
            "metrics": {
                metric: summarize_metric(seed_metrics, metric)
                for metric in ("auc", "rmse", "logloss", "aic", "bic")
            },
            "seed_metrics": seed_metric_rows,
            "neuralcdm_settings": {
                "architecture": (
                    "student and item embeddings; MLP student mastery, item "
                    "KC difficulty, and item KC discrimination; Q-masked "
                    "nonlinear knowledge response; trainable categorical "
                    "difficulty and discrimination label effects"
                ),
                "item_label_source": str(ITEM_PATH.relative_to(ROOT)),
                "difficulty_categories": difficulty_categories,
                "discrimination_categories": discrimination_categories,
                "label_mapping_counts": label_counts,
                "label_effects_initialization": "zero",
                "information_criteria": {
                    "data_split": "train",
                    "likelihood": (
                        "final-model Bernoulli log likelihood, summed over "
                        "training responses"
                    ),
                    "parameter_count": "all trainable model parameters",
                    "observation_count": len(training),
                    "aic_formula": "2k - 2 log_likelihood",
                    "bic_formula": "ln(n)k - 2 log_likelihood",
                },
                "zero_kc_item_behavior": (
                    "Q-masked knowledge contribution is zero; learned "
                    "student/item bias plus global bias still yields a probability"
                ),
                "embedding_dim": EMBEDDING_DIM,
                "hidden_dim": HIDDEN_DIM,
                "epochs": EPOCHS,
                "batch_size": BATCH_SIZE,
                "optimizer": "Adam",
                "learning_rate": LEARNING_RATE,
                "weight_decay": WEIGHT_DECAY,
                "gradient_clip_norm": GRAD_CLIP_NORM,
                "loss": "binary cross entropy with logits",
                "device": str(DEVICE),
                "torch_version": torch.__version__,
                "early_stopping": False,
                "evaluation_used_for_model_selection": False,
                "practice_count_features": False,
            },
            "seeds": list(SEEDS),
            "zero_kc_probability_checks": zero_q_checks,
            "execution_seconds": round(time.perf_counter() - model_started, 3),
            "checks": {
                "split_row_count_and_ids_validated": True,
                "train_evaluation_attempt_ids_disjoint": True,
                "all_evaluation_attempts_predicted_once_per_seed": True,
                "prediction_probabilities_finite_and_in_range": True,
                "zero_kc_evaluation_responses_kept": (
                    len(predictions)
                    == len(SEEDS) * len(evaluation)
                    and all(
                        check["zero_kc_probabilities_finite_and_in_range"]
                        for check in zero_q_checks
                    )
                ),
                "afm_evaluation_ids_and_y_true_match": afm_match["file_found"]
                and afm_match["attempt_ids_match"]
                and afm_match["y_true_match"],
            },
        }
        (result_dir / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False)
            + "\n",
            encoding="utf-8",
        )
        print(
            f"{model_name}: AUC={summary['metrics']['auc']['mean']:.4f}"
            f" ± {summary['metrics']['auc']['std']:.4f}, "
            f"Logloss={summary['metrics']['logloss']['mean']:.4f}"
            f" ± {summary['metrics']['logloss']['std']:.4f}, "
            f"zero-KC eval responses={zero_q_evaluation_attempts}, "
            f"unseen eval items={len(unseen_evaluation_items)}, "
            f"time={summary['execution_seconds']:.2f}s"
        )


if __name__ == "__main__":
    main()
