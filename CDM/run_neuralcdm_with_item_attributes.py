"""Compare existing NeuralCDM predictions with categorical item-label effects."""

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import run_neuralcdm as existing  # noqa: E402


ITEM_PATH = ROOT / "분석 데이터" / "문항.csv"
OUTPUT_ROOT = HERE / "results_with_item_attributes_reused"
UNKNOWN = "unknown"
DISPLAY_NAMES = {
    "baseline": "Baseline",
    "zeroshot": "Zero-shot",
    "fewshot": "Few-shot",
    "cot": "CoT + Few-shot",
}
SPLIT_COLUMNS = [
    "attempt_id",
    "student_id",
    "item_id",
    "test_completed_at",
    "split",
]


class ItemLabelNeuralCDM(existing.NeuralCDM):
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


def attach_labels(attempts, common_items):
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
            or UNKNOWN,
            "discrimination_label": (
                str(row["discrimination_label"]).strip() if row is not None else ""
            )
            or UNKNOWN,
        }

    mapped = attempts.copy()
    before_ids = mapped["attempt_id"].reset_index(drop=True)
    for column in ("difficulty_label", "discrimination_label"):
        lookup = {item: values[column] for item, values in item_labels.items()}
        mapped[column] = mapped["item_id"].map(lookup)
    if len(mapped) != len(attempts) or not mapped["attempt_id"].reset_index(
        drop=True
    ).equals(before_ids):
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
            sum(v["difficulty_label"] == UNKNOWN for v in item_labels.values())
        ),
        "items_with_unknown_discrimination": int(
            sum(v["discrimination_label"] == UNKNOWN for v in item_labels.values())
        ),
        "responses_before_label_mapping": int(len(attempts)),
        "responses_after_label_mapping": int(len(mapped)),
        "responses_with_unknown_difficulty": int(
            mapped["difficulty_label"].eq(UNKNOWN).sum()
        ),
        "responses_with_unknown_discrimination": int(
            mapped["discrimination_label"].eq(UNKNOWN).sum()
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
        difficulty_by_item, dtype=torch.long, device=existing.DEVICE
    )
    discrimination_codes = torch.as_tensor(
        discrimination_by_item, dtype=torch.long, device=existing.DEVICE
    )
    return (
        student_ids,
        item_ids,
        q_values,
        difficulty_codes[item_ids],
        discrimination_codes[item_ids],
        y_values,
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
    existing.set_seed(seed)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    (
        train_students,
        train_items,
        train_q,
        train_difficulty,
        train_discrimination,
        train_y,
    ) = train_tensors
    (
        eval_students,
        eval_items,
        eval_q,
        eval_difficulty,
        eval_discrimination,
        eval_y,
    ) = evaluation_tensors
    model = ItemLabelNeuralCDM(
        student_count=student_count,
        item_count=item_count,
        kc_count=kc_count,
        embedding_dim=existing.EMBEDDING_DIM,
        hidden_dim=existing.HIDDEN_DIM,
        initial_correct_rate=float(train_y.mean().item()),
        difficulty_category_count=len(difficulty_categories),
        discrimination_category_count=len(discrimination_categories),
    ).to(existing.DEVICE)

    with torch.no_grad():
        count = min(16, len(train_y))
        original_logits = model(
            train_students[:count], train_items[:count], train_q[:count],
            train_difficulty[:count], train_discrimination[:count],
        )
        base_logits = super(ItemLabelNeuralCDM, model).forward(
            train_students[:count], train_items[:count], train_q[:count]
        )
        if not torch.equal(original_logits, base_logits):
            raise ValueError("Zero-initialized category effects changed initial logits.")

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=existing.LEARNING_RATE,
        weight_decay=existing.WEIGHT_DECAY,
    )
    first_epoch_loss = None
    final_epoch_loss = None
    model.train()
    for epoch in range(existing.EPOCHS):
        order = torch.randperm(len(train_y), generator=generator)
        weighted_loss = 0.0
        for start in range(0, len(order), existing.BATCH_SIZE):
            batch = order[start : start + existing.BATCH_SIZE].to(existing.DEVICE)
            logits = model(
                train_students[batch],
                train_items[batch],
                train_q[batch],
                train_difficulty[batch],
                train_discrimination[batch],
            )
            loss = F.binary_cross_entropy_with_logits(logits, train_y[batch])
            if not torch.isfinite(loss):
                raise ValueError(f"seed={seed}, epoch={epoch + 1}: non-finite loss.")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), existing.GRAD_CLIP_NORM)
            optimizer.step()
            weighted_loss += float(loss.detach().item()) * len(batch)
        epoch_loss = weighted_loss / len(train_y)
        if epoch == 0:
            first_epoch_loss = epoch_loss
        final_epoch_loss = epoch_loss

    model.eval()
    with torch.no_grad():
        probabilities = torch.sigmoid(
            model(
                eval_students,
                eval_items,
                eval_q,
                eval_difficulty,
                eval_discrimination,
            )
        ).cpu().numpy()
    y_true = eval_y.cpu().numpy().astype(np.int8)
    if (
        len(probabilities) != len(y_true)
        or not np.isfinite(probabilities).all()
        or ((probabilities < 0) | (probabilities > 1)).any()
    ):
        raise ValueError(f"seed={seed}: invalid evaluation probabilities.")

    metrics = {
        "seed": seed,
        "auc": float(existing.roc_auc_score(y_true, probabilities)),
        "rmse": float(np.sqrt(np.mean((y_true - probabilities) ** 2))),
        "logloss": float(
            existing.log_loss(y_true, probabilities, labels=[0, 1])
        ),
        "first_epoch_train_loss": first_epoch_loss,
        "final_epoch_train_loss": final_epoch_loss,
        "initial_logits_match_without_effects": True,
        "execution_seconds": round(time.perf_counter() - started, 3),
    }
    effects = {
        "difficulty": {
            category: float(model.difficulty_effects[i].detach().item())
            for i, category in enumerate(difficulty_categories)
        },
        "discrimination": {
            category: float(model.discrimination_effects[i].detach().item())
            for i, category in enumerate(discrimination_categories)
        },
    }
    return probabilities, metrics, effects


def read_existing_results(model_name, split, evaluation):
    result_dir = HERE / model_name
    saved_split = pd.read_csv(
        result_dir / "attempt_split.csv",
        usecols=SPLIT_COLUMNS,
        dtype="string",
        keep_default_na=False,
    ).sort_values("attempt_id").reset_index(drop=True)
    expected_split = split[SPLIT_COLUMNS].astype("string").sort_values(
        "attempt_id"
    ).reset_index(drop=True)
    if not saved_split.equals(expected_split):
        raise ValueError(f"{model_name}: saved attempt split differs.")

    predictions = pd.read_csv(
        result_dir / "evaluation_predictions.csv",
        dtype={"attempt_id": "string", "student_id": "string", "item_id": "string"},
    )
    seed_metrics = pd.read_csv(result_dir / "seed_metrics.csv")
    by_seed = {}
    old_metrics = {}
    for seed in existing.SEEDS:
        frame = predictions.loc[predictions["seed"].astype(int).eq(seed)].copy()
        if frame["attempt_id"].duplicated().any():
            raise ValueError(f"{model_name} seed={seed}: duplicate attempt_id.")
        frame = frame.set_index("attempt_id").reindex(
            evaluation["attempt_id"].astype("string")
        )
        if frame["p_correct"].isna().any():
            raise ValueError(f"{model_name} seed={seed}: incomplete predictions.")
        for column, expected in (
            ("student_id", evaluation["student_id"].astype("string")),
            ("item_id", evaluation["item_id"].astype("string")),
        ):
            if not frame[column].astype("string").reset_index(drop=True).equals(
                expected.reset_index(drop=True)
            ):
                raise ValueError(f"{model_name} seed={seed}: {column} differs.")
        actual_y = pd.to_numeric(frame["y_true"], errors="raise").to_numpy(
            dtype=np.int8
        )
        expected_y = evaluation["y"].to_numpy(dtype=np.int8)
        if not np.array_equal(actual_y, expected_y):
            raise ValueError(f"{model_name} seed={seed}: y_true differs.")
        by_seed[seed] = frame
        row = seed_metrics.loc[seed_metrics["seed"].astype(int).eq(seed)]
        if len(row) != 1:
            raise ValueError(f"{model_name}: saved seed metrics are incomplete.")
        p_old = pd.to_numeric(frame["p_correct"], errors="raise").to_numpy(float)
        old_metrics[seed] = {
            "auc": float(row.iloc[0]["auc"]),
            "rmse": float(np.sqrt(np.mean((expected_y - p_old) ** 2))),
            "logloss": float(row.iloc[0]["logloss"]),
        }
    return by_seed, old_metrics


def mean_std(values):
    return float(np.mean(values)), float(np.std(values, ddof=1))


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if OUTPUT_ROOT.exists() and any(OUTPUT_ROOT.iterdir()):
        raise FileExistsError(f"Preserving non-empty output: {OUTPUT_ROOT}")
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    summaries = []
    seed_rows = []
    model_summaries = {}
    split_path = ROOT / "AFM" / "results" / "baseline" / "attempt_split.csv"

    for model_name in existing.MODEL_NAMES:
        print(f"{model_name}: loading fixed data and split", flush=True)
        attempts, q, common_items, kc_columns = existing.load_inputs(model_name)
        split = existing.load_frozen_split(attempts, split_path)
        split, item_labels, label_counts = attach_labels(split, common_items)
        training = split.loc[split["split"].eq("train")].copy()
        evaluation = split.loc[split["split"].eq("test")].copy()
        for frame in (training, evaluation):
            frame.sort_values(
                ["student_id", "_time", "attempt_id"],
                kind="mergesort",
                inplace=True,
            )
            frame.reset_index(drop=True, inplace=True)

        counts = {
            "common_items": len(common_items),
            "valid_attempts": len(attempts),
            "train_attempts": len(training),
            "test_attempts": len(evaluation),
            "test_students": int(evaluation["student_id"].nunique()),
        }
        if counts != existing.EXPECTED:
            raise ValueError(f"{model_name}: unexpected counts: {counts}")
        if len(evaluation) != 768 or int(evaluation["y"].sum()) != 430:
            raise ValueError(f"{model_name}: evaluation responses differ.")
        if len(training) != 2926 or evaluation["student_id"].nunique() != 194:
            raise ValueError(f"{model_name}: fixed split differs.")
        label_counts.update(
            {
                f"{partition}_responses_with_unknown_{label}": int(
                    frame[f"{label}_label"].eq(UNKNOWN).sum()
                )
                for partition, frame in (("train", training), ("evaluation", evaluation))
                for label in ("difficulty", "discrimination")
            }
        )

        old_predictions, old_metrics = read_existing_results(
            model_name, split, evaluation
        )
        (
            student_count,
            item_count,
            _,
            train_base,
            eval_base,
            student_index,
            item_index,
        ) = existing.prepare_tensor_inputs(attempts, training, evaluation, q)
        items = sorted(q.index.astype(str))
        if len(item_index) != len(items) or item_count != len(items):
            raise ValueError(f"{model_name}: item encoding differs.")
        difficulty_categories, difficulty_by_item = categorical_codes(
            items, item_labels, "difficulty_label"
        )
        discrimination_categories, discrimination_by_item = categorical_codes(
            items, item_labels, "discrimination_label"
        )
        train_tensors = add_label_tensors(
            train_base, difficulty_by_item, discrimination_by_item
        )
        eval_tensors = add_label_tensors(
            eval_base, difficulty_by_item, discrimination_by_item
        )

        model_dir = OUTPUT_ROOT / model_name
        model_dir.mkdir()
        split[SPLIT_COLUMNS].to_csv(
            model_dir / "attempt_split.csv", index=False, encoding="utf-8-sig"
        )
        prediction_frames = []
        metric_rows = []
        effects_by_seed = {}
        for seed in existing.SEEDS:
            print(f"{model_name}: fitting seed {seed}", flush=True)
            probabilities, metrics, effects = train_one_seed(
                seed=seed,
                student_count=student_count,
                item_count=item_count,
                kc_count=len(kc_columns),
                difficulty_categories=difficulty_categories,
                discrimination_categories=discrimination_categories,
                train_tensors=train_tensors,
                evaluation_tensors=eval_tensors,
            )
            metric_rows.append(metrics)
            effects_by_seed[str(seed)] = effects
            old = old_predictions[seed]
            frame = evaluation[
                ["attempt_id", "student_id", "item_id", "y"]
            ].copy().rename(columns={"y": "y_true"})
            frame["p_correct"] = probabilities
            frame["p_correct_existing"] = pd.to_numeric(
                old["p_correct"], errors="raise"
            ).to_numpy(float)
            frame["delta_p_correct"] = (
                frame["p_correct"] - frame["p_correct_existing"]
            )
            frame["q_matrix"] = model_name
            frame["seed"] = seed
            frame["difficulty_label"] = evaluation["difficulty_label"].to_numpy()
            frame["discrimination_label"] = evaluation[
                "discrimination_label"
            ].to_numpy()
            prediction_frames.append(frame)
            for metric in ("auc", "rmse", "logloss"):
                seed_rows.append(
                    {
                        "q_matrix": model_name,
                        "seed": seed,
                        "metric": metric,
                        "existing": old_metrics[seed][metric],
                        "with_labels": metrics[metric],
                        "delta": metrics[metric] - old_metrics[seed][metric],
                    }
                )

        seed_frame = pd.DataFrame(metric_rows)
        prediction_frame = pd.concat(prediction_frames, ignore_index=True)
        if prediction_frame.duplicated(["seed", "attempt_id"]).any():
            raise ValueError(f"{model_name}: duplicate prediction rows.")
        if len(prediction_frame) != len(existing.SEEDS) * len(evaluation):
            raise ValueError(f"{model_name}: prediction count differs.")
        if (
            not np.isfinite(prediction_frame["p_correct"]).all()
            or not prediction_frame["p_correct"].between(0, 1).all()
        ):
            raise ValueError(f"{model_name}: invalid probabilities.")

        seed_frame.to_csv(
            model_dir / "seed_metrics.csv", index=False, encoding="utf-8-sig"
        )
        prediction_frame[
            [
                "attempt_id", "student_id", "item_id", "y_true", "p_correct",
                "q_matrix", "seed", "difficulty_label", "discrimination_label",
                "p_correct_existing", "delta_p_correct",
            ]
        ].to_csv(
            model_dir / "evaluation_predictions.csv",
            index=False,
            encoding="utf-8-sig",
        )

        summary = {
            "q_matrix": model_name,
            "counts": {**counts, **label_counts},
            "difficulty_categories": difficulty_categories,
            "discrimination_categories": discrimination_categories,
            "existing_metrics": {},
            "with_labels_metrics": {},
            "label_effects_by_seed": effects_by_seed,
            "split_path": str(split_path.relative_to(ROOT)),
            "item_label_source": str(ITEM_PATH.relative_to(ROOT)),
            "label_provenance_note": (
                "Labels were read directly from 문항.csv and not recalculated. "
                "The data description does not specify whether the source "
                "difficulty/discrimination labels were derived using evaluation "
                "responses."
            ),
            "aic_bic": "미산출",
            "checks": {
                "fixed_split_counts_match": True,
                "attempt_count_unchanged_by_label_mapping": (
                    label_counts["responses_before_label_mapping"]
                    == label_counts["responses_after_label_mapping"]
                ),
                "existing_and_new_attempt_ids_and_y_true_match": True,
                "label_effects_zero_initialized": True,
                "evaluation_outcomes_not_used_for_training_or_label_recalculation": True,
            },
            "settings": {
                "seeds": list(existing.SEEDS),
                "epochs": existing.EPOCHS,
                "embedding_dim": existing.EMBEDDING_DIM,
                "hidden_dim": existing.HIDDEN_DIM,
                "batch_size": existing.BATCH_SIZE,
                "learning_rate": existing.LEARNING_RATE,
                "weight_decay": existing.WEIGHT_DECAY,
                "gradient_clip_norm": existing.GRAD_CLIP_NORM,
                "early_stopping": False,
            },
        }
        for metric in ("auc", "rmse", "logloss"):
            old_mean, old_std = mean_std(
                [old_metrics[s][metric] for s in existing.SEEDS]
            )
            new_mean, new_std = mean_std(seed_frame[metric].to_numpy(float))
            summary["existing_metrics"][metric] = {
                "mean": old_mean, "std": old_std
            }
            summary["with_labels_metrics"][metric] = {
                "mean": new_mean, "std": new_std
            }
            summary.setdefault("mean_deltas", {})[metric] = new_mean - old_mean

        (model_dir / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        model_summaries[model_name] = summary
        comparison_row = {"q_matrix": model_name}
        for metric in ("auc", "rmse", "logloss"):
            old_stats = summary["existing_metrics"][metric]
            new_stats = summary["with_labels_metrics"][metric]
            comparison_row.update(
                {
                    f"existing_{metric}_mean": old_stats["mean"],
                    f"existing_{metric}_std": old_stats["std"],
                    f"with_labels_{metric}_mean": new_stats["mean"],
                    f"with_labels_{metric}_std": new_stats["std"],
                    f"delta_{metric}_mean": summary["mean_deltas"][metric],
                }
            )
        comparison_row["aic_bic"] = "미산출"
        summaries.append(comparison_row)
        print(
            f"{model_name}: AUC {summary['existing_metrics']['auc']['mean']:.4f}"
            f" -> {summary['with_labels_metrics']['auc']['mean']:.4f}; complete",
            flush=True,
        )

    comparison = pd.DataFrame(summaries)
    comparison.to_csv(
        OUTPUT_ROOT / "comparison_summary.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(seed_rows).to_csv(
        OUTPUT_ROOT / "seed_comparison.csv", index=False, encoding="utf-8-sig"
    )
    (OUTPUT_ROOT / "run_summary.json").write_text(
        json.dumps(
            {
                "q_matrices": list(existing.MODEL_NAMES),
                "seeds": list(existing.SEEDS),
                "comparison": summaries,
                "models": model_summaries,
                "label_source": str(ITEM_PATH.relative_to(ROOT)),
                "aic_bic": "미산출",
            },
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
