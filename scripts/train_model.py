"""Train, evaluate, and export the Agent 2 risk classification model.

Follows docs/DOKUMENTASI.md section 7. Run from the project root: python -m scripts.train_model
1. Load data/Maternal Health Risk Data Set.csv
2. Deduplicate exact rows and resolve conflicting labels conservatively
   (highest risk wins: high risk > mid risk > low risk)
3. Filter rows using Agent 1's OPERATING_RANGES (and SystolicBP > DiastolicBP)
4. Stratified 80/20 train/test split (random_state=42)
5. Compare Logistic Regression, Random Forest, and SVM via 5-fold StratifiedKFold
6. Select the model with the best CV recall on `high risk`
7. Save the winning sklearn Pipeline to models/model.pkl and evaluation to models/metrics.json
"""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.config import MODEL_PATH, PROJECT_ROOT
from src.nodes import OPERATING_RANGES
from src.state import FEATURES

DATASET_PATH = PROJECT_ROOT / "data" / "Maternal Health Risk Data Set.csv"
METRICS_PATH = MODEL_PATH.parent / "metrics.json"
TARGET_COL = "RiskLevel"
RISK_PRIORITY = {"low risk": 0, "mid risk": 1, "high risk": 2}
LABEL_ORDER = ["low risk", "mid risk", "high risk"]
RANDOM_STATE = 42


def load_and_clean_dataset(path: Path = DATASET_PATH) -> tuple[pd.DataFrame, dict]:
    """Load CSV, deduplicate, resolve label conflicts, and filter by Agent 1 ranges."""
    df = pd.read_csv(path, encoding="utf-8-sig")
    feature_cols = list(FEATURES)

    raw_rows = len(df)
    df_dedup = df.drop_duplicates().reset_index(drop=True)
    exact_duplicates_removed = raw_rows - len(df_dedup)

    # Identify feature combinations with conflicting RiskLevel labels
    label_counts = df_dedup.groupby(feature_cols)[TARGET_COL].nunique()
    conflicting_combos = int((label_counts > 1).sum())

    # Conservative clinical policy: retain highest risk label for identical vitals
    df_resolved = df_dedup.copy()
    df_resolved["_risk_rank"] = df_resolved[TARGET_COL].map(RISK_PRIORITY)
    df_resolved = (
        df_resolved.sort_values("_risk_rank", ascending=False)
        .drop_duplicates(subset=feature_cols, keep="first")
        .drop(columns=["_risk_rank"])
        .reset_index(drop=True)
    )
    rows_removed_by_conflict_resolution = len(df_dedup) - len(df_resolved)

    # Filter using Agent 1 OPERATING_RANGES and clinical consistency (SystolicBP > DiastolicBP)
    valid_mask = pd.Series(True, index=df_resolved.index)
    for col in feature_cols:
        low, high = OPERATING_RANGES[col]
        valid_mask &= df_resolved[col].notna() & np.isfinite(df_resolved[col])
        valid_mask &= (df_resolved[col] > 0) & (df_resolved[col] >= low) & (df_resolved[col] <= high)
    valid_mask &= df_resolved["SystolicBP"] > df_resolved["DiastolicBP"]

    df_clean = df_resolved.loc[valid_mask, [*feature_cols, TARGET_COL]].reset_index(drop=True)
    rows_removed_by_agent1_ranges = int((~valid_mask).sum())

    summary = {
        "dataset_path": str(path.relative_to(PROJECT_ROOT)),
        "raw_rows": raw_rows,
        "exact_duplicates_removed": exact_duplicates_removed,
        "rows_after_exact_dedup": len(df_dedup),
        "conflicting_feature_combinations": conflicting_combos,
        "conflict_policy": "highest_risk_wins (high risk > mid risk > low risk)",
        "rows_removed_by_conflict_resolution": rows_removed_by_conflict_resolution,
        "rows_removed_by_agent1_ranges": rows_removed_by_agent1_ranges,
        "final_rows": len(df_clean),
        "class_distribution": {
            label: int((df_clean[TARGET_COL] == label).sum()) for label in LABEL_ORDER
        },
    }
    return df_clean, summary


def build_candidate_pipelines() -> dict[str, Pipeline]:
    """Return candidate scikit-learn Pipelines (StandardScaler + classifier)."""
    return {
        "LogisticRegression": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    LogisticRegression(
                        class_weight="balanced",
                        max_iter=1000,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "RandomForest": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=200,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "SVM": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    SVC(
                        probability=True,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
    }


def evaluate_confidence_thresholds(
    y_true: pd.Series,
    y_pred: np.ndarray,
    confidences: np.ndarray,
    thresholds: tuple[float, ...] = (0.45, 0.50, 0.55, 0.60, 0.65, 0.70),
) -> list[dict]:
    """Analyze prediction quality and review rate across candidate confidence thresholds."""
    y_true_arr = np.asarray(y_true)
    is_correct = y_pred == y_true_arr
    total = len(y_true_arr)
    total_errors = int((~is_correct).sum())

    rows = []
    for thr in thresholds:
        confident_mask = confidences >= thr
        review_mask = ~confident_mask
        confident_count = int(confident_mask.sum())
        errors_caught = int((review_mask & (~is_correct)).sum())

        confident_acc = (
            float(accuracy_score(y_true_arr[confident_mask], y_pred[confident_mask]))
            if confident_count > 0
            else None
        )
        # Among actual high-risk samples, how many are predicted high-risk OR sent to manual review?
        actual_high = y_true_arr == "high risk"
        safe_high = actual_high & ((y_pred == "high risk") | review_mask)
        high_risk_safety_rate = (
            float(safe_high.sum() / actual_high.sum()) if actual_high.sum() > 0 else None
        )

        rows.append(
            {
                "threshold": thr,
                "auto_routed_count": confident_count,
                "auto_routed_rate": round(confident_count / total, 4),
                "review_count": int(review_mask.sum()),
                "review_rate": round(float(review_mask.sum()) / total, 4),
                "confident_accuracy": round(confident_acc, 4) if confident_acc is not None else None,
                "errors_caught_by_review": errors_caught,
                "error_capture_rate": (
                    round(errors_caught / total_errors, 4) if total_errors > 0 else 1.0
                ),
                "high_risk_safe_routing_rate": (
                    round(high_risk_safety_rate, 4) if high_risk_safety_rate is not None else None
                ),
            }
        )
    return rows


def train_and_save() -> dict:
    df_clean, data_summary = load_and_clean_dataset()
    X = df_clean[list(FEATURES)]
    y = df_clean[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=RANDOM_STATE,
    )
    data_summary["train_size"] = len(X_train)
    data_summary["test_size"] = len(X_test)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scoring = {
        "accuracy": "accuracy",
        "macro_f1": "f1_macro",
        "high_risk_recall": make_scorer(
            recall_score, labels=["high risk"], average="macro", zero_division=0
        ),
        "high_risk_precision": make_scorer(
            precision_score, labels=["high risk"], average="macro", zero_division=0
        ),
    }

    candidates = build_candidate_pipelines()
    cv_results: dict[str, dict] = {}
    for name, pipeline in candidates.items():
        scores = cross_validate(pipeline, X_train, y_train, cv=cv, scoring=scoring)
        cv_results[name] = {
            "accuracy_mean": round(float(scores["test_accuracy"].mean()), 4),
            "accuracy_std": round(float(scores["test_accuracy"].std()), 4),
            "macro_f1_mean": round(float(scores["test_macro_f1"].mean()), 4),
            "macro_f1_std": round(float(scores["test_macro_f1"].std()), 4),
            "high_risk_recall_mean": round(float(scores["test_high_risk_recall"].mean()), 4),
            "high_risk_recall_std": round(float(scores["test_high_risk_recall"].std()), 4),
            "high_risk_precision_mean": round(float(scores["test_high_risk_precision"].mean()), 4),
            "high_risk_precision_std": round(float(scores["test_high_risk_precision"].std()), 4),
        }

    # Primary selection metric: CV recall on `high risk` (tie-breakers: macro F1, accuracy)
    best_name = max(
        cv_results,
        key=lambda name: (
            cv_results[name]["high_risk_recall_mean"],
            cv_results[name]["macro_f1_mean"],
            cv_results[name]["accuracy_mean"],
        ),
    )
    best_pipeline = candidates[best_name]
    best_pipeline.fit(X_train, y_train)

    y_pred = best_pipeline.predict(X_test)
    proba = best_pipeline.predict_proba(X_test)
    confidences = proba.max(axis=1)

    report_dict = classification_report(
        y_test,
        y_pred,
        labels=LABEL_ORDER,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_test, y_pred, labels=LABEL_ORDER)
    confidence_analysis = evaluate_confidence_thresholds(y_test, y_pred, confidences)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, MODEL_PATH)

    metrics = {
        "model_name": best_name,
        "trained_at": date.today().isoformat(),
        "features": list(FEATURES),
        "classes": [str(c) for c in best_pipeline.classes_],
        "selection_criterion": "highest_cv_high_risk_recall (tie-breaker: macro_f1, accuracy)",
        "data_summary": data_summary,
        "cv_comparison": cv_results,
        "test_evaluation": {
            "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "macro_f1": round(float(f1_score(y_test, y_pred, average="macro", zero_division=0)), 4),
            "high_risk_recall": round(float(report_dict["high risk"]["recall"]), 4),
            "high_risk_precision": round(float(report_dict["high risk"]["precision"]), 4),
            "high_risk_f1": round(float(report_dict["high risk"]["f1-score"]), 4),
            "classification_report": report_dict,
            "confusion_matrix": {
                "labels": LABEL_ORDER,
                "matrix": cm.tolist(),
            },
        },
        "confidence_analysis": confidence_analysis,
    }
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print("=== Data Summary ===")
    print(json.dumps(data_summary, indent=2))
    print("\n=== 5-Fold Stratified CV Comparison (Train Set) ===")
    for name, res in cv_results.items():
        marker = " <-- SELECTED" if name == best_name else ""
        print(
            f"  {name:20s} | high_risk_recall={res['high_risk_recall_mean']:.4f} "
            f"(±{res['high_risk_recall_std']:.4f}) | macro_f1={res['macro_f1_mean']:.4f} "
            f"| acc={res['accuracy_mean']:.4f}{marker}"
        )
    print(f"\n=== Held-out Test Set Evaluation ({best_name}) ===")
    print(
        f"  Accuracy={metrics['test_evaluation']['accuracy']:.4f} | "
        f"Macro F1={metrics['test_evaluation']['macro_f1']:.4f} | "
        f"High Risk Recall={metrics['test_evaluation']['high_risk_recall']:.4f}"
    )
    print("  Confusion Matrix (rows=true, cols=pred) [low, mid, high]:")
    for label, row in zip(LABEL_ORDER, cm.tolist()):
        print(f"    {label:10s}: {row}")
    print("\n=== Confidence Threshold Analysis (Test Set) ===")
    for row in confidence_analysis:
        print(
            f"  thr={row['threshold']:.2f} | auto={row['auto_routed_rate']*100:5.1f}% "
            f"| review={row['review_rate']*100:5.1f}% | conf_acc={row['confident_accuracy']} "
            f"| err_caught={row['error_capture_rate']*100:5.1f}% "
            f"| high_safe={row['high_risk_safe_routing_rate']*100:5.1f}%"
        )
    print(f"\nSaved model to {MODEL_PATH}")
    print(f"Saved metrics to {METRICS_PATH}")
    return metrics


if __name__ == "__main__":
    train_and_save()
