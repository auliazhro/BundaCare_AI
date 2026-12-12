"""Agent 2 - risk classifier (AI service).

Loads the trained scikit-learn Pipeline from models/model.pkl (cached once)
and predicts pregnancy risk_level + class probabilities from validated vitals.
See docs/DOKUMENTASI.md section 6.2 for the contract.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import cast

import joblib
import pandas as pd

import src.config as config
from src.state import FEATURES, MaternalState, RiskLevel


@lru_cache(maxsize=4)
def _load_model_artifact(model_path: str):
    """Load and cache the trained scikit-learn Pipeline from disk."""
    path = Path(model_path)
    if not path.is_file():
        return None
    try:
        return joblib.load(path)
    except Exception:
        return None


@lru_cache(maxsize=4)
def _load_model_metadata(model_path: str) -> dict[str, str]:
    """Read model_name and trained_at from sibling metrics.json if available."""
    metrics_path = Path(model_path).with_name("metrics.json")
    if metrics_path.is_file():
        try:
            data = json.loads(metrics_path.read_text(encoding="utf-8"))
            return {
                "name": str(data.get("model_name", "unknown")),
                "trained_at": str(data.get("trained_at", "unknown")),
                "mode": "model",
            }
        except Exception:
            pass
    return {"name": "unknown", "trained_at": "unknown", "mode": "model"}


def clear_model_cache() -> None:
    """Clear cached model and metadata (useful for testing or hot-reloading)."""
    _load_model_artifact.cache_clear()
    _load_model_metadata.cache_clear()


def _unavailable_response(reason: str = "Model klasifikasi tidak tersedia") -> dict:
    return {
        "risk_level": None,
        "probabilities": {},
        "confidence": 0.0,
        "model_info": {"name": "unavailable", "mode": "unavailable"},
        "needs_review": True,
        "review_reason": reason,
        "trace": ["classifier"],
    }


def classify_risk(state: MaternalState) -> dict:
    """Predict maternal risk level and probabilities from Agent 1's validated vitals."""
    model_path_str = str(config.MODEL_PATH)
    model = _load_model_artifact(model_path_str)
    if model is None:
        return _unavailable_response("Model klasifikasi tidak tersedia")

    vitals = state.get("vitals")
    if not isinstance(vitals, dict) or any(feature not in vitals for feature in FEATURES):
        return _unavailable_response("Data tanda vital tidak tersedia untuk klasifikasi")

    try:
        row = {feature: float(vitals[feature]) for feature in FEATURES}
        features_df = pd.DataFrame([row], columns=list(FEATURES))
        raw_probs = model.predict_proba(features_df)[0]
        classes = [str(label) for label in model.classes_]
        probabilities = {label: float(prob) for label, prob in zip(classes, raw_probs)}
        best_label = max(probabilities, key=probabilities.__getitem__)
        confidence = float(probabilities[best_label])
    except Exception:
        return _unavailable_response("Model klasifikasi gagal memproses data")

    metadata = dict(_load_model_metadata(model_path_str))
    if metadata["name"] == "unknown":
        estimator = getattr(model, "steps", [("", model)])[-1][1]
        metadata["name"] = type(estimator).__name__

    return {
        "risk_level": cast(RiskLevel, best_label),
        "probabilities": probabilities,
        "confidence": confidence,
        "model_info": metadata,
        "needs_review": False,
        "trace": ["classifier"],
    }
