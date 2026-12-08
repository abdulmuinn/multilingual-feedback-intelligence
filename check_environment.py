#!/usr/bin/env python3
"""
Environment verification for the Multilingual Sentiment Analysis project.

Run:
    python check_environment.py

The script checks imports, reports versions, tests a small scikit-learn
pipeline, checks whether Hugging Face Transformers can load its local
configuration classes, and reports available PyTorch hardware backends.

It does NOT download pretrained models or datasets.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import platform
import sys
import traceback


# Required packages expected from requirements.txt.
REQUIRED = {
    "numpy": "numpy",
    "pandas": "pandas",
    "scipy": "scipy",
    "sklearn": "scikit-learn",
    "joblib": "joblib",
    "torch": "torch",
    "transformers": "transformers",
    "datasets": "datasets",
    "accelerate": "accelerate",
    "evaluate": "evaluate",
    "sentencepiece": "sentencepiece",
    "safetensors": "safetensors",
    "google.protobuf": "protobuf",
    "matplotlib": "matplotlib",
    "seaborn": "seaborn",
    "jupyterlab": "jupyterlab",
    "ipykernel": "ipykernel",
    "tqdm": "tqdm",
    "streamlit": "streamlit",
    "ftfy": "ftfy",
}

# These are optional extensions and are not required for the basic setup.
OPTIONAL = {
    "xgboost": "xgboost",
    "lightgbm": "lightgbm",
    "catboost": "catboost",
}

def package_version(distribution_name: str) -> str:
    try:
        return importlib.metadata.version(distribution_name)
    except importlib.metadata.PackageNotFoundError:
        return "version metadata not found"

def check_import(module_name: str, distribution_name: str, optional: bool = False):
    try:
        importlib.import_module(module_name)
        version = package_version(distribution_name)
        status = "OPTIONAL OK" if optional else "OK"
        print(f"[{status:11}] {distribution_name:16} {version}")
        return True
    except Exception as exc:
        status = "OPTIONAL MISSING/ERROR" if optional else "FAILED"
        print(f"[{status:22}] {distribution_name:16} {type(exc).__name__}: {exc}")
        return False

def main() -> int:
    print("=" * 76)
    print("MULTILINGUAL SENTIMENT ANALYSIS — PYTHON ENVIRONMENT CHECK")
    print("=" * 76)
    print(f"Python      : {sys.version.split()[0]}")
    print(f"Executable  : {sys.executable}")
    print(f"Platform    : {platform.platform()}")
    print(f"Architecture: {platform.machine()}")
    print("-" * 76)

    failed_required = []
    for module, dist in REQUIRED.items():
        if not check_import(module, dist):
            failed_required.append(dist)

    print("-" * 76)
    print("OPTIONAL TRACK A BOOSTING LIBRARIES")
    optional_missing = []
    for module, dist in OPTIONAL.items():
        if not check_import(module, dist, optional=True):
            optional_missing.append(dist)

    print("-" * 76)
    print("FUNCTIONAL CHECKS")

    # Test a tiny Traditional ML pipeline.
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline

        X = [
            "aplikasi sangat bagus",
            "layanan sangat buruk",
            "jaringan cukup baik",
            "aplikasi tidak bisa dibuka",
            "pelayanan memuaskan",
            "koneksi sangat lambat",
        ]
        y = ["Positive", "Negative", "Neutral", "Negative", "Positive", "Negative"]
        model = make_pipeline(
            TfidfVectorizer(ngram_range=(1, 2)),
            LogisticRegression(max_iter=500, random_state=42),
        )
        model.fit(X, y)
        prediction = model.predict(["aplikasi bagus dan mudah digunakan"])[0]
        print(f"[OK] scikit-learn TF-IDF + Logistic Regression test; prediction={prediction}")
    except Exception as exc:
        print(f"[FAILED] scikit-learn functional test: {type(exc).__name__}: {exc}")
        failed_required.append("scikit-learn functional test")

    # Test PyTorch and report accelerator availability.
    try:
        import torch
        print(f"[OK] PyTorch version: {torch.__version__}")
        print(f"     CUDA available : {torch.cuda.is_available()}")
        mps_available = (
            hasattr(torch.backends, "mps")
            and torch.backends.mps.is_available()
        )
        print(f"     Apple MPS      : {mps_available}")
        x = torch.tensor([1.0, 2.0, 3.0])
        print(f"     Tensor test    : {(x * 2).tolist()}")
    except Exception as exc:
        print(f"[FAILED] PyTorch functional test: {type(exc).__name__}: {exc}")
        failed_required.append("PyTorch functional test")

    # Check that Transformer classes can be imported; no model download.
    try:
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        print("[OK] Transformers AutoTokenizer and AutoModelForSequenceClassification import")
    except Exception as exc:
        print(f"[FAILED] Transformers functional import: {type(exc).__name__}: {exc}")
        failed_required.append("Transformers functional import")

    # Test Streamlit import without launching a server.
    try:
        import streamlit
        print(f"[OK] Streamlit import; version={streamlit.__version__}")
    except Exception as exc:
        print(f"[FAILED] Streamlit import: {type(exc).__name__}: {exc}")
        failed_required.append("Streamlit functional import")

    print("-" * 76)
    if failed_required:
        print("RESULT: NOT READY — one or more required packages/checks failed.")
        print("Review the FAILED entries above, then install/reinstall the dependencies.")
        print("Suggested command: python -m pip install -r requirements.txt")
        if optional_missing:
            print("Optional packages not installed:", ", ".join(optional_missing))
        return 1

    print("RESULT: CORE ENVIRONMENT READY.")
    print("The basic imports and smoke tests passed.")
    if optional_missing:
        print("Optional libraries not installed:", ", ".join(optional_missing))
        print("Install them only if needed: python -m pip install -r requirements-optional.txt")
    else:
        print("All optional boosting libraries are available too.")
    print("\nNote: this check does not download pretrained models or validate model fine-tuning.")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
