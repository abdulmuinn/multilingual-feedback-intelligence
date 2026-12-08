"""Check the selected project environment without downloading data or models."""
from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import platform
import sys

CORE = {
    "numpy": "numpy",
    "pandas": "pandas",
    "scipy": "scipy",
    "sklearn": "scikit-learn",
    "joblib": "joblib",
    "fastapi": "fastapi",
    "uvicorn": "uvicorn",
    "pydantic": "pydantic",
    "streamlit": "streamlit",
    "plotly": "plotly",
    "requests": "requests",
    "pytest": "pytest",
    "httpx": "httpx",
}
EDA = {
    "matplotlib": "matplotlib",
    "seaborn": "seaborn",
    "jupyterlab": "jupyterlab",
    "ipykernel": "ipykernel",
}
TRANSFORMER = {
    "torch": "torch",
    "transformers": "transformers",
    "datasets": "datasets",
    "accelerate": "accelerate",
    "evaluate": "evaluate",
    "sentencepiece": "sentencepiece",
    "safetensors": "safetensors",
    "google.protobuf": "protobuf",
    "tqdm": "tqdm",
    "ftfy": "ftfy",
}
BOOSTING = {
    "xgboost": "xgboost",
    "lightgbm": "lightgbm",
    "catboost": "catboost",
}
PROFILE_REQUIREMENTS = {
    "core": ("requirements.txt",),
    "eda": ("requirements-eda.txt",),
    "transformer": ("requirements-transformers.txt",),
    "boosting": ("requirements-optional.txt",),
    "all": ("requirements-transformers.txt", "requirements-optional.txt"),
}


def selected_packages(profile: str) -> dict[str, str]:
    packages = dict(CORE)
    if profile != "core":
        packages.update(EDA)
    if profile in ("transformer", "all"):
        packages.update(TRANSFORMER)
    if profile in ("boosting", "all"):
        packages.update(BOOSTING)
    return packages


def package_version(distribution_name: str) -> str:
    try:
        return importlib.metadata.version(distribution_name)
    except importlib.metadata.PackageNotFoundError:
        return "version metadata not found"

def check_import(module_name: str, distribution_name: str):
    try:
        importlib.import_module(module_name)
        version = package_version(distribution_name)
        status = "OK"
        print(f"[{status:11}] {distribution_name:16} {version}")
        return True
    except Exception as exc:
        status = "FAILED"
        print(f"[{status:22}] {distribution_name:16} {type(exc).__name__}: {exc}")
        return False


def check_core_functions() -> list[str]:
    failed_required = []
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
        y = ["positive", "negative", "neutral", "negative", "positive", "negative"]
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
    return failed_required


def check_transformer_functions() -> list[str]:
    failed_required = []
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
    return failed_required


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=PROFILE_REQUIREMENTS, default="core",
                        help="core (default), eda, transformer, boosting, or all")
    args = parser.parse_args(argv)
    profile = args.profile
    print("=" * 76)
    print("MULTILINGUAL SENTIMENT ANALYSIS — PYTHON ENVIRONMENT CHECK")
    print(f"Profile     : {profile}")
    print(f"Python      : {sys.version.split()[0]}")
    print(f"Executable  : {sys.executable}")
    print(f"Platform    : {platform.platform()}")
    print(f"Architecture: {platform.machine()}")
    print("-" * 76)

    failed = [dist for module, dist in selected_packages(profile).items()
              if not check_import(module, dist)]
    print("-" * 76)
    print("FUNCTIONAL CHECKS")
    failed.extend(check_core_functions())
    if profile in ("transformer", "all"):
        failed.extend(check_transformer_functions())
    else:
        print("[SKIPPED] PyTorch and Transformers (not selected)")
    if profile not in ("boosting", "all"):
        print("[SKIPPED] Boosting libraries (not selected)")
    else:
        print("Boosting imports checked; run Preflight_Boosting_Libraries.ipynb for functional tests.")

    if failed:
        print(f"RESULT: NOT READY — {profile} profile")
        print("Failed checks:", ", ".join(failed))
        for requirements in PROFILE_REQUIREMENTS[profile]:
            print(f"Suggested command: python -m pip install -r {requirements}")
        if profile in ("transformer", "all"):
            print("For GPU support, install PyTorch for your OS and CUDA first: https://pytorch.org/get-started/locally/")
        return 1
    print(f"RESULT: {profile.upper()} ENVIRONMENT READY.")
    print("Import checks and selected smoke tests passed; no NusaX/model fine-tuning evaluated.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
