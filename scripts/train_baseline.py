
from pathlib import Path
import time
import json

import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix
)

# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_DIR / "data"
OUTPUT_DIR = PROJECT_DIR / "results" / "baseline"

LANGUAGES = ["ind", "eng", "jav"]

RANDOM_STATE = 42
MAX_ITER = 2000

CLASS_LABELS = ["negative", "neutral", "positive"]

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# LOAD DATA
# ============================================================

def load_dataset(lang, split):
    path = DATA_DIR / lang / f"{split}.csv"

    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_csv(path)

    return df["text"].astype(str), df["label"].astype(str)


# ============================================================
# MODEL CONFIGURATIONS
# ============================================================

def build_word_model():
    return Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                analyzer="word",
                ngram_range=(1, 2),
                min_df=1,
                sublinear_tf=True
            )
        ),
        (
            "classifier",
            LogisticRegression(
                max_iter=MAX_ITER,
                random_state=RANDOM_STATE
            )
        )
    ])


def build_char_model():
    return Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                analyzer="char",
                ngram_range=(3, 5),
                min_df=1,
                sublinear_tf=True
            )
        ),
        (
            "classifier",
            LogisticRegression(
                max_iter=MAX_ITER,
                random_state=RANDOM_STATE
            )
        )
    ])


def build_combined_model():
    features = FeatureUnion([
        (
            "word",
            TfidfVectorizer(
                analyzer="word",
                ngram_range=(1, 2),
                min_df=1,
                sublinear_tf=True
            )
        ),
        (
            "char",
            TfidfVectorizer(
                analyzer="char",
                ngram_range=(3, 5),
                min_df=1,
                sublinear_tf=True
            )
        )
    ])

    return Pipeline([
        ("features", features),
        (
            "classifier",
            LogisticRegression(
                max_iter=MAX_ITER,
                random_state=RANDOM_STATE
            )
        )
    ])


MODELS = {
    "word_tfidf": build_word_model,
    "char_tfidf": build_char_model,
    "combined_tfidf": build_combined_model
}


# ============================================================
# EVALUATION
# ============================================================

def evaluate_model(model, X, y, split_name, lang, model_name):

    predictions = model.predict(X)

    accuracy = accuracy_score(y, predictions)

    precision, recall, f1, _ = (
        precision_recall_fscore_support(
            y,
            predictions,
            labels=CLASS_LABELS,
            average="macro",
            zero_division=0
        )
    )

    report = classification_report(
        y,
        predictions,
        labels=CLASS_LABELS,
        output_dict=True,
        zero_division=0
    )

    matrix = confusion_matrix(
        y,
        predictions,
        labels=CLASS_LABELS
    )

    result = {
        "language": lang,
        "model": model_name,
        "split": split_name,
        "accuracy": accuracy,
        "macro_precision": precision,
        "macro_recall": recall,
        "macro_f1": f1
    }

    # Save confusion matrix
    matrix_df = pd.DataFrame(
        matrix,
        index=CLASS_LABELS,
        columns=CLASS_LABELS
    )

    matrix_path = (
        OUTPUT_DIR /
        f"confusion_{lang}_{model_name}_{split_name}.csv"
    )

    matrix_df.to_csv(matrix_path)

    # Save per-class metrics
    report_path = (
        OUTPUT_DIR /
        f"report_{lang}_{model_name}_{split_name}.json"
    )

    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4)

    return result


# ============================================================
# MAIN EXPERIMENT
# ============================================================

def main():

    all_results = []

    for lang in LANGUAGES:

        print("\n" + "=" * 70)
        print(f"LANGUAGE: {lang.upper()}")
        print("=" * 70)

        X_train, y_train = load_dataset(lang, "train")
        X_val, y_val = load_dataset(lang, "validation")
        X_test, y_test = load_dataset(lang, "test")

        print(
            f"Train: {len(X_train)}, "
            f"Validation: {len(X_val)}, "
            f"Test: {len(X_test)}"
        )

        for model_name, model_builder in MODELS.items():

            print("\n" + "-" * 60)
            print(f"MODEL: {model_name}")
            print("-" * 60)

            model = model_builder()

            start_time = time.perf_counter()

            # Fit only on training data
            model.fit(X_train, y_train)

            training_time = time.perf_counter() - start_time

            print(f"Training time: {training_time:.2f} seconds")

            # Validation evaluation
            val_result = evaluate_model(
                model,
                X_val,
                y_val,
                "validation",
                lang,
                model_name
            )

            val_result["training_time_seconds"] = training_time

            print(
                f"Validation Accuracy: "
                f"{val_result['accuracy']:.4f}"
            )

            print(
                f"Validation Macro-F1: "
                f"{val_result['macro_f1']:.4f}"
            )

            all_results.append(val_result)

            # Test evaluation
            # These are baseline diagnostic results.
            # Do not use test results for model selection.
            test_result = evaluate_model(
                model,
                X_test,
                y_test,
                "test",
                lang,
                model_name
            )

            test_result["training_time_seconds"] = training_time

            print(
                f"Test Accuracy: "
                f"{test_result['accuracy']:.4f}"
            )

            print(
                f"Test Macro-F1: "
                f"{test_result['macro_f1']:.4f}"
            )

            all_results.append(test_result)

            # Save fitted model
            import joblib

            model_path = (
                OUTPUT_DIR /
                f"model_{lang}_{model_name}.joblib"
            )

            joblib.dump(model, model_path)

    # Save all results
    results_df = pd.DataFrame(all_results)

    results_path = OUTPUT_DIR / "baseline_results.csv"

    results_df.to_csv(results_path, index=False)

    # Validation ranking only
    validation_ranking = (
        results_df[
            results_df["split"] == "validation"
        ]
        .sort_values(
            ["language", "macro_f1"],
            ascending=[True, False]
        )
    )

    ranking_path = OUTPUT_DIR / "validation_ranking.csv"

    validation_ranking.to_csv(ranking_path, index=False)

    print("\n" + "=" * 70)
    print("BASELINE EXPERIMENT COMPLETED")
    print("=" * 70)

    print("\nValidation ranking:")
    print(
        validation_ranking[
            ["language", "model", "accuracy", "macro_f1"]
        ].to_string(index=False)
    )

    print(f"\nResults saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
