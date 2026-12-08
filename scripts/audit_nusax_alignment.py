
from pathlib import Path
import pandas as pd
import re
import unicodedata

# ============================================================
# CONFIGURATION
# ============================================================

DATA_DIR = Path(__file__).resolve().parents[1] / "data"

LANGUAGES = ["ind", "eng", "jav"]
SPLITS = ["train", "validation", "test"]

LABELS = {"positive", "negative", "neutral"}

# ============================================================
# HELPER FUNCTIONS
# ============================================================

def load_dataset(lang, split):
    path = DATA_DIR / lang / f"{split}.csv"

    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    df = pd.read_csv(path)

    required = {"id", "text", "label"}

    if not required.issubset(df.columns):
        raise ValueError(
            f"Invalid columns in {path}: {df.columns.tolist()}"
        )

    return df


def normalize_text(text):
    """Normalize text only for comparison, not for modifying data."""
    if pd.isna(text):
        return ""

    text = unicodedata.normalize("NFKC", str(text))
    text = re.sub(r"\s+", " ", text)
    return text.strip().casefold()


def print_section(title):
    print("\n" + "=" * 75)
    print(title)
    print("=" * 75)


# ============================================================
# 1. CROSS-LANGUAGE ID AND LABEL ALIGNMENT
# ============================================================

print_section("1. CROSS-LANGUAGE ID AND LABEL ALIGNMENT")

alignment_results = []

for split in SPLITS:
    datasets = {
        lang: load_dataset(lang, split)
        for lang in LANGUAGES
    }

    print(f"\n--- {split.upper()} ---")

    reference = datasets["ind"].copy()

    for lang in LANGUAGES:
        df = datasets[lang]

        print(
            f"{lang.upper()}: "
            f"{len(df)} rows, "
            f"{df['id'].nunique()} unique IDs"
        )

    # Compare ID sets
    id_sets = {
        lang: set(df["id"].tolist())
        for lang, df in datasets.items()
    }

    ids_match = (
        id_sets["ind"] == id_sets["eng"] == id_sets["jav"]
    )

    print(f"ID alignment: {'PASS' if ids_match else 'FAIL'}")

    if not ids_match:
        for lang in LANGUAGES:
            missing = id_sets["ind"] - id_sets[lang]
            extra = id_sets[lang] - id_sets["ind"]

            print(f"{lang.upper()} missing IDs: {len(missing)}")
            print(f"{lang.upper()} extra IDs: {len(extra)}")

    # Compare labels by ID
    label_tables = []

    for lang, df in datasets.items():
        temp = df[["id", "label"]].copy()
        temp = temp.rename(columns={"label": f"label_{lang}"})
        label_tables.append(temp)

    merged_labels = label_tables[0]

    for temp in label_tables[1:]:
        merged_labels = merged_labels.merge(
            temp, on="id", how="outer", validate="one_to_one"
        )

    label_columns = [f"label_{lang}" for lang in LANGUAGES]

    label_mismatch = merged_labels[
        label_columns
    ].nunique(axis=1, dropna=False) > 1

    mismatch_count = int(label_mismatch.sum())

    print(f"Label mismatches: {mismatch_count}")

    if mismatch_count:
        print(
            merged_labels[label_mismatch]
            .head(10)
            .to_string(index=False)
        )

    alignment_results.append({
        "split": split,
        "ids_match": ids_match,
        "label_mismatches": mismatch_count
    })


# ============================================================
# 2. CHECK ID OVERLAP BETWEEN SPLITS
# ============================================================

print_section("2. ID OVERLAP BETWEEN SPLITS")

for lang in LANGUAGES:
    split_ids = {
        split: set(load_dataset(lang, split)["id"])
        for split in SPLITS
    }

    train_valid = split_ids["train"] & split_ids["validation"]
    train_test = split_ids["train"] & split_ids["test"]
    valid_test = split_ids["validation"] & split_ids["test"]

    print(f"\n{lang.upper()}")
    print(f"Train vs Validation overlap: {len(train_valid)}")
    print(f"Train vs Test overlap: {len(train_test)}")
    print(f"Validation vs Test overlap: {len(valid_test)}")


# ============================================================
# 3. TEXT QUALITY AUDIT
# ============================================================

print_section("3. TEXT QUALITY AUDIT")

quality_results = []

for lang in LANGUAGES:
    for split in SPLITS:
        df = load_dataset(lang, split)

        text = df["text"].fillna("").astype(str)

        empty_count = int(text.str.strip().eq("").sum())

        whitespace_count = int(
            text.str.contains(r"^\s+$", regex=True).sum()
        )

        min_length = int(text.str.len().min())
        max_length = int(text.str.len().max())
        mean_length = round(text.str.len().mean(), 2)
        median_length = round(text.str.len().median(), 2)

        duplicate_texts = int(
            text.map(normalize_text).duplicated().sum()
        )

        suspicious_chars = int(
            text.str.contains(
                r"\ufffd|[\x00-\x08\x0b\x0c\x0e-\x1f]",
                regex=True
            ).sum()
        )

        invalid_labels = sorted(
            set(df["label"].dropna().astype(str)) - LABELS
        )

        missing_labels = int(df["label"].isna().sum())

        print(f"\n{lang.upper()} / {split.upper()}")
        print(f"Empty texts: {empty_count}")
        print(f"Whitespace-only texts: {whitespace_count}")
        print(f"Min characters: {min_length}")
        print(f"Max characters: {max_length}")
        print(f"Mean characters: {mean_length}")
        print(f"Median characters: {median_length}")
        print(f"Duplicate normalized texts: {duplicate_texts}")
        print(f"Suspicious characters: {suspicious_chars}")
        print(f"Missing labels: {missing_labels}")
        print(f"Unexpected labels: {invalid_labels}")

        quality_results.append({
            "language": lang,
            "split": split,
            "rows": len(df),
            "empty_texts": empty_count,
            "duplicate_texts": duplicate_texts,
            "suspicious_chars": suspicious_chars,
            "missing_labels": missing_labels,
            "invalid_labels": len(invalid_labels),
            "mean_chars": mean_length
        })


# ============================================================
# 4. CROSS-LANGUAGE TEXT COMPARISON
# ============================================================

print_section("4. CROSS-LANGUAGE TEXT COMPARISON")

for split in SPLITS:
    datasets = {
        lang: load_dataset(lang, split)
        for lang in LANGUAGES
    }

    merged = datasets["ind"][["id", "text"]].rename(
        columns={"text": "ind"}
    )

    for lang in ["eng", "jav"]:
        temp = datasets[lang][["id", "text"]].rename(
            columns={"text": lang}
        )

        merged = merged.merge(
            temp, on="id", how="inner", validate="one_to_one"
        )

    ind_text = merged["ind"].map(normalize_text)
    eng_text = merged["eng"].map(normalize_text)
    jav_text = merged["jav"].map(normalize_text)

    ind_eng = int((ind_text == eng_text).sum())
    ind_jav = int((ind_text == jav_text).sum())
    eng_jav = int((eng_text == jav_text).sum())

    print(f"\n{split.upper()}")
    print(f"IND == ENG: {ind_eng}")
    print(f"IND == JAV: {ind_jav}")
    print(f"ENG == JAV: {eng_jav}")


# ============================================================
# 5. SUMMARY
# ============================================================

print_section("5. AUDIT SUMMARY")

alignment_df = pd.DataFrame(alignment_results)
quality_df = pd.DataFrame(quality_results)

print("\nAlignment results:")
print(alignment_df.to_string(index=False))

print("\nText quality results:")
print(quality_df.to_string(index=False))

print("\nAudit completed.")
print("Original NusaX CSV files were not modified.")
