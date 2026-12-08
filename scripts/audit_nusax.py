
from pathlib import Path
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[1] / "data"

LANGUAGES = ["ind", "eng", "jav"]
SPLITS = ["train", "validation", "test"]

for lang in LANGUAGES:
    print("\n" + "=" * 65)
    print(f"LANGUAGE: {lang.upper()}")
    print("=" * 65)

    for split in SPLITS:
        path = DATA_DIR / lang / f"{split}.csv"
        df = pd.read_csv(path)

        print(f"\n--- {split.upper()} ---")
        print(f"Rows: {len(df)}")
        print(f"Columns: {df.columns.tolist()}")

        print("\nLabel distribution:")
        print(df["label"].value_counts().to_string())

        print("\nMissing values:")
        print(
            df[["id", "text", "label"]]
            .isnull()
            .sum()
            .to_string()
        )

        print(f"\nDuplicate IDs: {df['id'].duplicated().sum()}")
        print(f"Duplicate texts: {df['text'].duplicated().sum()}")

        print("\nSample:")
        print(
            df[["id", "text", "label"]]
            .head(3)
            .to_string(index=False)
        )
