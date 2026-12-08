
"""Download official NusaX-Senti CSV files."""

from pathlib import Path

import requests
import pandas as pd

BASE = (
    "https://raw.githubusercontent.com/"
    "IndoNLP/nusax/main/datasets/sentiment"
)

LANGS = {
    "ind": "indonesian",
    "eng": "english",
    "jav": "javanese",
}

FILES = {
    "train": "train.csv",
    "validation": "valid.csv",
    "test": "test.csv",
}

OUT = Path(__file__).resolve().parents[1] / "data"


def main():
    for lang, directory in LANGS.items():
        for split, filename in FILES.items():

            url = f"{BASE}/{directory}/{filename}"

            print(f"Downloading {lang}/{split} ...")

            resp = requests.get(url, timeout=40)
            resp.raise_for_status()

            target = OUT / lang / f"{split}.csv"
            target.parent.mkdir(parents=True, exist_ok=True)

            target.write_bytes(resp.content)

            data = pd.read_csv(target)

            required_columns = {"id", "text", "label"}

            if not required_columns.issubset(data.columns):
                raise ValueError(
                    f"Invalid columns in {url}: "
                    f"{data.columns.tolist()}"
                )

            print(
                f"{lang}/{split}: {len(data)} rows; "
                f"labels={data['label'].unique().tolist()}"
            )

    print("\nNusaX-Senti download completed.")


if __name__ == "__main__":
    main()
