"""Download official NusaX CSV without dependency on datasets package."""
from pathlib import Path
import requests
import pandas as pd

BASE = 'https://raw.githubusercontent.com/IndoNLP/nusax/main/datasets/sentiment'
LANGS = {'ind': 'indonesian', 'eng': 'english', 'jav': 'javanese'}
FILES = {'train': 'train.csv', 'validation': 'valid.csv', 'test': 'test.csv'}
OUT = Path(__file__).resolve().parents[1] / 'data'

def main():
    for lang, directory in LANGS.items():
        for split, filename in FILES.items():
            url = f'{BASE}/{directory}/{filename}'
            resp = requests.get(url, timeout=40)
            resp.raise_for_status()
            target = OUT / lang / f'{split}.csv'
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(resp.content)
            data = pd.read_csv(target)
            assert {'id', 'text', 'label'}.issubset(data.columns), f'Kolom tidak lengkap: {url}'
            print(f'{lang}/{split}: {len(data)} baris; label={data.label.unique().tolist()}')
    print('Dataset resmi berhasil diunduh. Simpan sumber/versi dataset pada laporan.')

if __name__ == '__main__':
    main()
