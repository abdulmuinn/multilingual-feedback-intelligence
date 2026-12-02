from pathlib import Path
import os
import joblib

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = Path(os.getenv('MODEL_PATH', ROOT / 'models' / 'sentiment_model.joblib'))
LANGS = {'ind': 'Bahasa Indonesia', 'eng': 'English', 'jav': 'Bahasa Jawa (NusaX)'}
LABELS = ['negative', 'neutral', 'positive']

def load_model():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError('Model tidak ditemukan. Jalankan python -m src.train --data-dir data terlebih dahulu.')
    return joblib.load(MODEL_PATH)

def predict_one(model, text, language):
    if not isinstance(text, str) or not text.strip():
        raise ValueError('Komentar tidak boleh kosong.')
    if language not in LANGS:
        raise ValueError('Bahasa tidak didukung: pilih ind, eng, atau jav.')
    # Language is a user's declared input, not automatically detected.
    item = f'__lang_{language}__ {text.strip()}'
    result = str(model.predict([item])[0])
    probs = model.predict_proba([item])[0]
    return {'language': language, 'sentiment': result,
            'confidence': round(float(max(probs)), 4),
            'probabilities': {str(k): round(float(v), 4) for k, v in zip(model.classes_, probs)}}
