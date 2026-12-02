from functools import lru_cache
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from src.common import LANGS, load_model, predict_one

app=FastAPI(title='FSB Multilingual Customer Feedback API',version='0.1.0')

class PredictionRequest(BaseModel):
    text: str = Field(min_length=1,max_length=5000)
    language: str = Field(description='ind, eng, atau jav')

@lru_cache(maxsize=1)
def model_cached():
    return load_model()

@app.get('/health')
def health():
    try:
        model_cached()
        return {'status':'ok','model_loaded':True}
    except FileNotFoundError:
        raise HTTPException(503,'Model belum tersedia; jalankan training lebih dahulu')

@app.get('/languages')
def languages():
    return LANGS

@app.post('/predict')
def predict(payload:PredictionRequest):
    try:
        return predict_one(model_cached(),payload.text,payload.language)
    except ValueError as e:
        raise HTTPException(status_code=422,detail=str(e)) from e
    except FileNotFoundError:
        raise HTTPException(503,'Model belum tersedia; jalankan training lebih dahulu')
