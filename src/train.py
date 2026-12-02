"""Train / evaluate official fixed NusaX splits; do not use test for tuning."""
import argparse
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix, classification_report
from src.common import ROOT, LANGS, LABELS

LABEL_MAP = {'negative':'negative','neutral':'neutral','positive':'positive',0:'negative',1:'neutral',2:'positive','0':'negative','1':'neutral','2':'positive'}

def load_split(base, split):
    frames=[]
    for lang in LANGS:
        path=Path(base)/lang/f'{split}.csv'
        if not path.is_file():
            raise FileNotFoundError(f'{path} tidak ditemukan. Jalankan python scripts/download_data.py')
        df=pd.read_csv(path, dtype={'id':str})
        if not {'id','text','label'}.issubset(df.columns):
            raise ValueError(f'Kolom wajib hilang pada {path}')
        df=df[['id','text','label']].copy()
        df['language']=lang
        df['label']=df['label'].map(LABEL_MAP)
        if df['label'].isna().any() or df['text'].isna().any():
            raise ValueError(f'Label atau teks invalid dalam {path}')
        df['input']='__lang_'+lang+'__ '+df['text'].astype(str)
        frames.append(df)
    result=pd.concat(frames,ignore_index=True)
    if result.duplicated(subset=['language','id']).any():
        raise ValueError(f'ID duplikat pada split {split}')
    return result

def scores(y, pred):
    return {'n':int(len(y)), 'accuracy':round(float(accuracy_score(y,pred)),4),
      'macro_precision':round(float(precision_score(y,pred,average='macro',zero_division=0)),4),
      'macro_recall':round(float(recall_score(y,pred,average='macro',zero_division=0)),4),
      'macro_f1':round(float(f1_score(y,pred,average='macro',zero_division=0)),4),
      'confusion_matrix':confusion_matrix(y,pred,labels=LABELS).tolist()}

def evaluate(model,frame):
    pred=model.predict(frame['input'])
    outcome={'overall':scores(frame['label'],pred),'per_language':{}}
    for lang in LANGS:
        mask=frame['language'].eq(lang).to_numpy()
        outcome['per_language'][lang]=scores(frame.loc[mask,'label'],pred[mask])
    return outcome,pred

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data-dir',default=str(ROOT/'data'))
    p.add_argument('--out-dir',default=str(ROOT/'reports'))
    p.add_argument('--model-dir',default=str(ROOT/'models'))
    a=p.parse_args()
    train=load_split(a.data_dir,'train')
    val=load_split(a.data_dir,'validation')
    test=load_split(a.data_dir,'test')
    # NusaX parallel sentences have equivalent IDs across languages.
    # Official train/validation/test splits must remain disjoint across ALL languages.
    groups={k:set(zip(v['language'],v['text'].astype(str).str.strip())) for k,v in [('train',train),('validation',val),('test',test)]}
    for x,y in [('train','validation'),('train','test'),('validation','test')]:
        overlap=groups[x]&groups[y]
        if overlap:
            raise ValueError(f'Duplikasi teks bahasa sama pada split {x}/{y}: {len(overlap)}')
    # Dataset parallel: use only official splits; IDs can be scoped per split, so a
    # numeric ID collision alone is NOT proof of train-test leakage. Trace source IDs
    # if splitting or augmenting this dataset in subsequent experiments.
    print('Jumlah baris:',{'train':len(train),'validation':len(val),'test':len(test)})
    configs=[('word',TfidfVectorizer(ngram_range=(1,2),min_df=1,sublinear_tf=True)),('char',TfidfVectorizer(analyzer='char',ngram_range=(2,5),min_df=1,sublinear_tf=True))]
    trials=[]
    for name,tfidf in configs:
        model=Pipeline([('tfidf',tfidf),('classifier',LogisticRegression(max_iter=1500,class_weight='balanced'))])
        model.fit(train['input'],train['label'])
        score,_=evaluate(model,val)
        print(f'Validasi {name}: macro-F1 = {score["overall"]["macro_f1"]}')
        trials.append((score['overall']['macro_f1'],name,model))
    best=max(trials,key=lambda x:x[0])
    print('Model dipilih dari validasi:',best[1]); selected=best[2]
    # Once model choice is fixed, evaluate test exactly once.
    test_scores,preds=evaluate(selected,test)
    test_scores['model_variant']=best[1]
    test_scores['dataset']='NusaX-Senti / IndoNLP / official splits'
    test_scores['label_order']=LABELS
    out=Path(a.out_dir);out.mkdir(parents=True,exist_ok=True)
    models=Path(a.model_dir);models.mkdir(parents=True,exist_ok=True)
    (out/'metrics.json').write_text(json.dumps(test_scores,ensure_ascii=False,indent=2),encoding='utf-8')
    test[['id','language','text','label']].assign(prediction=preds).to_csv(out/'test_predictions.csv',index=False,encoding='utf-8-sig')
    test.groupby(['language','label']).size().rename('count').reset_index().to_csv(out/'label_distribution.csv',index=False)
    joblib.dump(selected,models/'sentiment_model.joblib')
    print('TEST overall:',test_scores['overall'])
    print('Berkas:',models/'sentiment_model.joblib',out/'metrics.json')

if __name__=='__main__':main()
