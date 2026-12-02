import json
from pathlib import Path
import pandas as pd
import streamlit as st
from src.common import ROOT, LANGS, LABELS, load_model, predict_one

st.set_page_config(page_title='Multilingual Customer Feedback Intelligence',page_icon='💬',layout='wide')
st.title('💬 Multilingual Customer Feedback Intelligence')
st.caption('FSB Advanced AI Engineering · Kelompok 1 · Indonesia, English, Javanese (NusaX)')
st.info('Bahasa dipilih manual, tidak dideteksi otomatis. Bahasa Jawa dalam data NusaX bukan benchmark khusus dialek Jawa Timuran.')

@st.cache_resource
def get_model():
    return load_model()
try:
    model=get_model()
except FileNotFoundError as e:
    st.error(str(e))
    st.stop()

t1,t2,t3=st.tabs(['Prediksi teks','Analisis CSV','Evaluasi model'])
with t1:
    lang=st.selectbox('Bahasa komentar',list(LANGS),format_func=lambda x:LANGS[x],key='single_lang')
    comment=st.text_area('Komentar pelanggan',height=110,max_chars=5000,placeholder='Pelayanan sangat baik, terima kasih!')
    if st.button('Analisis sentimen',type='primary'):
        if not comment.strip(): st.warning('Masukkan komentar terlebih dahulu.')
        else:
            try:
                result=predict_one(model,comment,lang)
                st.success(f'Sentimen: {result["sentiment"].upper()}')
                st.metric('Skor keyakinan model',f'{result["confidence"]:.1%}')
                st.bar_chart(pd.Series(result['probabilities']))
            except ValueError as e:st.error(str(e))
with t2:
    uploaded=st.file_uploader('Upload CSV: kolom text, language (ind/eng/jav)',type='csv')
    st.caption('Batas 1.000 baris per unggahan, panjang setiap teks maksimal 5.000 karakter. Hindari data pribadi pelanggan.')
    if uploaded is not None:
        try:
            data=pd.read_csv(uploaded)
            if not {'text','language'}.issubset(data.columns):
                st.error('Kolom wajib: text dan language')
            elif len(data)>1000:
                st.error('Maksimum 1000 baris.')
            elif data[['text','language']].isna().any().any() or not data['language'].isin(LANGS).all():
                st.error('Teks/bahasa tidak valid atau ada nilai kosong.')
            elif data['text'].astype(str).str.len().gt(5000).any():
                st.error('Ada teks > 5000 karakter.')
            else:
                result=[predict_one(model,str(r.text),r.language) for r in data.itertuples()]
                data['sentiment']=[x['sentiment'] for x in result]
                data['confidence']=[x['confidence'] for x in result]
                st.dataframe(data.head(1000),use_container_width=True)
                st.bar_chart(data.groupby(['language','sentiment']).size().unstack(fill_value=0))
                st.download_button('Download hasil CSV',data.to_csv(index=False).encode('utf-8-sig'),file_name='prediksi_sentimen.csv',mime='text/csv')
        except Exception as e:
            st.error(f'Gagal membaca atau memproses CSV: {e}')
with t3:
    path=ROOT/'reports'/'metrics.json'
    if path.is_file():
        metrics=json.loads(path.read_text(encoding='utf-8'))
        st.metric('Macro-F1 keseluruhan (test)',f'{metrics["overall"]["macro_f1"]:.3f}')
        frame=pd.DataFrame([{**{'language':LANGS[k]},**{p:v for p,v in m.items() if p not in ['confusion_matrix']}} for k,m in metrics['per_language'].items()])
        st.dataframe(frame,use_container_width=True)
        st.bar_chart(frame.set_index('language')[['accuracy','macro_f1']])
        language=st.selectbox('Confusion matrix',list(LANGS),format_func=lambda x:LANGS[x])
        matrix=pd.DataFrame(metrics['per_language'][language]['confusion_matrix'],index=LABELS,columns=LABELS)
        st.caption('Baris = label sebenarnya; kolom = prediksi. Urutan: negative, neutral, positive.')
        st.dataframe(matrix)
    else:
        st.warning('reports/metrics.json belum tersedia; jalankan training resmi.')
st.caption('Prediksi AI mengandung ketidakpastian; bukan pengukuran kepuasan pelanggan yang telah tervalidasi untuk semua domain.')
