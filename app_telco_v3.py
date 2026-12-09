"""TelcoSentiment AI V3 — score transparency and model comparison.

Run from repository root: streamlit run app_telco_v3.py
Requires the trained artifacts under results/svm and results/xlmr/best_model.
No predictions are persisted to disk. Only uploaded data in current session.
"""
from __future__ import annotations

import html
import hashlib
import io
import json
import logging
import time
import numpy as np
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
LANGUAGES = {"🇮🇩 Indonesia": "ind", "🇬🇧 English": "eng", "🇮🇩 Jawa": "jav"}
LANG_SHORT = {"ind": "Indonesia", "eng": "Inggris", "jav": "Jawa"}
LABELS = {"negative": "Negatif", "neutral": "Netral", "positive": "Positif"}
EMOJI = {"negative": "🙁", "neutral": "😐", "positive": "😊"}
SVM_VARIANT = {"ind": "char_tfidf", "eng": "char_tfidf", "jav": "combined_tfidf"}
SAMPLES = {
    "ind": "Koneksi internet saya lancar dan stabil sepanjang hari.",
    "eng": "My mobile data connection is very slow today.",
    "jav": "Sinyale apik tenan, internetku lancar pol rek!",
}
MODEL_OPTIONS = ["Linear SVM · Cepat", "XLM-RoBERTa · Akurat di NusaX"]
MAX_TEXT_LENGTH = 2000
MAX_CSV_BYTES = 2 * 1024 * 1024
MAX_ROWS_SVM = 300
MAX_ROWS_XLMR = 80
logger = logging.getLogger(__name__)
ORDER = ["negative", "neutral", "positive"]
COLOR = {"negative": "#e55e68", "neutral": "#e8a93b", "positive": "#16a77e"}


st.set_page_config(page_title="TelcoSentiment AI | Analisis Sentimen Seluler", page_icon="📡", layout="wide", initial_sidebar_state="auto")

st.markdown("""
<style>
:root { --navy:#101d3e; --blue:#315cf5; --ink:#152445; --muted:#64748b; --line:#e4e9f3; }
.stApp { background:linear-gradient(155deg,#f4f7ff 0%,#f8fafc 42%,#f5f7fc 100%); color:#172344; }
[data-testid="stHeader"] { background:transparent; }
[data-testid="stMainBlockContainer"], .block-container { max-width:1210px; padding-top:1.2rem; padding-bottom:3.5rem; }
[data-testid="stSidebar"] { background:#fff; border-right:1px solid #e7ecf5; }
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color:#52617a; }
h1,h2,h3 { color:#13254b; letter-spacing:-.035em; }
h1 { font-size:1.95rem; }
h2 {font-size:1.35rem;}
.hero-card { padding:30px 32px; border-radius:24px; background:linear-gradient(113deg,#111f46 0%,#214ad9 73%,#4775f2 100%); color:#fff; box-shadow:0 15px 30px rgba(26,50,114,.17); margin:0 0 18px 0; position:relative; overflow:hidden; }
.hero-card:after {content:"";position:absolute;width:270px;height:270px;border:1px solid rgba(255,255,255,.2);border-radius:50%;right:-70px;top:-130px;box-shadow:0 0 0 50px rgba(255,255,255,.035),0 0 0 100px rgba(255,255,255,.025);pointer-events:none;}
.hero-label { display:inline-block; font-weight:650; letter-spacing:.11em; font-size:.70rem; color:#b9d0ff; text-transform:uppercase; margin-bottom:9px; }
.hero-card h1 {font-size:clamp(1.7rem,4vw,2.75rem);color:white;margin:0 0 10px;line-height:1.18;}
.hero-card p {color:#e3ebff;font-size:.98rem;max-width:730px;line-height:1.7;margin:0;}
.feature-strip { display:flex;flex-wrap:wrap;gap:8px;margin-top:18px; }
.feature-chip {font-size:.76rem;border:1px solid rgba(255,255,255,.25);background:rgba(255,255,255,.10);border-radius:99px;padding:6px 12px;color:white;}
.section-caption {font-size:.92rem;color:#586a88;margin:0 0 14px;line-height:1.65;}
.card-title {font-size:1.1rem;font-weight:780;color:#14264d;margin:0 0 8px;}
.result-card {border:1px solid #dae4f5;border-radius:20px;padding:20px 23px;background:white;box-shadow:0 9px 27px rgba(30,55,100,.065);margin:9px 0;}
.result-card.positive {border-left:5px solid #10966b;}
.result-card.negative {border-left:5px solid #e35f62;}
.result-card.neutral {border-left:5px solid #e5a331;}
.result-eyebrow {color:#62718b;text-transform:uppercase;letter-spacing:.10em;font-weight:700;font-size:.69rem;}
.result-name {font-size:1.75rem;color:#13254b;font-weight:800;margin:4px 0;}
.result-note {font-size:.82rem;color:#62718b;}
.tip-box {background:#eef4ff;border:1px solid #d5e4ff;border-radius:14px;padding:14px 16px;color:#37527e;font-size:.88rem;line-height:1.6;margin:8px 0 15px;}
.score-track {height:14px;background:#e9eef8;border-radius:999px;overflow:hidden;}
.score-fill {height:100%;border-radius:999px;min-width:0;}
.score-item {margin:12px 0 15px;}
.score-head {display:flex;justify-content:space-between;align-items:center;gap:12px;margin-bottom:6px;font-size:.9rem;color:#14264d;}
.score-head strong {font-variant-numeric:tabular-nums;}
.footer-note {text-align:center;color:#8290a6;font-size:.78rem;margin-top:30px;padding-top:20px;border-top:1px solid #e4eaf2;}
div[data-testid="stMetric"] {background:#fff;border:1px solid #e5ebf6;border-radius:16px;padding:14px 16px;box-shadow:0 4px 14px rgba(30,55,100,.045);}
[data-testid="stTabs"] button {font-weight:650;}
div.stButton > button[kind="primary"],div.stFormSubmitButton > button[kind="primary"] {border-radius:12px;min-height:46px;background:#315cf5;border-color:#315cf5;font-weight:700;}
[data-testid="stFileUploader"] {border-radius:14px;}
[data-testid="stAlert"] {border-radius:12px;}
@media (max-width: 780px) {
 .block-container, [data-testid="stMainBlockContainer"] {padding-left:1rem;padding-right:1rem;padding-top:.75rem;}
 .hero-card {padding:22px 18px;border-radius:18px;}
 .hero-card p{font-size:.88rem;}
 .hero-card:after{opacity:.3;}
 .result-card{padding:15px;}
 .result-name{font-size:1.45rem;}
 [data-testid="stTabs"] button {font-size:.8rem;padding:8px 5px;}
 [data-testid="stHorizontalBlock"] {gap:.65rem;}
}
@media (prefers-reduced-motion:reduce) { *,*:before,*:after{scroll-behavior:auto!important;animation:none!important;transition:none!important;} }
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Menyiapkan model Linear SVM...")
def load_svm(lang: str):
    import joblib
    # filename = ROOT / "results" / "svm" / f"model_{lang}_{SVM_VARIANT[lang]}.joblib"
    filename = ROOT / "deploy_models" / "svm" / f"model_{lang}_{SVM_VARIANT[lang]}.joblib"
    if not filename.exists():
        raise FileNotFoundError(f"Model tidak ditemukan: {filename.name}. Jalankan training SVM terlebih dahulu.")
    return joblib.load(filename)


@st.cache_resource(show_spinner="Memuat XLM-RoBERTa, hanya perlu sekali per proses...")
def load_xlmr():
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    model_dir = ROOT / "results" / "xlmr" / "best_model"
    if not model_dir.exists():
        raise FileNotFoundError("Folder results/xlmr/best_model belum tersedia.")
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(str(model_dir), local_files_only=True)
    id2label = {int(k): str(v).lower() for k, v in model.config.id2label.items()}
    if id2label != {0: "negative", 1: "neutral", 2: "positive"}:
        raise ValueError(f"Mapping label tidak sesuai: {id2label}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    return tokenizer, model, device


def predict(texts: list[str], model_choice: str, lang: str):
    """Predict labels and class-wise *raw* evidence.

    SVM: decision_function scores (NOT probabilities). XLM-R: raw softmax
    (NOT calibrated probabilities). Both use the same class-name keys.
    """
    started = time.perf_counter()
    if model_choice == MODEL_OPTIONS[0]:
        model = load_svm(lang)
        labels = [str(item).lower() for item in model.predict(texts)]
        classes = [str(x).lower() for x in model.classes_]
        if set(classes) != set(ORDER):
            raise ValueError(f"Kelas SVM tidak sesuai: {classes}")
        margins = np.asarray(model.decision_function(texts))
        if margins.ndim == 1:
            raise ValueError("SVM harus memiliki 3 kelas sentimen.")
        evidences = [dict(zip(classes, map(float, row))) for row in margins]
        score_type = "decision"
    else:
        import torch
        tokenizer, model, device = load_xlmr()
        labels, evidences = [], []
        batch_size = 8 if device.type == "cuda" else 2
        for start in range(0, len(texts), batch_size):
            chunk = texts[start:start + batch_size]
            tensors = tokenizer(chunk, padding=True, truncation=True, max_length=128, return_tensors="pt")
            tensors = {key: val.to(device) for key, val in tensors.items()}
            with torch.inference_mode():
                probs = torch.softmax(model(**tensors).logits, dim=-1).cpu().tolist()
            for row in probs:
                evidence = {str(model.config.id2label[i]).lower(): float(value) for i, value in enumerate(row)}
                if set(evidence) != set(ORDER):
                    raise ValueError(f"Mapping kelas XLM-R tidak sesuai: {evidence.keys()}")
                evidences.append(evidence)
                labels.append(max(evidence, key=evidence.get))
        score_type = "softmax"
    rows = [{"text": t, "language": LANG_SHORT[lang], "sentiment": label,
             "score": evidence[label] if score_type == "softmax" else None,
             "evidence": evidence, "score_type": score_type}
            for t, label, evidence in zip(texts, labels, evidences)]
    return rows, time.perf_counter() - started


def read_csv(upload):
    if upload.size > MAX_CSV_BYTES:
        raise ValueError("Ukuran file maksimal 2 MB.")
    raw = upload.getvalue()
    try:
        df = pd.read_csv(io.BytesIO(raw), encoding="utf-8-sig", sep=None, engine="python")
    except UnicodeDecodeError:
        raise ValueError("Gunakan file CSV ber-encoding UTF-8.")
    if "text" not in df.columns:
        raise ValueError("CSV harus memiliki kolom bernama 'text'.")
    df = df.copy()
    df["text"] = df["text"].fillna("").astype(str).str.strip()
    if len(df) == 0:
        raise ValueError("CSV masih kosong.")
    if df["text"].eq("").any():
        raise ValueError("Ada teks kosong pada kolom 'text'. Perbaiki sebelum dianalisis.")
    if df["text"].str.len().gt(MAX_TEXT_LENGTH).any():
        raise ValueError(f"Setiap komentar maksimal {MAX_TEXT_LENGTH} karakter.")
    return df


def display_evidence(record: dict, prefix: str = ""):
    """Display all three class values, correctly labeled by mathematical meaning."""
    evidence = record["evidence"]
    if record["score_type"] == "softmax":
        st.markdown("**Distribusi skor softmax untuk tiga kelas**")
        markup = ['<div role="group" aria-label="Skor softmax sentimen">']
        for key in ("positive", "neutral", "negative"):
            value = min(1.0, max(0.0, float(evidence[key])))
            markup.append(
                f'<div class="score-item">'
                f'<div class="score-head"><span>{EMOJI[key]} {LABELS[key]}</span><strong>{value:.1%}</strong></div>'
                f'<div class="score-track" role="progressbar" aria-label="{LABELS[key]}" '
                f'aria-valuemin="0" aria-valuemax="100" aria-valuenow="{value*100:.1f}">'
                f'<div class="score-fill" style="width:{value*100:.2f}%;background:{COLOR[key]}"></div>'
                f'</div></div>'
            )
        markup.append('</div>')
        st.markdown(''.join(markup), unsafe_allow_html=True)
        st.caption("Skor softmax dijumlahkan menjadi 100%, tetapi BELUM dikalibrasi. "
                   "Skor bukan akurasi, kepastian bahwa jawaban benar, atau persentase kepuasan pelanggan.")
    else:
        st.markdown("**Skor keputusan Linear SVM — tiga kelas**")
        frame = pd.DataFrame({"Kelas": [LABELS[k] for k in ORDER],
                              "Nilai keputusan": [float(evidence[k]) for k in ORDER]}).set_index("Kelas")
        st.bar_chart(frame, y_label="Nilai decision function (bukan %)", color="#6b8bf1")
        with st.expander("Lihat nilai keputusan SVM"):
            st.dataframe(frame.style.format("{:.4f}"), use_container_width=True)
        st.caption("Nilai keputusan SVM bukan probabilitas dan dapat bernilai negatif. "
                   "Jangan dibandingkan langsung dengan persentase softmax XLM-RoBERTa. "
                   "Tanpa kalibrasi tersendiri, tidak ada persentase keyakinan SVM yang valid.")


def display_result(record, seconds: float, model_choice: str, show_scores: bool = True):
    sentiment = record["sentiment"]
    safe_name = html.escape(LABELS.get(sentiment, sentiment))
    score = record["score"]
    score_text = f"Skor softmax kelas terpilih: {score:.1%} · belum dikalibrasi" if score is not None else "Skor keputusan SVM (bukan probabilitas)"
    st.markdown(f"""<div class="result-card {html.escape(sentiment)}">
        <div class="result-eyebrow">Hasil analisis sentimen</div>
        <div class="result-name">{EMOJI.get(sentiment, '📝')} {safe_name}</div>
        <div class="result-note">{html.escape(model_choice)} · {seconds:.2f} detik (termasuk pemuatan pertama jika ada) · {score_text}</div>
    </div>""", unsafe_allow_html=True)
    if show_scores:
        display_evidence(record)


def compare_models(text: str, lang: str):
    """Run both models on the same input; preserve measurement differences."""
    rows, seconds = predict([text], MODEL_OPTIONS[0], lang)
    left = (rows[0], seconds)
    rows, seconds = predict([text], MODEL_OPTIONS[1], lang)
    return left, (rows[0], seconds)


def distribution(df):
    count = df["sentiment"].value_counts().reindex(["positive", "neutral", "negative"], fill_value=0)
    a, b, c = st.columns(3)
    for col, key in zip((a, b, c), ("positive", "neutral", "negative")):
        col.metric(f"{EMOJI[key]} {LABELS[key]}", int(count[key]))
    graph = pd.DataFrame({"Sentimen": [LABELS[k] for k in count.index], "Jumlah": count.values})
    st.bar_chart(graph.set_index("Sentimen"), horizontal=True, y_label="Sentimen", x_label="Jumlah komentar", color="#4169ed")


def performance_data():
    table = pd.DataFrame({
        "Bahasa": ["Indonesia", "Inggris", "Jawa"],
        "Logistic Regression": [0.7326, 0.7213, 0.6819],
        "Linear SVM": [0.7601, 0.7578, 0.7336],
        "XLM-RoBERTa": [0.8894, 0.8991, 0.8453],
    })
    summary = ROOT / "results" / "xlmr" / "summary.json"
    if summary.is_file():
        try:
            metrics = json.loads(summary.read_text(encoding="utf-8"))["test_per_language"]
            for i, key in enumerate(("ind", "eng", "jav")):
                table.loc[i, "XLM-RoBERTa"] = round(float(metrics[key]["macro_f1"]), 4)
        except (ValueError, KeyError, TypeError, OSError) as ex:
            logger.warning("Tidak dapat membaca ringkasan model: %s", ex)
    return table


with st.sidebar:
    st.markdown("### 📡 TelcoSentiment AI")
    st.caption("Intelligent customer feedback platform")
    st.divider()
    lang_name = st.selectbox("🌐 Bahasa komentar", list(LANGUAGES), key="ui_language")
    language = LANGUAGES[lang_name]
    choice = st.radio("🧠 Model AI", MODEL_OPTIONS, key="ui_model")
    if choice == MODEL_OPTIONS[0]:
        st.success("Mode hemat sumber daya · Cocok untuk prediksi cepat")
    else:
        st.info("Model transformer · Pemuatan pertama membutuhkan memori dan waktu lebih besar")
    st.divider()
    st.caption("Bahasa Jawa mengikuti benchmark NusaX; variasi Jawa Timuran belum diuji khusus.")
    st.caption("🔒 Jangan masukkan nomor telepon, NIK, kata sandi, atau detail akun pelanggan.")

st.markdown("""<section class="hero-card">
    <div class="hero-label">✦ AI-Powered · FSB Advanced AI Engineering</div>
    <h1>Suara Pelanggan, Lebih Mudah Dipahami.</h1>
    <p>Ubah ulasan layanan seluler menjadi insight sentimen dengan AI multibahasa. Cepat untuk satu komentar, praktis untuk ratusan feedback.</p>
    <div class="feature-strip"><span class="feature-chip">🇮🇩 Indonesia</span><span class="feature-chip">🇬🇧 English</span><span class="feature-chip">🗣️ Jawa</span><span class="feature-chip">📊 Insight & ekspor CSV</span></div>
</section>""", unsafe_allow_html=True)

single, comparison, bulk, metrics, help_tab = st.tabs(["✨ Analisis", "⚖️ Bandingkan", "📄 Unggah CSV", "📊 Performa AI", "ℹ️ Panduan"])

with single:
    st.subheader("Analisis satu komentar")
    st.markdown('<p class="section-caption">Masukkan komentar seputar paket data, pulsa, kecepatan internet, jaringan 4G/5G, atau layanan operator.</p>', unsafe_allow_html=True)
    sample_key = f"single_text_{language}"
    if sample_key not in st.session_state:
        st.session_state[sample_key] = SAMPLES[language]
    with st.form(key=f"single_form_{language}", clear_on_submit=False):
        text = st.text_area("Tulis komentar pelanggan", key=sample_key, max_chars=MAX_TEXT_LENGTH, height=145, placeholder="Contoh: Internet saya sering putus setiap malam...")
        sent = st.form_submit_button("✨ Analisis Sentimen", type="primary", use_container_width=True)
    if sent:
        if not text.strip():
            st.warning("Silakan isi komentar sebelum memulai analisis.")
        else:
            try:
                with st.spinner("Memproses prediksi..."):
                    rows, elapsed = predict([text.strip()], choice, language)
                st.session_state["single_result"] = (rows[0], elapsed, choice, language)
            except Exception as error:
                logger.exception("Single prediction gagal")
                st.error(f"Prediksi gagal: {error}")
                st.caption("Periksa folder model dan instalasi library. Informasi rinci tersedia di terminal.")
    if "single_result" in st.session_state:
        record, elapsed, prev_model, prev_lang = st.session_state["single_result"]
        if prev_model == choice and prev_lang == language:
            display_result(record, elapsed, prev_model)
        else:
            st.info("Pilihan model atau bahasa berubah. Tekan **Analisis Sentimen** untuk memperbarui hasil.")
    st.markdown('<div class="tip-box">💡 <b>Tips:</b> Gunakan komentar yang jelas dan ringkas. Model mengklasifikasikan sentimen keseluruhan, bukan memberikan solusi teknis gangguan operator.</div>', unsafe_allow_html=True)

with comparison:
    st.subheader("Perbandingan dua model pada komentar yang sama")
    st.markdown('<p class="section-caption">Lihat apakah SVM dan XLM-RoBERTa sepakat. Skala skor keduanya berbeda dan tidak dapat dibandingkan sebagai persentase keyakinan.</p>', unsafe_allow_html=True)
    compare_key = f"compare_text_{language}"
    if compare_key not in st.session_state:
        st.session_state[compare_key] = SAMPLES[language]
    with st.form(key=f"compare_form_{language}"):
        compare_text = st.text_area("Komentar untuk kedua model", key=compare_key,
                                    max_chars=MAX_TEXT_LENGTH, height=110)
        compare_clicked = st.form_submit_button("⚖️ Bandingkan SVM dan XLM-RoBERTa", type="primary", use_container_width=True)
    if compare_clicked:
        if not compare_text.strip():
            st.warning("Masukkan komentar terlebih dahulu.")
        else:
            try:
                with st.spinner("Memuat model dan membandingkan prediksi..."):
                    svm_result, xlmr_result = compare_models(compare_text.strip(), language)
                st.session_state["comparison_result"] = (svm_result, xlmr_result, language, compare_text.strip())
            except Exception as exc:
                logger.exception("Perbandingan gagal")
                st.error(f"Perbandingan gagal: {exc}")
    if "comparison_result" in st.session_state:
        (svm_result, xlmr_result, cmp_lang, cmp_text) = st.session_state["comparison_result"]
        if cmp_lang == language and cmp_text == compare_text.strip():
            left_col, right_col = st.columns(2, gap="medium")
            with left_col:
                st.markdown("#### ⚡ Linear SVM")
                display_result(svm_result[0], svm_result[1], MODEL_OPTIONS[0])
            with right_col:
                st.markdown("#### 🧠 XLM-RoBERTa")
                display_result(xlmr_result[0], xlmr_result[1], MODEL_OPTIONS[1])
            if svm_result[0]["sentiment"] == xlmr_result[0]["sentiment"]:
                st.success("Kedua model menghasilkan label yang sama. Kesepakatan bukan jaminan prediksi benar.")
            else:
                st.warning("Prediksi kedua model berbeda. Perbedaan perlu ditinjau; jangan otomatis memilih skor yang tampak lebih besar.")
        else:
            st.info("Teks atau bahasa telah berubah. Klik tombol Bandingkan untuk memperbarui hasil.")

with bulk:
    st.subheader("Analisis komentar dalam jumlah banyak")
    st.markdown('<p class="section-caption">Upload file CSV dengan kolom <b>text</b>. Untuk pengalaman lebih cepat, Linear SVM direkomendasikan pada berkas besar.</p>', unsafe_allow_html=True)
    template = pd.DataFrame({"text": ["Sinyal di rumah saya sangat stabil.", "Kuota saya cepat habis padahal jarang digunakan.", "Paket mingguan sudah aktif hari ini."]})
    st.download_button("⬇️ Unduh template CSV", data=template.to_csv(index=False).encode("utf-8-sig"), file_name="template_feedback_seluler.csv", mime="text/csv")
    uploaded = st.file_uploader("Pilih file CSV (maks. 2 MB)", type=["csv"], key="csv_input")
    if uploaded:
        try:
            file_digest = hashlib.sha256(uploaded.getvalue()).hexdigest()
            data = read_csv(uploaded)
            max_rows = MAX_ROWS_SVM if choice == MODEL_OPTIONS[0] else MAX_ROWS_XLMR
            st.caption(f"Terbaca {len(data):,} baris. Batas {max_rows} baris per proses untuk mode model ini. Semua baris diperlakukan sebagai bahasa {LANG_SHORT[language]}.")
            st.dataframe(data.head(6), use_container_width=True, hide_index=True)
            if len(data) > max_rows:
                st.warning(f"File melebihi batas {max_rows} komentar. Pecah menjadi beberapa CSV atau pilih mode SVM.")
            else:
                if st.button("▶ Proses seluruh komentar", key="run_batch", type="primary", use_container_width=True):
                    with st.spinner("Menganalisis feedback..."):
                        predictions, elapsed = predict(data["text"].tolist(), choice, language)
                    out = data.copy()
                    out["sentiment"] = [p["sentiment"] for p in predictions]
                    out["sentiment_id"] = out["sentiment"].map(LABELS)
                    # Setiap jenis model menggunakan skala yang berbeda.
                    if choice == MODEL_OPTIONS[1]:
                        out["score_softmax_terpilih"] = [p["score"] for p in predictions]
                        for label in ORDER:
                            out[f"softmax_{label}"] = [p["evidence"][label] for p in predictions]
                    else:
                        for label in ORDER:
                            out[f"decision_{label}"] = [p["evidence"][label] for p in predictions]
                    out["language"] = LANG_SHORT[language]
                    st.session_state["batch_result"] = (out, elapsed, file_digest, choice, language)
            if "batch_result" in st.session_state:
                result_df, elapsed, past_digest, past_model, past_lang = st.session_state["batch_result"]
                if past_digest == file_digest and past_model == choice and past_lang == language:
                    st.success(f"Berhasil menganalisis {len(result_df)} komentar dalam {elapsed:.2f} detik.")
                    distribution(result_df)
                    st.dataframe(result_df, use_container_width=True, hide_index=True)
                    st.download_button("⬇️ Unduh hasil prediksi", data=result_df.to_csv(index=False).encode("utf-8-sig"), file_name="hasil_analisis_telco.csv", mime="text/csv", use_container_width=True)
                else:
                    st.info("Konfigurasi sudah berubah. Klik **Proses seluruh komentar** untuk hasil yang sesuai.")
        except Exception as error:
            logger.exception("Gagal membaca CSV atau prediksi")
            st.error(str(error))

with metrics:
    st.subheader("Perbandingan performa model")
    st.markdown('<p class="section-caption">Hasil <b>Test Macro-F1</b> pada benchmark NusaX-Senti, bukan akurasi khusus komentar pelanggan seluler.</p>', unsafe_allow_html=True)
    perf = performance_data()
    st.dataframe(perf, use_container_width=True, hide_index=True, column_config={
        "Logistic Regression": st.column_config.NumberColumn(format="%.4f"),
        "Linear SVM": st.column_config.NumberColumn(format="%.4f"),
        "XLM-RoBERTa": st.column_config.NumberColumn(format="%.4f"),
    })
    st.bar_chart(perf.set_index("Bahasa"), y_label="Test Macro-F1", color=["#a6b8db", "#5b82ff", "#13a48b"])
    st.caption("Model terbaik dipilih berdasarkan validation set. XLM-RoBERTa terbaik berasal dari epoch 2 pada eksperimen tiga epoch.")

with help_tab:
    st.subheader("Tentang TelcoSentiment AI")
    st.write("Aplikasi demonstrasi Final Project FSB Advanced AI Engineering untuk mengklasifikasikan sentimen komentar pelanggan layanan seluler dalam bahasa Indonesia, Inggris, dan Jawa.")
    st.markdown("**Cara menggunakan:** Pilih bahasa dan model pada panel pengaturan. Gunakan tab Analisis untuk satu komentar, Bandingkan untuk dua model, atau Unggah CSV untuk analisis massal.")
    st.markdown("**Makna skor:** XLM-RoBERTa menampilkan tiga skor softmax yang belum dikalibrasi. Linear SVM menampilkan tiga nilai keputusan mentah yang bukan probabilitas. Keduanya tidak boleh dibandingkan langsung sebagai tingkat kepastian.")
    st.markdown("**Yang dianalisis:** sentimen keseluruhan komentar (positif, netral, negatif). **Yang tidak dilakukan:** menjawab pertanyaan pelanggan, mendeteksi gangguan jaringan, atau memastikan penyebab gangguan.")
    st.warning("Dataset NusaX merupakan benchmark sentimen umum. Performa pada komentar seluler asli dan dialek Jawa Timuran perlu diuji menggunakan data tambahan terpisah.")
    st.caption("Data CSV diproses dalam sesi aplikasi dan tidak sengaja disimpan ke disk oleh kode ini. Hindari mengunggah informasi pelanggan yang bersifat pribadi.")

st.markdown('<div class="footer-note">TelcoSentiment AI · Multilingual Customer Feedback Intelligence · Kelompok 1 · FSB Advanced AI Engineering</div>', unsafe_allow_html=True)
