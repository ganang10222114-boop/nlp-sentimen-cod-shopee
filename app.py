import re
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Analisis Sentimen Ulasan Shopee COD",
    page_icon="💬",
    layout="centered"
)

# ==========================================
# PREPROCESSING (SAMA PERSIS DENGAN TRAINING)
# ==========================================
kamus_slang = {
    "gak": "tidak", "ga": "tidak", "nggak": "tidak", "enggak": "tidak",
    "tdk": "tidak", "bkn": "bukan", "bgt": "banget", "yg": "yang",
    "dgn": "dengan", "utk": "untuk", "sdh": "sudah", "blm": "belum",
    "bisa": "dapat", "lemot": "lambat", "eror": "error", "cs": "customer service",
    "cod": "bayar di tempat", "kurir": "pengantar", "seller": "penjual",
    "brg": "barang", "brng": "barang", "kalo": "kalau", "kl": "kalau",
    "tp": "tapi", "tpi": "tapi", "jg": "juga", "aja": "saja", "aj": "saja",
    "udh": "sudah", "blanja": "belanja", "pesenan": "pesanan", "batal": "dibatalkan"
}

stopwords_id = {
    "yang", "dan", "di", "ke", "dari", "ini", "itu", "untuk", "pada",
    "dengan", "adalah", "saya", "aku", "kamu", "dia", "mereka", "kita",
    "kami", "nya", "sih", "deh", "dong", "kok", "saja", "sebagai",
    "pun", "lah", "kah", "oh", "yah", "ya", "min", "kak", "gan"
}

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+|https\S+", " ", text)
    text = re.sub(r"@\w+|#\w+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    tokens = text.split()
    tokens = [kamus_slang.get(w, w) for w in tokens]
    tokens = [w for w in tokens if w not in stopwords_id and len(w) > 1]
    return " ".join(tokens)

# ==========================================
# LOAD MODEL & VECTORIZER
# ==========================================
@st.cache_resource
def load_artifacts():
    model = joblib.load("sentiment_model.pkl")
    vectorizer = joblib.load("tfidf_vectorizer.pkl")
    return model, vectorizer

# ==========================================
# ANTARMUKA STREAMLIT
# ==========================================
st.title("Analisis Sentimen Ulasan Shopee COD")
st.write(
    "Aplikasi klasifikasi sentimen ulasan bahasa Indonesia (**Positif**, **Netral**, **Negatif**) "
    "menggunakan **TF-IDF + Logistic Regression**."
)

try:
    model, vectorizer = load_artifacts()
except Exception as e:
    st.error(
        "Gagal memuat file `sentiment_model.pkl` atau `tfidf_vectorizer.pkl`. "
        f"Pastikan kedua file berada di folder yang sama dengan `app.py`. Detail error: {e}"
    )
    st.stop()

contoh_pilihan = st.selectbox(
    "Atau pilih contoh ulasan cepat untuk dicoba:",
    [
        "-- Ketik ulasan sendiri di bawah --",
        "Kurirnya ramah banget dan pengiriman COD tepat waktu, barang sesuai pesanan!",
        "Barang lumayan bagus tapi kurir agak lama sampai ke rumah.",
        "Kecewa berat, kurir tidak mengantar ke rumah dan pesanan COD langsung dibatalkan sepihak!"
    ]
)

default_teks = "" if contoh_pilihan.startswith("--") else contoh_pilihan

ulasan_input = st.text_area(
    "Masukkan teks ulasan pengguna:",
    value=default_teks,
    height=130,
    placeholder="Contoh: Pelayanan COD mantap, pengantar ramah dan cepat sampai..."
)

if st.button("Prediksi Sentimen", type="primary", use_container_width=True):
    if not ulasan_input.strip():
        st.warning("Silakan masukkan teks ulasan terlebih dahulu.")
    else:
        teks_bersih = clean_text(ulasan_input)
        if not teks_bersih:
            st.warning("Teks tidak memiliki kata valid setelah tahap preprocessing.")
        else:
            fitur_tfidf = vectorizer.transform([teks_bersih])
            prediksi = model.predict(fitur_tfidf)[0]
            proba = model.predict_proba(fitur_tfidf)[0]
            kelas = list(model.classes_)

            if prediksi == "Positif":
                st.success(f"Hasil Prediksi Sentimen: **{prediksi}**")
            elif prediksi == "Negatif":
                st.error(f"Hasil Prediksi Sentimen: **{prediksi}**")
            else:
                st.info(f"Hasil Prediksi Sentimen: **{prediksi}**")

            st.caption(f"Hasil preprocessing teks: `{teks_bersih}`")

            df_proba = pd.DataFrame({
                "Sentimen": kelas,
                "Probabilitas (%)": [round(float(p) * 100, 2) for p in proba]
            }).sort_values("Probabilitas (%)", ascending=False)

            st.subheader("Distribusi Probabilitas Kelas")
            st.dataframe(df_proba, use_container_width=True, hide_index=True)
            st.bar_chart(df_proba.set_index("Sentimen")["Probabilitas (%)"])