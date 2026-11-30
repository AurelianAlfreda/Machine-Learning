import streamlit as st
import numpy as np
import pandas as pd
import librosa
import librosa.display
import matplotlib.pyplot as plt
import joblib
import tempfile
import os

def extract_features(audio_path):
    y, sr = librosa.load(audio_path, sr=22050, mono=True)
    y, _ = librosa.effects.trim(y, top_db=25)
    if len(y) == 0:
        raise ValueError("Audio kosong setelah trimming.")
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
    chroma = librosa.feature.chroma_stft(y=y, sr=sr)
    contrast = librosa.feature.spectral_contrast(y=y, sr=sr, n_bands=6)
    zcr = librosa.feature.zero_crossing_rate(y)
    rms = librosa.feature.rms(y=y)
    return np.concatenate([
        np.mean(mfcc, axis=1), np.std(mfcc, axis=1),
        np.mean(chroma, axis=1), np.mean(contrast, axis=1),
        [np.mean(zcr), np.std(zcr), np.mean(rms), np.std(rms)]
    ])

st.set_page_config(page_title="Voice Emotion Recognition", page_icon="🎙️", layout="wide")
st.sidebar.title("🎙️ Voice Emotion Recognition")
menu = st.sidebar.radio("Menu", ["Home", "Emotion Classification", "About"])

if menu == "Home":
    st.title("Voice Emotion Recognition")
    st.subheader("Klasifikasi Ekspresi Emosi dari Suara")
    st.write("Aplikasi Machine Learning untuk mengklasifikasikan ekspresi emosi berdasarkan karakteristik suara.")
    st.info("Upload file audio WAV pada menu Emotion Classification.")
    st.markdown("**Kelas:** Neutral, Calm, Happy, Sad, Angry, Fearful, Disgust, Surprised")

elif menu == "Emotion Classification":
    st.title("🎧 Emotion Classification")
    uploaded_file = st.file_uploader("Upload file audio WAV", type=["wav"])
    if uploaded_file is not None:
        st.audio(uploaded_file, format="audio/wav")
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
            tmp.write(uploaded_file.getvalue())
            temp_path = tmp.name
        try:
            audio, sr = librosa.load(temp_path, sr=22050, mono=True)
            st.subheader("Waveform")
            fig, ax = plt.subplots(figsize=(10,3))
            librosa.display.waveshow(audio, sr=sr, ax=ax)
            ax.set_xlabel("Time (seconds)"); ax.set_ylabel("Amplitude")
            st.pyplot(fig); plt.close(fig)

            st.subheader("Mel Spectrogram")
            mel = librosa.feature.melspectrogram(y=audio, sr=sr, n_mels=128)
            mel_db = librosa.power_to_db(mel, ref=np.max)
            fig, ax = plt.subplots(figsize=(10,4))
            librosa.display.specshow(mel_db, sr=sr, x_axis="time", y_axis="mel", ax=ax)
            st.pyplot(fig); plt.close(fig)

            model_path = "models/best_model.pkl"
            if not os.path.exists(model_path):
                st.error("Model belum tersedia. Jalankan notebook training terlebih dahulu.")
            else:
                model = joblib.load(model_path)
                feats = extract_features(temp_path).reshape(1, -1)
                predicted = model.predict(feats)[0]
                st.success(f"Prediksi ekspresi: **{predicted}**")
                if hasattr(model, "predict_proba"):
                    p = model.predict_proba(feats)[0]
                    p_df = pd.DataFrame({"Emosi": model.classes_, "Probabilitas": p})
                    p_df = p_df.sort_values("Probabilitas", ascending=False).set_index("Emosi")
                    st.subheader("Probabilitas prediksi")
                    st.bar_chart(p_df)
                    for label, value in p_df["Probabilitas"].items():
                        st.write(f"**{label}:** {value*100:.2f}%")
        except Exception as err:
            st.error(f"Terjadi kesalahan: {err}")
        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)

else:
    st.title("About Project")
    st.write("Klasifikasi ekspresi emosi dari suara menggunakan dataset RAVDESS Audio Speech.")
    st.markdown("""
    **Dataset:** RAVDESS Audio Speech

    **Features:** MFCC, Chroma, Spectral Contrast, ZCR, RMS

    **Models:** SVM, Random Forest, KNN

    **Metrics:** Accuracy, Macro F1, Confusion Matrix

    **Tools:** Python, Scikit-learn, Librosa, Streamlit
    """)
