"""
Aplikasi Klasifikasi Emosi dari Suara (RAVDESS)
Proyek UAS Machine Learning 2026

Cara menjalankan:
    py -m pip install streamlit librosa scikit-learn joblib matplotlib pandas soundfile
    py -m streamlit run app.py

File yang dibutuhkan di folder yang sama:
    emotion_model.joblib            (hasil notebook)
    .streamlit/config.toml          (tema gelap, disarankan)
"""
import hashlib
import io
import math
from pathlib import Path

import joblib
import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.colors import LinearSegmentedColormap

MODEL_FILE = Path(__file__).parent / "emotion_model.joblib"
APP_NAME = "EmoSuara"

EMOJI = {"netral": "😐", "tenang": "😌", "senang": "😄", "sedih": "😢",
         "marah": "😠", "takut": "😨", "jijik": "🤢", "terkejut": "😲"}

# Palet (ungu gelap dengan aksen magenta dan oranye)
BG        = "#07050F"
LAVENDER  = "#A78BFA"
MAGENTA   = "#C026D3"
ORANGE    = "#FB923C"
MUTED     = "#9B8FC4"
SPEC_CMAP = LinearSegmentedColormap.from_list(
    "violet_fire", [BG, "#2E1065", "#6D28D9", MAGENTA, ORANGE])

st.set_page_config(page_title="Klasifikasi Emosi dari Suara", page_icon="🎙️",
                   layout="wide", initial_sidebar_state="collapsed")


# ---------------------------------------------------------------------------
# Gaya (CSS)
# ---------------------------------------------------------------------------
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"], .stApp, button, input, textarea {
  font-family: 'Manrope', 'Segoe UI', sans-serif !important;
}
.stApp {
  background:
    radial-gradient(ellipse 70% 30% at 50% 0%, rgba(124,58,237,0.38), rgba(124,58,237,0) 70%),
    radial-gradient(ellipse 45% 25% at 100% 45%, rgba(192,38,211,0.12), rgba(192,38,211,0) 70%),
    #07050F;
  color: #F1ECFF;
}
[data-testid="stMain"], .main { overflow-x: hidden; }
[data-testid="stHeader"] { background: transparent; }
.stAppDeployButton { display: none !important; }
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"], [data-testid="collapsedControl"] { display: none !important; }
.block-container { padding-top: 1.4rem; max-width: 1000px; }
h1, h2, h3 { color: #fff; }
a { color: inherit; }

/* Navbar */
.topnav { display: grid; grid-template-columns: 1fr auto 1fr; align-items: center; padding: 4px 2px; }
.logo { display: flex; align-items: center; gap: 10px; font-weight: 800; color: #fff; font-size: 1.08rem; }
.logo-mark { width: 30px; height: 30px; border-radius: 50%; display: grid; place-items: center;
  background: linear-gradient(135deg, #7C3AED, #C026D3); font-size: 0.85rem; box-shadow: 0 0 16px rgba(124,58,237,0.6); }
.nav-pill { display: flex; gap: 4px; padding: 5px; border-radius: 999px;
  background: rgba(124,58,237,0.12); border: 1px solid rgba(167,139,250,0.28); }
.nav-pill a { padding: 7px 18px; border-radius: 999px; color: #D2C6F7 !important;
  text-decoration: none !important; font-size: 0.88rem; font-weight: 600; }
.nav-pill a.active { background: rgba(124,58,237,0.55); color: #fff !important; box-shadow: 0 0 14px rgba(124,58,237,0.5); }
@media (max-width: 760px) { .nav-pill { display: none; } }

/* Hero + busur cahaya (memudar lembut di ujung dan bawah) */
.hero { position: relative; text-align: center; padding-top: 56px; margin-bottom: 0.6rem; }
.arc { position: absolute; top: 0; left: 50%; width: 100vw; height: 420px; transform: translateX(-50%);
  border-radius: 50%; border-top: 2px solid rgba(233,225,255,0.95);
  box-shadow: inset 0 26px 70px -24px rgba(139,92,246,0.75), inset 0 3px 14px -2px rgba(196,181,253,0.55);
  background: radial-gradient(ellipse 55% 60% at 50% 0%, rgba(124,58,237,0.26), rgba(124,58,237,0) 75%);
  -webkit-mask-image: radial-gradient(ellipse 52% 100% at 50% 0%, #000 0%, rgba(0,0,0,0.92) 30%, rgba(0,0,0,0.35) 58%, transparent 80%);
  mask-image: radial-gradient(ellipse 52% 100% at 50% 0%, #000 0%, rgba(0,0,0,0.92) 30%, rgba(0,0,0,0.35) 58%, transparent 80%);
  pointer-events: none; z-index: 0; }
.arc-glow { position: absolute; top: -34px; left: 50%; width: 62vw; height: 150px; transform: translateX(-50%);
  background: radial-gradient(ellipse 50% 50% at 50% 60%, rgba(139,92,246,0.55), rgba(124,58,237,0) 72%);
  filter: blur(18px); pointer-events: none; z-index: 0; }
.hero > *:not(.arc):not(.arc-glow) { position: relative; z-index: 1; }
.badge { display: inline-block; padding: 6px 14px; border-radius: 999px;
  background: rgba(124,58,237,0.16); border: 1px solid rgba(167,139,250,0.35);
  color: #C9B8FF; font-size: 0.78rem; font-weight: 600; letter-spacing: .02em; }
.hero h1 { font-size: 3rem; line-height: 1.1; font-weight: 800; margin: 16px 0 12px 0;
  background: linear-gradient(180deg, #FFFFFF 30%, #B9A2FF 100%);
  -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
.hero p { color: #A99BD6; font-size: 0.98rem; margin: 0 auto; max-width: 520px; }
.cta-row { display: flex; gap: 12px; justify-content: center; margin: 22px 0 8px 0; }
.btn { padding: 11px 24px; border-radius: 999px; font-size: 0.92rem; font-weight: 700;
  text-decoration: none !important; display: inline-block; }
.btn-primary { background: linear-gradient(135deg, #7C3AED, #9F5BFF); color: #fff !important;
  box-shadow: 0 0 22px rgba(124,58,237,0.55); }
.btn-ghost { border: 1px solid rgba(221,209,255,0.5); color: #E9E1FF !important; background: rgba(124,58,237,0.08); }
.wave-wrap { margin: 18px auto 6px auto; max-width: 560px; }

/* Judul bagian */
.section-title { text-align: center; font-size: 1.6rem; font-weight: 800; color: #fff; margin: 34px 0 4px 0; }
.section-sub { text-align: center; color: #A99BD6; font-size: 0.92rem; margin-bottom: 16px; }

/* Tab (pill) */
.stTabs [role="tablist"], div[data-baseweb="tab-list"] {
  gap: 8px; background: rgba(124,58,237,0.08); padding: 5px; border-radius: 999px;
  border: 1px solid rgba(139,92,246,0.22); width: fit-content; margin: 0 auto 14px auto;
}
.stTabs button[role="tab"], button[data-baseweb="tab"] {
  border-radius: 999px !important; padding: 6px 18px !important; height: auto !important;
  color: #B7A9E4 !important; background: transparent !important;
}
.stTabs button[role="tab"][aria-selected="true"], button[data-baseweb="tab"][aria-selected="true"] {
  background: linear-gradient(135deg, #7C3AED, #9F5BFF) !important; color: #fff !important;
  box-shadow: 0 0 18px rgba(124,58,237,0.55);
}
.stTabs button[role="tab"] p { color: inherit !important; }
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] { display: none !important; background: transparent !important; }

.stTabs [data-baseweb="tab-list"] { overflow: visible !important; }
.stTabs button[role="tab"], .stTabs [data-testid="stTab"] {
  border: none !important; outline: none !important; box-shadow: none !important;
  white-space: nowrap; padding: 8px 22px !important; border-radius: 999px !important; }
.stTabs button[role="tab"]:focus, .stTabs button[role="tab"]:focus-visible { outline: none !important; box-shadow: none !important; }
.stTabs button[role="tab"][aria-selected="true"] {
  background: linear-gradient(135deg, #7C3AED, #9F5BFF) !important; color: #fff !important;
  box-shadow: 0 0 18px rgba(124,58,237,0.55) !important; }

/* Uploader dan perekam */
[data-testid="stFileUploaderDropzone"], [data-testid="stAudioInput"] > div {
  background: rgba(124,58,237,0.07) !important;
  border: 1px dashed rgba(167,139,250,0.45) !important; border-radius: 18px !important;
}
[data-testid="stFileUploaderDropzone"] button {
  border-radius: 999px !important; border: 1px solid rgba(167,139,250,0.5) !important;
  background: rgba(124,58,237,0.2) !important; color: #fff !important;
}
[data-testid="stAlert"] { background: rgba(124,58,237,0.10) !important; border: 1px solid rgba(139,92,246,0.28);
  border-radius: 16px; }

/* Kartu hasil */
.result-card { position: relative; overflow: hidden; text-align: center;
  background: linear-gradient(160deg, rgba(124,58,237,0.30), rgba(18,12,36,0.85) 60%);
  border: 1px solid rgba(167,139,250,0.32); border-radius: 24px;
  padding: 28px 18px 24px 18px; margin: 14px 0 18px 0; }
.result-card::before { content: ""; position: absolute; top: -60px; right: -40px; width: 220px; height: 160px;
  background: radial-gradient(closest-side, rgba(255,255,255,0.22), rgba(255,255,255,0)); transform: rotate(-20deg); }
.result-tag { color: #B7A9E4; font-size: 0.8rem; font-weight: 600; letter-spacing: .08em; text-transform: uppercase; }
.result-emoji { font-size: 4.2rem; line-height: 1.2; filter: drop-shadow(0 0 22px rgba(167,139,250,0.7)); }
.result-label { font-size: 2.3rem; font-weight: 800; margin-top: 2px;
  background: linear-gradient(90deg, #FFFFFF, #C9B8FF); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
.result-conf { display: inline-block; margin-top: 10px; padding: 6px 16px; border-radius: 999px;
  background: rgba(124,58,237,0.25); border: 1px solid rgba(167,139,250,0.4);
  color: #E4DBFF; font-size: 0.9rem; font-weight: 600; }

/* Kartu umum */
.glass { background: rgba(18,12,36,0.72); border: 1px solid rgba(139,92,246,0.22);
  border-radius: 20px; padding: 18px 20px; margin-bottom: 16px; }
.glass h3 { margin: 0 0 12px 0; font-size: 1.02rem; font-weight: 700; color: #fff; }

.chart-title { font-size: 1.02rem; font-weight: 700; color: #fff; margin: 22px 0 4px 2px; }

/* Bar probabilitas */
.prow { display: flex; align-items: center; gap: 10px; margin: 7px 0; }
.plabel { width: 110px; font-size: 0.88rem; color: #CFC3F5; }
.ptrack { flex: 1; height: 12px; border-radius: 999px; background: rgba(124,58,237,0.12); overflow: hidden; }
.pfill { height: 100%; border-radius: 999px; background: linear-gradient(90deg, #5B21B6, #8B5CF6); }
.prow.top .pfill { background: linear-gradient(90deg, #7C3AED, #C026D3, #FB923C); box-shadow: 0 0 14px rgba(192,38,211,0.6); }
.prow.top .plabel { color: #fff; font-weight: 700; }
.pval { width: 54px; text-align: right; font-size: 0.85rem; color: #B7A9E4; }
.prow.top .pval { color: #fff; font-weight: 700; }

/* Bagian Tentang (kartu bergaya fitur) */
.about-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; margin-top: 6px; }
@media (max-width: 860px) { .about-grid { grid-template-columns: 1fr; } }
.fcard { position: relative; overflow: hidden; border-radius: 20px; padding: 20px 20px 18px 20px;
  background: linear-gradient(160deg, rgba(124,58,237,0.26), rgba(14,9,30,0.92) 62%);
  border: 1px solid rgba(139,92,246,0.25); color: #D9CFFA; font-size: 0.9rem; line-height: 1.6; }
.fcard::after { content: ""; position: absolute; top: -50px; right: -30px; width: 200px; height: 130px;
  background: radial-gradient(closest-side, rgba(255,255,255,0.16), rgba(255,255,255,0)); transform: rotate(-22deg); pointer-events: none; }
.fcard h4 { margin: 0 0 8px 0; font-size: 1rem; font-weight: 700; color: #fff; }
.fcard b { color: #fff; }
.chips { display: flex; flex-wrap: wrap; gap: 6px; }
.chip { padding: 4px 12px; border-radius: 999px; background: rgba(124,58,237,0.22);
  border: 1px solid rgba(167,139,250,0.3); font-size: 0.82rem; color: #EDE7FF; }

.footer { text-align: center; color: #6F639A; font-size: 0.78rem; margin: 30px 0 8px 0; }
</style>
"""


def nav_html():
    return (
        '<div class="topnav">'
        f'<div class="logo"><span class="logo-mark">🎙️</span>{APP_NAME}</div>'
        '<div class="nav-pill">'
        '<a class="active" href="#beranda" target="_self">Beranda</a>'
        '<a href="#coba" target="_self">Coba</a>'
        '<a href="#tentang" target="_self">Tentang</a>'
        '</div>'
        '<div></div>'
        '</div>'
    )


def wave_svg(n=57, w=520, h=110):
    """Ilustrasi gelombang suara dengan lingkaran mikrofon bercahaya di tengah."""
    mid, gap = h / 2, w / n
    bars = []
    for i in range(n):
        env = math.exp(-(((i - n / 2) / (n / 3.2)) ** 2))
        bh = 6 + 52 * env * (0.55 + 0.45 * abs(math.sin(i * 0.9)))
        x = i * gap + gap / 2
        bars.append(f'<rect x="{x - 1.6:.1f}" y="{mid - bh / 2:.1f}" width="3.2" height="{bh:.1f}" '
                    f'rx="1.6" fill="url(#g)" opacity="{0.35 + 0.65 * env:.2f}"/>')
    cx = w / 2
    return (
        f'<svg viewBox="0 0 {w} {h}" width="100%" xmlns="http://www.w3.org/2000/svg">'
        '<defs>'
        '<linearGradient id="g" x1="0" y1="0" x2="0" y2="1">'
        '<stop offset="0" stop-color="#C4B5FD"/><stop offset="1" stop-color="#7C3AED"/></linearGradient>'
        '<radialGradient id="glow"><stop offset="0" stop-color="#A78BFA" stop-opacity="0.95"/>'
        '<stop offset="0.45" stop-color="#7C3AED" stop-opacity="0.45"/>'
        '<stop offset="1" stop-color="#7C3AED" stop-opacity="0"/></radialGradient>'
        '</defs>'
        + "".join(bars) +
        f'<circle cx="{cx}" cy="{mid}" r="46" fill="url(#glow)"/>'
        f'<circle cx="{cx}" cy="{mid}" r="22" fill="#8B5CF6" stroke="#DDD1FF" stroke-opacity="0.7"/>'
        f'<rect x="{cx - 5}" y="{mid - 12}" width="10" height="17" rx="5" fill="#fff"/>'
        f'<path d="M{cx - 9} {mid + 1} a9 9 0 0 0 18 0" fill="none" stroke="#fff" stroke-width="2" stroke-linecap="round"/>'
        f'<line x1="{cx}" y1="{mid + 10}" x2="{cx}" y2="{mid + 15}" stroke="#fff" stroke-width="2" stroke-linecap="round"/>'
        '</svg>'
    )


def hero_html():
    return (
        '<div class="hero" id="beranda">'
        '<div class="arc-glow"></div><div class="arc"></div>'
        '<span class="badge">🎙️ Speech Emotion Recognition</span>'
        '<h1>Klasifikasi Emosi<br>dari Suara</h1>'
        '<p>Unggah atau rekam suaramu, lalu model akan menebak emosi yang terdengar '
        'dari 8 kelas: netral, tenang, senang, sedih, marah, takut, jijik, dan terkejut.</p>'
        '<div class="cta-row">'
        '<a class="btn btn-primary" href="#coba" target="_self">Mulai Coba →</a>'
        '</div>'
        f'<div class="wave-wrap">{wave_svg()}</div>'
        '</div>'
    )


def bars_html(probs):
    rows = []
    for i, (label, p) in enumerate(probs.items()):
        cls = "prow top" if i == 0 else "prow"
        pct = max(p * 100, 0.6)
        rows.append(f'<div class="{cls}"><div class="plabel">{EMOJI.get(label, "")} {label.capitalize()}</div>'
                    f'<div class="ptrack"><div class="pfill" style="width:{pct:.1f}%"></div></div>'
                    f'<div class="pval">{p * 100:.1f}%</div></div>')
    return "".join(rows)


def about_html(bundle):
    chips = "".join(f'<span class="chip">{EMOJI.get(c, "")} {c}</span>' for c in bundle["classes"])
    return (
        '<div class="section-title" id="tentang">Tentang aplikasi</div>'
        '<div class="section-sub">Ringkasan model, data, dan batasan yang perlu diketahui.</div>'
        '<div class="about-grid">'
        '<div class="fcard"><h4>Model dan data</h4>'
        f'<b>Model:</b> {bundle["model_name"]}<br>'
        f'<b>Fitur:</b> {bundle["n_features"]} dimensi (MFCC, chroma, spectral contrast, ZCR, RMS)<br>'
        '<b>Dataset:</b> RAVDESS speech, 1.440 klip, 24 aktor</div>'
        f'<div class="fcard"><h4>8 kelas emosi</h4><div class="chips">{chips}</div></div>'
        '<div class="fcard"><h4>Keterbatasan</h4>'
        'Model dilatih pada suara aktor berbahasa Inggris dengan akting emosi. '
        'Pada bahasa Indonesia atau suara sehari-hari, akurasinya bisa lebih rendah.</div>'
        '</div>'
    )


# ---------------------------------------------------------------------------
# Model dan ekstraksi fitur (HARUS sama persis dengan notebook)
# ---------------------------------------------------------------------------
@st.cache_resource
def load_bundle():
    return joblib.load(MODEL_FILE)


def extract_features(y, sr, top_db, n_mfcc):
    """Terima sinyal audio mono, kembalikan vektor 63 fitur."""
    y, _ = librosa.effects.trim(y, top_db=top_db)       # buang hening awal/akhir
    if len(y) < 2048:                                    # jaga-jaga kalau terlalu pendek
        y = np.pad(y, (0, 2048 - len(y)))

    mfcc     = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    chroma   = librosa.feature.chroma_stft(y=y, sr=sr)
    contrast = librosa.feature.spectral_contrast(y=y, sr=sr, fmin=100.0)
    zcr      = librosa.feature.zero_crossing_rate(y)
    rms      = librosa.feature.rms(y=y)

    return np.concatenate([
        mfcc.mean(axis=1), mfcc.std(axis=1),             # 20 + 20
        chroma.mean(axis=1),                             # 12
        contrast.mean(axis=1),                           # 7
        [zcr.mean(), zcr.std(), rms.mean(), rms.std()],  # 4
    ])


def load_audio(audio_bytes, sr):
    y, _ = librosa.load(io.BytesIO(audio_bytes), sr=sr, mono=True)   # mono + resample
    return y


def predict(y, bundle):
    feat = extract_features(y, bundle["sr"], bundle["top_db"], bundle["n_mfcc"]).reshape(1, -1)
    proba = bundle["model"].predict_proba(feat)[0]
    return pd.Series(proba, index=bundle["classes"]).sort_values(ascending=False)


# ---------------------------------------------------------------------------
# Visualisasi (transparan, gaya gelap)
# ---------------------------------------------------------------------------
def style_axes(fig, ax):
    fig.patch.set_alpha(0)
    ax.set_facecolor("none")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.xaxis.label.set_color(MUTED)
    ax.yaxis.label.set_color(MUTED)


def plot_waveform(y, sr):
    fig, ax = plt.subplots(figsize=(7, 2.3))
    librosa.display.waveshow(y, sr=sr, ax=ax, color=LAVENDER, alpha=0.95)
    style_axes(fig, ax)
    ax.set_xlabel("Waktu (detik)")
    ax.set_ylabel("Amplitudo")
    ax.grid(axis="y", color=MUTED, alpha=0.12)
    fig.tight_layout()
    return fig


def plot_mel(y, sr):
    S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
    S_db = librosa.power_to_db(S, ref=np.max)
    fig, ax = plt.subplots(figsize=(7, 3))
    img = librosa.display.specshow(S_db, sr=sr, x_axis="time", y_axis="mel", ax=ax, cmap=SPEC_CMAP)
    style_axes(fig, ax)
    cb = fig.colorbar(img, ax=ax, format="%+2.0f dB")
    cb.ax.tick_params(colors=MUTED, labelsize=8)
    cb.outline.set_visible(False)
    ax.set_xlabel("Waktu (detik)")
    fig.tight_layout()
    return fig


def pick_audio(up, rec):
    """Pakai audio yang paling baru berubah (unggahan atau rekaman), bukan salah satunya terus-menerus."""
    ss = st.session_state
    ss.setdefault("sig_up", None)
    ss.setdefault("sig_rec", None)
    ss.setdefault("active_src", None)

    up_bytes  = up.getvalue()  if up  is not None else None
    rec_bytes = rec.getvalue() if rec is not None else None
    sig_up  = hashlib.md5(up_bytes).hexdigest()  if up_bytes  else None
    sig_rec = hashlib.md5(rec_bytes).hexdigest() if rec_bytes else None

    if sig_up != ss["sig_up"]:
        ss["sig_up"] = sig_up
        if sig_up:
            ss["active_src"] = "up"
    if sig_rec != ss["sig_rec"]:
        ss["sig_rec"] = sig_rec
        if sig_rec:
            ss["active_src"] = "rec"

    if ss["active_src"] == "up" and up_bytes:
        return up_bytes, "file unggahan"
    if ss["active_src"] == "rec" and rec_bytes:
        return rec_bytes, "rekaman suara"
    if up_bytes:
        return up_bytes, "file unggahan"
    if rec_bytes:
        return rec_bytes, "rekaman suara"
    return None, None


def fig_to_png(fig):
    """Simpan figure matplotlib ke PNG transparan, lalu kembalikan buffer-nya."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", transparent=True, dpi=200, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf


def show_results(audio_bytes, bundle, source=""):
    try:
        y = load_audio(audio_bytes, bundle["sr"])
    except Exception as e:
        st.error(f"Audio tidak bisa dibaca: {e}")
        return

    duration = len(y) / bundle["sr"]
    if duration < 0.5:
        st.warning("Audio terlalu pendek (kurang dari 0,5 detik). Coba rekam atau unggah audio yang lebih panjang.")
        return

    st.audio(audio_bytes)
    st.caption(f"Sumber: {source} · Durasi: {duration:.2f} detik · sampling rate dipakai: {bundle['sr']} Hz")

    with st.spinner("Menganalisis suara..."):
        probs = predict(y, bundle)

    top_label = probs.index[0]
    st.markdown(
        '<div class="result-card">'
        '<div class="result-tag">Emosi terdeteksi</div>'
        f'<div class="result-emoji">{EMOJI.get(top_label, "")}</div>'
        f'<div class="result-label">{top_label.capitalize()}</div>'
        f'<div class="result-conf">Keyakinan model {probs.iloc[0] * 100:.1f}%</div>'
        '</div>',
        unsafe_allow_html=True,
    )
    if probs.iloc[0] < 0.4:
        st.caption("Keyakinan model rendah, jadi hasilnya kurang pasti.")

    st.markdown(f'<div class="glass"><h3>Probabilitas tiap emosi</h3>{bars_html(probs)}</div>',
                unsafe_allow_html=True)

    st.markdown('<div class="chart-title">Waveform</div>', unsafe_allow_html=True)
    st.image(fig_to_png(plot_waveform(y, bundle["sr"])))

    st.markdown('<div class="chart-title">Mel spectrogram</div>', unsafe_allow_html=True)
    st.image(fig_to_png(plot_mel(y, bundle["sr"])))


# ---------------------------------------------------------------------------
# Tampilan halaman
# ---------------------------------------------------------------------------
st.markdown(CSS, unsafe_allow_html=True)
st.markdown(nav_html(), unsafe_allow_html=True)
st.markdown(hero_html(), unsafe_allow_html=True)

if not MODEL_FILE.exists():
    st.error("File `emotion_model.joblib` tidak ditemukan. Jalankan notebook sampai bagian "
             "'Simpan model', lalu taruh file-nya di folder yang sama dengan `app.py`.")
    st.stop()

bundle = load_bundle()

st.markdown('<div class="section-title" id="coba">Coba sekarang</div>'
            '<div class="section-sub">Unggah file .wav atau rekam suaramu langsung.</div>',
            unsafe_allow_html=True)

tab_upload, tab_record = st.tabs(["📁 Unggah file", "🎤 Rekam suara"])

with tab_upload:
    up = st.file_uploader("Unggah file audio (.wav)", type=["wav"])

with tab_record:
    rec = st.audio_input("Klik untuk merekam, bicaralah beberapa detik dengan satu emosi")

audio_bytes, source = pick_audio(up, rec)

if audio_bytes is None:
    st.info("Unggah file .wav atau rekam suara dulu untuk melihat prediksi emosinya.")
else:
    show_results(audio_bytes, bundle, source)

st.markdown(about_html(bundle), unsafe_allow_html=True)
st.markdown('<div class="footer">Proyek UAS Machine Learning 2026 · RAVDESS · Streamlit</div>',
            unsafe_allow_html=True)