
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import librosa
import librosa.display

DATASET_PATH = "dataset/Audio_Speech_Actors_01-24"

emotion_labels = {
    "01": "Neutral",
    "02": "Calm",
    "03": "Happy",
    "04": "Sad",
    "05": "Angry",
    "06": "Fearful",
    "07": "Disgust",
    "08": "Surprised"
}

data = []

for actor in os.listdir(DATASET_PATH):

    actor_path = os.path.join(
        DATASET_PATH,
        actor
    )

    if not os.path.isdir(actor_path):
        continue

    for file in os.listdir(actor_path):

        if not file.endswith(".wav"):
            continue

        parts = file.split("-")

        emotion_code = parts[2]
        actor_id = parts[6].replace(".wav", "")

        data.append({
            "filename": file,
            "emotion": emotion_labels[emotion_code],
            "actor": actor_id
        })


df = pd.DataFrame(data)

print(df.head())
print("\nJumlah data:", len(df))


# Distribusi kelas
plt.figure(figsize=(10, 5))

sns.countplot(
    data=df,
    x="emotion",
    order=list(emotion_labels.values())
)

plt.title("Distribusi Dataset RAVDESS")
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig("results/class_distribution.png")
plt.show()


# Contoh audio
sample_file = os.path.join(
    DATASET_PATH,
    "Actor_01",
    "03-01-05-01-01-01-01.wav"
)

audio, sr = librosa.load(
    sample_file,
    sr=22050
)


# Waveform
plt.figure(figsize=(10, 3))

librosa.display.waveshow(
    audio,
    sr=sr
)

plt.title("Audio Waveform")
plt.xlabel("Time")
plt.ylabel("Amplitude")

plt.tight_layout()
plt.savefig("results/waveform.png")
plt.show()


# Mel Spectrogram
mel = librosa.feature.melspectrogram(
    y=audio,
    sr=sr,
    n_fft=2048,
    hop_length=512
)

mel_db = librosa.power_to_db(
    mel,
    ref=max
)

plt.figure(figsize=(10, 4))

librosa.display.specshow(
    mel_db,
    sr=sr,
    hop_length=512,
    x_axis="time",
    y_axis="mel"
)

plt.colorbar(format="%+2.0f dB")
plt.title("Mel Spectrogram")

plt.tight_layout()
plt.savefig("results/mel_spectrogram.png")
plt.show()
