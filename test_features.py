
from src.features import extract_features

file_path = (
    "dataset/Audio_Speech_Actors_01-24/"
    "Actor_01/03-01-05-01-01-01-01.wav"
)

features = extract_features(file_path)

print("Jumlah fitur:", len(features))
print("Hasil fitur:")
print(features)
