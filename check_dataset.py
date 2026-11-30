
import os

dataset_path = "dataset/Audio_Speech_Actors_01-24"

total_files = 0
total_actors = 0

print("Memeriksa dataset...\n")

for actor in sorted(os.listdir(dataset_path)):

    actor_path = os.path.join(
        dataset_path,
        actor
    )

    if os.path.isdir(actor_path):

        wav_files = [
            file for file in os.listdir(actor_path)
            if file.endswith(".wav")
        ]

        total_files += len(wav_files)
        total_actors += 1

        print(
            actor,
            ":",
            len(wav_files),
            "file audio"
        )

print("\n========================")
print("Total aktor:", total_actors)
print("Total file WAV:", total_files)
print("========================")
