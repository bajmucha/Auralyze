import os
import pandas as pd
from extractor import extract_features_from_file

AUDIO_DIR = "data/audio"
OUTPUT_CSV = "data/features.csv"

rows = []

if not os.path.isdir(AUDIO_DIR):
    raise FileNotFoundError(
        f"Brak folderu {AUDIO_DIR}. Utwórz go i dodaj pliki audio w podfolderach gatunków."
    )

for label in sorted(os.listdir(AUDIO_DIR)): #Przejście po folderach (klasy)
    label_path = os.path.join(AUDIO_DIR, label)
    if not os.path.isdir(label_path):
        continue

    for filename in sorted(os.listdir(label_path)):
        if not filename.lower().endswith((".wav", ".mp3")):
            continue

        file_path = os.path.join(label_path, filename)
        print(f"Przetwarzanie: {file_path}")

        feats = extract_features_from_file(file_path) #Wywołanie ekstrakcji cech
        feats["label"] = label
        feats["file_name"] = filename 
        rows.append(feats)

if not rows:
    raise ValueError(
        "Nie znaleziono żadnych plików audio. Dodaj pliki .wav lub .mp3 do data/audio/<gatunek>/"
    )

df = pd.DataFrame(rows) #Budowa DataFrame

#Kolumny w czytelnej kolejności
cols = ["file_name"] + [c for c in df.columns if c not in ("file_name", "label")] + ["label"]
df = df[cols]

os.makedirs("data", exist_ok=True)
df.to_csv(OUTPUT_CSV, index=False)

print(f"Zapisano {len(df)} wierszy do {OUTPUT_CSV}")
print("Kolumny:", list(df.columns))
