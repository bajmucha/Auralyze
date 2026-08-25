import os
import pandas as pd

AUDIO_DIR = "data/audio" #Folder źródłowy
OUT = "data/audio_paths.csv" 

rows = []

for label in sorted(os.listdir(AUDIO_DIR)): #Przejście po gatunkach 
    lp = os.path.join(AUDIO_DIR, label)
    if not os.path.isdir(lp):
        continue             #Sprawdzenie czy to folder

    for fn in sorted(os.listdir(lp)):
        if fn.lower().endswith((".wav", ".mp3")):   #Wybór plików audio
            rows.append({"path": os.path.join(lp, fn), "label": label}) # Budowanie rekordu (path + label) 

df = pd.DataFrame(rows)
os.makedirs("data", exist_ok=True)
df.to_csv(OUT, index=False) # Zapis CSV

print(f"Zapisano {len(df)} wierszy do {OUT}")
