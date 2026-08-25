import os
import numpy as np
import pandas as pd
import librosa
import tensorflow as tf

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import precision_score, recall_score, f1_score, classification_report
from sklearn.metrics import confusion_matrix


DATA_CSV = "data/audio_paths.csv"
MODEL_DIR = "models_crnn"
os.makedirs(MODEL_DIR, exist_ok=True)

#Parametry wejścia
SR = 22050
DURATION = 30
N_MELS = 128
HOP_LENGTH = 512
MAX_FRAMES = int((SR * DURATION) / HOP_LENGTH) + 1

EPOCHS = 15
BATCH_SIZE = 4 


def normalize_path(p: str) -> str:
    
    return os.path.normpath(p)

#Wczytanie audio do mel-spektogramu
def load_mel(path: str) -> np.ndarray:
    y, sr = librosa.load(path, sr=SR, duration=DURATION)
    mel = librosa.feature.melspectrogram(
        y=y, sr=sr, n_mels=N_MELS, hop_length=HOP_LENGTH
    )
    mel = librosa.power_to_db(mel, ref=np.max)

    #Padding / truncation
    if mel.shape[1] < MAX_FRAMES:
        pad = MAX_FRAMES - mel.shape[1]
        mel = np.pad(mel, ((0, 0), (0, pad)), mode="constant")
    else:
        mel = mel[:, :MAX_FRAMES]

    #Normalizacja
    mel = (mel - mel.mean()) / (mel.std() + 1e-6)
    return mel.astype(np.float32)


# ===== Load CSV =====
df = pd.read_csv(DATA_CSV)

if not {"path", "label"}.issubset(df.columns):
    raise ValueError("CSV musi zawierać kolumny: path,label")

paths = [normalize_path(p) for p in df["path"].tolist()]
labels = df["label"].tolist()

#Sprawdzenie czy pliki istnieją
missing = [p for p in paths if not os.path.isfile(p)]
if missing:
    raise FileNotFoundError("Nie znaleziono plików:\n" + "\n".join(missing[:10]))

# ===== Encode labels =====
le = LabelEncoder()
y = le.fit_transform(labels)
num_classes = len(le.classes_)

print("Klasy:", list(le.classes_))
print("Liczba próbek:", len(paths))

# ===== ZAPIS NAZW KLAS =====
class_names_txt = os.path.join(MODEL_DIR, "class_names.txt")
with open(class_names_txt, "w", encoding="utf-8") as f:
    for c in le.classes_:
        f.write(str(c) + "\n")

np.save(os.path.join(MODEL_DIR, "classes.npy"), le.classes_)

# ===== Extract features =====
X = np.stack([load_mel(p) for p in paths], axis=0)
X = X[..., np.newaxis]  # (N, n_mels, frames, 1)

# ===== Split: train/val/test =====
#60/20/20
X_train, X_tmp, y_train, y_tmp = train_test_split(
    X, y, test_size=0.4, random_state=42, stratify=y
)
X_val, X_test, y_val, y_test = train_test_split(
    X_tmp, y_tmp, test_size=0.5, random_state=42, stratify=y_tmp
)

print("X_train:", X_train.shape, "X_val:", X_val.shape, "X_test:", X_test.shape)

# ===== Build CRNN model =====
inp = tf.keras.Input(shape=(N_MELS, MAX_FRAMES, 1))

x = tf.keras.layers.Conv2D(16, (3, 3), activation="relu", padding="same")(inp)
x = tf.keras.layers.MaxPool2D((2, 2))(x)

x = tf.keras.layers.Conv2D(32, (3, 3), activation="relu", padding="same")(x)
x = tf.keras.layers.MaxPool2D((2, 2))(x)

# (batch, mel/4, frames/4, ch) -> (batch, frames/4, mel/4*ch)
x = tf.keras.layers.Permute((2, 1, 3))(x)
x = tf.keras.layers.Reshape((x.shape[1], x.shape[2] * x.shape[3]))(x)

x = tf.keras.layers.GRU(64, return_sequences=False)(x)
x = tf.keras.layers.Dense(64, activation="relu")(x)
out = tf.keras.layers.Dense(num_classes, activation="softmax")(x)

model = tf.keras.Model(inp, out)
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# ===== Train =====
history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE
)

# ===== Test =====
loss, acc = model.evaluate(X_test, y_test, verbose=0)
print("CRNN test accuracy:", acc)

# Predykcja
y_pred = model.predict(X_test, verbose=0)
y_pred = np.argmax(y_pred, axis=1)

# Metryki
precision = precision_score(y_test, y_pred, average="weighted")
recall = recall_score(y_test, y_pred, average="weighted")
f1 = f1_score(y_test, y_pred, average="weighted")

print("CRNN precision:", precision)
print("CRNN recall:", recall)
print("CRNN F1-score:", f1)

# Raport
report = classification_report(
    y_test,
    y_pred,
    target_names=le.classes_,
    digits=4
)

with open(
    os.path.join(MODEL_DIR, "crnn_classification_report.txt"),
    "w",
    encoding="utf-8"
) as f:
    f.write(report)

print("Zapisano raport CRNN.")

# ===== Save =====

# Macierz pomyłek
cm = confusion_matrix(y_test, y_pred)

cm_df = pd.DataFrame(
    cm,
    index=le.classes_,
    columns=le.classes_
)

cm_df.to_csv(
    os.path.join(MODEL_DIR, "crnn_confusion_matrix.csv"),
    encoding="utf-8"
)

print("Zapisano macierz pomyłek CRNN.")
