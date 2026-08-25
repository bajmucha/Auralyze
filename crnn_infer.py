import os
import numpy as np
import librosa
import tensorflow as tf
import tempfile


MODEL_DIR = "models_crnn"
MODEL_PATH = os.path.join(MODEL_DIR, "crnn_model.keras")

SR = 22050
DURATION = 30
N_MELS = 128
HOP_LENGTH = 512
MAX_FRAMES = int((SR * DURATION) / HOP_LENGTH) + 1


class CRNNClassifier:
    """
    Klasa odpowiedzialna za obsługę modelu CRNN,
    przygotowanie mel-spektrogramu oraz wykonanie predykcji.
    """

    def __init__(
        self,
        model_path: str = MODEL_PATH,
        model_dir: str = MODEL_DIR,
        sr: int = SR,
        duration: int = DURATION,
        n_mels: int = N_MELS,
        hop_length: int = HOP_LENGTH
    ):
        self.model_path = model_path
        self.model_dir = model_dir
        self.sr = sr
        self.duration = duration
        self.n_mels = n_mels
        self.hop_length = hop_length
        self.max_frames = int((sr * duration) / hop_length) + 1

        self.model, self.class_names = self._load_model()

    def _load_model(self):
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(
                f"Nie znaleziono modelu: {self.model_path}"
            )

        model = tf.keras.models.load_model(self.model_path)

        class_txt = os.path.join(
            self.model_dir,
            "class_names.txt"
        )

        if os.path.exists(class_txt):
            with open(class_txt, "r", encoding="utf-8") as f:
                class_names = [
                    line.strip()
                    for line in f
                    if line.strip()
                ]
            return model, class_names

        class_npy = os.path.join(
            self.model_dir,
            "classes.npy"
        )

        if os.path.exists(class_npy):
            class_names = np.load(
                class_npy,
                allow_pickle=True
            ).tolist()

            class_names = [
                str(c)
                for c in class_names
            ]

            return model, class_names

        raise FileNotFoundError(
            "Nie znaleziono class_names.txt ani classes.npy "
            "w models_crnn/"
        )

    def _mel_from_bytes(self, audio_bytes: bytes) -> np.ndarray:
        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".wav"
        ) as tmp:
            tmp.write(audio_bytes)
            tmp_path = tmp.name

        y, sr = librosa.load(
            tmp_path,
            sr=self.sr,
            duration=self.duration
        )

        mel = librosa.feature.melspectrogram(
            y=y,
            sr=sr,
            n_mels=self.n_mels,
            hop_length=self.hop_length
        )

        mel = librosa.power_to_db(
            mel,
            ref=np.max
        )

        if mel.shape[1] < self.max_frames:
            pad = self.max_frames - mel.shape[1]

            mel = np.pad(
                mel,
                ((0, 0), (0, pad)),
                mode="constant"
            )
        else:
            mel = mel[:, :self.max_frames]

        mel = (
            mel - mel.mean()
        ) / (
            mel.std() + 1e-6
        )

        mel = mel.astype(np.float32)

        return mel[..., np.newaxis]

    def predict_proba(self, audio_bytes: bytes):
        mel = self._mel_from_bytes(audio_bytes)
        x = np.expand_dims(mel, axis=0)

        probs = self.model.predict(
            x,
            verbose=0
        )[0]

        probs = probs / (
            np.sum(probs) + 1e-9
        )

        idx = int(np.argmax(probs))

        pred = (
            self.class_names[idx]
            if idx < len(self.class_names)
            else str(idx)
        )

        proba_dict = {
            self.class_names[i]: float(probs[i])
            for i in range(
                min(
                    len(self.class_names),
                    len(probs)
                )
            )
        }

        return pred, proba_dict


# =========================================================
# Funkcje zachowane dla zgodności z istniejącym kodem
# =========================================================

_default_crnn_classifier = None


def load_crnn():
    global _default_crnn_classifier

    if _default_crnn_classifier is None:
        _default_crnn_classifier = CRNNClassifier()

    return (
        _default_crnn_classifier.model,
        _default_crnn_classifier.class_names
    )


def _mel_from_bytes(audio_bytes: bytes) -> np.ndarray:
    global _default_crnn_classifier

    if _default_crnn_classifier is None:
        _default_crnn_classifier = CRNNClassifier()

    return _default_crnn_classifier._mel_from_bytes(
        audio_bytes
    )


def predict_crnn_proba(
    model,
    class_names,
    audio_bytes: bytes
):
    mel = _mel_from_bytes(audio_bytes)
    x = np.expand_dims(mel, axis=0)

    probs = model.predict(
        x,
        verbose=0
    )[0]

    probs = probs / (
        np.sum(probs) + 1e-9
    )

    idx = int(np.argmax(probs))

    pred = (
        class_names[idx]
        if idx < len(class_names)
        else str(idx)
    )

    proba_dict = {
        class_names[i]: float(probs[i])
        for i in range(
            min(
                len(class_names),
                len(probs)
            )
        )
    }

    return pred, proba_dict