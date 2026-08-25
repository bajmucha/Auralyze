import librosa
import numpy as np
import tempfile
import requests


class AudioFeatureExtractor:
    """
    Klasa odpowiedzialna za wczytywanie plików audio
    oraz ekstrakcję cech akustycznych.
    """

    def __init__(self, duration: int = 30):
        self.duration = duration

    def _extract_features_from_path(self, file_path: str) -> dict:
        """
        Wczytuje plik audio z dysku i wylicza cechy akustyczne.
        """

        # Wczytanie audio – maksymalnie 30 sekund,
        # z zachowaniem oryginalnej częstotliwości próbkowania
        y, sr = librosa.load(
            path=file_path,
            sr=None,
            duration=self.duration
        )

        # Wyliczanie cech akustycznych
        zcr = librosa.feature.zero_crossing_rate(y=y)
        chroma = librosa.feature.chroma_stft(y=y, sr=sr)
        centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
        bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)
        rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)

        # Agregacja cech
        features = {
            "zcr_mean": float(np.mean(zcr)),
            "zcr_std": float(np.std(zcr)),

            "chroma_mean": float(np.mean(chroma)),
            "chroma_std": float(np.std(chroma)),

            "centroid_mean": float(np.mean(centroid)),
            "centroid_std": float(np.std(centroid)),

            "bandwidth_mean": float(np.mean(bandwidth)),
            "bandwidth_std": float(np.std(bandwidth)),

            "rolloff_mean": float(np.mean(rolloff)),
            "rolloff_std": float(np.std(rolloff)),

            "mfcc_mean": float(np.mean(mfcc)),
            "mfcc_std": float(np.std(mfcc)),
        }

        return features

    def extract_from_file(self, file_obj) -> dict:
        """
        Ekstrakcja cech z lokalnego pliku audio.

        Obsługiwane są:
        - obiekt UploadedFile ze Streamlit,
        - ścieżka do pliku.
        """

        if hasattr(file_obj, "read"):
            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=".wav"
            ) as tmp:
                tmp.write(file_obj.read())
                file_path = tmp.name
        else:
            file_path = file_obj

        return self._extract_features_from_path(file_path)

    def load_audio_from_url(self, url: str) -> str:
        """
        Pobiera plik audio z adresu URL
        i zapisuje go jako plik tymczasowy.
        """

        response = requests.get(url)
        response.raise_for_status()

        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".mp3"
        ) as tmp:
            tmp.write(response.content)
            return tmp.name

    def extract_from_url(self, url: str) -> dict:
        """
        Pobiera plik audio z adresu URL
        i wykonuje ekstrakcję cech akustycznych.
        """

        file_path = self.load_audio_from_url(url)
        return self._extract_features_from_path(file_path)


# =========================================================
# Zgodność z istniejącymi skryptami
# =========================================================

_default_extractor = AudioFeatureExtractor()


def _extract_features_from_path(file_path: str) -> dict:
    return _default_extractor._extract_features_from_path(file_path)


def extract_features_from_file(file_obj) -> dict:
    return _default_extractor.extract_from_file(file_obj)


def load_audio_from_url(url: str) -> str:
    return _default_extractor.load_audio_from_url(url)


def extract_features_from_url(url: str) -> dict:
    return _default_extractor.extract_from_url(url)