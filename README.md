# Auralyze

Auralyze to aplikacja internetowa służąca do analizy sygnałów audio oraz klasyfikacji gatunków muzycznych. Projekt został zrealizowany w ramach pracy dyplomowej.

Aplikacja wykorzystuje trzy modele klasyfikacyjne:
- Random Forest,
- Gradient Boosting,
- konwolucyjno-rekurencyjną sieć neuronową CRNN.

Modele umożliwiają klasyfikację nagrań do jednej z czterech klas:
- classical,
- hiphop,
- jazz,
- rock.

## Funkcjonalności

Aplikacja umożliwia:
- wczytywanie plików audio w formatach WAV i MP3,
- ekstrakcję cech akustycznych z wykorzystaniem biblioteki Librosa,
- klasyfikację gatunku muzycznego za pomocą modeli Random Forest i Gradient Boosting,
- klasyfikację z wykorzystaniem modelu CRNN opartego na mel-spektrogramach,
- prezentację przewidywanego gatunku muzycznego,
- prezentację trzech klas o najwyższym prawdopodobieństwie (Top-3),
- graficzną prezentację rozkładu prawdopodobieństwa,
- integrację ze Spotify Web API w celu wyświetlania utworów zapisanych w bibliotece użytkownika.

## Wykorzystane technologie

- Python
- Streamlit
- Librosa
- scikit-learn
- TensorFlow / Keras
- Pandas
- NumPy
- Altair
- Spotipy

## Instalacja

Wymagane biblioteki można zainstalować za pomocą polecenia:

```bash
pip install -r requirements.txt
```

## Uruchomienie aplikacji

Aplikację można uruchomić za pomocą polecenia:

```bash
streamlit run main.py
```

Po uruchomieniu aplikacji użytkownik może przesłać własny plik WAV lub MP3 i wybrać jeden z dostępnych modeli klasyfikacyjnych.

## Konfiguracja Spotify

Integracja ze Spotify wymaga danych dostępowych do Spotify Web API.

W głównym katalogu projektu należy utworzyć plik `.env` zawierający:

```text
SPOTIFY_CLIENT_ID=your_client_id
SPOTIFY_CLIENT_SECRET=your_client_secret
```

Plik `.env` nie jest przechowywany w repozytorium ze względów bezpieczeństwa.

Spotify Web API służy w aplikacji do wyświetlania zapisanych utworów oraz ich metadanych. Klasyfikacja gatunku muzycznego wykonywana jest na podstawie lokalnie przesłanego pliku audio.

## Dane i modele

Modele zostały przygotowane dla czterech gatunków muzycznych: classical, hiphop, jazz oraz rock.

Oryginalne pliki audio wykorzystane podczas przygotowania zbioru danych i trenowania modeli nie są przechowywane w repozytorium. Repozytorium zawiera wytrenowane modele, dzięki czemu do uruchomienia aplikacji i przeprowadzenia klasyfikacji nowych plików audio nie jest wymagany oryginalny zbiór nagrań treningowych.

## Struktura projektu

Najważniejsze elementy projektu:

- `main.py` – główny moduł aplikacji i interfejs użytkownika,
- `extractor.py` – ekstrakcja cech akustycznych,
- `model.py` – obsługa klasycznych modeli klasyfikacyjnych,
- `crnn_infer.py` – obsługa predykcji modelu CRNN,
- `train_model.py` – trenowanie i ewaluacja modeli Random Forest i Gradient Boosting,
- `crnn_train.py` – trenowanie i ewaluacja modelu CRNN,
- `spotify_connect.py` – integracja ze Spotify Web API,
- `models/` – zapisane modele klasyczne,
- `models_crnn/` – zapisany model CRNN oraz informacje o klasach,
- `reports/` – wyniki ewaluacji modeli.

## Autor

Projekt wykonany w ramach pracy dyplomowej.