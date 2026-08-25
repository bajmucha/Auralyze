import streamlit as st
import pandas as pd
import altair as alt

from spotify_connect import get_saved_tracks
from extractor import AudioFeatureExtractor
from model import ClassicalClassifier
from crnn_infer import CRNNClassifier


# =========================================================
# Page config
# =========================================================

st.set_page_config(
    page_title="Auralyze",
    layout="wide",
    initial_sidebar_state="expanded",
)


# =========================================================
# UI CSS
# =========================================================

st.markdown(
    """
    <style>
    .stApp {
        background:
            radial-gradient(
                1200px 600px at 15% 10%,
                rgba(120, 86, 255, 0.22),
                transparent 55%
            ),
            radial-gradient(
                900px 500px at 85% 15%,
                rgba(0, 200, 255, 0.16),
                transparent 55%
            ),
            linear-gradient(
                180deg,
                #0b1020 0%,
                #070a12 100%
            );
    }

    .block-container {
        padding-top: 1.6rem;
        padding-bottom: 2.6rem;
        max-width: 1240px;
    }

    footer {
        visibility: hidden;
    }

    #MainMenu {
        visibility: hidden;
    }

    h1, h2, h3 {
        letter-spacing: -0.4px;
    }

    .hero-title {
        font-weight: 900;
        font-size: 2.3rem;
        margin-bottom: 0.15rem;
    }

    .hero-subtitle {
        opacity: 0.85;
        font-size: 1.05rem;
        max-width: 900px;
    }

    .glass {
        background: rgba(255,255,255,0.04);
        border: 1px solid rgba(255,255,255,0.10);
        border-radius: 20px;
        padding: 18px 18px 14px 18px;
        box-shadow: 0 14px 45px rgba(0,0,0,0.35);
        backdrop-filter: blur(10px);
    }

    section[data-testid="stSidebar"] {
        background: rgba(255,255,255,0.02);
        border-right: 1px solid rgba(255,255,255,0.08);
    }

    section[data-testid="stSidebar"] .block-container {
        padding-top: 1.2rem;
    }

    div[data-baseweb="select"] > div {
        border-radius: 14px;
        background-color: rgba(255,255,255,0.04);
        border: 1px solid rgba(255,255,255,0.12);
    }

    div[role="radiogroup"] {
        padding: 10px 12px;
        border-radius: 14px;
        background: rgba(255,255,255,0.03);
        border: 1px solid rgba(255,255,255,0.09);
    }

    .stAlert > div {
        border-radius: 16px;
    }

    pre {
        background-color: rgba(0,0,0,0.35);
        border-radius: 16px;
        border: 1px solid rgba(255,255,255,0.08);
        padding: 14px;
    }

    [data-testid="stDataFrame"] {
        border-radius: 16px;
        overflow: hidden;
        border: 1px solid rgba(255,255,255,0.08);
    }

    header[data-testid="stHeader"] {
        height: 28px;
    }

    section.main > div.block-container {
        padding-top: 1.2rem !important;
    }
    </style>
    """,
    unsafe_allow_html=True
)


# =========================================================
# Helpers
# =========================================================

def top3_df_from_proba(proba_dict: dict) -> pd.DataFrame:
    if not proba_dict:
        return pd.DataFrame(
            columns=["Gatunek", "Prawdopodobieństwo"]
        )

    top3 = sorted(
        proba_dict.items(),
        key=lambda x: x[1],
        reverse=True
    )[:3]

    df = pd.DataFrame(
        top3,
        columns=["Gatunek", "Prawdopodobieństwo"]
    )

    # Zamiana prawdopodobieństwa z zakresu [0,1]
    # na wartości procentowe
    df["Prawdopodobieństwo"] = (
        df["Prawdopodobieństwo"] * 100
    ).round(2)

    return df


# =========================================================
# Wczytanie komponentów aplikacji
# =========================================================

@st.cache_resource(show_spinner=False)
def load_components_cached():

    feature_extractor = AudioFeatureExtractor()

    rf_classifier = None
    gb_classifier = None
    crnn_classifier = None

    try:
        rf_classifier = ClassicalClassifier(
            "models/random_forest.pkl"
        )
    except Exception:
        pass

    try:
        gb_classifier = ClassicalClassifier(
            "models/gradient_boosting.pkl"
        )
    except Exception:
        pass

    try:
        crnn_classifier = CRNNClassifier()
    except Exception:
        pass

    return (
        feature_extractor,
        rf_classifier,
        gb_classifier,
        crnn_classifier
    )


(
    feature_extractor,
    rf_classifier,
    gb_classifier,
    crnn_classifier
) = load_components_cached()


# =========================================================
# Header
# =========================================================

st.markdown(
    """
    <div class="hero-title">
        Auralyze
    </div>

    <div class="hero-subtitle">
        Ekstrakcja cech audio (Librosa) oraz klasyfikacja
        gatunku muzycznego z użyciem Random Forest,
        Gradient Boosting i sieci CRNN
    </div>
    """,
    unsafe_allow_html=True
)

st.write("")


# =========================================================
# Sidebar
# =========================================================

with st.sidebar:

    st.markdown("### Ustawienia")

    mode = st.radio(
        "Źródło danych",
        [
            "Moja biblioteka Spotify",
            "Plik audio"
        ]
    )

    model_choice = st.selectbox(
        "Model klasyfikacji",
        [
            "Random Forest",
            "Gradient Boosting",
            "CRNN (sieć neuronowa)"
        ]
    )

    show_features = st.checkbox(
        "Pokaż cechy audio",
        value=True
    )

    show_chart = st.checkbox(
        "Pokaż wykres Top-3",
        value=True
    )

    st.markdown("---")

    st.caption(
        "Analiza akustyczna dostępna jest "
        "w trybie Plik audio."
    )


# =========================================================
# Main layout
# =========================================================

left, right = st.columns(
    [1.05, 1],
    gap="large"
)


# =========================================================
# LEFT: Input
# =========================================================

with left:

    st.markdown(
        '<div class="glass">',
        unsafe_allow_html=True
    )

    st.markdown("### Dane wejściowe")

    file = None

    if mode == "Moja biblioteka Spotify":

        st.write(
            "Spotify Web API służy wyłącznie do "
            "prezentacji utworów i pobierania metadanych. "
            "Klasyfikacja wymaga pliku audio."
        )

        limit = st.slider(
            "Liczba utworów",
            10,
            50,
            20,
            5
        )

        try:
            tracks = get_saved_tracks(limit=limit)
        except Exception:
            tracks = []

        if not tracks:

            st.warning(
                "Brak danych z Spotify."
            )

        else:

            options = [
                f"{t['name']} – {t['artist']}"
                for t in tracks
            ]

            choice = st.selectbox(
                "Wybierz utwór",
                options
            )

            if choice:

                selected = tracks[
                    options.index(choice)
                ]

                st.markdown(
                    f"**{selected['name']} – "
                    f"{selected['artist']}**"
                )

                if selected.get("spotify_url"):
                    st.link_button(
                        "Otwórz w Spotify",
                        selected["spotify_url"]
                    )

    else:

        st.write(
            "Wgraj plik WAV lub MP3 "
            "w celu analizy akustycznej."
        )

        file = st.file_uploader(
            "Plik audio",
            type=["wav", "mp3"]
        )

    st.markdown(
        "</div>",
        unsafe_allow_html=True
    )


# =========================================================
# RIGHT: Classification
# =========================================================

with right:

    st.markdown(
        '<div class="glass">',
        unsafe_allow_html=True
    )

    st.markdown("### Klasyfikacja")

    if mode != "Plik audio":

        st.info(
            "Aby wykonać klasyfikację, "
            "wybierz tryb Plik audio."
        )

    elif not file:

        st.info(
            "Wgraj plik audio, "
            "aby uruchomić analizę."
        )

    else:

        audio_bytes = file.getvalue()

        st.audio(audio_bytes)

        progress = st.progress(
            0,
            text="Ekstrakcja cech audio..."
        )

        # Obiektowa ekstrakcja cech
        features = feature_extractor.extract_from_file(
            file
        )

        progress.progress(
            60,
            text="Klasyfikacja..."
        )

        pred = None
        proba_dict = {}


        # =================================================
        # Random Forest
        # =================================================

        if (
            model_choice == "Random Forest"
            and rf_classifier
        ):

            pred = rf_classifier.predict(
                features
            )

            proba_dict = (
                rf_classifier.predict_proba(
                    features
                )
            )


        # =================================================
        # Gradient Boosting
        # =================================================

        elif (
            model_choice == "Gradient Boosting"
            and gb_classifier
        ):

            pred = gb_classifier.predict(
                features
            )

            proba_dict = (
                gb_classifier.predict_proba(
                    features
                )
            )


        # =================================================
        # CRNN
        # =================================================

        elif (
            model_choice
            == "CRNN (sieć neuronowa)"
            and crnn_classifier
        ):

            pred, proba_dict = (
                crnn_classifier.predict_proba(
                    audio_bytes
                )
            )


        # =================================================
        # Wynik końcowy
        # =================================================

        if pred:

            st.success(
                f"Przewidywany gatunek: {pred}"
            )


        # =================================================
        # Top-3 gatunki
        # =================================================

        df_top3 = top3_df_from_proba(
            proba_dict
        )

        if not df_top3.empty:

            st.dataframe(
                df_top3,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Prawdopodobieństwo":
                        st.column_config.NumberColumn(
                            "Prawdopodobieństwo [%]"
                        )
                }
            )

            if show_chart:

                chart = (
                    alt.Chart(df_top3)
                    .mark_bar()
                    .encode(
                        x=alt.X(
                            "Gatunek:N",
                            title="Gatunek"
                        ),
                        y=alt.Y(
                            "Prawdopodobieństwo:Q",
                            title="Prawdopodobieństwo [%]"
                        )
                    )
                )

                st.altair_chart(
                    chart,
                    use_container_width=True
                )


        progress.progress(
            100,
            text="Zakończono"
        )


        # =================================================
        # Wyświetlenie cech
        # =================================================

        if show_features:

            st.markdown(
                "### Cechy audio"
            )

            st.json(features)

    st.markdown(
        "</div>",
        unsafe_allow_html=True
    )