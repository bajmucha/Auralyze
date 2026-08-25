import os

import spotipy
from spotipy.oauth2 import SpotifyOAuth
from dotenv import load_dotenv

load_dotenv()

CLIENT_ID = os.getenv("SPOTIFY_CLIENT_ID")
CLIENT_SECRET = os.getenv("SPOTIFY_CLIENT_SECRET")
REDIRECT_URI = "http://127.0.0.1:8888/callback"

SCOPE = "user-library-read"
MARKET = "PL"  # region wpływa na preview_url

def get_spotify_client():
    sp = spotipy.Spotify(
        auth_manager=SpotifyOAuth(
            client_id=CLIENT_ID,
            client_secret=CLIENT_SECRET,
            redirect_uri=REDIRECT_URI,
            scope=SCOPE,
        )
    )
    return sp


def get_saved_tracks(limit=20):
    """Zwraca listę zapisanych utworów użytkownika (z obsługą preview_url i linkiem do Spotify)."""
    sp = get_spotify_client()
    results = sp.current_user_saved_tracks(limit=limit, market=MARKET)

    tracks = []
    for item in results.get("items", []):
        track = item.get("track", {})
        track_id = track.get("id")

        name = track.get("name", "bez nazwy")
        artist = track.get("artists", [{}])[0].get("name", "")

        preview_url = track.get("preview_url")
        spotify_url = (track.get("external_urls") or {}).get("spotify")

        # Jeśli preview_url jest None, próbujemy dociągnąć pełny obiekt track po ID
        if track_id and preview_url is None:
            try:
                full = sp.track(track_id, market=MARKET)
                preview_url = full.get("preview_url")
                spotify_url = (full.get("external_urls") or {}).get("spotify") or spotify_url
            except Exception:
                preview_url = None

        tracks.append({
            "id": track_id,
            "name": name,
            "artist": artist,
            "preview_url": preview_url,
            "spotify_url": spotify_url,
        })

    return tracks
