from spotify_connect import get_spotify_client

sp = get_spotify_client()

results = sp.current_user_saved_tracks(limit=5)

for idx, item in enumerate(results["items"]):
    track = item["track"]
    print(idx + 1, "-", track["name"], "-", track["artists"][0]["name"])
