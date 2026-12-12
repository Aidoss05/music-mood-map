"""Барлық кезеңге ортақ функциялар: деректерді жүктеу, белгілер тізімі, seed."""
import random
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "spotify_songs.csv"
DATA_URL = ("https://raw.githubusercontent.com/rfordatascience/tidytuesday/"
            "master/data/2020/2020-01-21/spotify_songs.csv")

# Кластерлеуге тек ДЫБЫС белгілері кіреді. popularity әдейі қосылмайды:
# тезисті ("кластерлер танымалдыққа ілеседі") тексеру үшін ол бөлек тұруы керек.
FEATURES = ["danceability", "energy", "loudness", "speechiness", "acousticness",
            "instrumentalness", "liveness", "valence", "tempo"]

SEED = 42


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass


def load_data():
    """CSV-ді жүктеп, тазалап қайтарады."""
    if not DATA_PATH.exists():
        DATA_PATH.parent.mkdir(exist_ok=True)
        pd.read_csv(DATA_URL).to_csv(DATA_PATH, index=False)
    df = pd.read_csv(DATA_PATH)
    df = df.drop_duplicates("track_id").dropna(subset=FEATURES + ["track_name"])
    df["year"] = pd.to_numeric(df["track_album_release_date"].str[:4], errors="coerce")
    df = df.dropna(subset=["year"])
    df["year"] = df["year"].astype(int)
    # Топтар (3-кезең үшін):
    # popular = ең танымал 20% трек
    df["popular"] = (df["track_popularity"] >= df["track_popularity"].quantile(0.8)).astype(int)
    # тіл/аймақ проксиі: latin плейлистері (испан тілді музыка)
    df["latin"] = (df["playlist_genre"] == "latin").astype(int)
    return df.reset_index(drop=True)
