"""API-ге арналған модельді үйретеді: scaler + KMeans (mood) + NearestNeighbors (ұқсас тректер).
Іске қосу: python -m src.train
"""
import json

import joblib
import mlflow
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from src.common import FEATURES, ROOT, SEED, load_data, set_seed

MODEL_PATH = ROOT / "models" / "model.joblib"
DEFAULT_NAMES = {0: "Энергиялы / қатты", 1: "Көңілді / билейтін",
                 2: "Тыныш / акустикалық", 3: "Инструменталды / электронды"}


def name_cluster(z):
    """Кластер центрінің z-мәндері бойынша атау (1-кезеңдегі ереже)."""
    if z["instrumentalness"] > 0.8:
        return "Инструменталды / электронды"
    if z["acousticness"] > 0.8:
        return "Тыныш / акустикалық"
    if z["speechiness"] > 0.8:
        return "Сөзді / рэп"
    if z["valence"] > 0.3 and z["danceability"] > 0.3:
        return "Көңілді / билейтін"
    if z["energy"] > 0.3:
        return "Энергиялы / қатты"
    return "Мұңды / баяу"


def train(k=4, max_year=None):
    set_seed()
    df = load_data()
    if max_year is not None:           # drift эксперименті үшін: тек ескі тректерде үйрету
        df = df[df.year <= max_year].reset_index(drop=True)
    scaler = StandardScaler().fit(df[FEATURES])
    X = scaler.transform(df[FEATURES])
    km = KMeans(k, n_init=10, random_state=SEED).fit(X)
    names = {i: name_cluster(dict(zip(FEATURES, c))) for i, c in enumerate(km.cluster_centers_)}
    nn = NearestNeighbors(n_neighbors=10).fit(X)

    sample = np.random.default_rng(SEED).choice(len(X), 5000, replace=False)
    sil = silhouette_score(X[sample], km.labels_[sample])

    bundle = dict(scaler=scaler, kmeans=km, names=names, nn=nn, version="1.0.0",
                  # тек қарапайым Python типтері: Docker-дегі API pandas/pyarrow типтерін unpickle етпеуі үшін
                  tracks=[{"track_name": str(n), "track_artist": str(a), "playlist_genre": str(g)}
                          for n, a, g in zip(df.track_name, df.track_artist, df.playlist_genre)])
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(bundle, MODEL_PATH)

    # MLflow: параметрлер, метрикалар, артефакт
    mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlflow.db'}")
    mlflow.set_experiment("music-mood-map")
    with mlflow.start_run():
        mlflow.log_params({"k": k, "features": ",".join(FEATURES), "n_tracks": len(df), "max_year": max_year})
        mlflow.log_metric("silhouette", sil)
        mlflow.log_artifact(str(MODEL_PATH))
        mlflow.log_text(json.dumps(names, ensure_ascii=False), "cluster_names.json")
    print(f"Модель сақталды: {MODEL_PATH} | tracks={len(df)} | silhouette={sil:.3f} | {names}")
    return bundle


if __name__ == "__main__":
    train()
