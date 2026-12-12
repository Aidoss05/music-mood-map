"""Find-similar-tracks API.
Іске қосу: uvicorn api.main:app --reload
"""
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.common import FEATURES, ROOT

MODEL_PATH = ROOT / "models" / "model.joblib"
app = FastAPI(title="Music Mood Map API", version="1.0.0")
model = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None


class TrackFeatures(BaseModel):
    """Spotify audio features. Ауқымнан тыс мән келсе, API 422 қатесін қайтарады."""
    danceability: float = Field(..., ge=0, le=1)
    energy: float = Field(..., ge=0, le=1)
    loudness: float = Field(..., ge=-60, le=5)
    speechiness: float = Field(..., ge=0, le=1)
    acousticness: float = Field(..., ge=0, le=1)
    instrumentalness: float = Field(..., ge=0, le=1)
    liveness: float = Field(..., ge=0, le=1)
    valence: float = Field(..., ge=0, le=1)
    tempo: float = Field(..., gt=0, le=250)
    top_k: int = Field(5, ge=1, le=10)


class SimilarTrack(BaseModel):
    track_name: str
    track_artist: str
    playlist_genre: str
    distance: float


class Prediction(BaseModel):
    mood_cluster: int
    mood: str
    similar_tracks: list[SimilarTrack]
    model_version: str


@app.get("/health")
def health():
    return {"status": "ok" if model else "no_model", "model_loaded": model is not None,
            "model_version": model["version"] if model else None}


@app.post("/predict", response_model=Prediction)
def predict(track: TrackFeatures):
    if model is None:
        raise HTTPException(503, "Модель жүктелмеген. Алдымен іске қосыңыз: python -m src.train")
    x = model["scaler"].transform(pd.DataFrame([track.model_dump()])[FEATURES])
    cluster = int(model["kmeans"].predict(x)[0])
    # Ескерту: ранжирлеу ТЕК дыбыс бойынша (α = 0), popularity қосылмайды. 3-кезеңді қараңыз.
    dist, idx = model["nn"].kneighbors(x, n_neighbors=track.top_k)
    similar = [SimilarTrack(**{k: model["tracks"][i][k] for k in ["track_name", "track_artist", "playlist_genre"]},
                            distance=round(float(d), 4)) for d, i in zip(dist[0], idx[0])]
    return Prediction(mood_cluster=cluster, mood=model["names"][cluster],
                      similar_tracks=similar, model_version=model["version"])
