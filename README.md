# The Music Mood Map 🎵 (Project 9, ML II RK2)

**Тезис:** *Кластерлер дыбысқа емес, танымалдыққа ілеседі.*
**Қысқа жауап:** тезис **расталмады**. Кластерлер танымалдыққа әлсіз ілеседі (Cramér's V ≈ 0.13), жанрға күштірек
(V ≈ 0.30). Бірақ рекомендатор popularity бойынша қайта реттегенде, танымал тректер 3.5 есе жиі көрсетіледі.
Bias кластерлерде емес, **ранжирлеу ережесінде**.

**Деректер:** [TidyTuesday Spotify Songs](https://github.com/rfordatascience/tidytuesday/tree/master/data/2020/2020-01-21)
(32 833 трек, дубликаттарсыз 28 352 трек, 6 жанр, 24 субжанр, Spotify audio features, popularity, шығу күні). Ашық деректер,
жеке ақпарат жоқ. `src/common.py` CSV-ді автоматты түрде жүктейді.

## Құрылым

| Файл | Кезең |
|---|---|
| `notebooks/01_clustering.ipynb` | 1: EDA, KMeans + GMM, PCA + UMAP, k таңдау (4 критерий), bootstrap ARI, профильдер, null model |
| `notebooks/02_generative.ipynb` | 2: VAE (beta sweep, latent, интерполяция) + WGAN-GP, mode collapse, C2ST, TSTR, DCR privacy |
| `notebooks/03_fairness.ipynb` | 3: exposure ratio + quality gap (95% CI), latin × popular, прокси белгі, α trade-off |
| `notebooks/04_drift.ipynb` | 4: PSI + KS, нақты (жылдар бойынша) және жасанды drift |
| `src/train.py` | API моделін үйрету + MLflow |
| `api/main.py` | FastAPI: `/health`, `/predict` (Pydantic валидациясы) |
| `tests/` | 12 pytest тесті |
| `MODEL_CARD.md`, `docs/case_study.md`, `docs/essay_2030.md` | 3 және 5-кезеңдер |

## Іске қосу

```bash
pip install -r requirements.txt

# ноутбуктарды қайта орындау (ретімен, 01 → 04)
cd notebooks && jupyter nbconvert --to notebook --execute --inplace 0*.ipynb && cd ..

# модельді үйрету (MLflow-ға жазады) және тесттер
python -m src.train
pytest -q

# API
uvicorn api.main:app --reload            # http://localhost:8000/docs

# Docker
docker build -t music-mood-map:1.0.0 .
docker run -p 8000:8000 music-mood-map:1.0.0

# MLflow UI
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Сұраныс мысалы:
```bash
curl -X POST localhost:8000/predict -H "content-type: application/json" -d \
'{"danceability":0.3,"energy":0.2,"loudness":-12,"speechiness":0.04,"acousticness":0.9,
  "instrumentalness":0.1,"liveness":0.1,"valence":0.2,"tempo":80,"top_k":3}'
```

Барлық seed бекітілген (`SEED = 42`). Кездейсоқтыққа тәуелді нәтижелер 5 seed бойынша mean ± std түрінде берілген.

## CI (GitHub Actions)
`ruff` (lint) → модельді үйрету → `pytest` → `docker build` → контейнердің `/health` smoke тесті.
**CI тексермейтін нәрселер:** модель сапасы (тек API жұмыс істейтіні тексеріледі), drift, әділдік метрикалары, ноутбуктар.

## Мониторинг және rollback жоспары

**Мониторинг:** аптасына бір рет жаңа тректер бойынша `src/drift.py` → `drift_report(reference, new_tracks)` іске қосылады.
Әр белгі үшін PSI > 0.2 немесе (KS p < 0.01 және KS stat > 0.1) болса, alert беріледі. Mood кластер үлестері де бақыланады.

**Alert келгенде:**
1. Деректер pipeline-ын тексеру: бос мәндер, бірліктер, жаңа бағандар.
2. Кластер үлестерінің PSI-ін қарау. Өзгеріс аз болса, тек мониторинг жалғасады.
3. Қайта үйрету: `python -m src.train`. Жаңа нұсқа MLflow-ға жазылады, silhouette ескі нұсқамен салыстырылады.

**Rollback (жаңа модель нашар болса):**
1. Әр модель нұсқасы MLflow-да артефакт ретінде сақталады, ал Docker образы тегпен шығарылады (`music-mood-map:1.0.0`, `:1.1.0`…).
2. Жылдам rollback: ескі образды қайта іске қосу:
   ```bash
   docker stop api && docker run -d --name api -p 8000:8000 music-mood-map:1.0.0
   ```
3. Немесе MLflow-дан ескі артефактті жүктеп, `models/model.joblib` орнына қойып, образды қайта жинау:
   ```bash
   mlflow artifacts download --run-id <ESKI_RUN_ID> --artifact-path model.joblib -d models/
   ```
4. `/health` жауабындағы `model_version` арқылы қай нұсқа жұмыс істеп тұрғанын тексеру.

## AI құралдарын пайдалану
Кодтың құрылымы мен жобасы AI көмекшісімен (Claude) жасалды. Мен барлық кодты тексеріп, іске қосып, нәтижелерді
түсіндіре аламын. *(Өз жұмысыңа сай өзгерт.)*
