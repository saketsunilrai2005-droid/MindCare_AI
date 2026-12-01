# MindCare AI
**An Intelligent Mental Health Screening and Emotional Support Assistant Using Deep Learning**

A final-year project: DASS-21 screening engine + text classifiers (scikit-learn baseline, Keras BiLSTM, Keras Transformer) +
sentiment-aware semantic-retrieval support chatbot + wellness recommender + layered safety system + Gradio web app.

> **It is a screening and emotional-support prototype. It does not diagnose, does not provide therapy, and is not clinically validated.
> If you are in danger, contact local emergency services or a helpline.**

## 1. Quick start (the app works immediately - no training needed)
Trained lightweight models are already in `artifacts/`.
```bash
python -m venv .venv && source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements-deploy.txt
python app.py                                              # open http://localhost:7860
```
Options: `python app.py --port 8080 --region US` (regions in `configs/safety.yaml`: IN, US, OTHER).

## 2. Run everything in Google Colab (train the deep-learning models)
1. Unzip the project into Google Drive: `MyDrive/MindCare_AI/`.
2. Put the Kaggle files in `MindCare_AI/datasets/raw/` (zips are extracted automatically):
   - `Suicide_Detection.csv` (Kaggle `nikhileswarkomati/suicide-watch`)
   - `Combined Data.csv` (Kaggle `suchintikasarkar/sentiment-analysis-for-mental-health`)
3. Open `notebooks/00_RUN_ALL_COLAB.ipynb`, choose a **GPU** runtime, set `QUICK = False`, **Run all**.
   It prepares data, trains all models, evaluates, runs tests, builds the report and launches the app with a public link.

Locally (with TensorFlow installed): `pip install -r requirements.txt && python scripts/run_all.py` (`--quick` smoke test, `--skip-keras` without TensorFlow).

## 3. What is in the box
| Module | Where | What |
|---|---|---|
| A/B Data + preprocessing | `src/data`, `src/preprocessing`, `scripts/prepare_data.py` | validation, cleaning (keeps negation), dedupe before split, stratified splits |
| C DASS-21 | `src/screening` | verbatim items, scoring (x2), severity bands, report |
| D Classifiers | `src/models`, `scripts/train_classifiers.py` | TF-IDF+LR, length-only control, Keras BiLSTM, Keras Transformer, optional KerasHub DistilBERT; binary (A) + 7-class (B) + external test |
| E/F Chatbot | `src/chatbot`, `scripts/train_chatbot.py` | encoders (TF-IDF, LSA, Keras supervised-contrastive Siamese, optional KerasHub BERT) compared on validation; tuned threshold; emotion-aware ranking; fallbacks |
| G Recommender | `src/recommendations` | transparent rules, non-clinical self-care ideas |
| H Safety | `src/safety`, `scripts/evaluate_safety.py` | rules + learned screener + optional classifier signal; fixed crisis templates; output filter |
| App | `src/application`, `app.py` | `MindCareService` (logic) + Gradio UI (presentation) |
| Report | `scripts/build_report.py` -> `reports/FINAL_REPORT.md` | every number read from real result files |

Architecture: see `PROJECT_ARCHITECTURE.md`. Deployment: see `DEPLOYMENT.md`.

## 4. Tests
```bash
python -m pytest -q        # ~130 tests; Keras tests skip automatically if TensorFlow is missing
```

## 5. Configuration
`configs/data.yaml` (data), `configs/models.yaml` (hyper-parameters, seed), `configs/safety.yaml` (regions, helplines, thresholds),
`configs/app.yaml` (UI, artifact paths, feature flags). Nothing is hard-coded in `src/`.

## 6. Important honesty notes
- Metrics in the report are produced by the scripts from real runs. The shipped `artifacts/` come from the scikit-learn models;
  Keras models are trained when you run the Colab notebook / `train_classifiers.py` with TensorFlow, and the app automatically uses
  whichever model/encoder won on the **validation** set.
- Dataset labels are weak proxies; in-dataset scores are optimistic (see the length-only control and external test in the report).
- The chatbot knowledge base and the safety test sets are authored by the project, are small, and are not clinically validated.
- Helpline numbers and crisis wording **must be re-verified / professionally reviewed before any real deployment** (`configs/safety.yaml`).
- DASS-21 items are verbatim from the public-domain instrument (UNSW: must not be modified or sold). `check_in_items` is a project design choice.
- No user text is logged or stored; sessions are in memory only.

## 7. Project layout
```
app.py                 entry point (also used by Hugging Face Spaces)
configs/               YAML configuration
src/                   config, utils, data, preprocessing, screening, models, chatbot, recommendations, safety, evaluation, application
scripts/               prepare_data, train_classifiers, train_chatbot, evaluate_safety, build_report, run_all, export_deploy_bundle
datasets/conversational/  authored knowledge base + safety sets (raw Kaggle data goes in datasets/raw/, not shipped)
artifacts/             trained models, encoders, evaluation JSONs (generated)
reports/               figures, tables, FINAL_REPORT.md
notebooks/             00 run-all (Colab) and 01-08 step notebooks
tests/                 pytest suite
```
