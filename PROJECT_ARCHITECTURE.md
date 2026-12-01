# Architecture

```mermaid
flowchart TD
    UI[Gradio UI<br/>src/application/interface.py] --> SVC[MindCareService<br/>src/application/service.py]
    SVC --> SAN[Input sanitiser]
    SAN --> RISK{Safety assessment<br/>rules + learned screener<br/>+ optional classifier signal}
    RISK -- risk found --> CRISIS[Fixed crisis template<br/>region resources]
    RISK -- none --> EMO[Emotion analyser]
    EMO --> CTX[Conversation context<br/>in-memory only]
    CTX --> RET[Semantic retrieval<br/>encoder + cosine + emotion-aware ranking]
    RET -- score >= tuned threshold --> RESP[Knowledge-base reply]
    RET -- below --> FALL[Fallback category]
    RESP --> FILT[Output filter<br/>no diagnosis / medication / cure]
    FALL --> FILT
    FILT --> TIP[Optional self-care tip]
    SVC --> DASS[DASS-21 engine<br/>scoring + severity + report]
    DASS --> REC[Wellness recommender]
    TRAIN[scripts/ train + evaluate] --> ART[(artifacts/)]
    ART --> SVC
```

## Design principles
- **Separation:** UI has no ML code; ML modules have no UI code; configuration lives in `configs/`.
- **Safety first:** risk assessment precedes retrieval; every safety component can only *raise* the level; crisis text is fixed, never generated.
- **Honest evaluation:** thresholds are selected on validation data only; test sets are reported once; controls (length-only model, external dataset) are included.
- **Graceful degradation:** missing TensorFlow, missing encoder or missing classifier artifacts never stop the app - it falls back to TF-IDF retrieval and rules.
- **Privacy:** sessions in memory with a time-to-live; no message logging.

## Data flow for training
`datasets/raw` -> `prepare_data` -> `datasets/processed` -> `train_classifiers` -> `artifacts/models/{binary,multiclass}/` and `best_binary.json` (validation-selected);
`datasets/conversational/knowledge_base.json` -> `train_chatbot` -> `artifacts/embeddings/` and `best_encoder.json` (validation-selected encoder, threshold, emotion bonus);
`datasets/conversational/safety_*.json` -> `evaluate_safety` -> `artifacts/evaluation/safety_eval.json`; all JSON -> `build_report` -> `reports/FINAL_REPORT.md`.
