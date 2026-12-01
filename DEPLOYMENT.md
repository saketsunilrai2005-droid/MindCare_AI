# Deployment guide

The app needs only `requirements-deploy.txt` (no TensorFlow) and the small `artifacts/` folder (a few MB). Pick one route.

## A. Local
```bash
pip install -r requirements-deploy.txt
python app.py                # http://localhost:7860
```

## B. Google Colab with a public link (good for demos)
Run `notebooks/00_RUN_ALL_COLAB.ipynb`, or in a cell: `!python app.py --share`. The link expires after ~72 h.

## C. Hugging Face Spaces (free, permanent URL)
1. `python scripts/export_deploy_bundle.py` creates `deploy_bundle/` (~3 MB: code, configs, authored data, selected model files, a Spaces `README.md`).
2. On huggingface.co create a **Space**, SDK **Gradio**, then upload the contents of `deploy_bundle/` (web upload or `git push`).
3. The Space builds from `requirements.txt` and runs `app.py` automatically.
If the Space reports a Gradio version problem, change `sdk_version` in the bundle's `README.md` to the version you have tested.

## D. Docker (any cloud / VPS)
```bash
docker build -t mindcare .
docker run -p 7860:7860 mindcare
```

## Keras models in production
If a Keras model wins on validation (written to `artifacts/models/best_binary.json`), either install `tensorflow-cpu>=2.16` in the
deployment, or set `features.use_keras_models: false` in `configs/app.yaml` - the app then runs without the optional classifier
(the safety rules, learned screener and retrieval chatbot do not depend on it).

## Before real users see it (mandatory checklist)
- [ ] Re-verify every helpline in `configs/safety.yaml` for your region and set `verified: true` only after checking.
- [ ] Have a qualified mental-health professional review `src/safety/crisis_response.py` wording.
- [ ] Keep the disclaimers visible; do not market it as diagnosis or therapy.
- [ ] Do not add logging/storage of messages without consent, security review and legal compliance.
- [ ] State clearly that it is a prototype that can miss risk statements.
