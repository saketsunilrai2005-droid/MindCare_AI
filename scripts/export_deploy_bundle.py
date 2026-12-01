#!/usr/bin/env python3
"""Create a small deployment folder (no raw data, no training logs, no unselected encoders).

    python scripts/export_deploy_bundle.py [out_dir]     # default: deploy_bundle/
Upload that folder to Hugging Face Spaces (SDK: Gradio) or build the Dockerfile inside it.
"""
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "deploy_bundle"
if out.exists():
    shutil.rmtree(out)
out.mkdir(parents=True)
ignore = shutil.ignore_patterns("__pycache__", "*.pyc")
for d in ("src", "configs"):
    shutil.copytree(ROOT / d, out / d, ignore=ignore)
shutil.copytree(ROOT / "datasets" / "conversational", out / "datasets" / "conversational", ignore=shutil.ignore_patterns("_authoring_rounds"))
for f in ("app.py", "requirements-deploy.txt", "Dockerfile", ".dockerignore", "DEPLOYMENT.md"):
    if (ROOT / f).is_file():
        shutil.copy2(ROOT / f, out / f)
shutil.copy2(ROOT / "requirements-deploy.txt", out / "requirements.txt")      # Spaces installs requirements.txt
art = out / "artifacts"
(art / "models").mkdir(parents=True); (art / "embeddings").mkdir(); (art / "evaluation").mkdir()
for f in ("models/best_binary.json", "embeddings/best_encoder.json", "evaluation/chatbot_threshold.json"):
    if (ROOT / "artifacts" / f).is_file():
        shutil.copy2(ROOT / "artifacts" / f, art / f)
for meta, key in (("models/best_binary.json", "dir"), ("embeddings/best_encoder.json", "dir")):
    p = ROOT / "artifacts" / meta
    if p.is_file():
        src = ROOT / json.loads(p.read_text())[key]
        if src.is_dir():
            shutil.copytree(src, out / src.relative_to(ROOT), ignore=ignore)
readme = out / "README.md"
readme.write_text("---\ntitle: MindCare AI\nemoji: 🧠\ncolorFrom: blue\ncolorTo: green\nsdk: gradio\nsdk_version: 5.49.1\napp_file: app.py\npinned: false\n---\n\n"
                  "MindCare AI - a screening and emotional-support prototype. Not a diagnosis, not therapy.\n", encoding="utf-8")
size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file()) / 1e6
print(f"Deploy bundle written to {out} ({size:.1f} MB)")
