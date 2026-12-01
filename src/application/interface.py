"""Gradio interface (presentation only - all logic lives in ``MindCareService``).

Tested against Gradio 5.x (``requirements-deploy.txt`` pins ``gradio>=5,<6``).
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from src.application.service import MindCareService
from src.safety import disclaimers
from src.screening.dass21_questions import INSTRUCTIONS, ITEMS, RESPONSE_OPTIONS, SUBSCALES

logger = logging.getLogger(__name__)

SEVERITY_ORDER = ["normal", "mild", "moderate", "severe", "extremely severe"]
CSS = """
.crisis-box {border:2px solid #b45309; border-radius:10px; padding:10px 14px; background:rgba(245,158,11,.10);}
.small-note {font-size:0.85rem; opacity:.85;}
"""


def _result_figure(report: Dict[str, Any]):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    names = list(SUBSCALES)
    vals = [report["subscales"][n]["scaled_score"] for n in names]
    ax.barh([n.capitalize() for n in names], vals, color=["#4c78a8", "#f58518", "#54a24b"])
    for i, n in enumerate(names):
        ax.text(vals[i] + 0.6, i, f"{vals[i]}/42 - {report['subscales'][n]['severity']}", va="center", fontsize=9)
    ax.set_xlim(0, 56); ax.set_xlabel("Scaled score (screening indicator, not a diagnosis)")
    ax.invert_yaxis(); fig.tight_layout()
    return fig


def build_app(service: Optional[MindCareService] = None):
    import gradio as gr

    svc = service or MindCareService()
    app_cfg = svc.app_cfg["app"]
    labels = [f"{v} - {t}" for v, t in RESPONSE_OPTIONS]

    with gr.Blocks(title=app_cfg["title"], css=CSS, theme=gr.themes.Soft()) as demo:
        session = gr.State(None)
        gr.Markdown(f"# 🧠 {app_cfg['title']}\n{app_cfg['tagline']}")
        gr.Markdown(disclaimers.APP_DISCLAIMER)
        with gr.Accordion("🆘 I need help now - support lines", open=False):
            gr.Markdown("If you might act on thoughts of harming yourself, or someone is in danger, contact local emergency services "
                        "or a helpline right away.\n\n" + svc.resources_markdown() +
                        "\n\n<span class='small-note'>Please verify numbers locally; they can change.</span>")

        with gr.Tabs():
            # -------------------------------------------------- Home
            with gr.Tab("Home"):
                gr.Markdown(
                    "### What you can do here\n"
                    "- **Check-in (DASS-21):** a 21-question self-report screening of depression, anxiety and stress symptoms over the past week.\n"
                    "- **Chat:** talk through how you feel with a supportive assistant that uses a small, reviewed knowledge base.\n"
                    "- **Self-care ideas:** simple, non-clinical suggestions based on your results and conversation.\n\n"
                    + disclaimers.PRIVACY_NOTICE)
                gr.Markdown(disclaimers.LIMITATIONS)

            # -------------------------------------------------- Screening
            with gr.Tab("Check-in (DASS-21)"):
                gr.Markdown(f"{INSTRUCTIONS}\n\n_{disclaimers.SCREENING_NOTE}_")
                radios = []
                for it in ITEMS:
                    radios.append(gr.Radio(choices=labels, label=f"{it.number}. {it.text}", value=None))
                submit = gr.Button("Get my results", variant="primary")
                clear_btn = gr.Button("Clear answers")
                status = gr.Markdown()
                with gr.Group():
                    result_md = gr.Markdown()
                    result_plot = gr.Plot(label="Your scores")
                    resources_md = gr.Markdown(elem_classes=["crisis-box"], visible=False)
                    recs_md = gr.Markdown()

            # -------------------------------------------------- Chat
            with gr.Tab("Chat"):
                gr.Markdown(disclaimers.CHAT_DISCLAIMER)
                chatbot = gr.Chatbot(type="messages", height=420, label="MindCare",
                                     value=[{"role": "assistant", "content": "Hi, I'm MindCare, an AI companion. How are you feeling today?"}])
                box = gr.Textbox(placeholder="Type how you're feeling and press Enter", show_label=False, max_lines=4)
                with gr.Row():
                    send = gr.Button("Send", variant="primary")
                    reset = gr.Button("New conversation")

            # -------------------------------------------------- Recommendations
            with gr.Tab("Self-care ideas"):
                gr.Markdown("Ideas based on your chat so far (and your check-in results if you completed them).")
                rec_btn = gr.Button("Show ideas")
                rec_out = gr.Markdown()

            # -------------------------------------------------- About
            with gr.Tab("About"):
                info = svc.info()
                gr.Markdown(
                    "### About\nMindCare AI is a final-year project using deep learning (TensorFlow/Keras) for text classification and "
                    "semantic retrieval, a DASS-21 scoring engine, and a layered safety system.\n\n"
                    f"- Retrieval encoder: `{info['encoder']}` (relevance threshold tuned on a validation set: {info['threshold']})\n"
                    f"- Language-pattern classifier: `{info['classifier']}`\n- Support-line region: `{info['region']}`\n\n"
                    "DASS-21: Lovibond & Lovibond (1995). Public-domain instrument; scoring cut-offs follow the published DASS-21 conventions.\n\n"
                    + disclaimers.LIMITATIONS)

        # ---------------------------------------------------------------- callbacks
        state_store = {"last_report": None}

        def do_screen(*values):
            answers = {}
            for it, v in zip(ITEMS, values):
                if v is None:
                    return ("⚠️ Please answer every question (missing question %d)." % it.number, "", None, gr.update(visible=False), "")
                answers[it.number] = int(str(v).split(" - ")[0])
            try:
                emotions: List[str] = []
                out = svc.run_screening(answers, emotions)
            except Exception as exc:                          # never show a stack trace to the user
                logger.exception("screening failed")
                return ("Sorry, something went wrong while scoring. Please try again.", "", None, gr.update(visible=False), "")
            rep = out["report"]
            state_store["last_report"] = rep
            lines = ["### Your results (screening indicators, not a diagnosis)"]
            for n in SUBSCALES:
                s = rep["subscales"][n]
                lines.append(f"**{n.capitalize()}**: {s['scaled_score']}/42 - *{s['severity']}*  \n{s['explanation']}")
            lines += ["", *rep["guidance"], "", f"_{rep['disclaimer']}_"]
            recs = "### Self-care ideas\n" + "\n\n".join(r["markdown"] + f"\n\n<span class='small-note'>{r['note']}</span>" for r in out["recommendations"])
            res = gr.update(value="**Support lines**\n\n" + out["resources"], visible=True) if out["resources"] else gr.update(visible=False)
            return ("", "\n\n".join(lines), _result_figure(rep), res, recs)

        submit.click(do_screen, inputs=radios, outputs=[status, result_md, result_plot, resources_md, recs_md])
        clear_btn.click(lambda: [None] * len(ITEMS) + ["", "", None, gr.update(visible=False), ""], outputs=radios + [status, result_md, result_plot, resources_md, recs_md])

        def do_chat(message, history, sid):
            history = list(history or [])
            if not message or not str(message).strip():
                return "", history, sid
            try:
                if sid is None:
                    sid, _ = svc.sessions.get(None)
                reply = svc.chat(message, sid)
                text = reply.text
            except Exception:
                logger.exception("chat failed")
                text = "Sorry, something went wrong on my side. If you need support right now, please use the support lines at the top of the page."
            history += [{"role": "user", "content": str(message)}, {"role": "assistant", "content": text}]
            return "", history, sid

        box.submit(do_chat, [box, chatbot, session], [box, chatbot, session])
        send.click(do_chat, [box, chatbot, session], [box, chatbot, session])

        def do_reset(sid):
            if sid:
                svc.reset(sid)
            return None, [{"role": "assistant", "content": "Starting fresh. How are you feeling?"}]

        reset.click(do_reset, [session], [session, chatbot])

        def do_recs(sid):
            items = svc.wellness_recommendations(sid)
            rep = state_store["last_report"]
            if rep:
                from src.recommendations.wellness_recommender import format_recommendation, recommend
                _, conv = svc.sessions.get(sid)
                items = [{"title": r.title, "markdown": format_recommendation(r)} for r in recommend(rep, conv.recent_emotions())]
            return "\n\n".join(i["markdown"] for i in items) + "\n\n_These are self-care ideas, not treatment._"

        rec_btn.click(do_recs, [session], [rec_out])

    return demo
