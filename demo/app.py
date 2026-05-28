"""
demo/app.py - Gradio interface for LISTEN-Deploy

Provides an interactive UI for:
1. Upload audio file
2. See transcription
3. See emotion analysis with confidence
4. See lexical vs acoustic evidence
5. See conflict detection
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import gradio as gr
from app.pipeline import analyze_audio


def analyze(audio_path: str):
    """
    Gradio handler: takes audio file path, returns formatted results.
    Returns multiple outputs mapped to Gradio components.
    """
    if audio_path is None:
        return ("No audio provided", "", "", "", "", "", "")

    try:
        result = analyze_audio(audio_path)

        # Format conflict status
        conflict_status = "⚠️ Conflict detected: tone contradicts words" if result.conflict else "✅ No conflict: tone matches words"

        # Format sarcasm
        sarcasm_status = "🎭 Sarcastic" if result.sarcasm else "Sincere"

        # Format confidence bar
        confidence_pct = f"{result.confidence * 100:.0f}%"

        return (
            result.transcript or "No speech detected",
            f"{result.emotion.upper()}  |  {sarcasm_status}  |  Confidence: {confidence_pct}",
            conflict_status,
            result.lexical_evidence,
            result.acoustic_evidence,
            result.reasoning,
        )
    except Exception as e:
        error_msg = f"Error: {str(e)}"
        return (error_msg, "", "", "", "", "")


# ── UI Layout ──────────────────────────────────────────────────────────────────

with gr.Blocks(title="LISTEN-Deploy", theme=gr.themes.Soft()) as demo:

    gr.Markdown("""
    # 🎙️ LISTEN-Deploy
    ### Audio Emotion & Sarcasm Analysis using Qwen2-Audio
    Upload an audio file to analyze emotion, detect sarcasm, and identify lexical-acoustic conflicts.
    """)

    with gr.Row():
        with gr.Column(scale=1):
            audio_input = gr.Audio(
                label="Upload Audio",
                type="filepath",
                sources=["upload", "microphone"],
            )
            analyze_btn = gr.Button("Analyze", variant="primary", size="lg")

        with gr.Column(scale=2):
            transcript_out = gr.Textbox(
                label="📝 Transcript",
                lines=3,
                interactive=False,
            )
            emotion_out = gr.Textbox(
                label="🎭 Emotion & Sarcasm",
                interactive=False,
            )
            conflict_out = gr.Textbox(
                label="⚡ Lexical-Acoustic Conflict",
                interactive=False,
            )

    with gr.Row():
        with gr.Column():
            lexical_out = gr.Textbox(
                label="💬 Lexical Evidence (what the words suggest)",
                lines=2,
                interactive=False,
            )
        with gr.Column():
            acoustic_out = gr.Textbox(
                label="🔊 Acoustic Evidence (what the tone suggests)",
                lines=2,
                interactive=False,
            )

    reasoning_out = gr.Textbox(
        label="🧠 Reasoning",
        lines=3,
        interactive=False,
    )

    # Wire up the button
    analyze_btn.click(
        fn=analyze,
        inputs=[audio_input],
        outputs=[
            transcript_out,
            emotion_out,
            conflict_out,
            lexical_out,
            acoustic_out,
            reasoning_out,
        ],
    )

    gr.Markdown("""
    ---
    **Model**: Qwen2-Audio-7B-Instruct | **Device**: NVIDIA A100 80GB | **Project**: [GitHub](https://github.com)
    """)


if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
    )
