#!/usr/bin/env python3
"""
RVC v2 Voice Clone Song Pipeline — Gradio Web UI
─────────────────────────────────────────────────
Provides a browser-based drag-and-drop interface for the pipeline.

Launch:
  python app.py
Then open http://127.0.0.1:7860 in your browser.
"""

import os
import sys
import shutil
import tempfile
from pathlib import Path

# ──────────────────────────────────────────────────────────────
# Imports
# ──────────────────────────────────────────────────────────────
try:
    import gradio as gr
except ImportError:
    print("[ERROR] gradio not installed. Run: pip install gradio")
    sys.exit(1)

# Import pipeline functions
from pipeline import (
    separate_vocals,
    convert_voice,
    mix_audio,
    auto_device,
)

PROJECT_ROOT = Path(__file__).parent
MODELS_DIR   = PROJECT_ROOT / "models"
MODELS_DIR.mkdir(exist_ok=True)


# ──────────────────────────────────────────────────────────────
# Core Processing Function
# ──────────────────────────────────────────────────────────────
def run_pipeline(
    song_file,
    model_file,
    index_file,
    pitch,
    device_choice,
    f0_method,
    index_rate,
    vocal_gain,
    progress=gr.Progress(track_tqdm=True),
):
    """Called by the Gradio interface when the user clicks Convert."""
    if song_file is None:
        return None, "❌ Please upload a song file."
    if model_file is None:
        return None, "❌ Please upload an RVC .pth model file."

    # Work in a temp directory so concurrent users don't clash
    work_dir = Path(tempfile.mkdtemp(prefix="rvc_pipeline_"))
    try:
        song_path  = Path(song_file.name)
        model_path = Path(model_file.name)
        index_path = Path(index_file.name) if index_file else None

        device = "auto" if device_choice == "Auto" else device_choice.lower()
        if device == "auto":
            device = auto_device()

        progress(0, desc="Step 1/3 — Separating vocals…")
        separated_dir = work_dir / "separated"
        vocals_path, no_vocals_path = separate_vocals(song_path, separated_dir)

        progress(0.4, desc="Step 2/3 — RVC v2 voice conversion…")
        converted_vocals = convert_voice(
            vocals_path=vocals_path,
            model_path=model_path,
            index_path=index_path,
            pitch=int(pitch),
            device=device,
            f0_method=f0_method,
            index_rate=float(index_rate),
            output_dir=work_dir / "output",
        )

        progress(0.85, desc="Step 3/3 — Mixing audio…")
        final_path = work_dir / "output" / f"final_{song_path.stem}.mp3"
        mix_audio(
            converted_vocals=converted_vocals,
            no_vocals=no_vocals_path,
            output_path=final_path,
            vocal_gain_db=float(vocal_gain),
        )

        progress(1.0, desc="Done!")

        # Copy final to persistent output folder
        persistent_out = PROJECT_ROOT / "output"
        persistent_out.mkdir(exist_ok=True)
        dest = persistent_out / final_path.name
        shutil.copy2(str(final_path), str(dest))

        return str(final_path), f"✅ Conversion complete!\nSaved to: {dest}"

    except Exception as e:
        import traceback
        return None, f"❌ Error: {e}\n\n{traceback.format_exc()}"
    # Note: we intentionally leave work_dir for Gradio to serve the audio file


# ──────────────────────────────────────────────────────────────
# Build Gradio UI
# ──────────────────────────────────────────────────────────────
css = """
body { font-family: 'Inter', sans-serif; background: #0f0f0f; color: #e0e0e0; }
.gradio-container { max-width: 900px; margin: auto; }
.gr-button-primary { background: linear-gradient(135deg, #7c3aed, #2563eb) !important;
                     border: none !important; color: white !important;
                     font-weight: 700 !important; border-radius: 10px !important; }
.gr-button-primary:hover { opacity: 0.88; transform: translateY(-1px); }
footer { display: none !important; }
"""

with gr.Blocks(
    title="RVC v2 Voice Clone Song Pipeline",
    theme=gr.themes.Soft(primary_hue="violet", neutral_hue="slate"),
    css=css,
) as demo:

    gr.Markdown(
        """
        # 🎤 RVC v2 Voice Clone Song Pipeline
        **Convert any song to a cloned voice using RVC v2.**
        Upload your song and an RVC `.pth` model, then hit **Convert**!
        
        > **Pipeline**: Song → Vocal Separation (Demucs) → RVC v2 Inference → Final Mix
        """
    )

    with gr.Row():
        # ── Left Column: Inputs ───────────────────────────────
        with gr.Column(scale=1):
            gr.Markdown("### 📁 Input Files")
            song_input = gr.File(
                label="🎵 Song File (MP3 / WAV / FLAC)",
                file_types=["audio"],
                elem_id="song_input",
            )
            model_input = gr.File(
                label="🤖 RVC Model (.pth)",
                file_types=[".pth"],
                elem_id="model_input",
            )
            index_input = gr.File(
                label="📑 Index File (.index) — Optional",
                file_types=[".index"],
                elem_id="index_input",
            )

        # ── Right Column: Settings ────────────────────────────
        with gr.Column(scale=1):
            gr.Markdown("### ⚙️ Conversion Settings")
            pitch_slider = gr.Slider(
                label="🎵 Pitch Shift (semitones)",
                minimum=-24, maximum=24, value=0, step=1,
                info="0 = same pitch. Negative = lower, Positive = higher.",
            )
            index_rate_slider = gr.Slider(
                label="📊 Index Influence Rate",
                minimum=0.0, maximum=1.0, value=0.75, step=0.05,
                info="Higher = more similar to training voice (0.75 recommended).",
            )
            vocal_gain_slider = gr.Slider(
                label="🔊 Vocal Volume Boost (dB)",
                minimum=-10.0, maximum=10.0, value=0.0, step=0.5,
                info="Increase if vocals are too quiet in the final mix.",
            )
            device_dropdown = gr.Dropdown(
                label="💻 Device",
                choices=["Auto", "CPU", "CUDA", "MPS"],
                value="Auto",
                info="Auto detects CUDA → MPS → CPU.",
            )
            f0_dropdown = gr.Dropdown(
                label="🎼 f0 Pitch Method",
                choices=["rmvpe", "harvest", "crepe", "pm"],
                value="rmvpe",
                info="rmvpe = best quality (recommended).",
            )

    # ── Convert Button ────────────────────────────────────────
    with gr.Row():
        convert_btn = gr.Button("🚀 Convert Voice", variant="primary", size="lg")

    # ── Output ────────────────────────────────────────────────
    gr.Markdown("### 🎧 Output")
    with gr.Row():
        audio_output = gr.Audio(
            label="Final Song (converted voice)",
            type="filepath",
            elem_id="audio_output",
        )
        status_box = gr.Textbox(
            label="Status",
            lines=5,
            interactive=False,
            elem_id="status_box",
        )

    # ── Examples / Quick Tips ─────────────────────────────────
    with gr.Accordion("💡 Tips & Help", open=False):
        gr.Markdown(
            """
            ### How to use
            1. **Upload Song**: Drop any MP3, WAV, or FLAC file.
            2. **Upload Model**: Drop your RVC v2 `.pth` file (find community models on Hugging Face).
            3. **Upload Index** *(optional but recommended)*: The `.index` file that pairs with the model.
            4. **Adjust Pitch**: If the voice sounds too high/low, shift by semitones.
            5. **Hit Convert**: The pipeline will separate vocals, convert the voice, and mix the final song.

            ### Where to find RVC models
            - [🤗 Hugging Face – search "RVC model"](https://huggingface.co/models?search=rvc)
            - [AI Hub Discord community](https://discord.gg/aihub)

            ### Fine-tuning your own voice
            See `fine_tune_guide.md` in this project for step-by-step training instructions.
            """
        )

    # ── Wire up button ────────────────────────────────────────
    convert_btn.click(
        fn=run_pipeline,
        inputs=[
            song_input, model_input, index_input,
            pitch_slider, device_dropdown, f0_dropdown,
            index_rate_slider, vocal_gain_slider,
        ],
        outputs=[audio_output, status_box],
    )


# ──────────────────────────────────────────────────────────────
# Launch
# ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        show_api=False,
    )
