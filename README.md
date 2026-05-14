# RVC v2 Voice Clone Song Pipeline

> Convert any song to a cloned voice using **RVC v2** — with vocal separation, inference, and audio mixing in a single command.

---

## 🚀 Quick Start

### 1. Install dependencies

```bash
# Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate   # macOS/Linux
# venv\Scripts\activate   # Windows

pip install -r requirements.txt
```

> ⚠️ **ffmpeg** must be installed on your system:
> - macOS: `brew install ffmpeg`
> - Ubuntu: `sudo apt install ffmpeg`
> - Windows: [Download ffmpeg](https://ffmpeg.org/download.html) and add to PATH

### 2. Add your files

```
models/   ← drop your .pth and .index files here
input/    ← drop your song MP3/WAV here
```

### 3. Run the pipeline (CLI)

```bash
python pipeline.py \
  --song   input/mysong.mp3 \
  --model  models/voice.pth \
  --index  models/voice.index \
  --pitch  0 \
  --device auto
```

### 4. Or use the Web UI

```bash
python app.py
```

Then open **http://127.0.0.1:7860** in your browser — drag and drop your files and hit **Convert**!

---

## 📁 Project Structure

```
Final-Project-GenAI/
├── pipeline.py          # Main CLI pipeline (3-step)
├── app.py               # Gradio web UI
├── requirements.txt     # Python dependencies
├── fine_tune_guide.md   # Training your own voice model
├── README.md            # This file
│
├── models/              # Drop your .pth and .index files here
│   ├── voice.pth
│   └── voice.index
│
├── input/               # Drop your song here
│   └── song.mp3
│
├── separated/           # Auto-created: Demucs output
└── output/              # Auto-created: Final mixed song
```

---

## ⚙️ Pipeline Architecture

```
[Song MP3/WAV]
      │
      ▼  Step 1 — Demucs htdemucs (vocal separation)
      ├── vocals.wav         (isolated singing)
      └── no_vocals.wav      (instrumental track)
              │
              ▼  Step 2 — RVC v2 Inference (rvc-python)
        converted_vocals.wav
                │
                ▼  Step 3 — pydub overlay + export
           final_<song>.mp3  ✅
```

---

## 🎛️ CLI Arguments

| Argument | Default | Description |
|---|---|---|
| `--song` | *(required)* | Path to input song |
| `--model` | *(required)* | Path to `.pth` model |
| `--index` | None | Path to `.index` file (optional) |
| `--pitch` | 0 | Pitch shift in semitones (-24 to +24) |
| `--device` | auto | `cpu` / `mps` / `cuda` |
| `--method` | rmvpe | f0 method: `rmvpe` / `harvest` / `crepe` / `pm` |
| `--index_rate` | 0.75 | Index influence (0.0–1.0) |
| `--vocal_gain` | 0.0 | Vocal volume boost in dB |
| `--output` | auto | Custom output path |
| `--keep_separated` | False | Keep intermediate separated files |

---

## 🤖 Device Selection

| Device | When to use |
|---|---|
| `cuda` | NVIDIA GPU — fastest, best quality |
| `mps` | Apple Silicon (M1/M2/M3) — good speed |
| `cpu` | Any machine — slow but works |
| `auto` | Let the script detect the best option |

---

## 🔍 Where to Find RVC v2 Models

1. **Hugging Face** — Search [`rvc model`](https://huggingface.co/models?search=rvc)
2. **AI Hub** — Join the [AI Hub Discord](https://discord.gg/aihub) for community voice models
3. **Train your own** — See [`fine_tune_guide.md`](./fine_tune_guide.md) for step-by-step training

---

## 🎤 Fine-Tuning Your Own Voice

See **[`fine_tune_guide.md`](./fine_tune_guide.md)** for the complete guide.

**TL;DR:**
1. Collect 5–10 min of clean voice recordings
2. Use [RVC WebUI](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI) or Google Colab
3. Train for 150–300 epochs with `rmvpe_gpu`
4. Export `.pth` + `.index` → drop into `models/`

---

## 🛠️ Troubleshooting

| Problem | Fix |
|---|---|
| `ffmpeg not found` | Install ffmpeg (see Quick Start) |
| `CUDA out of memory` | Reduce batch size; use `--device cpu` |
| Vocals sound robotic | Try `--method harvest`; ensure clean input |
| Pitch too high/low | Adjust `--pitch` by ±2–6 semitones |
| Vocals too quiet in mix | Add `--vocal_gain 3` (dB boost) |
| Demucs slow on CPU | Normal — it takes 2–5× song length on CPU |

---

## 📄 License

This project is for **educational and personal use** only.
Always respect copyright when using songs and voice models.

---

Made with ❤️ using [RVC-Project](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI), [Demucs](https://github.com/facebookresearch/demucs), and [Gradio](https://gradio.app/).
