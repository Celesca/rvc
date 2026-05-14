# Fine-Tuning Your Own RVC v2 Voice Model

This guide walks you through training a **custom RVC v2 voice model** from scratch using the official [RVC-Project WebUI](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI).

---

## Hardware Requirements

| | Minimum | Recommended |
|---|---|---|
| GPU | NVIDIA 6 GB VRAM | NVIDIA 12 GB+ VRAM |
| RAM | 16 GB | 32 GB |
| Storage | 10 GB free | 20 GB free |
| OS | Windows / Linux | Linux |

> **Mac users (Apple Silicon):** Training on MPS is partially supported but slow and sometimes unstable. Using Google Colab is strongly recommended.

---

## Option A — Local Training (with NVIDIA GPU)

### 1. Clone the Official Repo

```bash
git clone https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI
cd Retrieval-based-Voice-Conversion-WebUI
pip install -r requirements.txt
```

### 2. Download Base Models

```bash
python tools/download_models.py
```

This downloads `hubert_base.pt`, `rmvpe.pt`, and other required checkpoints.

### 3. Prepare Your Dataset

- Collect **5–15 minutes** of clean audio from the target voice
- Use only **solo recordings** — no background music, reverb, or noise
- Format: **WAV, 44100 Hz, mono or stereo**
- Place all files in one folder, e.g., `dataset/myvoice/`

> **Tip**: The more clean audio you have, the better the result. 10 minutes is a sweet spot.

### 4. Launch the WebUI

```bash
python infer-web.py
```

Open `http://127.0.0.1:7865` in your browser.

### 5. Training Steps (Train Tab)

1. **Experiment Name** — Enter a unique name (e.g., `myvoice_v2`)
2. **Target Sample Rate** — Select `40k` (RVC v2 standard)
3. **Version** — Select **v2**
4. **Dataset Folder** — Enter the path to your `dataset/myvoice/` folder
5. **Number of CPU Processes** — Set to number of CPU cores (e.g., 8)
6. **Click "Process Data"** — Wait for _"end pre-process"_

7. **f0 Method** — Select `rmvpe_gpu` (best quality)
8. **Click "Feature Extraction"** — Wait for _"all-feature-done"_

9. **Training Parameters:**

| Parameter | Recommended Value |
|---|---|
| Save Frequency | 10 |
| Total Epochs | 150–300 |
| Batch Size | 4–8 (based on VRAM) |
| Cache Dataset in GPU | ✅ (if VRAM > 10 GB) |

10. **Click "Train Model"** — Training begins. Watch the loss drop over epochs.

### 6. Retrieve Your Model Files

After training, your `.pth` and `.index` files are saved to:
```
logs/myvoice_v2/
├── myvoice_v2_e200_s1234.pth   ← model weights
└── added_IVF...index           ← feature index
```

Copy these into the `models/` folder of this project, then run:

```bash
python pipeline.py --song input/song.mp3 --model models/myvoice_v2_e200.pth \
                   --index models/added_IVF.index
```

---

## Option B — Google Colab Training (No GPU required locally)

Useful if you're on Mac or don't have an NVIDIA GPU.

### 1. Use the Community Colab Notebook

Search for **"RVC v2 Colab"** on GitHub or Google. A maintained notebook will:
- Install all dependencies on the Colab GPU
- Provide a Gradio WebUI via a proxy URL
- Allow you to upload your dataset from Google Drive

### 2. Mount Google Drive

In the notebook, mount your Drive to persist the trained model:

```python
from google.colab import drive
drive.mount('/content/drive')
```

Save your dataset to `My Drive/rvc_dataset/myvoice/` and point the WebUI to that path.

### 3. Download the Output Files

After training, download the `.pth` and `.index` files from:
```
/content/Retrieval-based-Voice-Conversion-WebUI/logs/myvoice_v2/
```

And place them into the `models/` directory of this project.

---

## Training Quality Tips

| Issue | Fix |
|---|---|
| Model sounds robotic | Increase epochs; use higher quality dataset |
| Model sounds too "nasal" | Try `harvest` f0 method instead of `rmvpe` |
| Pitch is wrong | Adjust `--pitch` semitones in `pipeline.py` |
| Too much accent from source | Lower `--index_rate` (e.g., 0.5) |
| Artifacts / crackling | Lower batch size; check GPU VRAM |

---

## Recommended Epoch Count by Dataset Size

| Dataset Length | Recommended Epochs |
|---|---|
| 2–5 minutes | 200–400 |
| 5–10 minutes | 150–250 |
| 10–30 minutes | 100–200 |
| 30+ minutes | 80–150 |

---

## Resources

- [Official RVC WebUI GitHub](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI)
- [RVC v2 Training Wiki](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI/wiki)
- [UVR5 — Vocal isolation for dataset preparation](https://github.com/Anjok07/ultimatevocalremovergui)
- [Hugging Face RVC models](https://huggingface.co/models?search=rvc)
