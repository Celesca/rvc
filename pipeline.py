#!/usr/bin/env python3
"""
╔══════════════════════════════════════════════════════════════╗
║           RVC v2 Voice Clone Song Pipeline                   ║
║  Step 1 : Vocal Separation  (Demucs htdemucs)                ║
║  Step 2 : Voice Conversion  (RVC v2 — rvc-python)            ║
║  Step 3 : Audio Mixing      (pydub overlay)                  ║
╚══════════════════════════════════════════════════════════════╝

Usage:
  python pipeline.py --song input/song.mp3 --model models/voice.pth
  python pipeline.py --song input/song.mp3 --model models/voice.pth \\
                     --index models/voice.index --pitch 2 --device cuda

Arguments:
  --song      Path to the input song (MP3 / WAV / FLAC)
  --model     Path to the RVC v2 .pth model file
  --index     (Optional) Path to the .index file for better quality
  --pitch     (Optional) Pitch shift in semitones (default: 0)
  --device    (Optional) Device: cpu | mps | cuda  (default: auto-detect)
  --method    (Optional) f0 pitch method: rmvpe | harvest | crepe (default: rmvpe)
  --index_rate (Optional) Index influence 0.0–1.0 (default: 0.75)
  --output    (Optional) Output file path (default: output/final_<songname>.mp3)
"""

import argparse
import os
import sys
import shutil
import subprocess
from pathlib import Path

# ──────────────────────────────────────────────────────────────
# Pretty console output
# ──────────────────────────────────────────────────────────────
try:
    from rich.console import Console
    from rich.panel import Panel
    from rich.progress import track
    console = Console()
    def banner(text, style="bold cyan"):
        console.print(Panel(text, style=style, expand=False))
    def info(msg):  console.print(f"[cyan]ℹ[/cyan]  {msg}")
    def ok(msg):    console.print(f"[green]✔[/green]  {msg}")
    def warn(msg):  console.print(f"[yellow]⚠[/yellow]  {msg}")
    def err(msg):   console.print(f"[red]✘[/red]  {msg}")
except ImportError:
    def banner(t, **_): print(f"\n{'='*60}\n{t}\n{'='*60}")
    def info(m):  print(f"[INFO]  {m}")
    def ok(m):    print(f"[OK]    {m}")
    def warn(m):  print(f"[WARN]  {m}")
    def err(m):   print(f"[ERR]   {m}")


# ──────────────────────────────────────────────────────────────
# Step 1 — Vocal Separation via Demucs
# ──────────────────────────────────────────────────────────────
def separate_vocals(song_path: Path, separated_dir: Path) -> tuple[Path, Path]:
    """
    Runs Demucs htdemucs to split the song into vocals and no_vocals.
    Returns (vocals_path, no_vocals_path).
    """
    banner("Step 1 / 3 — Vocal Separation (Demucs)")
    info(f"Input  : {song_path}")
    info(f"Output : {separated_dir}/")

    try:
        import demucs.separate
    except ImportError:
        err("Demucs not installed. Run: pip install demucs")
        sys.exit(1)

    separated_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable, "-m", "demucs",
        "--two-stems", "vocals",
        "--out", str(separated_dir),
        str(song_path),
    ]
    info(f"Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=False)
    if result.returncode != 0:
        err("Demucs separation failed!")
        sys.exit(1)

    # Demucs places files under separated_dir/htdemucs/<song_stem>/
    song_stem = song_path.stem
    model_name = "htdemucs"

    vocals_path    = separated_dir / model_name / song_stem / "vocals.wav"
    no_vocals_path = separated_dir / model_name / song_stem / "no_vocals.wav"

    if not vocals_path.exists():
        # Try alternate layout
        for p in separated_dir.rglob("vocals.wav"):
            vocals_path = p
            no_vocals_path = p.parent / "no_vocals.wav"
            break

    if not vocals_path.exists() or not no_vocals_path.exists():
        err(f"Expected separated files not found. Check {separated_dir}/")
        sys.exit(1)

    ok(f"Vocals      → {vocals_path}")
    ok(f"Instrumental→ {no_vocals_path}")
    return vocals_path, no_vocals_path


# ──────────────────────────────────────────────────────────────
# Step 2 — RVC v2 Voice Conversion
# ──────────────────────────────────────────────────────────────
def convert_voice(
    vocals_path: Path,
    model_path: Path,
    index_path: Path | None,
    pitch: int,
    device: str,
    f0_method: str,
    index_rate: float,
    output_dir: Path,
) -> Path:
    """
    Applies the RVC v2 model to the isolated vocals.
    Returns path to the converted vocals WAV.
    """
    banner("Step 2 / 3 — RVC v2 Voice Conversion")
    info(f"Vocals   : {vocals_path}")
    info(f"Model    : {model_path}")
    info(f"Index    : {index_path or 'None (will use model only)'}")
    info(f"Pitch    : {pitch:+d} semitones")
    info(f"Device   : {device}")
    info(f"f0 method: {f0_method}")

    try:
        from rvc_python.infer import RVCInference
    except ImportError:
        err("rvc-python not installed. Run: pip install rvc-python")
        sys.exit(1)

    output_dir.mkdir(parents=True, exist_ok=True)
    converted_path = output_dir / "converted_vocals.wav"

    rvc = RVCInference(device=device)
    rvc.load_model(str(model_path))

    rvc.infer_file(
        input_path=str(vocals_path),
        output_path=str(converted_path),
        f0_up_key=pitch,
        f0_method=f0_method,
        index_path=str(index_path) if index_path else "",
        index_rate=index_rate,
        protect=0.33,
        filter_radius=3,
        resample_sr=0,
        rms_mix_rate=0.25,
    )

    if not converted_path.exists():
        err("RVC conversion produced no output file!")
        sys.exit(1)

    ok(f"Converted vocals → {converted_path}")
    return converted_path


# ──────────────────────────────────────────────────────────────
# Step 3 — Mix Converted Vocals with Instrumental
# ──────────────────────────────────────────────────────────────
def mix_audio(
    converted_vocals: Path,
    no_vocals: Path,
    output_path: Path,
    vocal_gain_db: float = 0.0,
) -> Path:
    """
    Overlays the converted vocals onto the instrumental track.
    Returns path to the final mixed MP3.
    """
    banner("Step 3 / 3 — Mixing Audio")
    info(f"Vocals      : {converted_vocals}")
    info(f"Instrumental: {no_vocals}")
    info(f"Output      : {output_path}")

    try:
        from pydub import AudioSegment
    except ImportError:
        err("pydub not installed. Run: pip install pydub")
        sys.exit(1)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    vocal_seg = AudioSegment.from_wav(str(converted_vocals))
    instru_seg = AudioSegment.from_wav(str(no_vocals))

    # Normalise lengths (pad shorter with silence)
    if len(vocal_seg) < len(instru_seg):
        from pydub import silence as _sil
        pad = AudioSegment.silent(duration=len(instru_seg) - len(vocal_seg),
                                  frame_rate=vocal_seg.frame_rate)
        vocal_seg = vocal_seg + pad
    else:
        from pydub import AudioSegment as _AS
        pad = _AS.silent(duration=len(vocal_seg) - len(instru_seg),
                         frame_rate=instru_seg.frame_rate)
        instru_seg = instru_seg + pad

    # Optional gain adjustment on vocals
    if vocal_gain_db != 0.0:
        vocal_seg = vocal_seg + vocal_gain_db

    final = instru_seg.overlay(vocal_seg)

    ext = output_path.suffix.lstrip(".")
    final.export(str(output_path), format=ext if ext in ("mp3", "wav", "flac") else "mp3",
                 bitrate="320k" if ext == "mp3" else None)

    ok(f"Final song → {output_path}")
    return output_path


# ──────────────────────────────────────────────────────────────
# Device Auto-detection
# ──────────────────────────────────────────────────────────────
def auto_device() -> str:
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"


# ──────────────────────────────────────────────────────────────
# CLI Entry Point
# ──────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(
        description="RVC v2 Voice Clone Song Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument("--song",       required=True,  help="Path to input song (MP3/WAV/FLAC)")
    p.add_argument("--model",      required=True,  help="Path to RVC v2 .pth model file")
    p.add_argument("--index",      default=None,   help="Path to .index file (optional but recommended)")
    p.add_argument("--pitch",      type=int, default=0, help="Pitch shift in semitones (default: 0)")
    p.add_argument("--device",     default=None,   help="Device: cpu | mps | cuda (default: auto)")
    p.add_argument("--method",     default="rmvpe",
                   choices=["rmvpe", "harvest", "crepe", "pm"],
                   help="f0 pitch extraction method (default: rmvpe)")
    p.add_argument("--index_rate", type=float, default=0.75,
                   help="Index influence 0.0–1.0 (default: 0.75)")
    p.add_argument("--vocal_gain", type=float, default=0.0,
                   help="Vocal volume adjust in dB, e.g. 2.0 to boost (default: 0)")
    p.add_argument("--output",     default=None,   help="Output path (default: output/final_<song>.mp3)")
    p.add_argument("--keep_separated", action="store_true",
                   help="Keep the intermediate separated/ files after processing")
    return p.parse_args()


def main():
    banner("🎤  RVC v2 Voice Clone Song Pipeline  🎵", style="bold magenta")

    args = parse_args()

    song_path  = Path(args.song).resolve()
    model_path = Path(args.model).resolve()
    index_path = Path(args.index).resolve() if args.index else None
    device     = args.device or auto_device()

    # Validate inputs
    if not song_path.exists():
        err(f"Song not found: {song_path}")
        sys.exit(1)
    if not model_path.exists():
        err(f"Model not found: {model_path}")
        sys.exit(1)
    if index_path and not index_path.exists():
        warn(f"Index file not found: {index_path} — proceeding without it")
        index_path = None

    project_root  = Path(__file__).parent
    separated_dir = project_root / "separated"
    output_dir    = project_root / "output"

    output_path = Path(args.output).resolve() if args.output else \
                  output_dir / f"final_{song_path.stem}.mp3"

    info(f"Auto-detected device: {device}")

    # ── Run pipeline ──────────────────────────────────────────
    vocals_path, no_vocals_path = separate_vocals(song_path, separated_dir)

    converted_vocals = convert_voice(
        vocals_path=vocals_path,
        model_path=model_path,
        index_path=index_path,
        pitch=args.pitch,
        device=device,
        f0_method=args.method,
        index_rate=args.index_rate,
        output_dir=output_dir,
    )

    final_path = mix_audio(
        converted_vocals=converted_vocals,
        no_vocals=no_vocals_path,
        output_path=output_path,
        vocal_gain_db=args.vocal_gain,
    )

    if not args.keep_separated:
        shutil.rmtree(separated_dir, ignore_errors=True)
        info("Cleaned up intermediate separated/ files.")

    banner(f"✅  Done!  Final song saved to:\n    {final_path}", style="bold green")


if __name__ == "__main__":
    main()
