## Wav2Lip single-image lip-sync (prompt → TTS → Wav2Lip → MP4)

This project generates a 30–45 s lip-synced video from a single still face image using Wav2Lip. It converts your text prompt to speech, loops the static image to match the audio length, then runs Wav2Lip to synthesize the mouth motion. Outputs an `MP4`.

### What you get
- Python script `main.py`: prompt → TTS (offline) → image→video → Wav2Lip → `output/result.mp4`.
- Automatic download of Wav2Lip code and checkpoints on first run.
- Windows-friendly setup. CPU works; CUDA optional for speed.
- Optional wrappers: `run.ps1`, `run.sh`, and `Makefile`.
 - NEW: `multiseg.py` — generate multiple segments via LLM or provided text, TTS per segment, Wav2Lip per segment, cross-fade stitch with audio normalization.

---

## Prerequisites

- Python 3.9–3.11 recommended.
- FFmpeg installed and on PATH.
  - Windows (winget): `winget install Gyan.FFmpeg`
  - Windows (choco): `choco install ffmpeg`
  - macOS (brew): `brew install ffmpeg`
  - Linux (deb): `sudo apt-get update && sudo apt-get install -y ffmpeg`

- PyTorch (install that matches your system). Choose ONE of the following:
  - CPU only: `pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu`
  - CUDA 12.1: `pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121`
  - See the official selector if needed: `https://pytorch.org/get-started/locally/`

Notes
- First run will download Wav2Lip (GitHub zip) and checkpoints: `wav2lip_gan.pth` and `s3fd.pth`.
- `wav2lip_gan.pth` is fetched from a Hugging Face mirror first, then falls back to the original release URL if needed. Reference: [HF mirror](https://huggingface.co/spaces/capstonedubtrack/Indiclanguagedubbing/blob/416598a2eefa2f1b02bea859bda45f18208a53cb/wav2lip_gan.pth).
- The script uses offline Windows TTS via `pyttsx3` by default; no API keys needed. If it fails, it will fall back to `gTTS` (requires internet) if installed.
 - On Windows with Intel Iris Xe, you can install `torch-directml` to run the model on the iGPU (DirectML). Face detection remains on CPU.

---

## Quickstart (Windows PowerShell)

1) Create a virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2) Install dependencies (then install Torch per your hardware)

```powershell
pip install -r requirements.txt
# Choose ONE of the following
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
# or: pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

3) Run (female voice by default)

```powershell
python main.py --image path\to\face.jpg --prompt "Your 30–45 second text goes here."
### Multi-segment (LLM → TTS → W2L per chunk → crossfades → normalize)

```powershell
# Using OpenAI (set OPENAI_API_KEY), 3 segments ~12s, 1s cross-fade
python multiseg.py --image path\to\face.jpg --topic "Short intro about X" --segments 3 --segment_len 12 --xfade 1.0

# Or provide your own text (split into ~12s chunks automatically)
python multiseg.py --image path\to\face.jpg --text "Your full script here..." --segments 3 --segment_len 12 --xfade 1.0
```

Outputs under `output/multi/`, final merged file at `output/multi/result_merged.mp4`.


Change voice:

```powershell
# List installed SAPI voices
python main.py --list_voices

# Force a female voice (default) or pick by name substring (e.g., Zira, Aria, Jenny)
python main.py --image path\to\face.jpg --prompt "..." --voice female
python main.py --image path\to\face.jpg --prompt "..." --voice Zira
```
```

Output: `output/result.mp4`

If you already have a WAV file and want to skip TTS:

```powershell
python main.py --image path\to\face.jpg --audio path\to\speech.wav
```

---

## Quickstart (Bash / macOS / Linux)

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
# Pick one Torch line for your system (CPU shown)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu

python main.py --image path/to/face.jpg --prompt "Your 30–45 second text goes here."
```

---

## One-click wrappers (optional bonus)

- PowerShell: `./run.ps1 -Image path\to\face.jpg -Prompt "Text here..."`
- Bash: `./run.sh path/to/face.jpg "Text here..."`
- Makefile: `make run IMG=path/to/face.jpg PROMPT="Text here..."`

These will create a venv (if missing), install requirements, Torch CPU by default, then run `main.py`.

---

## How it works

1. TTS: Uses `pyttsx3` to synthesize speech to `output/tts.wav`.
2. Static video: Creates a looped video from your still image, letterboxed to 1280x720, matching the audio duration.
3. Wav2Lip: Downloads the original repo+checkpoints if missing, then runs `inference.py` to produce a lip-synced `output/result.mp4`.

The script avoids multi-segment stitching and streaming layers per the scope.

---

## Tips for a good result

- Use a high-resolution, front-facing portrait with clear lips and minimal occlusion.
- Keep head pose moderate; extreme angles reduce quality.
- Provide text that results in ~30–45 s of speech if you need that duration.

---

## Extending to multiple segments (short note)

To support multiple segments while keeping this pipeline simple:

1. Split your full text into segments (e.g., sentences).
2. Generate separate WAV files and static videos per segment.
3. Run Wav2Lip on each segment to get `segment_XX.mp4`.
4. Concatenate with FFmpeg:

```bash
# filelist.txt contains lines like:
# file 'output/segment_01.mp4'
# file 'output/segment_02.mp4'
ffmpeg -f concat -safe 0 -i filelist.txt -c copy output/final_concat.mp4
```

You can add cross-fades if desired:

```bash
ffmpeg -i output/segment_01.mp4 -i output/segment_02.mp4 \
  -filter_complex "[0:v][0:a][1:v][1:a]xfade=transition=fade:duration=0.5:offset=5.0;acrossfade=d=0.5" \
  -movflags +faststart -y output/crossfaded.mp4
```

---

## Troubleshooting

- Torch install fails or is slow on Windows: install matching wheel from the official index URL (CPU or CUDA) as shown above.
- FFmpeg not found: ensure `ffmpeg -version` works in your shell.
- First run downloads may be slow; checkpoints total ~400 MB.
- If `pyttsx3` voice is not satisfactory, install `gTTS` and run with `--tts gtts`.
 - Using Intel Iris Xe + DirectML: `pip install torch-directml`. Performance improves vs CPU; for speed, the script uses static frames, fps 20, and resize factor 2 by default.

---

## Acknowledgements

- Wav2Lip by Prajwal et al. (`https://github.com/Rudrabha/Wav2Lip`)


