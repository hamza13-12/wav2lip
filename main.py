import argparse
import os
import sys
import shutil
import subprocess
import time
import wave
from pathlib import Path

import numpy as np
import soundfile as sf
import requests


PROJECT_ROOT = Path(__file__).parent.resolve()
OUTPUT_DIR = PROJECT_ROOT / "output"
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"
WAV2LIP_DIR = PROJECT_ROOT / "third_party" / "Wav2Lip"
FACE_DET_PTH = WAV2LIP_DIR / "face_detection" / "detection" / "sfd" / "s3fd.pth"
GAN_CKPT = PROJECT_ROOT / "checkpoints" / "wav2lip_gan.pth"


WAV2LIP_REPO_ZIP = "https://codeload.github.com/Rudrabha/Wav2Lip/zip/refs/heads/master"
HF_WAV2LIP_GAN_URL = (
    "https://huggingface.co/spaces/capstonedubtrack/Indiclanguagedubbing/resolve/"
    "416598a2eefa2f1b02bea859bda45f18208a53cb/wav2lip_gan.pth"
)
WAV2LIP_RELEASE_GAN = "https://github.com/Rudrabha/Wav2Lip/releases/download/v1.0/wav2lip_gan.pth"
S3FD_PTH_URL = "https://www.adrianbulat.com/downloads/python-fan/s3fd-619a316812.pth"


def ensure_dirs() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
    (WAV2LIP_DIR / "face_detection" / "detection" / "sfd").mkdir(parents=True, exist_ok=True)


def cmd_ok(cmd: list[str]) -> bool:
    try:
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        return True
    except Exception:
        return False


def ensure_ffmpeg() -> None:
    if not cmd_ok(["ffmpeg", "-version"]):
        raise RuntimeError("FFmpeg not found on PATH. Please install FFmpeg and try again.")


def download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        with open(dest, "wb") as f:
            for chunk in r.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)


def unzip_to(zip_path: Path, dest_dir: Path) -> None:
    import zipfile

    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(dest_dir)


def ensure_wav2lip_repo() -> None:
    if WAV2LIP_DIR.exists() and (WAV2LIP_DIR / "inference.py").exists():
        return

    tmp_zip = OUTPUT_DIR / "wav2lip.zip"
    print("Downloading Wav2Lip repository...")
    download_file(WAV2LIP_REPO_ZIP, tmp_zip)
    tmp_extract = OUTPUT_DIR / "wav2lip_zip_extract"
    if tmp_extract.exists():
        shutil.rmtree(tmp_extract)
    unzip_to(tmp_zip, tmp_extract)

    # The zip extracts to Wav2Lip-master
    extracted_dir = None
    for cand in tmp_extract.iterdir():
        if cand.is_dir() and cand.name.startswith("Wav2Lip-"):
            extracted_dir = cand
            break
    if extracted_dir is None:
        raise RuntimeError("Failed to locate extracted Wav2Lip directory")
    WAV2LIP_DIR.parent.mkdir(parents=True, exist_ok=True)
    if WAV2LIP_DIR.exists():
        shutil.rmtree(WAV2LIP_DIR)
    shutil.move(str(extracted_dir), str(WAV2LIP_DIR))
    tmp_zip.unlink(missing_ok=True)
    shutil.rmtree(tmp_extract, ignore_errors=True)


def ensure_checkpoints() -> None:
    if not GAN_CKPT.exists():
        print("Fetching wav2lip_gan.pth (Hugging Face)...")
        try:
            download_file(HF_WAV2LIP_GAN_URL, GAN_CKPT)
        except Exception as hf_err:
            print("HF download failed; trying GitHub release...")
            try:
                download_file(WAV2LIP_RELEASE_GAN, GAN_CKPT)
            except Exception as gh_err:
                raise RuntimeError(
                    "Failed to download wav2lip_gan.pth from Hugging Face and GitHub. "
                    "You can manually place it at 'checkpoints/wav2lip_gan.pth'."
                ) from gh_err

    if not FACE_DET_PTH.exists():
        print("Downloading s3fd.pth (face detector)...")
        download_file(S3FD_PTH_URL, FACE_DET_PTH)


def _select_pyttsx3_voice(engine, preference: str | None) -> None:
    if not preference:
        return
    try:
        voices = engine.getProperty('voices')
    except Exception:
        return
    pref = preference.lower()
    selected_id = None

    # Helper to pick by substring in name/id
    def pick_by_substring(substrs: list[str]):
        nonlocal selected_id
        for v in voices:
            name = getattr(v, 'name', '') or ''
            vid = getattr(v, 'id', '') or ''
            s = (name + ' ' + vid).lower()
            if any(sub in s for sub in substrs):
                selected_id = v.id
                return True
        return False

    # Common Windows SAPI voices
    if pref in ("female", "woman", "women"):
        if not pick_by_substring(["zira", "aria", "jenny", "female", "woman"]):
            # fallback: pick any voice that isn't obviously male
            pick_by_substring(["female", "woman"]) or pick_by_substring(["zira"])  # best effort
    elif pref in ("male", "man", "men"):
        if not pick_by_substring(["david", "guy", "male", "man"]):
            pick_by_substring(["male", "man"]) or pick_by_substring(["david"])  # best effort
    else:
        # Match by substring on provided preference
        pick_by_substring([pref])

    if selected_id:
        try:
            engine.setProperty('voice', selected_id)
        except Exception:
            pass


def synthesize_tts(text: str, out_wav: Path, tts_engine: str = "pyttsx3", voice: str | None = None) -> None:
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    if tts_engine == "gtts":
        from gtts import gTTS
        tmp_mp3 = out_wav.with_suffix(".mp3")
        gTTS(text=text, lang="en").save(tmp_mp3.as_posix())
        # convert to wav for stable handling
        subprocess.run([
            "ffmpeg", "-y", "-i", tmp_mp3.as_posix(), "-ar", "16000", "-ac", "1", out_wav.as_posix()
        ], check=True)
        tmp_mp3.unlink(missing_ok=True)
        return

    # default: pyttsx3 (offline Windows-friendly)
    import pyttsx3

    engine = pyttsx3.init()
    _select_pyttsx3_voice(engine, voice)
    # Try to set a reasonable speaking rate
    rate = engine.getProperty('rate')
    engine.setProperty('rate', int(rate * 0.9))
    engine.save_to_file(text, out_wav.as_posix())
    engine.runAndWait()


def get_wav_duration_seconds(wav_path: Path) -> float:
    data, sr = sf.read(wav_path.as_posix())
    if isinstance(data, np.ndarray):
        num_samples = data.shape[0]
    else:
        num_samples = len(data)
    return float(num_samples) / float(sr)


def make_static_video(image_path: Path, duration_sec: float, out_mp4: Path) -> None:
    # Create 1280x720 letterboxed static video matching audio duration
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    vf = (
        "scale=1280:720:flags=lanczos:force_original_aspect_ratio=decrease,"
        "pad=1280:720:(1280-iw)/2:(720-ih)/2:black,"
        "format=yuv420p"
    )
    cmd = [
        "ffmpeg", "-y",
        "-loop", "1",
        "-i", image_path.as_posix(),
        "-t", f"{duration_sec:.3f}",
        "-vf", vf,
        "-r", "25",
        "-pix_fmt", "yuv420p",
        "-c:v", "libx264",
        out_mp4.as_posix(),
    ]
    subprocess.run(cmd, check=True)


def run_wav2lip(face_video: Path, audio_wav: Path, out_mp4: Path, use_gan: bool = True) -> None:
    script = WAV2LIP_DIR / "inference.py"
    if not script.exists():
        raise RuntimeError("Wav2Lip not found. Ensure download completed.")

    ckpt_path = GAN_CKPT if use_gan else (CHECKPOINTS_DIR / "wav2lip.pth")
    # Ensure temp dir used by Wav2Lip exists to avoid Windows path issues
    temp_dir = WAV2LIP_DIR / "temp"
    temp_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        script.as_posix(),
        "--checkpoint_path", ckpt_path.as_posix(),
        "--face", face_video.as_posix(),
        "--audio", audio_wav.as_posix(),
        "--outfile", out_mp4.as_posix(),
        "--static", "True",
        "--fps", "20",
        "--pads", "0", "10", "0", "0",
        "--resize_factor", "2",
        "--face_det_batch_size", "4",
        "--wav2lip_batch_size", "8",
        "--nosmooth",
    ]
    # Ensure we run from repo root for relative imports
    subprocess.run(cmd, cwd=WAV2LIP_DIR.as_posix(), check=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Prompt → TTS → Wav2Lip → MP4 (single image)")
    p.add_argument("--image", required=True, help="Path to face image")
    p.add_argument("--prompt", default=None, help="Text to speak (if --audio not provided)")
    p.add_argument("--audio", default=None, help="Path to pre-recorded WAV (mono preferred)")
    p.add_argument("--tts", default="pyttsx3", choices=["pyttsx3", "gtts"], help="TTS engine to use")
    p.add_argument("--voice", default="female", help="TTS voice preference: 'female', 'male', or substring (e.g., 'Zira')")
    p.add_argument("--list_voices", action="store_true", help="List available TTS voices and exit")
    p.add_argument("--outfile", default=str(OUTPUT_DIR / "result.mp4"), help="Output MP4 path")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    ensure_dirs()
    ensure_ffmpeg()
    ensure_wav2lip_repo()
    ensure_checkpoints()

    if args.list_voices:
        try:
            import pyttsx3
            engine = pyttsx3.init()
            voices = engine.getProperty('voices')
            print("Available voices:")
            for idx, v in enumerate(voices):
                print(f"[{idx}] name='{getattr(v, 'name', '')}' id='{getattr(v, 'id', '')}'")
        except Exception as e:
            print(f"Failed to list voices: {e}")
        return

    image_path = Path(args.image)
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    tts_wav = OUTPUT_DIR / "tts.wav"
    if args.audio:
        audio_wav = Path(args.audio)
        if not audio_wav.exists():
            raise FileNotFoundError(f"Audio not found: {audio_wav}")
    else:
        if not args.prompt:
            raise ValueError("Provide --prompt or --audio")
        print("Synthesizing TTS...")
        synthesize_tts(args.prompt, tts_wav, tts_engine=args.tts, voice=args.voice)
        audio_wav = tts_wav

    duration = get_wav_duration_seconds(audio_wav)
    print(f"Audio duration: {duration:.2f}s")

    static_mp4 = OUTPUT_DIR / "static.mp4"
    print("Creating static video...")
    make_static_video(image_path, duration, static_mp4)

    out_mp4 = Path(args.outfile)
    print("Running Wav2Lip (this may take several minutes)...")
    run_wav2lip(static_mp4, audio_wav, out_mp4, use_gan=True)
    # Verify output exists; if not, try muxing the intermediate AVI if present
    if not out_mp4.exists() or out_mp4.stat().st_size == 0:
        avi_path = WAV2LIP_DIR / "temp" / "result.avi"
        if avi_path.exists() and avi_path.stat().st_size > 0:
            print("Final MP4 missing; muxing from intermediate AVI...")
            subprocess.run([
                "ffmpeg", "-y", "-i", audio_wav.as_posix(), "-i", avi_path.as_posix(),
                "-c:v", "libx264", "-c:a", "aac", "-shortest", out_mp4.as_posix()
            ], check=True)
        else:
            raise RuntimeError("Wav2Lip did not produce output. Try reducing load: resize_factor=3, fps=15, or base checkpoint.")

    print(f"Done. Output saved to: {out_mp4}")


if __name__ == "__main__":
    main()


