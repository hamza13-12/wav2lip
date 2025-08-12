import argparse
import os
import sys
import time
import json
import math
import subprocess
from pathlib import Path
from typing import List, Tuple

from openai import OpenAI
from dotenv import load_dotenv

load_dotenv(override=True)

from main import (
    ensure_dirs,
    ensure_ffmpeg,
    ensure_wav2lip_repo,
    ensure_checkpoints,
    synthesize_tts,
    get_wav_duration_seconds,
    make_static_video,
    run_wav2lip,
    OUTPUT_DIR,
)


def approx_words_for_seconds(seconds: float) -> int:
    # ~160 wpm ≈ 2.7 wps
    return max(15, int(seconds * 2.5))


def call_openai_chat(prompt: str, max_tokens: int = 800, retries: int = 3, timeout: int = 60) -> str:
    api_key = os.getenv("OPENAI_API_KEY")
    print("This is api_key", api_key)
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY not set. Set it or provide --text to skip LLM.")
    client = OpenAI(api_key=api_key, timeout=timeout)
    backoff = 2
    for attempt in range(1, retries + 1):
        try:
            resp = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": "You write short, natural sounding spoken text."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.8,
                max_tokens=max_tokens,
            )
            print("This is resp", resp)
            return (resp.choices[0].message.content or "").strip()
        except Exception:
            if attempt == retries:
                raise
            time.sleep(backoff)
            backoff *= 2


def generate_segments_via_llm(topic: str, num_segments: int, segment_len_s: int) -> List[str]:
    target_words = approx_words_for_seconds(segment_len_s)
    prompt = (
        f"Write {num_segments} consecutive spoken paragraphs about: '{topic}'. "
        f"Each paragraph should be ~{target_words} words (about {segment_len_s} seconds when spoken). "
        f"Make them flow logically, no headings or numbering, spoken tone, concise."
    )
    text = call_openai_chat(prompt)
    # Split into paragraphs; if the model returned a block, split on double newlines
    parts = [p.strip() for p in text.split("\n\n") if p.strip()]
    if len(parts) >= num_segments:
        return parts[:num_segments]
    # Fallback: split sentences and group
    sentences = [s.strip() for s in text.replace("\n", " ").split(".") if s.strip()]
    segments: List[str] = []
    current: List[str] = []
    words = 0
    for s in sentences:
        s_words = len(s.split())
        if words + s_words > target_words and current:
            segments.append(". ".join(current) + ".")
            current = [s]
            words = s_words
        else:
            current.append(s)
            words += s_words
        if len(segments) == num_segments:
            break
    if len(segments) < num_segments and current:
        segments.append(". ".join(current) + ".")
    # Pad shortfall by splitting the last
    while len(segments) < num_segments and segments:
        last = segments.pop()
        half = last.split()
        mid = len(half) // 2
        segments.extend([" ".join(half[:mid]), " ".join(half[mid:])])
    return segments[:num_segments] if segments else [text]


def ffprobe_fps(video_path: Path) -> float:
    cmd = [
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
        "stream=r_frame_rate", "-of", "default=noprint_wrappers=1:nokey=1", video_path.as_posix()
    ]
    out = subprocess.check_output(cmd, stderr=subprocess.STDOUT).decode().strip()
    # r_frame_rate like 25/1
    if "/" in out:
        num, den = out.split("/")
        try:
            return float(num) / float(den)
        except Exception:
            pass
    return float(out)


def concat_with_crossfades(inputs: List[Path], audio_inputs: List[Path], xfade_s: float, out_path: Path, fps: int) -> None:
    assert len(inputs) == len(audio_inputs) and len(inputs) > 0

    # Start with first pair
    current_video = inputs[0]
    current_audio = audio_inputs[0]
    current_duration = get_wav_duration_seconds(current_audio)

    for idx in range(1, len(inputs)):
        next_video = inputs[idx]
        next_audio = audio_inputs[idx]
        next_duration = get_wav_duration_seconds(next_audio)

        tmp_out = out_path.parent / f"xfade_stage_{idx}.mp4"
        offset = max(0.0, current_duration - xfade_s)

        # Force consistent timebase, fps, SAR, and pixel format before xfade; unify audio sr before acrossfade
        filter_complex = (
            f"[0:v]fps={fps},format=yuv420p,setsar=1,settb=1/1000[v0];"
            f"[1:v]fps={fps},format=yuv420p,setsar=1,settb=1/1000[v1];"
            f"[v0][v1]xfade=transition=fade:duration={xfade_s}:offset={offset}[vout];"
            f"[2:a]aresample=48000,asetpts=N/SR/TB[a0];"
            f"[3:a]aresample=48000,asetpts=N/SR/TB[a1];"
            f"[a0][a1]acrossfade=d={xfade_s}[aout]"
        )
        cmd = [
            "ffmpeg", "-y",
            "-i", current_video.as_posix(),
            "-i", next_video.as_posix(),
            "-i", current_audio.as_posix(),
            "-i", next_audio.as_posix(),
            "-filter_complex", filter_complex,
            "-map", "[vout]", "-map", "[aout]",
            "-c:v", "libx264", "-c:a", "aac", "-shortest",
            tmp_out.as_posix(),
        ]
        subprocess.run(cmd, check=True)

        current_video = tmp_out
        current_audio = tmp_out  # audio is now muxed with video
        current_duration = current_duration + next_duration - xfade_s

    # Normalize audio levels on the final output
    final_norm = out_path
    subprocess.run([
        "ffmpeg", "-y", "-i", current_video.as_posix(),
        "-af", "loudnorm=I=-16:LRA=11:TP=-1.5", "-c:v", "copy", final_norm.as_posix()
    ], check=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Multi-segment Wav2Lip pipeline: LLM → TTS → W2L per chunk → crossfades → normalize")
    p.add_argument("--image", required=True, help="Path to face image")
    p.add_argument("--topic", default=None, help="Topic to ask the LLM to write about")
    p.add_argument("--text", default=None, help="Provide full text; will be chunked; skips LLM")
    p.add_argument("--segments", type=int, default=3, help="Number of segments (3–4 typical)")
    p.add_argument("--segment_len", type=int, default=12, help="Target seconds per segment (10–20 typical)")
    p.add_argument("--xfade", type=float, default=1.0, help="Crossfade seconds between segments")
    p.add_argument("--tts", default="pyttsx3", choices=["pyttsx3", "gtts"], help="TTS engine to use")
    p.add_argument("--voice", default="female", help="TTS voice preference (female/male or name substring)")
    p.add_argument("--outfile", default=str(OUTPUT_DIR / "multi" / "result_merged.mp4"), help="Output MP4 path")
    p.add_argument("--verify_fps", action="store_true", help="Verify all segment FPS match target")
    p.add_argument("--fps", type=int, default=20, help="Target FPS for all segments")
    p.add_argument("--resize_factor", type=int, default=2, help="Resize factor passed to Wav2Lip")
    p.add_argument("--wav2lip_batch_size", type=int, default=8)
    p.add_argument("--face_det_batch_size", type=int, default=4)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    ensure_dirs()
    (OUTPUT_DIR / "multi").mkdir(parents=True, exist_ok=True)
    ensure_ffmpeg()
    ensure_wav2lip_repo()
    ensure_checkpoints()

    # 1) Build text segments
    if args.text:
        # Split into sentences then accumulate
        target_words = approx_words_for_seconds(args.segment_len)
        sentences = [s.strip() for s in args.text.replace("\n", " ").split(".") if s.strip()]
        segments: List[str] = []
        current: List[str] = []
        words = 0
        for s in sentences:
            s_words = len(s.split())
            if words + s_words > target_words and current:
                segments.append(". ".join(current) + ".")
                current = [s]
                words = s_words
            else:
                current.append(s)
                words += s_words
        if current:
            segments.append(". ".join(current) + ".")
        segments = segments[: args.segments] if len(segments) >= args.segments else segments
        if len(segments) < args.segments:
            raise ValueError("Provided text is too short to form the requested number of segments.")
    else:
        if not args.topic:
            raise ValueError("Provide --topic for LLM generation or --text to skip LLM.")
        segments = generate_segments_via_llm(args.topic, args.segments, args.segment_len)

    # 2) TTS + Wav2Lip per segment
    seg_mp4s: List[Path] = []
    seg_wavs: List[Path] = []
    for i, seg_text in enumerate(segments, start=1):
        wav = OUTPUT_DIR / "multi" / f"seg_{i:02d}.wav"
        mp4 = OUTPUT_DIR / "multi" / f"seg_{i:02d}.mp4"
        print(f"[Segment {i}] TTS…")
        synthesize_tts(seg_text, wav, tts_engine=args.tts, voice=args.voice)
        duration = get_wav_duration_seconds(wav)
        static = OUTPUT_DIR / "multi" / f"seg_{i:02d}_static.mp4"
        print(f"[Segment {i}] Static video {duration:.2f}s…")
        make_static_video(Path(args.image), duration, static)

        # Run Wav2Lip with consistent fps/resize/batches
        print(f"[Segment {i}] Wav2Lip…")
        # Temporarily override run settings by editing the argv for Wav2Lip via environment? We built defaults in main.py.
        # We will directly call run_wav2lip; it inherits defaults (static/fps/resize/batches) from main.py.
        run_wav2lip(static, wav, mp4, use_gan=True)
        seg_mp4s.append(mp4)
        seg_wavs.append(wav)

    # 3) Verify FPS if requested
    target_fps = args.fps
    if args.verify_fps:
        for p in seg_mp4s:
            fps_meas = ffprobe_fps(p)
            if abs(fps_meas - target_fps) > 0.5:
                print(f"Warning: FPS mismatch for {p.name}: {fps_meas:.2f} vs target {target_fps}")

    # 4) Cross-fade concatenate and normalize
    out_path = Path(args.outfile)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    print("Stitching with crossfades and normalizing audio…")
    concat_with_crossfades(seg_mp4s, seg_wavs, args.xfade, out_path, target_fps)
    print(f"Done. Output saved to: {out_path}")


if __name__ == "__main__":
    main()


