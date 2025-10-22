import os
import argparse
from pathlib import Path
import shutil
import subprocess
import numpy as np
import soundfile as sf
import librosa
import webrtcvad
import noisereduce as nr
from tqdm import tqdm
from scipy.signal import butter, filtfilt, sosfiltfilt
# ...existing code...
def read_audio(path, sr=16000):
    y, _ = librosa.load(path, sr=sr, mono=True)
    return y, sr

def write_wav(path, y, sr):
    # scale to int16 for common players
    y_clipped = np.clip(y, -1.0, 1.0)
    sf.write(path, (y_clipped * 32767).astype('int16'), sr, subtype='PCM_16')

def bandpass_filter(y, sr, low=80, high=8000, order=6):
    """
    Stable bandpass using SOS. Avoid high cutoff too close to Nyquist.
    """
    if len(y) == 0:
        return y
    nyq = 0.5 * sr
    # safety margins
    low = max(20.0, float(low))
    high = float(min(high, nyq - 100.0))
    if low >= high:
        return y
    lwn = low / nyq
    hwn = high / nyq
    try:
        sos = butter(order, [lwn, hwn], btype='band', output='sos')
        y_f = sosfiltfilt(sos, y)
    except Exception:
        # fallback to classic filtfilt if sos not available
        b, a = butter(order, [lwn, hwn], btype='band')
        y_f = filtfilt(b, a, y)
    return y_f

def sanitize_audio(arr):
    """Ensure float32, replace non-finite values, limit extreme amplitudes."""
    a = np.asarray(arr, dtype=np.float32)
    if not np.all(np.isfinite(a)):
        a[~np.isfinite(a)] = 0.0
    max_abs = float(np.max(np.abs(a))) if a.size else 0.0
    # if insane amplitude, scale down to avoid overflow later
    if max_abs > 1e6:
        a = a / max_abs
    return a

def vad_voice_segments(y, sr, aggressiveness=2, frame_ms=30, padding_ms=300):
    """
    Return list of (start_sample, end_sample) voiced segments using webrtcvad.
    """
    vad = webrtcvad.Vad(int(aggressiveness))
    frame_len = int(sr * frame_ms / 1000)
    n_frames = int(np.ceil(len(y) / frame_len))
    # pad y to full frames
    pad_len = n_frames * frame_len - len(y)
    y_padded = np.concatenate([y, np.zeros(pad_len, dtype=y.dtype)])
    is_speech_flags = []
    for i in range(n_frames):
        frame = y_padded[i * frame_len:(i + 1) * frame_len]
        # convert to 16-bit PCM bytes
        pcm16 = (frame * 32767).astype(np.int16).tobytes()
        is_speech = vad.is_speech(pcm16, sample_rate=sr)
        is_speech_flags.append(is_speech)

    # group contiguous voiced frames
    segments = []
    start = None
    for idx, flag in enumerate(is_speech_flags):
        if flag and start is None:
            start = idx
        elif not flag and start is not None:
            end = idx
            segments.append((start * frame_len, end * frame_len))
            start = None
    if start is not None:
        segments.append((start * frame_len, n_frames * frame_len))

    # add padding and clip
    pad_samples = int(sr * padding_ms / 1000)
    merged = []
    for s, e in segments:
        s = max(0, s - pad_samples)
        e = min(len(y), e + pad_samples)
        if merged and s <= merged[-1][1] + int(0.1 * sr):  # merge if gap < 100ms
            merged[-1] = (merged[-1][0], e)
        else:
            merged.append((s, e))
    return merged

def process_file(in_path, out_path, sr=16000, vad_aggressiveness=2):
    y, sr = read_audio(in_path, sr=sr)
    segments = vad_voice_segments(y, sr, aggressiveness=vad_aggressiveness)
    if not segments:
        # if no speech found, write silence or skip
        print(f"No speech detected in {in_path.name}, skipping.")
        return

    processed_pieces = []
    for (s, e) in segments:
        seg = y[s:e]
        # spectral noise reduction (per-segment)
        try:
            seg_reduced = nr.reduce_noise(y=seg, sr=sr)
        except Exception:
            # fallback if noisereduce fails
            seg_reduced = seg
        # band-pass to emphasize speech band
        try:
            seg_filtered = bandpass_filter(seg_reduced, sr, low=80, high=8000)
        except Exception:
            seg_filtered = seg_reduced
        processed_pieces.append(seg_filtered)

    # join with a short silent gap (100ms) between segments to avoid clicks
    gap = np.zeros(int(0.1 * sr), dtype=np.float32)
    out = processed_pieces[0]
    for piece in processed_pieces[1:]:
        out = np.concatenate([out, gap, piece])

    # normalize to -1..1
    max_amp = np.max(np.abs(out)) + 1e-9
    out = out / max_amp * 0.99

    write_wav(out_path, out, sr)

def write_audio_files(out_path, y, sr):
    """
    out_path: Path or str, expected to end with .wav (we'll also create .mp3)
    y: float numpy array in -1..1
    """
    wav_path = str(out_path)
    if not wav_path.lower().endswith(".wav"):
        wav_path = wav_path + ".wav"
    base = wav_path[:-4]
    mp3_path = base + ".mp3"

    # ensure float in -1..1 and prepare int16 bytes
    y_clipped = np.clip(y, -1.0, 1.0)
    y_int16 = (y_clipped * 32767).astype(np.int16)

    # debug info
    print(f"[DEBUG] Writing WAV: {wav_path}, samples={len(y_int16)}, sr={sr}, max_amp={np.max(np.abs(y_clipped)):.6e}")

    # write WAV (PCM16)
    sf.write(wav_path, y_int16, sr, subtype='PCM_16')

    # try MP3 via pydub (ffmpeg required), otherwise try ffmpeg CLI
    try:
        from pydub import AudioSegment
        audio_seg = AudioSegment(
            y_int16.tobytes(),
            frame_rate=sr,
            sample_width=2,
            channels=1
        )
        audio_seg.export(mp3_path, format="mp3", bitrate="192k")
        print(f"[DEBUG] Wrote MP3 via pydub: {mp3_path}")
    except Exception:
        # fallback to ffmpeg binary if present
        if shutil.which("ffmpeg"):
            try:
                subprocess.run(["ffmpeg", "-y", "-i", wav_path, "-codec:a", "libmp3lame", "-b:a", "192k", mp3_path],
                               check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                print(f"[DEBUG] Wrote MP3 via ffmpeg: {mp3_path}")
            except Exception as e:
                print(f"[WARN] ffmpeg failed to create mp3: {e}")
        else:
            print("[WARN] ffmpeg not found; mp3 not created.")

# ...existing code...

def process_file(in_path, out_path, sr=16000, vad_aggressiveness=2):
    y, sr = read_audio(in_path, sr=sr)
    print(f"[DEBUG] File {in_path.name}: duration={len(y)/sr:.2f}s, samples={len(y)}, sr={sr}")
    segments = vad_voice_segments(y, sr, aggressiveness=vad_aggressiveness)
    print(f"[DEBUG] Detected {len(segments)} voiced segments")
    if not segments:
        print(f"No speech detected in {in_path.name}, skipping.")
        return

    processed_pieces = []
    for idx, (s, e) in enumerate(segments):
        seg = y[s:e]
        print(f"[DEBUG] Segment {idx}: {s}->{e} samples -> {(e-s)/sr:.2f}s, max={np.max(np.abs(seg)):.6e}")
        try:
            seg_reduced = nr.reduce_noise(y=seg, sr=sr)
        except Exception as exc:
            print(f"[WARN] noisereduce failed for segment {idx}: {exc}")
            seg_reduced = seg
        try:
            seg_filtered = bandpass_filter(seg_reduced, sr, low=80, high=8000)
        except Exception as exc:
            print(f"[WARN] bandpass failed for segment {idx}: {exc}")
            seg_filtered = seg_reduced

        seg_filtered = sanitize_audio(seg_filtered)
        if not np.any(np.isfinite(seg_filtered)) or np.max(np.abs(seg_filtered)) == 0:
            print(f"[WARN] segment {idx} is empty after sanitize, skipping")
            continue
        processed_pieces.append(seg_filtered)

    if not processed_pieces:
        print(f"No processed pieces for {in_path.name}, skipping.")
        return

    gap = np.zeros(int(0.1 * sr), dtype=np.float32)
    # build list then single concatenate (more memory-stable)
    out_list = [processed_pieces[0].astype(np.float32)]
    for piece in processed_pieces[1:]:
        out_list.append(gap)
        out_list.append(piece.astype(np.float32))
    out = np.concatenate(out_list)

    # use nan-safe max
    max_amp = np.nanmax(np.abs(out)) + 1e-12
    if np.isnan(max_amp) or max_amp == 0:
        print(f"[WARN] Combined output has invalid max_amp ({max_amp}); skipping write.")
        return
    print(f"[DEBUG] Combined output: duration={(len(out)/sr):.2f}s, samples={len(out)}, max_amp={max_amp:.6e}")

    out = out / max_amp * 0.99

    # write both wav and mp3 (attempt)
    write_audio_files(out_path, out, sr)
# ...existing code...


def main():
    parser = argparse.ArgumentParser(description="Enhance speech: noise reduction + trim silence")
    parser.add_argument("--input_dir", "-i", default=".", help="Input directory with mp3 files")
    parser.add_argument("--output_dir", "-o", default="processed", help="Directory to write processed files")
    parser.add_argument("--sr", type=int, default=16000, help="Processing sample rate (webrtcvad supports 8/16/32/48k)")
    parser.add_argument("--vad_aggr", type=int, default=2, help="webrtcvad aggressiveness (0-3)")
    args = parser.parse_args()

    in_dir = Path(args.input_dir).expanduser()
    out_dir = Path(args.output_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)

    files = sorted([p for p in in_dir.iterdir() if p.suffix.lower() in (".mp3", ".wav", ".m4a", ".flac")])
    if not files:
        print("No audio files found in", in_dir)
        return

    for p in tqdm(files, desc="Processing"):
        out_name = p.stem + "_enhanced.wav"
        out_path = out_dir / out_name
        try:
            process_file(p, out_path, sr=args.sr, vad_aggressiveness=args.vad_aggr)
        except Exception as exc:
            print(f"Failed {p.name}: {exc}")

if __name__ == "__main__":
    main()
# ...existing code...