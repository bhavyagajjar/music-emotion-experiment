import os
import sys
import glob
import soundfile as sf
import numpy as np
import pyloudnorm as pyln
 
TARGET_LUFS = -23.0  # EBU R128 broadcast standard
 
 
def normalize_file(in_path, out_path, target_lufs=TARGET_LUFS):
    """Loudness-normalize a single audio file to target_lufs."""
    data, rate = sf.read(in_path)
 
    # Ensure stereo float
    if data.ndim == 1:
        data = np.column_stack([data, data])
    data = data.astype(np.float64)
 
    # Measure integrated loudness
    meter = pyln.Meter(rate)
    try:
        loudness = meter.integrated_loudness(data)
    except ValueError:
        # File too short for full BS.1770 — fall back to RMS-based gain
        rms = np.sqrt(np.mean(data ** 2))
        target_rms = 10 ** (target_lufs / 20)
        gain = target_rms / (rms + 1e-12)
        normalized = data * gain
        sf.write(out_path, normalized, rate)
        print(f"[short-clip RMS] {os.path.basename(in_path)}: gain {20*np.log10(gain):+.1f} dB")
        return
 
    # Apply gain
    normalized = pyln.normalize.loudness(data, loudness, target_lufs)
 
    # Clip protection
    peak = np.max(np.abs(normalized))
    if peak > 1.0:
        normalized = normalized / peak * 0.99
        print(f"  ! peak limited for {os.path.basename(in_path)}")
 
    sf.write(out_path, normalized, rate)
    print(f"  {os.path.basename(in_path)}: {loudness:.1f} → {target_lufs:.1f} LUFS")
 
 
def main(in_dir, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    extensions = ('.wav', '.WAV', '.mp3', '.MP3', '.flac', '.ogg')
    files = []
    for ext in extensions:
        files.extend(glob.glob(os.path.join(in_dir, f'*{ext}')))
    files = sorted(set(files))
 
    print(f"Normalizing {len(files)} files from {in_dir} to {out_dir}")
    for f in files:
        out_path = os.path.join(out_dir, os.path.basename(f))
        # Always write as WAV for PsychoPy reliability
        out_path = os.path.splitext(out_path)[0] + '.wav'
        try:
            normalize_file(f, out_path)
        except Exception as e:
            print(f"  FAILED on {f}: {e}")
 
 
if __name__ == '__main__':
    main(
        r'C:\Users\bhavy\Desktop\music_perception\stimuli\genres_original',
        r'C:\Users\bhavy\Desktop\music_perception\stimuli_normalized\gtzan'
    )