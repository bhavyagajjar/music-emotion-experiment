"""
Loop IADS-E clips to a target duration (default 15s) with a short crossfade
at the loop point to avoid clicks/pops.

Reads from stimuli_normalized/iads and writes to stimuli_looped/iads.

Run this AFTER normalize_loudness.py, BEFORE make_stimuli_csv.py.
"""

import os
import glob
import numpy as np
import soundfile as sf

# -----------------------------------------------------------------------------
# CONFIG
# -----------------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
IN_DIR = os.path.join(SCRIPT_DIR, 'stimuli_normalized', 'practice')
OUT_DIR = os.path.join(SCRIPT_DIR, 'stimuli_looped', 'iads')

TARGET_DURATION = 15.0   # seconds
CROSSFADE_DURATION = 0.1  # 100ms crossfade at loop boundary — masks the join


def crossfade_loop(data, rate, target_duration, crossfade_dur=0.1):
    """
    Loop a clip to target_duration with a crossfade at each loop boundary.
    
    The crossfade takes the last `crossfade_dur` seconds of one repetition
    and blends it into the first `crossfade_dur` seconds of the next.
    This prevents audible clicks/pops at the loop point.
    """
    # Ensure 2D (stereo) format
    if data.ndim == 1:
        data = np.column_stack([data, data])
    
    n_samples = data.shape[0]
    clip_duration = n_samples / rate
    target_samples = int(target_duration * rate)
    crossfade_samples = int(crossfade_dur * rate)
    
    # If clip is already long enough, just trim
    if clip_duration >= target_duration:
        return data[:target_samples]
    
    # Build crossfade envelopes
    fade_out = np.linspace(1, 0, crossfade_samples).reshape(-1, 1)
    fade_in = np.linspace(0, 1, crossfade_samples).reshape(-1, 1)
    
    # Start with first repetition
    output = data.copy()
    
    while output.shape[0] < target_samples:
        # Take last `crossfade_samples` from current output
        tail = output[-crossfade_samples:] * fade_out
        # Take first `crossfade_samples` from new clip
        head = data[:crossfade_samples] * fade_in
        # Mix them — this is the crossfade region
        crossfade_region = tail + head
        # Append: trim the original tail, add crossfade, add the rest of new clip
        output = np.concatenate([
            output[:-crossfade_samples],
            crossfade_region,
            data[crossfade_samples:]
        ])
    
    # Trim to exact target length
    output = output[:target_samples]
    
    # Final fade-out on the very end (last 50ms) to avoid abrupt cutoff
    final_fade_samples = int(0.05 * rate)
    final_fade = np.linspace(1, 0, final_fade_samples).reshape(-1, 1)
    output[-final_fade_samples:] *= final_fade
    
    return output


def process_file(in_path, out_path, target_duration=TARGET_DURATION):
    """Loop one file."""
    data, rate = sf.read(in_path)
    data = data.astype(np.float64)
    
    original_duration = data.shape[0] / rate if data.ndim > 0 else 0
    
    looped = crossfade_loop(data, rate, target_duration, CROSSFADE_DURATION)
    
    sf.write(out_path, looped, rate)
    print(f"  {os.path.basename(in_path)}: {original_duration:.1f}s -> {target_duration:.1f}s")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    
    files = glob.glob(os.path.join(IN_DIR, '*.wav'))
    
    if not files:
        print(f"No files found in {IN_DIR}")
        return
    
    print(f"Looping {len(files)} files to {TARGET_DURATION}s each...")
    print(f"Output -> {OUT_DIR}\n")
    
    for f in files:
        out_path = os.path.join(OUT_DIR, os.path.basename(f))
        try:
            process_file(f, out_path)
        except Exception as e:
            print(f"  FAILED on {os.path.basename(f)}: {e}")
    
    print(f"\nDone. {len(files)} files written to {OUT_DIR}")


if __name__ == '__main__':
    main()