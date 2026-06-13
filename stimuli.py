import os
import pandas as pd
import glob
import random

random.seed(42)
# -----------------------------------------------------------------------------
# CONFIG — EDIT THESE PATHS
# -----------------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
GTZAN_DIR = os.path.join(SCRIPT_DIR, 'stimuli_normalized', 'gtzan')
PRACTICE_DIR = os.path.join(SCRIPT_DIR, 'stimuli_normalized', 'practice')
OUTPUT_CSV = os.path.join(SCRIPT_DIR, 'stimuli.csv')

# How many clips per source for the main experiment
N_GTZAN = 48
N_PRACTICE = 4

# BUILD
# -----------------------------------------------------------------------------
def collect_audio_files(directory, extensions=('.wav', '.mp3', '.flac', '.ogg')):
    """Return all audio files in a directory."""
    files = []
    for ext in extensions:
        files.extend(glob.glob(os.path.join(directory, f'*{ext}')))
    return sorted(files)

def build_gtzan_rows(n=N_GTZAN, balance_genres=True):
    """Sample GTZAN clips, optionally balanced across the 10 genres."""
    files = collect_audio_files(GTZAN_DIR)
    if len(files) == 0:
        print(f"WARNING: No GTZAN files found in {GTZAN_DIR}")
        return []

    if balance_genres:
        # GTZAN filenames are like "blues.00001.wav", "classical.00012.wav", etc.
        by_genre = {}
        for f in files:
            base = os.path.basename(f)
            genre = base.split('.')[0]
            by_genre.setdefault(genre, []).append(f)
        per_genre = max(1, n // len(by_genre))
        selected = []
        for genre, gfiles in by_genre.items():
            # random sample with each genre
            if len(gfiles) > per_genre:
                selected.extend(random.sample(gfiles, per_genre))
            else:
                selected.extend(gfiles)
        
        # If we ended up with fewer than n (due to integer division), top up randomly
        if len(selected) < n:
            remaining = [f for f in files if f not in selected]
            if remaining:
                extra_needed = min(n - len(selected), len(remaining))
                selected.extend(random.sample(remaining, extra_needed))
        
        files = selected[:n]
    else:
        if len(files) > n:
            files = random.sample(files, n)
        

    rows = []
    for f in files:
        stim_id = os.path.splitext(os.path.basename(f))[0]
        rows.append({
            'stim_id': f'gtzan_{stim_id}',
            'stim_source': 'gtzan',
            'file_path': f,
            'normative_arousal': None,  # GTZAN has no official norms
            'normative_valence': None,
        })
    return rows


def build_practice_rows(n=N_PRACTICE):
    files = collect_audio_files(PRACTICE_DIR)
    if len(files) == 0:
        print(f"WARNING: No practice files found in {PRACTICE_DIR}")
        return []
    files = files[:n]
    rows = []
    for f in files:
        stim_id = os.path.splitext(os.path.basename(f))[0]
        rows.append({
            'stim_id': f'practice_{stim_id}',
            'stim_source': 'practice',
            'file_path': f,
            'normative_arousal': None,
            'normative_valence': None,
        })
    return rows


def main():
    rows = []
    rows.extend(build_practice_rows())
    rows.extend(build_gtzan_rows())

    if not rows:
        print("ERROR: No stimuli found. Check your folder paths.")
        return

    df = pd.DataFrame(rows)
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"Wrote {len(df)} rows to {OUTPUT_CSV}")
    print(df.groupby('stim_source').size())


if __name__ == '__main__':
    main()