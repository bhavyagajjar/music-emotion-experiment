"""
MusicEmo Lab — Flask Backend
=============================
Run with:  python app.py
Then open: http://localhost:5000

Reads your experiment output CSVs from the data/ folder and stimuli.csv,
serves them as JSON to the dashboard.  Also supports launching PsychoPy sessions.

Folder structure expected:
  music_perception/
    app.py                        ← this file
    dashboard.html                ← the frontend
    stimuli.csv
    data/
      sub-P001_ses-001_continuous_2026-05-12.csv
      sub-P001_ses-001_summary_2026-05-12.csv
      sub-P002_ses-001_continuous_2026-05-13.csv
      ...
    arousal_experiment5.py
"""

import os, glob, json, subprocess, re, sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import numpy as np
from flask import Flask, jsonify, send_file, abort, request
from flask_cors import CORS

# ── CONFIG ─────────────────────────────────────────────────────────────────────

BASE_DIR        = Path(__file__).parent
DATA_DIR        = BASE_DIR / "data"
STIMULI_CSV     = BASE_DIR / "stimuli.csv"
EXPERIMENT_SCRIPT = BASE_DIR / "arousal_experiment4.py"
PSYCHOPY_PYTHON = Path(r"C:\Program Files\PsychoPy\pythonw.exe")

app = Flask(__name__, static_folder=str(BASE_DIR), static_url_path="")
CORS(app)   # allow dashboard.html (opened as file://) to reach the API

# ── HELPERS ────────────────────────────────────────────────────────────────────

def _parse_pid(filename: str) -> str:
    """Extract participant ID from filename like sub-P001_ses-001_..."""
    m = re.search(r'sub-([^_]+)_', filename)
    return m.group(1) if m else "unknown"

def _parse_date(filename: str) -> str:
    m = re.search(r'(\d{4}-\d{2}-\d{2})', filename)
    return m.group(1) if m else "—"

def _load_summary_files() -> pd.DataFrame:
    """Load and concatenate all per-participant summary CSVs."""
    files = glob.glob(str(DATA_DIR / "*_summary_*.csv"))
    if not files:
        return pd.DataFrame()
    dfs = []
    for f in files:
        try:
            df = pd.read_csv(f)
            df["_source_file"] = Path(f).name
            dfs.append(df)
        except Exception:
            continue
    return pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()

def _load_continuous_file(pid: str) -> pd.DataFrame:
    """Load the continuous CSV for a single participant."""
    pattern = str(DATA_DIR / f"sub-{pid}_ses-*_continuous_*.csv")
    files = glob.glob(pattern)
    if not files:
        return pd.DataFrame()
    try:
        return pd.read_csv(sorted(files)[-1])
    except Exception:
        return pd.DataFrame()

def _participant_list() -> list[dict]:
    """Build participant registry from data folder."""
    summary_files = sorted(glob.glob(str(DATA_DIR / "*_summary_*.csv")))
    continuous_files = sorted(glob.glob(str(DATA_DIR / "*_continuous_*.csv")))

    pids_summary    = {_parse_pid(Path(f).name) for f in summary_files}
    pids_continuous = {_parse_pid(Path(f).name) for f in continuous_files}
    all_pids = sorted(pids_summary | pids_continuous)

    results = []
    for pid in all_pids:
        # Find the most recent summary file for this participant
        s_files = sorted(glob.glob(str(DATA_DIR / f"sub-{pid}_ses-*_summary_*.csv")))
        date = _parse_date(Path(s_files[-1]).name) if s_files else "—"

        clips_done = 0
        isc = None
        status = "pending"

        if s_files:
            try:
                df = pd.read_csv(s_files[-1])
                clips_done = len(df)
                status = "done" if clips_done >= 48 else "active"
            except Exception:
                pass

        results.append({
            "id":        pid,
            "date":      date,
            "clips":     clips_done,
            "status":    status,
            "isc":       isc,    # computed separately via /api/isc
            "block":     "—" if clips_done >= 48 else ("1" if clips_done < 24 else "2"),
        })
    return results

# ── ROUTES — STATIC ────────────────────────────────────────────────────────────

@app.route("/")
def index():
    """Serve the dashboard HTML."""
    html_path = BASE_DIR / "dashboard.html"
    if html_path.exists():
        return send_file(str(html_path))
    abort(404, "dashboard.html not found next to app.py")

# ── ROUTES — API ───────────────────────────────────────────────────────────────

@app.route("/api/status")
def api_status():
    """Health check + quick overview numbers."""
    participants = _participant_list()
    n_done   = sum(1 for p in participants if p["status"] == "done")
    n_active = sum(1 for p in participants if p["status"] == "active")

    summary_df = _load_summary_files()
    clips_rated = len(summary_df) if not summary_df.empty else 0

    data_hours = 0.0
    c_files = glob.glob(str(DATA_DIR / "*_continuous_*.csv"))
    for f in c_files:
        try:
            df = pd.read_csv(f, usecols=["global_time"])
            if not df.empty:
                data_hours += df["global_time"].max() / 3600
        except Exception:
            pass

    return jsonify({
        "n_participants": len(participants),
        "n_complete":     n_done,
        "n_active":       n_active,
        "n_target":       40,
        "clips_rated":    clips_rated,
        "data_hours":     round(data_hours, 2),
        "server_time":    datetime.now().isoformat(),
    })


@app.route("/api/participants")
def api_participants():
    """Full participant list with status."""
    return jsonify(_participant_list())


@app.route("/api/stimuli")
def api_stimuli():
    """Return the stimulus list."""
    if not STIMULI_CSV.exists():
        return jsonify({"error": "stimuli.csv not found", "clips": []})
    try:
        df = pd.read_csv(STIMULI_CSV)
        # fill NaN so JSON serialises cleanly
        df = df.where(pd.notnull(df), None)
        return jsonify({"clips": df.to_dict(orient="records")})
    except Exception as e:
        return jsonify({"error": str(e), "clips": []})


@app.route("/api/results/overview")
def api_results_overview():
    """
    Per-clip mean arousal, mean valence, and (if entropy CSV exists) entropy.
    Returns list of clip-level aggregates across all participants.
    """
    summary_df = _load_summary_files()
    if summary_df.empty:
        return jsonify({"clips": []})

    needed = {"stim_id", "overall_arousal", "overall_valence"}
    if not needed.issubset(summary_df.columns):
        return jsonify({"error": "summary CSVs missing expected columns", "clips": []})

    agg = (
        summary_df
        .groupby("stim_id")
        .agg(
            mean_arousal=("overall_arousal", "mean"),
            mean_valence=("overall_valence", "mean"),
            sd_arousal  =("overall_arousal", "std"),
            sd_valence  =("overall_valence", "std"),
            n           =("overall_arousal", "count"),
        )
        .reset_index()
    )

    # Merge with stimuli for genre info
    if STIMULI_CSV.exists():
        stim = pd.read_csv(STIMULI_CSV)
        if "stim_id" in stim.columns:
            agg = agg.merge(stim[["stim_id", "stim_source"]].drop_duplicates(), on="stim_id", how="left")

    # Extract genre from stim_id (e.g. "gtzan_blues.00001" → "blues")
    def _genre(sid):
        m = re.search(r'_([a-z]+)\.', str(sid))
        return m.group(1) if m else "unknown"

    agg["genre"] = agg["stim_id"].apply(_genre)
    agg = agg.round(4)
    agg = agg.where(pd.notnull(agg), None)

    return jsonify({"clips": agg.to_dict(orient="records")})


@app.route("/api/results/genre")
def api_results_genre():
    """Mean arousal and valence aggregated by genre."""
    summary_df = _load_summary_files()
    if summary_df.empty:
        return jsonify({"genres": []})

    def _genre(sid):
        m = re.search(r'_([a-z]+)\.', str(sid))
        return m.group(1) if m else "unknown"

    summary_df["genre"] = summary_df["stim_id"].apply(_genre)

    agg = (
        summary_df
        .groupby("genre")
        .agg(
            mean_arousal=("overall_arousal", "mean"),
            mean_valence=("overall_valence", "mean"),
            n_trials    =("overall_arousal", "count"),
        )
        .reset_index()
        .round(4)
    )
    return jsonify({"genres": agg.to_dict(orient="records")})


@app.route("/api/isc")
def api_isc():
    """
    Compute inter-subject correlation (ISC) per clip and per genre.
    ISC = mean pairwise Pearson r across participants for the continuous
    arousal (and valence) time series.  We downsample to 10 Hz first.
    """
    c_files = glob.glob(str(DATA_DIR / "*_continuous_*.csv"))
    if len(c_files) < 2:
        return jsonify({"error": "Need at least 2 participants for ISC", "clips": [], "genres": []})

    TARGET_HZ = 10.0   # downsample all series to this before correlation

    # Build dict: stim_id → {pid → arousal_series (list)}
    clip_data: dict[str, dict[str, list]] = {}

    for f in c_files:
        pid = _parse_pid(Path(f).name)
        try:
            df = pd.read_csv(f, usecols=["stim_id", "audio_time", "arousal", "valence"])
        except Exception:
            continue

        for stim_id, grp in df.groupby("stim_id"):
            grp = grp.sort_values("audio_time")
            # Resample to TARGET_HZ using interpolation
            max_t = grp["audio_time"].max()
            new_t = np.arange(0, max_t, 1.0 / TARGET_HZ)
            a_interp = np.interp(new_t, grp["audio_time"].values, grp["arousal"].values)

            if stim_id not in clip_data:
                clip_data[stim_id] = {}
            clip_data[stim_id][pid] = a_interp.tolist()

    # Compute mean pairwise r per clip
    results = []
    for stim_id, pid_series in clip_data.items():
        pids = list(pid_series.keys())
        if len(pids) < 2:
            continue
        # Align lengths (trim to shortest)
        min_len = min(len(s) for s in pid_series.values())
        mat = np.array([pid_series[p][:min_len] for p in pids])  # shape (n_pids, n_frames)

        rs = []
        for i in range(len(pids)):
            for j in range(i+1, len(pids)):
                if np.std(mat[i]) > 0 and np.std(mat[j]) > 0:
                    r = np.corrcoef(mat[i], mat[j])[0, 1]
                    rs.append(float(r))

        mean_isc = float(np.mean(rs)) if rs else None
        genre = re.search(r'_([a-z]+)\.', str(stim_id))
        results.append({
            "stim_id":  stim_id,
            "genre":    genre.group(1) if genre else "unknown",
            "isc":      round(mean_isc, 4) if mean_isc is not None else None,
            "n_pairs":  len(rs),
        })

    # Genre-level ISC
    genre_isc = {}
    for r in results:
        if r["isc"] is not None:
            genre_isc.setdefault(r["genre"], []).append(r["isc"])

    genre_summary = [
        {"genre": g, "mean_isc": round(float(np.mean(vals)), 4)}
        for g, vals in genre_isc.items()
    ]
    genre_summary.sort(key=lambda x: x["mean_isc"], reverse=True)

    return jsonify({"clips": results, "genres": genre_summary})


@app.route("/api/continuous/<pid>")
def api_continuous(pid: str):
    """
    Return the continuous rating time series for one participant.
    Optional query param: ?stim_id=gtzan_metal.00023
    """
    df = _load_continuous_file(pid)
    if df.empty:
        return jsonify({"error": f"No continuous data found for {pid}", "frames": []})

    stim_id = request.args.get("stim_id")
    if stim_id:
        df = df[df["stim_id"] == stim_id]

    # Downsample for transfer — send every 10th frame (~14 Hz at 144 Hz source)
    df = df.iloc[::10].copy()
    df = df.where(pd.notnull(df), None)

    cols = ["audio_time", "arousal", "valence", "stim_id", "trial_num"]
    cols = [c for c in cols if c in df.columns]

    return jsonify({"pid": pid, "frames": df[cols].to_dict(orient="records")})


@app.route("/api/export/csv")
def api_export_csv():
    """
    Return a merged summary CSV of all participants as a file download.
    """
    summary_df = _load_summary_files()
    if summary_df.empty:
        abort(404, "No summary data found.")

    out_path = DATA_DIR / f"merged_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    summary_df.to_csv(out_path, index=False)
    return send_file(str(out_path), as_attachment=True, download_name="merged_summary.csv")


@app.route("/api/gaze", methods=["POST"])
def api_gaze():
    """
    Receive gaze samples from WebGazer and save to CSV.
    POST body: { "pid": "P009", "samples": [{ts, x, y, nx, ny, blink}, ...] }
    Saved to: data/sub-{pid}_gaze_{date}.csv
    """
    body = request.get_json(silent=True) or {}
    pid     = body.get("pid", "unknown").strip()
    samples = body.get("samples", [])

    if not samples:
        return jsonify({"error": "no samples provided"}), 400

    df = pd.DataFrame(samples)
    expected_cols = ["ts", "x", "y", "nx", "ny", "blink", "pid"]
    for col in expected_cols:
        if col not in df.columns:
            df[col] = None

    date_str  = datetime.now().strftime("%Y-%m-%d")
    out_path  = DATA_DIR / f"sub-{pid}_gaze_{date_str}.csv"
    df[expected_cols].to_csv(out_path, index=False)

    return jsonify({"saved": True, "path": str(out_path), "n_samples": len(df)})


@app.route("/api/gaze/<pid>")
def api_gaze_get(pid: str):
    """Return the most recent gaze CSV for a participant as JSON."""
    files = sorted(glob.glob(str(DATA_DIR / f"sub-{pid}_gaze_*.csv")))
    if not files:
        return jsonify({"error": f"No gaze data found for {pid}", "samples": []})
    try:
        df = pd.read_csv(files[-1])
        df = df.where(pd.notnull(df), None)
        return jsonify({"pid": pid, "n_samples": len(df), "samples": df.to_dict(orient="records")})
    except Exception as e:
        return jsonify({"error": str(e), "samples": []})


@app.route("/api/launch", methods=["POST"])
def api_launch():
    """
    Launch the PsychoPy experiment for a new participant.
    POST body: { "pid": "P013", "session": "001" }
    """
    body = request.get_json(silent=True) or {}
    pid     = body.get("pid", "").strip()
    session = body.get("session", "001").strip()

    if not pid:
        return jsonify({"error": "pid is required"}), 400

    if not PSYCHOPY_PYTHON.exists():
        return jsonify({"error": f"PsychoPy Python not found at: {PSYCHOPY_PYTHON}"}), 500

    if not EXPERIMENT_SCRIPT.exists():
        return jsonify({"error": f"Experiment script not found at: {EXPERIMENT_SCRIPT}"}), 500

    try:
        import time
        proc = subprocess.Popen(
            [str(PSYCHOPY_PYTHON), str(EXPERIMENT_SCRIPT),
             "--participant", pid, "--session", session],
            cwd=str(BASE_DIR),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        time.sleep(2)
        poll = proc.poll()
        if poll is not None:
            stdout = proc.stdout.read().decode(errors='replace')
            stderr = proc.stderr.read().decode(errors='replace')
            return jsonify({
                "error": f"Process exited immediately with code {poll}",
                "stdout": stdout[-1000:],
                "stderr": stderr[-1000:],
            }), 500
        return jsonify({"launched": True, "pid": pid, "session": session, "process_id": proc.pid})
    except Exception as e:
        import traceback
        return jsonify({"error": str(e), "traceback": traceback.format_exc()}), 500

    try:
        proc = subprocess.Popen(
            [str(PSYCHOPY_PYTHON), str(EXPERIMENT_SCRIPT),
             "--participant", pid, "--session", session],
            cwd=str(BASE_DIR),
        )
        return jsonify({"launched": True, "pid": pid, "session": session, "process_id": proc.pid})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ── ENTRY POINT ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    DATA_DIR.mkdir(exist_ok=True)
    print("\n  MusicEmo Lab backend starting...")
    print(f"  Data folder : {DATA_DIR}")
    print(f"  Stimuli CSV : {STIMULI_CSV}")
    print(f"  Dashboard   : http://localhost:5000\n")
    app.run(host="127.0.0.1", port=5000, debug=True)
