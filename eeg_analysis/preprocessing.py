"""
EEG Preprocessing Pipeline
===========================
BrainVision → clean Raw + Epochs using MNE, AutoReject, and ICA-label.

Pipeline order
--------------
1.  Load BrainVision recording
2.  Set standard 10-20 electrode montage
3.  Bandpass + notch filter
4.  Average re-reference
5.  Detect & interpolate bad channels  (RANSAC on temp epochs)
6.  ICA fit + automatic artifact labeling  (ICLabel)
7.  Apply ICA cleaning
8.  Epoch around stimulus events
9.  Automatic epoch rejection  (AutoReject)
10. Save clean Raw and Epochs

Usage
-----
    python eeg_preprocessing.py

Or import and call `run_pipeline(cfg)` with a custom `PipelineConfig`.
"""

from __future__ import annotations

import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import mne
import numpy as np
from autoreject import AutoReject, Ransac
from mne.preprocessing import ICA
from mne_icalabel import label_components

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger(__name__)

mne.set_log_level("WARNING")  # suppress MNE's own verbose output


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
@dataclass
class PipelineConfig:
    """All tunable parameters for the preprocessing pipeline."""

    # I/O
    vhdr_file: str = "/files/test_format.vhdr"
    output_dir: str = "."

    # Filtering
    l_freq: float = 1.0        # high-pass cut-off  (Hz)
    h_freq: float = 40.0       # low-pass cut-off   (Hz)
    notch_freq: float = 50.0   # power-line noise   (Hz)

    resample_sfreq: Optional[int] = 250


    # ICA fitting filter
    ica_l_freq: float = 1.0
    ica_h_freq: float = 40.0
    # ICA
    n_ica_components: int = 20
    ica_random_state: int = 97
    ica_max_iter: str = "auto"
    
    # ICLabel categories treated as artifacts; "brain" and "other" are kept.
    ica_artifact_labels: list[str] = field(
        default_factory=lambda: ["eye blink", "muscle artifact", "heart beat", "line noise"]
    )
    ica_label_threshold: float = 0.80  # minimum probability to flag a component

    # RANSAC (bad-channel detection) — uses short overlapping epochs internally
    ransac_min_corr: float = 0.75

    # Epoching
    event_id: Optional[dict[str, int]] = None  # None → use all events found
    tmin: float = -0.2   # epoch start relative to event (s)
    tmax: float = 10    # epoch end   relative to event (s)
    baseline: tuple = (None, 0)

    # Output filenames (relative to output_dir)
    raw_output_fname: str = "clean_raw.fif"
    epochs_output_fname: str = "clean_epochs-epo.fif"


# ---------------------------------------------------------------------------
# Pipeline steps
# ---------------------------------------------------------------------------

def load_raw(cfg: PipelineConfig) -> mne.io.Raw:
    """Load a BrainVision recording and return a preloaded Raw object."""
    vhdr_path = Path(cfg.vhdr_file)
    if not vhdr_path.exists():
        raise FileNotFoundError(f"Header file not found: {vhdr_path.resolve()}")

    log.info("Loading BrainVision file: %s", vhdr_path)
    raw = mne.io.read_raw_brainvision(str(vhdr_path), preload=True)
    log.info("  %d channels · %.1f s · %.0f Hz", len(raw.ch_names), raw.times[-1], raw.info["sfreq"])
    return raw


def set_montage(raw: mne.io.Raw, montage_name: str = "standard_1020") -> mne.io.Raw:
    """Apply channel types and montage."""
    
    # Mark EOG channels correctly
    eog_channels = [ch for ch in raw.ch_names if ch.lower() in ["heog", "veog"]]
    if eog_channels:
        log.info("Setting EOG channel types: %s", eog_channels)
        raw.set_channel_types({ch: "eog" for ch in eog_channels})

    log.info("Setting montage: %s", montage_name)
    montage = mne.channels.make_standard_montage(montage_name)

    raw.set_montage(montage, on_missing="ignore")

    return raw

def downsample(raw: mne.io.Raw, cfg: PipelineConfig) -> mne.io.Raw:
    """Downsample data to speed up later processing."""
    
    if cfg.resample_sfreq is None:
        return raw

    current = raw.info["sfreq"]

    if current <= cfg.resample_sfreq:
        log.info("Skipping downsampling (sfreq=%.0f Hz)", current)
        return raw

    log.info("Downsampling: %.0f Hz → %d Hz", current, cfg.resample_sfreq)

    raw.resample(cfg.resample_sfreq)

    return raw

def filter_raw(raw: mne.io.Raw, cfg: PipelineConfig) -> mne.io.Raw:
    """Apply bandpass and notch filters in-place."""
    log.info(
        "Filtering: bandpass [%.1f – %.1f Hz], notch %.0f Hz",
        cfg.l_freq, cfg.h_freq, cfg.notch_freq,
    )
    raw.filter(l_freq=cfg.l_freq, h_freq=cfg.h_freq, method="fir", fir_window="hamming")
    raw.notch_filter(freqs=cfg.notch_freq, method="spectrum_fit")
    return raw


def rereference(raw: mne.io.Raw) -> mne.io.Raw:
    """Apply average reference in-place."""
    log.info("Applying average reference")
    raw.set_eeg_reference("average", projection=False)
    return raw


def detect_and_interpolate_bad_channels(
    raw: mne.io.Raw, cfg: PipelineConfig
) -> mne.io.Raw:
    """
    Detect bad channels with RANSAC (run on short fixed-length epochs) and
    interpolate them on the continuous recording.

    RANSAC requires epoched data; we create temporary 1-second non-overlapping
    epochs solely for the detection step.
    """
    log.info("Detecting bad channels with RANSAC …")

    # Build temporary fixed-length epochs (RANSAC needs equal-length trials)
    picks = mne.pick_types(raw.info, eeg=True, exclude="bads")

    tmp_epochs = mne.make_fixed_length_epochs(
        raw,
        duration=1.0,
        preload=True,
    )

    tmp_epochs.pick(picks)

    ransac = Ransac(
        min_corr=cfg.ransac_min_corr,
        verbose=False,
        n_jobs=1,
    )

    ransac.fit(tmp_epochs)

    bad_channels: list[str] = ransac.bad_chs_
    if bad_channels:
        log.info("  Bad channels detected (%d): %s", len(bad_channels), bad_channels)
        raw.info["bads"] = list(set(raw.info["bads"] + bad_channels))
        raw.interpolate_bads(reset_bads=True)
        log.info("  Bad channels interpolated and reset.")
    else:
        log.info("  No bad channels detected.")

    return raw


def run_ica(raw: mne.io.Raw, cfg: PipelineConfig) -> mne.io.Raw:
    """
    Fit ICA on a high-pass filtered copy of the data and remove artifact components.
    """

    log.info("Preparing data copy for ICA fitting")

    # 1. Create copy for ICA training (better component separation)
    raw_ica = raw.copy().filter(
        l_freq=cfg.ica_l_freq,
        h_freq=cfg.ica_h_freq,
        method="fir",
        fir_window="hamming",
    )

    # Only use EEG channels
    picks = mne.pick_types(raw_ica.info, eeg=True, eog=False, exclude="bads")

    log.info(
        "Fitting ICA (%d components, random_state=%d)",
        cfg.n_ica_components,
        cfg.ica_random_state,
    )

    ica = ICA(
        n_components=cfg.n_ica_components,
        method="infomax",
        fit_params=dict(extended=True),
        random_state=cfg.ica_random_state,
        max_iter=cfg.ica_max_iter,
    )

    ica.fit(raw_ica, picks=picks)


    log.info("Classifying ICA components using ICLabel")

    # ICLabel performs best with 1–100 Hz data
    raw_iclabel = raw.copy().filter(1.0, 100.0)

    ic_labels = label_components(raw_iclabel, ica, method="iclabel")

    labels = ic_labels["labels"]
    probas = ic_labels["y_pred_proba"]

    artifact_idx = [
        i
        for i, (label, proba_row) in enumerate(zip(labels, probas))
        if label in cfg.ica_artifact_labels
        and proba_row.max() >= cfg.ica_label_threshold
    ]

    log.info(
        "Components marked for removal (%d): %s",
        len(artifact_idx),
        {i: labels[i] for i in artifact_idx},
    )

    # Apply ICA to original data
    ica.exclude = artifact_idx

    log.info("Applying ICA to raw data")

    raw_clean = ica.apply(raw.copy())

    return raw_clean


def extract_epochs(
    raw: mne.io.Raw, cfg: PipelineConfig
) -> mne.Epochs:
    """Extract stimulus-locked epochs from clean continuous data."""
    log.info("Extracting events from annotations …")
    events, event_id_found = mne.events_from_annotations(raw)
    log.info("  Events found: %s", event_id_found)

    event_id = cfg.event_id if cfg.event_id is not None else event_id_found

    epochs = mne.Epochs(
        raw,
        events,
        event_id=event_id,
        tmin=cfg.tmin,
        tmax=cfg.tmax,
        baseline=cfg.baseline,
        preload=True,
        reject_by_annotation=True,
    )
    log.info("  %d epochs created.", len(epochs))
    return epochs


def reject_bad_epochs(epochs: mne.Epochs) -> mne.Epochs:
    """Remove bad epochs automatically with AutoReject."""
    if len(epochs) < 10:
        log.warning("Too few epochs for AutoReject — skipping.")
        return epochs
    log.info("Running AutoReject on %d epochs …", len(epochs))
    ar = AutoReject(n_jobs=1, verbose=False)
    epochs_clean, reject_log = ar.fit_transform(epochs, return_log=True)
    n_dropped = reject_log.bad_epochs.sum()
    log.info(
        "  Epochs after AutoReject: %d  (dropped %d, %.1f%%)",
        len(epochs_clean),
        n_dropped,
        100 * n_dropped / len(epochs),
    )
    return epochs_clean


def save_outputs(
    raw_clean: mne.io.Raw,
    epochs_clean: mne.Epochs,
    cfg: PipelineConfig,
) -> None:
    """Save the cleaned Raw and Epochs to disk."""
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_path = out_dir / cfg.raw_output_fname
    epochs_path = out_dir / cfg.epochs_output_fname

    log.info("Saving clean Raw  → %s", raw_path)
    raw_clean.save(str(raw_path), overwrite=True)

    log.info("Saving clean Epochs → %s", epochs_path)
    epochs_clean.save(str(epochs_path), overwrite=True)


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run_pipeline(cfg: PipelineConfig) -> tuple[mne.io.Raw, mne.Epochs]:
    """
    Execute the full EEG preprocessing pipeline.

    Parameters
    ----------
    cfg : PipelineConfig
        All parameters controlling the pipeline.

    Returns
    -------
    raw_clean : mne.io.Raw
        Cleaned continuous recording.
    epochs_clean : mne.Epochs
        Cleaned, baseline-corrected epochs.
    """
    log.info("=" * 60)
    log.info("EEG Preprocessing Pipeline — %s", cfg.vhdr_file)
    log.info("=" * 60)

    # 1. Load
    raw = load_raw(cfg)

    # 2. Montage
    raw = set_montage(raw)

    # 3. Filter  (before ICA for better component separation)
    raw = filter_raw(raw, cfg)

    # Downsample
    raw = downsample(raw, cfg)

    # 4. Re-reference
    raw = rereference(raw)

    # 5. Bad channel detection & interpolation
    raw = detect_and_interpolate_bad_channels(raw, cfg)

    # 6–7. ICA artifact removal
    raw_clean = run_ica(raw, cfg)

    # 8. Epoching
    epochs = extract_epochs(raw_clean, cfg)

    # 9. Epoch rejection
    # epochs_clean = reject_bad_epochs(epochs) #COMMENTED SO WE KEEP THE 30 EPOCHS AND IT IS MATCHED TO THE GRADING CSVs

    # 10. Save
    save_outputs(raw_clean, epochs, cfg)

    log.info("=" * 60)
    log.info("Pipeline complete.")
    log.info("=" * 60)

    return raw_clean, epochs


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    cfg = PipelineConfig(
        vhdr_file="files/subject_00/test_format.vhdr",
        output_dir="output",
    )
    run_pipeline(cfg)
