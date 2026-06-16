"""
ERP Analysis — Music Cognition Paradigm
========================================
Phase 1: Context comparison (context_1 vs context_2) — waveforms + topomaps
Phase 2: Regression of ERP amplitude ~ behavioural grade per context

Data structure assumed:
- Each subject has 4 recordings, each with its own epochs .fif and its own CSV
- All recordings are aggregated per subject before grand-averaging across subjects
- 30 epochs per recording, one per sequence (chord of interest at trigger + 3.6 s)
- ERP component definitions based on music cognition literature

Usage:
    Configure SUBJECTS below, then: python erp_analysis.py
"""

from __future__ import annotations

import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
from scipy import stats

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger(__name__)
mne.set_log_level("WARNING")


# ---------------------------------------------------------------------------
# Subject / recording registry
# ---------------------------------------------------------------------------
# Each entry is one subject: a list of (epochs_fif, csv_file) pairs.
# Add as many subjects and recordings as needed.

SUBJECTS: list[list[tuple[str, str]]] = [
    [  # Subject 00
        ("output/subject_00/run_01/clean_epochs-epo.fif", "../behavioral_analysis/data/subject_02/run_01/results.csv"),
    ],
    # [  # Subject 01
    #     ("output/subject_01/rec1/clean_epochs-epo.fif", "data/subject_01/rec1_chords.csv"),
    #     ...
    # ],
]


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class AnalysisConfig:

    output_dir: str = "erp_output"

    # ------------------------------------------------------------------
    # Chord of interest timing (all times relative to trigger = t=0)
    # ------------------------------------------------------------------
    chord_onset: float = 3.6      # chord starts here
    epoch_plot_tmin: float = 3.4  # start of plotted window (200 ms pre-chord)
    epoch_plot_tmax: float = 4.5  # end of plotted window   (900 ms post-chord)

    # Baseline: 200 ms immediately before chord onset
    baseline_tmin: float = 3.4
    baseline_tmax: float = 3.6

    # ------------------------------------------------------------------
    # ERP component windows (relative to trigger)
    # chord_onset + latency_ms/1000 gives the absolute time
    # ------------------------------------------------------------------
    # ERAN  : 150-280 ms post-chord  -> 3.750-3.880
    # N5    : 500-570 ms post-chord  -> 4.100-4.170
    # P600  : 500-800 ms post-chord  -> 4.100-4.400
    # P3a   : 250-350 ms post-chord  -> 3.850-3.950
    # P3b   : 300-500 ms post-chord  -> 3.900-4.100
    component_windows: dict = field(default_factory=lambda: {
        "ERAN": (3.750, 3.880),
        "N5":   (4.100, 4.170),
        "P600": (4.100, 4.400),
        "P3a":  (3.850, 3.950),
        "P3b":  (3.900, 4.100),
    })

    # ------------------------------------------------------------------
    # Electrode ROIs per component (literature-based)
    # ------------------------------------------------------------------
    component_channels: dict = field(default_factory=lambda: {
        "ERAN": ["F4", "F6", "F8", "FC4", "FT8"],
        "N5":   ["F3", "F4", "FC1", "FC2", "FCz"],
        "P600": ["Pz", "P3", "P4", "CPz"],
        "P3a":  ["Fz", "FCz", "Cz"],
        "P3b":  ["Pz", "CPz", "P3", "P4"],
    })

    # ------------------------------------------------------------------
    # Channels shown in waveform figure
    # 4 rows x 3 cols; use None for an empty cell
    # ------------------------------------------------------------------
    waveform_layout: list[list] = field(default_factory=lambda: [
        ["F3",  "Fz",  "F4"],
        ["FC1", "FCz", "FC2"],
        ["F8",  "Cz",  "FT8"],
        ["Pz",  "CPz", "P4"],
    ])

    # ------------------------------------------------------------------
    # Conditions
    # ------------------------------------------------------------------
    context_labels: dict = field(default_factory=lambda: {
        "context_1": "Dominant", #CHANGE ACCORDINGLY
        "context_2": "Normal 5th",
    })
    context_colors: dict = field(default_factory=lambda: {
        "context_1": "black",
        "context_2": "#555555",
    })
    context_linestyles: dict = field(default_factory=lambda: {
        "context_1": "-",
        "context_2": ":",
    })

    component_shade_colors: dict = field(default_factory=lambda: {
        "ERAN": "#d4e6f1",
        "N5":   "#d5f5e3",
        "P600": "#fdebd0",
        "P3a":  "#f9ebea",
        "P3b":  "#f5eef8",
    })


# ---------------------------------------------------------------------------
# Loading helpers
# ---------------------------------------------------------------------------

def load_recording(fif_path: str, csv_path: str) -> mne.Epochs | None:
    """Load one recording's epochs and attach CSV metadata by row order."""
    fif = Path(fif_path)
    csv = Path(csv_path)

    if not fif.exists():
        log.warning("FIF not found, skipping: %s", fif)
        return None
    if not csv.exists():
        log.warning("CSV not found, skipping: %s", csv)
        return None

    epochs = mne.read_epochs(str(fif), preload=True)
    df = pd.read_csv(str(csv))

    if len(epochs) != len(df):
        log.warning(
            "%s: epoch count (%d) != CSV rows (%d) — skipping.",
            fif.name, len(epochs), len(df),
        )
        return None

    metadata = df[["chord progression name", "context", "grade"]].copy()
    metadata.columns = ["chord", "context", "grade"]
    metadata = metadata.reset_index(drop=True)
    epochs.metadata = metadata

    log.info("    Loaded %d epochs — %s", len(epochs), fif.name)
    return epochs


def load_subject(recordings: list[tuple[str, str]]) -> mne.Epochs | None:
    """
    Load and concatenate all recordings for one subject.
    Returns a single Epochs object or None if all recordings failed.
    """
    parts = []
    for fif_path, csv_path in recordings:
        ep = load_recording(fif_path, csv_path)
        if ep is not None:
            parts.append(ep)

    if not parts:
        return None
    if len(parts) == 1:
        return parts[0]

    combined = mne.concatenate_epochs(parts)
    log.info("  Subject total: %d epochs across %d recordings.", len(combined), len(parts))
    return combined


# ---------------------------------------------------------------------------
# Evoked computation
# ---------------------------------------------------------------------------

def epochs_to_evoked(
    epochs: mne.Epochs,
    cfg: AnalysisConfig,
) -> dict[str, mne.Evoked]:
    """Return one baseline-corrected Evoked per context for one subject."""
    evokeds = {}
    for context in cfg.context_labels:
        subset = epochs[epochs.metadata["context"] == context]
        if len(subset) == 0:
            log.warning("No epochs for context '%s'.", context)
            continue
        evoked = subset.average()
        evoked.apply_baseline((cfg.baseline_tmin, cfg.baseline_tmax))
        evokeds[context] = evoked
    return evokeds


def grand_average_by_context(
    all_subject_evokeds: list[dict[str, mne.Evoked]],
    cfg: AnalysisConfig,
) -> dict[str, mne.Evoked]:
    """Grand-average across subjects, per context."""
    grand_avgs = {}
    for context in cfg.context_labels:
        subject_evokeds = [se[context] for se in all_subject_evokeds if context in se]
        if not subject_evokeds:
            continue
        grand_avgs[context] = mne.grand_average(subject_evokeds)
        log.info("  Grand average '%s': %d subjects.", context, len(subject_evokeds))
    return grand_avgs


# ---------------------------------------------------------------------------
# Phase 1 — Waveform plot
# ---------------------------------------------------------------------------

def plot_waveforms(
    grand_avgs: dict[str, mne.Evoked],
    cfg: AnalysisConfig,
    save_path: Path,
) -> None:
    """
    Multi-panel ERP waveform figure.
    X-axis is time relative to chord onset (0 = chord onset).
    Negative amplitude plotted upward (EEG convention).
    """
    layout = cfg.waveform_layout
    n_rows = len(layout)
    n_cols = 3

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(13, 3.2 * n_rows), sharex=True)
    fig.suptitle(
        "Grand Average ERPs — In-key vs Modulating Chords\n"
        "(time relative to chord onset; negative up)",
        fontsize=12, fontweight="bold",
    )

    ref_evoked = next(iter(grand_avgs.values()))
    times_abs = ref_evoked.times
    times_rel = times_abs - cfg.chord_onset
    plot_mask  = (times_abs >= cfg.epoch_plot_tmin) & (times_abs <= cfg.epoch_plot_tmax)
    x = times_rel[plot_mask]

    for row_idx, row in enumerate(layout):
        for col_idx, ch_name in enumerate(row):
            ax = axes[row_idx][col_idx]

            if ch_name is None:
                ax.set_visible(False)
                continue

            ax.set_title(ch_name, fontsize=10, fontweight="bold", pad=3)
            ax.axhline(0, color="black", linewidth=0.5)
            ax.axvline(0, color="black", linewidth=0.7, linestyle="--", alpha=0.5)

            # Shade component windows
            for comp, (t0, t1) in cfg.component_windows.items():
                ax.axvspan(
                    t0 - cfg.chord_onset,
                    t1 - cfg.chord_onset,
                    alpha=0.18,
                    color=cfg.component_shade_colors[comp],
                    label=comp,
                )

            for context, evoked in grand_avgs.items():
                if ch_name not in evoked.ch_names:
                    log.warning("Channel %s missing — skipped.", ch_name)
                    continue
                ch_idx   = evoked.ch_names.index(ch_name)
                data_uv  = evoked.data[ch_idx, plot_mask] * 1e6
                ax.plot(
                    x, data_uv,
                    label=cfg.context_labels[context],
                    color=cfg.context_colors[context],
                    linestyle=cfg.context_linestyles[context],
                    linewidth=1.6,
                )

            ax.invert_yaxis()
            ax.spines[["top", "right"]].set_visible(False)

    fig.text(0.5, 0.01, "Time relative to chord onset (s)", ha="center", fontsize=10)
    fig.text(0.01, 0.5, "Amplitude (µV)", va="center", rotation="vertical", fontsize=10)

    # Build legend: conditions + component shading
    ref_ax = axes[0][0]
    handles, labels = ref_ax.get_legend_handles_labels()
    cond_pairs = [(h, l) for h, l in zip(handles, labels) if l in cfg.context_labels.values()]
    comp_pairs = [(h, l) for h, l in zip(handles, labels) if l in cfg.component_windows]
    all_pairs  = cond_pairs + comp_pairs
    if all_pairs:
        fig.legend(
            [p[0] for p in all_pairs], [p[1] for p in all_pairs],
            loc="lower center", ncol=len(all_pairs),
            fontsize=8, frameon=False, bbox_to_anchor=(0.5, -0.01),
        )

    plt.tight_layout(rect=[0.03, 0.04, 1, 0.96])
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    log.info("Saved waveform plot -> %s", save_path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Phase 1 — Topomap plot
# ---------------------------------------------------------------------------

def plot_topomaps(
    grand_avgs: dict[str, mne.Evoked],
    cfg: AnalysisConfig,
    save_path: Path,
) -> None:
    """
    Rows: context_1 | context_2 | difference (Modulations - In-key)
    Columns: one per ERP component.
    """
    contexts   = list(cfg.context_labels.keys())
    components = list(cfg.component_windows.keys())
    n_rows = len(contexts) + 1
    n_cols = len(components)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.5 * n_cols, 3.2 * n_rows))
    fig.suptitle("Topographic Maps — Mean Amplitude per Component Window",
                 fontsize=12, fontweight="bold")

    ga_c1   = grand_avgs[contexts[0]]
    ga_c2   = grand_avgs[contexts[1]]
    ga_diff = ga_c2.copy()
    ga_diff.data = ga_c2.data - ga_c1.data

    row_evokeds = [ga_c1, ga_c2, ga_diff]
    row_labels  = [cfg.context_labels[c] for c in contexts] + ["Difference\n(Mod - In-key)"]

    for row_idx, (evoked, row_label) in enumerate(zip(row_evokeds, row_labels)):
        for col_idx, comp in enumerate(components):
            ax = axes[row_idx][col_idx]
            t0, t1 = cfg.component_windows[comp]

            mask      = (evoked.times >= t0) & (evoked.times <= t1)
            mean_data = evoked.data[:, mask].mean(axis=1)

            if row_idx == n_rows - 1:
                vlim = float(np.percentile(np.abs(mean_data * 1e6), 95)) or 1.0
                vmin, vmax = -vlim * 1e-6, vlim * 1e-6
            else:
                vmin, vmax = -3e-6, 3e-6

            mne.viz.plot_topomap(
                mean_data, evoked.info,
                axes=ax, show=False,
                vlim=(vmin, vmax), cmap="RdBu_r",
            )

            if row_idx == 0:
                ax.set_title(comp, fontsize=11, fontweight="bold", pad=6)
            if col_idx == 0:
                ax.text(
                    -0.3, 0.5, row_label,
                    transform=ax.transAxes,
                    fontsize=8, va="center", ha="right",
                )

    plt.tight_layout(rect=[0.1, 0, 1, 0.96])
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    log.info("Saved topomap plot -> %s", save_path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Phase 2 — Amplitude extraction & regression
# ---------------------------------------------------------------------------

def extract_amplitudes(
    all_subject_epochs: list[mne.Epochs],
    cfg: AnalysisConfig,
) -> pd.DataFrame:
    """
    Extract mean amplitude per trial per component (ROI-averaged).
    Returns DataFrame: subject | trial | context | grade | ERAN | N5 | P600 | P3a | P3b
    """
    records = []

    for subj_idx, epochs in enumerate(all_subject_epochs):
        times = epochs.times

        for trial_idx in range(len(epochs)):
            epoch_data = epochs[trial_idx].get_data()[0]  # (n_ch, n_times)
            meta = epochs.metadata.iloc[trial_idx]

            row: dict = {
                "subject": subj_idx,
                "trial":   trial_idx,
                "context": meta["context"],
                "grade":   meta["grade"],
            }

            for comp, (t0, t1) in cfg.component_windows.items():
                roi = cfg.component_channels[comp]
                ch_indices = [
                    epochs.ch_names.index(ch) for ch in roi
                    if ch in epochs.ch_names
                ]
                if not ch_indices:
                    log.warning("No ROI channels found for %s — NaN.", comp)
                    row[comp] = np.nan
                    continue

                t_mask   = (times >= t0) & (times <= t1)
                row[comp] = epoch_data[ch_indices][:, t_mask].mean() * 1e6

            records.append(row)

    return pd.DataFrame(records)


def plot_regression(
    df: pd.DataFrame,
    cfg: AnalysisConfig,
    save_path: Path,
) -> None:
    """Scatter + regression: ERP amplitude ~ behavioural grade, per component x context."""
    components = list(cfg.component_windows.keys())
    contexts   = list(cfg.context_labels.keys())

    fig, axes = plt.subplots(
        len(components), len(contexts),
        figsize=(5.5 * len(contexts), 4 * len(components)),
        squeeze=False,
    )
    fig.suptitle("ERP Amplitude ~ Behavioural Grade", fontsize=13, fontweight="bold")

    for row_idx, comp in enumerate(components):
        for col_idx, context in enumerate(contexts):
            ax     = axes[row_idx][col_idx]
            subset = df[df["context"] == context].dropna(subset=[comp])
            color  = cfg.context_colors[context]

            # All trials (faint)
            ax.scatter(subset["grade"], subset[comp], alpha=0.2, s=15, color=color)

            # Grade means
            gm = subset.groupby("grade")[comp].mean().reset_index()
            ax.scatter(gm["grade"], gm[comp], s=55, color=color,
                       edgecolors="black", linewidth=0.8, zorder=4)

            # Regression
            if len(subset) >= 4:
                slope, intercept, r, p, _ = stats.linregress(
                    subset["grade"].values, subset[comp].values
                )
                x_line = np.linspace(subset["grade"].min(), subset["grade"].max(), 100)
                ax.plot(x_line, slope * x_line + intercept, color=color, linewidth=2,
                        label=f"r = {r:+.2f},  p = {p:.3f}")
                ax.legend(fontsize=8, frameon=False)

            ax.axhline(0, color="black", linewidth=0.5, linestyle="--")
            ax.invert_yaxis()
            ax.set_xlabel("Behavioural grade", fontsize=9)
            ax.set_ylabel(f"Mean amplitude (µV)\n[{comp} ROI]", fontsize=9)
            ax.set_title(f"{comp} — {cfg.context_labels[context]}", fontsize=10, fontweight="bold")
            ax.spines[["top", "right"]].set_visible(False)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    log.info("Saved regression plot -> %s", save_path)
    plt.close(fig)


def print_regression_table(df: pd.DataFrame, cfg: AnalysisConfig) -> None:
    print("\n" + "=" * 68)
    print(f"{'Component':<8} {'Context':<22} {'N':>5} {'r':>7} {'p':>9}  sig")
    print("-" * 68)
    for comp in cfg.component_windows:
        for context, label in cfg.context_labels.items():
            subset = df[df["context"] == context].dropna(subset=[comp])
            if len(subset) < 4:
                continue
            r, p   = stats.pearsonr(subset["grade"], subset[comp])
            stars  = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"
            print(f"{comp:<8} {label:<22} {len(subset):>5} {r:>+7.3f} {p:>9.4f}  {stars}")
    print("=" * 68 + "\n")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run_analysis(cfg: AnalysisConfig) -> None:
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_subject_epochs:  list[mne.Epochs]            = []
    all_subject_evokeds: list[dict[str, mne.Evoked]] = []

    for subj_idx, recordings in enumerate(SUBJECTS):
        log.info("Loading subject %02d (%d recordings) ...", subj_idx, len(recordings))
        epochs = load_subject(recordings)
        if epochs is None:
            log.warning("  Subject %02d: no valid data — skipped.", subj_idx)
            continue

        all_subject_epochs.append(epochs)
        all_subject_evokeds.append(epochs_to_evoked(epochs, cfg))

    if not all_subject_epochs:
        log.error("No subjects loaded. Check paths in SUBJECTS list.")
        return

    log.info("\n%d subject(s) loaded successfully.", len(all_subject_epochs))

    # Phase 1
    log.info("\n--- Phase 1: Context comparison ---")
    grand_avgs = grand_average_by_context(all_subject_evokeds, cfg)

    if len(grand_avgs) < 2:
        log.error("Need both contexts present.")
        return

    plot_waveforms(grand_avgs, cfg, out_dir / "erp_waveforms.png")
    plot_topomaps( grand_avgs, cfg, out_dir / "erp_topomaps.png")

    # Phase 2
    log.info("\n--- Phase 2: ERP amplitude ~ Grade regression ---")
    amp_df = extract_amplitudes(all_subject_epochs, cfg)
    amp_df.to_csv(out_dir / "erp_amplitudes.csv", index=False)
    log.info("Amplitude table -> %s", out_dir / "erp_amplitudes.csv")

    print_regression_table(amp_df, cfg)
    plot_regression(amp_df, cfg, out_dir / "erp_grade_regression.png")

    log.info("\nAll outputs saved to: %s", out_dir.resolve())


if __name__ == "__main__":
    cfg = AnalysisConfig()
    run_analysis(cfg)