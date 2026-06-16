"""
Cadence & Jitter Analysis
--------------------------
Two WAV files both contain spikes theoretically spaced 3 s apart.
This script detects all spikes, computes the inter-spike intervals (ISI),
and shows statistics + visualisations to identify which file is driving
the cadence and how much jitter each has.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.io import wavfile

# ── Configuration ──────────────────────────────────────────────────────────────
FILE_A_PATH      = "files/Audio 3s PC SC.wav"   # e.g. audio stimulus
FILE_B_PATH      = "files/Trigger 3s spaced_2.wav"   # e.g. EEG trigger

FILE_A_LABEL     = "Stimulus"
FILE_B_LABEL     = "Trigger"

EXPECTED_ISI_S   = 3.0      # expected inter-spike interval (seconds)
THRESHOLD_FRAC   = 0.1      # fraction of max amplitude to count as a spike
MIN_INTERVAL_S   = 0.5      # min gap between two spikes — set to < expected ISI
# ──────────────────────────────────────────────────────────────────────────────


def load_wav_mono(path):
    sr, data = wavfile.read(path)
    if data.ndim > 1:
        data = data.mean(axis=1)
    data = data.astype(np.float64)
    peak = np.max(np.abs(data))
    if peak > 0:
        data /= peak
    return sr, data


def detect_spikes(data, sr, threshold_frac=0.1, min_interval_s=0.5):
    skip = int(sr * min_interval_s)
    threshold = data.max() * threshold_frac
    res = [0]
    for x in np.argwhere(data > threshold):
        idx = x.item()
        if idx > res[-1] + skip:
            res.append(idx)
    return np.array(res[1:])


def isi_stats(spikes_s, label, expected):
    isi = np.diff(spikes_s)
    err = isi - expected           # signed error vs expected cadence
    print(f"\n  [{label}]")
    print(f"    Spikes detected  : {len(spikes_s)}")
    print(f"    ISI mean         : {isi.mean()*1000:.2f} ms  (expected {expected*1000:.0f} ms)")
    print(f"    ISI median       : {np.median(isi)*1000:.2f} ms")
    print(f"    ISI std (jitter) : {isi.std()*1000:.3f} ms")
    print(f"    ISI min / max    : {isi.min()*1000:.2f} / {isi.max()*1000:.2f} ms")
    print(f"    Drift over rec.  : {(isi[-1]-isi[0])*1000:+.2f} ms  (last − first ISI)")
    return isi, err


# ── Load & detect ──────────────────────────────────────────────────────────────
print("Loading files …")
sr_a, sig_a = load_wav_mono(FILE_A_PATH)
sr_b, sig_b = load_wav_mono(FILE_B_PATH)

spikes_a = detect_spikes(sig_a, sr_a, THRESHOLD_FRAC, MIN_INTERVAL_S)
spikes_b = detect_spikes(sig_b, sr_b, THRESHOLD_FRAC, MIN_INTERVAL_S)

spikes_a_s = spikes_a / sr_a
spikes_b_s = spikes_b / sr_b

print(f"\n{'─'*50}")
print("CADENCE / JITTER REPORT")
print(f"{'─'*50}")
isi_a, err_a = isi_stats(spikes_a_s, FILE_A_LABEL, EXPECTED_ISI_S)
isi_b, err_b = isi_stats(spikes_b_s, FILE_B_LABEL, EXPECTED_ISI_S)

# Which file has lower jitter → drives the cadence
jitter_a, jitter_b = isi_a.std(), isi_b.std()
driver = FILE_A_LABEL if jitter_a < jitter_b else FILE_B_LABEL
print(f"\n{'─'*50}")
print(f"  Lower jitter  → {driver} is most likely driving the cadence")
print(f"  Jitter ratio  : {max(jitter_a,jitter_b)/min(jitter_a,jitter_b):.1f}×")
print(f"{'─'*50}")


# ── Spike-to-spike offset between files ───────────────────────────────────────
# Pair spikes by index (assumes same number of spikes or close)
n_pairs = min(len(spikes_a_s), len(spikes_b_s))
offsets_ms = (spikes_a_s[:n_pairs] - spikes_b_s[:n_pairs]) * 1000


# ── Plot ───────────────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(12, 8))
fig.suptitle("Cadence & Jitter Analysis", fontsize=14, fontweight="bold")

gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.55, wspace=0.38)

COLOR_A = "#1565C0"
COLOR_B = "#B71C1C"

spike_indices = np.arange(1, len(isi_a) + 1)   # interval n is between spike n and n+1

# ── Row 0: ISI over time (both files side by side + combined) ─────────────────
ax_isi_a = fig.add_subplot(gs[0, 0])
ax_isi_a.plot(spike_indices[:len(isi_a)], isi_a * 1000,
              color=COLOR_A, lw=1.2, marker="o", ms=3)
ax_isi_a.axhline(EXPECTED_ISI_S * 1000, color="gray", lw=1, linestyle="--", alpha=0.6)
ax_isi_a.axhline(isi_a.mean() * 1000, color=COLOR_A, lw=1.5, linestyle="-.",
                 label=f"mean {isi_a.mean()*1000:.1f} ms")
ax_isi_a.set_title(f"{FILE_A_LABEL} — ISI over time")
ax_isi_a.set_xlabel("Interval index")
ax_isi_a.set_ylabel("ISI (ms)")
ax_isi_a.legend(fontsize=8)

ax_isi_b = fig.add_subplot(gs[0, 1])
ax_isi_b.plot(spike_indices[:len(isi_b)], isi_b * 1000,
              color=COLOR_B, lw=1.2, marker="o", ms=3)
ax_isi_b.axhline(EXPECTED_ISI_S * 1000, color="gray", lw=1, linestyle="--", alpha=0.6)
ax_isi_b.axhline(isi_b.mean() * 1000, color=COLOR_B, lw=1.5, linestyle="-.",
                 label=f"mean {isi_b.mean()*1000:.1f} ms")
ax_isi_b.set_title(f"{FILE_B_LABEL} — ISI over time")
ax_isi_b.set_xlabel("Interval index")
ax_isi_b.set_ylabel("ISI (ms)")
ax_isi_b.legend(fontsize=8)

# Overlay both on shared axis
ax_both = fig.add_subplot(gs[0, 2])
n_shared = min(len(isi_a), len(isi_b))
ax_both.plot(spike_indices[:n_shared], isi_a[:n_shared] * 1000,
             color=COLOR_A, lw=1, alpha=0.8, marker="o", ms=2.5, label=FILE_A_LABEL)
ax_both.plot(spike_indices[:n_shared], isi_b[:n_shared] * 1000,
             color=COLOR_B, lw=1, alpha=0.8, marker="s", ms=2.5, label=FILE_B_LABEL)
ax_both.axhline(EXPECTED_ISI_S * 1000, color="gray", lw=1, linestyle="--", alpha=0.6,
                label=f"Expected {EXPECTED_ISI_S*1000:.0f} ms")
ax_both.set_title("ISI comparison")
ax_both.set_xlabel("Interval index")
ax_both.set_ylabel("ISI (ms)")
ax_both.legend(fontsize=8)


# ── Row 1: Jitter (error from expected) ───────────────────────────────────────
ax_err_a = fig.add_subplot(gs[1, 0])
ax_err_a.bar(spike_indices[:len(err_a)], err_a * 1000,
             color=COLOR_A, alpha=0.7, width=0.8)
ax_err_a.axhline(0, color="gray", lw=1)
ax_err_a.set_title(f"{FILE_A_LABEL} — jitter  (std={jitter_a*1000:.2f} ms)")
ax_err_a.set_xlabel("Interval index")
ax_err_a.set_ylabel("Error vs expected (ms)")

ax_err_b = fig.add_subplot(gs[1, 1])
ax_err_b.bar(spike_indices[:len(err_b)], err_b * 1000,
             color=COLOR_B, alpha=0.7, width=0.8)
ax_err_b.axhline(0, color="gray", lw=1)
ax_err_b.set_title(f"{FILE_B_LABEL} — jitter  (std={jitter_b*1000:.2f} ms)")
ax_err_b.set_xlabel("Interval index")
ax_err_b.set_ylabel("Error vs expected (ms)")

# Cumulative drift
ax_drift = fig.add_subplot(gs[1, 2])
cum_a = np.cumsum(err_a) * 1000
cum_b = np.cumsum(err_b) * 1000
ax_drift.plot(spike_indices[:len(cum_a)], cum_a, color=COLOR_A, lw=1.5, label=FILE_A_LABEL)
ax_drift.plot(spike_indices[:len(cum_b)], cum_b, color=COLOR_B, lw=1.5, label=FILE_B_LABEL)
ax_drift.axhline(0, color="gray", lw=1, linestyle="--")
ax_drift.set_title("Cumulative drift from expected")
ax_drift.set_xlabel("Interval index")
ax_drift.set_ylabel("Cumulative error (ms)")
ax_drift.legend(fontsize=8)


# ── Row 2: ISI histograms + spike offset A−B over time ────────────────────────
ax_hist_a = fig.add_subplot(gs[2, 0])
ax_hist_a.hist(isi_a * 1000, bins=min(30, len(isi_a)),
               color=COLOR_A, edgecolor="white", lw=0.5, alpha=0.85)
ax_hist_a.axvline(isi_a.mean() * 1000, color="navy", lw=2, linestyle="--",
                  label=f"mean {isi_a.mean()*1000:.1f} ms")
ax_hist_a.axvline(EXPECTED_ISI_S * 1000, color="gray", lw=1.5, linestyle=":",
                  label=f"expected {EXPECTED_ISI_S*1000:.0f} ms")
ax_hist_a.set_title(f"{FILE_A_LABEL} — ISI distribution")
ax_hist_a.set_xlabel("ISI (ms)")
ax_hist_a.set_ylabel("Count")
ax_hist_a.legend(fontsize=8)

ax_hist_b = fig.add_subplot(gs[2, 1])
ax_hist_b.hist(isi_b * 1000, bins=min(30, len(isi_b)),
               color=COLOR_B, edgecolor="white", lw=0.5, alpha=0.85)
ax_hist_b.axvline(isi_b.mean() * 1000, color="darkred", lw=2, linestyle="--",
                  label=f"mean {isi_b.mean()*1000:.1f} ms")
ax_hist_b.axvline(EXPECTED_ISI_S * 1000, color="gray", lw=1.5, linestyle=":",
                  label=f"expected {EXPECTED_ISI_S*1000:.0f} ms")
ax_hist_b.set_title(f"{FILE_B_LABEL} — ISI distribution")
ax_hist_b.set_xlabel("ISI (ms)")
ax_hist_b.set_ylabel("Count")
ax_hist_b.legend(fontsize=8)

# Spike-to-spike offset A − B
ax_off = fig.add_subplot(gs[2, 2])
ax_off.plot(np.arange(1, n_pairs + 1), offsets_ms,
            color="#6A1B9A", lw=1.2, marker="o", ms=3)
ax_off.axhline(np.median(offsets_ms), color="#6A1B9A", lw=1.5, linestyle="--",
               label=f"median {np.median(offsets_ms):+.1f} ms")
ax_off.axhline(0, color="gray", lw=1, alpha=0.5)
ax_off.set_title(f"Spike offset  {FILE_A_LABEL} − {FILE_B_LABEL}")
ax_off.set_xlabel("Spike index")
ax_off.set_ylabel("Offset (ms)")
ax_off.legend(fontsize=8)

plt.savefig("cadence_jitter.png", dpi=150, bbox_inches="tight")
print("\nPlot saved → cadence_jitter.png")
plt.show()