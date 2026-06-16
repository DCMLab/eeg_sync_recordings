"""
Input Channel Delay Analysis: Channel A vs Channel B
-----------------------------------------------------
Detects rising edges of periodic square wave bursts to measure
inter-channel latency of a sound card.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.io import wavfile

# ── Configuration ──────────────────────────────────────────────────────────────
CHANNEL_A_PATH = "files/Stimuli_aux1.wav"
CHANNEL_B_PATH = "files/Stimuli_aux2.wav"

THRESHOLD       = 0.3    # fraction of peak amplitude to count as "high" (0–1)
MIN_INTERVAL_MS = 600    # minimum gap between two rising edges (ms)
MATCH_WINDOW_MS = 50     # search window to pair A and B edges (ms)

# Epoch window around each rising edge (ms)
EPOCH_PRE_MS  = 10
EPOCH_POST_MS = 40

ROLLING_WINDOW = 5
# ──────────────────────────────────────────────────────────────────────────────


def load_wav_mono(path: str) -> tuple[int, np.ndarray]:
    sr, data = wavfile.read(path)
    if data.ndim > 1:
        data = data.mean(axis=1)
    data = data.astype(np.float64)
    peak = np.max(np.abs(data))
    if peak > 0:
        data /= peak
    return sr, data


def detect_rising_edges(signal: np.ndarray, sr: int,
                         threshold: float,
                         min_interval_ms: float) -> np.ndarray:
    """
    Threshold the signal, then find rising edges (0→1 transitions).
    Much faster than peak-finding + backtracking for square waves.
    """
    binary = (np.abs(signal) > threshold).astype(np.int8)
    # diff > 0 marks the first sample where signal crosses threshold upward
    edges = np.where(np.diff(binary) > 0)[0] + 1

    # Enforce minimum interval between edges
    if len(edges) == 0:
        return edges
    min_dist = int(min_interval_ms * sr / 1000)
    kept = [edges[0]]
    for e in edges[1:]:
        if e - kept[-1] >= min_dist:
            kept.append(e)
    return np.array(kept)


def build_epochs(signal: np.ndarray, sr: int,
                 onsets: np.ndarray,
                 pre_ms: float, post_ms: float) -> np.ndarray:
    pre  = int(pre_ms  * sr / 1000)
    post = int(post_ms * sr / 1000)
    epochs = []
    for idx in onsets:
        start, end = idx - pre, idx + post
        if start >= 0 and end <= len(signal):
            ep = signal[start:end].copy()
            ep -= ep[:pre].mean()
            epochs.append(ep)
    if not epochs:
        raise ValueError("No valid epochs — adjust THRESHOLD or EPOCH windows.")
    return np.vstack(epochs)


def rolling_median(x, y, w):
    out_x, out_y = [], []
    for i in range(len(y)):
        lo = max(0, i - w + 1)
        out_x.append(x[i])
        out_y.append(np.median(y[lo:i + 1]))
    return np.array(out_x), np.array(out_y)


# ── Load ──────────────────────────────────────────────────────────────────────
print("Loading files …")
sr_a, ch_a = load_wav_mono(CHANNEL_A_PATH)
sr_b, ch_b = load_wav_mono(CHANNEL_B_PATH)

if sr_a != sr_b:
    raise ValueError(f"Sample-rate mismatch: A={sr_a} Hz, B={sr_b} Hz")
sr = sr_a
print(f"  Sample rate : {sr} Hz  (resolution = {1/sr*1000:.4f} ms/sample)")
print(f"  Channel A   : {len(ch_a)/sr:.3f} s")
print(f"  Channel B   : {len(ch_b)/sr:.3f} s")


# ── Detect rising edges ───────────────────────────────────────────────────────
print("\nDetecting rising edges …")
edges_a = detect_rising_edges(ch_a, sr, THRESHOLD, MIN_INTERVAL_MS)
edges_b = detect_rising_edges(ch_b, sr, THRESHOLD, MIN_INTERVAL_MS)
print(f"  Channel A edges : {len(edges_a)}")
print(f"  Channel B edges : {len(edges_b)}")

if len(edges_a) == 0 or len(edges_b) == 0:
    raise RuntimeError("No edges found — try lowering THRESHOLD.")


# ── Match pairs ───────────────────────────────────────────────────────────────
match_window = int(MATCH_WINDOW_MS * sr / 1000)
delays_samples, matched_a, matched_b = [], [], []

for a in edges_a:
    candidates = edges_b[
        (edges_b >= a - match_window) &
        (edges_b <= a + match_window)
    ]
    if len(candidates) == 0:
        continue
    nearest = candidates[np.argmin(np.abs(candidates - a))]
    delays_samples.append(int(nearest) - int(a))
    matched_a.append(a)
    matched_b.append(nearest)

delays_ms  = np.array(delays_samples) / sr * 1000
matched_a  = np.array(matched_a)
matched_b  = np.array(matched_b)

print(f"  Matched pairs   : {len(delays_ms)}")
if len(delays_ms) == 0:
    raise RuntimeError("No pairs matched — increase MATCH_WINDOW_MS.")

median_ms = np.median(delays_ms)
mean_ms   = np.mean(delays_ms)
std_ms    = np.std(delays_ms)

print(f"\n{'─'*45}")
print(f"  Delay = B − A  (positive = B lags A)")
print(f"  Median : {median_ms:+.4f} ms")
print(f"  Mean   : {mean_ms:+.4f} ms")
print(f"  Std    : {std_ms:.4f} ms")
print(f"  Min    : {np.min(delays_ms):+.4f} ms")
print(f"  Max    : {np.max(delays_ms):+.4f} ms")
print(f"  Range  : {np.max(delays_ms)-np.min(delays_ms):.4f} ms")
print(f"{'─'*45}")


# ── Epochs aligned to Channel A edges ─────────────────────────────────────────
epochs_a = build_epochs(ch_a, sr, matched_a, EPOCH_PRE_MS, EPOCH_POST_MS)
epochs_b = build_epochs(ch_b, sr, matched_a, EPOCH_PRE_MS, EPOCH_POST_MS)
n = min(len(epochs_a), len(epochs_b))
epochs_a, epochs_b = epochs_a[:n], epochs_b[:n]
t_axis = np.linspace(-EPOCH_PRE_MS, EPOCH_POST_MS, epochs_a.shape[1])

COLOR_A = "#E53935"
COLOR_B = "#1E88E5"


# ── Plot ──────────────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(13, 8))
fig.suptitle("Sound Card Inter-Channel Delay  (A = reference, B = test)",
             fontsize=14, fontweight="bold")
gs = gridspec.GridSpec(3, 2, figure=fig, hspace=0.45, wspace=0.35)


# Panel 1 — full waveforms
ax_full = fig.add_subplot(gs[0, :])
t_full = np.arange(max(len(ch_a), len(ch_b))) / sr
ax_full.plot(t_full[:len(ch_a)], ch_a,       color=COLOR_A, lw=0.4, alpha=0.7, label="Channel A")
ax_full.plot(t_full[:len(ch_b)], ch_b - 2.2, color=COLOR_B, lw=0.4, alpha=0.7,
             label="Channel B (offset)")
ax_full.vlines(matched_a / sr,  -1,   1,    color=COLOR_A, lw=0.9, alpha=0.8, label="A edges")
ax_full.vlines(matched_b / sr, -3.2, -1.2,  color=COLOR_B, lw=0.9, alpha=0.8,
               linestyle="--", label="B edges")
ax_full.set_xlabel("Time (s)")
ax_full.set_ylabel("Amplitude (norm.)")
ax_full.set_title("Full recordings with detected rising edges")
ax_full.legend(fontsize=8, ncol=4, loc="upper right")


# Panel 2 — epoch overlay
ax_ep = fig.add_subplot(gs[1, :])
for ep in epochs_a:
    ax_ep.plot(t_axis, ep, color=COLOR_A, lw=0.5, alpha=0.15)
for ep in epochs_b:
    ax_ep.plot(t_axis, ep, color=COLOR_B, lw=0.5, alpha=0.15)
ax_ep.plot(t_axis, epochs_a.mean(axis=0), color=COLOR_A, lw=2.2,
           label=f"Channel A avg  (n={n})")
ax_ep.plot(t_axis, epochs_b.mean(axis=0), color=COLOR_B, lw=2.2,
           label=f"Channel B avg  (n={n})")
ax_ep.axvline(0,         color=COLOR_A, lw=1.2, linestyle="--", alpha=0.8, label="A edge (t=0)")
ax_ep.axvline(median_ms, color=COLOR_B, lw=1.2, linestyle="--", alpha=0.8,
              label=f"Median B edge ({median_ms:+.3f} ms)")
ax_ep.set_xlabel("Time relative to Channel A rising edge (ms)")
ax_ep.set_ylabel("Amplitude (norm.)")
ax_ep.set_title("Epochs aligned to Channel A rising edge")
ax_ep.legend(fontsize=9, loc="upper right")


# Panel 3 — histogram
ax_hist = fig.add_subplot(gs[2, 0])
ax_hist.hist(delays_ms, bins=min(30, max(5, len(delays_ms))),
             color="#7B1FA2", edgecolor="white", linewidth=0.5)
ax_hist.axvline(median_ms, color="#FF6F00", lw=2, linestyle="--",
                label=f"Median {median_ms:+.4f} ms")
ax_hist.axvline(mean_ms,   color="#EF5350", lw=2, linestyle="-.",
                label=f"Mean {mean_ms:+.4f} ms")
ax_hist.axvline(0, color="black", lw=1, linestyle=":", alpha=0.5, label="Zero")
ax_hist.set_xlabel("Delay  B − A  (ms)")
ax_hist.set_ylabel("Count")
ax_hist.set_title("Delay distribution")
ax_hist.legend(fontsize=8)


# Panel 4 — delay over time
ax_time = fig.add_subplot(gs[2, 1])
rec_times = matched_a / sr
ax_time.scatter(rec_times, delays_ms, color="#00796B", s=20, alpha=0.7,
                zorder=3, label="Per-edge delay")
roll_x, roll_y = rolling_median(rec_times, delays_ms, ROLLING_WINDOW)
ax_time.plot(roll_x, roll_y, color="#004D40", lw=2, zorder=4,
             label=f"Rolling median (w={ROLLING_WINDOW})")
ax_time.axhline(mean_ms,   color="#EF5350", lw=1.5, linestyle="-.",
                label=f"Mean {mean_ms:+.4f} ms")
ax_time.fill_between(rec_times, mean_ms - std_ms, mean_ms + std_ms,
                     alpha=0.15, color="#EF5350", label=f"±1 SD ({std_ms:.4f} ms)")
ax_time.axhline(median_ms, color="#FF6F00", lw=1.5, linestyle="--",
                label=f"Median {median_ms:+.4f} ms")
ax_time.axhline(0, color="black", lw=1, linestyle=":", alpha=0.4)
ax_time.set_xlabel("Time in recording (s)")
ax_time.set_ylabel("Delay B − A (ms)")
ax_time.set_title("Delay evolution over time")
ax_time.legend(fontsize=7, loc="best")


out_path = "channel_delay_analysis.png"
plt.savefig(out_path, dpi=150, bbox_inches="tight")
print(f"\nPlot saved → {out_path}")
plt.show()