"""
Delay Analysis: EEG Triggers vs Audio Stimulus
-----------------------------------------------
Simple threshold-based spike detection (no filtering, no peak-finding library).
For each trigger spike, finds the nearest stimulus spike and computes the delay.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.io import wavfile

# ── Configuration ──────────────────────────────────────────────────────────────
STIMULUS_PATH = "files/Audio Stimuli (Trigger Sound).wav"
TRIGGERS_PATH = "files/Triggers (Trigger Sound).wav"

THRESHOLD_FRAC   = 0.1    # fraction of signal max to count as a spike
MIN_INTERVAL_S   = 1    # minimum gap between two spikes (seconds)
MATCH_WINDOW_MS  = 500    # max distance to look for a paired spike (ms)

EPOCH_PRE_MS     = 50
EPOCH_POST_MS    = 200
ROLLING_WINDOW   = 5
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


def detect_spikes(data, sr, threshold_frac=0.1, min_interval_s=0.1):
    """
    Your simple algorithm: scan for samples above threshold,
    enforce a minimum gap between accepted spikes.
    """
    skip = int(sr * min_interval_s)
    threshold = data.max() * threshold_frac
    res = [0]
    for x in np.argwhere(data > threshold):
        idx = x.item()
        if idx > res[-1] + skip:
            res.append(idx)
    return np.array(res[1:])


def rolling_median(x, y, w):
    out_x, out_y = [], []
    for i in range(len(y)):
        lo = max(0, i - w + 1)
        out_x.append(x[i])
        out_y.append(np.median(y[lo:i + 1]))
    return np.array(out_x), np.array(out_y)


# ── Load ───────────────────────────────────────────────────────────────────────
print("Loading files …")
sr_s, stim    = load_wav_mono(STIMULUS_PATH)
sr_t, trigger = load_wav_mono(TRIGGERS_PATH)

if sr_s != sr_t:
    raise ValueError(f"Sample-rate mismatch: Stimulus={sr_s} Hz, Triggers={sr_t} Hz")
sr = sr_s
print(f"  Sample rate : {sr} Hz")
print(f"  Stimulus    : {len(stim)/sr:.3f} s")
print(f"  Triggers    : {len(trigger)/sr:.3f} s")


# ── Detect ─────────────────────────────────────────────────────────────────────
print("\nDetecting spikes …")
stim_onsets = detect_spikes(stim,    sr, THRESHOLD_FRAC, MIN_INTERVAL_S)
trig_onsets = detect_spikes(trigger, sr, THRESHOLD_FRAC, MIN_INTERVAL_S)
print(f"  Stimulus spikes  : {len(stim_onsets)}")
print(f"  Trigger  spikes  : {len(trig_onsets)}")


# ── Match pairs ────────────────────────────────────────────────────────────────
match_window = int(MATCH_WINDOW_MS * sr / 1000)
delays_ms, matched_trig, matched_stim = [], [], []

for t in trig_onsets:
    candidates = stim_onsets[
        (stim_onsets >= t - match_window) &
        (stim_onsets <= t + match_window)
    ]
    if len(candidates) == 0:
        continue
    nearest = candidates[np.argmin(np.abs(candidates - t))]
    delays_ms.append((nearest - t) / sr * 1000)
    matched_trig.append(t)
    matched_stim.append(nearest)

delays_ms    = np.array(delays_ms)
matched_trig = np.array(matched_trig)
matched_stim = np.array(matched_stim)

if len(delays_ms) == 0:
    raise RuntimeError("No pairs matched — adjust MATCH_WINDOW_MS or THRESHOLD_FRAC.")

median_ms = np.median(delays_ms)
mean_ms   = np.mean(delays_ms)
std_ms    = np.std(delays_ms)

print(f"\n{'─'*40}")
print(f"  Matched pairs : {len(delays_ms)}")
print(f"  Median delay  : {median_ms:+.3f} ms")
print(f"  Mean   delay  : {mean_ms:+.3f} ms")
print(f"  Std    delay  : {std_ms:.3f} ms")
print(f"{'─'*40}")


# ── Epochs around trigger onset ────────────────────────────────────────────────
pre  = int(EPOCH_PRE_MS  * sr / 1000)
post = int(EPOCH_POST_MS * sr / 1000)
t_axis = np.linspace(-EPOCH_PRE_MS, EPOCH_POST_MS, pre + post)

trig_epochs, stim_epochs = [], []
for t, s in zip(matched_trig, matched_stim):
    # trigger epoch
    if t - pre >= 0 and t + post <= len(trigger):
        ep = trigger[t - pre:t + post].copy()
        ep -= ep[:pre].mean()
        trig_epochs.append(ep)
    # stimulus epoch (cut relative to trigger onset so axes are shared)
    if t - pre >= 0 and t + post <= len(stim):
        ep = stim[t - pre:t + post].copy()
        ep -= ep[:pre].mean()
        stim_epochs.append(ep)

n = min(len(trig_epochs), len(stim_epochs))
trig_epochs = np.vstack(trig_epochs[:n])
stim_epochs = np.vstack(stim_epochs[:n])


# ── Plot ───────────────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(12, 8))
fig.suptitle("EEG Trigger  ↔  Audio Stimulus — Delay Analysis",
             fontsize=14, fontweight="bold")

gs = gridspec.GridSpec(3, 2, figure=fig, hspace=0.45, wspace=0.35)

# Panel 1 — full waveforms
ax = fig.add_subplot(gs[0, :])
t_full = np.arange(len(trigger)) / sr
ax.plot(t_full, trigger, color="#888", lw=0.3, alpha=0.5, label="Trigger")
ax.plot(np.arange(len(stim)) / sr, stim,
        color="#2196F3", lw=0.4, alpha=0.6, label="Stimulus")
ax.vlines(matched_trig / sr, -1, 1,
          color="#E53935", lw=0.8, alpha=0.7, label="Trigger spikes")
ax.vlines(matched_stim / sr, -1, 1,
          color="#43A047", lw=0.8, alpha=0.7, linestyle="--", label="Stimulus spikes")
ax.set_xlabel("Time (s)")
ax.set_ylabel("Amplitude (norm.)")
ax.set_title("Full recording with detected spikes")
ax.legend(fontsize=8, ncol=4, loc="upper right")

# Panel 2 — averaged epochs
ax2 = fig.add_subplot(gs[1, :])
for ep in trig_epochs:
    ax2.plot(t_axis, ep, color="#E53935", lw=0.4, alpha=0.1)
for ep in stim_epochs:
    ax2.plot(t_axis, ep, color="#1565C0", lw=0.4, alpha=0.1)
ax2.plot(t_axis, trig_epochs.mean(axis=0), color="#B71C1C", lw=2,
         label=f"Trigger avg (n={n})")
ax2.plot(t_axis, stim_epochs.mean(axis=0), color="#0D47A1", lw=2,
         label=f"Stimulus avg (n={n})")
ax2.axvline(0,         color="#B71C1C", lw=1.2, linestyle="--", alpha=0.7)
ax2.axvline(median_ms, color="#0D47A1", lw=1.2, linestyle="--", alpha=0.7)
ax2.set_xlabel("Time relative to trigger onset (ms)")
ax2.set_ylabel("Amplitude (norm.)")
ax2.set_title(f"Trigger-aligned epochs  |  median stimulus onset = {median_ms:+.1f} ms")
ax2.legend(fontsize=9)

# Panel 3 — delay histogram
ax3 = fig.add_subplot(gs[2, 0])
ax3.hist(delays_ms, bins=min(30, len(delays_ms)),
         color="#7B1FA2", edgecolor="white", lw=0.5)
ax3.axvline(median_ms, color="#FF6F00", lw=2, linestyle="--",
            label=f"Median {median_ms:+.2f} ms")
ax3.axvline(mean_ms,   color="#EF5350", lw=2, linestyle="-.",
            label=f"Mean {mean_ms:+.2f} ms")
ax3.set_xlabel("Delay  trigger → stimulus (ms)")
ax3.set_ylabel("Count")
ax3.set_title("Delay distribution")
ax3.legend(fontsize=8)

# Panel 4 — delay over time
ax4 = fig.add_subplot(gs[2, 1])
rec_times = matched_trig / sr
ax4.scatter(rec_times, delays_ms, color="#00796B", s=20, alpha=0.6, zorder=3,
            label="Per-event")
rx, ry = rolling_median(rec_times, delays_ms, ROLLING_WINDOW)
ax4.plot(rx, ry, color="#004D40", lw=2, zorder=4,
         label=f"Rolling median (w={ROLLING_WINDOW})")
ax4.axhline(mean_ms, color="#EF5350", lw=1.5, linestyle="-.",
            label=f"Mean {mean_ms:+.2f} ms")
ax4.fill_between(rec_times, mean_ms - std_ms, mean_ms + std_ms,
                 alpha=0.15, color="#EF5350", label=f"±1 SD ({std_ms:.2f} ms)")
ax4.axhline(median_ms, color="#FF6F00", lw=1.5, linestyle="--",
            label=f"Median {median_ms:+.2f} ms")
ax4.set_xlabel("Time in recording (s)")
ax4.set_ylabel("Delay (ms)")
ax4.set_title("Delay evolution over time")
ax4.legend(fontsize=7)

plt.savefig("delay_analysis_trigger_sound.png", dpi=150, bbox_inches="tight")
print("\nPlot saved")
plt.show()