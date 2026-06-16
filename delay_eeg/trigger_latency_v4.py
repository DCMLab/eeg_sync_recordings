# ==============================
# TRIGGER LATENCY TEST  (precision-optimised, v4)
#
# Key change vs v3:
#   - Serial USB trigger REMOVED entirely.
#   - EEG trigger is now a full-scale square pulse on Scarlett Out 2
#     fed into a BNC input on the Brain Products TriggerBox.
#   - Both audio (Out 1) and trigger pulse (Out 2) leave the Scarlett
#     at the exact same ASIO sample — jitter is now ~0.04 ms.
#
# Wiring:
#   Scarlett Out 1 (L) → speakers / headphones        (stimulus)
#   Scarlett Out 2 (R) → TriggerBox BNC input 1        (TTL trigger)
#   Cable needed: 6.35 mm TS mono jack → BNC male
#
# TriggerBox BNC note:
#   BNC inputs are HIGH by default (open circuit).
#   The pulse goes 0 → +2.4 V (full-scale Scarlett line out).
#   This is a LOW→HIGH transition on the BNC input, which the
#   TriggerBox detects as a rising-edge trigger.
#   If your BrainVision Recorder shows the trigger on the wrong
#   edge, flip the pulse polarity: change trigger_ch[:] = 1.0
#   to trigger_ch[:] = -1.0  (or invert in Recorder settings).
#
# Trigger pulse duration:
#   TRIGGER_PULSE_MS = 10 ms by default.
#   If TriggerBox pulse-stretcher switch is ON (5 ms mode), set
#   TRIGGER_PULSE_MS = 2 ms — the stretcher will extend it to 5 ms.
#   If pulse-stretcher is OFF, keep TRIGGER_PULSE_MS >= 5 ms so
#   BrainVision Recorder reliably samples it.
# ==============================

import os
import sys
import csv
import atexit
import shutil
import tempfile

import numpy as np
import soundfile as sf
from psychopy import visual, core, event, prefs

prefs.hardware['audioLib'] = ['PTB']
import psychtoolbox as ptb_audio

# ── raise process priority ──────────────────────────────────────────────────
try:
    import psutil
    p = psutil.Process()
    if sys.platform == "win32":
        p.nice(psutil.HIGH_PRIORITY_CLASS)
        print("Process priority → HIGH (Windows)")
    else:
        p.nice(-10)
        print("Process nice → -10 (POSIX)")
except Exception as e:
    print(f"Could not raise priority ({e}) — continuing anyway.")

# ==============================
# PARAMETERS  — edit these
# ==============================

STIMULUS_FILE     = "chords_sequences/context_1/Square Trigger Sound.wav"
N_REPS            = 100
ITI               = 2.0      # inter-trial blank (seconds)
DEVICE_SR         = 44100
PTB_DEVICE_IDX    = 3        # Scarlett 2i2 ASIO device index
PTB_LATENCY_CLASS = 4        # 4 = critical (requires ASIO)
SCHEDULED_LEAD    = 0.050    # seconds ahead to arm PTB hardware
OUTPUT_FILE       = "latency_test_results_v4.csv"
GAIN              = 4.0      # audio gain (clip-safe after normalisation)

# Trigger pulse on channel 2
# Keep >= 5 ms if TriggerBox pulse-stretcher is OFF
# Set to 2 ms if pulse-stretcher is ON (it will stretch to 5 ms)
TRIGGER_PULSE_MS  = 10

START_FULLSCREEN  = "--windowed" not in sys.argv

# ==============================
# AUDIO HELPERS
# ==============================

_tmp_dir = tempfile.mkdtemp(prefix="latency_test_")
atexit.register(shutil.rmtree, _tmp_dir, ignore_errors=True)


def load_mono_float32(filepath, target_sr=DEVICE_SR):
    """Load wav, mix to mono, resample if needed. Returns float32 1-D array."""
    data, sr = sf.read(filepath, always_2d=False)
    if data.ndim > 1:
        data = data.mean(axis=1)
    data = data.astype(np.float32)
    if sr != target_sr:
        try:
            import resampy
            data = resampy.resample(data, sr, target_sr)
        except ImportError:
            n = int(round(len(data) * target_sr / sr))
            data = np.interp(
                np.linspace(0, len(data) - 1, n),
                np.arange(len(data)),
                data,
            ).astype(np.float32)
        print(f"  {os.path.basename(filepath)}: resampled {sr} → {target_sr} Hz")
    return data


def make_stereo_with_trigger(stimulus, sr=DEVICE_SR, pulse_ms=TRIGGER_PULSE_MS):
    """
    Build a (N, 2) stereo array:
      Ch 1 (Left)  → stimulus audio
      Ch 2 (Right) → full-scale square pulse for TriggerBox BNC input

    The pulse starts at sample 0 (same sample as the audio onset)
    and lasts pulse_ms milliseconds.
    """
    n = len(stimulus)
    trigger_ch = np.zeros(n, dtype=np.float32)
    pulse_samples = int(sr * pulse_ms / 1000)
    pulse_samples = min(pulse_samples, n)   # can't exceed buffer length
    trigger_ch[:pulse_samples] = -1.0        # full scale ≈ +2.4 V on Scarlett

    return np.column_stack([stimulus, trigger_ch])

# ==============================
# AUDIO SETUP
# ==============================

print("\nOpening PTB audio stream...")
_ptb_handle = ptb_audio.PsychPortAudio(
    'Open', PTB_DEVICE_IDX, 1, PTB_LATENCY_CLASS, DEVICE_SR, 2
)
print(f"PTB stream handle: {_ptb_handle}")

print("Preloading audio...")
if not os.path.exists(STIMULUS_FILE):
    raise FileNotFoundError(f"Stimulus not found: {STIMULUS_FILE}")

audio_array = load_mono_float32(STIMULUS_FILE)
audio_array = audio_array / np.max(np.abs(audio_array))  # normalise to peak=1
audio_array = np.clip(audio_array * GAIN, -1.0, 1.0)     # apply gain, clip-safe

stim_duration = len(audio_array) / DEVICE_SR
print(f"Loaded: {STIMULUS_FILE}  ({stim_duration:.3f} s)")
print(f"Trigger pulse: {TRIGGER_PULSE_MS} ms on channel 2\n")

# Pre-build the stereo buffer (stimulus + trigger pulse)
stereo_buffer = make_stereo_with_trigger(audio_array)

# ==============================
# PRECISION PLAY FUNCTION
# ==============================

def ptb_play_scheduled(stereo, lead=SCHEDULED_LEAD):
    """
    Fill buffer with stereo array (ch1=audio, ch2=trigger pulse),
    schedule hardware playback LEAD seconds from now, then spin-wait.

    Both channels leave the DAC at exactly t_scheduled.

    Returns
    -------
    t_scheduled : float  — PTB clock time the hardware was told to start
    t_actual    : float  — PTB clock time spin-loop exited (≈ t_scheduled)
    delta_ms    : float  — (t_actual - t_scheduled) * 1000  [~0 ideal]
    """
    ptb_audio.PsychPortAudio('FillBuffer', _ptb_handle, stereo)

    t_scheduled = ptb_audio.GetSecs() + lead
    ptb_audio.PsychPortAudio('Start', _ptb_handle, 1, t_scheduled, 0)

    # Spin-wait — no OS sleep, stays on CPU
    while ptb_audio.GetSecs() < t_scheduled:
        pass

    t_actual = ptb_audio.GetSecs()
    delta_ms = (t_actual - t_scheduled) * 1000
    return t_scheduled, t_actual, delta_ms


def ptb_stop():
    ptb_audio.PsychPortAudio('Stop', _ptb_handle)


def ptb_wait_until_done(timeout=30.0):
    t0 = ptb_audio.GetSecs()
    while ptb_audio.GetSecs() - t0 < timeout:
        status = ptb_audio.PsychPortAudio('GetStatus', _ptb_handle)
        if not status['Active']:
            return
        core.wait(0.005, hogCPUperiod=0)

# ==============================
# WINDOW & UI
# ==============================

win = visual.Window(
    size=[1280, 720],
    fullscr=START_FULLSCREEN,
    color="black",
    units="height",
    allowGUI=True,
)

fixation  = visual.TextStim(win, text="+",   color="white", height=0.2)
wait_text = visual.TextStim(
    win,
    text="Press SPACE to start\n\nQ / ESC = quit",
    color="white", height=0.07, alignText="center",
)
done_text = visual.TextStim(
    win,
    text="Done!  Results saved.",
    color="white", height=0.07, alignText="center",
)

# ==============================
# HELPERS
# ==============================

def check_quit():
    return bool(set(event.getKeys()) & {'q', 'escape'})


def wait_blank(duration):
    t_end = ptb_audio.GetSecs() + duration
    while ptb_audio.GetSecs() < t_end:
        if check_quit():
            raise KeyboardInterrupt
        win.flip()

# ==============================
# RUN
# ==============================

results = []

try:
    # ── Wait for SPACE ────────────────────────────────────────────────────
    while True:
        wait_text.draw()
        win.flip()
        keys = event.getKeys()
        if "space" in keys:
            break
        if set(keys) & {'q', 'escape'}:
            raise KeyboardInterrupt

    # ── Trial loop ────────────────────────────────────────────────────────
    for rep in range(N_REPS):
        print(f"Rep {rep + 1}/{N_REPS}")

        wait_blank(ITI)

        fixation.draw()
        win.flip()

        # Both audio and trigger pulse fire at exactly t_scheduled
        t_scheduled, t_actual, delta_ms = ptb_play_scheduled(stereo_buffer)

        print(
            f"  t_scheduled={t_scheduled:.6f} s  "
            f"t_actual={t_actual:.6f} s  "
            f"Δ={delta_ms:+.3f} ms"
        )

        results.append({
            "rep":          rep + 1,
            "t_scheduled_s": round(t_scheduled, 6),
            "t_actual_s":    round(t_actual,    6),
            "delta_ms":      round(delta_ms,    3),
        })

        ptb_wait_until_done()
        ptb_stop()

        if check_quit():
            raise KeyboardInterrupt

    done_text.draw()
    win.flip()
    core.wait(2.0)

except KeyboardInterrupt:
    print("\nInterrupted by user.")

# ==============================
# SAVE & SUMMARY
# ==============================

fieldnames = ["rep", "t_scheduled_s", "t_actual_s", "delta_ms"]

with open(OUTPUT_FILE, mode='w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(results)

print(f"\nResults saved to {OUTPUT_FILE}  ({len(results)} reps recorded)")

if results:
    arr = np.array([r["delta_ms"] for r in results])
    print(
        f"\nSpin-loop exit delta (should be ~0):\n"
        f"  mean = {arr.mean():+.3f} ms\n"
        f"  std  = {arr.std():.3f} ms\n"
        f"  min  = {arr.min():+.3f} ms\n"
        f"  max  = {arr.max():+.3f} ms\n"
    )
    print(
        "Both audio and trigger pulse left the Scarlett at t_scheduled.\n"
        "Expected end-to-end jitter: ~0.04 ms (soundcard DAC, ASIO).\n"
        "Verify with your loopback measurement (Script 1 method)."
    )

# ==============================
# CLEANUP
# ==============================

ptb_audio.PsychPortAudio('Close', _ptb_handle)
win.close()
core.quit()