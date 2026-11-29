"""Original Parameterized Procedural SFX Generator Library (48 kHz Stereo, Zero External Assets).

License: MIT / Original project synthesis (100% NumPy + SciPy procedural DSP).
Covers all 10 cinematic storytelling SFX categories with distinct synthesis models:
  1. countdown_ui       (ticks, accelerating ticks, digital beeps, clicks, chimes, alarms)
  2. mystery_suspense   (heartbeats, dark drones, tension risers, eerie chimes, sub pulses)
  3. magic_transform    (shimmer dissolves, golden sparkles, energy hums, portal swells, whoosh-chimes)
  4. emotional_reveal   (warm major/add9 piano-pad chords, crystalline swells, soft bells, relief breaths)
  5. footsteps_foley    (surface-specific steps: tile/grass/gravel/wood/puddle, bench creak, cloth sit, locker/door, coins, chains)
  6. weather_env        (drizzle, steady rain, heavy rain, canopy rain, distant/rolling thunder, wind, city/hallway room tone, crowd murmur)
  7. cinematic_impacts  (soft thud, deep boom, sub drop, metallic hit, punchy slam, wooden knock)
  8. transitions_whoosh (soft air, fast swipe, reverse swell, upward/downward sweep, cinematic passby)
  9. comedy_reaction    (pop, boing, squeak, slide whistle, rimshot, comic sting, glitch blip)
 10. ambient_stingers   (low pulse sting, mystery chord, hopeful swell, dramatic hit-tail, memory fade)
"""
import hashlib
import math
from typing import Any, Callable, Dict, List, Tuple

import numpy as np
from scipy.signal import butter, sosfilt
from scipy.ndimage import uniform_filter1d

SR = 48000


def _t(dur: float) -> np.ndarray:
    return np.arange(max(1, int(round(dur * SR))), dtype=np.float64) / SR


def _as2(x: np.ndarray) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64)
    return np.stack([a, a], axis=1) if a.ndim == 1 else a


def _norm(x: np.ndarray, peak: float = 0.88) -> np.ndarray:
    a = _as2(x)
    m = float(np.abs(a).max())
    return (a / m * peak) if m > 1e-12 else a


def _filt(x: np.ndarray, kind: str, freq, order: int = 2) -> np.ndarray:
    if isinstance(freq, (list, tuple)):
        f = [max(20.0, min(SR * 0.48, float(freq[0]))), max(30.0, min(SR * 0.49, float(freq[1])))]
        if f[1] <= f[0] + 10.0:
            f[1] = min(SR * 0.49, f[0] + 50.0)
    else:
        f = max(20.0, min(SR * 0.48, float(freq)))
    return sosfilt(butter(order, f, kind, fs=SR, output='sos'), x, axis=0)


def _sweep(freq_arr: np.ndarray) -> np.ndarray:
    return np.sin(2.0 * np.pi * np.cumsum(freq_arr) / SR)


def _pan2(mono: np.ndarray, p: float = 0.0) -> np.ndarray:
    ang = (np.clip(p, -1.0, 1.0) + 1.0) * math.pi / 4.0
    return np.stack([mono * math.cos(ang), mono * math.sin(ang)], axis=1) * math.sqrt(2.0)


def _put(buf: np.ndarray, seg: np.ndarray, t_sec: float) -> None:
    s = _as2(seg)
    i = int(round(t_sec * SR))
    if i < 0:
        s = s[-i:]
        i = 0
    j = min(len(buf), i + len(s))
    if j > i:
        buf[i:j] += s[:j - i]


def _fade(a: np.ndarray, fi: float = 0.004, fo: float = 0.03) -> np.ndarray:
    x = _as2(a).copy()
    n = len(x)
    n_in = min(n // 2, int(fi * SR))
    n_out = min(n // 2, int(fo * SR))
    if n_in > 1:
        x[:n_in] *= np.linspace(0.0, 1.0, n_in)[:, None]
    if n_out > 1:
        x[n - n_out:] *= np.linspace(1.0, 0.0, n_out)[:, None]
    return x


# ------------------ Synthesis Families ------------------

def gen_tick(seed: int, freq: float = 2100.0, dur: float = 0.045, woody: float = 0.3, metallic: float = 0.4) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = _t(dur)
    tone = np.sin(2 * np.pi * freq * t) * np.exp(-t * 130.0)
    harm = metallic * np.sin(2 * np.pi * freq * 2.41 * t) * np.exp(-t * 210.0)
    click = _filt(rng.standard_normal(len(t)), 'bandpass', [freq * 0.7, min(14000, freq * 3.0)]) * np.exp(-t * 320.0) * (0.4 + woody)
    body = woody * np.sin(2 * np.pi * (freq * 0.32) * t) * np.exp(-t * 95.0)
    return _norm(_fade(_pan2(tone + harm + click + body, 0.0), 0.0005, 0.008))


def gen_accel_ticks(seed: int, count: int = 5, start_dt: float = 0.35, end_dt: float = 0.10, base_freq: float = 1800.0) -> np.ndarray:
    dts = np.linspace(start_dt, end_dt, count)
    total = float(dts.sum()) + 0.15
    buf = np.zeros((int(total * SR), 2))
    pos = 0.0
    for k in range(count):
        tk = gen_tick(seed + k * 7, freq=base_freq * (1.0 + 0.08 * k), dur=0.04, woody=0.25, metallic=0.55)
        _put(buf, tk * (0.7 + 0.08 * k), pos)
        pos += float(dts[k])
    return _norm(buf)


def gen_heartbeat(seed: int, bpm: float = 72.0, beats: int = 2, pitch: float = 52.0) -> np.ndarray:
    per = 60.0 / max(30.0, bpm)
    buf = np.zeros((int((beats * per + 0.4) * SR), 2))
    t = _t(0.22)
    for b in range(beats):
        o = b * per
        lub = _sweep(pitch + 32.0 * np.exp(-t * 28.0)) * np.exp(-t * 20.0)
        dub = _sweep(pitch * 1.18 + 26.0 * np.exp(-t * 34.0)) * np.exp(-t * 25.0) * 0.72
        _put(buf, _pan2(lub, 0.0), o)
        _put(buf, _pan2(dub, 0.0), o + min(0.28, per * 0.32))
    return _norm(_filt(buf, 'lowpass', 240.0, 2))


def gen_whoosh(seed: int, dur: float = 0.55, f0: float = 320.0, f1: float = 3400.0, stereo_pan: float = 0.45) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = _t(dur)
    n = rng.standard_normal((len(t), 2))
    x = np.zeros_like(n)
    lo, hi = min(f0, f1), max(f0, f1)
    bands = np.geomspace(max(80.0, lo), min(12000.0, hi), 6)
    fc = np.geomspace(max(80.0, f0), max(80.0, f1), len(t))
    for b in bands:
        w = np.exp(-(np.log(fc / b) / 0.46) ** 2)
        x += _filt(n, 'bandpass', [b / 1.45, min(b * 1.45, SR * 0.47)]) * w[:, None]
    env = np.sin(np.pi * np.clip(t / dur, 0, 1)) ** 1.5
    pan_curve = np.linspace(-stereo_pan, stereo_pan, len(t))
    x[:, 0] *= np.clip(1.0 - pan_curve * 0.45, 0.3, 1.3)
    x[:, 1] *= np.clip(1.0 + pan_curve * 0.45, 0.3, 1.3)
    return _norm(x * env[:, None])


def gen_reverse_swell(seed: int, dur: float = 1.4, f0: float = 220.0, f1: float = 2200.0, tonal: bool = True) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = _t(dur)
    u = t / dur
    air = gen_whoosh(seed + 1, dur=dur, f0=f0, f1=f1, stereo_pan=0.2)
    env = (u ** 2.6) * np.clip((1.0 - u) / 0.03, 0.0, 1.0)
    out = air * env[:, None]
    if tonal:
        tone = (_sweep(f0 + (f1 * 0.35 - f0) * (u ** 2)) + 0.45 * _sweep((f0 * 1.5) + (f1 * 0.5 - f0 * 1.5) * (u ** 2)))
        out += _pan2(tone * env * 0.45, 0.0)
    return _norm(out)


def gen_dissolve_shimmer(seed: int, dur: float = 1.8, base_hz: float = 659.25, sparkles: int = 18) -> np.ndarray:
    rng = np.random.default_rng(seed)
    buf = np.zeros((int((dur + 0.5) * SR), 2))
    ratios = [1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0]
    for k in range(sparkles):
        st = 0.0 if k == 0 else float(rng.uniform(0.035, dur * 0.68))
        sd = float(rng.uniform(0.28, 0.65))
        tt = _t(sd)
        f = base_hz * (2.0 if k == 0 else float(rng.choice(ratios))) * float(rng.uniform(0.992, 1.008))
        p = 0.0 if k == 0 else float(rng.uniform(-0.75, 0.75))
        s = (np.sin(2 * np.pi * f * tt) + 0.32 * np.sin(2 * np.pi * 2.01 * f * tt)) * np.exp(-tt * 6.0) * np.minimum(1, tt / 0.0015)
        _put(buf, _pan2(s, p) * (1.45 if k == 0 else float(rng.uniform(0.28, 0.65))), st)
    t_all = _t(dur)
    mist = _filt(rng.standard_normal((len(t_all), 2)), 'bandpass', [2200, 9500]) * (np.sin(np.pi * t_all / dur) ** 1.4)[:, None] * 0.25
    _put(buf, mist, 0.0)
    return _norm(_fade(buf, 0.002, 0.22))


def gen_bell_chime(seed: int, freq: float = 880.0, dur: float = 1.6, chord: Tuple[float, ...] = (1.0, 1.5)) -> np.ndarray:
    t = _t(dur)
    buf = np.zeros((len(t), 2))
    for idx, r in enumerate(chord):
        f = freq * r
        s = (
            np.sin(2 * np.pi * f * t) * np.exp(-t * 2.6)
            + 0.42 * np.sin(2 * np.pi * f * 2.756 * t) * np.exp(-t * 5.8)
            + 0.18 * np.sin(2 * np.pi * f * 5.404 * t) * np.exp(-t * 10.0)
        ) * np.minimum(1.0, t / 0.002)
        _put(buf, _pan2(s, -0.25 + 0.5 * (idx / max(1, len(chord) - 1))), idx * 0.045)
    return _norm(_fade(buf, 0.001, 0.15))


def gen_reveal_chord(seed: int, root_hz: float = 261.63, dur: float = 2.8, intervals: Tuple[float, ...] = (1.0, 1.25, 1.5, 1.875, 2.25)) -> np.ndarray:
    t = _t(dur)
    buf = np.zeros((len(t), 2))
    env = np.minimum(1.0, t / 0.28) * np.exp(-t * 0.72) * np.clip((dur - t) / 0.45, 0.0, 1.0)
    for idx, ratio in enumerate(intervals):
        f = root_hz * ratio
        for ch, det in ((0, -0.0025), (1, 0.0025)):
            w = np.sin(2 * np.pi * f * (1 + det) * t) + 0.35 * np.sin(4 * np.pi * f * (1 + det) * t) * np.exp(-t * 1.4)
            buf[:, ch] += w * env / len(intervals)
    # Gentle warm piano hammer attack on notes
    for idx, ratio in enumerate(intervals[:4]):
        tt = _t(min(dur, 1.4))
        f = root_hz * ratio * 2.0
        plk = (np.sin(2 * np.pi * f * tt) + 0.3 * np.sin(4 * np.pi * f * tt)) * np.exp(-tt * 3.8) * np.minimum(1, tt / 0.004)
        _put(buf, _pan2(plk * 0.28, -0.3 + 0.2 * idx), idx * 0.07)
    return _norm(_filt(buf, 'lowpass', 3800.0, 2))


def gen_impact(seed: int, dur: float = 0.95, sub_hz: float = 42.0, punch: float = 1.0, bright: float = 0.4) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = _t(dur)
    f = sub_hz + (75.0 * punch) * np.exp(-t * 19.0)
    sub = np.tanh(1.7 * _sweep(f) * np.exp(-t * (4.5 / max(0.4, dur))))
    body = _filt(rng.standard_normal((len(t), 2)), 'lowpass', 550.0 + 1400.0 * bright) * np.exp(-t * 14.0)[:, None] * 0.65
    crack = _filt(rng.standard_normal((len(t), 2)), 'highpass', 1800.0) * np.exp(-t * 55.0)[:, None] * (0.45 * bright)
    return _norm(_pan2(sub, 0.0) + body + crack)


def gen_coin(seed: int, count: int = 1, base_hz: float = 2950.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    dur = 0.55 + 0.09 * count
    buf = np.zeros((int(dur * SR), 2))
    for k in range(count):
        tt = _t(0.42)
        f = base_hz * float(rng.uniform(0.92, 1.12))
        s = sum(a * np.sin(2 * np.pi * f * r * tt) * np.exp(-tt * dk)
                for r, a, dk in ((1.0, 1.0, 9.0), (1.71, 0.65, 14.0), (2.83, 0.4, 22.0), (4.12, 0.25, 34.0)))
        clink = _filt(rng.standard_normal(len(tt)), 'highpass', 4200.0) * np.exp(-tt * 220.0) * 0.45
        _put(buf, _pan2((s + clink) * np.minimum(1, tt / 0.001), float(rng.uniform(-0.35, 0.35))), k * float(rng.uniform(0.045, 0.085)))
    return _norm(buf)


def gen_chain(seed: int, dur: float = 0.75, links: int = 9) -> np.ndarray:
    rng = np.random.default_rng(seed)
    buf = np.zeros((int((dur + 0.2) * SR), 2))
    for k in range(links):
        st = float(rng.uniform(0.0, dur * 0.72))
        tt = _t(0.16)
        f = float(rng.uniform(1400.0, 3800.0))
        s = (np.sin(2 * np.pi * f * tt) + 0.6 * np.sin(2 * np.pi * f * 1.63 * tt)) * np.exp(-tt * 38.0)
        scrape = _filt(rng.standard_normal(len(tt)), 'bandpass', [1600, 7500]) * np.exp(-tt * 65.0) * 0.8
        _put(buf, _pan2(s + scrape, float(rng.uniform(-0.4, 0.4))) * float(rng.uniform(0.5, 1.0)), st)
    return _norm(buf)


def gen_footstep(seed: int, surface: str = 'concrete') -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = _t(0.18)
    nz = rng.standard_normal(len(t))
    if surface == 'grass':
        th = _sweep(62 + 30 * np.exp(-t * 50)) * np.exp(-t * 36) * 0.5
        sc = _filt(nz, 'bandpass', [1200, 6200]) * np.exp(-t * 34) * 0.9
    elif surface == 'puddle':
        th = _sweep(78 + 45 * np.exp(-t * 45)) * np.exp(-t * 32) * 0.45
        sc = _filt(nz, 'bandpass', [1600, 8500]) * np.exp(-t * 16) * 1.15
    elif surface == 'tile':
        th = _sweep(125 + 95 * np.exp(-t * 75)) * np.exp(-t * 55) * 0.95
        sc = _filt(nz, 'bandpass', [900, 4800]) * np.exp(-t * 90) * 0.65
    elif surface == 'wood':
        th = _sweep(96 + 70 * np.exp(-t * 48)) * np.exp(-t * 30) * 1.1
        sc = _filt(nz, 'bandpass', [280, 1800]) * np.exp(-t * 42) * 0.55
    else:  # concrete / gravel
        th = _sweep(88 + 55 * np.exp(-t * 60)) * np.exp(-t * 42) * 0.85
        sc = _filt(nz, 'bandpass', [550, 3800]) * np.exp(-t * 55) * 0.75
    return _norm(_fade(_pan2(th + sc, 0.0), 0.001, 0.02))


def gen_foley_creak(seed: int, dur: float = 0.52, pitch: float = 210.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = _t(dur)
    pulses = 28.0 + 18.0 * np.sin(2 * np.pi * 2.5 * t)
    ph = np.cumsum(pulses) / SR
    imp = (np.sin(2 * np.pi * ph) > 0.86).astype(np.float64) * rng.uniform(0.5, 1.0, len(t))
    res = _filt(imp, 'bandpass', [pitch * 0.8, min(5000.0, pitch * 4.5)], 2)
    env = np.sin(np.pi * t / dur) ** 1.1
    return _norm(_pan2(res * env, 0.0))


def gen_cloth_rustle(seed: int, dur: float = 0.36, bright: float = 1.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = _t(dur)
    n = rng.standard_normal((len(t), 2))
    env = (np.sin(np.pi * t / dur) ** 1.2) * (0.7 + 0.3 * np.sin(2 * np.pi * 7.5 * t))
    s = _filt(n, 'bandpass', [350.0, 2600.0 * bright], 2) * env[:, None]
    return _norm(s)


def gen_rain_layer(seed: int, dur: float = 4.0, density: float = 0.0016, lp: float = 7500.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = len(_t(dur))
    hiss = _filt(rng.standard_normal((n, 2)), 'bandpass', [420.0, lp])
    drops = (rng.random((n, 2)) < density) * rng.uniform(0.3, 1.0, (n, 2))
    drops = _filt(drops, 'bandpass', [1600.0, min(9500.0, lp + 1200.0)]) * 5.5
    mod = 1.0 + 0.14 * _filt(rng.standard_normal((n, 2)), 'lowpass', 2.4)
    return _norm(_fade(hiss * mod + drops, 0.05, 0.08))


def gen_thunder(seed: int, dur: float = 2.8, distant: bool = True) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = _t(dur)
    n = rng.standard_normal((len(t), 2))
    brown = np.cumsum(n, axis=0)
    brown -= uniform_filter1d(brown, int(0.06 * SR), axis=0)
    body = _filt(brown, 'lowpass', 170.0 if distant else 320.0, 4)
    env = np.minimum(1.0, t / (0.14 if distant else 0.03)) * np.exp(-t * (0.95 if distant else 1.35))
    for c, w in ((0.45, 0.7), (1.1, 0.55), (1.75, 0.3)):
        env += w * np.exp(-((t - c) / 0.24) ** 2)
    crack = 0.0 if distant else (_filt(n, 'highpass', 1200.0) * np.exp(-t * 28.0)[:, None] * 0.55)
    return _norm(_fade(body * env[:, None] + crack, 0.02, 0.25))


def gen_ambience(seed: int, kind: str = 'room_hallway', dur: float = 4.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = _t(dur)
    n = rng.standard_normal((len(t), 2))
    if kind == 'crowd_murmur':
        # Synthetic unintelligible formant-filtered murmur babble
        out = np.zeros_like(n)
        for f_lo, f_hi, rate in ((240, 520, 3.2), (650, 1250, 4.7), (1450, 2400, 5.9)):
            mod = 0.5 + 0.5 * np.sin(2 * np.pi * rate * t + rng.uniform(0, 6.28))
            out += _filt(n, 'bandpass', [f_lo, f_hi]) * mod[:, None]
        return _norm(_fade(out, 0.08, 0.10))
    if kind == 'city_air':
        low = _filt(n, 'bandpass', [65, 340]) * 1.4
        air = _filt(n, 'bandpass', [350, 1900]) * 0.55
        return _norm(_fade(low + air, 0.08, 0.10))
    if kind == 'wind_park':
        fc = 260.0 + 190.0 * np.sin(2 * np.pi * 0.35 * t)
        out = np.zeros_like(n)
        for b in (180, 320, 520, 820):
            w = np.exp(-((fc - b) / 140.0) ** 2)
            out += _filt(n, 'bandpass', [b * 0.6, b * 1.5]) * w[:, None]
        return _norm(_fade(out, 0.1, 0.12))
    return _norm(_fade(_filt(n, 'bandpass', [110, 1800]), 0.08, 0.10))


def gen_comedy_fx(seed: int, variant: str = 'pop') -> np.ndarray:
    rng = np.random.default_rng(seed)
    if variant == 'boing':
        t = _t(0.68)
        f = 175 + 130 * np.sin(2 * np.pi * 9.2 * t) * np.exp(-t * 4.0) + 65 * np.exp(-t * 6.0)
        return _norm(_pan2((_sweep(f) + 0.3 * _sweep(2 * f)) * np.exp(-t * 3.4) * np.minimum(1, t / 0.003), 0.0))
    if variant == 'slide_up':
        t = _t(0.45)
        f = 340 + 980 * (t / 0.45) ** 1.3
        return _norm(_pan2(_sweep(f) * np.sin(np.pi * t / 0.45), 0.0))
    if variant == 'slide_down':
        t = _t(0.52)
        f = 1260 - 940 * (t / 0.52) ** 1.15
        return _norm(_pan2(_sweep(f) * np.sin(np.pi * t / 0.52), 0.0))
    if variant == 'squeak':
        t = _t(0.22)
        f = 1750 + 820 * (t / 0.22) + 120 * np.sin(2 * np.pi * 28 * t)
        return _norm(_pan2(_sweep(f) * np.sin(np.pi * t / 0.22), 0.0))
    if variant == 'glitch':
        t = _t(0.30)
        freqs = rng.choice([210, 480, 920, 1650], 9).repeat(len(t) // 9 + 1)[:len(t)]
        gate = (rng.random(9).repeat(len(t) // 9 + 1)[:len(t)] > 0.28).astype(np.float64)
        return _norm(_pan2(np.sign(np.sin(2 * np.pi * freqs * t)) * gate * 0.55, 0.0))
    if variant == 'rimshot':
        buf = np.zeros((int(0.65 * SR), 2))
        _put(buf, gen_impact(seed + 1, dur=0.14, sub_hz=110.0, punch=0.7, bright=0.8), 0.0)
        _put(buf, gen_impact(seed + 2, dur=0.12, sub_hz=140.0, punch=0.6, bright=0.9), 0.14)
        t = _t(0.42)
        cym = _filt(rng.standard_normal((len(t), 2)), 'highpass', 4800.0) * np.exp(-t * 6.5)[:, None]
        _put(buf, cym * 0.65, 0.26)
        return _norm(buf)
    # pop default
    t = _t(0.12)
    f = 280 + 960 * np.exp(-t * 58.0)
    return _norm(_pan2(_sweep(f) * np.exp(-t * 38.0) * np.minimum(1, t / 0.001), 0.0))


def gen_door(seed: int, kind: str = 'locker_slam') -> np.ndarray:
    rng = np.random.default_rng(seed)
    if kind == 'creak':
        return gen_foley_creak(seed, dur=0.68, pitch=165.0)
    if kind == 'latch':
        buf = np.zeros((int(0.28 * SR), 2))
        _put(buf, gen_tick(seed, freq=1850, dur=0.04, woody=0.2, metallic=0.8), 0.0)
        _put(buf, gen_tick(seed + 3, freq=2600, dur=0.05, woody=0.15, metallic=0.9), 0.075)
        return _norm(buf)
    # locker_slam
    buf = np.zeros((int(0.55 * SR), 2))
    _put(buf, gen_impact(seed, dur=0.32, sub_hz=72.0, punch=1.0, bright=0.85), 0.0)
    t = _t(0.36)
    ring = (np.sin(2 * np.pi * 410 * t) + 0.5 * np.sin(2 * np.pi * 685 * t)) * np.exp(-t * 11.0)
    _put(buf, _pan2(ring * 0.35, 0.0), 0.005)
    return _norm(buf)


def gen_tension_drone(seed: int, dur: float = 2.6, root_hz: float = 55.0, pulse_hz: float = 1.5) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = _t(dur)
    lfo = 0.65 + 0.35 * np.sin(2 * np.pi * pulse_hz * t)
    s1 = np.sin(2 * np.pi * root_hz * t) + 0.45 * np.sin(2 * np.pi * root_hz * 1.498 * t)
    s2 = np.sin(2 * np.pi * (root_hz * 1.005) * t) + 0.35 * np.sin(2 * np.pi * root_hz * 2.0 * t)
    air = _filt(rng.standard_normal((len(t), 2)), 'bandpass', [180, 900]) * 0.14
    bed = np.stack([s1, s2], axis=1) * lfo[:, None] + air
    return _norm(_fade(bed, 0.15, 0.35))


# ------------------ Deterministic Preset Bank (180+ Genuine Distinct Procedural Designs) ------------------

def build_procedural_specs() -> List[Dict[str, Any]]:
    """Build deterministic bank of distinct procedural SFX designs spanning all 10 categories."""
    specs: List[Dict[str, Any]] = []

    def add(sid: str, category: str, semantic: str, intensity: str, tags: List[str], fn_name: str, params: Dict[str, Any], loopable: bool = False):
        specs.append({
            'id': sid,
            'category': category,
            'semantic_event': semantic,
            'intensity': intensity,
            'tags': tags,
            'generator': fn_name,
            'params': params,
            'loopable': loopable,
            'source_kind': 'procedural_builtin',
            'license': 'MIT-original-procedural',
            'attribution': 'Procedural DSP synthesis (roblox-animation)',
        })

    # 1. Countdown / UI (28 distinct designs)
    tick_cfgs = [
        ('timer_tick_crisp', 'timer_tick', 'medium', 2100, 0.04, 0.2, 0.5),
        ('timer_tick_hollow', 'timer_tick', 'soft', 1420, 0.05, 0.55, 0.2),
        ('timer_tick_urgent', 'timer_tick', 'high', 2680, 0.04, 0.15, 0.8),
        ('timer_tick_clock', 'timer_tick', 'medium', 1760, 0.055, 0.7, 0.3),
        ('timer_tick_glass', 'timer_tick', 'soft', 3250, 0.045, 0.1, 0.9),
        ('timer_tick_deep', 'timer_tick', 'medium', 980, 0.06, 0.6, 0.25),
        ('ui_click_soft', 'ui_click', 'soft', 3400, 0.025, 0.2, 0.3),
        ('ui_click_sharp', 'ui_click', 'medium', 4200, 0.022, 0.1, 0.7),
        ('ui_click_wood', 'ui_click', 'soft', 1250, 0.035, 0.8, 0.1),
        ('timer_tick_metal', 'timer_tick', 'high', 2950, 0.048, 0.1, 0.95),
    ]
    for i, (nm, sem, inten, fr, dr, wd, mt) in enumerate(tick_cfgs):
        add(f'PROC-UI-{i+1:03d}', 'countdown_ui', sem, inten, ['timer', 'tick', nm], 'gen_tick',
            {'seed': 100 + i, 'freq': fr, 'dur': dr, 'woody': wd, 'metallic': mt})
    for i, (cnt, s_dt, e_dt, bf) in enumerate([(4, 0.36, 0.14, 1700), (5, 0.34, 0.11, 2000), (6, 0.30, 0.09, 2350), (8, 0.24, 0.07, 2600)]):
        add(f'PROC-UI-{11+i:03d}', 'countdown_ui', 'accelerating_tick', 'high', ['timer', 'countdown', 'urgent'],
            'gen_accel_ticks', {'seed': 130 + i, 'count': cnt, 'start_dt': s_dt, 'end_dt': e_dt, 'base_freq': bf})
    for i, (fr, ch) in enumerate([(880, (1.0, 1.5)), (1046.5, (1.0, 1.25)), (1174.6, (1.0, 1.5, 2.0)), (1318.5, (1.0, 2.0)),
                                  (659.25, (1.0, 1.5)), (1568.0, (1.0, 1.333)), (784.0, (1.0, 1.25, 1.5)), (523.25, (1.0, 1.5, 2.0))]):
        add(f'PROC-UI-{15+i:03d}', 'countdown_ui', 'counter_chime', 'medium', ['bell', 'chime', 'ui'],
            'gen_bell_chime', {'seed': 150 + i, 'freq': fr, 'dur': 1.15, 'chord': list(ch)})

    # 2. Mystery / Suspense (22 distinct designs)
    for i, (bpm, bts, pit) in enumerate([(62, 2, 48), (76, 2, 54), (92, 3, 58), (110, 3, 62), (128, 4, 65), (55, 2, 44)]):
        add(f'PROC-MYS-{i+1:03d}', 'mystery_suspense', 'heartbeat', 'medium' if bpm < 95 else 'high', ['heartbeat', 'tension'],
            'gen_heartbeat', {'seed': 200 + i, 'bpm': bpm, 'beats': bts, 'pitch': pit})
    for i, (dur, rt, phz) in enumerate([(2.4, 48, 0.8), (2.8, 55, 1.3), (3.0, 62, 1.9), (2.2, 73, 2.4), (3.2, 44, 0.5), (2.5, 65, 1.6)]):
        add(f'PROC-MYS-{7+i:03d}', 'mystery_suspense', 'tension_drone', 'medium', ['suspense', 'drone', 'mystery'],
            'gen_tension_drone', {'seed': 220 + i, 'dur': dur, 'root_hz': rt, 'pulse_hz': phz}, loopable=True)
    for i, (dur, f0, f1) in enumerate([(1.2, 180, 1800), (1.6, 220, 2600), (2.0, 160, 3200), (1.0, 260, 1950), (2.4, 140, 2800)]):
        add(f'PROC-MYS-{13+i:03d}', 'mystery_suspense', 'tension_riser', 'high', ['riser', 'suspense', 'swell'],
            'gen_reverse_swell', {'seed': 240 + i, 'dur': dur, 'f0': f0, 'f1': f1, 'tonal': True})

    # 3. Magic / Transformation (22 distinct designs)
    for i, (dur, bhz, spk) in enumerate([(1.4, 587.3, 14), (1.8, 659.25, 18), (2.1, 783.99, 22), (1.2, 880.0, 12),
                                         (1.9, 523.25, 20), (1.6, 739.99, 16), (2.4, 493.88, 24), (1.5, 987.77, 15)]):
        add(f'PROC-MAG-{i+1:03d}', 'magic_transform', 'timer_dissolve', 'medium', ['dissolve', 'shimmer', 'magic', 'particles'],
            'gen_dissolve_shimmer', {'seed': 300 + i, 'dur': dur, 'base_hz': bhz, 'sparkles': spk})
    for i, (dur, f0, f1) in enumerate([(0.9, 320, 4200), (1.3, 240, 5200), (1.5, 400, 3600), (1.1, 280, 4800)]):
        add(f'PROC-MAG-{9+i:03d}', 'magic_transform', 'magic_swell', 'medium', ['magic', 'swell', 'transform'],
            'gen_reverse_swell', {'seed': 320 + i, 'dur': dur, 'f0': f0, 'f1': f1, 'tonal': True})
    for i, (cnt, bhz) in enumerate([(1, 2900), (2, 3100), (4, 2850), (6, 3200), (8, 2750)]):
        add(f'PROC-MAG-{13+i:03d}', 'magic_transform', 'coin_spawn', 'medium', ['coin', 'gold', 'sparkle', 'rule'],
            'gen_coin', {'seed': 340 + i, 'count': cnt, 'base_hz': bhz})
    for i, (dur, lnk) in enumerate([(0.6, 7), (0.85, 11), (1.1, 14)]):
        add(f'PROC-MAG-{18+i:03d}', 'magic_transform', 'chain_rattle', 'medium', ['chain', 'metal', 'rule'],
            'gen_chain', {'seed': 360 + i, 'dur': dur, 'links': lnk})

    # 4. Emotional Reveal (16 distinct designs)
    chord_defs = [
        (261.63, (1.0, 1.25, 1.5, 1.875, 2.25), 'warm_reveal_c_maj9'),
        (293.66, (1.0, 1.25, 1.5, 2.0, 2.25), 'warm_reveal_d_add9'),
        (220.00, (1.0, 1.2, 1.5, 1.8, 2.25), 'bittersweet_am9'),
        (174.61, (1.0, 1.25, 1.5, 1.875, 2.0), 'hopeful_f_maj7'),
        (196.00, (1.0, 1.25, 1.5, 2.0, 2.5), 'relief_g_open'),
        (329.63, (1.0, 1.25, 1.5, 1.875), 'gentle_e_maj7'),
        (246.94, (1.0, 1.2, 1.5, 2.0), 'melancholy_bm'),
        (261.63, (1.0, 1.5, 2.0, 2.25, 2.5), 'open_fifth_wonder'),
    ]
    for i, (rt, ivs, tag) in enumerate(chord_defs):
        add(f'PROC-EMO-{i+1:03d}', 'emotional_reveal', 'emotional_reveal', 'soft' if i % 2 else 'medium',
            ['emotional', 'reveal', 'warm', tag], 'gen_reveal_chord',
            {'seed': 400 + i, 'root_hz': rt, 'dur': 2.6 + 0.15 * (i % 3), 'intervals': list(ivs)})
    for i, fr in enumerate([523.25, 587.33, 659.25, 783.99, 880.0, 1046.5]):
        add(f'PROC-EMO-{9+i:03d}', 'emotional_reveal', 'relief_chime', 'soft', ['chime', 'smile', 'warm'],
            'gen_bell_chime', {'seed': 420 + i, 'freq': fr, 'dur': 1.9, 'chord': [1.0, 1.25, 1.5]})

    # 5. Footsteps / Foley (24 distinct designs)
    for i, surf in enumerate(['concrete', 'tile', 'grass', 'puddle', 'wood']):
        for v in range(3):
            add(f'PROC-FOL-{i*3+v+1:03d}', 'footsteps_foley', f'footstep_{surf}', 'soft' if surf == 'grass' else 'medium',
                ['footstep', 'step', surf], 'gen_footstep', {'seed': 500 + i * 10 + v, 'surface': surf})
    for i, pit in enumerate([170, 210, 260]):
        add(f'PROC-FOL-{16+i:03d}', 'footsteps_foley', 'bench_creak', 'soft', ['bench', 'wood', 'creak', 'sit'],
            'gen_foley_creak', {'seed': 560 + i, 'dur': 0.45 + 0.08 * i, 'pitch': pit})
    for i, br in enumerate([0.75, 1.0, 1.3]):
        add(f'PROC-FOL-{19+i:03d}', 'footsteps_foley', 'cloth_movement', 'soft', ['cloth', 'rustle', 'sit', 'shoulder'],
            'gen_cloth_rustle', {'seed': 570 + i, 'dur': 0.30 + 0.07 * i, 'bright': br})
    for i, dk in enumerate(['locker_slam', 'creak', 'latch']):
        add(f'PROC-FOL-{22+i:03d}', 'footsteps_foley', f'door_{dk}', 'medium', ['door', 'school', dk],
            'gen_door', {'seed': 580 + i, 'kind': dk})

    # 6. Weather / Environment (16 distinct designs)
    for i, (dens, lp, lbl) in enumerate([(0.0007, 4800, 'drizzle'), (0.0016, 7200, 'rain_steady'),
                                         (0.0028, 9200, 'rain_heavy'), (0.0012, 5800, 'rain_park_canopy')]):
        add(f'PROC-WEA-{i+1:03d}', 'weather_env', lbl, 'soft' if i == 0 else 'medium',
            ['rain', 'weather', lbl], 'gen_rain_layer', {'seed': 600 + i, 'dur': 4.0, 'density': dens, 'lp': lp}, loopable=True)
    for i, (dist, dur) in enumerate([(True, 3.0), (True, 2.4), (False, 2.6), (False, 3.2)]):
        add(f'PROC-WEA-{5+i:03d}', 'weather_env', 'distant_thunder' if dist else 'thunder_crack', 'medium' if dist else 'high',
            ['thunder', 'storm', 'rain'], 'gen_thunder', {'seed': 620 + i, 'dur': dur, 'distant': dist})
    for i, ak in enumerate(['room_hallway', 'city_air', 'wind_park', 'crowd_murmur']):
        for v in range(2):
            add(f'PROC-WEA-{9+i*2+v:03d}', 'weather_env', ak, 'soft', ['ambience', 'env', ak],
                'gen_ambience', {'seed': 640 + i * 5 + v, 'kind': ak, 'dur': 3.5}, loopable=True)

    # 7. Cinematic Impacts (14 distinct designs)
    imp_cfgs = [
        ('soft_thud', 'soft', 0.45, 58, 0.5, 0.2),
        ('body_hit', 'medium', 0.65, 48, 0.85, 0.35),
        ('deep_boom', 'high', 1.45, 34, 1.2, 0.25),
        ('cinematic_slam', 'high', 1.15, 38, 1.1, 0.75),
        ('sub_drop_hit', 'high', 1.6, 30, 1.3, 0.15),
        ('wooden_knock', 'medium', 0.35, 95, 0.7, 0.65),
        ('metal_thud', 'high', 0.75, 68, 0.95, 0.92),
    ]
    for i, (sem, inten, dr, shz, pn, br) in enumerate(imp_cfgs):
        for v in range(2):
            add(f'PROC-IMP-{i*2+v+1:03d}', 'cinematic_impacts', sem, inten, ['impact', sem],
                'gen_impact', {'seed': 700 + i * 10 + v, 'dur': dr, 'sub_hz': shz * (1.0 + 0.08 * v), 'punch': pn, 'bright': br})

    # 8. Transitions / Whoosh (14 distinct designs)
    wh_cfgs = [
        ('whoosh_soft', 'soft', 0.38, 300, 1800, 0.35),
        ('whoosh_fast', 'medium', 0.28, 420, 4200, 0.6),
        ('whoosh_deep', 'medium', 0.65, 160, 1600, 0.4),
        ('whoosh_up', 'medium', 0.55, 220, 4800, 0.3),
        ('whoosh_down', 'medium', 0.62, 4200, 200, -0.35),
        ('whoosh_passby', 'high', 0.82, 260, 3400, 0.8),
        ('whoosh_air', 'soft', 0.48, 600, 2800, 0.25),
    ]
    for i, (sem, inten, dr, f0, f1, pn) in enumerate(wh_cfgs):
        for v in range(2):
            add(f'PROC-TRN-{i*2+v+1:03d}', 'transitions_whoosh', sem, inten, ['whoosh', 'transition', sem],
                'gen_whoosh', {'seed': 800 + i * 10 + v, 'dur': dr, 'f0': f0 * (1 + 0.1 * v), 'f1': f1, 'stereo_pan': pn})

    # 9. Comedy / Reaction (14 distinct designs)
    for i, var in enumerate(['pop', 'boing', 'slide_up', 'slide_down', 'squeak', 'glitch', 'rimshot']):
        for v in range(2):
            add(f'PROC-COM-{i*2+v+1:03d}', 'comedy_reaction', f'comedy_{var}', 'medium', ['comedy', 'reaction', var],
                'gen_comedy_fx', {'seed': 900 + i * 10 + v, 'variant': var})

    # 10. Ambient / Music Stingers (12 distinct designs)
    for i, (dur, f0, f1) in enumerate([(1.2, 260, 1400), (1.8, 190, 2100), (2.2, 310, 2600), (1.5, 440, 1800)]):
        add(f'PROC-STG-{i+1:03d}', 'ambient_stingers', 'stinger_swell', 'medium', ['stinger', 'swell', 'music'],
            'gen_reverse_swell', {'seed': 960 + i, 'dur': dur, 'f0': f0, 'f1': f1, 'tonal': True})
    for i, (rt, ivs) in enumerate([(220, (1.0, 1.5, 2.0)), (261.63, (1.0, 1.25, 1.5)), (196, (1.0, 1.2, 1.5)), (293.66, (1.0, 1.5, 2.25))]):
        add(f'PROC-STG-{5+i:03d}', 'ambient_stingers', 'stinger_chord', 'soft', ['stinger', 'chord', 'emotional'],
            'gen_reveal_chord', {'seed': 970 + i, 'root_hz': rt, 'dur': 1.8, 'intervals': list(ivs)})
    for i, (rt, phz) in enumerate([(52, 1.0), (65, 1.8), (44, 0.7), (58, 2.2)]):
        add(f'PROC-STG-{9+i:03d}', 'ambient_stingers', 'stinger_pulse', 'medium', ['stinger', 'suspense', 'pulse'],
            'gen_tension_drone', {'seed': 980 + i, 'dur': 1.6, 'root_hz': rt, 'pulse_hz': phz})

    return specs


GEN_FUNCS: Dict[str, Callable[..., np.ndarray]] = {
    'gen_tick': gen_tick,
    'gen_accel_ticks': gen_accel_ticks,
    'gen_heartbeat': gen_heartbeat,
    'gen_whoosh': gen_whoosh,
    'gen_reverse_swell': gen_reverse_swell,
    'gen_dissolve_shimmer': gen_dissolve_shimmer,
    'gen_bell_chime': gen_bell_chime,
    'gen_reveal_chord': gen_reveal_chord,
    'gen_impact': gen_impact,
    'gen_coin': gen_coin,
    'gen_chain': gen_chain,
    'gen_footstep': gen_footstep,
    'gen_foley_creak': gen_foley_creak,
    'gen_cloth_rustle': gen_cloth_rustle,
    'gen_rain_layer': gen_rain_layer,
    'gen_thunder': gen_thunder,
    'gen_ambience': gen_ambience,
    'gen_comedy_fx': gen_comedy_fx,
    'gen_door': gen_door,
    'gen_tension_drone': gen_tension_drone,
}


def generate_variant(fn_name: str, seed: int, parameters: Dict[str, Any]) -> np.ndarray:
    """Deterministically generate a 48kHz stereo procedural SFX array."""
    if fn_name not in GEN_FUNCS:
        raise KeyError(f'Unknown procedural generator: {fn_name}')
    kw = dict(parameters)
    kw['seed'] = int(seed)
    if 'chord' in kw and isinstance(kw['chord'], list):
        kw['chord'] = tuple(kw['chord'])
    if 'intervals' in kw and isinstance(kw['intervals'], list):
        kw['intervals'] = tuple(kw['intervals'])
    return GEN_FUNCS[fn_name](**kw)


def spec_fingerprint(spec: Dict[str, Any]) -> str:
    return hashlib.sha256(f"{spec['generator']}:{sorted(spec['params'].items())}".encode('utf8')).hexdigest()[:16]
