"""Noise for ASR v5 (PROPOSALS 22:30, gate G9): one generator for train-time augmentation and the noisy validation bench.

Noise only from what we have (no MUSAN): babble = 3-6 other TRAIN utterances, colored noise (white/pink/brown), mains hum,
plus reverb from synthetic exponential-decay impulse responses. TRAIN recordings outside the 200 validation ids are split by
recording folder into two disjoint pools: EVAL (sha1(folder) % 5 == 0, bench only) and TRAIN (the rest, augmentation only).
Validation audio is never a noise source.

Bench (copies, the original data is untouched): <out>/snr{20,10,5}/train/{train.jsonl, audio/...} for the 762 validation audio
(current + history), each file one noise type and one reverb draw, fixed per file, only the level changes; then
    python scripts/infer/asr_cache.py --split train --ids configs/splits/validation_ids.json --root <out>/snr10 ...
On molab this file is copied to scripts/train/noise_bench.py (train_gipformer imports it):
    python scripts/train/noise_bench.py --out $W/bench          # build
    python scripts/train/noise_bench.py --selftest              # asserts, synthetic audio
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import wave
from pathlib import Path

import numpy as np

SR = 16000
KINDS = ("babble", "colored", "hum")


def read(path) -> np.ndarray:
    with wave.open(str(path), "rb") as w:
        assert w.getsampwidth() == 2 and w.getframerate() == SR, path
        x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).reshape(-1, w.getnchannels()).mean(axis=1)
    return (x / 32768).astype(np.float32)


def write(path, x: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(SR)
        w.writeframes((np.clip(x, -1, 32767 / 32768) * 32768).astype(np.int16).tobytes())


def pools(train_dir: Path, val_ids_file: Path) -> tuple[list[Path], list[Path]]:
    """(TRAIN pool, EVAL pool) of TRAIN wav files, disjoint by recording folder, validation folders excluded."""
    val = set(json.loads(Path(val_ids_file).read_text()))
    tr, ev = [], []
    for d in sorted(p for p in (Path(train_dir) / "audio").iterdir() if p.is_dir() and p.name not in val):
        (ev if int(hashlib.sha1(d.name.encode()).hexdigest(), 16) % 5 == 0 else tr).extend(sorted(d.glob("*.wav")))
    assert tr and ev and not {p.parent for p in tr} & {p.parent for p in ev}
    return tr, ev


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64)))) + 1e-9


def colored(n: int, rng: np.random.Generator, beta: float) -> np.ndarray:
    """Noise with power ~ 1/f^beta (0 white, 1 pink, 2 brown)."""
    f = np.fft.rfftfreq(n, 1 / SR)
    spec = (rng.standard_normal(len(f)) + 1j * rng.standard_normal(len(f))) / np.maximum(f, 20.0) ** (beta / 2)
    return np.fft.irfft(spec, n)


def noise(kind: str, n: int, rng: np.random.Generator, files: list[Path], load=read) -> np.ndarray:
    """Unit-RMS noise of length n."""
    if kind == "babble":
        out = np.zeros(n)
        for p in rng.choice(len(files), size=int(rng.integers(3, 7)), replace=False):
            u = load(files[p]).astype(np.float64)
            u = np.tile(u, -(-n // len(u)) + 1)  # loop short utterances to cover the clip
            k = int(rng.integers(0, len(u) - n + 1))
            out += u[k:k + n] / rms(u) * rng.uniform(0.5, 1.0)
    elif kind == "colored":
        out = colored(n, rng, float(rng.choice([0.0, 1.0, 2.0])))
    else:  # mains hum 50/60 Hz with harmonics over a faint pink floor
        t, f0 = np.arange(n) / SR, rng.choice([50.0, 60.0])
        out = sum(rng.uniform(0.2, 1.0) / h * np.sin(2 * np.pi * f0 * h * t + rng.uniform(0, 2 * np.pi)) for h in range(1, 8))
        floor = colored(n, rng, 1.0)
        out = out / rms(out) + 0.3 * floor / rms(floor)
    return out / rms(out)


def reverb(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Convolve with a synthetic exponential-decay impulse response (RT60 0.2-0.8 s), RMS kept."""
    rt60 = rng.uniform(0.2, 0.8)
    t = np.arange(int(rt60 * SR)) / SR
    ir = rng.standard_normal(len(t)) * np.exp(-6.9 * t / rt60) * 0.3
    ir[0] = 1.0
    m = 1 << int(len(x) + len(ir) - 1).bit_length()
    y = np.fft.irfft(np.fft.rfft(x, m) * np.fft.rfft(ir, m), m)[:len(x)]
    return y * (rms(x) / rms(y))


def mix(x: np.ndarray, unit_noise: np.ndarray, snr_db: float) -> np.ndarray:
    """x + noise at exactly snr_db (power over the whole clip); scaled down together if it would clip."""
    y = x + unit_noise * rms(x) / 10 ** (snr_db / 20)
    peak = np.abs(y).max()
    return (y / peak * 0.99 if peak > 0.99 else y).astype(np.float32)


def augment(x: np.ndarray, rng: np.random.Generator, files: list[Path], p: float = 0.6, snr=(3.0, 25.0), p_reverb: float = 0.2,
            load=read) -> np.ndarray:
    """Train-time: reverb with p_reverb, then one of the three noise types with p at SNR uniform in snr."""
    if rng.random() < p_reverb:
        x = reverb(x, rng)
    if rng.random() < p:
        x = mix(x, noise(KINDS[int(rng.integers(3))], len(x), rng, files, load), rng.uniform(*snr))
    return x.astype(np.float32)


def build(root: Path, ids_file: Path, out: Path, snrs: list[int]) -> None:
    tr = root / "train"
    items = [json.loads(line) for line in (tr / "train.jsonl").open(encoding="utf-8") if line.strip()]
    keep = set(json.loads(ids_file.read_text()))
    audios = list(dict.fromkeys(a for it in items if it["id"] in keep
                                for a in [it["audio"], *(t["audio"] for t in it["history"] if t.get("role") == "user" and "audio" in t)]))
    _, ev = pools(tr, ids_file)
    kinds = {k: 0 for k in KINDS}
    for i, a in enumerate(audios):
        rng = np.random.default_rng(int(hashlib.sha1(f"bench:{a}".encode()).hexdigest()[:12], 16))
        x = read(tr / a).astype(np.float64)
        kind = KINDS[int(rng.integers(3))]
        kinds[kind] += 1
        if rng.random() < 0.2:
            x = reverb(x, rng)
        u = noise(kind, len(x), rng, ev)
        for s in snrs:
            write(out / f"snr{s}" / "train" / a, mix(x, u, s))
        if (i + 1) % 200 == 0:
            print(f"bench {i + 1}/{len(audios)}", flush=True)
    for s in snrs:
        shutil.copy(tr / "train.jsonl", out / f"snr{s}" / "train" / "train.jsonl")
    print(json.dumps({"audio": len(audios), "eval_noise_files": len(ev), "kinds": kinds, "snrs": snrs}))


def selftest() -> None:
    rng = np.random.default_rng(0)
    t = np.arange(3 * SR) / SR
    speech = (0.01 * np.sin(2 * np.pi * 220 * t) * (np.sin(2 * np.pi * 3 * t) > 0)).astype(np.float32)  # quiet gated tone: no clip guard
    fake = [Path(f"u{k}") for k in range(8)]
    load = lambda p: rng.standard_normal(int(SR * (1 + int(p.name[1:]) % 3))).astype(np.float32) * 0.1  # noqa: E731
    for kind in KINDS:
        for snr in (25.0, 10.0, 3.0, -5.0):
            x = (reverb(speech.astype(np.float64), rng) if snr < 0 else speech).astype(np.float32)
            u = noise(kind, len(x), rng, fake, load)
            assert len(u) == len(x) and abs(rms(u) - 1) < 1e-3
            y = mix(x, u, snr).astype(np.float64)
            got = 10 * np.log10(np.sum(np.square(x, dtype=np.float64)) / np.sum(np.square(y - x)))
            assert abs(got - snr) < 0.5, (kind, snr, got)
    loud = mix(speech * 80, noise("colored", len(speech), rng, fake, load), 3.0)
    assert np.abs(loud).max() <= 0.99 + 1e-6
    y = augment(speech, np.random.default_rng(1), fake, p=1.0, snr=(10.0, 10.0), p_reverb=1.0, load=load)
    assert y.shape == speech.shape and y.dtype == np.float32 and np.isfinite(y).all()
    assert (augment(speech, np.random.default_rng(1), fake, p=0.0, p_reverb=0.0) == speech).all()
    print("noise_bench selftest OK")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("data/train+public_test"))
    ap.add_argument("--ids", type=Path, default=Path("configs/splits/validation_ids.json"))
    ap.add_argument("--out", type=Path)
    ap.add_argument("--snrs", type=int, nargs="+", default=[20, 10, 5])
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        selftest()
    else:
        assert a.out and a.out.resolve() != a.root.resolve(), "--out must be a separate directory"
        build(a.root, a.ids, a.out, a.snrs)
