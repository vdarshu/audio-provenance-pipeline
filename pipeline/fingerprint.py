"""
Audio fingerprinting.

Two representations are produced for every file:

1. A compact 72-d embedding (MFCC / chroma / spectral contrast statistics).
   Cheap to compare and good for "these sound alike" candidate retrieval with
   pgvector, but on its own it cannot prove that one file is a copy of another -
   two songs in the same genre can sit close together.

2. Landmark hashes, the classic peak-pair approach from Wang (2003), the
   paper behind Shazam. Spectrogram peaks survive re-encoding, resampling, gain
   changes and moderate noise, and because each hash carries a time offset,
   a copy produces many hits that line up at the same offset difference. That
   alignment is what we use as evidence of copying, and it also works when the
   incoming clip is only a trimmed piece of the original.
"""
import numpy as np
import librosa
from scipy.ndimage import maximum_filter

from pipeline import config

EMBEDDING_DIM = 72


def load_audio(path, max_seconds=config.FP_MAX_SECONDS):
    """Decode to mono float32 at the fingerprint sample rate."""
    y, _ = librosa.load(path, sr=config.FP_SAMPLE_RATE, mono=True, duration=max_seconds)
    return y


def _l2(v):
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def embedding(y, sr=config.FP_SAMPLE_RATE):
    """
    Summary statistics of three feature families. Each block is L2-normalised on
    its own before concatenation, otherwise the MFCCs (large values) would drown
    out chroma and contrast in the cosine distance.
    """
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20, n_fft=config.FP_N_FFT,
                                hop_length=config.FP_HOP)[1:]   # drop c0 = loudness
    chroma = librosa.feature.chroma_stft(y=y, sr=sr, n_fft=config.FP_N_FFT,
                                         hop_length=config.FP_HOP)
    # 4 octave bands from 200 Hz stay under the 5.5 kHz Nyquist limit at 11 kHz
    contrast = librosa.feature.spectral_contrast(y=y, sr=sr, n_fft=config.FP_N_FFT,
                                                 hop_length=config.FP_HOP,
                                                 fmin=200.0, n_bands=4)
    blocks = []
    for feat in (mfcc, chroma, contrast):
        blocks.append(_l2(np.concatenate([feat.mean(axis=1), feat.std(axis=1)])))
    vec = _l2(np.concatenate(blocks)).astype(np.float32)
    assert vec.shape[0] == EMBEDDING_DIM
    return vec


def find_peaks(y):
    """
    Return spectrogram peaks as (frame, freq_bin) pairs sorted by time.

    A point counts as a peak if it is the maximum in its neighbourhood and is
    reasonably loud. Density is capped per second so a dense rock track doesn't
    produce 10x more hashes than a speech file.
    """
    spec = np.abs(librosa.stft(y, n_fft=config.FP_N_FFT, hop_length=config.FP_HOP))
    if spec.size == 0:
        return np.empty((0, 2), dtype=np.int32)
    log_spec = librosa.amplitude_to_db(spec, ref=np.max)

    local_max = maximum_filter(log_spec, size=config.FP_PEAK_NEIGHBOURHOOD) == log_spec
    loud_enough = log_spec > -50   # dB relative to the loudest bin in the file
    freq_idx, frame_idx = np.nonzero(local_max & loud_enough)
    if len(frame_idx) == 0:
        return np.empty((0, 2), dtype=np.int32)

    # keep the strongest peaks per one-second window
    frames_per_sec = config.FP_SAMPLE_RATE / config.FP_HOP
    window = (frame_idx / frames_per_sec).astype(int)
    strength = log_spec[freq_idx, frame_idx]
    keep = np.zeros(len(frame_idx), dtype=bool)
    for w in np.unique(window):
        idx = np.nonzero(window == w)[0]
        top = idx[np.argsort(strength[idx])[::-1][: config.FP_PEAKS_PER_SECOND]]
        keep[top] = True

    peaks = np.stack([frame_idx[keep], freq_idx[keep]], axis=1).astype(np.int32)
    return peaks[np.lexsort((peaks[:, 1], peaks[:, 0]))]


def landmark_hashes(peaks):
    """
    Pair every anchor peak with the next few peaks inside a short target zone.
    Hash layout (28 bits, fits a Postgres INT):  f1 (11 bits) | f2 (11 bits) | dt (6 bits).
    Returns two int arrays: hashes and the anchor frame for each hash.

    Same result as walking the peaks with a nested loop (take the next
    FP_FAN_OUT peaks after each anchor that are 1..FP_MAX_DT frames later),
    but done with array shifts so it stays fast when many variants are hashed.
    """
    n = len(peaks)
    if n < 2:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int32)
    t, f = peaks[:, 0].astype(np.int64), peaks[:, 1].astype(np.int64)

    # Peaks in the same frame (dt == 0) are skipped, so look far enough ahead
    # to get past the longest run of same-frame peaks and still find FAN_OUT targets.
    _, run_lengths = np.unique(t, return_counts=True)
    lookahead = config.FP_FAN_OUT + int(run_lengths.max())

    anchors, targets = [], []
    taken = np.zeros(n, dtype=np.int64)       # targets used so far per anchor
    for k in range(1, min(lookahead, n - 1) + 1):
        i = np.arange(n - k)
        dt = t[i + k] - t[i]
        ok = (dt > 0) & (dt <= config.FP_MAX_DT) & (taken[i] < config.FP_FAN_OUT)
        taken[i[ok]] += 1
        anchors.append(i[ok])
        targets.append(i[ok] + k)
    a = np.concatenate(anchors)
    b = np.concatenate(targets)
    order = np.lexsort((b, a))                 # anchor order, then target order
    a, b = a[order], b[order]
    hashes = (f[a] << 17) | (f[b] << 6) | ((t[b] - t[a]) & 0x3F)
    return hashes.astype(np.int64), t[a].astype(np.int32)


def _landmark_hashes_loop(peaks):
    """Original nested-loop version, kept for the equivalence test."""
    hashes, offsets = [], []
    n = len(peaks)
    for i in range(n):
        t1, f1 = peaks[i]
        paired = 0
        for j in range(i + 1, n):
            t2, f2 = peaks[j]
            dt = t2 - t1
            if dt == 0:
                continue
            if dt > config.FP_MAX_DT:
                break
            hashes.append((int(f1) << 17) | (int(f2) << 6) | int(dt & 0x3F))
            offsets.append(int(t1))
            paired += 1
            if paired >= config.FP_FAN_OUT:
                break
    return np.asarray(hashes, dtype=np.int64), np.asarray(offsets, dtype=np.int32)


def unshift_peaks(peaks, semitones):
    """
    Undo a pitch shift of `semitones` on a set of peaks: frequency bins are
    divided by 2^(semitones/12) and rounded to the nearest bin. Timing is left
    alone, because pitch-shifting tools keep the duration the same.
    """
    out = peaks.copy()
    factor = 2.0 ** (-semitones / 12.0)
    max_bin = config.FP_N_FFT // 2
    out[:, 1] = np.clip(np.rint(out[:, 1] * factor), 0, max_bin).astype(np.int32)
    return out


def unstretch_peaks(peaks, rate):
    """
    Undo a tempo change: a clip played `rate` times faster has every peak at
    frame t_original / rate, so frames are multiplied back by `rate`. Peaks are
    re-sorted because landmark pairing walks them in time order.
    """
    out = peaks.copy()
    out[:, 0] = np.rint(out[:, 0] * rate).astype(np.int32)
    return out[np.lexsort((out[:, 1], out[:, 0]))]


def search_variants():
    """Labels and peak transforms for the second-pass search, from config."""
    variants = [(f"pitch{s:+d}", lambda p, s=s: unshift_peaks(p, s)) for s in config.PITCH_SHIFTS]
    variants += [(f"tempo{r:.2f}", lambda p, r=r: unstretch_peaks(p, r)) for r in config.TEMPO_RATES]
    return variants


def fingerprint_file(path, with_variants=False):
    """
    Everything the Silver layer stores for one file. For incoming (vendor)
    files, `with_variants` adds a hash set per pitch/tempo correction, keyed by
    label ("pitch+1", "tempo1.05", ...). Reference files only need the plain set.
    """
    y = load_audio(path)
    peaks = find_peaks(y)
    hashes, offsets = landmark_hashes(peaks)
    variants = {}
    if with_variants and len(peaks):
        for label, transform in search_variants():
            variants[label] = landmark_hashes(transform(peaks))
    return {
        "duration_s": float(len(y) / config.FP_SAMPLE_RATE),
        "embedding": embedding(y),
        "hashes": hashes,
        "offsets": offsets,
        "variants": variants,
    }


def warm_up():
    """
    The first call to librosa's feature functions compiles numba code, which
    costs around a second per process. Running that on a short dummy signal
    before timing starts means extract_ms measures steady-state work only.
    Returns how long the warm-up took so it can still be reported.
    """
    import time
    start = time.perf_counter()
    rng = np.random.default_rng(0)
    y = (0.1 * rng.standard_normal(config.FP_SAMPLE_RATE * 3)).astype(np.float32)
    landmark_hashes(find_peaks(y))
    embedding(y)
    return (time.perf_counter() - start) * 1000


def frames_to_seconds(frames):
    return frames * config.FP_HOP / config.FP_SAMPLE_RATE
