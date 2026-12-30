import re
from difflib import SequenceMatcher

import numpy as np
from PIL import Image, ImageFilter
from scipy.fft import dctn
from scipy.signal import stft
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

WORD = r"[^\s!-/:-@\[-`{-~।“”‘’—–•…]+"


def tokens(text):
    return re.findall(WORD, text.lower())


def words(a, b):
    x, y = tokens(a), tokens(b)
    if not x or not y:
        return None
    vec = TfidfVectorizer(tokenizer=tokens, token_pattern=None, ngram_range=(1, 2))
    m = vec.fit_transform([a, b])
    tfidf = cosine_similarity(m[0], m[1])[0, 0]
    jaccard = len(set(x) & set(y)) / len(set(x) | set(y))
    # capped so very long documents stay responsive
    order = SequenceMatcher(None, x[:20000], y[:20000], autojunk=False).ratio()
    return float(min(100, 100 * (tfidf + jaccard + order) / 3))


def corr(a, b):
    if np.allclose(a, b):
        return 1.0
    a, b = a - a.mean(), b - b.mean()
    n = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.clip(a @ b / n, 0, 1)) if n else 0.0


def histogram(pixels):
    h, _ = np.histogramdd(pixels.reshape(-1, 3), bins=6, range=[(0, 256)] * 3)
    return h / h.sum()


def border(img):
    p = np.asarray(img.resize((100, 100)), dtype=float)
    mask = np.ones((100, 100), bool)
    mask[10:-10, 10:-10] = False
    return p[mask]


def phash(img):
    g = np.asarray(img.convert("L").resize((32, 32)), dtype=float)
    low = dctn(g, norm="ortho")[:8, :8].ravel()[1:]
    return low > np.median(low)


def structure(a, b):
    def match(p, q):
        return max(0.0, 1 - 2 * np.mean(phash(p) != phash(q)))

    def tiles(img):
        s = img.resize((256, 256))
        return [s.crop((i, j, i + 128, j + 128)) for i in (0, 128) for j in (0, 128)]

    def edges(img):
        e = img.convert("L").resize((128, 128)).filter(ImageFilter.FIND_EDGES)
        return np.asarray(e, dtype=float)[1:-1, 1:-1].ravel()

    local = np.mean([match(p, q) for p, q in zip(tiles(a), tiles(b))])
    return 100 * float(np.mean([match(a, b), local, corr(edges(a), edges(b))]))


def images(a, b, use_bg, use_col):
    factors = {}
    if use_bg:
        p, q = border(a), border(b)
        overlap = np.minimum(histogram(p), histogram(q)).sum()
        gap = np.linalg.norm(p.mean(0) - q.mean(0)) / (255 * 3 ** 0.5)
        factors["Background"] = float(min(100, 50 * (overlap + 1 - gap)))
    if use_col:
        p, q = (np.asarray(i.resize((128, 128))) for i in (a, b))
        factors["Colour scheme"] = float(min(100, 100 * np.minimum(histogram(p), histogram(q)).sum()))
    overall = structure(a, b)
    if factors:
        overall = (overall + np.mean(list(factors.values()))) / 2
    return float(overall), factors


def profiles(x):
    freq, _, z = stft(x, fs=16000, nperseg=1024)
    mag = np.abs(z)
    spectrum = mag.mean(axis=1)
    band = (freq >= 55) & (freq <= 2000)
    notes = np.round(12 * np.log2(freq[band] / 440)).astype(int) % 12
    chroma = np.bincount(notes, weights=spectrum[band], minlength=12)
    loud = np.sqrt((mag ** 2).sum(axis=0))
    envelope = np.interp(np.linspace(0, 1, 200), np.linspace(0, 1, len(loud)), loud)
    return np.log1p(1000 * spectrum), chroma, envelope


def bgm(x, y):
    (s1, c1, t1), (s2, c2, t2) = profiles(x), profiles(y)
    spectral = (corr(s1, s2) + corr(c1, c2)) / 2
    return 100 * (0.65 * spectral + 0.35 * corr(t1, t2))
