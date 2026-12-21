
import numpy as np
from PIL import Image
from scipy.fft import dctn
from scipy.ndimage import sobel

from processing import decode_audio


# ============================================================
# IMAGE HELPERS
# ============================================================

def to_pil(image):
    """Convert PIL Image or NumPy array into a standard RGB PIL Image."""

    if isinstance(image, Image.Image):
        return image.convert("RGB")

    image = np.asarray(image)

    if image.ndim == 2:
        image = np.stack([image] * 3, axis=-1)

    if image.ndim == 3 and image.shape[-1] == 4:
        image = image[:, :, :3]

    if image.dtype != np.uint8:
        if image.size and image.max() <= 1:
            image = image * 255

        image = np.clip(image, 0, 255).astype(np.uint8)

    return Image.fromarray(image).convert("RGB")



def prepare_image(image):
    if isinstance(image, np.ndarray):
        image = Image.fromarray(
            np.clip(image, 0, 255).astype(np.uint8)
        )

    image = image.convert("RGB")

    return image.resize(
        (256, 256),
        Image.Resampling.LANCZOS
    )

# ============================================================
# IMAGE SIMILARITY
# ============================================================

def calculate_phash(image):
    image = to_pil(image).resize((32, 32)).convert("L")

    pixels = np.asarray(image, dtype=np.float32)

    transformed = dctn(pixels, norm="ortho")

    low_frequency = transformed[:8, :8]

    median = np.median(low_frequency.flatten()[1:])

    return low_frequency > median


def calculate_local_phash(image):
    image = to_pil(image).resize((128, 128)).convert("L")

    pixels = np.asarray(image, dtype=np.float32)

    hashes = []

    for row in range(4):
        for col in range(4):

            tile = pixels[
                row * 32:(row + 1) * 32,
                col * 32:(col + 1) * 32
            ]

            transformed = dctn(tile, norm="ortho")

            low_frequency = transformed[:8, :8]

            median = np.median(low_frequency.flatten()[1:])

            hashes.append(low_frequency > median)

    return hashes


def hash_similarity(hash_a, hash_b):
    difference = np.count_nonzero(hash_a != hash_b)

    return 100 * (1 - difference / hash_a.size)


def calculate_edge_similarity(image_a, image_b):
    a = np.asarray(
        to_pil(image_a).resize((128, 128)).convert("L"),
        dtype=np.float32
    )

    b = np.asarray(
        to_pil(image_b).resize((128, 128)).convert("L"),
        dtype=np.float32
    )

    edges_a = np.sqrt(
        sobel(a, axis=0) ** 2 +
        sobel(a, axis=1) ** 2
    ).flatten()

    edges_b = np.sqrt(
        sobel(b, axis=0) ** 2 +
        sobel(b, axis=1) ** 2
    ).flatten()

    denominator = np.linalg.norm(edges_a) * np.linalg.norm(edges_b)

    if denominator == 0:
        return 100.0 if np.allclose(edges_a, edges_b) else 0.0

    score = np.dot(edges_a, edges_b) / denominator

    return float(np.clip(score, 0, 1) * 100)


def calculate_histogram_similarity(image_a, image_b):
    a = np.asarray(to_pil(image_a))

    b = np.asarray(to_pil(image_b))

    scores = []

    for channel in range(3):

        hist_a, _ = np.histogram(
            a[:, :, channel], bins=32, range=(0, 256)
        )

        hist_b, _ = np.histogram(
            b[:, :, channel], bins=32, range=(0, 256)
        )

        hist_a = hist_a / (hist_a.sum() + 1e-8)

        hist_b = hist_b / (hist_b.sum() + 1e-8)

        scores.append(np.minimum(hist_a, hist_b).sum() * 100)

    return float(np.mean(scores))


def calculate_background_similarity(image_a, image_b):
    a = np.asarray(to_pil(image_a))

    b = np.asarray(to_pil(image_b))

    height, width, _ = a.shape

    bh = max(1, height // 10)
    bw = max(1, width // 10)

    border_a = np.concatenate([
        a[:bh].reshape(-1, 3),
        a[-bh:].reshape(-1, 3),
        a[:, :bw].reshape(-1, 3),
        a[:, -bw:].reshape(-1, 3)
    ])

    border_b = np.concatenate([
        b[:bh].reshape(-1, 3),
        b[-bh:].reshape(-1, 3),
        b[:, :bw].reshape(-1, 3),
        b[:, -bw:].reshape(-1, 3)
    ])

    distance = np.linalg.norm(
        border_a.mean(axis=0) - border_b.mean(axis=0)
    )

    score = 100 * (1 - distance / (255 * np.sqrt(3)))

    return round(float(np.clip(score, 0, 100)), 2)


def compare_images(image_a, image_b, estimate_background=False):

    # Normalize both inputs before any comparison.
    image_a = prepare_image(image_a)
    image_b = prepare_image(image_b)

    global_score = hash_similarity(
        calculate_phash(image_a),
        calculate_phash(image_b)
    )

    local_a = calculate_local_phash(image_a)
    local_b = calculate_local_phash(image_b)

    local_score = float(np.mean([
        hash_similarity(a, b)
        for a, b in zip(local_a, local_b)
    ]))

    edge_score = calculate_edge_similarity(image_a, image_b)

    histogram_score = calculate_histogram_similarity(
        image_a, image_b
    )

    overall = (
        0.20 * global_score +
        0.40 * local_score +
        0.30 * edge_score +
        0.10 * histogram_score
    )

    results = {
        "overall": round(float(overall), 2),
        "pixel": round(float(local_score), 2),
        "histogram": round(float(histogram_score), 2),
        "edge": round(float(edge_score), 2),
        "global": round(float(global_score), 2)
    }

    if estimate_background:
        results["background"] = calculate_background_similarity(
            image_a, image_b
        )

    return results


# ============================================================
# AUDIO SIMILARITY
# ============================================================

def compare_audio_files(file_a, file_b):

    sr_a, audio_a = decode_audio(file_a)
    sr_b, audio_b = decode_audio(file_b)

    audio_a = np.asarray(audio_a, dtype=np.float32)
    audio_b = np.asarray(audio_b, dtype=np.float32)

    if audio_a.size == 0 or audio_b.size == 0:
        raise ValueError("One of the audio files is empty.")

    audio_a /= np.max(np.abs(audio_a)) + 1e-8
    audio_b /= np.max(np.abs(audio_b)) + 1e-8

    def rms_profile(audio, frames=100):
        chunks = np.array_split(audio, frames)

        return np.array([
            np.sqrt(np.mean(chunk ** 2)) if len(chunk) else 0
            for chunk in chunks
        ])

    rms_a = rms_profile(audio_a)
    rms_b = rms_profile(audio_b)

    rms_similarity = 100 * (
        1 - np.mean(np.abs(rms_a - rms_b))
    )

    def spectral_profile(audio, sample_rate, bands=16):
        spectrum = np.abs(np.fft.rfft(audio))

        frequencies = np.fft.rfftfreq(
            len(audio), d=1 / sample_rate
        )

        edges = np.linspace(0, sample_rate / 2, bands + 1)

        profile = []

        for i in range(bands):
            mask = (
                (frequencies >= edges[i]) &
                (frequencies < edges[i + 1])
            )

            energy = np.mean(spectrum[mask]) if np.any(mask) else 0

            profile.append(energy)

        profile = np.asarray(profile, dtype=np.float32)

        return profile / (np.linalg.norm(profile) + 1e-8)

    spectral_a = spectral_profile(audio_a, sr_a)
    spectral_b = spectral_profile(audio_b, sr_b)

    spectral_similarity = float(np.clip(
        np.dot(spectral_a, spectral_b) * 100, 0, 100
    ))

    rms_similarity = float(np.clip(rms_similarity, 0, 100))

    overall = (
        0.65 * spectral_similarity +
        0.35 * rms_similarity
    )

    return {
        "overall": round(float(overall), 2),
        "spectral": round(spectral_similarity, 2),
        "rms": round(rms_similarity, 2)
    }
