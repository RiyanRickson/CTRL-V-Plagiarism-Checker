
import os
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import fitz
import numpy as np
from PIL import Image, ImageOps

from config import MAX_AUDIO_SECONDS, WHISPER_MODEL


def extract_pdf_text(uploaded_file):

    data = uploaded_file.getvalue()

    if not data:
        raise ValueError("The PDF is empty.")

    try:
        with fitz.open(stream=data, filetype="pdf") as document:
            text = "\n".join(
                page.get_text("text")
                for page in document
            ).strip()

    except Exception as exc:
        raise ValueError(
            f"Could not read PDF: {exc}"
        ) from exc

    if not text:
        raise ValueError(
            "No selectable text found. Scanned PDF OCR is not included."
        )

    return text


def load_image(uploaded_file):

    try:
        image = Image.open(uploaded_file)

        image = ImageOps.exif_transpose(image)

        image.load()

        return image.convert("RGB")

    except Exception as exc:
        raise ValueError(
            f"Could not open image. Try PNG, JPG or WEBP. {exc}"
        ) from exc


def decode_audio(uploaded_file):

    from shutil import which

    if which("ffmpeg") is None:
        raise RuntimeError(
            "FFmpeg is missing. Install it using packages.txt."
        )

    suffix = Path(
        getattr(uploaded_file, "name", "audio.wav")
    ).suffix.lower()

    if not suffix:
        suffix = ".audio"

    with tempfile.TemporaryDirectory() as temp_dir:

        source = os.path.join(
            temp_dir,
            "source" + suffix
        )

        target = os.path.join(
            temp_dir,
            "decoded.wav"
        )

        with open(source, "wb") as file:
            file.write(uploaded_file.getvalue())

        command = [
            "ffmpeg",
            "-nostdin",
            "-v", "error",
            "-y",
            "-i", source,
            "-vn",
            "-ac", "1",
            "-ar", "16000",
            "-t", str(MAX_AUDIO_SECONDS),
            "-c:a", "pcm_s16le",
            target
        ]

        result = subprocess.run(
            command,
            capture_output=True,
            text=True
        )

        if result.returncode != 0 or not os.path.exists(target):

            detail = (
                result.stderr or "No audio stream was found."
            )[-1000:]

            raise ValueError(
                "Audio decoding failed. The file may be invalid "
                "or contain no audio track. " + detail
            )

        import scipy.io.wavfile as wavfile

        sample_rate, audio = wavfile.read(target)

    if audio.ndim > 1:
        audio = audio.mean(axis=1)

    if np.issubdtype(audio.dtype, np.integer):

        info = np.iinfo(audio.dtype)

        max_value = max(
            abs(info.min),
            info.max
        )

        audio = audio.astype(np.float32) / float(max_value)

    else:
        audio = audio.astype(np.float32)

    audio = np.nan_to_num(audio)

    if len(audio) == 0:
        raise ValueError("No usable audio found.")

    return int(sample_rate), audio


@lru_cache(maxsize=1)
def load_whisper_model():

    from faster_whisper import WhisperModel

    return WhisperModel(
        WHISPER_MODEL,
        device="cpu",
        compute_type="int8"
    )


def transcribe_audio(sample_rate, audio):

    model = load_whisper_model()

    segments, _ = model.transcribe(
        audio,
        vad_filter=True
    )

    text = " ".join(
        segment.text.strip()
        for segment in segments
    ).strip()

    if not text:
        raise ValueError(
            "No speech detected in the audio."
        )

    return text
