import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pymupdf
import streamlit as st
from PIL import Image, ImageOps

RATE = 16000
MAX_SECONDS = 15 * 60


def pdf_text(f):
    with pymupdf.open(stream=f.getvalue(), filetype="pdf") as doc:
        return "\n".join(page.get_text() for page in doc)


def image(f):
    img = ImageOps.exif_transpose(Image.open(f)).convert("RGBA")
    img.thumbnail((1024, 1024))
    white = Image.new("RGBA", img.size, "white")
    return Image.alpha_composite(white, img).convert("RGB")


def audio(f):
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / ("input" + Path(f.name).suffix)
        path.write_bytes(f.getvalue())
        out = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-ac", "1",
             "-ar", str(RATE), "-t", str(MAX_SECONDS + 1), "-f", "f32le", "-"],
            capture_output=True)
    if out.returncode or not out.stdout:
        raise ValueError("no readable audio stream")
    data = np.frombuffer(out.stdout, dtype=np.float32)
    if len(data) > MAX_SECONDS * RATE:
        raise ValueError("audio is longer than 15 minutes")
    return data


@st.cache_resource
def whisper():
    from faster_whisper import WhisperModel
    return WhisperModel("tiny", device="cpu", compute_type="int8")


def lyrics(data):
    segments, _ = whisper().transcribe(data, condition_on_previous_text=False)
    return " ".join(s.text for s in segments).strip()
