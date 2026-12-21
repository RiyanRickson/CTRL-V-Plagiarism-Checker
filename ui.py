
import streamlit as st

from config import (
    APP_NAME,
    APP_TAGLINE,
    MAX_FILE_SIZE_MB,
    PDF_TYPES,
    IMAGE_TYPES,
    AUDIO_TYPES
)

from processing import (
    extract_pdf_text,
    load_image,
    decode_audio,
    transcribe_audio
)

from similarity import compare_texts

from media_similarity import (
    compare_images,
    compare_audio_files
)


def apply_style():

    st.markdown("""
    <style>

    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }

    .stApp {
        background:
        radial-gradient(circle at 15% 0%, #202b40 0,
        #101722 42%, #0b1019 100%);
        color: #edf2fa;
    }

    .hero {
        padding: 25px;
        border-radius: 22px;
        background: linear-gradient(145deg,#1c293b,#111a28);
        box-shadow: 10px 10px 24px #080d14,
                    -6px -6px 20px #26364d;
        margin-bottom: 22px;
    }

    .hero h1 {
        margin: 0;
        font-size: 2.3rem;
        color: #f4f7fc;
    }

    .hero p {
        color: #a9b8cc;
        margin-bottom: 0;
    }

    .metric {
        background: linear-gradient(145deg,#1b293b,#121c2a);
        border-radius: 18px;
        padding: 18px;
        box-shadow: 7px 7px 16px #080d14,
                    -5px -5px 14px #25354a;
        min-height: 105px;
    }

    .metric small {
        color: #9eafc5;
        display: block;
    }

    .metric strong {
        color: #eaf2ff;
        font-size: 1.8rem;
    }

    div[data-testid="stFileUploader"] {
        background: #152132;
        border-radius: 16px;
        padding: 8px;
    }

    .stButton button {
        border-radius: 12px;
        border: 1px solid #395577;
        background: #243c5a;
        color: white;
    }

    </style>
    """, unsafe_allow_html=True)


def metric(label, value):

    st.markdown(
        f"""
        <div class="metric">
            <small>{label}</small>
            <strong>{value}%</strong>
        </div>
        """,
        unsafe_allow_html=True
    )


def upload_pair(label, file_types, key):

    col1, col2 = st.columns(2)

    with col1:

        file_a = st.file_uploader(
            f"{label} A",
            type=file_types,
            key=f"{key}_a"
        )

    with col2:

        file_b = st.file_uploader(
            f"{label} B",
            type=file_types,
            key=f"{key}_b"
        )

    for file in (file_a, file_b):

        if file and file.size > MAX_FILE_SIZE_MB * 1024 * 1024:

            st.error(
                f"{file.name} exceeds the "
                f"{MAX_FILE_SIZE_MB} MB limit."
            )

            return None, None

    return file_a, file_b


def show_text_results(result):

    c1, c2, c3 = st.columns(3)

    with c1:
        metric("Lexical similarity", result["score"])

    with c2:
        metric("TF-IDF similarity", result["tfidf"])

    with c3:
        metric("Unique-word overlap", result["jaccard"])

    st.caption(
        f"Word counts — A: {result['words_a']:,} "
        f"| B: {result['words_b']:,}"
    )

    st.subheader("Directional term coverage")

    c1, c2 = st.columns(2)

    with c1:
        metric(
            "A's vocabulary also in B",
            result["coverage_a"]
        )

    with c2:
        metric(
            "B's vocabulary also in A",
            result["coverage_b"]
        )

    st.subheader("Matching passages")

    if not result["passages"]:
        st.info(
            "No sufficiently close sentence pairs found."
        )

    for index, pair in enumerate(result["passages"], 1):

        with st.expander(
            f"Match {index} — {pair['similarity']}%"
        ):

            st.markdown("**File A**")
            st.write(pair["a"])

            st.markdown("**File B**")
            st.write(pair["b"])


def render_app():

    apply_style()

    st.markdown(
        f"""
        <div class="hero">
            <h1>🔎 {APP_NAME}</h1>
            <p>{APP_TAGLINE}</p>
            <p>Compare two files of the same format.
            Similarity scores are indicators, not proof of plagiarism.</p>
        </div>
        """,
        unsafe_allow_html=True
    )

    mode = st.radio(
        "Choose comparison type",
        ["PDF", "Audio", "Image"],
        horizontal=True
    )

    st.markdown("---")

    # ========================================================
    # PDF COMPARISON
    # ========================================================

    if mode == "PDF":

        st.subheader("PDF comparison")

        file_a, file_b = upload_pair(
            "PDF",
            PDF_TYPES,
            "pdf"
        )

        lexical = st.checkbox(
            "Calculate lexical similarity",
            value=True
        )

        if st.button(
            "Compare PDFs",
            disabled=not (file_a and file_b),
            use_container_width=True
        ):

            if not lexical:

                st.warning(
                    "Enable lexical similarity first."
                )

            else:

                with st.spinner(
                    "Extracting and comparing PDF text..."
                ):

                    try:

                        text_a = extract_pdf_text(file_a)
                        text_b = extract_pdf_text(file_b)

                        result = compare_texts(
                            text_a,
                            text_b
                        )

                        show_text_results(result)

                    except Exception as exc:
                        st.error(str(exc))

    # ========================================================
    # IMAGE COMPARISON
    # ========================================================

    elif mode == "Image":

        st.subheader("Image comparison")

        st.caption(
            "Supported formats: PNG, JPG, JPEG and WEBP."
        )

        file_a, file_b = upload_pair(
            "Image",
            IMAGE_TYPES,
            "image"
        )

        background = st.checkbox(
            "Estimate background similarity",
            value=True
        )

        if st.button(
            "Compare images",
            disabled=not (file_a and file_b),
            use_container_width=True
        ):

            with st.spinner("Analysing images..."):

                try:

                    image_a = load_image(file_a)
                    image_b = load_image(file_b)

                    result = compare_images(
                        image_a,
                        image_b,
                        background
                    )

                    col1, col2 = st.columns(2)

                    with col1:
                        st.image(
                            image_a,
                            caption=file_a.name,
                            use_container_width=True
                        )

                    with col2:
                        st.image(
                            image_b,
                            caption=file_b.name,
                            use_container_width=True
                        )

                    if background:
                        c1, c2, c3 = st.columns(3)
                    else:
                        c1, c2 = st.columns(2)

                    with c1:
                        metric(
                            "Overall visual similarity",
                            result["overall"]
                        )

                    with c2:
                        metric(
                            "Local visual similarity",
                            result["pixel"]
                        )

                    if background:

                        with c3:
                            metric(
                                "Border-background estimate",
                                result["background"]
                            )

                    st.caption(
                        "Image comparison is a perceptual heuristic. "
                        "It can be affected by cropping, rotation, "
                        "resizing and lighting. Background estimation "
                        "uses border colours, not object segmentation."
                    )

                except Exception as exc:
                    st.error(str(exc))

    # ========================================================
    # AUDIO COMPARISON
    # ========================================================

    else:

        st.subheader("Audio comparison")

        st.caption(
            "Supported: WAV, MP3, M4A, FLAC, OGG, AAC and MP4. "
            "For MP4, only the audio track is extracted; video is ignored."
        )

        file_a, file_b = upload_pair(
            "Audio",
            AUDIO_TYPES,
            "audio"
        )

        lexical = st.checkbox(
            "Transcribe speech and compare lexical similarity",
            value=True
        )

        bgm = st.checkbox(
            "Compare overall audio / background-music profile (approximate)",
            value=True
        )

        if st.button(
            "Compare audio",
            disabled=not (file_a and file_b),
            use_container_width=True
        ):

            if not lexical and not bgm:

                st.warning(
                    "Enable at least one comparison option."
                )

            else:

                try:

                    if bgm:

                        with st.spinner(
                            "Decoding audio and comparing acoustic profiles..."
                        ):

                            acoustic = compare_audio_files(
                                file_a,
                                file_b
                            )

                        st.subheader(
                            "Acoustic profile comparison"
                        )

                        c1, c2, c3 = st.columns(3)

                        with c1:
                            metric(
                                "Acoustic similarity",
                                acoustic["score"]
                            )

                        with c2:
                            metric(
                                "Spectral similarity",
                                acoustic["spectral"]
                            )

                        with c3:
                            metric(
                                "Temporal similarity",
                                acoustic["temporal"]
                            )

                        st.caption(
                            f"Audio durations — A: {acoustic['duration_a']} s "
                            f"| B: {acoustic['duration_b']} s. "
                            "This compares the whole audio signal; it does "
                            "not isolate background music from speech."
                        )

                    if lexical:

                        with st.spinner(
                            "Transcribing audio using Whisper tiny..."
                        ):

                            sr_a, audio_a = decode_audio(file_a)
                            sr_b, audio_b = decode_audio(file_b)

                            text_a = transcribe_audio(
                                sr_a,
                                audio_a
                            )

                            text_b = transcribe_audio(
                                sr_b,
                                audio_b
                            )

                        st.subheader("Speech transcription")

                        with st.expander(
                            "View extracted speech"
                        ):

                            st.markdown("**File A**")
                            st.write(text_a)

                            st.markdown("**File B**")
                            st.write(text_b)

                        result = compare_texts(
                            text_a,
                            text_b
                        )

                        show_text_results(result)

                except Exception as exc:

                    st.error(
                        f"Could not complete audio comparison: {exc}"
                    )

    st.markdown("---")

    st.caption(
        "CTRL V? compares only the files you provide. "
        "It does not search an internet-wide plagiarism database. "
        "Review the evidence alongside every similarity score."
    )
