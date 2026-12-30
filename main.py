import streamlit as st

import processing as pr
import similarity as sim

st.set_page_config(page_title="CTRL V?", page_icon="📋")

st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@400;600;700&display=swap');
:root{--bg:#262a33;--ink:#e8eaf0;--mute:#9aa1b1;--accent:#8fb8ff;
--up:7px 7px 16px #1b1e25,-7px -7px 16px #313641;
--in:inset 4px 4px 9px #1b1e25,inset -4px -4px 9px #313641;}
.stApp,[data-testid="stHeader"]{background:var(--bg);color:var(--ink)}
.stApp h1,.stApp p,.stApp button,.stApp label{font-family:'Sora',sans-serif}
.stTabs [data-baseweb="tab-list"]{gap:14px;padding:12px;border-radius:18px;box-shadow:var(--in)}
.stTabs [data-baseweb="tab"]{flex:1;justify-content:center;border-radius:12px}
.stTabs [aria-selected="true"]{box-shadow:var(--up);color:var(--accent)}
.stTabs [data-baseweb="tab-highlight"],.stTabs [data-baseweb="tab-border"]{display:none}
[data-testid="stFileUploaderDropzone"]{background:var(--bg);border-radius:18px;box-shadow:var(--in)}
.stButton button,[data-testid="stFileUploaderDropzone"] button{background:var(--bg);border:0;border-radius:14px;box-shadow:var(--up);color:var(--ink)}
.stButton button:hover{color:var(--accent)}
.stButton button:active{box-shadow:var(--in)}
.stButton button:focus-visible{outline:2px solid var(--accent)}
.dial{width:220px;height:220px;margin:28px auto;border-radius:50%;display:grid;place-items:center;box-shadow:var(--up);
background:conic-gradient(var(--accent) calc(var(--p)*1%),#1f222a 0)}
.dial div{width:176px;height:176px;border-radius:50%;background:var(--bg);box-shadow:var(--in);display:grid;place-content:center;text-align:center}
.dial b{font-size:2.6rem}.dial span{color:var(--mute);font-size:.85rem}
.factor{margin:14px 0;padding:16px 20px;border-radius:18px;box-shadow:var(--up)}
.factor p{display:flex;justify-content:space-between;margin:0 0 10px}
.track{height:12px;border-radius:9px;box-shadow:var(--in)}
.track i{display:block;height:100%;border-radius:9px;background:var(--accent)}
</style>""", unsafe_allow_html=True)


def show(overall, factors, label="Similarity"):
    st.markdown(f'<div class="dial" style="--p:{overall}"><div><b>{overall:.0f}%</b>'
                f'<span>{label}</span></div></div>', unsafe_allow_html=True)
    for name, v in factors.items():
        text = "No speech found" if v is None else f"{v:.0f}%"
        st.markdown(f'<div class="factor"><p><span>{name}</span><b>{text}</b></p>'
                    f'<div class="track"><i style="width:{v or 0}%"></i></div></div>',
                    unsafe_allow_html=True)


def uploads(kind, types):
    left, right = st.columns(2)
    return (left.file_uploader("First file", types, key=kind + "a"),
            right.file_uploader("Second file", types, key=kind + "b"))


st.title("CTRL V?")
st.write("Add two files of the same kind to see how alike they are.")
pdf_tab, img_tab, aud_tab = st.tabs(["PDF", "Image", "Audio"])

with pdf_tab:
    a, b = uploads("pdf", ["pdf"])
    if st.button("Compare PDFs", disabled=not (a and b), use_container_width=True):
        try:
            score = sim.words(pr.pdf_text(a), pr.pdf_text(b))
            if score is None:
                st.error("No selectable text found. Scanned PDFs aren't supported.")
            else:
                show(score, {}, "Words match")
        except Exception as e:
            st.error(f"Couldn't read a PDF: {e}")

with img_tab:
    a, b = uploads("img", ["png", "jpg", "jpeg", "webp"])
    c1, c2 = st.columns(2)
    use_bg = c1.toggle("Background", value=True)
    use_col = c2.toggle("Colour scheme", value=True)
    if st.button("Compare images", disabled=not (a and b), use_container_width=True):
        try:
            show(*sim.images(pr.image(a), pr.image(b), use_bg, use_col))
        except Exception as e:
            st.error(f"Couldn't read an image: {e}")

with aud_tab:
    a, b = uploads("aud", ["wav", "mp3", "m4a", "flac", "ogg", "aac", "mp4"])
    c1, c2 = st.columns(2)
    use_bgm = c1.toggle("BGM", value=True)
    use_lyr = c2.toggle("Lyrics", value=True)
    ready = a and b and (use_bgm or use_lyr)
    if st.button("Compare audio", disabled=not ready, use_container_width=True):
        try:
            with st.spinner("Listening to both files…"):
                x, y = pr.audio(a), pr.audio(b)
                factors = {}
                if use_bgm:
                    factors["BGM"] = sim.bgm(x, y)
                if use_lyr:
                    factors["Lyrics"] = sim.words(pr.lyrics(x), pr.lyrics(y))
            found = [v for v in factors.values() if v is not None]
            if found:
                show(sum(found) / len(found), factors)
            else:
                st.warning("No lyrics detected. Turn on BGM and compare again.")
        except Exception as e:
            st.error(f"Couldn't process the audio: {e}")
