import streamlit as st

from ui import render_app

st.set_page_config(
    page_title="CTRL V? — Similarity Studio",
    page_icon="🔎",
    layout="wide",
    initial_sidebar_state="collapsed"
)

render_app()
