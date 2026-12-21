
import streamlit as st
from ui import render_app

st.set_page_config(
    page_title="CTRL V?",
    page_icon="🔎",
    layout="wide"
)

render_app()
