"""Streamlit host for the helpdesk. The same front end also works offline."""
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

from predict import Predictor

APP = Path(__file__).resolve().parent / "app"
st.set_page_config(page_title="Calibo · Campus Helpdesk AI", page_icon=str(APP / "assets" / "icon.png"), layout="wide",
                   initial_sidebar_state="collapsed")
st.markdown("""
<style>
  header[data-testid="stHeader"], #MainMenu, footer { display:none }
  .stApp { background:#f4f7fc }
  .block-container { max-width:none; padding:0 !important }
  [data-testid="stVerticalBlock"] { gap:0 !important }
  iframe { display:block; border:0 }
</style>""", unsafe_allow_html=True)

desk = components.declare_component("campus_desk", path=str(APP))


@st.cache_resource
def load_predictor(model_version):
    return Predictor()


previous = st.session_state.get("answer")
request = desk(answer=previous, key="desk", default=None)
if request and (previous is None or request["id"] != previous["id"]):
    try:
        result = load_predictor((APP / "model.js").stat().st_mtime_ns).analyze(request["message"])
    except ValueError as exc:
        result = {"error": str(exc)}
    st.session_state.answer = {"id": request["id"], **result}
    st.rerun()
