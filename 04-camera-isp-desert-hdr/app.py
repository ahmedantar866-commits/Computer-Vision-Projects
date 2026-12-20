from __future__ import annotations
from pathlib import Path
import cv2
import numpy as np
import streamlit as st

from src.hdr import build_desert_scene_linear, capture_exposure_bracket, merge_hdr_exposures, tonemap_reinhard
from src.isp import run_mini_isp, simulate_bayer_rggb

st.set_page_config(page_title="Camera Mini-ISP & Desert HDR Studio", layout="wide")
st.title("Camera Mini-ISP & Desert HDR Fusion Studio")
st.caption("CSE381 Computer Vision Portfolio — Lab 9 ISP Pipeline + Multi-Exposure HDR")

tab1, tab2 = st.tabs(["Interactive Mini-ISP", "Multi-Exposure Desert HDR"])

with tab1:
    st.sidebar.header("Mini-ISP Controls")
    black_level = st.sidebar.slider("Black-Level Offset", 0, 60, 16)
    wb_strength = st.sidebar.slider("Gray-World White Balance", 0.0, 1.0, 1.0, 0.05)
    gamma = st.sidebar.slider("Output Gamma", 1.0, 3.0, 2.2, 0.05)

    uploaded = st.file_uploader("Upload an image (optional — auto-simulated to RGGB Bayer)", type=["jpg", "jpeg", "png"])
    sample_mid = Path("samples/sample_mid.jpg")
    if uploaded is not None:
        buf = np.frombuffer(uploaded.read(), dtype=np.uint8)
        src_bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    elif sample_mid.exists():
        src_bgr = cv2.imread(str(sample_mid))
    else:
        src_bgr = capture_exposure_bracket(build_desert_scene_linear())[1]

    bayer = simulate_bayer_rggb(src_bgr, black_level=black_level)
    stages = run_mini_isp(bayer, black_level=black_level, wb_strength=wb_strength, gamma=gamma)
    names = list(stages.keys())
    selected = st.select_slider("ISP Stage", options=names, value=names[-1])

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Source Scene")
        st.image(cv2.cvtColor(src_bgr, cv2.COLOR_BGR2RGB))
    with c2:
        st.subheader(selected)
        st.image(cv2.cvtColor(stages[selected], cv2.COLOR_BGR2RGB))

with tab2:
    exposure = st.slider("Reinhard Tone-Map Exposure", 0.4, 3.5, 1.5, 0.1)
    out_gamma = st.slider("Tone-Map Display Gamma", 1.2, 2.8, 2.2, 0.05)
    brackets = capture_exposure_bracket(build_desert_scene_linear(), ev_stops=(-2.5, 0.0, 2.5))
    hdr_rgb, stats = merge_hdr_exposures(brackets, ev_stops=(-2.5, 0.0, 2.5))
    fused_bgr = tonemap_reinhard(hdr_rgb, exposure=exposure, out_gamma=out_gamma)

    cols = st.columns(3)
    for col, img, label in zip(cols, brackets, ["-2.5 EV (Underexposed)", "0.0 EV (Middle)", "+2.5 EV (Overexposed)"]):
        with col:
            st.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), caption=label)
    st.subheader(f"Fused HDR Result (Dynamic Range Ratio: {stats['dynamic_range_ratio']}:1)")
    st.image(cv2.cvtColor(fused_bgr, cv2.COLOR_BGR2RGB))
