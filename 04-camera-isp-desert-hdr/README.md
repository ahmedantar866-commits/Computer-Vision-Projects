# 04 — Camera Mini-ISP & Desert Multi-Exposure HDR Studio

Combines a full camera Image Signal Processor (Project 11) with Multi-Exposure HDR Fusion for harsh desert lighting (Project 10). Features a simulated RGGB Bayer sensor mosaic, exact bilinear demosaicing, black-level subtraction, Gray-World white balance, gamma tone encoding, exposure-weighted HDR linearization/merging, Reinhard luminance tone-mapping, and an interactive Streamlit slider studio (`app.py`).

![ISP & HDR Pipeline Demo](assets/demo.gif)

## Result
- **Dynamic Range Recovery:** Recovers clipped highlights and deep canyon/archway shadow details simultaneously from a 3-exposure bracket (`-2.5 EV`, `0.0 EV`, `+2.5 EV`) using linear radiance fusion and Reinhard tone-mapping.
- **Interactive Systems Demo:** Step live through every RAW-to-JPEG ISP stage (Black-Level -> Demosaic -> White Balance -> Gamma) via `streamlit run app.py`.

## Comparison Grid
![HDR Bracket Comparison](assets/hdr_comparison.png)

## How to run
```bash
git clone https://github.com/ahmedantar866-commits/Computer-Vision-Projects.git
cd Computer-Vision-Projects/04-camera-isp-desert-hdr
pip install -r ../requirements.txt
python main.py --make-demo
streamlit run app.py
```

## What I learned
Merging exposure brackets directly in gamma-encoded sRGB space washes out mid-tones; undoing the camera gamma curve into linear irradiance before weighting and tone-mapping preserves true shadow contrast without glowing halos.

## Built with
Python · OpenCV · NumPy · Pillow · Streamlit  
CSE381 Computer Vision, MSA University
