# 09 — Optical Flow Motion Lab (Sparse Lucas-Kanade & Dense Farneback)

Dual-mode classical motion-analysis suite benchmarking sparse corner tracking against dense per-pixel flow estimation on textured moving targets with exact ground-truth velocity vectors. The sparse pipeline extracts Shi-Tomasi corners, tracks them with pyramidal Lucas-Kanade (`calcOpticalFlowPyrLK`), enforces **Forward-Backward Consistency Filtering** (`FB error < 1.5 px`), and automatically re-seeds tracks. The dense pipeline computes Farneback polynomial-expansion flow fields, visualizes motion via both quiver vector fields and HSV angle-speed encoding, and quantifies accuracy with **End-Point Error (EPE)**.

![Optical Flow Motion Lab Demo](assets/demo.gif)

## Result
- **Sparse Lucas-Kanade (`assets/sparse_lk.png`):** Tracks crisp corner trajectories across translating and orbiting targets while rejecting drifting outliers via forward-backward validation.
- **Dense Farneback Flow (`assets/dense_flow.png`):** Renders per-pixel velocity orientation (HSV), speed heatmaps, and sparse quiver overlays with sub-pixel ground-truth **End-Point Error (EPE)**.

## How to run
```bash
git clone https://github.com/ahmedantar866-commits/Computer-Vision-Projects.git
cd Computer-Vision-Projects/09-optical-flow-motion-lab
pip install -r ../requirements.txt
python main.py --make-demo
```

## What I learned
Flat solid objects suffer from the **aperture problem** inside their interior — only textured checkerboard or striped markings yield unambiguous two-dimensional corner and gradient flow estimates. Adding a backward Lucas-Kanade pass cleanly prunes occluded or drifting points.

## Built with
Python · OpenCV · NumPy · Pillow  
CSE381 Computer Vision, MSA University
