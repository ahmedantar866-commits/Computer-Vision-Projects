# Computer Vision Projects Portfolio

A collection of **10 end-to-end Computer Vision & Deep Learning projects** built for **CSE381 Computer Vision (MSA University)** using Python, OpenCV, PyTorch, Torchvision, Scikit-Learn, NumPy, Pillow, Matplotlib, and Streamlit. Every project includes modular source code, automated synthetic benchmarks, visual outputs, and animated demo GIFs runnable offline in one command.

## Projects

| # | Project | Core Techniques | Key Highlights |
| :-: | :--- | :--- | :--- |
| 01 | [Arabic Document ISP & OCR](01-arabic-doc-isp-ocr) | Homography, Gray-World WB, LAB CLAHE, Adaptive Thresholding, PyTorch CNN (`ArabicCharCNN` / `MobileNetV2`) | Quad rectification, harsh-light recovery, RTL connected-component extraction (`47` glyphs on demo) & 28-class OCR training |
| 02 | [Smart City Traffic & Parking](02-smart-city-traffic-parking) | Canny Edge Density, Temporal Smoothing, MOG2, Centroid Line-Crossing, `MobileNetV2` | Parking occupancy chart logging & 4-class vehicle counting (`car`, `bus`, `truck`, `motorcycle`) |
| 03 | [AgriTech Sizer & Disease AI](03-agritech-sizer-disease) | Reference Card Scaling (`8.56 cm`), HSV Ripeness, Scikit-Learn `kNN` vs PyTorch `MobileNetV2` | Produce sizing (`6.81 x 6.29 cm`, `Ripe (Red)`) & classical-vs-CNN leaf-disease benchmark |
| 04 | [Camera ISP & Desert HDR](04-camera-isp-desert-hdr) | RGGB Bayer Simulation, Bilinear Demosaic, WB, Gamma, Multi-Exposure HDR + Reinhard, Streamlit | 3-exposure fusion (`110.4:1` dynamic range ratio) & interactive `app.py` slider studio |
| 05 | [Campus Panorama & AR Guide](05-campus-panorama-ar-guide) | SIFT/ORB, Lowe's Ratio Test, RANSAC Homography, Feather Blending, Asymmetric Marker + `solvePnP` | 3-view stitched panorama (`1319x422 px`, `79.4%` & `86.6%` inliers) & 3D AR exhibit plaque |
| 06 | [Hough Lanes & Sports View](06-hough-lanes-sports-view) | Canny, `HoughLinesP`, Weighted `x = ay + b` Fit, Court Homography + HSV Tracking | Smoothed highway lane offset (`-0.19m` to `+0.29m`) & `5v5 + ball` Bird's-Eye tactical radar |
| 07 | [Coin Metrology & OMR Grader](07-metrology-coins-exam-grader) | `px/mm` Reference Calibration, Ring-vs-Core HSV, Perspective OMR Warp | Egyptian coin sizing/summing (`7` coins, `4.50 EGP`) & skewed bubble-sheet grading (`8/10`, flags `WRONG`/`MULTI`) |
| 08 | [FFT Restoration & Inpainting](08-fft-restoration-inpainting) | 2D DFT Auto-Notch Filter, White Top-Hat Masking, Telea / Navier-Stokes Inpainting | Periodic banding removal (`4` spikes, `20.41 -> 44.45 dB` PSNR) & scratch repair (`36.78` / `37.06 dB`) |
| 09 | [Optical Flow Motion Lab](09-optical-flow-motion-lab) | Sparse Pyramidal Lucas-Kanade (FB Check), Dense Farneback, Quiver / HSV / Heatmap | Dual-mode tracking (`64` moving tracks, `7.75 px/frame`) & dense flow (`2.05 px/frame` mean EPE) |
| 10 | [Stereo Depth & Calibration Lab](10-stereo-depth-calibration-lab) | Zhang's `9x6` Calibration, Sub-Pixel Corners, Undistortion, `StereoSGBM` Metric Depth | Barrel-distortion removal & 3-plane metric depth (`Z = f*B/d`: `1.63m`, `2.6m`, `5.0m`) |

## Quick Start

```bash
git clone https://github.com/ahmedantar866-commits/Computer-Vision-Projects.git
cd Computer-Vision-Projects
pip install -r requirements.txt

# Run any project's standalone demo & asset generator
cd 10-stereo-depth-calibration-lab
python main.py --make-demo
```

To launch the interactive Mini-ISP & HDR web studio:

```bash
cd 04-camera-isp-desert-hdr
streamlit run app.py
```

## Tech Stack
- **Core Vision & Scientific:** Python 3, OpenCV (`cv2`), NumPy, Pillow, Matplotlib
- **Machine Learning & Deep Learning:** PyTorch, Torchvision (`MobileNetV2`), Scikit-Learn (`kNN`)
- **Interactive UI:** Streamlit

## Author
**Ahmed Antar** — Computer Science Engineering, MSA University  
Licensed under the [MIT License](LICENSE).
