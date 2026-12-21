# Computer Vision Projects Portfolio

A collection of **10 end-to-end classical Computer Vision projects** built with Python, OpenCV, NumPy, and Pillow for **CSE381 Computer Vision (MSA University)**. Every project includes clean modular source code, automated synthetic benchmarks with quantitative metrics, visual comparison outputs, and animated demo GIFs — runnable offline in a single command.

## Projects

| # | Project | Core Techniques | Key Highlights |
|---|---|---|---|
| 01 | [Arabic Document ISP & OCR](01-arabic-doc-isp-ocr) | Sauvola / Adaptive Thresholding, Deskew, Morphology | Cleans shadowed, skewed Arabic document scans for downstream OCR |
| 02 | [Smart City Traffic & Parking](02-smart-city-traffic-parking) | Background Subtraction, Centroid Tracking, ROI Occupancy | Vehicle counting and automated parking-slot availability monitoring |
| 03 | [AgriTech Sizer & Disease Detector](03-agritech-sizer-disease) | HSV Segmentation, Reference Calibration, Area Grading | Measures produce size and quantifies leaf/fruit defect ratios |
| 04 | [Camera ISP & Desert HDR](04-camera-isp-desert-hdr) | White Balance, Gamma/Tone Mapping, Mertens/Exposure Fusion | Recovers high-dynamic-range detail (`110.4x` ratio) across harsh lighting |
| 05 | [Campus Panorama & AR Guide](05-campus-panorama-ar-guide) | Feature Matching, RANSAC Homography, `solvePnP` 3D Pose | Feather-blended multi-view panorama (`79–87%` inliers) & 3D AR plaque overlay |
| 06 | [Hough Lanes & Sports View](06-hough-lanes-sports-view) | Canny, `HoughLinesP`, Homography Bird's-Eye View | Smoothed highway lane offset (`-0.19m` to `+0.29m`) & football tactical radar |
| 07 | [Coin Metrology & OMR Grader](07-metrology-coins-exam-grader) | Reference Scaling (`px/mm`), HSV Ring Classification, OMR Warp | Egyptian coin sizing/summing (`4.50 EGP`) & skewed bubble-sheet auto-grading |
| 08 | [FFT Restoration & Inpainting](08-fft-restoration-inpainting) | 2D DFT Auto-Notch Filter, White Top-Hat, Telea / Navier-Stokes | Removes periodic banding (`20.41 -> 44.45 dB` PSNR) & repairs archival scratches |
| 09 | [Optical Flow Motion Lab](09-optical-flow-motion-lab) | Sparse Lucas-Kanade (FB Check), Dense Farneback, Quiver / HSV | Dual-mode motion tracking with ground-truth End-Point Error (`2.05 px/frame`) |
| 10 | [Stereo Depth & Calibration Lab](10-stereo-depth-calibration-lab) | Zhang's Calibration, Undistortion, `StereoSGBM` Metric Depth | Sub-pixel `9x6` calibration, barrel correction, & 3-plane metric depth (`Z = fB/d`) |

## Quick Start

```bash
git clone https://github.com/ahmedantar866-commits/Computer-Vision-Projects.git
cd Computer-Vision-Projects
pip install -r requirements.txt

# Run any project's standalone benchmark and demo GIF generator
cd 10-stereo-depth-calibration-lab
python main.py --make-demo
```

## Tech Stack
- **Language:** Python 3
- **Core Libraries:** OpenCV (`cv2`), NumPy, Pillow (PIL)
- **Concepts Covered:** Image Signal Processing (ISP), Color Spaces, Morphology, Frequency Domain (2D FFT), Feature Geometry & Homography, Camera Calibration & 3D Stereo Depth, Optical Flow, Document Metrology, and Classical Inpainting

## Author
**Ahmed Antar** — Computer Science Engineering, MSA University  
Licensed under the [MIT License](LICENSE).
