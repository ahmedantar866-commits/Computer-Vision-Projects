# 10 — Camera Calibration & Stereo Depth Estimation Lab

Completes the 10-project classical Computer Vision portfolio with 3D geometric perception. The calibration module renders multi-pose views of a `9x6` planar checkerboard under known radial barrel distortion (`k1`, `k2`), detects sub-pixel corners, solves **Zhang's camera calibration** (`cv2.calibrateCamera`), reports recovered intrinsics and RMS reprojection error, and verifies undistortion visually against a straight reference grid. The stereo module computes dense rectified disparity via **Semi-Global Block Matching (`StereoSGBM`)**, converts disparity to metric depth (`Z = f * B / d`), and measures **Mean Absolute Error (MAE)** against known 3D depth planes.

![Camera Calibration & Stereo Depth Demo](assets/demo.gif)

## Result
- **Camera Calibration (`assets/calibration.png`):** Recovers focal length `(fx, fy)`, principal point `(cx, cy)`, and radial distortion coefficients from 8 tilted checkerboard views with sub-pixel RMS reprojection error, flattening curved edges back onto straight grid lines.
- **Stereo Metric Depth (`assets/depth_comparison.png`):** Recovers three textured depth planes (`5.0 m` background wall, `2.6 m` mid-ground crate, and `1.63 m` foreground signboard) with centimeter-scale accuracy inside valid matching regions.

## How to run
```bash
git clone https://github.com/ahmedantar866-commits/Computer-Vision-Projects.git
cd Computer-Vision-Projects/10-stereo-depth-calibration-lab
pip install -r ../requirements.txt
python main.py --make-demo
```

## What I learned
`StereoSGBM` relies on distinct local texture and cannot match pixels inside the leftmost `numDisparities` margin of the reference image. Evaluating depth error strictly inside unoccluded, textured plane interiors separates algorithmic depth precision from expected boundary occlusion regions.

## Built with
Python · OpenCV · NumPy · Pillow  
CSE381 Computer Vision, MSA University
