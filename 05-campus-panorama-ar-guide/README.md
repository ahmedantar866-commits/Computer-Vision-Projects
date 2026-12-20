# 05 — Campus Panorama Stitcher & AR Exhibit Guide

Combines N-image panorama stitching (Project 3) with a marker-based Augmented Reality campus exhibit guide (Project 12). The stitcher uses SIFT/ORB feature extraction, Lowe's ratio test, RANSAC homography chaining anchored on the center frame, and distance-transform feather blending across 3 overlapping views. The AR guide detects a custom asymmetric planar marker, solves 3D camera pose via `solvePnP`, and projects 3D coordinate axes plus a floating exhibit info plaque anchored in real time.

![Panorama & AR Guide Demo](assets/demo.gif)

## Result
- **3-Image Campus Panorama:** Seamless multi-frame feather-blended stitching anchored on the center image (`assets/panorama.jpg`) with verified RANSAC inlier logging (`assets/matches.jpg`).
- **Marker-Based AR Pose Estimation:** Accurate 6-DoF planar tracking with asymmetric orientation disambiguation, `solvePnP` pose recovery, and projected 3D HUD overlay.

## How to run
```bash
git clone https://github.com/ahmedantar866-commits/Computer-Vision-Projects.git
cd Computer-Vision-Projects/05-campus-panorama-ar-guide
pip install -r ../requirements.txt
python main.py --make-demo
```

## What I learned
Anchoring homography chaining on the center frame cuts maximum projective distortion roughly in half compared to chaining left-to-right, and an asymmetric orientation bit on planar markers prevents 90-degree flip ambiguities during `solvePnP` tracking.

## Built with
Python · OpenCV · NumPy · Pillow  
CSE381 Computer Vision, MSA University
