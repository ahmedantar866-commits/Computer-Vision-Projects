# 06 — Highway Lane Detector & Sports Bird's-Eye Tactical View

Combines classical geometric vision for road-safety perception and sports analytics. The lane pipeline applies trapezoidal ROI masking, Canny edges, probabilistic Hough segments (`HoughLinesP`), length-weighted robust linear fitting (`x = a*y + b`), temporal smoothing, and metric lateral-offset estimation. The sports module estimates a broadcast-to-pitch planar homography, warps video frames to a canonical top-down Bird's-Eye View, detects both teams and the match ball via HSV segmentation, and renders a live tactical radar with ball trail history.

![Lanes & Sports Tactical View Demo](assets/demo.gif)

## Result
- **Highway Lane Detection (`assets/lanes_output.png`):** Tracks left/right lane boundaries smoothly across curved frames and computes real-time lateral lane-center offset in meters (assuming standard 3.7 m lane width).
- **Sports Tactical Radar (`assets/sports_bev.png`):** Projects angled broadcast views onto a flat 2D pitch plane using planar homography and tracks player positions plus the match ball trajectory end-to-end.

## How to run
```bash
git clone https://github.com/ahmedantar866-commits/Computer-Vision-Projects.git
cd Computer-Vision-Projects/06-hough-lanes-sports-view
pip install -r ../requirements.txt
python main.py --make-demo
```

## What I learned
Parameterizing lane lines as `x = a*y + b` instead of `y = m*x + b` avoids infinite-slope instability on near-vertical highway markings, while filtering out short Hough segments and weighting by segment length stabilizes predictions on dashed lines.

## Built with
Python · OpenCV · NumPy · Pillow  
CSE381 Computer Vision, MSA University
