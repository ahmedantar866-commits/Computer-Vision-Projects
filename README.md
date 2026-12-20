# CSE381 Computer Vision Portfolio (10 Combined Projects)

A unified Computer Vision and Deep Learning portfolio covering all 18 concepts from the CSE381/CSE5635 Computer Vision catalog (MSA University), combining classical geometry, camera/ISP pipelines, augmented reality, and transfer-learned CNNs.

## Projects Index

| # | Project Folder | Combined Topics | Core Techniques |
| :-: | :--- | :--- | :--- |
| 1 | [01-arabic-doc-isp-ocr](./01-arabic-doc-isp-ocr) | Doc Scanner + Harsh-Light Rectifier + Arabic OCR | Homography, Gray-World WB, CLAHE, PyTorch CNN |
| 2 | [02-smart-city-traffic-parking](./02-smart-city-traffic-parking) | Smart Parking + Cairo Junction Vehicle Counter | MOG2 Background Modeling, Transfer-Learned CNN |
| 3 | [03-agritech-sizer-disease](./03-agritech-sizer-disease) | Fruit Photogrammetric Sizer + Leaf Disease AI | Camera Calibration, GrabCut, kNN vs CNN |
| 4 | [04-camera-isp-desert-hdr](./04-camera-isp-desert-hdr) | Multi-Exposure Desert HDR + Mini-ISP Studio | Demosaic, WB, Gamma, HDR Tone-Mapping, Streamlit |
| 5 | [05-campus-panorama-ar-guide](./05-campus-panorama-ar-guide) | Campus Panorama Stitcher + AR Exhibit Guide | SIFT/ORB, RANSAC Blending, ArUco + `solvePnP` |
| 6 | [06-hough-lanes-sports-view](./06-hough-lanes-sports-view) | Ring-Road Lane Detector + Sports Tactical View | Canny, HoughLinesP, Court Homography |
| 7 | [07-metrology-coins-exam-grader](./07-metrology-coins-exam-grader) | Egyptian Coin Counter + Bubble-Sheet Grader | HoughCircles, Contours, Adaptive Thresholding |
| 8 | [08-deepfake-frame-detector](./08-deepfake-frame-detector) | Deepfake / Face-Swap Frame Detector | Face Detection, CNN Classifier, Occlusion/Grad-CAM |
| 9 | [09-crowd-density-estimator](./09-crowd-density-estimator) | Hajj/Umrah Crowd Density Estimator | Edge Baseline, CNN Density Regression, Heatmap |
| 10 | [10-medical-imaging-screening](./10-medical-imaging-screening) | Medical Imaging Screening Classifier | Transfer Learning CNN, Precision/Recall, Confusion Matrix |

## Quick Setup
```bash
git clone https://github.com/ahmedantar866-commits/Computer-Vision-Projects.git
cd Computer-Vision-Projects
pip install -r requirements.txt
```

## Built with
Python · OpenCV · PyTorch · Torchvision · Scikit-Learn · NumPy · Streamlit  
CSE381 Computer Vision, MSA University
