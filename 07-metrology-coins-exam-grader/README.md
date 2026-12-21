# 07 — Coin Metrology Counter & Skewed OMR Exam Grader

Combines calibrated visual metrology with document-vision grading. The coin module calibrates scale (`px/mm`) against a standard ID-1 reference card (`85.6 mm`), segments circular coins, measures each coin's physical diameter in millimeters, classifies Egyptian denominations (`1.00 EGP` bi-metallic, `0.50 EGP` brass, `0.25 EGP` silver) using outer-ring vs. inner-core HSV signatures plus diameter matching, and totals the wallet value. The OMR grader detects and rectifies tilted bubble sheets via perspective homography, measures inner-bubble fill ratios, grades against an answer key, and flags wrong, blank, or double-marked responses.

![Coin Metrology & OMR Grader Demo](assets/demo.gif)

## Result
- **Coin Metrology (`assets/coins_graded.png`):** Recovers coin diameters in `mm` against a reference plane and totals the exact denomination sum (`4.50 EGP` on the synthetic benchmark). Note: nominal reference diameters (`25.0`, `23.0`, `21.0 mm`) are configurable in `src/coins.py` to match any coin series.
- **Automated OMR Exam Grader (`assets/omr_graded.png`):** Rectifies tilted/skewed sheets cleanly and flags `CORRECT`, `WRONG`, `BLANK`, and `MULTI` (double-marked) answers with visual overlays.

## How to run
```bash
git clone https://github.com/ahmedantar866-commits/Computer-Vision-Projects.git
cd Computer-Vision-Projects/07-metrology-coins-exam-grader
pip install -r ../requirements.txt
python main.py --make-demo
```

## What I learned
Masking out the bright calibration card before contour extraction eliminates false positives on light silver coins, and sampling strictly inside the inner radius of each OMR bubble prevents the printed circle border from skewing fill-ratio scores.

## Built with
Python · OpenCV · NumPy · Pillow  
CSE381 Computer Vision, MSA University
