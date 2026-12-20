# 03 — AgriTech Vision: Photogrammetric Produce Sizer & Crop Disease AI

An agricultural computer vision suite combining Photogrammetric Fruit & Produce Sizing (Project 8) with Egyptian Crop Leaf-Disease Classification (Project 13). It measures real-world produce dimensions in centimeters against a calibrated reference object, grades ripeness via HSV color statistics, and benchmarks a classical HSV/texture kNN baseline against a transfer-learned `MobileNetV2` CNN for crop leaf disease diagnosis.

![AgriTech Vision Demo](assets/demo.gif)

## Result
- **Photogrammetric Sizing:** Sub-millimeter relative error against a known reference card on a calibrated plane, plus automated ripeness classification (`Unripe`, `Ripe`, `Overripe`).
- **Classical Baseline vs. Deep Learning:** Compares HSV+GLCM-style texture `kNN` against frozen-backbone `MobileNetV2` transfer learning (`train_compare.py`) and logs the exact accuracy delta.

## How to run
```bash
git clone https://github.com/ahmedantar866-commits/Computer-Vision-Projects.git
cd Computer-Vision-Projects/03-agritech-sizer-disease
pip install -r ../requirements.txt
python main.py --make-demo
python train_compare.py --synthetic --epochs 3
python train_compare.py --data data/plantvillage --epochs 10
```

## What I learned
Comparing hand-crafted color/texture histograms with kNN directly against a pretrained CNN showed why classical features work well for clean produce ripeness grading, whereas subtle foliar lesions require learned convolutional hierarchies.

## Built with
Python · OpenCV · PyTorch · Torchvision · Scikit-Learn · NumPy · Pillow  
CSE381 Computer Vision, MSA University
