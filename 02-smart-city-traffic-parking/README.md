# 02 — Smart City Traffic Counter & Parking Occupancy AI

A hybrid classical-and-deep-learning fixed-camera system combining Smart Parking Occupancy Monitoring (Project 7) and Cairo Junction Vehicle Counting & Classification (Project 16). It uses MOG2 background subtraction with morphological cleanup for real-time vehicle detection, ROI edge/foreground scoring with temporal smoothing for parking bays, centroid line-crossing counting, and a PyTorch transfer-learned CNN (`MobileNetV2`) for 4-class vehicle classification (`car`, `bus`, `truck`, `motorcycle`).

![Smart City Traffic & Parking Demo](assets/demo.gif)

## Result
- **Parking Occupancy Monitoring:** Real-time per-bay occupancy classification with temporal moving-average smoothing and automated occupancy-rate logging (`assets/occupancy_chart.png`).
- **Junction Traffic Counter & Classifier:** MOG2 foreground tracking with virtual line-crossing tallies and a PyTorch `MobileNetV2` vehicle-crop classifier.

## How to run
```bash
git clone https://github.com/ahmedantar866-commits/Computer-Vision-Projects.git
cd Computer-Vision-Projects/02-smart-city-traffic-parking
pip install -r ../requirements.txt
python main.py --make-demo
python train_vehicle_cnn.py --data data/vehicles --epochs 8
python main.py --video data/junction.mp4 --weights weights/vehicle_cnn.pth
```

## What I learned
Combining MOG2 foreground masks with temporal smoothing eliminated single-frame flicker in parking bay states caused by passing shadows, while decoupling detection (MOG2) from classification (CNN crops) kept inference lightweight on CPU.

## Built with
Python · OpenCV · PyTorch · Torchvision · Matplotlib · NumPy · Pillow  
CSE381 Computer Vision, MSA University
