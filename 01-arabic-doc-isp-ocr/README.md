# 01 — Arabic Document Scanner, Harsh-Light ISP & OCR CNN

End-to-end computer vision and deep learning pipeline combining automatic 4-corner document rectification, outdoor harsh-light ISP correction (Gray-World white balance + LAB luminance CLAHE), connected-component character segmentation, and a PyTorch CNN classifier for Arabic characters.

![Pipeline Demo](assets/demo.gif)

## Result
- **Harsh-Light Recovery:** Improves RMS contrast and reduces shadow clipping on angled outdoor tags and documents.
- **Character Segmentation & Classification:** Automated right-to-left Arabic connected-component extraction paired with a 28-class PyTorch CNN (`ArabicCharCNN` / `MobileNetV2` transfer learning).

## How to run
```bash
git clone https://github.com/ahmedantar866-commits/Computer-Vision-Projects.git
cd Computer-Vision-Projects/01-arabic-doc-isp-ocr
pip install -r ../requirements.txt
python main.py --make-demo
python train.py --data data/ahcd --arch cnn --epochs 10
python main.py --input samples/sample_doc.jpg --weights weights/arabic_cnn.pth
```

## What I learned
Separating geometric homography from luminance-only CLAHE prevented harsh shadow gradients from breaking adaptive thresholding, which directly improved connected-component character segmentation before feeding normalized crops to the CNN.

## Built with
Python · OpenCV · PyTorch · Torchvision · NumPy · Pillow  
CSE381 Computer Vision, MSA University
