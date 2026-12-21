# 08 — Frequency-Domain FFT Restoration & Photo Inpainting

Classical image-restoration pipeline covering both frequency-domain filtering and spatial defect reconstruction. The FFT module transforms an image with severe diagonal periodic banding into the 2D DFT spectrum, automatically locates off-axis spectral impulse spikes via local median-excess suppression (preserving DC and cardinal building harmonics), applies smooth Gaussian notch-reject masks, and recovers the clean image. The spatial module repairs scratched and stamped archival photos using both **Telea Fast Marching** and **Navier-Stokes** inpainting and evaluates PSNR objectively.

![FFT Restoration & Inpainting Demo](assets/demo.gif)

## Result
- **2D FFT Auto-Notch Filtering (`assets/fft_restoration.png`):** Automatically detects conjugate spectral spike pairs outside the cardinal axes, punches targeted Gaussian notches, and restores sharp architectural detail with substantial PSNR gain.
- **Archival Scratch & Stamp Inpainting (`assets/inpaint_comparison.png`):** Demonstrates both automatic bright-scratch top-hat localization and masked reconstruction comparing `cv2.INPAINT_TELEA` against `cv2.INPAINT_NS`.

## How to run
```bash
git clone https://github.com/ahmedantar866-commits/Computer-Vision-Projects.git
cd Computer-Vision-Projects/08-fft-restoration-inpainting
pip install -r ../requirements.txt
python main.py --make-demo
```

## What I learned
Excluding a narrow band along the `u = 0` and `v = 0` frequency axes before spike detection prevents the notch filter from erasing sharp vertical and horizontal architectural edges, while using a local median baseline isolates narrow impulse spikes without distorting low-frequency contrast.

## Built with
Python · OpenCV · NumPy · Pillow  
CSE381 Computer Vision, MSA University
