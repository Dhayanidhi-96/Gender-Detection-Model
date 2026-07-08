# Gender Detection Video Pipeline

This project is a computer vision pipeline that detects people in a video and classifies their gender using a custom-trained MobileNetV2 model and YOLOv8.

## How it Works
1. **Person Detection**: Uses Ultralytics YOLOv8 to detect full bodies in a video frame.
2. **Face/Body Cropping**: Uses OpenCV Haar Cascades to attempt face detection on the cropped person. If a face is not clearly visible (e.g., CCTV footage), it falls back to analyzing the upper torso.
3. **Gender Classification**: Passes the crop through a PyTorch MobileNetV2 model (trained on the CelebA dataset via transfer learning) to predict Male or Female.
4. **Annotation**: Draws color-coded bounding boxes (Blue for Male, Pink for Female) on the original video.

## Repository Structure
```text
├── data/
│   ├── input_videos/       # Place your raw videos here (sample.mp4)
│   └── output_videos/      # Processed videos are saved here
├── notebooks/
│   └── train_gender_model.ipynb # Google Colab notebook for training the model
├── scripts/
│   └── predict_video.py    # Main inference script
├── weights/
│   ├── yolov8n.pt          # YOLOv8 weights (auto-downloads on first run)
│   └── gender_model.pth    # Custom trained MobileNet weights (Download required)
├── requirements.txt        # Python dependencies
└── README.md
```

## Setup & Installation
1. Clone this repository:
   ```bash
   git clone https://github.com/Dhayanidhi-96/Gender-Detection-Model.git
   cd Gender-Detection-Model
   ```
2. Set up a virtual environment and install dependencies:
   ```bash
   uv venv
   uv pip install -r requirements.txt
   ```
3. **Download Model Weights**: 
   The `gender_model.pth` file is too large for GitHub. You must place your trained `.pth` file inside the `weights/` folder before running the script.

## Usage
1. Place a video named `sample.mp4` into `data/input_videos/`.
2. Run the prediction script:
   ```bash
   python scripts/predict_video.py
   ```
3. The processed video will be saved to `data/output_videos/output.mp4`.
