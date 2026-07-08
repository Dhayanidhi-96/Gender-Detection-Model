import cv2
import torch
import torch.nn as nn
from torchvision.models import mobilenet_v2
from torchvision import transforms
from ultralytics import YOLO
import numpy as np
import os

# 1. Configuration - MAKE SURE TO PUT A VIDEO HERE
VIDEO_INPUT_PATH = "data/input_videos/sample.mp4" 
VIDEO_OUTPUT_PATH = "data/output_videos/output.mp4"
GENDER_MODEL_PATH = "weights/gender_model.pth"
YOLO_MODEL_PATH = "weights/yolov8n.pt" # Will download automatically if not present

# Create dummy sample.mp4 check
if not os.path.exists(VIDEO_INPUT_PATH):
    print(f"⚠️ Warning: Please place a video file at {VIDEO_INPUT_PATH} before running!")
    print("Or change VIDEO_INPUT_PATH to point to a valid video.")

# 2. Setup Device and Transforms
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

data_transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# 3. Load YOLOv8 for Person Detection
print("Loading YOLOv8...")
yolo_model = YOLO(YOLO_MODEL_PATH)

# 4. Load MobileNetV2 Gender Model
print("Loading Gender Model...")
gender_model = mobilenet_v2()
gender_model.classifier[1] = nn.Linear(gender_model.last_channel, 2)
try:
    gender_model.load_state_dict(torch.load(GENDER_MODEL_PATH, map_location=device, weights_only=True))
except FileNotFoundError:
    print(f"⚠️ Error: Could not find {GENDER_MODEL_PATH}. Make sure it is in the weights folder.")
gender_model = gender_model.to(device)
gender_model.eval()

# 5. Load OpenCV Face Detector (Haar Cascade is very fast for cropping)
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
classes = ['Female', 'Male']

# 6. Video Processing Loop
print(f"Starting video processing on {VIDEO_INPUT_PATH}...")
cap = cv2.VideoCapture(VIDEO_INPUT_PATH)
if not cap.isOpened():
    print(f"Error: Could not open video file {VIDEO_INPUT_PATH}. Exiting.")
    exit()

# Setup VideoWriter
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = int(cap.get(cv2.CAP_PROP_FPS))
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(VIDEO_OUTPUT_PATH, fourcc, fps, (width, height))

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
        
    # Run YOLO to find people (class 0 is person)
    results = yolo_model(frame, classes=[0], verbose=False) 
    
    for r in results:
        boxes = r.boxes
        for box in boxes:
            # Get bounding box coordinates for the Person
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])
            
            # Crop the person out of the frame
            person_crop = frame[y1:y2, x1:x2]
            if person_crop.size == 0:
                continue
                
            # Convert crop to grayscale for the Face Detector
            gray_crop = cv2.cvtColor(person_crop, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray_crop, scaleFactor=1.1, minNeighbors=4, minSize=(30, 30))
            
            gender_label = "Person"
            color = (0, 255, 255) # Yellow if no face is found
            
            # If a face is found inside the person crop, predict gender!
            if len(faces) > 0:
                # Take the largest face if multiple are found on the same person
                faces = sorted(faces, key=lambda x: x[2]*x[3], reverse=True)
                fx, fy, fw, fh = faces[0]
                
                # Crop just the face
                crop_for_model = person_crop[fy:fy+fh, fx:fx+fw]
            else:
                # Fallback: The face is too small or angled away (like in CCTV footage).
                # We will pass the upper half of the person's body to the model instead.
                h, w, _ = person_crop.shape
                crop_for_model = person_crop[0:max(1, int(h/2)), :] # Upper half

            # Format for MobileNetV2
            crop_rgb = cv2.cvtColor(crop_for_model, cv2.COLOR_BGR2RGB)
            input_tensor = data_transform(crop_rgb).unsqueeze(0).to(device)
            
            with torch.no_grad():
                output = gender_model(input_tensor)
                _, predicted = torch.max(output, 1)
                gender_index = predicted.item()
                gender_label = classes[gender_index]
                
                if gender_label == 'Male':
                    color = (255, 0, 0) # Blue for Male
                else:
                    color = (255, 105, 180) # Pink for Female
            
            # Draw bounding box and label on the ORIGINAL full frame
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, f"{gender_label} {conf:.2f}", (x1, y1 - 10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    # Write the frame to the output video
    out.write(frame)
    
    # Display the frame as it processes
    cv2.imshow('Gender Detection', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        print("Processing interrupted by user.")
        break

cap.release()
out.release()
cv2.destroyAllWindows()
print(f"Finished! Video saved to {VIDEO_OUTPUT_PATH}")
