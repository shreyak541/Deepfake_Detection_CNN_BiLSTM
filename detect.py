def infer_image(path):
    img = Image.open(path).convert('RGB')
    img = transform(img)
    img = img.unsqueeze(0)  # (1, 3, 128, 128)
    with torch.no_grad():
        prob = model(img.to(DEVICE), 'image').item()
    return prob
def extract_frames(video_path, T=16):
    cap = cv2.VideoCapture(video_path)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = frame_count / T
    frames = []
    for i in range(T):
        idx = int(i * step)
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret:
            continue
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame = Image.fromarray(frame)
        frames.append(frame)
    cap.release()
    while len(frames) < T:
        frames.append(frames[-1].copy())
    return frames[:T]
def infer_video(path):
    frames = extract_frames(path, T=16)
    frames = torch.stack([transform(f) for f in frames], dim=0)  # (T, 3, 128, 128)
    with torch.no_grad():
        prob = model(frames.to(DEVICE), 'video').item()
    return prob
"""  # Module docstring: describes the purpose of this file
Inference script for Deepfake Detector
Usage:
  python detect.py image.jpg
  python detect.py video.mp4
Outputs real/fake probability.
"""
import sys  # For command-line arguments
import torch  # PyTorch main package
from deepfake_model import DeepfakeDetector  # Import model class
from deepfake_dataset import is_image_file, is_video_file  # Import file type checkers
from torchvision import transforms  # For image preprocessing
from PIL import Image  # For image loading
import cv2  # For video frame extraction

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')  # Select device (GPU if available)

# Preprocessing pipeline for images/frames
transform = transforms.Compose([
    transforms.Resize((128, 128)),  # Resize to 128x128
    transforms.ToTensor(),  # Convert to tensor
])

# Load the trained model
model = DeepfakeDetector(use_lstm=True, T=16)  # Instantiate model
model.load_state_dict(torch.load('deepfake_detector.pth', map_location=DEVICE))  # Load weights
model.eval()  # Set to evaluation mode
model.to(DEVICE)  # Move model to device

def infer_image(path):  # Inference for image files
    img = Image.open(path).convert('RGB')  # Open and convert to RGB
    img = transform(img)  # Preprocess image
    img = img.unsqueeze(0)  # Add batch dimension: (1, 3, 128, 128)
    with torch.no_grad():  # Disable gradient computation
        prob = model(img.to(DEVICE), 'image').item()  # Get fake probability
    return prob  # Return probability

def extract_frames(video_path, T=16):  # Extract T frames from video
    cap = cv2.VideoCapture(video_path)  # Open video file
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))  # Get total number of frames
    step = frame_count / T  # Step size for even sampling
    frames = []  # List to store frames
    for i in range(T):  # For each frame index
        idx = int(i * step)  # Calculate frame index
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)  # Set video position
        ret, frame = cap.read()  # Read frame
        if not ret:  # If frame not read, skip
            continue
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)  # Convert BGR to RGB
        frame = Image.fromarray(frame)  # Convert to PIL Image
        frames.append(frame)  # Add frame to list
    cap.release()  # Release video file
    while len(frames) < T:  # Pad if not enough frames
        frames.append(frames[-1].copy())
    return frames[:T]  # Return exactly T frames

def infer_video(path):  # Inference for video files
    frames = extract_frames(path, T=16)  # Extract frames
    frames = torch.stack([transform(f) for f in frames], dim=0)  # Preprocess and stack: (T, 3, 128, 128)
    with torch.no_grad():  # Disable gradient computation
        prob = model(frames.to(DEVICE), 'video').item()  # Get fake probability
    return prob  # Return probability

if __name__ == '__main__':  # Main entry point
    if len(sys.argv) != 2:  # Check for correct usage
        print("Usage: python detect.py <image_or_video_path>")  # Print usage
        sys.exit(1)  # Exit if incorrect
    path = sys.argv[1]  # Get input path
    if is_image_file(path):  # If input is image
        prob = infer_image(path)  # Run image inference
        print(f"Image probability (fake): {prob:.4f}")  # Print result
    elif is_video_file(path):  # If input is video
        prob = infer_video(path)  # Run video inference
        print(f"Video probability (fake): {prob:.4f}")  # Print result
    else:
        print("Unsupported file type.")  # Print error for unsupported file
