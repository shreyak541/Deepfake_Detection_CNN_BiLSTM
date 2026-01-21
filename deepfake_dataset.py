"""  # Module docstring: describes the purpose of this file
DeepfakeDataset: Handles both images and videos for deepfake detection.
- Detects file type (image/video)
- Preprocesses: resize, normalize
- Returns tensor and label
"""
import os
import glob
import random
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image
import cv2

def is_image_file(filename):  # Checks if a file is an image based on its extension
    return filename.lower().endswith(('.jpg', '.jpeg', '.png'))  # Returns True if image

def is_video_file(filename):  # Checks if a file is a video based on its extension
    return filename.lower().endswith(('.mp4', '.avi', '.mov'))  # Returns True if video

class DeepfakeDataset(Dataset):  # Custom dataset class for deepfake detection
    def __init__(self, root_dir, mode='both', T=16, seed=42):  # Constructor for the dataset
        """
        Args:
            root_dir: dataset/ directory containing real/ and fake/
            mode: 'image', 'video', or 'both'
            T: number of frames for video
            seed: random seed for reproducibility
        """
        self.root_dir = root_dir  # Root directory of the dataset
        self.mode = mode  # Mode: 'image', 'video', or 'both'
        self.T = T  # Number of frames to sample from each video
        self.samples = []  # List to store (filepath, label) pairs
        self.label_map = {'real': 0, 'fake': 1}  # Mapping of class names to integer labels
        random.seed(seed)  # Set random seed for reproducibility
        self._gather_samples()  # Populate self.samples with data
        self.transform = transforms.Compose([  # Define preprocessing pipeline
            transforms.Resize((128, 128)),  # Resize images/frames to 128x128
            transforms.ToTensor(),  # Convert images/frames to PyTorch tensors
        ])

    def _gather_samples(self):  # Collects all samples from dataset
        for label_name in ['real', 'fake']:  # Iterate over both classes
            label_dir = os.path.join(self.root_dir, label_name)  # Path to class directory
            if not os.path.isdir(label_dir):  # Skip if directory doesn't exist
                continue
            files = glob.glob(os.path.join(label_dir, '*'))  # List all files in class directory
            for f in files:  # Iterate over each file
                if self.mode == 'image' and not is_image_file(f):  # Skip non-images if mode is image
                    continue
                if self.mode == 'video' and not is_video_file(f):  # Skip non-videos if mode is video
                    continue
                if self.mode == 'both' and not (is_image_file(f) or is_video_file(f)):  # Skip unsupported files
                    continue
                self.samples.append((f, self.label_map[label_name]))  # Add (filepath, label) to samples
        random.shuffle(self.samples)  # Shuffle samples for randomness

    def __len__(self):  # Returns the number of samples in the dataset
        return len(self.samples)

    def __getitem__(self, idx):  # Retrieves a sample by index
        path, label = self.samples[idx]  # Get file path and label
        if is_image_file(path):  # If the file is an image
            img = Image.open(path).convert('RGB')  # Open and convert to RGB
            img = self.transform(img)  # Apply preprocessing
            img = img.unsqueeze(0)  # Add batch dimension: (1, 3, 128, 128)
            return img, label, 'image'  # Return image tensor, label, and type
        elif is_video_file(path):  # If the file is a video
            frames = self._extract_frames(path)  # Extract frames from video
            frames = torch.stack([self.transform(f) for f in frames], dim=0)  # Preprocess and stack frames: (T, 3, 128, 128)
            return frames, label, 'video'  # Return frames tensor, label, and type
        else:
            raise ValueError(f"Unsupported file type: {path}")  # Raise error for unsupported file type

    def _extract_frames(self, video_path):  # Extracts T frames from a video file
        cap = cv2.VideoCapture(video_path)  # Open video file
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))  # Get total number of frames
        indices = self._get_frame_indices(frame_count)  # Get indices of frames to sample
        frames = []  # List to store frames
        for i in indices:  # For each frame index
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)  # Set video position to frame i
            ret, frame = cap.read()  # Read the frame
            if not ret:  # If frame not read successfully, skip
                continue
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)  # Convert BGR to RGB
            frame = Image.fromarray(frame)  # Convert to PIL Image
            frames.append(frame)  # Add frame to list
        cap.release()  # Release video file
        # Pad if not enough frames
        while len(frames) < self.T:  # If fewer than T frames, pad with last frame
            frames.append(frames[-1].copy())
        return frames[:self.T]  # Return exactly T frames

    def _get_frame_indices(self, frame_count):  # Calculates which frame indices to sample
        if frame_count < self.T:  # If not enough frames
            return list(range(frame_count)) + [frame_count-1]*(self.T-frame_count)  # Use all frames, pad with last
        step = frame_count / self.T  # Step size for even sampling
        return [int(i*step) for i in range(self.T)]  # Return evenly spaced indices
