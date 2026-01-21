# Universal Deepfake Detector

A deep learning-based system for detecting deepfakes in both images and videos using a hybrid CNN-LSTM architecture. This project implements a unified approach that can process single images or video sequences to identify manipulated media content.

## 🎯 Project Overview

With the proliferation of deepfake technology, detecting manipulated media has become critical. This project presents a **Universal Deepfake Detector** that:

- **Handles Multiple Input Types**: Works with both static images and video files
- **Hybrid Architecture**: Combines CNN for feature extraction with Bi-LSTM for temporal analysis
- **Unified Model**: Single model handles both image and video inputs seamlessly
- **Production-Ready**: Includes training, evaluation, and inference scripts

## 🏗️ Architecture

### Model Components

1. **CNN Backbone** (`CNNBackbone`)
   - 3 convolutional blocks (3→32→64→128 channels)
   - ReLU activations and max pooling for downsampling
   - Fully connected layers (128×16×16 → 512)
   - Dropout (0.5) for regularization
   - Outputs 512-dimensional feature embeddings

2. **Bi-LSTM Module** (for videos only)
   - 2-layer bidirectional LSTM
   - Input size: 512 (CNN embeddings)
   - Hidden size: 256 per direction
   - Processes temporal sequences of frame features

3. **Classifier Head**
   - **For Images**: Linear layers (512 → 128 → 1)
   - **For Videos**: Linear layers (512 → 128 → 1) using LSTM final hidden states
   - Sigmoid activation for binary probability output
   - Dropout (0.5) for regularization

### Processing Pipeline

#### Image Detection
```
Input Image (3×128×128) → CNN Backbone → Feature Vector (512) → Classifier → Probability
```

#### Video Detection
```
Video Frames (T×3×128×128) → CNN Backbone (per frame) → Frame Embeddings (T×512) 
→ Bi-LSTM → Concatenated Hidden States (512) → Classifier → Probability
```

## 📁 Project Structure

```
Deepfake Detection/
│
├── deepfake_model.py                    # Model architecture (CNN + LSTM)
├── deepfake_dataset.py                  # Custom dataset loader for images/videos
├── evaluate.py                          # Evaluation metrics computation
├── evaluation_metrics.py                # Additional evaluation utilities
├── detect.py                            # Inference script for detection
├── requirements.txt                     # Python dependencies
├── deepfake_detector.pth                # Trained model weights (saved after training)
├── train_deepfake.ipynb                 # Main training notebook (PRIMARY)
├── .gitignore                           # Git ignore rules
├── README.md                            # This file
│
└── dataset/                             # Dataset directory (not in repo)
    ├── real/                            # Real (authentic) images/videos
    │   ├── *.jpg, *.png                 # Real images
    │   └── *.mp4, *.avi                 # Real videos
    └── fake/                            # Fake (deepfake) images/videos
        ├── *.jpg, *.png                 # Fake images
        └── *.mp4, *.avi                 # Fake videos
```

**Note:** The project uses `train_deepfake.ipynb` as the primary training interface for an interactive, visual training experience.

## 🚀 Getting Started

### Prerequisites

- Python 3.7+
- CUDA-compatible GPU (recommended for training)
- Webcam or video files for testing

### Installation

1. Clone the repository:
```bash
git clone https://github.com/shreyak541/Deepfake_Detection_CNN_BiLSTM.git
cd "Deepfake Detection"
```

2. Create a virtual environment (recommended):
```powershell
# Windows (PowerShell)
python -m venv venv
.\venv\Scripts\Activate.ps1
```

```bash
# macOS/Linux
python3 -m venv venv
source venv/bin/activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

**Key packages installed:**
- `torch` (>=2.0.0) - PyTorch deep learning framework
- `torchvision` (>=0.15.0) - Image transformations and utilities
- `opencv-python` (>=4.8.0) - Video frame extraction
- `scikit-learn` (>=1.3.0) - Evaluation metrics
- `Pillow` (>=10.0.0) - Image processing
- `jupyter` - Jupyter notebook support
- `matplotlib`, `seaborn` - Visualization
- `numpy` - Numerical operations

### Dataset Preparation

Organize your dataset in the following structure:

```
dataset/
├── real/
│   ├── image1.jpg
│   ├── image2.png
│   ├── video1.mp4
│   └── ...
└── fake/
    ├── fake_image1.jpg
    ├── fake_image2.png
    ├── fake_video1.mp4
    └── ...
```

**Supported formats:**
- Images: `.jpg`, `.jpeg`, `.png`
- Videos: `.mp4`, `.avi`, `.mov`

## 🎓 Training

### Training the Model

**Jupyter Notebook (Recommended)**
```powershell
jupyter notebook train_deepfake.ipynb
```
Open the notebook and run all cells sequentially. The notebook provides:
- Interactive training visualization
- Real-time metrics plotting
- Step-by-step explanations
- Easy parameter tuning

### Configuration Parameters

Edit the `config` dictionary in `train_deepfake.ipynb` to customize training:

```python
config = {
    'data_dir': 'dataset',       # Dataset directory path
    'mode': 'both',              # 'image', 'video', or 'both'
    'T': 16,                     # Number of frames per video
    'batch_size': 8,             # Batch size for training
    'lr': 1e-4,                  # Learning rate (Adam optimizer)
    'epochs': 30,                # Maximum number of epochs
    'patience': 5,               # Early stopping patience
}
```

### Training Features

- **80/20 Train-Val Split**: Automatic dataset splitting
- **Early Stopping**: Stops when validation loss plateaus (configurable patience)
- **GPU Support**: Automatically uses CUDA if available
- **Reproducibility**: Fixed random seed (SEED=42)
- **Progress Monitoring**: Real-time loss tracking per batch and epoch
- **Best Model Saving**: Saves model with lowest validation loss

### Training Output

```
Epoch 1/30 - Training started...
  Batch 10/50 - Loss: 0.6234
  Batch 20/50 - Loss: 0.5891
  ...
Epoch 1/30 - Train Loss: 0.5234 - Val Loss: 0.4891
...
Training complete. Best model saved as deepfake_detector.pth.
```

## 🔍 Detection & Inference

### Detecting Deepfakes

Run inference on a single image or video:

```powershell
# For images
python detect.py "dataset/fake/fake_image.jpg"
python detect.py "path/to/image.png"

# For videos
python detect.py "dataset/real/video.mp4"
python detect.py "path/to/video.avi"
```

**Example:**
```powershell
python detect.py "dataset/fake/fake_68146.jpg"
# Output: Image probability (fake): 0.8234
```

### Output Interpretation

The script outputs a probability score (0.0 to 1.0):

```
Image probability (fake): 0.8234
```

- **Score < 0.5**: Likely REAL (authentic)
- **Score > 0.5**: Likely FAKE (deepfake)
- **Score ≈ 0.0**: Very confident it's real
- **Score ≈ 1.0**: Very confident it's fake

### How Detection Works

1. **Image Input**: 
   - Loads and resizes to 128×128
   - Passes through CNN
   - Outputs fake probability

2. **Video Input**:
   - Extracts 16 evenly-spaced frames
   - Processes each frame through CNN
   - Aggregates features via Bi-LSTM
   - Outputs fake probability

## 📊 Evaluation

### Computing Metrics

The `evaluate.py` module provides comprehensive metrics:

```python
from evaluate import compute_metrics, evaluate

# For validation results from training
img_metrics, vid_metrics, all_metrics = evaluate(val_preds, val_labels, val_types)
```

### Evaluation Metrics

The system reports:

- **Accuracy**: Overall correctness
- **Precision**: True positives / (True positives + False positives)
- **Recall**: True positives / (True positives + False negatives)
- **F1 Score**: Harmonic mean of precision and recall
- **ROC AUC**: Area under the receiver operating characteristic curve

Metrics are computed separately for:
- Image samples only
- Video samples only
- Combined (all samples)

## 🧪 Technical Details

### Model Architecture Details

**CNN Backbone:**
```
Conv2d(3→32, kernel=3, padding=1) → ReLU → MaxPool2d(2)
→ Conv2d(32→64, kernel=3, padding=1) → ReLU → MaxPool2d(2)
→ Conv2d(64→128, kernel=3, padding=1) → ReLU → MaxPool2d(2)
→ Flatten → Linear(128*16*16→512) → ReLU → Dropout(0.5)
```

**Bi-LSTM (Videos):**
```
Input: (batch, T=16, 512)
LSTM: 2 layers, 256 hidden units, bidirectional
Output: Concatenated final hidden states from both directions (512)
```

### Data Preprocessing

- **Image Resizing**: All inputs resized to 128×128 pixels
- **Normalization**: Converted to tensors (0-1 range)
- **Video Frame Sampling**: Uniformly samples T=16 frames from videos
- **Frame Padding**: Videos with <16 frames are padded with the last frame

### Loss Function

Binary Cross-Entropy Loss (BCELoss) for binary classification:
```
BCE = -[y*log(p) + (1-y)*log(1-p)]
```
where `y` is the true label (0=real, 1=fake) and `p` is predicted probability.

### Optimizer

Adam optimizer with learning rate 1e-4 (0.0001) for adaptive learning rate optimization.

## 🔧 Customization

### Training on Different Modes

**Image-only training:**
```python
config['mode'] = 'image'
model = DeepfakeDetector(use_lstm=False)
```

**Video-only training:**
```python
config['mode'] = 'video'
model = DeepfakeDetector(use_lstm=True)
```

**Mixed training (recommended):**
```python
config['mode'] = 'both'
model = DeepfakeDetector(use_lstm=True)
```

### Adjusting Frame Count

For videos, modify the number of frames extracted:

```python
config['T'] = 32  # Use 32 frames instead of 16
```

Higher values capture more temporal information but increase computation time.

## 📈 Performance Tips

1. **GPU Acceleration**: Use CUDA-enabled GPU for 10-100× faster training
2. **Batch Size**: Increase if you have more GPU memory (improves speed)
3. **Data Augmentation**: Add to `deepfake_dataset.py` for better generalization
4. **Transfer Learning**: Use pretrained CNN backbones (ResNet, EfficientNet)
5. **Ensemble Methods**: Combine multiple models for improved accuracy

## 🛠️ Troubleshooting

### Common Issues

**Issue**: `RuntimeError: CUDA out of memory`
- **Solution**: Reduce `batch_size` in config or use smaller image size

**Issue**: `FileNotFoundError: deepfake_detector.pth`
- **Solution**: Train the model first using `train_deepfake.ipynb`

**Issue**: Video frame extraction fails
- **Solution**: Ensure OpenCV is properly installed and video codec is supported

**Issue**: Poor model performance
- **Solution**: 
  - Increase training data
  - Train for more epochs
  - Adjust learning rate
  - Check dataset balance (equal real/fake samples)

## 📝 Code Files Description

### Core Files (Required)

#### `deepfake_model.py`
Defines the neural network architecture with `CNNBackbone` and `DeepfakeDetector` classes. Contains the CNN feature extractor and optional Bi-LSTM for temporal video processing.

#### `deepfake_dataset.py`
Custom PyTorch Dataset for loading images and videos, with automatic file type detection and preprocessing. Handles frame extraction from videos and image preprocessing.

#### `evaluate.py`
Evaluation functions for computing classification metrics (accuracy, precision, recall, F1, ROC-AUC) on predictions. Used by training notebook.

#### `evaluation_metrics.py`
Additional evaluation utilities and metrics computation functions.

#### `detect.py`
Command-line inference tool for detecting deepfakes in new images or videos. Loads trained model and outputs probability scores.

### Training Files

#### `train_deepfake.ipynb` ⭐ (Primary)
Main Jupyter notebook for training the model. Includes:
- Interactive training with visualization
- Real-time loss/metrics plotting  
- Detailed explanations and comments
- Easy experimentation

### Configuration Files

#### `requirements.txt`
Python package dependencies with version specifications.

#### `.gitignore`
Specifies files/folders to exclude from Git version control (datasets, models, cache files, etc.).

## 🎯 Use Cases

- **Content Moderation**: Automatically flag potentially manipulated media
- **Journalism**: Verify authenticity of submitted images/videos
- **Social Media**: Detect and label deepfake content
- **Forensics**: Aid in digital media authentication
- **Research**: Benchmark deepfake detection algorithms

## ⚠️ Limitations

1. **Domain Shift**: Model may not generalize to new deepfake generation methods
2. **Quality Dependence**: Performance degrades on low-resolution or compressed media
3. **Adversarial Attacks**: Sophisticated adversarial perturbations can fool the detector
4. **Computational Cost**: Video processing requires significant compute resources
5. **Dataset Bias**: Performance depends on training data diversity

## 🔮 Future Enhancements

- [ ] Add attention mechanisms for better temporal modeling
- [ ] Implement multi-scale CNN features
- [ ] Support real-time webcam detection
- [ ] Add explainability (visualize important regions)
- [ ] Transfer learning from pretrained models
- [ ] Mobile deployment optimization
- [ ] Web API for cloud-based detection

## 📚 References

- **DeepFakes Detection**: [FaceForensics++](https://github.com/ondyari/FaceForensics)
- **CNN Architectures**: [ResNet](https://arxiv.org/abs/1512.03385), [EfficientNet](https://arxiv.org/abs/1905.11946)
- **LSTM Networks**: [Understanding LSTM Networks](https://colah.github.io/posts/2015-08-Understanding-LSTMs/)
- **Deepfake Detection Survey**: [Deep Learning for Deepfakes](https://arxiv.org/abs/2004.11138)

## 📄 License

This project is available for educational and research purposes.

## 👥 Contributing

Contributions are welcome! Areas for improvement:
- Better model architectures
- Additional evaluation metrics
- Data augmentation techniques
- Real-time detection optimization
- Documentation improvements

## 📧 Contact

For questions or issues, please open an issue in the repository or contact the project maintainer.

---

**Note**: This system is designed for research and educational purposes. Always consider ethical implications when working with deepfake detection technology.
