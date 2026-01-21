"""  # Module docstring: describes the purpose of this file
DeepfakeDetector: CNN backbone (shared), optional Bi-LSTM for video, shared classifier head.
- Image: CNN → classifier
- Video: CNN (per frame) → Bi-LSTM → classifier
"""
import torch  # PyTorch main package
import torch.nn as nn  # Neural network module from PyTorch

class CNNBackbone(nn.Module):  # Defines the CNN feature extractor
    def __init__(self):  # Constructor for CNNBackbone
        super().__init__()  # Call parent constructor
        self.features = nn.Sequential(  # Sequential container for convolutional layers
            nn.Conv2d(3, 32, 3, padding=1),  # Conv layer: 3 input channels, 32 output, 3x3 kernel
            nn.ReLU(),  # Activation function
            nn.MaxPool2d(2),  # Downsample by 2
            nn.Conv2d(32, 64, 3, padding=1),  # Conv: 32→64 channels
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1),  # Conv: 64→128 channels
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),  # Flatten to vector
        )
        self.fc = nn.Sequential(  # Fully connected layers after convs
            nn.Linear(128 * 16 * 16, 512),  # Linear layer: input size matches flattened conv output
            nn.ReLU(),
            nn.Dropout(0.5),  # Dropout for regularization
        )

    def forward(self, x):  # Forward pass for CNNBackbone
        x = self.features(x)  # Pass through conv layers
        x = self.fc(x)  # Pass through fully connected layers
        return x  # (batch, 512) feature vector

class DeepfakeDetector(nn.Module):  # Main model class
    def __init__(self, use_lstm=True, T=16):  # Constructor
        super().__init__()  # Call parent constructor
        self.cnn = CNNBackbone()  # Instantiate CNN backbone
        self.use_lstm = use_lstm  # Whether to use LSTM for video
        self.T = T  # Number of frames for video
        if use_lstm:  # If using LSTM for video
            self.lstm = nn.LSTM(  # Bi-directional LSTM
                input_size=512,  # Input size matches CNN output
                hidden_size=256,  # LSTM hidden size
                num_layers=2,  # Number of LSTM layers
                batch_first=True,  # Batch dimension first
                bidirectional=True  # Use bidirectional LSTM
            )
            self.classifier = nn.Sequential(  # Classifier for video
                nn.Linear(256*2, 128),  # Input: concat of both LSTM directions
                nn.ReLU(),
                nn.Dropout(0.5),
                nn.Linear(128, 1),
                nn.Sigmoid()  # Output probability
            )
        else:  # For images (no LSTM)
            self.classifier = nn.Sequential(  # Classifier for image
                nn.Linear(512, 128),
                nn.ReLU(),
                nn.Dropout(0.5),
                nn.Linear(128, 1),
                nn.Sigmoid()
            )

    def forward(self, x, input_type):  # Forward pass for DeepfakeDetector
        if input_type == 'image':  # If input is an image
            # x: (1, 3, 128, 128)
            x = x.squeeze(0)  # Remove batch dimension: (3, 128, 128)
            emb = self.cnn(x.unsqueeze(0))  # Pass through CNN, restore batch dim: (1, 512)
            out = self.classifier(emb)  # Classify
            return out.squeeze(0)  # Return scalar probability
        elif input_type == 'video':  # If input is a video
            # x: (T, 3, 128, 128)
            T = x.shape[0]  # Number of frames
            embs = []  # List to store frame embeddings
            for i in range(T):  # For each frame
                emb = self.cnn(x[i].unsqueeze(0))  # Get CNN embedding for frame
                embs.append(emb)
            embs = torch.stack(embs, dim=1).squeeze(0)  # Stack to (T, 512)
            lstm_out, (h_n, c_n) = self.lstm(embs.unsqueeze(0))  # Pass through LSTM: (1, T, 512)
            final_hidden = torch.cat([h_n[-2], h_n[-1]], dim=-1)  # Concatenate last hidden states from both directions
            out = self.classifier(final_hidden)  # Classify
            return out.squeeze(0)  # Return scalar probability
        else:
            raise ValueError("input_type must be 'image' or 'video'")  # Error for invalid input type
