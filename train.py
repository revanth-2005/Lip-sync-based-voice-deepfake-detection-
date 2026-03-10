"""
Training script for Multi-Modal Transformer Deepfake Detection
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
from multimodal_model import MultimodalTransformer
from audio_processing import extract_mfcc
from video_processing import extract_lip_features
import os
from tqdm import tqdm

# Configuration
AUDIO_DIM = 13
VIDEO_DIM = 9216
BATCH_SIZE = 16
LEARNING_RATE = 0.001
NUM_EPOCHS = 50
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class DeepfakeDataset(Dataset):
    """
    Dataset for deepfake detection
    Expects directory structure:
    data/
        real/
            video1.mp4
            video2.mp4
            ...
        fake/
            video1.mp4
            video2.mp4
            ...
    """
    
    def __init__(self, data_dir, audio_dim=13, video_dim=9216):
        self.data_dir = data_dir
        self.audio_dim = audio_dim
        self.video_dim = video_dim
        self.samples = []
        
        # Load real videos
        real_dir = os.path.join(data_dir, 'real')
        if os.path.exists(real_dir):
            for video_file in os.listdir(real_dir):
                if video_file.endswith(('.mp4', '.avi', '.mkv')):
                    self.samples.append((os.path.join(real_dir, video_file), 0))
        
        # Load fake videos
        fake_dir = os.path.join(data_dir, 'fake')
        if os.path.exists(fake_dir):
            for video_file in os.listdir(fake_dir):
                if video_file.endswith(('.mp4', '.avi', '.mkv')):
                    self.samples.append((os.path.join(fake_dir, video_file), 1))
        
        print(f"Loaded {len(self.samples)} samples ({len([s for s in self.samples if s[1] == 0])} real, {len([s for s in self.samples if s[1] == 1])} fake)")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        video_path, label = self.samples[idx]
        
        try:
            # Extract features
            audio_features = extract_mfcc(video_path, n_mfcc=self.audio_dim)
            video_features = extract_lip_features(video_path)
            
            # Ensure correct dimensions
            if len(audio_features) != self.audio_dim:
                audio_features = np.resize(audio_features, self.audio_dim)
            if len(video_features) != self.video_dim:
                video_features = np.resize(video_features, self.video_dim)
            
            return (
                torch.FloatTensor(audio_features),
                torch.FloatTensor(video_features),
                torch.LongTensor([label])
            )
        except Exception as e:
            print(f"Error processing {video_path}: {e}")
            # Return dummy data
            return (
                torch.randn(self.audio_dim),
                torch.randn(self.video_dim),
                torch.LongTensor([label])
            )

def train_model(model, train_loader, val_loader, num_epochs, device):
    """Train the model"""
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=5, factor=0.5)
    
    best_val_acc = 0.0
    
    for epoch in range(num_epochs):
        # Training phase
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{num_epochs}')
        for audio, video, labels in pbar:
            audio = audio.to(device)
            video = video.to(device)
            labels = labels.squeeze().to(device)
            
            # Forward pass
            optimizer.zero_grad()
            outputs = model(audio, video)
            loss = criterion(outputs, labels)
            
            # Backward pass
            loss.backward()
            optimizer.step()
            
            # Statistics
            train_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            train_total += labels.size(0)
            train_correct += (predicted == labels).sum().item()
            
            pbar.set_postfix({'loss': f'{loss.item():.4f}', 'acc': f'{100*train_correct/train_total:.2f}%'})
        
        train_acc = 100 * train_correct / train_total
        avg_train_loss = train_loss / len(train_loader)
        
        # Validation phase
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for audio, video, labels in val_loader:
                audio = audio.to(device)
                video = video.to(device)
                labels = labels.squeeze().to(device)
                
                outputs = model(audio, video)
                loss = criterion(outputs, labels)
                
                val_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()
        
        val_acc = 100 * val_correct / val_total
        avg_val_loss = val_loss / len(val_loader)
        
        print(f'\nEpoch {epoch+1}/{num_epochs}:')
        print(f'  Train Loss: {avg_train_loss:.4f}, Train Acc: {train_acc:.2f}%')
        print(f'  Val Loss: {avg_val_loss:.4f}, Val Acc: {val_acc:.2f}%')
        
        # Learning rate scheduling
        scheduler.step(avg_val_loss)
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), 'deepfake_model.pth')
            print(f'  ✓ Saved best model (Val Acc: {val_acc:.2f}%)')
    
    print(f'\nTraining completed! Best validation accuracy: {best_val_acc:.2f}%')

def generate_dummy_data(num_samples=100):
    """Generate dummy training data for demonstration"""
    print("Generating dummy training data...")
    
    os.makedirs('data/real', exist_ok=True)
    os.makedirs('data/fake', exist_ok=True)
    
    # Create dummy dataset in memory
    train_data = []
    for i in range(num_samples):
        audio = torch.randn(AUDIO_DIM)
        video = torch.randn(VIDEO_DIM)
        label = torch.LongTensor([i % 2])  # Alternate between real and fake
        train_data.append((audio, video, label))
    
    return train_data

def train_with_dummy_data():
    """Train model with dummy data for demonstration"""
    print("=" * 60)
    print("Training Multi-Modal Transformer with Dummy Data")
    print("=" * 60)
    
    # Initialize model
    model = MultimodalTransformer(AUDIO_DIM, VIDEO_DIM)
    model = model.to(DEVICE)
    
    print(f"Device: {DEVICE}")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Generate dummy data
    dummy_data = generate_dummy_data(num_samples=200)
    
    # Split into train and validation
    train_size = int(0.8 * len(dummy_data))
    train_data = dummy_data[:train_size]
    val_data = dummy_data[train_size:]
    
    # Create data loaders
    train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=BATCH_SIZE, shuffle=False)
    
    # Train
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    for epoch in range(20):
        model.train()
        total_loss = 0
        correct = 0
        total = 0
        
        for audio, video, labels in train_loader:
            audio = audio.to(DEVICE)
            video = video.to(DEVICE)
            labels = labels.squeeze().to(DEVICE)
            
            optimizer.zero_grad()
            outputs = model(audio, video)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
        
        acc = 100 * correct / total
        print(f"Epoch {epoch+1}/20 - Loss: {total_loss/len(train_loader):.4f}, Accuracy: {acc:.2f}%")
    
    # Save model
    torch.save(model.state_dict(), 'deepfake_model.pth')
    print("\n✓ Model saved to deepfake_model.pth")

if __name__ == '__main__':
    # Check if real dataset exists
    if os.path.exists('data/real') and os.path.exists('data/fake'):
        print("Training with real dataset...")
        
        # Create dataset
        dataset = DeepfakeDataset('data', AUDIO_DIM, VIDEO_DIM)
        
        # Split into train and validation
        train_size = int(0.8 * len(dataset))
        val_size = len(dataset) - train_size
        train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])
        
        # Create data loaders
        train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
        val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
        
        # Initialize model
        model = MultimodalTransformer(AUDIO_DIM, VIDEO_DIM)
        model = model.to(DEVICE)
        
        print(f"Device: {DEVICE}")
        print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
        
        # Train
        train_model(model, train_loader, val_loader, NUM_EPOCHS, DEVICE)
    else:
        print("No dataset found. Training with dummy data for demonstration...")
        train_with_dummy_data()
