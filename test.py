"""
Test script for the trained model
"""

import torch
from multimodal_model import MultimodalTransformer
from audio_processing import extract_mfcc
from video_processing import extract_lip_features
import sys

AUDIO_DIM = 13
VIDEO_DIM = 9216

def test_video(video_path, model_path='deepfake_model.pth'):
    """
    Test a single video file
    
    Args:
        video_path: Path to video file
        model_path: Path to trained model
    """
    print("=" * 60)
    print("DeepGuard AI - Deepfake Detection Test")
    print("=" * 60)
    
    # Load model
    print(f"\nLoading model from {model_path}...")
    model = MultimodalTransformer(AUDIO_DIM, VIDEO_DIM)
    try:
        model.load_state_dict(torch.load(model_path, map_location=torch.device('cpu')))
        model.eval()
        print("✓ Model loaded successfully")
    except Exception as e:
        print(f"✗ Error loading model: {e}")
        return
    
    # Extract features
    print(f"\nAnalyzing video: {video_path}")
    print("Extracting audio features (MFCCs)...")
    audio_features = extract_mfcc(video_path, n_mfcc=AUDIO_DIM)
    
    print("Extracting visual features (lip region)...")
    video_features = extract_lip_features(video_path)
    
    # Convert to tensors
    audio_tensor = torch.FloatTensor(audio_features).unsqueeze(0)
    video_tensor = torch.FloatTensor(video_features).unsqueeze(0)
    
    # Run inference
    print("\nRunning transformer inference...")
    with torch.no_grad():
        output = model(audio_tensor, video_tensor)
        probabilities = torch.softmax(output, dim=1)
        prediction = torch.argmax(probabilities, dim=1).item()
        confidence = probabilities[0][prediction].item() * 100
    
    # Display results
    print("\n" + "=" * 60)
    print("RESULTS")
    print("=" * 60)
    
    if prediction == 1:
        print("⚠️  DEEPFAKE DETECTED")
        print(f"Confidence: {confidence:.2f}%")
        print("\nThis video shows signs of lip-sync manipulation.")
    else:
        print("✅ AUTHENTIC VIDEO")
        print(f"Confidence: {confidence:.2f}%")
        print("\nNo signs of manipulation detected.")
    
    print("=" * 60)
    
    return {
        'is_deepfake': prediction == 1,
        'confidence': confidence,
        'probabilities': {
            'real': probabilities[0][0].item() * 100,
            'fake': probabilities[0][1].item() * 100
        }
    }

if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python test.py <video_path>")
        print("Example: python test.py sample_video.mp4")
        sys.exit(1)
    
    video_path = sys.argv[1]
    test_video(video_path)
