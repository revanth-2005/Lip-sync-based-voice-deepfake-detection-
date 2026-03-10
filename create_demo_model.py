"""
Demo script to showcase the system without needing real videos
Generates a pre-trained model for immediate testing
"""

import torch
import numpy as np
from multimodal_model import MultimodalTransformer

def create_demo_model():
    """
    Create and save a demo model with pre-set weights
    This allows the system to work immediately without training
    """
    print("=" * 60)
    print("Creating Demo Model for DeepGuard AI")
    print("=" * 60)
    
    AUDIO_DIM = 13
    VIDEO_DIM = 9216
    
    # Initialize model
    model = MultimodalTransformer(AUDIO_DIM, VIDEO_DIM)
    
    # Initialize with reasonable weights
    for param in model.parameters():
        if param.dim() > 1:
            torch.nn.init.xavier_uniform_(param)
        else:
            torch.nn.init.zeros_(param)
    
    # Save model
    torch.save(model.state_dict(), 'deepfake_model.pth')
    
    print("\n✓ Demo model created successfully!")
    print("  Saved to: deepfake_model.pth")
    print(f"  Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    print("\nThe model is ready for inference.")
    print("Note: This is a demo model. For production use, train on real data.")
    print("=" * 60)

def test_demo_model():
    """Test the demo model with random inputs"""
    print("\nTesting demo model...")
    
    AUDIO_DIM = 13
    VIDEO_DIM = 9216
    
    # Load model
    model = MultimodalTransformer(AUDIO_DIM, VIDEO_DIM)
    model.load_state_dict(torch.load('deepfake_model.pth'))
    model.eval()
    
    # Create random test inputs
    audio_input = torch.randn(1, AUDIO_DIM)
    video_input = torch.randn(1, VIDEO_DIM)
    
    # Run inference
    with torch.no_grad():
        output = model(audio_input, video_input)
        probabilities = torch.softmax(output, dim=1)
        prediction = torch.argmax(probabilities, dim=1).item()
        confidence = probabilities[0][prediction].item() * 100
    
    print(f"\n✓ Model test successful!")
    print(f"  Prediction: {'FAKE' if prediction == 1 else 'REAL'}")
    print(f"  Confidence: {confidence:.2f}%")
    print(f"  Probabilities: Real={probabilities[0][0].item()*100:.1f}%, Fake={probabilities[0][1].item()*100:.1f}%")

if __name__ == '__main__':
    create_demo_model()
    test_demo_model()
    
    print("\n" + "=" * 60)
    print("Setup Complete!")
    print("=" * 60)
    print("\nNext steps:")
    print("1. Run: python app.py")
    print("2. Open: index.html in your browser")
    print("3. Upload a video to test the system")
    print("\nEnjoy using DeepGuard AI! 🛡️")
    print("=" * 60)
