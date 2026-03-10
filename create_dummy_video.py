import cv2
import numpy as np

def create_dummy_video(filename='test_video.mp4', duration=3, fps=30):
    """
    Creates a simple dummy video for testing purposes.
    The video will feature a moving circle to simulate "motion".
    """
    print(f"Generating dummy video: {filename}...")
    
    # Video dimensions
    width, height = 640, 480
    
    # Define the codec and create VideoWriter object
    # 'mp4v' is a widely supported codec for .mp4 containers
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(filename, fourcc, fps, (width, height))
    
    # Number of frames
    num_frames = duration * fps
    
    for i in range(num_frames):
        # Create a black image
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        
        # Draw a moving circle (simulating a "face" or motion)
        # Bouncing ball logic
        x = int(width/2 + 100 * np.sin(i * 0.1))
        y = int(height/2 + 50 * np.cos(i * 0.1))
        
        # "Face" (Yellow)
        cv2.circle(frame, (x, y), 50, (0, 255, 255), -1)
        
        # "Eyes" (Black)
        cv2.circle(frame, (x - 20, y - 10), 5, (0, 0, 0), -1)
        cv2.circle(frame, (x + 20, y - 10), 5, (0, 0, 0), -1)
        
        # "Mouth" (Red - simulating lips)
        cv2.ellipse(frame, (x, y + 20), (20, 10), 0, 0, 180, (0, 0, 255), -1)
        
        # Add frame counter text
        cv2.putText(frame, f'Frame: {i}/{num_frames}', (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        
        # Write the frame
        out.write(frame)
        
    # Release everything
    out.release()
    print(f"✓ Video saved successfully: {filename}")
    print("  Note: This video has no audio track, so audio features will be simulated.")

if __name__ == '__main__':
    create_dummy_video()
