import cv2
import numpy as np
import os

# Try to import dlib, but provide fallback if not available
try:
    import dlib
    DLIB_AVAILABLE = True
    # Initialize face detector and landmark predictor
    detector = dlib.get_frontal_face_detector()
    # Note: You need to download shape_predictor_68_face_landmarks.dat
    predictor_path = "shape_predictor_68_face_landmarks.dat"
    if os.path.exists(predictor_path):
        predictor = dlib.shape_predictor(predictor_path)
    else:
        print("Warning: shape_predictor_68_face_landmarks.dat not found")
        print("Download from: http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2")
        DLIB_AVAILABLE = False
except ImportError:
    print("Warning: dlib not available, using OpenCV Haar Cascades")
    DLIB_AVAILABLE = False

def extract_lip_features(video_path, frame_size=96, max_frames=30):
    """
    Extract lip region features from video
    
    Args:
        video_path: Path to video file
        frame_size: Size to resize lip region to
        max_frames: Maximum number of frames to process
    
    Returns:
        numpy array of flattened lip features
    """
    try:
        cap = cv2.VideoCapture(video_path)
        lip_features = []
        frame_count = 0
        
        # Calculate frame skip to get max_frames evenly distributed
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frame_skip = max(1, total_frames // max_frames)
        
        while cap.isOpened() and frame_count < max_frames:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Skip frames to sample evenly
            if int(cap.get(cv2.CAP_PROP_POS_FRAMES)) % frame_skip != 0:
                continue
            
            # Extract lip region
            lip_region = extract_lip_region(frame, frame_size)
            
            if lip_region is not None:
                lip_features.append(lip_region.flatten())
                frame_count += 1
        
        cap.release()
        
        if len(lip_features) == 0:
            print("Warning: No lip regions detected, using dummy features")
            return np.random.randn(frame_size * frame_size)
        
        # Average features across frames
        lip_features_mean = np.mean(lip_features, axis=0)
        
        print(f"✓ Extracted lip features from {len(lip_features)} frames")
        return lip_features_mean
        
    except Exception as e:
        print(f"Error extracting lip features: {e}")
        return np.random.randn(frame_size * frame_size)

def extract_lip_region(frame, frame_size=96):
    """
    Extract lip region from a single frame
    
    Args:
        frame: Video frame (BGR image)
        frame_size: Size to resize lip region to
    
    Returns:
        Grayscale lip region image or None
    """
    try:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        if DLIB_AVAILABLE and 'predictor' in globals():
            # Use dlib for precise lip detection
            faces = detector(gray)
            
            if len(faces) > 0:
                face = faces[0]
                landmarks = predictor(gray, face)
                
                # Extract lip landmarks (points 48-67)
                lip_points = []
                for i in range(48, 68):
                    lip_points.append((landmarks.part(i).x, landmarks.part(i).y))
                
                # Get bounding box of lip region
                lip_points = np.array(lip_points)
                x, y, w, h = cv2.boundingRect(lip_points)
                
                # Add padding
                padding = 10
                x = max(0, x - padding)
                y = max(0, y - padding)
                w = w + 2 * padding
                h = h + 2 * padding
                
                # Extract and resize lip region
                lip_region = gray[y:y+h, x:x+w]
                lip_region = cv2.resize(lip_region, (frame_size, frame_size))
                
                return lip_region
        else:
            # Fallback: Use Haar Cascade for face detection
            face_cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
            )
            faces = face_cascade.detectMultiScale(gray, 1.3, 5)
            
            if len(faces) > 0:
                # Take first face
                (x, y, w, h) = faces[0]
                
                # Estimate lip region (lower third of face)
                lip_y = y + int(h * 0.6)
                lip_h = int(h * 0.4)
                lip_x = x + int(w * 0.2)
                lip_w = int(w * 0.6)
                
                # Extract and resize
                lip_region = gray[lip_y:lip_y+lip_h, lip_x:lip_x+lip_w]
                lip_region = cv2.resize(lip_region, (frame_size, frame_size))
                
                return lip_region
        
        return None
        
    except Exception as e:
        print(f"Error extracting lip region from frame: {e}")
        return None

def extract_lip_sequence(video_path, frame_size=96, max_frames=30):
    """
    Extract sequence of lip regions for temporal analysis
    
    Args:
        video_path: Path to video file
        frame_size: Size to resize each lip region to
        max_frames: Maximum number of frames to extract
    
    Returns:
        numpy array of shape (max_frames, frame_size, frame_size)
    """
    try:
        cap = cv2.VideoCapture(video_path)
        lip_sequence = []
        
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frame_skip = max(1, total_frames // max_frames)
        
        while cap.isOpened() and len(lip_sequence) < max_frames:
            ret, frame = cap.read()
            if not ret:
                break
            
            if int(cap.get(cv2.CAP_PROP_POS_FRAMES)) % frame_skip != 0:
                continue
            
            lip_region = extract_lip_region(frame, frame_size)
            
            if lip_region is not None:
                lip_sequence.append(lip_region)
        
        cap.release()
        
        # Pad sequence if needed
        while len(lip_sequence) < max_frames:
            if len(lip_sequence) > 0:
                lip_sequence.append(lip_sequence[-1])  # Repeat last frame
            else:
                lip_sequence.append(np.zeros((frame_size, frame_size)))
        
        return np.array(lip_sequence[:max_frames])
        
    except Exception as e:
        print(f"Error extracting lip sequence: {e}")
        return np.zeros((max_frames, frame_size, frame_size))

def analyze_lip_motion(video_path, max_frames=30):
    """
    Analyze lip motion dynamics
    
    Returns:
        dict with motion analysis results
    """
    try:
        lip_sequence = extract_lip_sequence(video_path, max_frames=max_frames)
        
        # Calculate frame-to-frame differences
        motion = []
        for i in range(len(lip_sequence) - 1):
            diff = np.abs(lip_sequence[i+1].astype(float) - lip_sequence[i].astype(float))
            motion.append(np.mean(diff))
        
        motion = np.array(motion)
        
        return {
            'mean_motion': float(np.mean(motion)),
            'std_motion': float(np.std(motion)),
            'max_motion': float(np.max(motion)),
            'motion_variance': float(np.var(motion))
        }
        
    except Exception as e:
        print(f"Error analyzing lip motion: {e}")
        return {
            'mean_motion': 0.0,
            'std_motion': 0.0,
            'max_motion': 0.0,
            'motion_variance': 0.0
        }

def detect_face_in_video(video_path):
    """
    Check if faces are detected in video
    
    Returns:
        bool indicating if faces were found
    """
    try:
        cap = cv2.VideoCapture(video_path)
        ret, frame = cap.read()
        cap.release()
        
        if not ret:
            return False
        
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        if DLIB_AVAILABLE:
            faces = detector(gray)
            return len(faces) > 0
        else:
            face_cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
            )
            faces = face_cascade.detectMultiScale(gray, 1.3, 5)
            return len(faces) > 0
            
    except Exception as e:
        print(f"Error detecting face: {e}")
        return False
