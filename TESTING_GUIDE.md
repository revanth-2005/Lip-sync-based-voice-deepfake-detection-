# 🧪 DeepGuard AI - Testing Guide

Your project is fully set up and running! Follow these steps to test the deepfake detection system.

## Method 1: Web Interface (Recommended)

This is the best way to see the full UI and animations.

1.  **Open the Web Page**
    *   Go to your project folder: `c:\Users\hp\Desktop\desktop\final year projeect\deepfake-detection`
    *   Double-click **`index.html`** in your browser.
    *   *Note: If specific browser features are blocked, use `open-web.bat`.*

2.  **Upload a Video**
    *   You can use any `.mp4` video file you have.
    *   **Don't have one?** I have created a dummy video for you called `test_video.mp4` in the project folder!
    *   Drag and drop `test_video.mp4` into the upload area.

3.  **Watch the Analysis**
    *   The system will show "Processing Pipeline" steps.
    *   Since `test_video.mp4` is a simple animation, the AI might classify it as "Fake" or "Real" with low confidence (it's random noise to the model).
    *   Use a real video of a person talking for meaningful results!

---

## Method 2: Command Line Testing

If you prefer using the terminal to see technical details:

1.  Open your terminal in the project folder.
2.  Run the test script with the dummy video I created:
    ```bash
    python test.py test_video.mp4
    ```

3.  **Expected Output**:
    ```text
    ============================================================
    DeepGuard AI - Deepfake Detection Test
    ============================================================
    
    Loading model from deepfake_model.pth...
    ✓ Model loaded successfully
    
    Analyzing video: test_video.mp4
    Extracting audio features (MFCCs)...
    Extracting visual features (lip region)...
    Running transformer inference...
    
    ============================================================
    RESULTS
    ============================================================
    ✅ AUTHENTIC VIDEO / ⚠️ DEEPFAKE DETECTED
    Confidence: XX.XX%
    ============================================================
    ```

---

## 🔧 Troubleshooting

*   **"ffmpeg not found"**: This warning is normal if you haven't installed FFmpeg. The system uses a fallback mode.
*   **"dlib not available"**: This warning is normal. The system uses OpenCV instead.
*   **"No face detected"**: If you test with a video that has no face, the system will warn you and use dummy data (producing a random result).

## 🚀 Next Steps

*   **Train with Real Data**: The current model is a **demo**. To make it accurately detect deepfakes, put real videos in `data/real` and `data/fake` folders and run `python train.py`.
*   **Customize UI**: Edit `styles.css` to change colors or layout.
