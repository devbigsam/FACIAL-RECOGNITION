# Facial Recognition System

This is a simple facial recognition system built with Python, OpenCV, and LBPH (Local Binary Patterns Histograms) for face recognition.

## Features

- Register faces by capturing images from the camera.
- Train the model on the registered faces.
- Unlock by recognizing the face.

## Requirements

- Python 3.x
- OpenCV
- NumPy

## Setup

1. Create a virtual environment:
   ```
   python -m venv venv
   ```

2. Activate the virtual environment:
   - Windows: `venv\Scripts\activate`
   - Linux/Mac: `source venv/bin/activate`

3. Install dependencies:
   ```
   pip install opencv-python numpy
   ```

## Usage

Run the main script:
```
python main.py
```

### Register Face

1. Choose option 1.
2. Enter a user ID (e.g., 1).
3. A "Facial ID" window will pop up showing your camera feed.
4. Follow the on-screen instructions:
   - Look straight at the camera.
   - Slowly turn your head to the left.
   - Slowly turn your head to the right.
   - Blink your eyes.
5. Progress bar will fill to 100% as each step is completed automatically.
6. Registration completes when all steps are done.

Images are saved in `dataset/user_{id}/` (front, left, right, blink).

### Train Model

1. Choose option 2.
2. The system will train the LBPH recognizer on all images in the dataset.
3. Model is saved as `trainer.yml`, labels as `labels.txt`.

### Unlock

1. Choose option 3.
2. Look at the camera, press 'u' to attempt unlock.
3. If recognized (confidence < 50), it unlocks; else, access denied.
4. Press 'q' to quit.

## Notes

- Ensure camera permission is granted.
- For better accuracy, capture faces in good lighting, various angles.
- This is a basic implementation; for production, consider security enhancements.

STILL WORKING ON THIS..!! WHEN I AM DONE I WILL MAKE THE FINAL COMMIT. AND WILL BE HAPPY IF YOU USE THIS ON ANY OF YOUR PROJECTS. 

REACH OUT TO ME ON TELEGRAM [@devbigsm]("https://t.me/devbigsam")