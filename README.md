# Van Door Detection System

A computer vision project to detect whether a van door is open or closed from a video feed using YOLO (You Only Look Once) object detection.

## Overview

This project uses YOLO (specifically YOLOv8 from Ultralytics) to detect the state of a van door from a video stream. The system processes video frames and provides real-time or batch analysis of door states.

## Features

- Real-time door state detection from video feeds
- YOLO-based object detection
- Frame-by-frame analysis and state tracking
- Output video with annotated detections
- Configurable confidence thresholds
- Live preview during processing

## Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Setup

1. Clone or download this repository:
```bash
cd CompVis
```

2. Create a virtual environment (recommended):
```bash
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

This will install:
- ultralytics (YOLO library)
- opencv-python (video processing)
- numpy (numerical operations)
- Pillow (image processing)
- matplotlib (visualization)

## Usage

### Basic Usage

To process a video file:

```bash
python door_detector.py path/to/your/video.mp4
```

This will:
- Process the video
- Save an annotated output video in the same directory
- Print a summary of detected door states

### Advanced Usage

```bash
# Process video and show live preview
python door_detector.py video.mp4 --show

# Save output to specific location
python door_detector.py video.mp4 --output output_video.mp4

# Use a custom trained YOLO model
python door_detector.py video.mp4 --model custom_door_model.pt

# Don't save output video (for testing)
python door_detector.py video.mp4 --no-save

# Adjust detection confidence threshold
python door_detector.py video.mp4 --threshold 0.7

# Combine multiple options
python door_detector.py video.mp4 --output result.mp4 --show --threshold 0.6
```

### Command Line Arguments

- `video`: Path to input video (required)
- `--output`: Path for output video (optional, auto-generated if not specified)
- `--model`: Path to custom YOLO model file (optional, uses pre-trained model by default)
- `--no-save`: Don't save output video
- `--show`: Show live processing preview
- `--threshold`: Detection confidence threshold (default: 0.5)

## Project Structure

```
CompVis/
├── door_detector.py      # Main detection module
├── requirements.txt      # Python dependencies
├── README.md             # Project documentation
└── venv/                 # Virtual environment (created during setup)
```

## How It Works

1. **Video Input**: The system reads frames from the input video
2. **Object Detection**: Each frame is processed by the YOLO model to detect objects
3. **Door State Analysis**: Detected objects are analyzed to determine door state
4. **Annotation**: Frames are annotated with detection boxes and state information
5. **Output**: Processed frames are saved to output video and/or displayed live

## Custom Training

To improve detection accuracy for your specific use case, you'll need to train a custom YOLO model:

1. **Collect Data**: Gather videos/images of van doors in both open and closed states
2. **Label Data**: Annotate your images with bounding boxes (using tools like LabelImg)
3. **Train Model**: Use Ultralytics YOLO training pipeline
4. **Use Custom Model**: Load your trained model using the `--model` argument

### Example Training Workflow

```python
from ultralytics import YOLO

# Load a pre-trained model
model = YOLO('yolov8n.pt')

# Train on your custom data
model.train(data='path/to/your/dataset.yaml', epochs=100)
```

## Current Limitations

- Uses generic YOLO model (not specifically trained for doors)
- Door state detection logic needs refinement
- Requires custom training data for better accuracy

## Future Improvements

- Train a custom YOLO model specifically for door detection
- Implement more sophisticated door state classification
- Add support for multiple doors
- Implement tracking across frames
- Add motion-based detection methods
- Create a web interface for easy use

## Troubleshooting

**Import errors**: Make sure you've activated your virtual environment and installed all requirements

**Video won't open**: Check that the video path is correct and the file format is supported

**Low accuracy**: Consider training a custom model with your specific door data

**Memory issues**: Try processing shorter video clips or reducing video resolution

## License

This project is provided as-is for educational and development purposes.

## Contributing

Feel free to submit issues, fork the repository, and create pull requests for any improvements.

