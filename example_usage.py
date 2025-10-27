"""
Example usage of the Door Detector system.
This script demonstrates how to use the DoorDetector class programmatically.
"""

from door_detector import DoorDetector
import cv2


def example_single_frame():
    """Example: Process a single frame/image."""
    # Initialize detector
    detector = DoorDetector()
    
    # Load an image
    image_path = "path/to/your/image.jpg"  # Replace with your image path
    frame = cv2.imread(image_path)
    
    if frame is None:
        print(f"Could not load image from {image_path}")
        return
    
    # Detect door state
    door_state, confidence, detection_info = detector.detect_door_state(frame)
    
    # Draw detections
    annotated_frame = detector.draw_detections(frame, door_state, confidence, detection_info)
    
    # Display result
    cv2.imshow('Detection Result', annotated_frame)
    print(f"Door State: {door_state}, Confidence: {confidence:.2f}")
    print("Press any key to continue...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def example_video():
    """Example: Process a video file."""
    # Initialize detector
    detector = DoorDetector()
    
    # Process video
    video_path = "path/to/your/video.mp4"  # Replace with your video path
    
    results = detector.process_video(
        video_path=video_path,
        output_path="output_detected.mp4",
        save_output=True,
        show_live=True  # Set to False if you don't want live preview
    )
    
    print("\nDetection Results:")
    print(f"Total frames: {results['total_frames']}")
    print(f"Most common state: {results['most_common_state']}")
    print(f"Average confidence: {results['average_confidence']:.2f}")


def example_camera_stream():
    """Example: Process live camera feed (if camera is available)."""
    # Initialize detector
    detector = DoorDetector()
    
    # Open camera
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Could not open camera")
        return
    
    print("Press 'q' to quit")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Detect door state
        door_state, confidence, detection_info = detector.detect_door_state(frame)
        
        # Draw detections
        annotated_frame = detector.draw_detections(frame, door_state, confidence, detection_info)
        
        # Display
        cv2.imshow('Live Door Detection', annotated_frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    # Choose which example to run
    
    # Example 1: Process a video file
    # example_video()
    
    # Example 2: Process a single image
    # example_single_frame()
    
    # Example 3: Process live camera feed
    # example_camera_stream()
    
    print("Please uncomment one of the example functions and update the paths.")
    print("Then run this script to see the door detector in action!")

