"""
Door Detection System for Van Door State Detection
Uses YOLO for object detection to determine if door is open or closed
"""

import cv2
import numpy as np
from ultralytics import YOLO
from pathlib import Path
from typing import Optional, Tuple


class DoorDetector:
    def __init__(self, model_path: Optional[str] = None):
        """
        Initialize the Door Detector.
        
        Args:
            model_path: Path to a custom YOLO model. If None, uses pre-trained COCO model.
        """
        if model_path and Path(model_path).exists():
            self.model = YOLO(model_path)
            print(f"Loaded custom model from {model_path}")
        else:
            # Using pre-trained YOLO model (will download automatically)
            self.model = YOLO('yolov8n.pt')
            print("Using pre-trained YOLOv8 model")
        
        self.door_class_mapping = {
            'open': 0,
            'closed': 1
        }
        
    def detect_door_state(self, frame: np.ndarray, 
                         detection_threshold: float = 0.5) -> Tuple[str, float, dict]:
        """
        Detect door state from a video frame.
        
        Args:
            frame: Input frame as numpy array
            detection_threshold: Confidence threshold for detections
            
        Returns:
            Tuple of (door_state, confidence, detection_info)
        """
        results = self.model(frame, conf=detection_threshold, verbose=False)
        
        door_state = "unknown"
        confidence = 0.0
        detection_info = {
            'detections': [],
            'frame_shape': frame.shape
        }
        
        # Process YOLO results
        for result in results:
            boxes = result.boxes
            for box in boxes:
                cls = int(box.cls[0])
                conf = float(box.conf[0])
                label = self.model.names[cls]
                
                detection_info['detections'].append({
                    'label': label,
                    'confidence': conf,
                    'bbox': box.xyxy[0].tolist()
                })
                
                # TODO: Implement door state detection logic
                # This is a placeholder - you'll need to train a custom model
                # or implement heuristics based on detected objects
                if 'door' in label.lower():
                    door_state = "detected"
                    confidence = conf
        
        return door_state, confidence, detection_info
    
    def draw_detections(self, frame: np.ndarray, door_state: str, 
                       confidence: float, detection_info: dict) -> np.ndarray:
        """
        Draw detection results on frame.
        
        Args:
            frame: Input frame
            door_state: Detected door state
            confidence: Detection confidence
            detection_info: Detection metadata
            
        Returns:
            Annotated frame
        """
        annotated_frame = frame.copy()
        
        # Draw all detections
        for det in detection_info['detections']:
            bbox = det['bbox']
            label = f"{det['label']}: {det['confidence']:.2f}"
            
            x1, y1, x2, y2 = map(int, bbox)
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(annotated_frame, label, (x1, y1 - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        # Draw door state
        state_text = f"Door State: {door_state}"
        conf_text = f"Confidence: {confidence:.2f}"
        
        cv2.putText(annotated_frame, state_text, (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
        cv2.putText(annotated_frame, conf_text, (10, 60),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        
        return annotated_frame
    
    def process_video(self, video_path: str, output_path: Optional[str] = None,
                     save_output: bool = True, show_live: bool = False) -> dict:
        """
        Process video file and detect door states.
        
        Args:
            video_path: Path to input video
            output_path: Path to save output video (auto-generated if None)
            save_output: Whether to save output video
            show_live: Whether to show live processing
            
        Returns:
            Dictionary with processing results
        """
        # Open video
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")
        
        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # Setup video writer if saving output
        writer = None
        if save_output:
            if output_path is None:
                input_path = Path(video_path)
                output_path = str(input_path.parent / f"{input_path.stem}_detected{input_path.suffix}")
            
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        # Process frames
        frame_count = 0
        door_state_history = []
        
        print(f"Processing video: {video_path}")
        print(f"FPS: {fps}, Resolution: {width}x{height}, Total frames: {total_frames}")
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            
            # Detect door state
            door_state, confidence, detection_info = self.detect_door_state(frame)
            door_state_history.append({
                'frame': frame_count,
                'state': door_state,
                'confidence': confidence
            })
            
            # Draw detections
            annotated_frame = self.draw_detections(frame, door_state, confidence, detection_info)
            
            # Save frame if writer is available
            if writer is not None:
                writer.write(annotated_frame)
            
            # Show frame if requested
            if show_live:
                cv2.imshow('Door Detection', annotated_frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
            
            # Progress update
            if frame_count % 30 == 0:
                print(f"Processed {frame_count}/{total_frames} frames")
        
        # Cleanup
        cap.release()
        if writer is not None:
            writer.release()
        if show_live:
            cv2.destroyAllWindows()
        
        print(f"Processing complete. Frames processed: {frame_count}")
        if save_output:
            print(f"Output saved to: {output_path}")
        
        # Summarize results
        door_states = [item['state'] for item in door_state_history]
        most_common_state = max(set(door_states), key=door_states.count)
        avg_confidence = np.mean([item['confidence'] for item in door_state_history])
        
        results = {
            'video_path': video_path,
            'output_path': output_path if save_output else None,
            'total_frames': frame_count,
            'most_common_state': most_common_state,
            'average_confidence': avg_confidence,
            'frame_history': door_state_history
        }
        
        return results


def main():
    """Main entry point for testing the door detector."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Detect door state from video')
    parser.add_argument('video', type=str, help='Path to input video')
    parser.add_argument('--output', type=str, default=None, help='Output video path')
    parser.add_argument('--model', type=str, default=None, help='Custom YOLO model path')
    parser.add_argument('--no-save', action='store_true', help='Don\'t save output video')
    parser.add_argument('--show', action='store_true', help='Show live processing')
    parser.add_argument('--threshold', type=float, default=0.5, help='Detection confidence threshold')
    
    args = parser.parse_args()
    
    # Initialize detector
    detector = DoorDetector(model_path=args.model)
    
    # Process video
    results = detector.process_video(
        video_path=args.video,
        output_path=args.output,
        save_output=not args.no_save,
        show_live=args.show
    )
    
    # Print summary
    print("\n" + "="*50)
    print("Detection Summary")
    print("="*50)
    print(f"Most common door state: {results['most_common_state']}")
    print(f"Average confidence: {results['average_confidence']:.2f}")
    print(f"Total frames processed: {results['total_frames']}")
    print("="*50)


if __name__ == "__main__":
    main()

