import cv2
import supervision as sv
from ultralytics import YOLO
import pandas as pd
import os

def main():
    # Load your custom trained model
    model = YOLO('models/best.pt')  # This will be created after training
    
    # Initialize ByteTrack tracker
    tracker = sv.ByteTrack()
    
    # Initialize annotators for visualization
    bounding_box_annotator = sv.BoundingBoxAnnotator()
    label_annotator = sv.LabelAnnotator()
    
    # Open video file
    VIDEO_PATH = "data/videos/video1.mp4"
    cap = cv2.VideoCapture(VIDEO_PATH)
    
    # Get video properties
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # Define workspace regions (adjust these coordinates based on your setup)
    workspace_regions = {
        'upper_left': sv.PolygonZone([(0, 0), (width//3, 0), (width//3, height//3), (0, height//3)]),
        'center': sv.PolygonZone([(width//3, height//3), (2*width//3, height//3), 
                                 (2*width//3, 2*height//3), (width//3, 2*height//3)]),
        'upper_right': sv.PolygonZone([(2*width//3, 0), (width, 0), (width, height//3), (2*width//3, height//3)]),
        # Add more regions as needed
    }
    
    # Storage for results
    results_data = []
    frame_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        # Run YOLO inference
        results = model(frame)[0]
        
        # Convert YOLO results to supervision format
        detections = sv.Detections.from_ultralytics(results)
        
        # Update tracker with new detections
        detections = tracker.update_with_detections(detections)
        
        # Analyze detections for this frame
        for detection_idx, (xyxy, confidence, class_id, tracker_id) in enumerate(detections):
            # Get object info
            object_class = model.names[class_id]
            
            # Determine which region the object is in
            x_center = (xyxy[0] + xyxy[2]) / 2
            y_center = (xyxy[1] + xyxy[3]) / 2
            
            current_region = "unknown"
            for region_name, zone in workspace_regions.items():
                if zone.trigger((x_center, y_center)):
                    current_region = region_name
                    break
            
            # Store results
            results_data.append({
                'frame': frame_count,
                'time_seconds': frame_count / fps,
                'tracker_id': tracker_id,
                'object_class': object_class,
                'confidence': confidence,
                'x_center': x_center,
                'y_center': y_center,
                'region': current_region,
                'bbox': xyxy
            })
        
        # Visualize results (optional)
        annotated_frame = frame.copy()
        annotated_frame = bounding_box_annotator.annotate(annotated_frame, detections)
        annotated_frame = label_annotator.annotate(annotated_frame, detections)
        
        # Display the frame
        cv2.imshow('Detection & Tracking', annotated_frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
            
        frame_count += 1
    
    cap.release()
    cv2.destroyAllWindows()
    
    # Save results to CSV
    df = pd.DataFrame(results_data)
    df.to_csv('outputs/tracking_results.csv', index=False)
    print("Tracking completed! Results saved to outputs/tracking_results.csv")

if __name__ == "__main__":
    main()