import cv2
from ultralytics import YOLO
import supervision as sv
import pandas as pd
import os
from collections import defaultdict

class RoboticTracker:
    def __init__(self, model_path):
        # Load your custom trained model
        self.model = YOLO(model_path)
        self.tracker = sv.ByteTrack()
        self.box_annotator = sv.BoxAnnotator()
        self.label_annotator = sv.LabelAnnotator()
        
    def process_video(self, video_path, output_path=None):
        cap = cv2.VideoCapture(video_path)
        
        # Get video properties for timestamp calculation
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        
        if output_path:
            # Get video properties from input
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            
            # Create output directory if it doesn't exist
            os.makedirs(output_path, exist_ok=True)
            
            # Define video output path
            video_output_path = os.path.join(output_path, 'tracking_output.mp4')
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(video_output_path, fourcc, fps, (width, height))
        
        # Store per-frame data
        frame_data_list = []
        
        frame_id = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
                
            # Calculate timestamp
            timestamp = frame_id / fps if fps > 0 else frame_id / 30.0
            
            # Run detection with your custom model
            results = self.model(frame)[0]
            detections = sv.Detections.from_ultralytics(results)
            
            # Update tracker with new detections
            detections = self.tracker.update_with_detections(detections)
            
            # Organize objects by type for this frame
            frame_objects = defaultdict(list)
            
            for i, detection in enumerate(detections):
                bbox = detection[0].tolist()  # [x1, y1, x2, y2]
                class_id = int(detection[3])
                tracker_id = detection[4] if detection[4] is not None else -1
                class_name = self.model.names[class_id]
                
                # Calculate centroid
                center_x = (bbox[0] + bbox[2]) / 2
                center_y = (bbox[1] + bbox[3]) / 2
                
                # Store object data by class name
                frame_objects[class_name].append({
                    'tracker_id': tracker_id,
                    'center_x': center_x,
                    'center_y': center_y
                })
            
            # Create frame data row
            frame_data = {
                'frame_no': frame_id,
                'timestamp': round(timestamp, 3)
            }
            
            # Add hand coordinates (prioritize Right_Robotic_Arm, then Left_Robotic_Arm)
            # Keep tracking IDs for hands only
            if 'Right_Robotic_Arm' in frame_objects and frame_objects['Right_Robotic_Arm']:
                right_hand = frame_objects['Right_Robotic_Arm'][0]  # Take first detection
                frame_data['right_hand_track_id'] = right_hand['tracker_id']
                frame_data['right_hand_x_center'] = round(right_hand['center_x'], 2)
                frame_data['right_hand_y_center'] = round(right_hand['center_y'], 2)
            else:
                frame_data['right_hand_track_id'] = -1
                frame_data['right_hand_x_center'] = 0
                frame_data['right_hand_y_center'] = 0
                
            if 'Left_Robotic_Arm' in frame_objects and frame_objects['Left_Robotic_Arm']:
                left_hand = frame_objects['Left_Robotic_Arm'][0]  # Take first detection
                frame_data['left_hand_track_id'] = left_hand['tracker_id']
                frame_data['left_hand_x_center'] = round(left_hand['center_x'], 2)
                frame_data['left_hand_y_center'] = round(left_hand['center_y'], 2)
            else:
                frame_data['left_hand_track_id'] = -1
                frame_data['left_hand_x_center'] = 0
                frame_data['left_hand_y_center'] = 0
            
            # Add object coordinates (Pen, Pen_holder, etc.)
            # REMOVED tracking IDs for objects
            object_counter = 1
            for class_name in frame_objects:
                if class_name not in ['Right_Robotic_Arm', 'Left_Robotic_Arm']:  # Skip hands
                    for i, obj in enumerate(frame_objects[class_name]):
                        if object_counter <= 10:  # Limit to first 10 objects per type
                            frame_data[f'object_{object_counter}_name'] = class_name
                            # REMOVED: frame_data[f'object_{object_counter}_track_id'] = obj['tracker_id']
                            frame_data[f'object_{object_counter}_x_center'] = round(obj['center_x'], 2)
                            frame_data[f'object_{object_counter}_y_center'] = round(obj['center_y'], 2)
                            object_counter += 1
            
            # Fill remaining object slots with empty values
            for i in range(object_counter, 11):
                frame_data[f'object_{i}_name'] = 'none'
                # REMOVED: frame_data[f'object_{i}_track_id'] = -1
                frame_data[f'object_{i}_x_center'] = 0
                frame_data[f'object_{i}_y_center'] = 0
            
            frame_data_list.append(frame_data)
            
            # Create labels for annotation
            labels = [
                f"{self.model.names[int(class_id)]}" 
                for _, _, _, class_id, tracker_id, *_ in detections
            ]
            
            # Annotate frame
            annotated_frame = self.box_annotator.annotate(
                scene=frame.copy(),
                detections=detections
            )
            
            annotated_frame = self.label_annotator.annotate(
                scene=annotated_frame,
                detections=detections,
                labels=labels
            )
            
            # Write frame to video
            if output_path:
                out.write(annotated_frame)
                cv2.imwrite(f"{output_path}/frame_{frame_id:06d}.jpg", annotated_frame)
                
            frame_id += 1
            
        cap.release()
        
        if output_path:
            out.release()
            print(f"Video saved to: {video_output_path}")
        
        return pd.DataFrame(frame_data_list)

def main():
    # Use your trained model
    model_path = 'models/trained_models/gripper_detector_corrected/weights/best.pt'
    tracker = RoboticTracker(model_path)
    
    # Process your test video
    video_path = 'data/raw_videos/fruits.mp4'
    output_path = 'outputs/tracking_results_flower'
    
    print("Starting video processing with tracking...")
    frame_data_df = tracker.process_video(video_path, output_path)
    
    # Save per-frame data
    frame_data_df.to_csv('outputs/frame_centroids_complete_fruits.csv', index=False)
    print(f"Frame centroids saved to outputs/frame_centroids_complete_pickup2.csv")
    
    print(f"Total frames processed: {len(frame_data_df)}")
    
    # Show summary
    print("\nData Summary:")
    print(f"Columns: {list(frame_data_df.columns)}")
    print(f"Sample data shape: {frame_data_df.shape}")
    
    # Display first few rows
    print("\nFirst 3 rows of data:")
    print(frame_data_df.head(3).to_string(index=False))

if __name__ == "__main__":
    main()