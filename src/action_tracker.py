# # action_integration.py
# import pandas as pd
# import json
# import os
# import cv2
# from ultralytics import YOLO
# try:
#     from coco_action_dataset import COCOActionDataset
# except ImportError:
#     # If not available, we'll work without it
#     COCOActionDataset = None

# try:
#     from temporal_action_detector import TemporalActionDetector
# except ImportError:
#     # If not available, we'll work without it
#     TemporalActionDetector = None

# class ActionIntegration:
#     """
#     Integrates your tracking data with action tags from the dataset
#     """
    
#     def __init__(self, model_path: str, tag_mapping_path: str = None):
#         # Load your trained object detection model
#         self.model = YOLO(model_path)
        
#         # Initialize action detector if available
#         if TemporalActionDetector:
#             self.action_detector = TemporalActionDetector()
#         else:
#             self.action_detector = None
#             print("Warning: TemporalActionDetector not available. Action segmentation will be limited.")
        
#         # Load tag mapping if provided
#         self.tag_mapping = {}
#         if tag_mapping_path and os.path.exists(tag_mapping_path):
#             with open(tag_mapping_path, 'r') as f:
#                 self.tag_mapping = json.load(f)
#             print(f"Loaded tag mapping for {len(self.tag_mapping)} images")
        
#         # Also load tags from tag files if available
#         self.tag_files_dir = "datasets/yolov8_final_dataset/labels"
#         if os.path.exists(self.tag_files_dir):
#             print(f"Tag files directory available: {self.tag_files_dir}")
        
#     def process_video_with_actions(self, video_path: str, output_path: str) -> pd.DataFrame:
#         """
#         Process video and detect actions using the trained model
#         """
#         print(f"Processing video: {video_path}")
        
#         cap = cv2.VideoCapture(video_path)
#         frame_predictions = []
#         frame_id = 0
        
#         while True:
#             ret, frame = cap.read()
#             if not ret:
#                 break
                
#             # Run inference with your trained model
#             results = self.model(frame)[0]
            
#             # Extract predictions
#             frame_data = {
#                 'frame_id': frame_id,
#                 'detections': self.extract_detections(results),
#                 'tags': self.extract_action_tags(results, frame_id)  # Pass frame_id for tag lookup
#             }
#             frame_predictions.append(frame_data)
            
#             frame_id += 1
            
#             # Progress update
#             if frame_id % 30 == 0:
#                 print(f"Processed frame {frame_id}")
        
#         cap.release()
        
#         print("Detecting action segments...")
#         if self.action_detector:
#             action_segments = self.action_detector.detect_action_segments(frame_predictions)
#         else:
#             # Simple fallback: create segments based on frame tags
#             action_segments = self.create_simple_segments(frame_predictions)
        
#         # Convert to DataFrame
#         segments_df = pd.DataFrame(action_segments)
        
#         # Save results
#         self.save_results(segments_df, output_path, video_path)
        
#         return segments_df
    
#     def process_images_with_tags(self, images_dir: str, output_path: str) -> pd.DataFrame:
#         """
#         Process images from dataset with their corresponding tag files
#         """
#         print(f"Processing images from: {images_dir}")
        
#         frame_predictions = []
#         frame_id = 0
        
#         # Get all image files
#         image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
#         image_files = []
        
#         for ext in image_extensions:
#             image_files.extend([f for f in os.listdir(images_dir) if f.lower().endswith(ext)])
        
#         print(f"Found {len(image_files)} images to process")
        
#         for image_file in sorted(image_files):
#             image_path = os.path.join(images_dir, image_file)
            
#             # Load image
#             frame = cv2.imread(image_path)
#             if frame is None:
#                 print(f"Could not load image: {image_path}")
#                 continue
            
#             # Run inference
#             results = self.model(frame)[0]
            
#             # Extract predictions with tags from files
#             frame_data = {
#                 'frame_id': frame_id,
#                 'image_name': image_file,
#                 'detections': self.extract_detections(results),
#                 'tags': self.extract_action_tags(results, frame_id, image_file)
#             }
#             frame_predictions.append(frame_data)
            
#             frame_id += 1
            
#             # Progress update
#             if frame_id % 50 == 0:
#                 print(f"Processed {frame_id} images")
        
#         print("Detecting action segments...")
#         if self.action_detector:
#             action_segments = self.action_detector.detect_action_segments(frame_predictions)
#         else:
#             # Simple fallback: create segments based on frame tags
#             action_segments = self.create_simple_segments(frame_predictions)
        
#         # Convert to DataFrame
#         segments_df = pd.DataFrame(action_segments)
        
#         # Save results
#         self.save_results(segments_df, output_path, "images_with_tags")
        
#         return segments_df
    
#     def extract_detections(self, results) -> list:
#         """Extract detections from YOLO results"""
#         detections = []
        
#         if hasattr(results, 'boxes') and results.boxes is not None:
#             for i, box in enumerate(results.boxes):
#                 detections.append({
#                     'class_name': self.model.names[int(box.cls)],
#                     'confidence': float(box.conf),
#                     'bbox': box.xyxy[0].tolist(),  # [x1, y1, x2, y2]
#                     'center_x': (box.xyxy[0][0] + box.xyxy[0][2]) / 2,
#                     'center_y': (box.xyxy[0][1] + box.xyxy[0][3]) / 2
#                 })
        
#         return detections
    
#     def extract_action_tags(self, results, frame_id: int = None, image_name: str = None) -> list:
#         """
#         Extract action tags from dataset annotations or infer from detections
#         """
#         tags = []
        
#         # First try to get tags from tag files if image name is available
#         if image_name:
#             tags = self.load_tags_from_file(image_name)
#             if tags:
#                 return tags
        
#         # Try to get tags from dataset annotations if available
#         if frame_id is not None and self.tag_mapping:
#             # Look for tags based on frame_id or image name
#             frame_key = f"frame_{frame_id}"
#             if frame_key in self.tag_mapping:
#                 tags = self.tag_mapping[frame_key].get('tags', [])
#                 return tags
        
#         # If no dataset tags available, infer from detections
#         detections = self.extract_detections(results)
        
#         # Convert object detections to action tags
#         for detection in detections:
#             class_name = detection['class_name']
#             confidence = detection['confidence']
            
#             # Only consider high-confidence detections
#             if confidence > 0.5:
#                 # Add object presence as context
#                 if class_name in ['Pen', 'Pen_holder']:
#                     tags.append(f"object_{class_name.lower()}")
                
#                 # Convert gripper states to action tags
#                 elif class_name in ['Left_Robotic_Arm', 'Right_Robotic_Arm']:
#                     # Infer gripper state from bounding box properties
#                     gripper_state = self.infer_gripper_state(detection, class_name)
#                     if gripper_state:
#                         tags.append(gripper_state)
        
#         # Infer actions from combinations of objects and gripper states
#         inferred_actions = self.infer_actions_from_context(tags, detections)
#         tags.extend(inferred_actions)
        
#         return tags
    
#     def create_simple_segments(self, frame_predictions: list) -> list:
#         """
#         Simple fallback method to create action segments when TemporalActionDetector is not available
#         """
#         segments = []
#         current_action = None
#         start_frame = None
#         action_buffer = []
        
#         for frame_data in frame_predictions:
#             tags = frame_data.get('tags', [])
            
#             # Determine action from tags
#             if 'pick' in tags:
#                 frame_action = 'pick'
#             elif 'place' in tags:
#                 frame_action = 'place'
#             else:
#                 frame_action = 'idle'
            
#             if frame_action != current_action:
#                 # End previous segment
#                 if current_action and len(action_buffer) >= 3:  # Minimum 3 frames
#                     segments.append({
#                         'action': current_action,
#                         'start_frame': start_frame,
#                         'end_frame': action_buffer[-1]['frame_id'],
#                         'confidence': 0.8,  # Default confidence
#                         'frames': len(action_buffer)
#                     })
                
#                 # Start new segment
#                 current_action = frame_action
#                 start_frame = frame_data['frame_id']
#                 action_buffer = [frame_data]
#             else:
#                 action_buffer.append(frame_data)
        
#         # Don't forget the last segment
#         if current_action and len(action_buffer) >= 3:
#             segments.append({
#                 'action': current_action,
#                 'start_frame': start_frame,
#                 'end_frame': action_buffer[-1]['frame_id'],
#                 'confidence': 0.8,
#                 'frames': len(action_buffer)
#             })
        
#         return segments
    
#     def load_tags_from_file(self, image_name: str) -> list:
#         """
#         Load tags from tag files created by train_fixed.py
#         """
#         tags = []
        
#         # Try to find tag file for this image
#         base_name = os.path.splitext(image_name)[0]
#         tag_file_path = os.path.join(self.tag_files_dir, "train", f"{base_name}_tags.txt")
        
#         if not os.path.exists(tag_file_path):
#             # Try validation directory
#             tag_file_path = os.path.join(self.tag_files_dir, "val", f"{base_name}_tags.txt")
        
#         if os.path.exists(tag_file_path):
#             try:
#                 with open(tag_file_path, 'r') as f:
#                     tags = [line.strip() for line in f.readlines() if line.strip()]
#             except Exception as e:
#                 print(f"Error reading tag file {tag_file_path}: {e}")
        
#         return tags
    
#     def infer_gripper_state(self, detection: dict, arm_name: str) -> str:
#         """
#         Infer gripper state from detection properties
#         This matches the tag format from your dataset
#         """
#         bbox = detection['bbox']
#         width = bbox[2] - bbox[0]
#         height = bbox[3] - bbox[1]
#         aspect_ratio = width / height if height > 0 else 1
        
#         # Map arm names to match your dataset format
#         if 'Left' in arm_name:
#             arm_prefix = 'left_arm'
#         elif 'Right' in arm_name:
#             arm_prefix = 'right_arm'
#         else:
#             arm_prefix = arm_name.lower()
        
#         # Simple heuristic - you can improve this with more sophisticated logic
#         if aspect_ratio > 2.0:
#             return f"{arm_prefix}_open"
#         elif aspect_ratio < 1.2:
#             return f"{arm_prefix}_close"
#         else:
#             return f"{arm_prefix}_partial"
    
#     def infer_actions_from_context(self, tags: list, detections: list) -> list:
#         """
#         Infer pick/place actions from object-gripper relationships
#         """
#         actions = []
        
#         # Check for pick conditions
#         if self.is_pick_condition(tags, detections):
#             actions.append('pick')
        
#         # Check for place conditions  
#         elif self.is_place_condition(tags, detections):
#             actions.append('place')
        
#         return actions
    
#     def is_pick_condition(self, tags: list, detections: list) -> bool:
#         """Check if current frame shows pick action conditions"""
#         # Pick: gripper closed + object nearby
#         has_closed_gripper = any('close' in tag for tag in tags)
#         has_object_nearby = any('object_' in tag for tag in tags)
        
#         return has_closed_gripper and has_object_nearby
    
#     def is_place_condition(self, tags: list, detections: list) -> bool:
#         """Check if current frame shows place action conditions"""
#         # Place: gripper open after being closed + object at destination
#         has_open_gripper = any('open' in tag for tag in tags)
#         has_object_at_dest = any('object_pen_holder' in tag for tag in tags)
        
#         return has_open_gripper and has_object_at_dest
    
#     def integrate_with_tracking(self, tracking_csv: str, output_path: str) -> pd.DataFrame:
#         """
#         Alternative: Integrate with existing tracking data
#         Use this if you want to combine with your ByteTrack results
#         """
#         print("Loading tracking data...")
#         tracking_df = pd.read_csv(tracking_csv)
        
#         print("Creating frame predictions from tracking...")
#         frame_predictions = []
        
#         for frame_id, frame_group in tracking_df.groupby('frame_id'):
#             frame_data = {
#                 'frame_id': frame_id,
#                 'detections': self.format_detections_from_tracking(frame_group),
#                 'tags': self.infer_tags_from_tracking(frame_group)
#             }
#             frame_predictions.append(frame_data)
        
#         print("Detecting action segments...")
#         if self.action_detector:
#             action_segments = self.action_detector.detect_action_segments(frame_predictions)
#         else:
#             # Simple fallback: create segments based on frame tags
#             action_segments = self.create_simple_segments(frame_predictions)
        
#         segments_df = pd.DataFrame(action_segments)
#         self.save_results(segments_df, output_path, "tracking_integration")
        
#         return segments_df
    
#     def format_detections_from_tracking(self, frame_group: pd.DataFrame) -> list:
#         """Format tracking data for action detection"""
#         detections = []
#         for _, detection in frame_group.iterrows():
#             detections.append({
#                 'class_name': detection['class_name'],
#                 'center_x': detection['center_x'],
#                 'center_y': detection['center_y'],
#                 'tracker_id': detection['tracker_id'],
#                 'bbox': detection.get('bbox', [])
#             })
#         return detections
    
#     def infer_tags_from_tracking(self, frame_group: pd.DataFrame) -> list:
#         """Infer action tags from tracking data"""
#         tags = []
        
#         for _, detection in frame_group.iterrows():
#             class_name = detection['class_name']
            
#             if 'Robotic_Arm' in class_name:
#                 # Infer gripper state from tracking data
#                 arm_name = 'left_arm' if 'Left' in class_name else 'right_arm'
#                 gripper_state = self.infer_gripper_state_from_tracking(detection)
#                 if gripper_state:
#                     tags.append(f"{arm_name}_{gripper_state}")
            
#             elif class_name in ['Pen', 'Pen_holder']:
#                 tags.append(f"object_{class_name.lower()}")
        
#         return tags
    
#     def infer_gripper_state_from_tracking(self, detection: pd.Series) -> str:
#         """Infer gripper state from tracking data"""
#         # Use bounding box properties or velocity to infer state
#         bbox = detection.get('bbox', [])
#         if len(bbox) == 4:
#             width = bbox[2] - bbox[0]
#             height = bbox[3] - bbox[1]
#             aspect_ratio = width / height if height > 0 else 1
            
#             if aspect_ratio > 1.8:
#                 return 'open'
#             elif aspect_ratio < 1.2:
#                 return 'close'
#             else:
#                 return 'partial'
#         return 'unknown'
    
#     def save_results(self, segments_df: pd.DataFrame, output_path: str, source: str):
#         """Save action detection results"""
#         os.makedirs(output_path, exist_ok=True)
        
#         # Save as CSV
#         csv_path = f"{output_path}/action_segments_{source}.csv"
#         segments_df.to_csv(csv_path, index=False)
        
#         # Save as JSON
#         json_path = f"{output_path}/action_segments_{source}.json"
#         results_json = segments_df.to_dict('records')
#         with open(json_path, 'w') as f:
#             json.dump(results_json, f, indent=2)
        
#         print(f"📁 Results saved to:")
#         print(f"   - {csv_path}")
#         print(f"   - {json_path}")
        
#         # Save summary
#         self.save_summary(segments_df, output_path, source)

#     def save_summary(self, segments_df: pd.DataFrame, output_path: str, source: str):
#         """Save action detection summary"""
#         summary_path = f"{output_path}/action_summary_{source}.txt"
        
#         with open(summary_path, 'w') as f:
#             f.write("ACTION DETECTION SUMMARY\n")
#             f.write("=" * 40 + "\n")
#             f.write(f"Source: {source}\n")
#             f.write(f"Total segments: {len(segments_df)}\n\n")
            
#             if not segments_df.empty:
#                 action_counts = segments_df['action'].value_counts()
#                 f.write("ACTION BREAKDOWN:\n")
#                 f.write("-" * 20 + "\n")
                
#                 for action, count in action_counts.items():
#                     action_data = segments_df[segments_df['action'] == action]
#                     avg_conf = action_data['confidence'].mean()
#                     avg_frames = action_data['frames'].mean()
                    
#                     f.write(f"{action.upper()}:\n")
#                     f.write(f"  Count: {count}\n")
#                     f.write(f"  Avg Confidence: {avg_conf:.3f}\n")
#                     f.write(f"  Avg Duration: {avg_frames:.1f} frames\n")
                    
#                     # Show segment details
#                     f.write("  Segments:\n")
#                     for _, segment in action_data.iterrows():
#                         f.write(f"    - Frames {segment['start_frame']}-{segment['end_frame']} ")
#                         f.write(f"(conf: {segment['confidence']:.3f})\n")
#                     f.write("\n")
        
#         print(f"   - {summary_path}")

# def main():
#     """Main function with multiple processing options"""
#     print("Action Detection with Dataset Tags")
#     print("=" * 50)
    
#     # Path to your trained object detection model
#     model_path = "models/trained_models/coco_gripper_detector2/weights/best.pt"
    
#     if not os.path.exists(model_path):
#         print(f"Trained model not found: {model_path}")
#         print("Please run: python src/train_fixed.py first")
#         return
    
#     # Path to tag mapping from your dataset
#     tag_mapping_path = "datasets/tag_analysis/image_tag_mapping.json"
    
#     # Initialize with trained model and tag mapping
#     integrator = ActionIntegration(model_path, tag_mapping_path)
    
#     # Choose processing method:
#     print("\nSelect processing method:")
#     print("1. Process video directly with model")
#     print("2. Integrate with existing tracking data")
#     print("3. Process dataset images with tag files")
    
#     choice = input("Enter choice (1, 2, or 3): ").strip()
    
#     output_path = "outputs/action_detection"
    
#     try:
#         if choice == "1":
#             # Process video directly
#             video_path = "data/raw_videos/video1.mp4"
#             print(f"\nProcessing video: {video_path}")
#             segments_df = integrator.process_video_with_actions(video_path, output_path)
            
#         elif choice == "2":
#             # Integrate with tracking
#             tracking_csv = "outputs/tracking_data.csv"
#             print(f"\nIntegrating with tracking: {tracking_csv}")
#             segments_df = integrator.integrate_with_tracking(tracking_csv, output_path)
            
#         elif choice == "3":
#             # Process dataset images with tag files
#             images_dir = "datasets/yolov8_final_dataset/images/train"
#             print(f"\nProcessing dataset images: {images_dir}")
#             segments_df = integrator.process_images_with_tags(images_dir, output_path)
            
#         else:
#             print("Invalid choice")
#             return
        
#         # Display results
#         print(f"\nAction detection completed!")
#         print(f"Detected {len(segments_df)} action segments")
        
#         if not segments_df.empty:
#             print("\nDetected segments:")
#             for _, segment in segments_df.iterrows():
#                 print(f"   - {segment['action'].upper()}: "
#                       f"frames {segment['start_frame']}-{segment['end_frame']} "
#                       f"(confidence: {segment['confidence']:.3f})")
        
#     except Exception as e:
#         print(f"Error: {e}")
#         import traceback
#         traceback.print_exc()

# if __name__ == "__main__":
#     main()

# action_integration.py
import pandas as pd
import json
import os
import cv2
import numpy as np
from collections import deque, defaultdict
from ultralytics import YOLO

try:
    from coco_action_dataset import COCOActionDataset
except ImportError:
    COCOActionDataset = None

try:
    from temporal_action_detector import TemporalActionDetector
except ImportError:
    TemporalActionDetector = None

class ActionIntegration:
    """
    Integrates your tracking data with action tags from the dataset
    """
    
    def __init__(self, model_path: str, tag_mapping_path: str = None):
        # Load your trained object detection model
        self.model = YOLO(model_path)
        
        # Enhanced action detection parameters
        self.temporal_window = 20  # Increased for better temporal context
        self.min_action_frames = 3  # Reduced to catch shorter actions
        self.confidence_threshold = 0.4  # Lowered to catch more actions
        self.action_transition_threshold = 0.7  # Higher confidence needed for action transitions
        
        # Temporal buffers for smooth action detection
        self.action_buffer = deque(maxlen=self.temporal_window)
        self.detection_buffer = deque(maxlen=self.temporal_window)
        self.gripper_states = {'left_arm': 'unknown', 'right_arm': 'unknown'}
        self.action_confidences = defaultdict(lambda: deque(maxlen=10))
        
        # Video identification and frame mapping
        self.video_frame_mapping = {}
        self.current_video = None
        
        # Initialize action detector if available
        if TemporalActionDetector:
            self.action_detector = TemporalActionDetector()
        else:
            self.action_detector = None
            print("Warning: TemporalActionDetector not available. Action segmentation will be limited.")
        
        # Load tag mapping if provided
        self.tag_mapping = {}
        if tag_mapping_path and os.path.exists(tag_mapping_path):
            with open(tag_mapping_path, 'r') as f:
                self.tag_mapping = json.load(f)
            print(f"Loaded tag mapping for {len(self.tag_mapping)} images")
        
        # Also load tags from tag files if available
        self.tag_files_dir = "datasets/yolov8_final_dataset/labels"
        if os.path.exists(self.tag_files_dir):
            print(f"Tag files directory available: {self.tag_files_dir}")
        
    def process_video_with_actions(self, video_path: str, output_path: str) -> pd.DataFrame:
        """
        Process video and detect actions using the trained model with proper video identification
        """
        print(f"Processing video: {video_path}")
        
        # Identify which video this is
        video_name = self.identify_video_from_path(video_path)
        self.current_video = video_name
        print(f"Identified video: {video_name}")
        
        cap = cv2.VideoCapture(video_path)
        frame_predictions = []
        frame_id = 0
        
        # Video properties
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        print(f"Video FPS: {fps}, Total frames: {total_frames}")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
                
            # Run inference with your trained model
            results = self.model(frame)[0]
            
            # Enhanced detection extraction
            detections = self.extract_enhanced_detections(results, frame_id)
            
            # Try to load tags from dataset first
            dataset_tags = self.load_tags_for_video_frame(frame_id, video_name)
            if dataset_tags:
                tags = dataset_tags
                print(f"Frame {frame_id}: Using dataset tags: {tags}")
            else:
                # Fallback to inference
                tags = self.extract_action_tags_with_context(results, frame_id, detections)
                print(f"Frame {frame_id}: Inferred tags: {tags}")
            
            frame_data = {
                'frame_id': frame_id,
                'video_name': video_name,
                'timestamp': frame_id / fps,
                'detections': detections,
                'tags': tags,
                'enhanced_features': self.extract_enhanced_features(detections, tags)
            }
            frame_predictions.append(frame_data)
            
            # Update temporal buffers
            self.update_temporal_buffers(frame_data)
            
            frame_id += 1
            
            # Progress update
            if frame_id % 30 == 0:
                print(f"Processed frame {frame_id}/{total_frames}")
        
        cap.release()
        
        print("Detecting action segments...")
        if self.action_detector:
            action_segments = self.action_detector.detect_action_segments(frame_predictions)
        else:
            # Enhanced fallback with temporal smoothing
            action_segments = self.create_enhanced_segments(frame_predictions)
        
        # Convert to DataFrame
        segments_df = pd.DataFrame(action_segments)
        
        # Add video information to segments
        if not segments_df.empty:
            segments_df['video_name'] = video_name
        
        # Save results
        self.save_results(segments_df, output_path, video_path)
        
        return segments_df
    
    def process_images_with_tags(self, images_dir: str, output_path: str) -> pd.DataFrame:
        """
        Process images from dataset with their corresponding tag files
        """
        print(f"Processing images from: {images_dir}")
        
        frame_predictions = []
        frame_id = 0
        
        # Get all image files
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
        image_files = []
        
        for ext in image_extensions:
            image_files.extend([f for f in os.listdir(images_dir) if f.lower().endswith(ext)])
        
        print(f"Found {len(image_files)} images to process")
        
        for image_file in sorted(image_files):
            image_path = os.path.join(images_dir, image_file)
            
            # Load image
            frame = cv2.imread(image_path)
            if frame is None:
                print(f"Could not load image: {image_path}")
                continue
            
            # Run inference
            results = self.model(frame)[0]
            
            # Enhanced detection extraction
            detections = self.extract_enhanced_detections(results, frame_id)
            tags = self.extract_action_tags_with_context(results, frame_id, detections, image_file)
            
            frame_data = {
                'frame_id': frame_id,
                'image_name': image_file,
                'detections': detections,
                'tags': tags,
                'enhanced_features': self.extract_enhanced_features(detections, tags)
            }
            frame_predictions.append(frame_data)
            
            # Update temporal buffers
            self.update_temporal_buffers(frame_data)
            
            frame_id += 1
            
            # Progress update
            if frame_id % 50 == 0:
                print(f"Processed {frame_id} images")
        
        print("Detecting action segments...")
        if self.action_detector:
            action_segments = self.action_detector.detect_action_segments(frame_predictions)
        else:
            # Enhanced fallback: create segments based on frame tags
            action_segments = self.create_enhanced_segments(frame_predictions)
        
        # Convert to DataFrame
        segments_df = pd.DataFrame(action_segments)
        
        # Save results
        self.save_results(segments_df, output_path, "images_with_tags")
        
        return segments_df
    
    def extract_enhanced_detections(self, results, frame_id: int) -> list:
        """Extract enhanced detections with spatial relationships"""
        detections = []
        
        if hasattr(results, 'boxes') and results.boxes is not None:
            for i, box in enumerate(results.boxes):
                bbox = box.xyxy[0].tolist()
                center_x = (bbox[0] + bbox[2]) / 2
                center_y = (bbox[1] + bbox[3]) / 2
                width = bbox[2] - bbox[0]
                height = bbox[3] - bbox[1]
                area = width * height
                
                detection = {
                    'class_name': self.model.names[int(box.cls)],
                    'confidence': float(box.conf),
                    'bbox': bbox,
                    'center_x': center_x,
                    'center_y': center_y,
                    'width': width,
                    'height': height,
                    'area': area,
                    'aspect_ratio': width / height if height > 0 else 1
                }
                detections.append(detection)
        
        return detections
    
    def extract_enhanced_features(self, detections: list, tags: list) -> dict:
        """Extract enhanced features for action recognition"""
        features = {
            'object_presence': 0,
            'gripper_interaction': 0,
            'spatial_relationships': {},
            'movement_indicators': 0
        }
        
        # Analyze object presence and relationships
        robotic_arms = [d for d in detections if 'Robotic_Arm' in d['class_name']]
        objects = [d for d in detections if d['class_name'] in ['Pen', 'Pen_holder']]
        
        features['object_presence'] = len(objects)
        features['gripper_interaction'] = len(robotic_arms)
        
        # Calculate spatial relationships
        for arm in robotic_arms:
            for obj in objects:
                distance = self.calculate_distance(arm, obj)
                features['spatial_relationships'][f"{arm['class_name']}_{obj['class_name']}"] = distance
                
                # High interaction if objects are close to grippers
                if distance < 100:
                    features['movement_indicators'] += 1
        
        return features
    
    def calculate_distance(self, detection1: dict, detection2: dict) -> float:
        """Calculate Euclidean distance between two detection centers"""
        dx = detection1['center_x'] - detection2['center_x']
        dy = detection1['center_y'] - detection2['center_y']
        return np.sqrt(dx**2 + dy**2)
    
    def extract_action_tags_with_context(self, results, frame_id: int = None, detections: list = None, image_name: str = None) -> list:
        """
        Enhanced action tag extraction with temporal context
        """
        tags = []
        
        # First try to get tags from tag files if image name is available
        if image_name:
            tags = self.load_tags_from_file(image_name)
            if tags:
                return tags
        
        # Try to get tags from dataset annotations if available
        if frame_id is not None and self.tag_mapping:
            frame_key = f"frame_{frame_id}"
            if frame_key in self.tag_mapping:
                tags = self.tag_mapping[frame_key].get('tags', [])
                return tags
        
        # Enhanced inference from detections with temporal context
        if detections is None:
            detections = self.extract_enhanced_detections(results, frame_id)
        
        # Analyze gripper states with better heuristics
        gripper_tags = self.analyze_gripper_states(detections)
        tags.extend(gripper_tags)
        
        # Enhanced action inference with spatial relationships
        action_tags = self.infer_actions_with_context(detections, gripper_tags)
        tags.extend(action_tags)
        
        return tags
    
    def analyze_gripper_states(self, detections: list) -> list:
        """Enhanced gripper state analysis"""
        tags = []
        
        for detection in detections:
            class_name = detection['class_name']
            confidence = detection['confidence']
            
            if confidence < self.confidence_threshold:
                continue
                
            if 'Robotic_Arm' in class_name:
                # Enhanced gripper state detection
                arm_name = 'left_arm' if 'Left' in class_name else 'right_arm'
                gripper_state = self.infer_enhanced_gripper_state(detection)
                
                if gripper_state:
                    tag = f"{arm_name}_{gripper_state}"
                    tags.append(tag)
                    self.gripper_states[arm_name] = gripper_state
        
        return tags
    
    def infer_enhanced_gripper_state(self, detection: dict) -> str:
        """
        Enhanced gripper state inference using multiple features
        """
        aspect_ratio = detection['aspect_ratio']
        area = detection['area']
        
        # Multi-feature gripper state classification
        open_score = 0
        close_score = 0
        partial_score = 0
        
        # Aspect ratio scoring (higher = more open)
        if aspect_ratio > 2.2:
            open_score += 0.6
        elif aspect_ratio > 1.8:
            open_score += 0.4
            partial_score += 0.2
        elif aspect_ratio < 1.0:
            close_score += 0.6
        elif aspect_ratio < 1.4:
            close_score += 0.4
            partial_score += 0.2
        else:
            partial_score += 0.5
        
        # Area scoring (larger area might indicate open gripper)
        if area > 5000:
            open_score += 0.2
        elif area < 2000:
            close_score += 0.2
        
        # Decide state based on scores
        scores = {'open': open_score, 'close': close_score, 'partial': partial_score}
        best_state = max(scores, key=scores.get)
        
        # Only return if confident enough
        if scores[best_state] > 0.3:
            return best_state
        
        return 'unknown'
    
    def infer_actions_with_context(self, detections: list, gripper_tags: list) -> list:
        """
        Enhanced action inference with spatial and temporal context
        """
        actions = []
        
        # Get object information
        objects = [d for d in detections if d['class_name'] in ['Pen', 'Pen_holder']]
        robotic_arms = [d for d in detections if 'Robotic_Arm' in d['class_name']]
        
        # Check for pick conditions with enhanced logic
        if self.is_enhanced_pick_condition(detections, gripper_tags, objects, robotic_arms):
            actions.append('pick')
            self.update_action_confidence('pick', 0.8)
        
        # Check for place conditions with enhanced logic
        elif self.is_enhanced_place_condition(detections, gripper_tags, objects, robotic_arms):
            actions.append('place')
            self.update_action_confidence('place', 0.8)
        
        # Check for transport action (object moving with gripper)
        elif self.is_transport_condition(detections, gripper_tags, objects, robotic_arms):
            actions.append('transport')
            self.update_action_confidence('transport', 0.7)
        
        return actions
    
    def is_enhanced_pick_condition(self, detections: list, gripper_tags: list, objects: list, robotic_arms: list) -> bool:
        """Enhanced pick condition detection with multiple criteria - prioritizing right arm"""
        if not objects or not robotic_arms:
            return False
        
        # Multiple criteria for pick detection
        pick_score = 0
        
        # Separate arms for prioritized analysis
        right_arms = [arm for arm in robotic_arms if 'Right' in arm['class_name']]
        left_arms = [arm for arm in robotic_arms if 'Left' in arm['class_name']]
        
        # 1. Check for closed gripper - prioritize right arm
        has_right_closed = any('right_arm_close' in tag for tag in gripper_tags)
        has_left_closed = any('left_arm_close' in tag for tag in gripper_tags)
        
        if has_right_closed:
            pick_score += 0.5  # Higher score for right arm
        elif has_left_closed:
            pick_score += 0.3  # Lower score for left arm
        
        # 2. Check for partial gripper (transition state) - prioritize right arm
        has_right_partial = any('right_arm_partial' in tag for tag in gripper_tags)
        has_left_partial = any('left_arm_partial' in tag for tag in gripper_tags)
        
        if has_right_partial:
            pick_score += 0.3  # Higher score for right arm
        elif has_left_partial:
            pick_score += 0.2  # Lower score for left arm
        
        # 3. Check spatial proximity - prioritize right arm distance
        right_min_distance = float('inf')
        left_min_distance = float('inf')
        
        # Calculate distances for each arm type
        for arm in right_arms:
            for obj in objects:
                distance = self.calculate_distance(arm, obj)
                right_min_distance = min(right_min_distance, distance)
        
        for arm in left_arms:
            for obj in objects:
                distance = self.calculate_distance(arm, obj)
                left_min_distance = min(left_min_distance, distance)
        
        # Prioritize right arm proximity
        if right_min_distance < 50:  # Right arm very close
            pick_score += 0.5
        elif right_min_distance < 100:  # Right arm close
            pick_score += 0.3
        elif right_min_distance < 150:  # Right arm near
            pick_score += 0.2
        
        # Add some score for left arm if it's very close (but less than right)
        if left_min_distance < 50 and right_min_distance > 100:  # Only if right arm is not close
            pick_score += 0.2
        
        # 4. Check for object movement (if we have temporal context) - prioritize right arm
        if len(self.detection_buffer) > 1:
            if self.is_object_moving_towards_gripper(objects, right_arms):
                pick_score += 0.3  # Higher score for right arm movement
            elif self.is_object_moving_towards_gripper(objects, left_arms):
                pick_score += 0.1  # Lower score for left arm movement
        
        # 5. Check for explicit pick tag
        if any('pick' in tag for tag in gripper_tags):
            pick_score += 0.5
        
        return pick_score >= 0.6
    
    def is_object_moving_towards_gripper(self, objects: list, robotic_arms: list) -> bool:
        """Check if object is moving towards gripper using temporal context"""
        if len(self.detection_buffer) < 2:
            return False
        
        # Get recent frames
        recent_frames = list(self.detection_buffer)[-3:]
        
        # Check if object-gripper distance is decreasing
        distances = []
        for frame_data in recent_frames:
            frame_objects = [d for d in frame_data['detections'] if d['class_name'] in ['Pen', 'Pen_holder']]
            frame_arms = [d for d in frame_data['detections'] if 'Robotic_Arm' in d['class_name']]
            
            if frame_objects and frame_arms:
                min_dist = float('inf')
                for arm in frame_arms:
                    for obj in frame_objects:
                        dist = self.calculate_distance(arm, obj)
                        min_dist = min(min_dist, dist)
                distances.append(min_dist)
        
        # Check if distance is generally decreasing
        if len(distances) >= 2:
            return distances[-1] < distances[0] * 0.8  # 20% closer
        
        return False
    
    def is_enhanced_place_condition(self, detections: list, gripper_tags: list, objects: list, robotic_arms: list) -> bool:
        """Enhanced place condition detection with multiple criteria - prioritizing right arm"""
        if not objects or not robotic_arms:
            return False
        
        # Multiple criteria for place detection
        place_score = 0
        
        # Separate arms for prioritized analysis
        right_arms = [arm for arm in robotic_arms if 'Right' in arm['class_name']]
        left_arms = [arm for arm in robotic_arms if 'Left' in arm['class_name']]
        
        # 1. Check for open gripper - prioritize right arm
        has_right_open = any('right_arm_open' in tag for tag in gripper_tags)
        has_left_open = any('left_arm_open' in tag for tag in gripper_tags)
        
        if has_right_open:
            place_score += 0.5  # Higher score for right arm
        elif has_left_open:
            place_score += 0.3  # Lower score for left arm
        
        # 2. Check for partial gripper (transition from closed to open) - prioritize right arm
        has_right_partial = any('right_arm_partial' in tag for tag in gripper_tags)
        has_left_partial = any('left_arm_partial' in tag for tag in gripper_tags)
        
        if has_right_partial:
            place_score += 0.3  # Higher score for right arm
        elif has_left_partial:
            place_score += 0.2  # Lower score for left arm
        
        # 3. Check if object is near target (pen holder) - prioritize right arm proximity
        pen_holders = [d for d in detections if d['class_name'] == 'Pen_holder']
        if pen_holders:
            right_min_distance_to_holder = float('inf')
            left_min_distance_to_holder = float('inf')
            
            # Calculate distances for each arm type to pen holder
            for obj in objects:
                for holder in pen_holders:
                    # Check right arm proximity to holder
                    for right_arm in right_arms:
                        distance = self.calculate_distance(right_arm, holder)
                        right_min_distance_to_holder = min(right_min_distance_to_holder, distance)
                    
                    # Check left arm proximity to holder
                    for left_arm in left_arms:
                        distance = self.calculate_distance(left_arm, holder)
                        left_min_distance_to_holder = min(left_min_distance_to_holder, distance)
            
            # Prioritize right arm proximity to holder
            if right_min_distance_to_holder < 50:  # Right arm very close to holder
                place_score += 0.5
            elif right_min_distance_to_holder < 100:  # Right arm close to holder
                place_score += 0.3
            elif right_min_distance_to_holder < 150:  # Right arm near holder
                place_score += 0.2
            
            # Add some score for left arm if it's very close (but less than right)
            if left_min_distance_to_holder < 50 and right_min_distance_to_holder > 100:
                place_score += 0.2
        
        # 4. Check for explicit place tag
        if any('place' in tag for tag in gripper_tags):
            place_score += 0.5
        
        # 5. Check temporal context - was gripper closed before? Prioritize right arm
        if len(self.detection_buffer) > 1:
            recent_frames = list(self.detection_buffer)[-3:]
            had_right_closed_gripper = False
            had_left_closed_gripper = False
            
            for frame_data in recent_frames:
                frame_tags = frame_data.get('tags', [])
                if any('right_arm_close' in tag for tag in frame_tags):
                    had_right_closed_gripper = True
                if any('left_arm_close' in tag for tag in frame_tags):
                    had_left_closed_gripper = True
            
            # Prioritize right arm transition from closed to open
            if had_right_closed_gripper and has_right_open:
                place_score += 0.4  # Higher score for right arm transition
            elif had_left_closed_gripper and has_left_open:
                place_score += 0.2  # Lower score for left arm transition
        
        return place_score >= 0.6
    
    def is_transport_condition(self, detections: list, gripper_tags: list, objects: list, robotic_arms: list) -> bool:
        """Detect transport action (object moving with gripper) - prioritizing right arm"""
        if len(self.detection_buffer) < 2:
            return False
        
        # Separate arms for prioritized analysis
        right_arms = [arm for arm in robotic_arms if 'Right' in arm['class_name']]
        left_arms = [arm for arm in robotic_arms if 'Left' in arm['class_name']]
        
        # Check if object is consistently near gripper across frames - prioritize right arm
        recent_frames = list(self.detection_buffer)
        right_arm_near_count = 0
        left_arm_near_count = 0
        
        for frame_data in recent_frames[-5:]:
            frame_detections = frame_data['detections']
            frame_objects = [d for d in frame_detections if d['class_name'] in ['Pen', 'Pen_holder']]
            frame_right_arms = [d for d in frame_detections if 'Right' in d['class_name'] and 'Robotic_Arm' in d['class_name']]
            frame_left_arms = [d for d in frame_detections if 'Left' in d['class_name'] and 'Robotic_Arm' in d['class_name']]
            
            if frame_objects and frame_right_arms:
                for arm in frame_right_arms:
                    for obj in frame_objects:
                        if self.calculate_distance(arm, obj) < 120:
                            right_arm_near_count += 1
                            break
            
            if frame_objects and frame_left_arms:
                for arm in frame_left_arms:
                    for obj in frame_objects:
                        if self.calculate_distance(arm, obj) < 120:
                            left_arm_near_count += 1
                            break
        
        # Prioritize right arm transport detection
        return right_arm_near_count >= 3 or (right_arm_near_count >= 2 and left_arm_near_count >= 1)
    
    def update_temporal_buffers(self, frame_data: dict):
        """Update temporal buffers for context awareness"""
        self.detection_buffer.append(frame_data)
        
        # Extract main action from tags for buffer
        main_action = 'idle'
        tags = frame_data.get('tags', [])
        
        if 'pick' in tags:
            main_action = 'pick'
        elif 'place' in tags:
            main_action = 'place'
        elif 'transport' in tags:
            main_action = 'transport'
        
        self.action_buffer.append(main_action)
    
    def update_action_confidence(self, action: str, confidence: float):
        """Update action confidence with smoothing"""
        self.action_confidences[action].append(confidence)
    
    def get_smoothed_confidence(self, action: str) -> float:
        """Get smoothed confidence for an action"""
        if action in self.action_confidences and self.action_confidences[action]:
            return np.mean(list(self.action_confidences[action]))
        return 0.5
    
    def create_enhanced_segments(self, frame_predictions: list) -> list:
        """
        Enhanced action segmentation with temporal smoothing and validation
        """
        segments = []
        current_action = 'idle'
        start_frame = 0
        action_frames = []
        
        # Extract action sequence
        action_sequence = []
        for frame_data in frame_predictions:
            tags = frame_data.get('tags', [])
            frame_action = 'idle'
            
            # Prioritize actions in specific order
            if 'pick' in tags:
                frame_action = 'pick'
            elif 'place' in tags:
                frame_action = 'place'
            elif 'transport' in tags:
                frame_action = 'transport'
            
            action_sequence.append((frame_data['frame_id'], frame_action))
        
        # Apply temporal smoothing
        smoothed_actions = self.temporal_smooth_actions(action_sequence)
        
        # Create segments from smoothed actions
        for i, (frame_id, action) in enumerate(smoothed_actions):
            if action != current_action:
                # End previous segment if it meets minimum length
                if current_action != 'idle' and len(action_frames) >= self.min_action_frames:
                    segment_confidence = self.calculate_segment_confidence(action_frames)
                    
                    segments.append({
                        'action': current_action,
                        'start_frame': start_frame,
                        'end_frame': action_frames[-1]['frame_id'],
                        'confidence': segment_confidence,
                        'frames': len(action_frames),
                        'timestamp_start': action_frames[0].get('timestamp', 0),
                        'timestamp_end': action_frames[-1].get('timestamp', 0)
                    })
                
                # Start new segment
                current_action = action
                start_frame = frame_id
                action_frames = [frame_predictions[frame_id]]
            else:
                action_frames.append(frame_predictions[frame_id])
        
        # Add final segment
        if current_action != 'idle' and len(action_frames) >= self.min_action_frames:
            segment_confidence = self.calculate_segment_confidence(action_frames)
            
            segments.append({
                'action': current_action,
                'start_frame': start_frame,
                'end_frame': action_frames[-1]['frame_id'],
                'confidence': segment_confidence,
                'frames': len(action_frames),
                'timestamp_start': action_frames[0].get('timestamp', 0),
                'timestamp_end': action_frames[-1].get('timestamp', 0)
            })
        
        return segments
    
    def temporal_smooth_actions(self, action_sequence: list) -> list:
        """
        Apply temporal smoothing to action sequence to reduce noise
        """
        if len(action_sequence) < 3:
            return action_sequence
        
        smoothed = []
        
        for i in range(len(action_sequence)):
            frame_id, current_action = action_sequence[i]
            
            # Look at context window
            start = max(0, i - 2)
            end = min(len(action_sequence), i + 3)
            context = action_sequence[start:end]
            
            # Count actions in context
            action_counts = {}
            for _, action in context:
                action_counts[action] = action_counts.get(action, 0) + 1
            
            # Determine dominant action in context
            dominant_action = max(action_counts.items(), key=lambda x: x[1])[0]
            
            # Only change if dominant action is strong enough
            if action_counts.get(dominant_action, 0) >= 3:
                smoothed.append((frame_id, dominant_action))
            else:
                smoothed.append((frame_id, current_action))
        
        return smoothed
    
    def calculate_segment_confidence(self, action_frames: list) -> float:
        """Calculate confidence for an action segment"""
        if not action_frames:
            return 0.0
        
        confidences = []
        
        for frame in action_frames:
            tags = frame.get('tags', [])
            detections = frame.get('detections', [])
            
            # Base confidence on detection quality and tag consistency
            frame_confidence = 0.5
            
            # Boost confidence for high-quality detections
            if detections:
                avg_detection_conf = np.mean([d.get('confidence', 0) for d in detections])
                frame_confidence += avg_detection_conf * 0.3
            
            # Boost for consistent tags
            main_action = None
            if 'pick' in tags:
                main_action = 'pick'
            elif 'place' in tags:
                main_action = 'place'
            
            if main_action:
                frame_confidence += 0.2
            
            confidences.append(min(frame_confidence, 1.0))
        
        return np.mean(confidences)
    
    # Keep all your original methods for compatibility
    def extract_detections(self, results) -> list:
        """Original method for backward compatibility"""
        return self.extract_enhanced_detections(results, 0)
    
    def extract_action_tags(self, results, frame_id: int = None, image_name: str = None) -> list:
        """Original method for backward compatibility"""
        return self.extract_action_tags_with_context(results, frame_id, None, image_name)
    
    def create_simple_segments(self, frame_predictions: list) -> list:
        """
        Simple fallback method to create action segments when enhanced method is not available
        """
        segments = []
        current_action = None
        start_frame = None
        action_buffer = []
        
        for frame_data in frame_predictions:
            tags = frame_data.get('tags', [])
            
            # Determine action from tags
            if 'pick' in tags:
                frame_action = 'pick'
            elif 'place' in tags:
                frame_action = 'place'
            else:
                frame_action = 'idle'
            
            if frame_action != current_action:
                # End previous segment
                if current_action and len(action_buffer) >= 3:
                    segments.append({
                        'action': current_action,
                        'start_frame': start_frame,
                        'end_frame': action_buffer[-1]['frame_id'],
                        'confidence': 0.8,
                        'frames': len(action_buffer)
                    })
                
                # Start new segment
                current_action = frame_action
                start_frame = frame_data['frame_id']
                action_buffer = [frame_data]
            else:
                action_buffer.append(frame_data)
        
        # Don't forget the last segment
        if current_action and len(action_buffer) >= 3:
            segments.append({
                'action': current_action,
                'start_frame': start_frame,
                'end_frame': action_buffer[-1]['frame_id'],
                'confidence': 0.8,
                'frames': len(action_buffer)
            })
        
        return segments
    
    def load_tags_from_file(self, image_name: str) -> list:
        """
        Load tags from tag files created by train_fixed.py
        """
        tags = []
        
        # Try to find tag file for this image
        base_name = os.path.splitext(image_name)[0]
        tag_file_path = os.path.join(self.tag_files_dir, "train", f"{base_name}_tags.txt")
        
        if not os.path.exists(tag_file_path):
            # Try validation directory
            tag_file_path = os.path.join(self.tag_files_dir, "val", f"{base_name}_tags.txt")
        
        if os.path.exists(tag_file_path):
            try:
                with open(tag_file_path, 'r') as f:
                    tags = [line.strip() for line in f.readlines() if line.strip()]
            except Exception as e:
                print(f"Error reading tag file {tag_file_path}: {e}")
        
        return tags
    
    def identify_video_from_path(self, video_path: str) -> str:
        """Identify which video (video1 or video2) from the path"""
        video_name = os.path.basename(video_path)
        if 'video1' in video_name.lower():
            return 'video1'
        elif 'video2' in video_name.lower():
            return 'video2'
        else:
            return 'unknown'
    
    def map_frame_to_dataset(self, frame_id: int, video_name: str) -> str:
        """Map video frame to dataset image name"""
        # Your dataset uses frame numbers like video1_mp4-0143, video2_mp4-0062
        # We need to map continuous frame_id to these specific frame numbers
        
        if video_name == 'video1':
            # Video1 frames seem to be in the 0-200 range based on your dataset
            if frame_id < 200:
                return f"video1_mp4-{frame_id:04d}"
            else:
                return f"video1_mp4-{frame_id % 200:04d}"
        elif video_name == 'video2':
            # Video2 frames seem to be in different range
            if frame_id < 200:
                return f"video2_mp4-{frame_id:04d}"
            else:
                return f"video2_mp4-{frame_id % 200:04d}"
        else:
            return f"unknown_mp4-{frame_id:04d}"
    
    def find_matching_tag_file(self, frame_id: int, video_name: str) -> str:
        """Find the best matching tag file for a given frame"""
        # First try exact match
        frame_pattern = self.map_frame_to_dataset(frame_id, video_name)
        
        # Search for tag files that match this pattern
        tag_files_dir = self.tag_files_dir
        for split in ['train', 'val']:
            split_dir = os.path.join(tag_files_dir, split)
            if os.path.exists(split_dir):
                for tag_file in os.listdir(split_dir):
                    if tag_file.endswith('_tags.txt'):
                        # Extract frame info from filename
                        base_name = tag_file.replace('_tags.txt', '')
                        if frame_pattern in base_name:
                            return os.path.join(split_dir, tag_file)
        
        # If no exact match, try to find closest frame
        return self.find_closest_tag_file(frame_id, video_name)
    
    def find_closest_tag_file(self, frame_id: int, video_name: str) -> str:
        """Find the closest tag file when exact match not found"""
        tag_files_dir = self.tag_files_dir
        best_match = None
        min_distance = float('inf')
        
        for split in ['train', 'val']:
            split_dir = os.path.join(tag_files_dir, split)
            if os.path.exists(split_dir):
                for tag_file in os.listdir(split_dir):
                    if tag_file.endswith('_tags.txt') and video_name in tag_file:
                        # Extract frame number from filename
                        try:
                            # Extract number from filename like video1_mp4-0143
                            import re
                            match = re.search(r'(\d{4})', tag_file)
                            if match:
                                file_frame = int(match.group(1))
                                distance = abs(frame_id - file_frame)
                                if distance < min_distance:
                                    min_distance = distance
                                    best_match = os.path.join(split_dir, tag_file)
                        except:
                            continue
        
        return best_match
    
    def load_tags_for_video_frame(self, frame_id: int, video_name: str) -> list:
        """Load tags for a specific video frame with improved matching"""
        tags = []
        
        # Try to find matching tag file
        tag_file_path = self.find_matching_tag_file(frame_id, video_name)
        
        if tag_file_path and os.path.exists(tag_file_path):
            try:
                with open(tag_file_path, 'r') as f:
                    tags = [line.strip() for line in f.readlines() if line.strip()]
                print(f"Loaded tags for frame {frame_id} from {os.path.basename(tag_file_path)}: {tags}")
            except Exception as e:
                print(f"Error reading tag file {tag_file_path}: {e}")
        
        return tags
    
    def infer_gripper_state(self, detection: dict, arm_name: str) -> str:
        """
        Original gripper state inference for backward compatibility
        """
        bbox = detection['bbox']
        width = bbox[2] - bbox[0]
        height = bbox[3] - bbox[1]
        aspect_ratio = width / height if height > 0 else 1
        
        # Map arm names to match your dataset format
        if 'Left' in arm_name:
            arm_prefix = 'left_arm'
        elif 'Right' in arm_name:
            arm_prefix = 'right_arm'
        else:
            arm_prefix = arm_name.lower()
        
        # Simple heuristic
        if aspect_ratio > 2.0:
            return f"{arm_prefix}_open"
        elif aspect_ratio < 1.2:
            return f"{arm_prefix}_close"
        else:
            return f"{arm_prefix}_partial"
    
    def infer_actions_from_context(self, tags: list, detections: list) -> list:
        """
        Original action inference for backward compatibility
        """
        actions = []
        
        # Check for pick conditions
        if self.is_pick_condition(tags, detections):
            actions.append('pick')
        
        # Check for place conditions  
        elif self.is_place_condition(tags, detections):
            actions.append('place')
        
        return actions
    
    def is_pick_condition(self, tags: list, detections: list) -> bool:
        """Original pick condition check"""
        has_closed_gripper = any('close' in tag for tag in tags)
        has_object_nearby = any('object_' in tag for tag in tags)
        
        return has_closed_gripper and has_object_nearby
    
    def is_place_condition(self, tags: list, detections: list) -> bool:
        """Original place condition check"""
        has_open_gripper = any('open' in tag for tag in tags)
        has_object_at_dest = any('object_pen_holder' in tag for tag in tags)
        
        return has_open_gripper and has_object_at_dest
    
    def integrate_with_tracking(self, tracking_csv: str, output_path: str) -> pd.DataFrame:
        """
        Alternative: Integrate with existing tracking data
        Use this if you want to combine with your ByteTrack results
        """
        print("Loading tracking data...")
        tracking_df = pd.read_csv(tracking_csv)
        
        print("Creating frame predictions from tracking...")
        frame_predictions = []
        
        for frame_id, frame_group in tracking_df.groupby('frame_id'):
            frame_data = {
                'frame_id': frame_id,
                'detections': self.format_detections_from_tracking(frame_group),
                'tags': self.infer_tags_from_tracking(frame_group)
            }
            frame_predictions.append(frame_data)
        
        print("Detecting action segments...")
        if self.action_detector:
            action_segments = self.action_detector.detect_action_segments(frame_predictions)
        else:
            # Use enhanced segmentation
            action_segments = self.create_enhanced_segments(frame_predictions)

    def generate_annotated_video(self, video_path: str, output_video_path: str, output_path: str) -> str:
        """Generate an annotated video showing live action segmentation overlays."""
        print(f"Generating annotated video for: {video_path}")
        os.makedirs(os.path.dirname(output_video_path), exist_ok=True)

        # First, run detection to get per-frame tags and segments
        frame_predictions_df = self.process_video_with_actions(video_path, output_path)
        # The above method returns segments_df, but we also accumulated frames internally. Re-run lightweight to collect tags
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        # Build frame->action map from segments
        frame_to_action = {}
        if not frame_predictions_df.empty:
            for _, seg in frame_predictions_df.iterrows():
                for f in range(int(seg['start_frame']), int(seg['end_frame']) + 1):
                    frame_to_action[f] = seg['action']

        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(output_video_path, fourcc, fps if fps > 0 else 25.0, (width, height))

        # Colors for actions
        action_colors = {
            'pick': (0, 255, 0),        # Green
            'place': (0, 165, 255),     # Orange
            'transport': (255, 0, 0),   # Blue
            'idle': (200, 200, 200)     # Gray
        }

        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        frame_id = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            current_action = frame_to_action.get(frame_id, 'idle')
            color = action_colors.get(current_action, (200, 200, 200))

            # Draw top banner
            banner_h = max(30, int(0.06 * height))
            cv2.rectangle(frame, (0, 0), (width, banner_h), color, thickness=-1)
            text = f"Action: {current_action.upper()}  |  Frame: {frame_id}"
            cv2.putText(frame, text, (10, int(banner_h*0.7)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)

            writer.write(frame)
            frame_id += 1

        cap.release()
        writer.release()
        print(f"Annotated video saved: {output_video_path}")
        return output_video_path
        
        segments_df = pd.DataFrame(action_segments)
        self.save_results(segments_df, output_path, "tracking_integration")
        
        return segments_df
    
    def format_detections_from_tracking(self, frame_group: pd.DataFrame) -> list:
        """Format tracking data for action detection"""
        detections = []
        for _, detection in frame_group.iterrows():
            detections.append({
                'class_name': detection['class_name'],
                'center_x': detection['center_x'],
                'center_y': detection['center_y'],
                'tracker_id': detection['tracker_id'],
                'bbox': detection.get('bbox', [])
            })
        return detections
    
    def infer_tags_from_tracking(self, frame_group: pd.DataFrame) -> list:
        """Infer action tags from tracking data"""
        tags = []
        
        for _, detection in frame_group.iterrows():
            class_name = detection['class_name']
            
            if 'Robotic_Arm' in class_name:
                # Infer gripper state from tracking data
                arm_name = 'left_arm' if 'Left' in class_name else 'right_arm'
                gripper_state = self.infer_gripper_state_from_tracking(detection)
                if gripper_state:
                    tags.append(f"{arm_name}_{gripper_state}")
            
            elif class_name in ['Pen', 'Pen_holder']:
                tags.append(f"object_{class_name.lower()}")
        
        return tags
    
    def infer_gripper_state_from_tracking(self, detection: pd.Series) -> str:
        """Infer gripper state from tracking data"""
        bbox = detection.get('bbox', [])
        if len(bbox) == 4:
            width = bbox[2] - bbox[0]
            height = bbox[3] - bbox[1]
            aspect_ratio = width / height if height > 0 else 1
            
            if aspect_ratio > 1.8:
                return 'open'
            elif aspect_ratio < 1.2:
                return 'close'
            else:
                return 'partial'
        return 'unknown'
    
    def save_results(self, segments_df: pd.DataFrame, output_path: str, source: str):
        """Save action detection results"""
        # Create output directory and subdirectories
        os.makedirs(output_path, exist_ok=True)
        
        # Handle different source types for better organization
        if isinstance(source, str) and source.endswith('.mp4'):
            # Extract video name for better organization
            video_name = os.path.splitext(os.path.basename(source))[0]
            source_name = f"video_{video_name}"
        else:
            source_name = str(source).replace('/', '_').replace('\\', '_')
        
        # Save as CSV
        csv_path = f"{output_path}/action_segments_{source_name}.csv"
        segments_df.to_csv(csv_path, index=False)
        
        # Save as JSON
        json_path = f"{output_path}/action_segments_{source_name}.json"
        results_json = segments_df.to_dict('records')
        with open(json_path, 'w') as f:
            json.dump(results_json, f, indent=2)
        
        print(f"Results saved to:")
        print(f"   - {csv_path}")
        print(f"   - {json_path}")
        
        # Save summary
        self.save_summary(segments_df, output_path, source_name)

    def save_summary(self, segments_df: pd.DataFrame, output_path: str, source: str):
        """Save action detection summary"""
        summary_path = f"{output_path}/action_summary_{source}.txt"
        
        with open(summary_path, 'w') as f:
            f.write("ACTION DETECTION SUMMARY\n")
            f.write("=" * 40 + "\n")
            f.write(f"Source: {source}\n")
            f.write(f"Total segments: {len(segments_df)}\n\n")
            
            if not segments_df.empty:
                action_counts = segments_df['action'].value_counts()
                f.write("ACTION BREAKDOWN:\n")
                f.write("-" * 20 + "\n")
                
                for action, count in action_counts.items():
                    action_data = segments_df[segments_df['action'] == action]
                    avg_conf = action_data['confidence'].mean()
                    avg_frames = action_data['frames'].mean()
                    
                    f.write(f"{action.upper()}:\n")
                    f.write(f"  Count: {count}\n")
                    f.write(f"  Avg Confidence: {avg_conf:.3f}\n")
                    f.write(f"  Avg Duration: {avg_frames:.1f} frames\n")
                    
                    # Show segment details
                    f.write("  Segments:\n")
                    for _, segment in action_data.iterrows():
                        f.write(f"    - Frames {segment['start_frame']}-{segment['end_frame']} ")
                        f.write(f"(conf: {segment['confidence']:.3f})\n")
                    f.write("\n")
        
        print(f"   - {summary_path}")

def main():
    """Main function with multiple processing options"""
    print("Enhanced Action Detection with Dataset Tags")
    print("=" * 50)
    
    # Path to your trained object detection model
    model_path = "models/trained_models/coco_gripper_detector/weights/best.pt"
    
    if not os.path.exists(model_path):
        print(f"Trained model not found: {model_path}")
        print("Please run: python src/train_fixed.py first")
        return
    
    # Path to tag mapping from your dataset
    tag_mapping_path = "datasets/tag_analysis/image_tag_mapping.json"
    
    # Initialize with trained model and tag mapping
    integrator = ActionIntegration(model_path, tag_mapping_path)
    
    # Choose processing method:
    print("\nSelect processing method:")
    print("1. Process video directly with model")
    print("2. Integrate with existing tracking data")
    print("3. Process dataset images with tag files")
    print("4. Generate annotated video with live action overlays")
    
    choice = input("Enter choice (1, 2, 3, or 4): ").strip()
    
    output_path = "outputs/action_detection"
    
    try:
        if choice == "1":
            # Process video directly
            video_path = "data/raw_videos/pickup1.mp4"
            print(f"\nProcessing video: {video_path}")
            segments_df = integrator.process_video_with_actions(video_path, output_path)
            
        elif choice == "2":
            # Integrate with tracking
            tracking_csv = "outputs/tracking_data.csv"
            print(f"\nIntegrating with tracking: {tracking_csv}")
            segments_df = integrator.integrate_with_tracking(tracking_csv, output_path)
            
        elif choice == "3":
            # Process dataset images with tag files
            images_dir = "datasets/yolov8_final_dataset/images/train"
            print(f"\nProcessing dataset images: {images_dir}")
            segments_df = integrator.process_images_with_tags(images_dir, output_path)
        
        elif choice == "4":
            # Generate annotated video
            video_path = "data/raw_videos/place1.mp4"
            output_video_path = "outputs/action_detection/annotated_place2.mp4"
            print(f"\nGenerating annotated video: {output_video_path}")
            integrator.generate_annotated_video(video_path, output_video_path, output_path)
            print("\nAction detection completed! Annotated video created.")
            return
            
        else:
            print("Invalid choice")
            return
        
        # Display results
        print(f"\nAction detection completed!")
        print(f"Detected {len(segments_df)} action segments")
        
        if not segments_df.empty:
            print("\nDetected segments:")
            for _, segment in segments_df.iterrows():
                print(f"   - {segment['action'].upper()}: "
                      f"frames {segment['start_frame']}-{segment['end_frame']} "
                      f"(confidence: {segment['confidence']:.3f})")
        
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()