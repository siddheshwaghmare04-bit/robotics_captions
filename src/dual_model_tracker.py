# """
# dual_model_tracker.py - Dual Model Object Detection and Tracking
# Uses: Fine-tuned model for robotic arms + Pre-trained COCO for objects
# """

# import cv2
# from ultralytics import YOLO
# import supervision as sv
# import pandas as pd
# import numpy as np
# import os
# from collections import defaultdict
# import argparse

# class DualModelRoboticTracker:
#     """
#     Uses two YOLO models:
#     1. Fine-tuned model for robotic arms (high precision needed)
#     2. Pre-trained COCO model for common objects (pen, apple, etc.)
#     """
    
#     def __init__(self, robotic_model_path, use_pretrained_for_objects=True):
#         """
#         Args:
#             robotic_model_path: Path to fine-tuned robotic arm model
#             use_pretrained_for_objects: Use YOLOv8 COCO model for common objects
#         """
#         # Model 1: Fine-tuned for robotic arms
#         print(f"📦 Loading robotic arm detection model from: {robotic_model_path}")
#         if not os.path.exists(robotic_model_path):
#             raise FileNotFoundError(f"Robotic model not found: {robotic_model_path}")
        
#         self.robotic_model = YOLO(robotic_model_path)
#         print(f"✅ Robotic model loaded. Classes: {self.robotic_model.names}")
        
#         # Model 2: Pre-trained COCO model for common objects
#         self.use_pretrained = use_pretrained_for_objects
#         if self.use_pretrained:
#             print("📦 Loading pre-trained COCO model for object detection...")
#             self.object_model = YOLO('yolov8n.pt')  # yolov8n is fastest, use yolov8m for accuracy
#             print(f"✅ COCO model loaded with {len(self.object_model.names)} classes")
        
#         # Tracking and annotation
#         self.tracker = sv.ByteTrack()
#         self.box_annotator = sv.BoxAnnotator()
#         self.label_annotator = sv.LabelAnnotator()
        
#         # Define which COCO classes to detect (customize this list!)
#         self.coco_object_classes = {
#             39: 'bottle',
#             40: 'wine_glass',
#             41: 'cup',
#             42: 'fork',
#             43: 'knife',
#             44: 'spoon',
#             45: 'bowl',
#             46: 'banana',
#             47: 'apple',
#             48: 'sandwich',
#             49: 'orange',
#             51: 'carrot',
#             53: 'pizza',
#             54: 'donut',
#             55: 'cake',
#             56: 'chair',
#             63: 'laptop',
#             64: 'mouse',
#             65: 'remote',
#             66: 'keyboard',
#             67: 'cell_phone',
#             73: 'book',
#             76: 'scissors',
#             77: 'teddy_bear',
#             78: 'hair_drier',
#             79: 'toothbrush',
#             84: 'vase',
#         }
        
#         print(f"🎯 Tracking {len(self.coco_object_classes)} object types from COCO")
        
#     def _calculate_iou(self, box1, box2):
#         """Calculate Intersection over Union between two boxes"""
#         x1_min, y1_min, x1_max, y1_max = box1
#         x2_min, y2_min, x2_max, y2_max = box2
        
#         # Intersection area
#         inter_x_min = max(x1_min, x2_min)
#         inter_y_min = max(y1_min, y2_min)
#         inter_x_max = min(x1_max, x2_max)
#         inter_y_max = min(y1_max, y2_max)
        
#         if inter_x_max < inter_x_min or inter_y_max < inter_y_min:
#             return 0.0
        
#         inter_area = (inter_x_max - inter_x_min) * (inter_y_max - inter_y_min)
        
#         # Union area
#         box1_area = (x1_max - x1_min) * (y1_max - y1_min)
#         box2_area = (x2_max - x2_min) * (y2_max - y2_min)
#         union_area = box1_area + box2_area - inter_area
        
#         return inter_area / union_area if union_area > 0 else 0.0
    
#     def merge_detections(self, robotic_detections, object_detections):
#         """
#         Merge detections from both models intelligently.
#         Prioritizes robotic arm detections and filters object detections.
#         """
#         merged_boxes = []
#         merged_confidences = []
#         merged_class_ids = []
#         merged_class_names = []
        
#         # Add all robotic arm detections first
#         if robotic_detections is not None and len(robotic_detections) > 0:
#             for i in range(len(robotic_detections)):
#                 bbox = robotic_detections.xyxy[i].tolist()
#                 confidence = float(robotic_detections.confidence[i])
#                 class_id = int(robotic_detections.class_id[i])
#                 class_name = self.robotic_model.names[class_id]
                
#                 merged_boxes.append(bbox)
#                 merged_confidences.append(confidence)
#                 merged_class_ids.append(class_id)
#                 merged_class_names.append(class_name)
        
#         # Add filtered object detections
#         if object_detections is not None and len(object_detections) > 0:
#             for i in range(len(object_detections)):
#                 bbox = object_detections.xyxy[i].tolist()
#                 confidence = float(object_detections.confidence[i])
#                 class_id = int(object_detections.class_id[i])
                
#                 # Filter: Only include classes we care about
#                 if class_id in self.coco_object_classes:
#                     class_name = self.coco_object_classes[class_id]
                    
#                     # Check if this detection overlaps with robotic arms (avoid double detection)
#                     overlaps = False
#                     num_robotic = len(robotic_detections) if robotic_detections is not None else 0
#                     for j in range(num_robotic):
#                         rob_bbox = merged_boxes[j]
#                         if self._calculate_iou(bbox, rob_bbox) > 0.3:  # 30% overlap threshold
#                             overlaps = True
#                             break
                    
#                     # Only add if no overlap and good confidence
#                     if not overlaps and confidence > 0.4:
#                         merged_boxes.append(bbox)
#                         merged_confidences.append(confidence)
#                         # Assign unique class ID to avoid conflicts (add offset)
#                         merged_class_ids.append(1000 + class_id)
#                         merged_class_names.append(class_name)
        
#         return merged_boxes, merged_confidences, merged_class_ids, merged_class_names
    
#     def process_video(self, video_path, output_path=None, conf_threshold_robotic=0.25, 
#                      conf_threshold_objects=0.4):
#         """
#         Process video with dual model detection.
        
#         Args:
#             video_path: Path to input video
#             output_path: Output directory
#             conf_threshold_robotic: Confidence threshold for robotic arms (lower = more sensitive)
#             conf_threshold_objects: Confidence threshold for objects (higher = more selective)
#         """
#         if not os.path.exists(video_path):
#             raise FileNotFoundError(f"Video not found: {video_path}")
        
#         cap = cv2.VideoCapture(video_path)
#         if not cap.isOpened():
#             raise ValueError(f"Cannot open video: {video_path}")
        
#         fps = int(cap.get(cv2.CAP_PROP_FPS))
#         total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
#         if output_path:
#             width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
#             height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
#             os.makedirs(output_path, exist_ok=True)
            
#             video_output_path = os.path.join(output_path, 'dual_model_tracking.mp4')
#             fourcc = cv2.VideoWriter_fourcc(*'mp4v')
#             out = cv2.VideoWriter(video_output_path, fourcc, fps, (width, height))
        
#         frame_data_list = []
#         frame_id = 0
        
#         print(f"\n🎬 Processing video: {video_path}")
#         print(f"📊 Total frames: {total_frames}, FPS: {fps}")
#         print(f"⚙️  Confidence thresholds - Robotic: {conf_threshold_robotic}, Objects: {conf_threshold_objects}")
        
#         while True:
#             ret, frame = cap.read()
#             if not ret:
#                 break
            
#             timestamp = frame_id / fps if fps > 0 else frame_id / 30.0
            
#             # Run BOTH models
#             robotic_results = self.robotic_model(frame, conf=conf_threshold_robotic, verbose=False)[0]
#             robotic_detections = sv.Detections.from_ultralytics(robotic_results)
            
#             object_detections = None
#             if self.use_pretrained:
#                 object_results = self.object_model(frame, conf=conf_threshold_objects, verbose=False)[0]
#                 object_detections = sv.Detections.from_ultralytics(object_results)
            
#             # Merge detections from both models
#             boxes, confidences, class_ids, class_names = self.merge_detections(
#                 robotic_detections, object_detections
#             )
            
#             # Create combined detections for tracking
#             if len(boxes) > 0:
#                 combined_detections = sv.Detections(
#                     xyxy=np.array(boxes),
#                     confidence=np.array(confidences),
#                     class_id=np.array(class_ids)
#                 )
                
#                 # Update tracker
#                 combined_detections = self.tracker.update_with_detections(combined_detections)
#             else:
#                 combined_detections = sv.Detections.empty()
            
#             # Organize detections by category
#             frame_objects = defaultdict(list)
            
#             for i in range(len(combined_detections)):
#                 bbox = combined_detections.xyxy[i].tolist()
#                 class_id = int(combined_detections.class_id[i])
#                 tracker_id = int(combined_detections.tracker_id[i]) if combined_detections.tracker_id is not None and len(combined_detections.tracker_id) > i else -1
#                 confidence = float(combined_detections.confidence[i]) if combined_detections.confidence is not None and len(combined_detections.confidence) > i else 0.0
                
#                 # Determine class name based on model
#                 if class_id < 1000:  # Robotic model
#                     class_name = self.robotic_model.names[class_id]
#                 else:  # COCO model
#                     coco_id = class_id - 1000
#                     class_name = self.coco_object_classes.get(coco_id, f"object_{coco_id}")
                
#                 center_x = (bbox[0] + bbox[2]) / 2
#                 center_y = (bbox[1] + bbox[3]) / 2
                
#                 frame_objects[class_name].append({
#                     'tracker_id': tracker_id,
#                     'center_x': center_x,
#                     'center_y': center_y,
#                     'confidence': confidence
#                 })
            
#             # Build frame data
#             frame_data = self._build_frame_data(frame_id, timestamp, frame_objects)
#             frame_data_list.append(frame_data)
            
#             # Annotate frame
#             if len(combined_detections) > 0:
#                 labels = []
#                 for i in range(len(combined_detections)):
#                     class_id = int(combined_detections.class_id[i])
#                     if class_id < 1000:
#                         name = self.robotic_model.names[class_id]
#                     else:
#                         name = self.coco_object_classes.get(class_id - 1000, "object")
                    
#                     conf = float(combined_detections.confidence[i]) if combined_detections.confidence is not None else 0.0
#                     labels.append(f"{name} {conf:.2f}")
                
#                 annotated_frame = self.box_annotator.annotate(
#                     scene=frame.copy(),
#                     detections=combined_detections
#                 )
#                 annotated_frame = self.label_annotator.annotate(
#                     scene=annotated_frame,
#                     detections=combined_detections,
#                     labels=labels
#                 )
#             else:
#                 annotated_frame = frame.copy()
            
#             if output_path:
#                 out.write(annotated_frame)
#                 # Save sample frames
#                 if frame_id % 100 == 0:
#                     cv2.imwrite(f"{output_path}/frame_{frame_id:06d}.jpg", annotated_frame)
            
#             frame_id += 1
#             if frame_id % 100 == 0:
#                 print(f"🔄 Processed {frame_id}/{total_frames} frames ({frame_id/total_frames*100:.1f}%)")
        
#         cap.release()
#         if output_path:
#             out.release()
#             print(f"✅ Video saved to: {video_output_path}")
        
#         print(f"✅ Processing complete! Total frames: {frame_id}")
#         return pd.DataFrame(frame_data_list)
    
#     def _build_frame_data(self, frame_id, timestamp, frame_objects):
#         """Build frame data dictionary compatible with action recognition"""
#         frame_data = {
#             'frame_no': frame_id,
#             'timestamp': round(timestamp, 3)
#         }
        
#         # Map robotic arm classes to hand prefixes
#         arm_mapping = {
#             'Right_Robotic_Arm': 'right_hand',
#             'Left_Robotic_Arm': 'left_hand',
#             'RRA': 'right_hand',
#             'LRA': 'left_hand',
#         }
        
#         # Add robotic arm coordinates
#         for arm_class, hand_prefix in arm_mapping.items():
#             if arm_class in frame_objects and frame_objects[arm_class]:
#                 arm = frame_objects[arm_class][0]  # Take first detection
#                 frame_data[f'{hand_prefix}_track_id'] = arm['tracker_id']
#                 frame_data[f'{hand_prefix}_x_center'] = round(arm['center_x'], 2)
#                 frame_data[f'{hand_prefix}_y_center'] = round(arm['center_y'], 2)
#             else:
#                 frame_data[f'{hand_prefix}_track_id'] = -1
#                 frame_data[f'{hand_prefix}_x_center'] = 0
#                 frame_data[f'{hand_prefix}_y_center'] = 0
        
#         # Add object coordinates (up to 10 objects)
#         object_counter = 1
#         for class_name in sorted(frame_objects.keys()):
#             if class_name not in arm_mapping.keys():
#                 for obj in frame_objects[class_name]:
#                     if object_counter <= 10:
#                         frame_data[f'object_{object_counter}_name'] = class_name
#                         frame_data[f'object_{object_counter}_x_center'] = round(obj['center_x'], 2)
#                         frame_data[f'object_{object_counter}_y_center'] = round(obj['center_y'], 2)
#                         frame_data[f'object_{object_counter}_confidence'] = round(obj['confidence'], 3)
#                         object_counter += 1
        
#         # Fill remaining object slots
#         for i in range(object_counter, 11):
#             frame_data[f'object_{i}_name'] = 'none'
#             frame_data[f'object_{i}_x_center'] = 0
#             frame_data[f'object_{i}_y_center'] = 0
#             frame_data[f'object_{i}_confidence'] = 0
        
#         return frame_data


# def main():
#     parser = argparse.ArgumentParser(description='Dual Model Object Detection and Tracking')
#     parser.add_argument('--robotic_model', type=str, 
#                        default='models/trained_models/gripper_detector_corrected/weights/best.pt',
#                        help='Path to fine-tuned robotic arm model')
#     parser.add_argument('--video', type=str, 
#                        default='data/raw_videos/fruits.mp4',
#                        help='Path to input video')
#     parser.add_argument('--output', type=str, 
#                        default='outputs/dual_model_tracking',
#                        help='Output directory')
#     parser.add_argument('--conf_robotic', type=float, default=0.25,
#                        help='Confidence threshold for robotic arms')
#     parser.add_argument('--conf_objects', type=float, default=0.4,
#                        help='Confidence threshold for objects')
#     parser.add_argument('--no_pretrained', action='store_true',
#                        help='Disable pre-trained COCO model (use only robotic model)')
    
#     args = parser.parse_args()
    
#     print("="*60)
#     print("🤖 DUAL MODEL ROBOTIC TRACKER")
#     print("="*60)
    
#     # Initialize tracker
#     tracker = DualModelRoboticTracker(
#         robotic_model_path=args.robotic_model,
#         use_pretrained_for_objects=not args.no_pretrained
#     )
    
#     # Process video
#     frame_data_df = tracker.process_video(
#         video_path=args.video,
#         output_path=args.output,
#         conf_threshold_robotic=args.conf_robotic,
#         conf_threshold_objects=args.conf_objects
#     )
    
#     # Save detection data
#     csv_path = os.path.join(args.output, 'detections.csv')
#     frame_data_df.to_csv(csv_path, index=False)
#     print(f"\n✅ Detection data saved to: {csv_path}")
    
#     # Summary
#     print(f"\n📊 SUMMARY:")
#     print(f"Total frames processed: {len(frame_data_df)}")
    
#     # Count detected objects
#     object_types = set()
#     for col in frame_data_df.columns:
#         if col.endswith('_name'):
#             unique_objects = frame_data_df[col].unique()
#             object_types.update([obj for obj in unique_objects if obj != 'none'])
    
#     print(f"Detected object types: {sorted(object_types)}")
#     print(f"\nFirst 3 rows of detection data:")
#     print(frame_data_df.head(3).to_string())
    
#     print(f"\n🎉 Processing complete! Check output at: {args.output}")


# if __name__ == "__main__":
#     main()

"""
dual_model_tracker.py - Dual Model Object Detection and Tracking
Uses: Fine-tuned model for robotic arms + Pre-trained COCO for objects
"""

import cv2
from ultralytics import YOLO
import supervision as sv
import pandas as pd
import numpy as np
import os
from collections import defaultdict
import argparse

class DualModelRoboticTracker:
    """
    Uses two YOLO models:
    1. Fine-tuned model for robotic arms (high precision needed)
    2. Pre-trained YOLOv8m COCO model for common objects (pen, apple, etc.)
    """
    
    def __init__(self, robotic_model_path, use_pretrained_for_objects=True, 
                 exclude_robotic_classes=None):
        """
        Args:
            robotic_model_path: Path to fine-tuned robotic arm model
            use_pretrained_for_objects: Use YOLOv8m COCO model for common objects
            exclude_robotic_classes: List of class names to exclude from robotic model
        """
        # Model 1: Fine-tuned for robotic arms
        print(f"📦 Loading robotic arm detection model from: {robotic_model_path}")
        if not os.path.exists(robotic_model_path):
            raise FileNotFoundError(f"Robotic model not found: {robotic_model_path}")
        
        self.robotic_model = YOLO(robotic_model_path)
        print(f"✅ Robotic model loaded. Classes: {self.robotic_model.names}")
        
        # Set up class filtering for robotic model
        self.exclude_robotic_classes = exclude_robotic_classes or []
        if self.exclude_robotic_classes:
            print(f"🚫 Excluding classes from robotic model: {self.exclude_robotic_classes}")
            
            # Create mapping of class names to class IDs for exclusion
            self.exclude_robotic_class_ids = []
            for class_name in self.exclude_robotic_classes:
                for class_id, name in self.robotic_model.names.items():
                    if name.lower() == class_name.lower():
                        self.exclude_robotic_class_ids.append(class_id)
                        print(f"   - Excluding '{name}' (class ID: {class_id})")
            
            print(f"📋 Final robotic model classes after exclusion: {self.get_filtered_robotic_classes()}")
        
        # Model 2: Pre-trained YOLOv8m COCO model for common objects (better accuracy)
        self.use_pretrained = use_pretrained_for_objects
        if self.use_pretrained:
            print("📦 Loading pre-trained YOLOv8m COCO model for object detection...")
            self.object_model = YOLO('yolov8m.pt')  # Using yolov8m for better accuracy
            print(f"✅ YOLOv8m COCO model loaded with {len(self.object_model.names)} classes")
        
        # Tracking and annotation
        self.tracker = sv.ByteTrack()
        self.box_annotator = sv.BoxAnnotator()
        self.label_annotator = sv.LabelAnnotator()
        
        # Define which COCO classes to detect (customize this list!)
        self.coco_object_classes = {
            39: 'bottle',
            40: 'basket',
            41: 'cup',
            42: 'fork',
            43: 'knife',
            44: 'spoon',
            45: 'bowl',
            46: 'banana',
            47: 'apple',
            48: 'sandwich',
            49: 'orange',
            51: 'carrot',
            53: 'pizza',
            54: 'donut',
            55: 'cake',
            56: 'chair',
            63: 'laptop',
            64: 'flower',
            65: 'remote',
            66: 'keyboard',
            67: 'pen',
            73: 'book',
            76: 'scissors',
            77: 'teddy_bear',
            78: 'pen_holder',
            79: 'toothbrush',
            84: 'vase',
        }
        
        print(f"🎯 Tracking {len(self.coco_object_classes)} object types from COCO")
    
    def get_filtered_robotic_classes(self):
        """Get the list of robotic model classes after applying exclusions"""
        if not self.exclude_robotic_class_ids:
            return list(self.robotic_model.names.values())
        
        filtered_classes = []
        for class_id, class_name in self.robotic_model.names.items():
            if class_id not in self.exclude_robotic_class_ids:
                filtered_classes.append(class_name)
        return filtered_classes
    
    def filter_robotic_detections(self, detections):
        """Filter out excluded classes from robotic model detections"""
        if not self.exclude_robotic_class_ids or detections is None or len(detections) == 0:
            return detections
        
        # Create masks for detections to keep
        keep_mask = []
        for class_id in detections.class_id:
            if class_id not in self.exclude_robotic_class_ids:
                keep_mask.append(True)
            else:
                keep_mask.append(False)
        
        keep_mask = np.array(keep_mask)
        
        if not np.any(keep_mask):
            return sv.Detections.empty()
        
        # Apply filtering
        filtered_detections = sv.Detections(
            xyxy=detections.xyxy[keep_mask],
            confidence=detections.confidence[keep_mask] if detections.confidence is not None else None,
            class_id=detections.class_id[keep_mask],
            tracker_id=detections.tracker_id[keep_mask] if detections.tracker_id is not None else None
        )
        
        return filtered_detections
        
    def _calculate_iou(self, box1, box2):
        """Calculate Intersection over Union between two boxes"""
        x1_min, y1_min, x1_max, y1_max = box1
        x2_min, y2_min, x2_max, y2_max = box2
        
        # Intersection area
        inter_x_min = max(x1_min, x2_min)
        inter_y_min = max(y1_min, y2_min)
        inter_x_max = min(x1_max, x2_max)
        inter_y_max = min(y1_max, y2_max)
        
        if inter_x_max < inter_x_min or inter_y_max < inter_y_min:
            return 0.0
        
        inter_area = (inter_x_max - inter_x_min) * (inter_y_max - inter_y_min)
        
        # Union area
        box1_area = (x1_max - x1_min) * (y1_max - y1_min)
        box2_area = (x2_max - x2_min) * (y2_max - y2_min)
        union_area = box1_area + box2_area - inter_area
        
        return inter_area / union_area if union_area > 0 else 0.0
    
    def merge_detections(self, robotic_detections, object_detections):
        """
        Merge detections from both models intelligently.
        Prioritizes robotic arm detections and filters object detections.
        """
        merged_boxes = []
        merged_confidences = []
        merged_class_ids = []
        merged_class_names = []
        
        # Add all robotic arm detections first (after filtering)
        if robotic_detections is not None and len(robotic_detections) > 0:
            for i in range(len(robotic_detections)):
                bbox = robotic_detections.xyxy[i].tolist()
                confidence = float(robotic_detections.confidence[i])
                class_id = int(robotic_detections.class_id[i])
                class_name = self.robotic_model.names[class_id]
                
                merged_boxes.append(bbox)
                merged_confidences.append(confidence)
                merged_class_ids.append(class_id)
                merged_class_names.append(class_name)
        
        # Add filtered object detections
        if object_detections is not None and len(object_detections) > 0:
            for i in range(len(object_detections)):
                bbox = object_detections.xyxy[i].tolist()
                confidence = float(object_detections.confidence[i])
                class_id = int(object_detections.class_id[i])
                
                # Filter: Only include classes we care about
                if class_id in self.coco_object_classes:
                    class_name = self.coco_object_classes[class_id]
                    
                    # Check if this detection overlaps with robotic arms (avoid double detection)
                    overlaps = False
                    num_robotic = len(robotic_detections) if robotic_detections is not None else 0
                    for j in range(num_robotic):
                        rob_bbox = merged_boxes[j]
                        if self._calculate_iou(bbox, rob_bbox) > 0.3:  # 30% overlap threshold
                            overlaps = True
                            break
                    
                    # Only add if no overlap and good confidence
                    if not overlaps and confidence > 0.4:
                        merged_boxes.append(bbox)
                        merged_confidences.append(confidence)
                        # Assign unique class ID to avoid conflicts (add offset)
                        merged_class_ids.append(1000 + class_id)
                        merged_class_names.append(class_name)
        
        return merged_boxes, merged_confidences, merged_class_ids, merged_class_names
    
    def process_video(self, video_path, output_path=None, conf_threshold_robotic=0.25, 
                     conf_threshold_objects=0.4):
        """
        Process video with dual model detection.
        
        Args:
            video_path: Path to input video
            output_path: Output directory
            conf_threshold_robotic: Confidence threshold for robotic arms (lower = more sensitive)
            conf_threshold_objects: Confidence threshold for objects (higher = more selective)
        """
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Video not found: {video_path}")
        
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")
        
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        if output_path:
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            os.makedirs(output_path, exist_ok=True)
            
            video_output_path = os.path.join(output_path, 'dual_model_tracking.mp4')
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(video_output_path, fourcc, fps, (width, height))
        
        frame_data_list = []
        frame_id = 0
        
        print(f"\n🎬 Processing video: {video_path}")
        print(f"📊 Total frames: {total_frames}, FPS: {fps}")
        print(f"⚙️  Confidence thresholds - Robotic: {conf_threshold_robotic}, Objects: {conf_threshold_objects}")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            timestamp = frame_id / fps if fps > 0 else frame_id / 30.0
            
            # Run BOTH models
            robotic_results = self.robotic_model(frame, conf=conf_threshold_robotic, verbose=False)[0]
            robotic_detections = sv.Detections.from_ultralytics(robotic_results)
            
            # Apply class filtering to robotic detections
            robotic_detections = self.filter_robotic_detections(robotic_detections)
            
            object_detections = None
            if self.use_pretrained:
                object_results = self.object_model(frame, conf=conf_threshold_objects, verbose=False)[0]
                object_detections = sv.Detections.from_ultralytics(object_results)
            
            # Merge detections from both models
            boxes, confidences, class_ids, class_names = self.merge_detections(
                robotic_detections, object_detections
            )
            
            # Create combined detections for tracking
            if len(boxes) > 0:
                combined_detections = sv.Detections(
                    xyxy=np.array(boxes),
                    confidence=np.array(confidences),
                    class_id=np.array(class_ids)
                )
                
                # Update tracker
                combined_detections = self.tracker.update_with_detections(combined_detections)
            else:
                combined_detections = sv.Detections.empty()
            
            # Organize detections by category
            frame_objects = defaultdict(list)
            
            for i in range(len(combined_detections)):
                bbox = combined_detections.xyxy[i].tolist()
                class_id = int(combined_detections.class_id[i])
                tracker_id = int(combined_detections.tracker_id[i]) if combined_detections.tracker_id is not None and len(combined_detections.tracker_id) > i else -1
                confidence = float(combined_detections.confidence[i]) if combined_detections.confidence is not None and len(combined_detections.confidence) > i else 0.0
                
                # Determine class name based on model
                if class_id < 1000:  # Robotic model
                    class_name = self.robotic_model.names[class_id]
                else:  # COCO model
                    coco_id = class_id - 1000
                    class_name = self.coco_object_classes.get(coco_id, f"object_{coco_id}")
                
                center_x = (bbox[0] + bbox[2]) / 2
                center_y = (bbox[1] + bbox[3]) / 2
                
                frame_objects[class_name].append({
                    'tracker_id': tracker_id,
                    'center_x': center_x,
                    'center_y': center_y,
                    'confidence': confidence
                })
            
            # Build frame data
            frame_data = self._build_frame_data(frame_id, timestamp, frame_objects)
            frame_data_list.append(frame_data)
            
            # Annotate frame
            if len(combined_detections) > 0:
                labels = []
                for i in range(len(combined_detections)):
                    class_id = int(combined_detections.class_id[i])
                    if class_id < 1000:
                        name = self.robotic_model.names[class_id]
                    else:
                        name = self.coco_object_classes.get(class_id - 1000, "object")
                    
                    conf = float(combined_detections.confidence[i]) if combined_detections.confidence is not None else 0.0
                    labels.append(f"{name} {conf:.2f}")
                
                annotated_frame = self.box_annotator.annotate(
                    scene=frame.copy(),
                    detections=combined_detections
                )
                annotated_frame = self.label_annotator.annotate(
                    scene=annotated_frame,
                    detections=combined_detections,
                    labels=labels
                )
            else:
                annotated_frame = frame.copy()
            
            if output_path:
                out.write(annotated_frame)
                # Save sample frames
                if frame_id % 100 == 0:
                    cv2.imwrite(f"{output_path}/frame_{frame_id:06d}.jpg", annotated_frame)
            
            frame_id += 1
            if frame_id % 100 == 0:
                print(f"🔄 Processed {frame_id}/{total_frames} frames ({frame_id/total_frames*100:.1f}%)")
        
        cap.release()
        if output_path:
            out.release()
            print(f"✅ Video saved to: {video_output_path}")
        
        print(f"✅ Processing complete! Total frames: {frame_id}")
        return pd.DataFrame(frame_data_list)
    
    def _build_frame_data(self, frame_id, timestamp, frame_objects):
        """Build frame data dictionary compatible with action recognition"""
        frame_data = {
            'frame_no': frame_id,
            'timestamp': round(timestamp, 3)
        }
        
        # Map robotic arm classes to hand prefixes
        arm_mapping = {
            'Right_Robotic_Arm': 'right_hand',
            'Left_Robotic_Arm': 'left_hand',
            'RRA': 'right_hand',
            'LRA': 'left_hand',
        }
        
        # Add robotic arm coordinates
        for arm_class, hand_prefix in arm_mapping.items():
            if arm_class in frame_objects and frame_objects[arm_class]:
                arm = frame_objects[arm_class][0]  # Take first detection
                frame_data[f'{hand_prefix}_track_id'] = arm['tracker_id']
                frame_data[f'{hand_prefix}_x_center'] = round(arm['center_x'], 2)
                frame_data[f'{hand_prefix}_y_center'] = round(arm['center_y'], 2)
            else:
                frame_data[f'{hand_prefix}_track_id'] = -1
                frame_data[f'{hand_prefix}_x_center'] = 0
                frame_data[f'{hand_prefix}_y_center'] = 0
        
        # Add object coordinates (up to 10 objects)
        object_counter = 1
        for class_name in sorted(frame_objects.keys()):
            if class_name not in arm_mapping.keys():
                for obj in frame_objects[class_name]:
                    if object_counter <= 10:
                        frame_data[f'object_{object_counter}_name'] = class_name
                        frame_data[f'object_{object_counter}_x_center'] = round(obj['center_x'], 2)
                        frame_data[f'object_{object_counter}_y_center'] = round(obj['center_y'], 2)
                        frame_data[f'object_{object_counter}_confidence'] = round(obj['confidence'], 3)
                        object_counter += 1
        
        # Fill remaining object slots
        for i in range(object_counter, 11):
            frame_data[f'object_{i}_name'] = 'none'
            frame_data[f'object_{i}_x_center'] = 0
            frame_data[f'object_{i}_y_center'] = 0
            frame_data[f'object_{i}_confidence'] = 0
        
        return frame_data


def main():
    parser = argparse.ArgumentParser(description='Dual Model Object Detection and Tracking')
    parser.add_argument('--robotic_model', type=str, 
                       default='models/trained_models/gripper_detector_corrected/weights/best.pt',
                       help='Path to fine-tuned robotic arm model')
    parser.add_argument('--video', type=str, 
                       default='data/raw_videos/fruits.mp4',
                       help='Path to input video')
    parser.add_argument('--output', type=str, 
                       default='outputs/dual_model_tracking',
                       help='Output directory')
    parser.add_argument('--conf_robotic', type=float, default=0.25,
                       help='Confidence threshold for robotic arms')
    parser.add_argument('--conf_objects', type=float, default=0.4,
                       help='Confidence threshold for objects')
    parser.add_argument('--no_pretrained', action='store_true',
                       help='Disable pre-trained COCO model (use only robotic model)')
    parser.add_argument('--exclude_classes', nargs='+', type=str,
                       default=['pen', 'pen_holder'],
                       help='List of class names to exclude from robotic model (e.g., "pen pen_holder")')
    
    args = parser.parse_args()
    
    print("="*60)
    print("🤖 DUAL MODEL ROBOTIC TRACKER")
    print("="*60)
    
    # Initialize tracker
    tracker = DualModelRoboticTracker(
        robotic_model_path=args.robotic_model,
        use_pretrained_for_objects=not args.no_pretrained,
        exclude_robotic_classes=args.exclude_classes
    )
    
    # Process video
    frame_data_df = tracker.process_video(
        video_path=args.video,
        output_path=args.output,
        conf_threshold_robotic=args.conf_robotic,
        conf_threshold_objects=args.conf_objects
    )
    
    # Save detection data
    csv_path = os.path.join(args.output, 'detections.csv')
    frame_data_df.to_csv(csv_path, index=False)
    print(f"\n✅ Detection data saved to: {csv_path}")
    
    # Summary
    print(f"\n📊 SUMMARY:")
    print(f"Total frames processed: {len(frame_data_df)}")
    
    # Count detected objects
    object_types = set()
    for col in frame_data_df.columns:
        if col.endswith('_name'):
            unique_objects = frame_data_df[col].unique()
            object_types.update([obj for obj in unique_objects if obj != 'none'])
    
    print(f"Detected object types: {sorted(object_types)}")
    print(f"\nFirst 3 rows of detection data:")
    print(frame_data_df.head(3).to_string())
    
    print(f"\n🎉 Processing complete! Check output at: {args.output}")


if __name__ == "__main__":
    main()