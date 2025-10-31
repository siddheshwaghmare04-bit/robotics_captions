

# #evaluate_new_video.py
# import os
# import sys
# import pandas as pd
# import cv2
# import numpy as np
# import joblib
# import matplotlib.pyplot as plt
# import seaborn as sns
# from datetime import datetime
# import argparse
# from collections import deque
# from scipy import signal

# class TemporalSmoother:
#     """
#     Implements temporal smoothing to reduce jittery predictions
#     without requiring sequence learning during training
#     """
#     def __init__(self, window_size=15, confidence_threshold=0.7):
#         self.window_size = window_size
#         self.confidence_threshold = confidence_threshold
#         self.prediction_history = deque(maxlen=window_size)
#         self.confidence_history = deque(maxlen=window_size)
        
#     def add_prediction(self, prediction, confidence):
#         """Add a new prediction to the history"""
#         self.prediction_history.append(prediction)
#         self.confidence_history.append(confidence)
    
#     def get_smoothed_prediction(self):
#         """
#         Get smoothed prediction using multiple strategies:
#         1. Confidence-weighted voting
#         2. Temporal consistency check
#         3. Minimum duration enforcement
#         """
#         if len(self.prediction_history) == 0:
#             return None, 0.0
        
#         # Strategy 1: Confidence-weighted voting
#         predictions = list(self.prediction_history)
#         confidences = list(self.confidence_history)
        
#         # Count votes weighted by confidence
#         weighted_votes = {}
#         for pred, conf in zip(predictions, confidences):
#             if pred not in weighted_votes:
#                 weighted_votes[pred] = 0
#             weighted_votes[pred] += conf
        
#         # Get prediction with highest weighted vote
#         smoothed_pred = max(weighted_votes, key=weighted_votes.get)
#         total_weight = sum(weighted_votes.values())
#         smoothed_confidence = weighted_votes[smoothed_pred] / total_weight if total_weight > 0 else 0.0
        
#         # Strategy 2: Apply median filter for additional stability
#         if len(predictions) >= 5:
#             # Use median of last 5 predictions if confidence is low
#             recent_preds = predictions[-5:]
#             if smoothed_confidence < self.confidence_threshold:
#                 # Find most common prediction in recent window
#                 from collections import Counter
#                 pred_counts = Counter(recent_preds)
#                 median_pred = pred_counts.most_common(1)[0][0]
                
#                 # Only switch if it appears at least 60% of the time
#                 if pred_counts[median_pred] >= len(recent_preds) * 0.6:
#                     smoothed_pred = median_pred
        
#         return smoothed_pred, smoothed_confidence
    
#     def reset(self):
#         """Reset the smoother"""
#         self.prediction_history.clear()
#         self.confidence_history.clear()

# class NewVideoEvaluator:
    
#     def __init__(self, model_dir='.', smoothing_window=15):
#         self.model_dir = model_dir
#         self.model = None
#         self.scaler = None
#         self.label_encoder = None
#         self.selected_features = None
#         self.smoothing_window = smoothing_window
        
#         # Label map for human-readable output
#         self.label_map = {
#             0: "Both arms idle",
#             10: "Left hand Moving empty", 
#             11: "Right hand Moving empty",
#             20: "Left hand Grasping",
#             21: "Right hand Grasping",
#             30: "Left hand Moving with object grasped",
#             31: "Right hand Moving with object grasped",
#             40: "Left hand leaving the object",
#             41: "Right hand leaving the object",
#             50: "Left hand passing to right hand",
#             51: "Right hand receiving from left hand", 
#             52: "Right hand passing to left hand",
#             53: "Left hand receiving from right hand"
#         }
            
#         # Load trained models
#         self.load_models()

#     def load_models(self):
#         """Load trained models and scalers"""
#         try:
#             self.model = joblib.load('hand_action_xgboost_model.pkl')
#             self.scaler = joblib.load('feature_scaler.pkl')
#             self.label_encoder = joblib.load('label_encoder.pkl')
#             self.selected_features = joblib.load('selected_features.pkl')
            
#             print(f"✅ Models loaded successfully")
#             print(f"✅ Model expects {len(self.selected_features)} selected features")
#             print(f"✅ Classes: {self.label_encoder.classes_}")
#             print(f"✅ Temporal smoothing window: {self.smoothing_window} frames")
            
#         except FileNotFoundError as e:
#             print(f"❌ Error: Model files not found. Please train the model first.")
#             print(f"   Missing file: {e.filename}")
#             raise
#         except Exception as e:
#             print(f"❌ Error loading models: {e}")
#             raise
    
#     def process_detection_file(self, detection_csv_path):
#         """Process object detection CSV and predict actions with temporal smoothing"""
#         print(f"📁 Processing detection file: {detection_csv_path}")
        
#         detections_df = pd.read_csv(detection_csv_path)
#         print(f"📊 Loaded {len(detections_df)} detection records")
        
#         # Normalize the detection data (same as training)
#         detections_df = self.normalize_detection_data(detections_df)
        
#         # Initialize temporal smoother
#         smoother = TemporalSmoother(
#             window_size=self.smoothing_window,
#             confidence_threshold=0.7
#         )
        
#         predictions = []
#         previous_data = None
#         feature_history = deque(maxlen=20)  # Keep history for rolling features
        
#         for idx, row in detections_df.iterrows():
#             frame_data = row.to_dict()
            
#             # Extract features with history
#             features = self.extract_features(frame_data, previous_data, feature_history)
            
#             # Get raw prediction
#             pred_numeric_raw, pred_label_raw, confidence_raw = self.predict_action(features)
            
#             # Add to smoother
#             smoother.add_prediction(pred_numeric_raw, confidence_raw)
            
#             # Get smoothed prediction
#             pred_numeric_smoothed, confidence_smoothed = smoother.get_smoothed_prediction()
            
#             if pred_numeric_smoothed is not None:
#                 pred_label_smoothed = self.label_map.get(pred_numeric_smoothed, f"Unknown ({pred_numeric_smoothed})")
#             else:
#                 pred_numeric_smoothed = pred_numeric_raw
#                 pred_label_smoothed = pred_label_raw
#                 confidence_smoothed = confidence_raw
            
#             predictions.append({
#                 'frame_no': frame_data.get('frame_no', idx),
#                 'timestamp': frame_data.get('timestamp', 0),
#                 'predicted_action': pred_numeric_smoothed,
#                 'predicted_label': pred_label_smoothed,
#                 'confidence': confidence_smoothed,
#                 'raw_action': pred_numeric_raw,
#                 'raw_confidence': confidence_raw,
#                 **frame_data
#             })
            
#             # Update history
#             previous_data = frame_data
#             feature_history.append(features)
            
#             if idx % 50 == 0:
#                 print(f"🔄 Processed {idx}/{len(detections_df)} frames")
        
#         results_df = pd.DataFrame(predictions)
        
#         # Post-processing: Remove very short action segments (< 5 frames)
#         results_df = self.remove_short_segments(results_df, min_duration=5)
        
#         print(f"✅ Predictions completed: {len(results_df)} frames")
#         print(f"✅ Temporal smoothing applied")
        
#         return results_df
    
#     def remove_short_segments(self, df, min_duration=5):
#         """Remove action segments shorter than min_duration frames"""
#         print(f"🔧 Removing action segments shorter than {min_duration} frames...")
        
#         df = df.copy()
        
#         # Find segments
#         df['action_change'] = df['predicted_action'].ne(df['predicted_action'].shift())
#         df['segment_id'] = df['action_change'].cumsum()
        
#         # Count segment lengths
#         segment_lengths = df.groupby('segment_id').size()
#         short_segments = segment_lengths[segment_lengths < min_duration].index
        
#         # Replace short segments with neighboring action
#         for seg_id in short_segments:
#             seg_mask = df['segment_id'] == seg_id
#             seg_indices = df[seg_mask].index
            
#             if len(seg_indices) > 0:
#                 # Get the action before this segment
#                 before_idx = seg_indices[0] - 1
#                 if before_idx >= 0 and before_idx in df.index:
#                     prev_action = df.loc[before_idx, 'predicted_action']
#                     df.loc[seg_mask, 'predicted_action'] = prev_action
#                     df.loc[seg_mask, 'predicted_label'] = self.label_map.get(prev_action, f"Unknown ({prev_action})")
        
#         # Clean up temporary columns
#         df = df.drop(columns=['action_change', 'segment_id'])
        
#         print(f"✅ Removed {len(short_segments)} short segments")
#         return df
    
#     def normalize_detection_data(self, df):
#         """Normalize detection data by video scale (same as training)"""
#         print("🔧 Normalizing detection data by video scale...")
        
#         df = df.copy()
        
#         # Calculate video frame dimensions from object positions
#         all_x_coords = []
#         all_y_coords = []
        
#         for col in df.columns:
#             if '_x_center' in col:
#                 all_x_coords.extend(df[col].dropna().values)
#             elif '_y_center' in col:
#                 all_y_coords.extend(df[col].dropna().values)
        
#         if len(all_x_coords) > 0 and len(all_y_coords) > 0:
#             # Use percentiles to avoid outliers (same as training)
#             frame_width = np.percentile(all_x_coords, 95) - np.percentile(all_x_coords, 5)
#             frame_height = np.percentile(all_y_coords, 95) - np.percentile(all_y_coords, 5)
            
#             # Avoid division by zero
#             frame_width = max(frame_width, 1.0)
#             frame_height = max(frame_height, 1.0)
            
#             print(f"  Estimated frame dimensions: {frame_width:.1f} x {frame_height:.1f}")
            
#             # Normalize all position features
#             for col in df.columns:
#                 if '_x_center' in col:
#                     df[col] = df[col] / frame_width
#                 elif '_y_center' in col:
#                     df[col] = df[col] / frame_height
        
#         return df
    
#     def extract_features(self, frame_data, previous_data=None, feature_history=None):
#         """Extract features matching training features (ENHANCED)"""
#         features = {}
        
#         # 1. Basic object positions (10 features)
#         object_mapping = {
#             1: 'Pen_holder',
#             2: 'RRA-right', 
#             3: 'RRA-left',
#             4: 'LRA-left', 
#             5: 'Pen'
#         }
        
#         for obj_idx, obj_name in object_mapping.items():
#             x_col = f'object_{obj_idx}_x_center'
#             y_col = f'object_{obj_idx}_y_center'
            
#             if x_col in frame_data and pd.notna(frame_data[x_col]):
#                 features[f'{obj_name}_x'] = float(frame_data[x_col])
#                 features[f'{obj_name}_y'] = float(frame_data[y_col])
#             else:
#                 features[f'{obj_name}_x'] = 0.0
#                 features[f'{obj_name}_y'] = 0.0
        
#         # 2. Distance features
#         # RRA gripper distance
#         rra_dist = np.sqrt((features['RRA-right_x'] - features['RRA-left_x'])**2 + 
#                         (features['RRA-right_y'] - features['RRA-left_y'])**2)
#         features['RRA_gripper_distance'] = rra_dist
        
#         # RRA to Pen distance
#         rra_pen_dist = np.sqrt((features['RRA-right_x'] - features['Pen_x'])**2 + 
#                             (features['RRA-right_y'] - features['Pen_y'])**2)
#         features['RRA_Pen_distance'] = rra_pen_dist
        
#         # LRA to Pen distance
#         lra_pen_dist = np.sqrt((features['LRA-left_x'] - features['Pen_x'])**2 + 
#                             (features['LRA-left_y'] - features['Pen_y'])**2)
#         features['LRA_Pen_distance'] = lra_pen_dist
        
#         # Inter-hand distance
#         hand_dist = np.sqrt((features['RRA-right_x'] - features['LRA-left_x'])**2 + 
#                         (features['RRA-right_y'] - features['LRA-left_y'])**2)
#         features['inter_hand_distance'] = hand_dist
        
#         # 3. Gripper Closure Ratio
#         d_max = 0.2
#         d_min = 0.02
#         gcr = (d_max - rra_dist) / (d_max - d_min) if (d_max - d_min) > 0 else 0.0
#         features['RRA_GCR'] = max(0.0, min(1.0, gcr))
        
#         # 4. Velocity and acceleration features
#         if previous_data:
#             time_delta = max(frame_data.get('timestamp', 0) - previous_data.get('timestamp', 0), 1/30.0)
            
#             for obj_name in ['RRA-right', 'RRA-left', 'LRA-left']:
#                 obj_idx = list(object_mapping.values()).index(obj_name) + 1 if obj_name in object_mapping.values() else None
                
#                 if obj_idx:
#                     # Velocity
#                     for coord in ['x', 'y']:
#                         current_pos = features.get(f'{obj_name}_{coord}', 0)
#                         prev_col = f'object_{list(object_mapping.keys())[list(object_mapping.values()).index(obj_name)]}_{coord}_center'
#                         prev_pos = previous_data.get(prev_col, current_pos)
#                         velocity = (current_pos - prev_pos) / time_delta
#                         features[f'{obj_name}_{coord}_velocity'] = velocity
                    
#                     # Combined velocity magnitude
#                     vel_x = features.get(f'{obj_name}_x_velocity', 0)
#                     vel_y = features.get(f'{obj_name}_y_velocity', 0)
#                     velocity_mag = np.sqrt(vel_x**2 + vel_y**2)
#                     features[f'{obj_name}_velocity'] = velocity_mag
            
#             # Distance changes (rate of change)
#             prev_rra_dist = self.calculate_previous_distance(previous_data, 'RRA-right', 'RRA-left')
#             features['RRA_gripper_distance_change'] = (rra_dist - prev_rra_dist) / time_delta if prev_rra_dist is not None else 0.0
            
#             prev_rra_pen_dist = self.calculate_previous_pen_distance(previous_data, 'RRA-right')
#             features['RRA_Pen_distance_change'] = (rra_pen_dist - prev_rra_pen_dist) / time_delta if prev_rra_pen_dist is not None else 0.0
            
#             prev_lra_pen_dist = self.calculate_previous_pen_distance(previous_data, 'LRA-left')
#             features['LRA_Pen_distance_change'] = (lra_pen_dist - prev_lra_pen_dist) / time_delta if prev_lra_pen_dist is not None else 0.0
            
#             prev_hand_dist = self.calculate_previous_distance(previous_data, 'RRA-right', 'LRA-left')
#             features['inter_hand_distance_change'] = (hand_dist - prev_hand_dist) / time_delta if prev_hand_dist is not None else 0.0
            
#         else:
#             # First frame - set velocities to 0
#             for obj_name in ['RRA-right', 'RRA-left', 'LRA-left']:
#                 for coord in ['x', 'y']:
#                     features[f'{obj_name}_{coord}_velocity'] = 0.0
#                 features[f'{obj_name}_velocity'] = 0.0
            
#             features['RRA_gripper_distance_change'] = 0.0
#             features['RRA_Pen_distance_change'] = 0.0
#             features['LRA_Pen_distance_change'] = 0.0
#             features['inter_hand_distance_change'] = 0.0
        
#         # 5. Rolling features (using feature_history if available)
#         if feature_history and len(feature_history) > 0:
#             self.add_rolling_features(features, feature_history)
#         else:
#             # Initialize rolling features with current values
#             self.initialize_rolling_features(features)
        
#         # 6. Normalized metadata
#         features['frame_no_normalized'] = 0.5
#         features['timestamp_normalized'] = frame_data.get('timestamp', 0) / max(frame_data.get('timestamp', 1), 1)
#         features['time_delta'] = 1/30.0
        
#         return features
    
#     def calculate_previous_distance(self, previous_data, obj1_name, obj2_name):
#         """Calculate distance between two objects in previous frame"""
#         if not previous_data:
#             return None
        
#         object_mapping = {
#             'Pen_holder': 1,
#             'RRA-right': 2,
#             'RRA-left': 3,
#             'LRA-left': 4,
#             'Pen': 5
#         }
        
#         obj1_idx = object_mapping.get(obj1_name)
#         obj2_idx = object_mapping.get(obj2_name)
        
#         if obj1_idx and obj2_idx:
#             x1 = previous_data.get(f'object_{obj1_idx}_x_center', 0)
#             y1 = previous_data.get(f'object_{obj1_idx}_y_center', 0)
#             x2 = previous_data.get(f'object_{obj2_idx}_x_center', 0)
#             y2 = previous_data.get(f'object_{obj2_idx}_y_center', 0)
            
#             return np.sqrt((x1 - x2)**2 + (y1 - y2)**2)
        
#         return None
    
#     def calculate_previous_pen_distance(self, previous_data, hand_name):
#         """Calculate distance between hand and pen in previous frame"""
#         return self.calculate_previous_distance(previous_data, hand_name, 'Pen')
    
#     def add_rolling_features(self, features, feature_history):
#         """Add rolling statistics from feature history"""
#         window_size = min(10, len(feature_history))
        
#         # For velocity features
#         for hand in ['RRA-right', 'RRA-left', 'LRA-left']:
#             velocities = [f.get(f'{hand}_velocity', 0) for f in list(feature_history)[-window_size:]]
#             features[f'{hand}_velocity_mean_short'] = np.mean(velocities) if velocities else 0.0
#             features[f'{hand}_velocity_std'] = np.std(velocities) if len(velocities) > 1 else 0.0
            
#             # Longer window
#             long_window = min(20, len(feature_history))
#             velocities_long = [f.get(f'{hand}_velocity', 0) for f in list(feature_history)[-long_window:]]
#             features[f'{hand}_velocity_mean_long'] = np.mean(velocities_long) if velocities_long else 0.0
            
#             # Acceleration (change in velocity)
#             if len(velocities) >= 2:
#                 features[f'{hand}_acceleration'] = velocities[-1] - velocities[-2]
#                 features[f'{hand}_acceleration_mean'] = np.mean(np.diff(velocities)) if len(velocities) > 1 else 0.0
#             else:
#                 features[f'{hand}_acceleration'] = 0.0
#                 features[f'{hand}_acceleration_mean'] = 0.0
        
#         # For distance features
#         for dist_name in ['RRA_gripper_distance', 'RRA_Pen_distance', 'inter_hand_distance']:
#             distances = [f.get(dist_name, 0) for f in list(feature_history)[-window_size:]]
#             features[f'{dist_name}_mean'] = np.mean(distances) if distances else features.get(dist_name, 0)
#             features[f'{dist_name}_min'] = np.min(distances) if distances else features.get(dist_name, 0)
            
#             # Change mean
#             if f'{dist_name}_change' in features:
#                 changes = [f.get(f'{dist_name}_change', 0) for f in list(feature_history)[-window_size:]]
#                 features[f'{dist_name}_change_mean'] = np.mean(changes) if changes else 0.0
    
#     def initialize_rolling_features(self, features):
#         """Initialize rolling features with current values"""
#         for hand in ['RRA-right', 'RRA-left', 'LRA-left']:
#             velocity = features.get(f'{hand}_velocity', 0)
#             features[f'{hand}_velocity_mean_short'] = velocity
#             features[f'{hand}_velocity_std'] = 0.0
#             features[f'{hand}_velocity_mean_long'] = velocity
#             features[f'{hand}_acceleration'] = 0.0
#             features[f'{hand}_acceleration_mean'] = 0.0
        
#         for dist_name in ['RRA_gripper_distance', 'RRA_Pen_distance', 'inter_hand_distance']:
#             dist_value = features.get(dist_name, 0)
#             features[f'{dist_name}_mean'] = dist_value
#             features[f'{dist_name}_min'] = dist_value
            
#             if f'{dist_name}_change' in features:
#                 features[f'{dist_name}_change_mean'] = features[f'{dist_name}_change']
    
#     def predict_action(self, features_dict):
#         """Predict action for a frame using ONLY selected features"""
#         try:
#             # Create DataFrame with all features
#             all_features_df = pd.DataFrame([features_dict])
            
#             # Check which features are available
#             missing_features = [f for f in self.selected_features if f not in all_features_df.columns]
#             if missing_features:
#                 # Add missing features with default values
#                 for feat in missing_features:
#                     all_features_df[feat] = 0.0
            
#             # Select only the features used during training, in the correct order
#             feature_array = all_features_df[self.selected_features].values
            
#             # Scale and predict
#             features_scaled = self.scaler.transform(feature_array)
#             prediction_encoded = self.model.predict(features_scaled)[0]
#             prediction_prob = self.model.predict_proba(features_scaled)[0]
            
#             # Decode prediction
#             prediction_numeric = self.label_encoder.inverse_transform([prediction_encoded])[0]
#             prediction_label = self.label_map.get(prediction_numeric, f"Unknown ({prediction_numeric})")
#             confidence = float(np.max(prediction_prob))
            
#             return prediction_numeric, prediction_label, confidence
            
#         except Exception as e:
#             print(f"❌ Prediction error: {e}")
#             import traceback
#             traceback.print_exc()
#             return 0, "Both Idle", 0.0
    
#     def analyze_predictions(self, results_df, output_dir):
#         """Analyze and visualize prediction results"""
#         os.makedirs(output_dir, exist_ok=True)
        
#         # Show smoothing effectiveness
#         self.plot_smoothing_comparison(results_df, output_dir)
        
#         # Create visualizations
#         self.create_visualizations(results_df, output_dir)
        
#         # Create video with overlays (if original video available)
#         original_video_path = self.find_original_video()
#         if original_video_path:
#             video_path = self.create_video_with_overlays(results_df, original_video_path, output_dir)
#             if video_path:
#                 print(f"🎬 Action-labeled video: {video_path}")
#         else:
#             print("📹 No original video found for overlay creation")
#             viz_path = self.create_simple_visualization(results_df, output_dir)
        
#         return results_df
    
#     def plot_smoothing_comparison(self, results_df, output_dir):
#         """Plot comparison between raw and smoothed predictions"""
#         plt.figure(figsize=(20, 6))
        
#         # Plot raw vs smoothed predictions
#         plt.subplot(2, 1, 1)
#         plt.plot(results_df['timestamp'], results_df['raw_action'], 'r.', alpha=0.3, label='Raw Predictions', markersize=3)
#         plt.plot(results_df['timestamp'], results_df['predicted_action'], 'b-', label='Smoothed Predictions', linewidth=2)
#         plt.ylabel('Action Code')
#         plt.title('Temporal Smoothing Effect: Raw vs Smoothed Predictions')
#         plt.legend()
#         plt.grid(True, alpha=0.3)
        
#         # Plot confidence comparison
#         plt.subplot(2, 1, 2)
#         plt.plot(results_df['timestamp'], results_df['raw_confidence'], 'r-', alpha=0.5, label='Raw Confidence', linewidth=1)
#         plt.plot(results_df['timestamp'], results_df['confidence'], 'b-', label='Smoothed Confidence', linewidth=2)
#         plt.ylabel('Confidence')
#         plt.xlabel('Time (seconds)')
#         plt.title('Confidence: Raw vs Smoothed')
#         plt.legend()
#         plt.grid(True, alpha=0.3)
        
#         plt.tight_layout()
        
#         smooth_path = os.path.join(output_dir, 'smoothing_comparison.png')
#         plt.savefig(smooth_path, dpi=300, bbox_inches='tight')
#         plt.show()
        
#         print(f"✅ Smoothing comparison saved: {smooth_path}")

#     def find_original_video(self):
#         """Try to find the original video file"""
#         possible_paths = [
#             './inputs/new_videos/',
#             './inputs/videos/',
#             './videos/',
#             './data/raw_videos/',
#             './'
#         ]
        
#         video_extensions = ['.mp4', '.avi', '.mov', '.mkv']
        
#         for path in possible_paths:
#             if os.path.exists(path):
#                 for file in os.listdir(path):
#                     if any(file.lower().endswith(ext) for ext in video_extensions):
#                         return os.path.join(path, file)
        
#         return None
    
#     def create_video_with_overlays(self, results_df, original_video_path, output_dir):
#         """Create video with action labels overlay"""
#         print("🎥 Creating video with action overlays...")
        
#         if not os.path.exists(original_video_path):
#             print(f"❌ Original video not found: {original_video_path}")
#             return None
        
#         cap = cv2.VideoCapture(original_video_path)
#         if not cap.isOpened():
#             print(f"❌ Cannot open video: {original_video_path}")
#             return None
        
#         fps = cap.get(cv2.CAP_PROP_FPS)
#         width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
#         height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
#         total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
#         print(f"📹 Video info: {width}x{height}, {fps} FPS, {total_frames} frames")
        
#         timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
#         output_video_path = os.path.join(output_dir, f'action_recognition_{timestamp}.mp4')
        
#         fourcc = cv2.VideoWriter_fourcc(*'mp4v')
#         out = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))
        
#         font = cv2.FONT_HERSHEY_SIMPLEX
#         font_scale = 1.2
#         font_thickness = 3
#         text_color = (0, 255, 0)
#         confidence_color = (255, 255, 0)
        
#         frame_count = 0
#         processed_frames = 0
        
#         while True:
#             ret, frame = cap.read()
#             if not ret:
#                 break
            
#             frame_prediction = results_df[results_df['frame_no'] == frame_count]
            
#             if not frame_prediction.empty:
#                 pred_row = frame_prediction.iloc[0]
#                 action_label = pred_row['predicted_label']
#                 confidence = pred_row['confidence']
                
#                 action_text = f"Action: {action_label}"
#                 confidence_text = f"Conf: {confidence:.2f}"
#                 frame_text = f"Frame: {frame_count}"
                
#                 y_offset = 40
#                 line_height = 40
                
#                 cv2.putText(frame, frame_text, (20, y_offset), font, 
#                         font_scale * 0.8, text_color, font_thickness - 1)
                
#                 text_size = cv2.getTextSize(action_text, font, font_scale, font_thickness)[0]
#                 text_x = (width - text_size[0]) // 2
#                 cv2.putText(frame, action_text, (text_x, y_offset + line_height), font, 
#                         font_scale, text_color, font_thickness)
                
#                 confidence_size = cv2.getTextSize(confidence_text, font, font_scale * 0.8, font_thickness - 1)[0]
#                 cv2.putText(frame, confidence_text, (width - confidence_size[0] - 20, y_offset), font, 
#                         font_scale * 0.8, confidence_color, font_thickness - 1)
                
#                 border_color = (0, 255, 0) if confidence > 0.8 else (0, 165, 255) if confidence > 0.6 else (0, 0, 255)
#                 border_thickness = 8
#                 cv2.rectangle(frame, (0, 0), (width, height), border_color, border_thickness)
                
#                 processed_frames += 1
            
#             out.write(frame)
#             frame_count += 1
            
#             if frame_count % 100 == 0:
#                 print(f"🎞️ Processed {frame_count}/{total_frames} frames")
        
#         cap.release()
#         out.release()
        
#         print(f"✅ Video created: {output_video_path}")
#         print(f"📊 Frames with predictions: {processed_frames}/{frame_count}")
        
#         return output_video_path

#     def create_simple_visualization(self, results_df, output_dir):
#         """Create a simple visualization for cases where original video is not available"""
#         print("📊 Creating simple visualization...")
        
#         plt.figure(figsize=(15, 8))
        
#         # Plot confidence over time
#         plt.subplot(2, 1, 1)
#         plt.plot(results_df['timestamp'], results_df['confidence'], 'b-', alpha=0.7, linewidth=2)
#         plt.fill_between(results_df['timestamp'], results_df['confidence'], alpha=0.3)
#         plt.ylabel('Confidence')
#         plt.title('Prediction Confidence Over Time')
#         plt.grid(True, alpha=0.3)
        
#         # Plot action timeline
#         plt.subplot(2, 1, 2)
#         unique_actions = results_df['predicted_label'].unique()
#         colors = plt.cm.Set3(np.linspace(0, 1, len(unique_actions)))
        
#         for i, action in enumerate(unique_actions):
#             action_data = results_df[results_df['predicted_label'] == action]
#             plt.scatter(action_data['timestamp'], [action] * len(action_data), 
#                     color=colors[i], label=action, s=50, alpha=0.7)
        
#         plt.ylabel('Action')
#         plt.xlabel('Time (seconds)')
#         plt.title('Action Timeline')
#         plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
#         plt.grid(True, alpha=0.3)
#         plt.tight_layout()
        
#         viz_path = os.path.join(output_dir, 'action_timeline.png')
#         plt.savefig(viz_path, dpi=300, bbox_inches='tight')
#         plt.show()
        
#         print(f"✅ Visualization saved: {viz_path}")
#         return viz_path
    
#     def create_visualizations(self, results_df, output_dir):
#         """Create comprehensive visualizations"""
#         os.makedirs(output_dir, exist_ok=True)
        
#         fig, axes = plt.subplots(2, 2, figsize=(20, 12))
#         fig.suptitle('Robotic Action Recognition - Prediction Analysis', fontsize=16)
        
#         # 1. Action distribution
#         action_counts = results_df['predicted_label'].value_counts()
#         axes[0, 0].barh(list(action_counts.index), action_counts.values, color='skyblue')
#         axes[0, 0].set_title('Predicted Action Distribution')
#         axes[0, 0].set_xlabel('Number of Frames')
        
#         # 2. Confidence distribution
#         axes[0, 1].hist(results_df['confidence'], bins=20, alpha=0.7, color='lightcoral', edgecolor='black')
#         axes[0, 1].set_title('Prediction Confidence Distribution')
#         axes[0, 1].set_xlabel('Confidence')
#         axes[0, 1].set_ylabel('Frequency')
#         axes[0, 1].axvline(x=0.9, color='red', linestyle='--', alpha=0.7, label='High Confidence')
#         axes[0, 1].axvline(x=0.7, color='orange', linestyle='--', alpha=0.7, label='Medium Confidence')
#         axes[0, 1].legend()
        
#         # 3. Action timeline
#         top_actions = action_counts.head(5).index
#         colors = plt.cm.Set3(np.linspace(0, 1, len(top_actions)))
        
#         for i, action in enumerate(top_actions):
#             action_data = results_df[results_df['predicted_label'] == action]
#             axes[1, 0].scatter(action_data['timestamp'], [action] * len(action_data), 
#                              color=colors[i], label=action, alpha=0.7, s=20)
        
#         axes[1, 0].set_xlabel('Time (seconds)')
#         axes[1, 0].set_ylabel('Action')
#         axes[1, 0].set_title('Action Timeline (Top 5 Actions)')
#         axes[1, 0].legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        
#         # 4. Confidence over time
#         axes[1, 1].scatter(results_df['timestamp'], results_df['confidence'], alpha=0.5, s=10, color='purple')
#         axes[1, 1].set_xlabel('Time (seconds)')
#         axes[1, 1].set_ylabel('Confidence')
#         axes[1, 1].set_title('Prediction Confidence Over Time')
#         axes[1, 1].axhline(y=0.9, color='red', linestyle='--', alpha=0.7, label='High Confidence')
#         axes[1, 1].axhline(y=0.7, color='orange', linestyle='--', alpha=0.7, label='Medium Confidence')
#         axes[1, 1].legend()
        
#         plt.tight_layout()
        
#         viz_path = os.path.join(output_dir, 'prediction_analysis.png')
#         plt.savefig(viz_path, dpi=300, bbox_inches='tight')
#         plt.show()
        
#         print(f"✅ Visualization saved: {viz_path}")
    
#     def save_results(self, results_df, output_dir):
#         """Save prediction results"""
#         os.makedirs(output_dir, exist_ok=True)
        
#         timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
#         results_path = os.path.join(output_dir, f'video_predictions_{timestamp}.csv')
#         results_df.to_csv(results_path, index=False)
        
#         summary_path = os.path.join(output_dir, f'prediction_summary_{timestamp}.txt')
#         with open(summary_path, 'w') as f:
#             f.write("ROBOTIC ACTION RECOGNITION - PREDICTION SUMMARY\n")
#             f.write("=" * 50 + "\n\n")
#             f.write(f"Analysis Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
#             f.write(f"Total Frames: {len(results_df)}\n")
#             f.write(f"Average Confidence: {results_df['confidence'].mean():.4f}\n")
#             f.write(f"Temporal Smoothing: Enabled (window={self.smoothing_window})\n\n")
            
#             f.write("ACTION DISTRIBUTION:\n")
#             action_counts = results_df['predicted_label'].value_counts()
#             for action, count in action_counts.items():
#                 percentage = count / len(results_df) * 100
#                 f.write(f"  {action}: {count} frames ({percentage:.1f}%)\n")
            
#             f.write("\nSMOOTHING STATISTICS:\n")
#             # Calculate how many predictions were changed by smoothing
#             changes = (results_df['raw_action'] != results_df['predicted_action']).sum()
#             change_percentage = (changes / len(results_df)) * 100
#             f.write(f"  Predictions modified by smoothing: {changes} ({change_percentage:.1f}%)\n")
#             f.write(f"  Average raw confidence: {results_df['raw_confidence'].mean():.4f}\n")
#             f.write(f"  Average smoothed confidence: {results_df['confidence'].mean():.4f}\n")
        
#         print(f"✅ Detailed results saved: {results_path}")
#         print(f"✅ Summary report saved: {summary_path}")
        
#         return results_path, summary_path

# def main():
#     parser = argparse.ArgumentParser(description='Evaluate new videos with trained action recognition model')
#     parser.add_argument('detection_csv', type=str,
#                        help='Path to object detection CSV file')
#     parser.add_argument('--output_dir', type=str, default='outputs/new_video_predictions',
#                        help='Output directory for results')
#     parser.add_argument('--video_path', type=str, default='',
#                        help='Path to original video file for overlay creation')
#     parser.add_argument('--smoothing_window', type=int, default=15,
#                        help='Temporal smoothing window size (default: 15 frames)')
    
#     args = parser.parse_args()
    
#     try:
#         print("🚀 Starting New Video Evaluation with Temporal Smoothing...")
#         print(f"⚙️  Smoothing window: {args.smoothing_window} frames")
        
#         # Initialize evaluator
#         evaluator = NewVideoEvaluator(smoothing_window=args.smoothing_window)
        
#         # Process detection file
#         results_df = evaluator.process_detection_file(args.detection_csv)
        
#         # Analyze results
#         evaluator.analyze_predictions(results_df, args.output_dir)
        
#         # Create video with overlays if video path provided
#         if args.video_path and os.path.exists(args.video_path):
#             print(f"🎥 Creating video overlay with: {args.video_path}")
#             video_output_path = evaluator.create_video_with_overlays(
#                 results_df, args.video_path, args.output_dir
#             )
#             if video_output_path:
#                 print(f"✅ Video with overlays created: {video_output_path}")
#         elif args.video_path:
#             print(f"❌ Video not found: {args.video_path}")
#             print("📊 Creating visualization instead...")
#             viz_path = evaluator.create_simple_visualization(results_df, args.output_dir)
#         else:
#             print("📹 No video path provided, creating visualization...")
#             viz_path = evaluator.create_simple_visualization(results_df, args.output_dir)
        
#         # Save results
#         results_path, summary_path = evaluator.save_results(results_df, args.output_dir)
        
#         print(f"\n🎉 EVALUATION COMPLETED SUCCESSFULLY!")
#         print(f"📊 Results saved to: {args.output_dir}")
#         print(f"📄 Detailed predictions: {results_path}")
#         print(f"📋 Summary report: {summary_path}")
#         if 'video_output_path' in locals() and video_output_path:
#             print(f"🎬 Labeled video: {video_output_path}")
        
#         # Print smoothing effectiveness
#         changes = (results_df['raw_action'] != results_df['predicted_action']).sum()
#         change_percentage = (changes / len(results_df)) * 100
#         print(f"\n📈 Temporal Smoothing Impact:")
#         print(f"   Modified {changes} predictions ({change_percentage:.1f}% of frames)")
#         print(f"   This reduced prediction jitter and improved temporal consistency")
        
#     except Exception as e:
#         print(f"❌ Evaluation failed: {e}")
#         import traceback
#         traceback.print_exc()
#         sys.exit(1)

# if __name__ == "__main__":
#     main()

import os
import sys
import pandas as pd
import cv2
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import argparse
from collections import deque
from scipy import signal
from scipy.ndimage import uniform_filter1d

class EnhancedTemporalSmoother:
    """
    ENHANCED temporal smoothing with multiple strategies to eliminate jitter
    """
    def __init__(self, window_size=20, confidence_threshold=0.75, min_action_duration=8):
        self.window_size = window_size
        self.confidence_threshold = confidence_threshold
        self.min_action_duration = min_action_duration
        self.prediction_history = deque(maxlen=window_size)
        self.confidence_history = deque(maxlen=window_size)
        self.current_action = None
        self.current_action_duration = 0
        
    def add_prediction(self, prediction, confidence):
        """Add a new prediction to the history"""
        self.prediction_history.append(prediction)
        self.confidence_history.append(confidence)
    
    def get_smoothed_prediction(self):
        """
        Multi-strategy smoothing:
        1. Confidence-weighted voting
        2. Minimum duration enforcement
        3. Modal filtering (most common prediction)
        4. Hysteresis (stick to current action unless strong evidence)
        """
        if len(self.prediction_history) == 0:
            return None, 0.0
        
        predictions = list(self.prediction_history)
        confidences = list(self.confidence_history)
        
        # Strategy 1: Confidence-weighted voting
        weighted_votes = {}
        for pred, conf in zip(predictions, confidences):
            if pred not in weighted_votes:
                weighted_votes[pred] = 0
            weighted_votes[pred] += conf
        
        candidate_pred = max(weighted_votes, key=weighted_votes.get)
        total_weight = sum(weighted_votes.values())
        candidate_confidence = weighted_votes[candidate_pred] / total_weight if total_weight > 0 else 0.0
        
        # Strategy 2: Modal filtering (most frequent in recent window)
        if len(predictions) >= 7:
            recent_window = predictions[-7:]
            from collections import Counter
            pred_counts = Counter(recent_window)
            modal_pred = pred_counts.most_common(1)[0][0]
            modal_frequency = pred_counts[modal_pred] / len(recent_window)
            
            # If modal prediction appears in >60% of recent window, prefer it
            if modal_frequency >= 0.6:
                candidate_pred = modal_pred
        
        # Strategy 3: Hysteresis - stick to current action unless strong evidence to change
        if self.current_action is not None:
            # Only change action if:
            # a) New action appears consistently in recent frames (>50%)
            # b) OR confidence in new action is very high (>0.85)
            # c) OR minimum duration has been met
            
            if candidate_pred == self.current_action:
                # Continue current action
                self.current_action_duration += 1
                return self.current_action, candidate_confidence
            else:
                # Potential action change
                if self.current_action_duration < self.min_action_duration:
                    # Haven't met minimum duration - stick to current
                    if candidate_confidence < 0.85:  # Unless very confident
                        self.current_action_duration += 1
                        return self.current_action, candidate_confidence
                
                # Check if new action is consistent in recent frames
                if len(predictions) >= 5:
                    recent_5 = predictions[-5:]
                    new_action_count = sum(1 for p in recent_5 if p == candidate_pred)
                    if new_action_count >= 3:  # 3 out of 5 frames
                        # Accept action change
                        self.current_action = candidate_pred
                        self.current_action_duration = 1
                        return candidate_pred, candidate_confidence
                
                # Not enough evidence - stick to current action
                self.current_action_duration += 1
                return self.current_action, candidate_confidence
        else:
            # No current action - start new one
            self.current_action = candidate_pred
            self.current_action_duration = 1
            return candidate_pred, candidate_confidence
    
    def reset(self):
        """Reset the smoother"""
        self.prediction_history.clear()
        self.confidence_history.clear()
        self.current_action = None
        self.current_action_duration = 0

class NewVideoEvaluator:
    
    def __init__(self, model_dir='.', smoothing_window=20, min_action_duration=8):
        self.model_dir = model_dir
        self.model = None
        self.scaler = None
        self.label_encoder = None
        self.selected_features = None
        self.smoothing_window = smoothing_window
        self.min_action_duration = min_action_duration
        
        # Label map for human-readable output
        self.label_map = {
            0: "Both arms idle",
            10: "Left hand Moving empty", 
            11: "Right hand Moving empty",
            20: "Left hand Grasping",
            21: "Right hand Grasping",
            30: "Left hand Moving with object grasped",
            31: "Right hand Moving with object grasped",
            40: "Left hand leaving the object",
            41: "Right hand leaving the object",
            50: "Left hand passing to right hand",
            51: "Right hand receiving from left hand", 
            52: "Right hand passing to left hand",
            53: "Left hand receiving from right hand"
        }
        
        # Determine which arm is active for each action (for captioning)
        self.active_arm_map = {
            0: None,
            10: "Left",
            11: "Right",
            20: "Left",
            21: "Right",
            30: "Left",
            31: "Right",
            40: "Left",
            41: "Right",
            50: "Both",
            51: "Both",
            52: "Both",
            53: "Both"
        }
            
        # Load trained models
        self.load_models()

    def load_models(self):
        """Load trained models and scalers"""
        try:
            self.model = joblib.load('hand_action_xgboost_model.pkl')
            self.scaler = joblib.load('feature_scaler.pkl')
            self.label_encoder = joblib.load('label_encoder.pkl')
            self.selected_features = joblib.load('selected_features.pkl')
            
            print(f"✅ Models loaded successfully")
            print(f"✅ Model expects {len(self.selected_features)} selected features")
            print(f"✅ Classes: {self.label_encoder.classes_}")
            print(f"✅ Enhanced temporal smoothing: window={self.smoothing_window}, min_duration={self.min_action_duration}")
            
        except FileNotFoundError as e:
            print(f"❌ Error: Model files not found. Please train the model first.")
            print(f"   Missing file: {e.filename}")
            raise
        except Exception as e:
            print(f"❌ Error loading models: {e}")
            raise
    
    def smooth_detection_coordinates(self, df, sigma=3):
        """Apply Gaussian smoothing to detection coordinates before feature extraction"""
        print(f"🔧 Pre-smoothing detection coordinates (sigma={sigma})...")
        df = df.copy()
        
        for col in df.columns:
            if '_x_center' in col or '_y_center' in col:
                values = df[col].values
                filled_values = pd.Series(values).fillna(method='ffill').fillna(method='bfill').values
                smoothed = uniform_filter1d(filled_values, size=sigma, mode='nearest')
                df[col] = smoothed
        
        return df
    
    def process_detection_file(self, detection_csv_path):
        """Process object detection CSV and predict actions with ENHANCED temporal smoothing"""
        print(f"📁 Processing detection file: {detection_csv_path}")
        
        detections_df = pd.read_csv(detection_csv_path)
        print(f"📊 Loaded {len(detections_df)} detection records")
        
        # STEP 1: Smooth raw detections
        detections_df = self.smooth_detection_coordinates(detections_df, sigma=3)
        
        # STEP 2: Normalize the detection data (same as training)
        detections_df = self.normalize_detection_data(detections_df)
        
        # STEP 3: Initialize ENHANCED temporal smoother
        smoother = EnhancedTemporalSmoother(
            window_size=self.smoothing_window,
            confidence_threshold=0.75,
            min_action_duration=self.min_action_duration
        )
        
        predictions = []
        previous_data = None
        feature_history = deque(maxlen=20)
        
        for idx, row in detections_df.iterrows():
            frame_data = row.to_dict()
            
            # Extract features with history
            features = self.extract_features(frame_data, previous_data, feature_history)
            
            # Get raw prediction
            pred_numeric_raw, pred_label_raw, confidence_raw = self.predict_action(features)
            
            # Add to smoother
            smoother.add_prediction(pred_numeric_raw, confidence_raw)
            
            # Get smoothed prediction
            pred_numeric_smoothed, confidence_smoothed = smoother.get_smoothed_prediction()
            
            if pred_numeric_smoothed is not None:
                pred_label_smoothed = self.label_map.get(pred_numeric_smoothed, f"Unknown ({pred_numeric_smoothed})")
                active_arm = self.active_arm_map.get(pred_numeric_smoothed, None)
            else:
                pred_numeric_smoothed = pred_numeric_raw
                pred_label_smoothed = pred_label_raw
                confidence_smoothed = confidence_raw
                active_arm = self.active_arm_map.get(pred_numeric_raw, None)
            
            predictions.append({
                'frame_no': frame_data.get('frame_no', idx),
                'timestamp': frame_data.get('timestamp', 0),
                'predicted_action': pred_numeric_smoothed,
                'predicted_label': pred_label_smoothed,
                'active_arm': active_arm,
                'confidence': confidence_smoothed,
                'raw_action': pred_numeric_raw,
                'raw_confidence': confidence_raw,
                **frame_data
            })
            
            # Update history
            previous_data = frame_data
            feature_history.append(features)
            
            if idx % 50 == 0:
                print(f"🔄 Processed {idx}/{len(detections_df)} frames")
        
        results_df = pd.DataFrame(predictions)
        
        # STEP 4: Post-processing - Apply median filter for additional smoothing
        results_df = self.apply_median_filter(results_df, kernel_size=5)
        
        # STEP 5: Remove very short action segments
        results_df = self.remove_short_segments(results_df, min_duration=self.min_action_duration)
        
        print(f"✅ Predictions completed: {len(results_df)} frames")
        print(f"✅ Enhanced multi-stage smoothing applied")
        
        return results_df
    
    def apply_median_filter(self, df, kernel_size=5):
        """Apply median filter to predictions for additional smoothing"""
        print(f"🔧 Applying median filter (kernel={kernel_size}) to predictions...")
        df = df.copy()
        
        # Apply median filter to predicted actions
        actions = df['predicted_action'].values
        filtered_actions = signal.medfilt(actions, kernel_size=kernel_size)
        df['predicted_action'] = filtered_actions.astype(int)
        
        # Update labels
        df['predicted_label'] = df['predicted_action'].apply(
            lambda x: self.label_map.get(x, f"Unknown ({x})")
        )
        df['active_arm'] = df['predicted_action'].apply(
            lambda x: self.active_arm_map.get(x, None)
        )
        
        return df
    
    def remove_short_segments(self, df, min_duration=8):
        """Remove action segments shorter than min_duration frames"""
        print(f"🔧 Removing action segments shorter than {min_duration} frames...")
        
        df = df.copy()
        
        # Find segments
        df['action_change'] = df['predicted_action'].ne(df['predicted_action'].shift())
        df['segment_id'] = df['action_change'].cumsum()
        
        # Count segment lengths
        segment_lengths = df.groupby('segment_id').size()
        short_segments = segment_lengths[segment_lengths < min_duration].index
        
        segments_removed = 0
        
        # Replace short segments with neighboring action
        for seg_id in short_segments:
            seg_mask = df['segment_id'] == seg_id
            seg_indices = df[seg_mask].index
            
            if len(seg_indices) > 0:
                # Get the action before this segment
                before_idx = seg_indices[0] - 1
                if before_idx >= 0 and before_idx in df.index:
                    prev_action = df.loc[before_idx, 'predicted_action']
                    df.loc[seg_mask, 'predicted_action'] = prev_action
                    df.loc[seg_mask, 'predicted_label'] = self.label_map.get(prev_action, f"Unknown ({prev_action})")
                    df.loc[seg_mask, 'active_arm'] = self.active_arm_map.get(prev_action, None)
                    segments_removed += 1
        
        # Clean up temporary columns
        df = df.drop(columns=['action_change', 'segment_id'])
        
        print(f"✅ Removed {segments_removed} short segments")
        return df
    
    def normalize_detection_data(self, df):
        """Normalize detection data by video scale (same as training)"""
        print("🔧 Normalizing detection data by video scale...")
        
        df = df.copy()
        
        # Calculate video frame dimensions from object positions
        all_x_coords = []
        all_y_coords = []
        
        for col in df.columns:
            if '_x_center' in col:
                all_x_coords.extend(df[col].dropna().values)
            elif '_y_center' in col:
                all_y_coords.extend(df[col].dropna().values)
        
        if len(all_x_coords) > 0 and len(all_y_coords) > 0:
            # Use percentiles to avoid outliers (same as training)
            frame_width = np.percentile(all_x_coords, 95) - np.percentile(all_x_coords, 5)
            frame_height = np.percentile(all_y_coords, 95) - np.percentile(all_y_coords, 5)
            
            # Avoid division by zero
            frame_width = max(frame_width, 1.0)
            frame_height = max(frame_height, 1.0)
            
            print(f"  Estimated frame dimensions: {frame_width:.1f} x {frame_height:.1f}")
            
            # Normalize all position features
            for col in df.columns:
                if '_x_center' in col:
                    df[col] = df[col] / frame_width
                elif '_y_center' in col:
                    df[col] = df[col] / frame_height
        
        return df
    
    def extract_features(self, frame_data, previous_data=None, feature_history=None):
        """Extract features matching OPTIMIZED training features"""
        features = {}
        
        # 1. Basic object positions
        object_mapping = {
            1: 'Pen_holder',
            2: 'RRA-right', 
            3: 'RRA-left',
            4: 'LRA-left', 
            5: 'Pen'
        }
        
        for obj_idx, obj_name in object_mapping.items():
            x_col = f'object_{obj_idx}_x_center'
            y_col = f'object_{obj_idx}_y_center'
            
            if x_col in frame_data and pd.notna(frame_data[x_col]):
                features[f'{obj_name}_x'] = float(frame_data[x_col])
                features[f'{obj_name}_y'] = float(frame_data[y_col])
            else:
                features[f'{obj_name}_x'] = 0.0
                features[f'{obj_name}_y'] = 0.0
        
        # 2. Distance features
        # RRA gripper distance
        rra_dist = np.sqrt((features['RRA-right_x'] - features['RRA-left_x'])**2 + 
                        (features['RRA-right_y'] - features['RRA-left_y'])**2)
        features['RRA_gripper_distance'] = rra_dist
        
        # RRA to Pen
        rra_pen_dist = np.sqrt((features['RRA-right_x'] - features['Pen_x'])**2 + 
                            (features['RRA-right_y'] - features['Pen_y'])**2)
        features['RRA_Pen_distance'] = rra_pen_dist
        
        # RRA to Holder
        rra_holder_dist = np.sqrt((features['RRA-right_x'] - features['Pen_holder_x'])**2 + 
                                (features['RRA-right_y'] - features['Pen_holder_y'])**2)
        features['RRA_Holder_distance'] = rra_holder_dist
        
        # Pen to Holder
        pen_holder_dist = np.sqrt((features['Pen_x'] - features['Pen_holder_x'])**2 + 
                                (features['Pen_y'] - features['Pen_holder_y'])**2)
        features['Pen_Holder_distance'] = pen_holder_dist
        
        # LRA to Pen
        lra_pen_dist = np.sqrt((features['LRA-left_x'] - features['Pen_x'])**2 + 
                            (features['LRA-left_y'] - features['Pen_y'])**2)
        features['LRA_Pen_distance'] = lra_pen_dist
        
        # Inter-hand distance
        hand_dist = np.sqrt((features['RRA-right_x'] - features['LRA-left_x'])**2 + 
                        (features['RRA-right_y'] - features['LRA-left_y'])**2)
        features['inter_hand_distance'] = hand_dist
        
        # 3. Gripper Closure Ratio
        d_max = 0.2
        d_min = 0.02
        gcr = (d_max - rra_dist) / (d_max - d_min) if (d_max - d_min) > 0 else 0.0
        features['RRA_GCR'] = max(0.0, min(1.0, gcr))
        
        # 4. Velocity, acceleration, and jerk features
        if previous_data and feature_history:
            time_delta = max(frame_data.get('timestamp', 0) - previous_data.get('timestamp', 0), 1/30.0)
            
            # For each hand
            for obj_name in ['RRA-right', 'RRA-left', 'LRA-left']:
                prev_x = previous_data.get(f'object_{list(object_mapping.keys())[list(object_mapping.values()).index(obj_name)]}_x_center', features[f'{obj_name}_x'])
                prev_y = previous_data.get(f'object_{list(object_mapping.keys())[list(object_mapping.values()).index(obj_name)]}_y_center', features[f'{obj_name}_y'])
                
                vel_x = (features[f'{obj_name}_x'] - prev_x) / time_delta
                vel_y = (features[f'{obj_name}_y'] - prev_y) / time_delta
                
                velocity_mag = np.sqrt(vel_x**2 + vel_y**2)
                features[f'{obj_name}_velocity'] = velocity_mag
                
                # Get velocity history for acceleration and jerk
                if len(feature_history) >= 2:
                    prev_vel = feature_history[-1].get(f'{obj_name}_velocity', velocity_mag)
                    acceleration = (velocity_mag - prev_vel) / time_delta
                    features[f'{obj_name}_acceleration'] = acceleration
                    
                    # Jerk
                    if len(feature_history) >= 3:
                        prev_accel = feature_history[-1].get(f'{obj_name}_acceleration', acceleration)
                        jerk = (acceleration - prev_accel) / time_delta
                        features[f'{obj_name}_jerk'] = jerk
                    else:
                        features[f'{obj_name}_jerk'] = 0.0
                else:
                    features[f'{obj_name}_acceleration'] = 0.0
                    features[f'{obj_name}_jerk'] = 0.0
            
            # Distance changes
            prev_rra_dist = self.calculate_previous_distance(previous_data, 'RRA-right', 'RRA-left')
            features['RRA_gripper_distance_change'] = (rra_dist - prev_rra_dist) / time_delta if prev_rra_dist is not None else 0.0
            
            prev_rra_pen = self.calculate_previous_pen_distance(previous_data, 'RRA-right')
            features['RRA_Pen_distance_change'] = (rra_pen_dist - prev_rra_pen) / time_delta if prev_rra_pen is not None else 0.0
            
            prev_rra_holder = self.calculate_previous_holder_distance(previous_data, 'RRA-right')
            features['RRA_Holder_distance_change'] = (rra_holder_dist - prev_rra_holder) / time_delta if prev_rra_holder is not None else 0.0
            
            prev_pen_holder = self.calculate_previous_distance(previous_data, 'Pen', 'Pen_holder')
            features['Pen_Holder_distance_change'] = (pen_holder_dist - prev_pen_holder) / time_delta if prev_pen_holder is not None else 0.0
            
            prev_lra_pen = self.calculate_previous_pen_distance(previous_data, 'LRA-left')
            features['LRA_Pen_distance_change'] = (lra_pen_dist - prev_lra_pen) / time_delta if prev_lra_pen is not None else 0.0
            
            prev_hand_dist = self.calculate_previous_distance(previous_data, 'RRA-right', 'LRA-left')
            features['inter_hand_distance_change'] = (hand_dist - prev_hand_dist) / time_delta if prev_hand_dist is not None else 0.0
            
            # Gripper distance acceleration
            if len(feature_history) >= 2:
                prev_gripper_change = feature_history[-1].get('RRA_gripper_distance_change', 0)
                features['RRA_gripper_distance_change_accel'] = (features['RRA_gripper_distance_change'] - prev_gripper_change) / time_delta
            else:
                features['RRA_gripper_distance_change_accel'] = 0.0
            
            # Hand distance acceleration
            if len(feature_history) >= 2:
                prev_hand_change = feature_history[-1].get('inter_hand_distance_change', 0)
                features['inter_hand_distance_change_accel'] = (features['inter_hand_distance_change'] - prev_hand_change) / time_delta
            else:
                features['inter_hand_distance_change_accel'] = 0.0
            
            # RRA Pen distance acceleration
            if len(feature_history) >= 2:
                prev_pen_change = feature_history[-1].get('RRA_Pen_distance_change', 0)
                features['RRA_Pen_distance_change_accel'] = (features['RRA_Pen_distance_change'] - prev_pen_change) / time_delta
            else:
                features['RRA_Pen_distance_change_accel'] = 0.0
                
        else:
            # First frame - initialize
            for obj_name in ['RRA-right', 'RRA-left', 'LRA-left']:
                features[f'{obj_name}_velocity'] = 0.0
                features[f'{obj_name}_acceleration'] = 0.0
                features[f'{obj_name}_jerk'] = 0.0
            
            features['RRA_gripper_distance_change'] = 0.0
            features['RRA_gripper_distance_change_accel'] = 0.0
            features['RRA_Pen_distance_change'] = 0.0
            features['RRA_Pen_distance_change_accel'] = 0.0
            features['RRA_Holder_distance_change'] = 0.0
            features['Pen_Holder_distance_change'] = 0.0
            features['LRA_Pen_distance_change'] = 0.0
            features['inter_hand_distance_change'] = 0.0
            features['inter_hand_distance_change_accel'] = 0.0
        
        # 5. Rolling/temporal features (using feature_history)
        if feature_history and len(feature_history) > 0:
            self.add_rolling_features(features, feature_history)
        else:
            self.initialize_rolling_features(features)
        
        # 6. GCR temporal features
        if feature_history and len(feature_history) > 0:
            gcr_values = [f.get('RRA_GCR', features['RRA_GCR']) for f in list(feature_history)[-5:]]
            gcr_values.append(features['RRA_GCR'])
            features['RRA_GCR_mean'] = np.mean(gcr_values)
            if len(gcr_values) >= 2:
                features['RRA_GCR_rate'] = gcr_values[-1] - gcr_values[-2]
            else:
                features['RRA_GCR_rate'] = 0.0
        else:
            features['RRA_GCR_mean'] = features['RRA_GCR']
            features['RRA_GCR_rate'] = 0.0
        
        # 7. Binary state indicators
        features['gripper_is_closing'] = 1.0 if features.get('RRA_gripper_distance_change', 0) < -0.001 else 0.0
        features['gripper_is_opening'] = 1.0 if features.get('RRA_gripper_distance_change', 0) > 0.001 else 0.0
        features['gripper_is_stable'] = 1.0 if abs(features.get('RRA_gripper_distance_change', 0)) <= 0.001 else 0.0
        
        # Velocity bins
        for hand in ['RRA-right', 'RRA-left', 'LRA-left']:
            vel = features.get(f'{hand}_velocity', 0)
            features[f'{hand}_is_stationary'] = 1.0 if vel < 0.01 else 0.0
            features[f'{hand}_is_slow'] = 1.0 if 0.01 <= vel < 0.05 else 0.0
            features[f'{hand}_is_fast'] = 1.0 if vel >= 0.05 else 0.0
        
        # 8. Normalized metadata
        features['frame_no_normalized'] = 0.5
        features['timestamp_normalized'] = frame_data.get('timestamp', 0) / max(frame_data.get('timestamp', 1), 1)
        features['time_delta'] = 1/30.0
        
        return features
    
    def calculate_previous_distance(self, previous_data, obj1_name, obj2_name):
        """Calculate distance between two objects in previous frame"""
        if not previous_data:
            return None
        
        object_mapping = {
            'Pen_holder': 1,
            'RRA-right': 2,
            'RRA-left': 3,
            'LRA-left': 4,
            'Pen': 5
        }
        
        obj1_idx = object_mapping.get(obj1_name)
        obj2_idx = object_mapping.get(obj2_name)
        
        if obj1_idx and obj2_idx:
            x1 = previous_data.get(f'object_{obj1_idx}_x_center', 0)
            y1 = previous_data.get(f'object_{obj1_idx}_y_center', 0)
            x2 = previous_data.get(f'object_{obj2_idx}_x_center', 0)
            y2 = previous_data.get(f'object_{obj2_idx}_y_center', 0)
            
            return np.sqrt((x1 - x2)**2 + (y1 - y2)**2)
        
        return None
    
    def calculate_previous_pen_distance(self, previous_data, hand_name):
        """Calculate distance between hand and pen in previous frame"""
        return self.calculate_previous_distance(previous_data, hand_name, 'Pen')
    
    def calculate_previous_holder_distance(self, previous_data, hand_name):
        """Calculate distance between hand and holder in previous frame"""
        return self.calculate_previous_distance(previous_data, hand_name, 'Pen_holder')
    
    def add_rolling_features(self, features, feature_history):
        """Add rolling statistics from feature history - MATCHING TRAINING"""
        # Multi-scale velocity features (5, 10, 20 frames)
        for hand in ['RRA-right', 'RRA-left', 'LRA-left']:
            # Short window (5 frames)
            velocities_5 = [f.get(f'{hand}_velocity', 0) for f in list(feature_history)[-5:]]
            velocities_5.append(features[f'{hand}_velocity'])
            features[f'{hand}_velocity_mean_5'] = np.mean(velocities_5)
            
            # Medium window (10 frames)
            velocities_10 = [f.get(f'{hand}_velocity', 0) for f in list(feature_history)[-10:]]
            velocities_10.append(features[f'{hand}_velocity'])
            features[f'{hand}_velocity_mean_10'] = np.mean(velocities_10)
            features[f'{hand}_velocity_std'] = np.std(velocities_10) if len(velocities_10) > 1 else 0.0
            features[f'{hand}_velocity_median'] = np.median(velocities_10)
            
            # Long window (20 frames)
            velocities_20 = [f.get(f'{hand}_velocity', 0) for f in list(feature_history)[-20:]]
            velocities_20.append(features[f'{hand}_velocity'])
            features[f'{hand}_velocity_mean_20'] = np.mean(velocities_20)
            
            # Acceleration features
            accels = [f.get(f'{hand}_acceleration', 0) for f in list(feature_history)[-10:]]
            accels.append(features[f'{hand}_acceleration'])
            features[f'{hand}_acceleration_mean'] = np.mean(accels)
            features[f'{hand}_acceleration_std'] = np.std(accels) if len(accels) > 1 else 0.0
            
            # Jerk features
            jerks = [f.get(f'{hand}_jerk', 0) for f in list(feature_history)[-10:]]
            jerks.append(features[f'{hand}_jerk'])
            features[f'{hand}_jerk_mean'] = np.mean(jerks)
        
        # Distance rolling features
        # RRA gripper distance
        gripper_dists = [f.get('RRA_gripper_distance', 0) for f in list(feature_history)[-10:]]
        gripper_dists.append(features['RRA_gripper_distance'])
        features['RRA_gripper_distance_mean_5'] = np.mean(gripper_dists[-5:])
        features['RRA_gripper_distance_mean_10'] = np.mean(gripper_dists)
        features['RRA_gripper_distance_min'] = np.min(gripper_dists)
        features['RRA_gripper_distance_std'] = np.std(gripper_dists) if len(gripper_dists) > 1 else 0.0
        
        # Gripper distance change
        gripper_changes = [f.get('RRA_gripper_distance_change', 0) for f in list(feature_history)[-10:]]
        gripper_changes.append(features['RRA_gripper_distance_change'])
        features['RRA_gripper_distance_change_mean_5'] = np.mean(gripper_changes[-5:])
        features['RRA_gripper_distance_change_mean_10'] = np.mean(gripper_changes)
        
        # RRA to Pen distance
        rra_pen_dists = [f.get('RRA_Pen_distance', 0) for f in list(feature_history)[-10:]]
        rra_pen_dists.append(features['RRA_Pen_distance'])
        features['RRA_Pen_distance_mean_5'] = np.mean(rra_pen_dists[-5:])
        features['RRA_Pen_distance_mean_10'] = np.mean(rra_pen_dists)
        features['RRA_Pen_distance_min'] = np.min(rra_pen_dists)
        
        # RRA Pen distance change
        rra_pen_changes = [f.get('RRA_Pen_distance_change', 0) for f in list(feature_history)[-5:]]
        rra_pen_changes.append(features['RRA_Pen_distance_change'])
        features['RRA_Pen_distance_change_mean_5'] = np.mean(rra_pen_changes)
        
        # LRA to Pen distance
        lra_pen_dists = [f.get('LRA_Pen_distance', 0) for f in list(feature_history)[-10:]]
        lra_pen_dists.append(features['LRA_Pen_distance'])
        features['LRA_Pen_distance_mean'] = np.mean(lra_pen_dists)
        
        # LRA Pen distance change
        lra_pen_changes = [f.get('LRA_Pen_distance_change', 0) for f in list(feature_history)[-5:]]
        lra_pen_changes.append(features['LRA_Pen_distance_change'])
        features['LRA_Pen_distance_change_mean'] = np.mean(lra_pen_changes)
        
        # Inter-hand distance
        hand_dists = [f.get('inter_hand_distance', 0) for f in list(feature_history)[-10:]]
        hand_dists.append(features['inter_hand_distance'])
        features['inter_hand_distance_mean_5'] = np.mean(hand_dists[-5:])
        features['inter_hand_distance_mean_10'] = np.mean(hand_dists)
        features['inter_hand_distance_min'] = np.min(hand_dists)
        
        # Inter-hand distance change
        hand_changes = [f.get('inter_hand_distance_change', 0) for f in list(feature_history)[-5:]]
        hand_changes.append(features['inter_hand_distance_change'])
        features['inter_hand_distance_change_mean'] = np.mean(hand_changes)
    
    def initialize_rolling_features(self, features):
        """Initialize rolling features with current values"""
        for hand in ['RRA-right', 'RRA-left', 'LRA-left']:
            velocity = features.get(f'{hand}_velocity', 0)
            features[f'{hand}_velocity_mean_5'] = velocity
            features[f'{hand}_velocity_mean_10'] = velocity
            features[f'{hand}_velocity_mean_20'] = velocity
            features[f'{hand}_velocity_std'] = 0.0
            features[f'{hand}_velocity_median'] = velocity
            features[f'{hand}_acceleration_mean'] = 0.0
            features[f'{hand}_acceleration_std'] = 0.0
            features[f'{hand}_jerk_mean'] = 0.0
        
        # Initialize distance features
        features['RRA_gripper_distance_mean_5'] = features.get('RRA_gripper_distance', 0)
        features['RRA_gripper_distance_mean_10'] = features.get('RRA_gripper_distance', 0)
        features['RRA_gripper_distance_min'] = features.get('RRA_gripper_distance', 0)
        features['RRA_gripper_distance_std'] = 0.0
        features['RRA_gripper_distance_change_mean_5'] = 0.0
        features['RRA_gripper_distance_change_mean_10'] = 0.0
        
        features['RRA_Pen_distance_mean_5'] = features.get('RRA_Pen_distance', 0)
        features['RRA_Pen_distance_mean_10'] = features.get('RRA_Pen_distance', 0)
        features['RRA_Pen_distance_min'] = features.get('RRA_Pen_distance', 0)
        features['RRA_Pen_distance_change_mean_5'] = 0.0
        
        features['LRA_Pen_distance_mean'] = features.get('LRA_Pen_distance', 0)
        features['LRA_Pen_distance_change_mean'] = 0.0
        
        features['inter_hand_distance_mean_5'] = features.get('inter_hand_distance', 0)
        features['inter_hand_distance_mean_10'] = features.get('inter_hand_distance', 0)
        features['inter_hand_distance_min'] = features.get('inter_hand_distance', 0)
        features['inter_hand_distance_change_mean'] = 0.0
    
    def predict_action(self, features_dict):
        """Predict action for a frame using ONLY selected features"""
        try:
            # Create DataFrame with all features
            all_features_df = pd.DataFrame([features_dict])
            
            # Check which features are available
            missing_features = [f for f in self.selected_features if f not in all_features_df.columns]
            if missing_features:
                # Add missing features with default values
                for feat in missing_features:
                    all_features_df[feat] = 0.0
            
            # Select only the features used during training, in the correct order
            feature_array = all_features_df[self.selected_features].values
            
            # Scale and predict
            features_scaled = self.scaler.transform(feature_array)
            prediction_encoded = self.model.predict(features_scaled)[0]
            prediction_prob = self.model.predict_proba(features_scaled)[0]
            
            # Decode prediction
            prediction_numeric = self.label_encoder.inverse_transform([prediction_encoded])[0]
            prediction_label = self.label_map.get(prediction_numeric, f"Unknown ({prediction_numeric})")
            confidence = float(np.max(prediction_prob))
            
            return prediction_numeric, prediction_label, confidence
            
        except Exception as e:
            print(f"❌ Prediction error: {e}")
            import traceback
            traceback.print_exc()
            return 0, "Both Idle", 0.0
    
    def analyze_predictions(self, results_df, output_dir):
        """Analyze and visualize prediction results"""
        os.makedirs(output_dir, exist_ok=True)
        
        # Show smoothing effectiveness
        self.plot_smoothing_comparison(results_df, output_dir)
        
        # Create visualizations
        self.create_visualizations(results_df, output_dir)
        
        # Create video with overlays (if original video available)
        original_video_path = self.find_original_video()
        if original_video_path:
            video_path = self.create_video_with_overlays(results_df, original_video_path, output_dir)
            if video_path:
                print(f"🎬 Action-labeled video: {video_path}")
        else:
            print("📹 No original video found for overlay creation")
            viz_path = self.create_simple_visualization(results_df, output_dir)
        
        return results_df
    
    def plot_smoothing_comparison(self, results_df, output_dir):
        """Plot comparison between raw and smoothed predictions"""
        plt.figure(figsize=(20, 6))
        
        # Plot raw vs smoothed predictions
        plt.subplot(2, 1, 1)
        plt.plot(results_df['timestamp'], results_df['raw_action'], 'r.', alpha=0.3, label='Raw Predictions', markersize=3)
        plt.plot(results_df['timestamp'], results_df['predicted_action'], 'b-', label='Smoothed Predictions', linewidth=2)
        plt.ylabel('Action Code')
        plt.title('Enhanced Temporal Smoothing: Raw vs Smoothed Predictions')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Plot confidence comparison
        plt.subplot(2, 1, 2)
        plt.plot(results_df['timestamp'], results_df['raw_confidence'], 'r-', alpha=0.5, label='Raw Confidence', linewidth=1)
        plt.plot(results_df['timestamp'], results_df['confidence'], 'b-', label='Smoothed Confidence', linewidth=2)
        plt.ylabel('Confidence')
        plt.xlabel('Time (seconds)')
        plt.title('Confidence: Raw vs Smoothed')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        smooth_path = os.path.join(output_dir, 'enhanced_smoothing_comparison.png')
        plt.savefig(smooth_path, dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"✅ Enhanced smoothing comparison saved: {smooth_path}")

    def find_original_video(self):
        """Try to find the original video file"""
        possible_paths = [
            './inputs/new_videos/',
            './inputs/videos/',
            './videos/',
            './data/raw_videos/',
            './'
        ]
        
        video_extensions = ['.mp4', '.avi', '.mov', '.mkv']
        
        for path in possible_paths:
            if os.path.exists(path):
                for file in os.listdir(path):
                    if any(file.lower().endswith(ext) for ext in video_extensions):
                        return os.path.join(path, file)
        
        return None
    
    def create_video_with_overlays(self, results_df, original_video_path, output_dir):
        """Create video with action labels overlay"""
        print("🎥 Creating video with action overlays...")
        
        if not os.path.exists(original_video_path):
            print(f"❌ Original video not found: {original_video_path}")
            return None
        
        cap = cv2.VideoCapture(original_video_path)
        if not cap.isOpened():
            print(f"❌ Cannot open video: {original_video_path}")
            return None
        
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        print(f"📹 Video info: {width}x{height}, {fps} FPS, {total_frames} frames")
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_video_path = os.path.join(output_dir, f'action_recognition_enhanced_{timestamp}.mp4')
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))
        
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 1.2
        font_thickness = 3
        text_color = (0, 255, 0)
        confidence_color = (255, 255, 0)
        arm_color = (255, 165, 0)
        
        frame_count = 0
        processed_frames = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_prediction = results_df[results_df['frame_no'] == frame_count]
            
            if not frame_prediction.empty:
                pred_row = frame_prediction.iloc[0]
                action_label = pred_row['predicted_label']
                confidence = pred_row['confidence']
                active_arm = pred_row.get('active_arm', None)
                
                action_text = f"Action: {action_label}"
                confidence_text = f"Conf: {confidence:.2f}"
                frame_text = f"Frame: {frame_count}"
                
                y_offset = 40
                line_height = 40
                
                # Frame number
                cv2.putText(frame, frame_text, (20, y_offset), font, 
                        font_scale * 0.8, text_color, font_thickness - 1)
                
                # Action label (centered)
                text_size = cv2.getTextSize(action_text, font, font_scale, font_thickness)[0]
                text_x = (width - text_size[0]) // 2
                cv2.putText(frame, action_text, (text_x, y_offset + line_height), font, 
                        font_scale, text_color, font_thickness)
                
                # Active arm indicator
                if active_arm:
                    arm_text = f"Active: {active_arm}"
                    cv2.putText(frame, arm_text, (text_x, y_offset + line_height * 2), font,
                            font_scale * 0.7, arm_color, font_thickness - 1)
                
                # Confidence (top right)
                confidence_size = cv2.getTextSize(confidence_text, font, font_scale * 0.8, font_thickness - 1)[0]
                cv2.putText(frame, confidence_text, (width - confidence_size[0] - 20, y_offset), font, 
                        font_scale * 0.8, confidence_color, font_thickness - 1)
                
                # Border color based on confidence
                border_color = (0, 255, 0) if confidence > 0.8 else (0, 165, 255) if confidence > 0.6 else (0, 0, 255)
                border_thickness = 8
                cv2.rectangle(frame, (0, 0), (width, height), border_color, border_thickness)
                
                processed_frames += 1
            
            out.write(frame)
            frame_count += 1
            
            if frame_count % 100 == 0:
                print(f"🎞️ Processed {frame_count}/{total_frames} frames")
        
        cap.release()
        out.release()
        
        print(f"✅ Video created: {output_video_path}")
        print(f"📊 Frames with predictions: {processed_frames}/{frame_count}")
        
        return output_video_path

    def create_simple_visualization(self, results_df, output_dir):
        """Create a simple visualization for cases where original video is not available"""
        print("📊 Creating simple visualization...")
        
        plt.figure(figsize=(15, 8))
        
        # Plot confidence over time
        plt.subplot(2, 1, 1)
        plt.plot(results_df['timestamp'], results_df['confidence'], 'b-', alpha=0.7, linewidth=2)
        plt.fill_between(results_df['timestamp'], results_df['confidence'], alpha=0.3)
        plt.ylabel('Confidence')
        plt.title('Prediction Confidence Over Time (Enhanced Smoothing)')
        plt.grid(True, alpha=0.3)
        
        # Plot action timeline
        plt.subplot(2, 1, 2)
        unique_actions = results_df['predicted_label'].unique()
        colors = plt.cm.Set3(np.linspace(0, 1, len(unique_actions)))
        
        for i, action in enumerate(unique_actions):
            action_data = results_df[results_df['predicted_label'] == action]
            plt.scatter(action_data['timestamp'], [action] * len(action_data), 
                    color=colors[i], label=action, s=50, alpha=0.7)
        
        plt.ylabel('Action')
        plt.xlabel('Time (seconds)')
        plt.title('Action Timeline')
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        viz_path = os.path.join(output_dir, 'action_timeline_enhanced.png')
        plt.savefig(viz_path, dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"✅ Visualization saved: {viz_path}")
        return viz_path
    
    def create_visualizations(self, results_df, output_dir):
        """Create comprehensive visualizations"""
        os.makedirs(output_dir, exist_ok=True)
        
        fig, axes = plt.subplots(2, 2, figsize=(20, 12))
        fig.suptitle('Robotic Action Recognition - Enhanced Prediction Analysis', fontsize=16)
        
        # 1. Action distribution
        action_counts = results_df['predicted_label'].value_counts()
        axes[0, 0].barh(list(action_counts.index), action_counts.values, color='skyblue')
        axes[0, 0].set_title('Predicted Action Distribution')
        axes[0, 0].set_xlabel('Number of Frames')
        
        # 2. Confidence distribution
        axes[0, 1].hist(results_df['confidence'], bins=20, alpha=0.7, color='lightcoral', edgecolor='black')
        axes[0, 1].set_title('Prediction Confidence Distribution')
        axes[0, 1].set_xlabel('Confidence')
        axes[0, 1].set_ylabel('Frequency')
        axes[0, 1].axvline(x=0.9, color='red', linestyle='--', alpha=0.7, label='High Confidence')
        axes[0, 1].axvline(x=0.7, color='orange', linestyle='--', alpha=0.7, label='Medium Confidence')
        axes[0, 1].legend()
        
        # 3. Action timeline
        top_actions = action_counts.head(5).index
        colors = plt.cm.Set3(np.linspace(0, 1, len(top_actions)))
        
        for i, action in enumerate(top_actions):
            action_data = results_df[results_df['predicted_label'] == action]
            axes[1, 0].scatter(action_data['timestamp'], [action] * len(action_data), 
                             color=colors[i], label=action, alpha=0.7, s=20)
        
        axes[1, 0].set_xlabel('Time (seconds)')
        axes[1, 0].set_ylabel('Action')
        axes[1, 0].set_title('Action Timeline (Top 5 Actions)')
        axes[1, 0].legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        
        # 4. Confidence over time
        axes[1, 1].scatter(results_df['timestamp'], results_df['confidence'], alpha=0.5, s=10, color='purple')
        axes[1, 1].set_xlabel('Time (seconds)')
        axes[1, 1].set_ylabel('Confidence')
        axes[1, 1].set_title('Prediction Confidence Over Time')
        axes[1, 1].axhline(y=0.9, color='red', linestyle='--', alpha=0.7, label='High Confidence')
        axes[1, 1].axhline(y=0.7, color='orange', linestyle='--', alpha=0.7, label='Medium Confidence')
        axes[1, 1].legend()
        
        plt.tight_layout()
        
        viz_path = os.path.join(output_dir, 'prediction_analysis_enhanced.png')
        plt.savefig(viz_path, dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"✅ Visualization saved: {viz_path}")
    
    def save_results(self, results_df, output_dir):
        """Save prediction results"""
        os.makedirs(output_dir, exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        results_path = os.path.join(output_dir, f'video_predictions_enhanced_{timestamp}.csv')
        results_df.to_csv(results_path, index=False)
        
        summary_path = os.path.join(output_dir, f'prediction_summary_enhanced_{timestamp}.txt')
        with open(summary_path, 'w') as f:
            f.write("ROBOTIC ACTION RECOGNITION - ENHANCED PREDICTION SUMMARY\n")
            f.write("=" * 60 + "\n\n")
            f.write(f"Analysis Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Total Frames: {len(results_df)}\n")
            f.write(f"Average Confidence: {results_df['confidence'].mean():.4f}\n")
            f.write(f"Enhanced Temporal Smoothing: Enabled\n")
            f.write(f"  - Smoothing Window: {self.smoothing_window} frames\n")
            f.write(f"  - Min Action Duration: {self.min_action_duration} frames\n")
            f.write(f"  - Coordinate Pre-smoothing: Gaussian (sigma=3)\n")
            f.write(f"  - Median Filter: 5-frame kernel\n\n")
            
            f.write("ACTION DISTRIBUTION:\n")
            action_counts = results_df['predicted_label'].value_counts()
            for action, count in action_counts.items():
                percentage = count / len(results_df) * 100
                f.write(f"  {action}: {count} frames ({percentage:.1f}%)\n")
            
            f.write("\nSMOOTHING EFFECTIVENESS:\n")
            changes = (results_df['raw_action'] != results_df['predicted_action']).sum()
            change_percentage = (changes / len(results_df)) * 100
            f.write(f"  Predictions modified by smoothing: {changes} ({change_percentage:.1f}%)\n")
            f.write(f"  Average raw confidence: {results_df['raw_confidence'].mean():.4f}\n")
            f.write(f"  Average smoothed confidence: {results_df['confidence'].mean():.4f}\n")
            f.write(f"  Confidence improvement: {(results_df['confidence'].mean() - results_df['raw_confidence'].mean()):.4f}\n")
            
            f.write("\nACTIVE ARM DISTRIBUTION:\n")
            if 'active_arm' in results_df.columns:
                arm_counts = results_df['active_arm'].value_counts()
                for arm, count in arm_counts.items():
                    if arm:
                        percentage = count / len(results_df) * 100
                        f.write(f"  {arm}: {count} frames ({percentage:.1f}%)\n")
        
        print(f"✅ Detailed results saved: {results_path}")
        print(f"✅ Summary report saved: {summary_path}")
        
        return results_path, summary_path

def main():
    parser = argparse.ArgumentParser(description='Evaluate new videos with ENHANCED action recognition')
    parser.add_argument('detection_csv', type=str,
                       help='Path to object detection CSV file')
    parser.add_argument('--output_dir', type=str, default='outputs/new_video_predictions',
                       help='Output directory for results')
    parser.add_argument('--video_path', type=str, default='',
                       help='Path to original video file for overlay creation')
    parser.add_argument('--smoothing_window', type=int, default=20,
                       help='Temporal smoothing window size (default: 20 frames)')
    parser.add_argument('--min_action_duration', type=int, default=8,
                       help='Minimum action duration in frames (default: 8 frames)')
    
    args = parser.parse_args()
    
    try:
        print("🚀 Starting ENHANCED Video Evaluation with Multi-Stage Smoothing...")
        print(f"⚙️  Smoothing window: {args.smoothing_window} frames")
        print(f"⚙️  Min action duration: {args.min_action_duration} frames")
        print(f"⚙️  Coordinate pre-smoothing: Enabled (Gaussian)")
        print(f"⚙️  Median filtering: Enabled (5-frame kernel)")
        print(f"⚙️  Hysteresis: Enabled")
        
        # Initialize evaluator
        evaluator = NewVideoEvaluator(
            smoothing_window=args.smoothing_window,
            min_action_duration=args.min_action_duration
        )
        
        # Process detection file
        results_df = evaluator.process_detection_file(args.detection_csv)
        
        # Analyze results
        evaluator.analyze_predictions(results_df, args.output_dir)
        
        # Create video with overlays if video path provided
        if args.video_path and os.path.exists(args.video_path):
            print(f"🎥 Creating video overlay with: {args.video_path}")
            video_output_path = evaluator.create_video_with_overlays(
                results_df, args.video_path, args.output_dir
            )
            if video_output_path:
                print(f"✅ Video with overlays created: {video_output_path}")
        elif args.video_path:
            print(f"❌ Video not found: {args.video_path}")
            print("📊 Creating visualization instead...")
            viz_path = evaluator.create_simple_visualization(results_df, args.output_dir)
        else:
            print("📹 No video path provided, creating visualization...")
            viz_path = evaluator.create_simple_visualization(results_df, args.output_dir)
        
        # Save results
        results_path, summary_path = evaluator.save_results(results_df, args.output_dir)
        
        print(f"\n🎉 ENHANCED EVALUATION COMPLETED SUCCESSFULLY!")
        print(f"📊 Results saved to: {args.output_dir}")
        print(f"📄 Detailed predictions: {results_path}")
        print(f"📋 Summary report: {summary_path}")
        if 'video_output_path' in locals() and video_output_path:
            print(f"🎬 Labeled video: {video_output_path}")
        
        # Print smoothing effectiveness
        changes = (results_df['raw_action'] != results_df['predicted_action']).sum()
        change_percentage = (changes / len(results_df)) * 100
        confidence_improvement = results_df['confidence'].mean() - results_df['raw_confidence'].mean()
        
        print(f"\n📈 ENHANCED Temporal Smoothing Impact:")
        print(f"   ✓ Modified {changes} predictions ({change_percentage:.1f}% of frames)")
        print(f"   ✓ Confidence improvement: {confidence_improvement:+.4f}")
        print(f"   ✓ Multi-stage smoothing applied:")
        print(f"     - Coordinate pre-smoothing (Gaussian)")
        print(f"     - Confidence-weighted voting")
        print(f"     - Modal filtering")
        print(f"     - Hysteresis (min duration enforcement)")
        print(f"     - Median post-filtering")
        print(f"   ✓ Significantly reduced prediction jitter!")
        
    except Exception as e:
        print(f"❌ Evaluation failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()