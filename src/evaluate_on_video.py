import cv2
import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns
from collections import deque
import os

class VideoActionPredictor:
    def __init__(self, model_path, scaler_path, label_encoder_path):
        """Initialize the trained model for video prediction"""
        # Load trained components
        self.model = joblib.load(model_path)
        self.scaler = joblib.load(scaler_path)
        self.label_encoder = joblib.load(label_encoder_path)
        
        # Create reverse label mapping
        self.label_map = {
            0: "Both Idle",
            10: "Left hand Moving empty", 
            11: "Right hand Moving empty",
            20: "Left hand Grasping",
            21: "Right hand Grasping",
            31: "Right hand Moving with object grasped",
            41: "Right hand leaving the object",
            50: "Left hand passing to right hand",
            51: "Right hand receiving from left hand"
        }
        
        # Store feature names from training (we'll get this from the scaler)
        self.feature_names = getattr(self.scaler, 'feature_names_in_', None)
        
        # Prediction buffer for smoothing
        self.prediction_buffer = deque(maxlen=5)
        
        print("Model loaded successfully!")
        if self.feature_names is not None:
            print(f"Expected features: {len(self.feature_names)}")
        
    def extract_features_from_frame(self, frame_data):
        """
        Extract features from a single frame matching the training features
        """
        features = {}
        
        # 1. Basic object positions (from your CSV structure)
        key_objects = {
            'RRA-right': ('object_2_x_center', 'object_2_y_center'),
            'RRA-left': ('object_3_x_center', 'object_3_y_center'),
            'LRA-left': ('object_4_x_center', 'object_4_y_center'),
            'Pen': ('object_5_x_center', 'object_5_y_center'),
            'Pen_holder': ('object_1_x_center', 'object_1_y_center')
        }
        
        # Add basic positions
        for obj_name, (x_col, y_col) in key_objects.items():
            if x_col in frame_data and pd.notna(frame_data[x_col]):
                features[f'{obj_name}_x'] = float(frame_data[x_col])
                features[f'{obj_name}_y'] = float(frame_data[y_col])
            else:
                # Fill with zeros if missing
                features[f'{obj_name}_x'] = 0.0
                features[f'{obj_name}_y'] = 0.0
        
        # 2. Calculate distances (critical features)
        # RRA gripper distance
        if all(k in features for k in ['RRA-right_x', 'RRA-left_x']):
            rra_dist = np.sqrt((features['RRA-right_x'] - features['RRA-left_x'])**2 + 
                             (features['RRA-right_y'] - features['RRA-left_y'])**2)
            features['RRA_gripper_distance'] = rra_dist
        else:
            features['RRA_gripper_distance'] = 0.0
        
        # RRA to Pen distance
        if all(k in features for k in ['RRA-right_x', 'Pen_x']):
            rra_pen_dist = np.sqrt((features['RRA-right_x'] - features['Pen_x'])**2 + 
                                 (features['RRA-right_y'] - features['Pen_y'])**2)
            features['RRA_Pen_distance'] = rra_pen_dist
        else:
            features['RRA_Pen_distance'] = 0.0
        
        # LRA to Pen distance
        if all(k in features for k in ['LRA-left_x', 'Pen_x']):
            lra_pen_dist = np.sqrt((features['LRA-left_x'] - features['Pen_x'])**2 + 
                                 (features['LRA-left_y'] - features['Pen_y'])**2)
            features['LRA_Pen_distance'] = lra_pen_dist
        else:
            features['LRA_Pen_distance'] = 0.0
        
        # Inter-hand distance
        if all(k in features for k in ['RRA-right_x', 'LRA-left_x']):
            hand_dist = np.sqrt((features['RRA-right_x'] - features['LRA-left_x'])**2 + 
                              (features['RRA-right_y'] - features['LRA-left_y'])**2)
            features['inter_hand_distance'] = hand_dist
        else:
            features['inter_hand_distance'] = 0.0
        
        # 3. Add basic metadata
        features['frame_no'] = float(frame_data.get('frame_no', 0))
        features['timestamp'] = float(frame_data.get('timestamp', 0))
        
        return features
    
    def get_expected_features(self):
        """Get the list of features expected by the model"""
        # If we have feature names from scaler, use those
        if self.feature_names is not None:
            return self.feature_names.tolist()
        
        # Otherwise, use the most important features from training
        # These should match what we used in training
        expected_features = [
            'RRA-right_x', 'RRA-right_y', 'RRA-left_x', 'RRA-left_y',
            'LRA-left_x', 'LRA-left_y', 'Pen_x', 'Pen_y', 
            'Pen_holder_x', 'Pen_holder_y', 'RRA_gripper_distance',
            'RRA_Pen_distance', 'LRA_Pen_distance', 'inter_hand_distance',
            'frame_no', 'timestamp'
        ]
        
        return expected_features
    
    def predict_action(self, features_dict):
        """Predict action for a single frame"""
        try:
            # Get expected feature names
            expected_features = self.get_expected_features()
            
            # Create feature array in correct order
            feature_vector = []
            for feature in expected_features:
                if feature in features_dict:
                    feature_vector.append(float(features_dict[feature]))
                else:
                    feature_vector.append(0.0)  # Fill missing with 0
            
            # Convert to numpy array and reshape for single sample
            feature_array = np.array(feature_vector).reshape(1, -1)
            
            # Scale features
            features_scaled = self.scaler.transform(feature_array)
            
            # Predict
            prediction_encoded = self.model.predict(features_scaled)[0]
            prediction_prob = self.model.predict_proba(features_scaled)[0]
            
            # Decode prediction
            prediction_numeric = self.label_encoder.inverse_transform([prediction_encoded])[0]
            prediction_label = self.label_map.get(prediction_numeric, f"Unknown ({prediction_numeric})")
            
            # Get confidence
            confidence = float(np.max(prediction_prob))
            
            return prediction_numeric, prediction_label, confidence
            
        except Exception as e:
            print(f"Prediction error: {e}")
            # Return default prediction in case of error
            return 0, "Both Idle", 0.0
    
    def predict_with_smoothing(self, features_dict):
        """Predict action with temporal smoothing"""
        numeric_pred, label, confidence = self.predict_action(features_dict)
        self.prediction_buffer.append(numeric_pred)
        
        # Use mode (most frequent) of recent predictions for smoothing
        if len(self.prediction_buffer) > 0:
            smoothed_pred = max(set(self.prediction_buffer), key=self.prediction_buffer.count)
            smoothed_label = self.label_map.get(smoothed_pred, f"Unknown ({smoothed_pred})")
        else:
            smoothed_pred, smoothed_label = numeric_pred, label
            
        return smoothed_pred, smoothed_label, confidence

def process_video_with_predictions(csv_file_path):
    """Process video frames with action predictions"""
    
    print("Loading trained model...")
    predictor = VideoActionPredictor(
        'hand_action_xgboost_model.pkl',
        'feature_scaler.pkl', 
        'label_encoder.pkl'
    )
    
    # Load your CSV data
    print(f"Loading data from {csv_file_path}...")
    df = pd.read_csv(csv_file_path)
    print(f"Loaded {len(df)} frames")
    
    # Store predictions
    predictions = []
    
    print("Processing frames...")
    
    for idx, row in df.iterrows():
        frame_data = row.to_dict()
        
        # Extract features for this frame
        features = predictor.extract_features_from_frame(frame_data)
        
        # Predict action
        pred_numeric, pred_label, confidence = predictor.predict_with_smoothing(features)
        
        # Store results
        prediction_record = {
            'frame_no': frame_data['frame_no'],
            'timestamp': frame_data['timestamp'],
            'predicted_action': pred_numeric,
            'predicted_label': pred_label,
            'confidence': confidence,
        }
        
        # Add actual action if available
        if 'actions' in frame_data and pd.notna(frame_data['actions']):
            prediction_record['actual_action'] = frame_data['actions']
        
        predictions.append(prediction_record)
        
        # Progress update
        if idx % 100 == 0:
            print(f"Processed {idx}/{len(df)} frames")
    
    # Convert to DataFrame
    results_df = pd.DataFrame(predictions)
    
    # Save results
    results_df.to_csv('video_predictions.csv', index=False)
    print(f"Predictions saved to video_predictions.csv")
    print(f"Total frames processed: {len(results_df)}")
    
    return results_df

def analyze_predictions(results_df):
    """Analyze prediction results"""
    
    print("\n" + "="*50)
    print("PREDICTION ANALYSIS")
    print("="*50)
    
    # Basic statistics
    print(f"Total frames analyzed: {len(results_df)}")
    print(f"Average confidence: {results_df['confidence'].mean():.4f}")
    
    # Confidence distribution
    high_conf = (results_df['confidence'] >= 0.9).sum()
    medium_conf = ((results_df['confidence'] >= 0.7) & (results_df['confidence'] < 0.9)).sum()
    low_conf = (results_df['confidence'] < 0.7).sum()
    
    print(f"\nConfidence Distribution:")
    print(f"  High (>= 0.9): {high_conf} frames ({high_conf/len(results_df)*100:.1f}%)")
    print(f"  Medium (0.7-0.9): {medium_conf} frames ({medium_conf/len(results_df)*100:.1f}%)")
    print(f"  Low (< 0.7): {low_conf} frames ({low_conf/len(results_df)*100:.1f}%)")
    
    # Action distribution
    print(f"\nPredicted Action Distribution:")
    action_counts = results_df['predicted_label'].value_counts()
    for action, count in action_counts.items():
        percentage = count / len(results_df) * 100
        print(f"  {action}: {count} frames ({percentage:.1f}%)")
    
    # Accuracy calculation if ground truth is available
    if 'actual_action' in results_df.columns and not results_df['actual_action'].isna().all():
        correct_predictions = (results_df['predicted_action'] == results_df['actual_action']).sum()
        accuracy = correct_predictions / len(results_df)
        print(f"\nAccuracy compared to ground truth: {accuracy:.4f}")
        
        # Confusion matrix
        from sklearn.metrics import confusion_matrix, classification_report
       # Remove rows with NaN in actual_action before confusion matrix
        valid_results = results_df.dropna(subset=['actual_action'])
        if len(valid_results) > 0:
            cm = confusion_matrix(valid_results['actual_action'], valid_results['predicted_action'])
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
        plt.title('Confusion Matrix - Video Predictions')
        plt.ylabel('Actual Action')
        plt.xlabel('Predicted Action')
        plt.tight_layout()
        plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        if len(valid_results) > 0:
            print("\nDetailed Classification Report:")
            print(classification_report(valid_results['actual_action'], valid_results['predicted_action']))
        else:
            print("\nNo valid ground truth data available for detailed classification report.")
    
    return results_df

def create_visualization(results_df):
    """Create comprehensive visualizations"""
    
    print("\nCreating visualizations...")
    
    # Create subplots
    fig, axes = plt.subplots(2, 2, figsize=(20, 12))
    
    # 1. Action distribution
    action_counts = results_df['predicted_label'].value_counts()
    axes[0, 0].barh(list(action_counts.index), action_counts.values)
    axes[0, 0].set_title('Predicted Action Distribution')
    axes[0, 0].set_xlabel('Number of Frames')
    
    # 2. Confidence distribution
    axes[0, 1].hist(results_df['confidence'], bins=20, alpha=0.7, color='skyblue', edgecolor='black')
    axes[0, 1].set_title('Prediction Confidence Distribution')
    axes[0, 1].set_xlabel('Confidence')
    axes[0, 1].set_ylabel('Frequency')
    axes[0, 1].axvline(x=0.9, color='red', linestyle='--', alpha=0.7, label='High Confidence Threshold')
    axes[0, 1].legend()
    
    # 3. Action timeline (simplified - show top 5 actions)
    top_actions = action_counts.head(5).index
    for action in top_actions:
        action_data = results_df[results_df['predicted_label'] == action]
        axes[1, 0].scatter(action_data['timestamp'], [action] * len(action_data), label=action, alpha=0.6, s=10)
    axes[1, 0].set_xlabel('Time (seconds)')
    axes[1, 0].set_ylabel('Action')
    axes[1, 0].set_title('Action Timeline (Top 5 Actions)')
    axes[1, 0].legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    
    # 4. Confidence over time
    axes[1, 1].scatter(results_df['timestamp'], results_df['confidence'], alpha=0.5, s=10)
    axes[1, 1].set_xlabel('Time (seconds)')
    axes[1, 1].set_ylabel('Confidence')
    axes[1, 1].set_title('Prediction Confidence Over Time')
    axes[1, 1].axhline(y=0.9, color='red', linestyle='--', alpha=0.7, label='High Confidence')
    axes[1, 1].axhline(y=0.7, color='orange', linestyle='--', alpha=0.7, label='Medium Confidence')
    axes[1, 1].legend()
    
    plt.tight_layout()
    plt.savefig('prediction_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("Visualizations saved as 'prediction_analysis.png'")

def main():
    """Main execution function"""
    try:
        # Path to your CSV file
        csv_file_path = './outputs/actions.csv'
        
        if not os.path.exists(csv_file_path):
            print(f"Error: CSV file not found at {csv_file_path}")
            return
        
        # Check if model files exist
        required_files = ['hand_action_xgboost_model.pkl', 'feature_scaler.pkl', 'label_encoder.pkl']
        for file in required_files:
            if not os.path.exists(file):
                print(f"Error: Required file {file} not found. Please run training first.")
                return
        
        print("Starting video evaluation...")
        
        # Process the video data
        results_df = process_video_with_predictions(csv_file_path)
        
        # Analyze results
        analyze_predictions(results_df)
        
        # Create visualizations
        create_visualization(results_df)
        
        print("\n" + "="*50)
        print("EVALUATION COMPLETED SUCCESSFULLY!")
        print("="*50)
        print("\nGenerated Files:")
        print("✅ video_predictions.csv - Detailed frame-by-frame predictions")
        print("✅ prediction_analysis.png - Comprehensive visual analysis")
        if os.path.exists('confusion_matrix.png'):
            print("✅ confusion_matrix.png - Confusion matrix visualization")
        
        print("\nNext Steps:")
        print("1. Review video_predictions.csv for detailed analysis")
        print("2. Check which actions have lower confidence")
        print("3. Verify predictions make sense temporally")
        print("4. Consider collecting more data for low-confidence actions")
        
    except Exception as e:
        print(f"Error during evaluation: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()