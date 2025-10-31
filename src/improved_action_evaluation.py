"""
improved_action_evaluation.py - Evaluate New Videos with Trained Model
Works with any object type detected by dual-model system
"""

import os
import sys
import pandas as pd
import numpy as np
import joblib
import cv2
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import argparse

# Import feature engineer from training script
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

class ActionEvaluator:
    """
    Evaluates new videos using trained action recognition model.
    """
    
    def __init__(self, model_dir='models/improved'):
        self.model_dir = model_dir
        self.model = None
        self.scaler = None
        self.label_encoder = None
        
        # Action label mapping (customize based on your labels)
        self.label_map = {
            0: "Both arms idle",
            10: "Left arm moving empty",
            11: "Right arm moving empty",
            20: "Left arm grasping",
            21: "Right arm grasping",
            30: "Left arm moving with object",
            31: "Right arm moving with object",
            40: "Left arm releasing",
            41: "Right arm releasing",
            50: "Left passing to right",
            51: "Right receiving from left",
            52: "Right passing to left",
            53: "Left receiving from right"
        }
        
        self.load_models()
    
    def load_models(self):
        """Load trained models"""
        try:
            model_path = os.path.join(self.model_dir, 'action_model.pkl')
            scaler_path = os.path.join(self.model_dir, 'scaler.pkl')
            encoder_path = os.path.join(self.model_dir, 'label_encoder.pkl')
            
            self.model = joblib.load(model_path)
            self.scaler = joblib.load(scaler_path)
            self.label_encoder = joblib.load(encoder_path)
            
            print(f"✅ Models loaded from: {self.model_dir}")
            print(f"   Model type: {type(self.model).__name__}")
            print(f"   Expected features: {self.model.n_features_in_}")
            print(f"   Classes: {self.label_encoder.classes_}")
            
        except Exception as e:
            print(f"❌ Error loading models: {e}")
            print(f"   Make sure you've trained the model first using improved_action_training.py")
            raise
    
    def extract_features_from_detection(self, detection_df):
        """
        Extract features from detection CSV using same method as training.
        """
        print("\n🔧 Extracting features from detections...")
        
        # Import feature engineer
        from improved_action_training import ImprovedActionFeatureEngineer
        
        feature_engineer = ImprovedActionFeatureEngineer(window_size=10)
        features_df = feature_engineer.extract_enhanced_features(detection_df)
        
        print(f"✅ Extracted {features_df.shape[1]} features")
        
        return features_df
    
    def predict_actions(self, features_df):
        """
        Predict actions for each frame.
        """
        print("\n🎯 Predicting actions...")
        
        # Scale features
        features_scaled = self.scaler.transform(features_df)
        
        # Predict
        predictions_encoded = self.model.predict(features_scaled)
        probabilities = self.model.predict_proba(features_scaled)
        
        # Decode predictions
        predictions = self.label_encoder.inverse_transform(predictions_encoded)
        confidences = np.max(probabilities, axis=1)
        
        # Map to readable labels
        prediction_labels = [self.label_map.get(pred, f"Action_{pred}") for pred in predictions]
        
        print(f"✅ Generated {len(predictions)} predictions")
        
        return predictions, prediction_labels, confidences
    
    def process_detection_file(self, detection_csv_path):
        """
        Main processing function: load detections -> extract features -> predict.
        """
        print(f"\n📂 Loading detections from: {detection_csv_path}")
        
        if not os.path.exists(detection_csv_path):
            raise FileNotFoundError(f"Detection file not found: {detection_csv_path}")
        
        detection_df = pd.read_csv(detection_csv_path)
        print(f"✅ Loaded {len(detection_df)} detection records")
        
        # Extract features
        features_df = self.extract_features_from_detection(detection_df)
        
        # Predict actions
        predictions, prediction_labels, confidences = self.predict_actions(features_df)
        
        # Combine with original detections
        results_df = detection_df.copy()
        results_df['predicted_action'] = predictions
        results_df['predicted_label'] = prediction_labels
        results_df['confidence'] = confidences
        
        return results_df
    
    def create_video_overlay(self, results_df, original_video_path, output_dir):
        """
        Create video with action predictions overlaid.
        """
        print("\n🎬 Creating video with action overlays...")
        
        if not os.path.exists(original_video_path):
            print(f"⚠️  Original video not found: {original_video_path}")
            return None
        
        cap = cv2.VideoCapture(original_video_path)
        if not cap.isOpened():
            print(f"❌ Cannot open video: {original_video_path}")
            return None
        
        # Video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        print(f"   Video: {width}x{height}, {fps} FPS, {total_frames} frames")
        
        # Output video
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = os.path.join(output_dir, f'action_recognition_{timestamp}.mp4')
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        frame_count = 0
        processed = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Find prediction for this frame
            frame_pred = results_df[results_df['frame_no'] == frame_count]
            
            if not frame_pred.empty:
                pred = frame_pred.iloc[0]
                action_label = pred['predicted_label']
                confidence = pred['confidence']
                
                # Choose color based on confidence
                if confidence > 0.8:
                    color = (0, 255, 0)  # Green - high confidence
                elif confidence > 0.6:
                    color = (0, 165, 255)  # Orange - medium
                else:
                    color = (0, 0, 255)  # Red - low confidence
                
                # Add text overlays
                font = cv2.FONT_HERSHEY_SIMPLEX
                
                # Frame number
                cv2.putText(frame, f"Frame: {frame_count}", (20, 30),
                           font, 0.7, (255, 255, 255), 2)
                
                # Action label (large, centered)
                text_size = cv2.getTextSize(action_label, font, 1.2, 3)[0]
                text_x = (width - text_size[0]) // 2
                cv2.putText(frame, action_label, (text_x, 70),
                           font, 1.2, color, 3)
                
                # Confidence
                conf_text = f"Confidence: {confidence:.2%}"
                cv2.putText(frame, conf_text, (width - 250, 30),
                           font, 0.7, color, 2)
                
                # Colored border
                cv2.rectangle(frame, (5, 5), (width-5, height-5), color, 8)
                
                processed += 1
            
            out.write(frame)
            frame_count += 1
            
            if frame_count % 100 == 0:
                print(f"   Processed {frame_count}/{total_frames} frames...")
        
        cap.release()
        out.release()
        
        print(f"✅ Video created: {output_path}")
        print(f"   Frames with predictions: {processed}/{frame_count}")
        
        return output_path
    
    def create_visualizations(self, results_df, output_dir):
        """
        Create analysis visualizations.
        """
        print("\n📊 Creating visualizations...")
        os.makedirs(output_dir, exist_ok=True)
        
        fig, axes = plt.subplots(2, 2, figsize=(16, 10))
        fig.suptitle('Action Recognition Analysis', fontsize=16, fontweight='bold')
        
        # 1. Action distribution
        action_counts = results_df['predicted_label'].value_counts()
        axes[0, 0].barh(list(action_counts.index), action_counts.values, color='steelblue')
        axes[0, 0].set_title('Action Distribution')
        axes[0, 0].set_xlabel('Number of Frames')
        for i, v in enumerate(action_counts.values):
            axes[0, 0].text(v, i, f' {v}', va='center')
        
        # 2. Confidence distribution
        axes[0, 1].hist(results_df['confidence'], bins=30, alpha=0.7, 
                       color='lightcoral', edgecolor='black')
        axes[0, 1].set_title('Prediction Confidence Distribution')
        axes[0, 1].set_xlabel('Confidence')
        axes[0, 1].set_ylabel('Frequency')
        axes[0, 1].axvline(x=0.8, color='green', linestyle='--', label='High')
        axes[0, 1].axvline(x=0.6, color='orange', linestyle='--', label='Medium')
        axes[0, 1].legend()
        
        # 3. Action timeline
        top_actions = action_counts.head(5).index
        colors = plt.cm.tab10(np.linspace(0, 1, len(top_actions)))
        
        for i, action in enumerate(top_actions):
            action_data = results_df[results_df['predicted_label'] == action]
            axes[1, 0].scatter(action_data['timestamp'], [i] * len(action_data),
                             color=colors[i], label=action, alpha=0.6, s=10)
        
        axes[1, 0].set_xlabel('Time (seconds)')
        axes[1, 0].set_yticks(range(len(top_actions)))
        axes[1, 0].set_yticklabels(top_actions)
        axes[1, 0].set_title('Action Timeline (Top 5)')
        axes[1, 0].grid(True, alpha=0.3)
        
        # 4. Confidence over time
        axes[1, 1].plot(results_df['timestamp'], results_df['confidence'],
                       alpha=0.6, linewidth=1, color='purple')
        axes[1, 1].fill_between(results_df['timestamp'], results_df['confidence'],
                               alpha=0.3, color='purple')
        axes[1, 1].set_xlabel('Time (seconds)')
        axes[1, 1].set_ylabel('Confidence')
        axes[1, 1].set_title('Prediction Confidence Over Time')
        axes[1, 1].axhline(y=0.8, color='green', linestyle='--', alpha=0.5)
        axes[1, 1].axhline(y=0.6, color='orange', linestyle='--', alpha=0.5)
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        viz_path = os.path.join(output_dir, 'action_analysis.png')
        plt.savefig(viz_path, dpi=300, bbox_inches='tight')
        print(f"✅ Saved: {viz_path}")
        plt.close()
    
    def save_results(self, results_df, output_dir):
        """
        Save detailed results and summary.
        """
        print("\n💾 Saving results...")
        os.makedirs(output_dir, exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Save detailed CSV
        csv_path = os.path.join(output_dir, f'predictions_{timestamp}.csv')
        results_df.to_csv(csv_path, index=False)
        print(f"✅ Saved: {csv_path}")
        
        # Save summary report
        summary_path = os.path.join(output_dir, f'summary_{timestamp}.txt')
        with open(summary_path, 'w') as f:
            f.write("="*60 + "\n")
            f.write("ACTION RECOGNITION - EVALUATION SUMMARY\n")
            f.write("="*60 + "\n\n")
            f.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Total Frames: {len(results_df)}\n")
            f.write(f"Average Confidence: {results_df['confidence'].mean():.2%}\n\n")
            
            f.write("ACTION DISTRIBUTION:\n")
            f.write("-" * 60 + "\n")
            action_counts = results_df['predicted_label'].value_counts()
            for action, count in action_counts.items():
                percentage = count / len(results_df) * 100
                f.write(f"{action:40s}: {count:5d} frames ({percentage:5.1f}%)\n")
            
            f.write("\n" + "="*60 + "\n")
            f.write("CONFIDENCE BREAKDOWN:\n")
            f.write("-" * 60 + "\n")
            high_conf = (results_df['confidence'] > 0.8).sum()
            med_conf = ((results_df['confidence'] > 0.6) & (results_df['confidence'] <= 0.8)).sum()
            low_conf = (results_df['confidence'] <= 0.6).sum()
            
            f.write(f"High Confidence (>80%): {high_conf} frames ({high_conf/len(results_df)*100:.1f}%)\n")
            f.write(f"Medium Confidence (60-80%): {med_conf} frames ({med_conf/len(results_df)*100:.1f}%)\n")
            f.write(f"Low Confidence (<60%): {low_conf} frames ({low_conf/len(results_df)*100:.1f}%)\n")
        
        print(f"✅ Saved: {summary_path}")
        
        return csv_path, summary_path


def main():
    parser = argparse.ArgumentParser(description='Evaluate Action Recognition on New Videos')
    parser.add_argument('detection_csv', type=str,default='output/dual_model_tracking',
                       help='Path to detection CSV file from dual_model_tracker.py')
    parser.add_argument('--model_dir', type=str, default='models/improved',
                       help='Directory containing trained models')
    parser.add_argument('--output_dir', type=str, default='outputs/evaluation',
                       help='Output directory for results')
    parser.add_argument('--video', type=str, default='',
                       help='Path to original video (optional, for overlay creation)')
    
    args = parser.parse_args()
    
    print("="*60)
    print("🚀 ACTION RECOGNITION EVALUATION")
    print("="*60)
    
    try:
        # Initialize evaluator
        evaluator = ActionEvaluator(model_dir=args.model_dir)
        
        # Process detections
        results_df = evaluator.process_detection_file(args.detection_csv)
        
        # Create visualizations
        evaluator.create_visualizations(results_df, args.output_dir)
        
        # Create video overlay if original video provided
        if args.video and os.path.exists(args.video):
            video_path = evaluator.create_video_overlay(results_df, args.video, args.output_dir)
        elif args.video:
            print(f"⚠️  Video not found: {args.video}")
        
        # Save results
        csv_path, summary_path = evaluator.save_results(results_df, args.output_dir)
        
        # Print summary
        print("\n" + "="*60)
        print("✅ EVALUATION COMPLETED SUCCESSFULLY!")
        print("="*60)
        print(f"\n📊 Summary:")
        print(f"   Total frames: {len(results_df)}")
        print(f"   Average confidence: {results_df['confidence'].mean():.2%}")
        print(f"\n📁 Results saved to: {args.output_dir}/")
        print(f"   Predictions CSV: {csv_path}")
        print(f"   Summary report: {summary_path}")
        
        # Show top actions
        print(f"\n🎯 Top 5 Actions:")
        action_counts = results_df['predicted_label'].value_counts().head(5)
        for action, count in action_counts.items():
            percentage = count / len(results_df) * 100
            print(f"   {action}: {count} frames ({percentage:.1f}%)")
        
    except Exception as e:
        print(f"\n❌ Evaluation failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()