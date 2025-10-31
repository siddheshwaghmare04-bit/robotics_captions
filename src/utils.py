# utils.py
import cv2
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Dict
import json

def visualize_actions(action_df: pd.DataFrame, video_path: str, output_path: str, max_frames: int = 50):
    """
    Create visualization of detected actions
    """
    if action_df.empty:
        print("No actions to visualize")
        return
    
    cap = cv2.VideoCapture(video_path)
    
    # Create sample frames with action annotations
    sample_frames = []
    
    # Get frames with highest confidence actions
    top_actions = action_df.nlargest(5, 'confidence')
    
    for _, action in top_actions.iterrows():
        # Get middle frame of action
        middle_frame = (action['start_frame'] + action['end_frame']) // 2
        cap.set(cv2.CAP_PROP_POS_FRAMES, middle_frame)
        ret, frame = cap.read()
        
        if ret:
            # Add action annotation
            label = f"{action['class_name']} {action['action']} ({action['confidence']:.2f})"
            cv2.putText(frame, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            # Draw bounding box if available
            if 'bbox' in action and action['bbox']:
                bbox = eval(action['bbox']) if isinstance(action['bbox'], str) else action['bbox']
                x1, y1, x2, y2 = map(int, bbox)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            sample_frames.append(frame)
    
    cap.release()
    
    # Save sample frames
    for i, frame in enumerate(sample_frames):
        cv2.imwrite(f"{output_path}/action_sample_{i}.jpg", frame)
    
    print(f"Saved {len(sample_frames)} action visualization frames")

def generate_action_report(action_df: pd.DataFrame, output_path: str):
    """
    Generate comprehensive action analysis report
    """
    if action_df.empty:
        report = {"total_actions": 0, "message": "No actions detected"}
    else:
        report = {
            "total_actions": len(action_df),
            "actions_by_type": action_df['action'].value_counts().to_dict(),
            "average_confidence": action_df['confidence'].mean(),
            "average_duration_frames": action_df['duration_frames'].mean(),
            "actions_by_object": action_df.groupby('class_name')['action'].value_counts().to_dict()
        }
    
    # Save report as JSON
    with open(f"{output_path}/action_report.json", 'w') as f:
        json.dump(report, f, indent=2)
    
    # Create visualization
    plt.figure(figsize=(12, 8))
    
    plt.subplot(2, 2, 1)
    action_df['action'].value_counts().plot(kind='bar')
    plt.title('Actions by Type')
    plt.xticks(rotation=45)
    
    plt.subplot(2, 2, 2)
    action_df['confidence'].hist(bins=20)
    plt.title('Action Confidence Distribution')
    
    plt.subplot(2, 2, 3)
    action_df['duration_frames'].hist(bins=20)
    plt.title('Action Duration (frames)')
    
    plt.subplot(2, 2, 4)
    action_df.groupby('class_name').size().plot(kind='pie', autopct='%1.1f%%')
    plt.title('Actions by Object Type')
    
    plt.tight_layout()
    plt.savefig(f"{output_path}/action_analysis.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    return report

def validate_actions(action_df: pd.DataFrame) -> Dict:
    """
    Validate detected actions for consistency and quality
    """
    validation = {
        "total_actions": len(action_df),
        "high_confidence_actions": len(action_df[action_df['confidence'] > 0.7]),
        "medium_confidence_actions": len(action_df[(action_df['confidence'] > 0.5) & (action_df['confidence'] <= 0.7)]),
        "low_confidence_actions": len(action_df[action_df['confidence'] <= 0.5]),
        "avg_duration": action_df['duration_frames'].mean() if not action_df.empty else 0,
        "issues": []
    }
    
    # Check for very short actions
    short_actions = action_df[action_df['duration_frames'] < 5]
    if len(short_actions) > 0:
        validation["issues"].append(f"Found {len(short_actions)} very short actions (<5 frames)")
    
    # Check for low confidence actions
    low_conf_actions = action_df[action_df['confidence'] < 0.4]
    if len(low_conf_actions) > 0:
        validation["issues"].append(f"Found {len(low_conf_actions)} low confidence actions (<0.4)")
    
    return validation