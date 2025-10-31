import os
import pandas as pd
import sys
import cv2
from datetime import datetime

def create_video_with_overlays(results_df, original_video_path, output_dir):
    """Create video with action labels overlay"""
    print("🎥 Creating video with action overlays...")
    
    # Check if original video exists
    if not os.path.exists(original_video_path):
        print(f"❌ Original video not found: {original_video_path}")
        return None
    
    # Open original video
    cap = cv2.VideoCapture(original_video_path)
    if not cap.isOpened():
        print(f"❌ Cannot open video: {original_video_path}")
        return None
    
    # Get video properties
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"📹 Video info: {width}x{height}, {fps} FPS, {total_frames} frames")
    
    # Create output video path
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_video_path = os.path.join(output_dir, f'action_recognition_{timestamp}.mp4')
    
    # Define codec and create VideoWriter
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))
    
    # Font and text properties
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 1.2
    font_thickness = 3
    text_color = (0, 255, 0)  # Green
    confidence_color = (255, 255, 0)  # Cyan
    
    frame_count = 0
    processed_frames = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Find prediction for this frame
        frame_prediction = results_df[results_df['frame_no'] == frame_count]
        
        if not frame_prediction.empty:
            pred_row = frame_prediction.iloc[0]
            action_label = pred_row['predicted_label']
            confidence = pred_row['confidence']
            
            # Prepare overlay text
            action_text = f"Action: {action_label}"
            confidence_text = f"Confidence: {confidence:.2f}"
            frame_text = f"Frame: {frame_count}"
            
            # Add text overlay to frame
            y_offset = 40
            line_height = 40
            
            # Frame number (top left)
            cv2.putText(frame, frame_text, (20, y_offset), font, 
                       font_scale * 0.8, text_color, font_thickness - 1)
            
            # Action label (top center)
            text_size = cv2.getTextSize(action_text, font, font_scale, font_thickness)[0]
            text_x = (width - text_size[0]) // 2
            cv2.putText(frame, action_text, (text_x, y_offset + line_height), font, 
                       font_scale, text_color, font_thickness)
            
            # Confidence (top right)
            confidence_size = cv2.getTextSize(confidence_text, font, font_scale * 0.8, font_thickness - 1)[0]
            cv2.putText(frame, confidence_text, (width - confidence_size[0] - 20, y_offset), font, 
                       font_scale * 0.8, confidence_color, font_thickness - 1)
            
            # Add colored border based on confidence
            border_color = (0, 255, 0) if confidence > 0.8 else (0, 165, 255) if confidence > 0.6 else (0, 0, 255)
            border_thickness = 8
            cv2.rectangle(frame, (0, 0), (width, height), border_color, border_thickness)
            
            processed_frames += 1
        
        # Write frame to output video
        out.write(frame)
        frame_count += 1
        
        if frame_count % 100 == 0:
            print(f"🎞️ Processed {frame_count}/{total_frames} frames")
    
    # Release everything
    cap.release()
    out.release()
    
    print(f"✅ Video created: {output_video_path}")
    print(f"📊 Frames with predictions: {processed_frames}/{frame_count}")
    
    return output_video_path

def main():
    # Set your paths here
    PREDICTIONS_CSV = './outputs/evaluation/predictions_20251029_160028.csv'  # Your latest predictions file
    ORIGINAL_VIDEO = './inputs/new_videos/fruits.mp4'
    OUTPUT_DIR = './outputs/video_overlays/'
    
    # Create output directory
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Load your latest predictions
    results_df = pd.read_csv(PREDICTIONS_CSV)
    print(f"📊 Loaded {len(results_df)} predictions from {PREDICTIONS_CSV}")
    
    # Create video with overlays
    if os.path.exists(ORIGINAL_VIDEO):
        print(f"🎥 Creating video overlay with: {ORIGINAL_VIDEO}")
        video_output = create_video_with_overlays(results_df, ORIGINAL_VIDEO, OUTPUT_DIR)
        if video_output:
            print(f"✅ Video created: {video_output}")
    else:
        print(f"❌ Video not found: {ORIGINAL_VIDEO}")
        print("Please check the video path")

if __name__ == "__main__":
    main()