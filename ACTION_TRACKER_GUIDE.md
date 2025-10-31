# Complete Guide: How to Use `action_tracker.py`

## Overview
The `action_tracker.py` file is now fully functional and can detect actions using your dataset's action tags. It processes videos and images to identify action segments like "pick", "place", and "idle" based on the tags you extracted from your COCO dataset.

## Prerequisites ✅
- ✅ Trained YOLO model: `models/trained_models/coco_gripper_detector2/weights/best.pt`
- ✅ Tag mapping: `datasets/tag_analysis/image_tag_mapping.json`
- ✅ Tag files: `datasets/yolov8_final_dataset/labels/train/*_tags.txt`
- ✅ Videos: `data/raw_videos/video1.mp4`, `video2.mp4`

## Method 1: Run the Interactive Script

### Step 1: Run the script
```bash
python src\action_tracker.py
```

### Step 2: Choose processing method
You'll see a menu with 3 options:
```
Select processing method:
1. Process video directly with model
2. Integrate with existing tracking data  
3. Process dataset images with tag files
Enter choice (1, 2, or 3):
```

### Step 3: Select your preferred option
- **Option 1**: Process video directly (infers tags from object detections)
- **Option 2**: Use existing tracking data (combines with tracking results)
- **Option 3**: Process dataset images with tag files (uses real action tags - RECOMMENDED)

## Method 2: Use the Example Script (Programmatic)

### Step 1: Run the example script
```bash
python example_action_tracker_usage.py
```

This script demonstrates all three methods automatically and shows you the results.

## Method 3: Use in Your Own Code

### Basic Usage
```python
from src.action_tracker import ActionIntegration

# Initialize the action tracker
model_path = "models/trained_models/coco_gripper_detector2/weights/best.pt"
tag_mapping_path = "datasets/tag_analysis/image_tag_mapping.json"

integrator = ActionIntegration(model_path, tag_mapping_path)

# Method 1: Process dataset images with tags (RECOMMENDED)
images_dir = "datasets/yolov8_final_dataset/images/train"
output_path = "outputs/action_detection"
segments_df = integrator.process_images_with_tags(images_dir, output_path)

# Method 2: Process video
video_path = "data/raw_videos/video1.mp4"
segments_df = integrator.process_video_with_actions(video_path, output_path)

# Method 3: Integrate with tracking data
tracking_csv = "outputs/tracking_data.csv"
segments_df = integrator.integrate_with_tracking(tracking_csv, output_path)
```

## Understanding the Output

### Output Files
The action tracker creates several files in `outputs/action_detection/`:

1. **`action_segments_*.csv`** - Detailed results in CSV format
2. **`action_segments_*.json`** - Results in JSON format
3. **`action_summary_*.txt`** - Summary report

### Output Format
Each action segment contains:
- `action`: The detected action (pick, place, idle)
- `start_frame`: Starting frame number
- `end_frame`: Ending frame number
- `confidence`: Confidence score (0.0 to 1.0)
- `frames`: Number of frames in the segment

### Example Output
```
Detected action segments:
  - PICK: frames 100-150 (confidence: 0.850)
  - IDLE: frames 151-200 (confidence: 0.800)
  - PLACE: frames 201-250 (confidence: 0.900)
```

## Which Method Should You Use?

### 🏆 RECOMMENDED: Method 3 (Process Dataset Images with Tag Files)
- **Why**: Uses the actual action tags from your dataset
- **Accuracy**: Highest accuracy since it uses real annotations
- **Use case**: When you want to analyze your existing dataset

### Method 1 (Process Video Directly)
- **Why**: Good for new videos not in your dataset
- **Accuracy**: Medium accuracy (infers tags from object detections)
- **Use case**: When processing new videos

### Method 2 (Integrate with Tracking Data)
- **Why**: Combines object tracking with action detection
- **Accuracy**: Depends on tracking quality
- **Use case**: When you have existing tracking results

## Troubleshooting

### Common Issues

1. **"Trained model not found"**
   - Solution: Run `python src/train_fixed.py` first to train the model

2. **"Tag mapping not found"**
   - Solution: Run `python src/extract_tags.py` first to extract tags

3. **"No action segments detected"**
   - This is normal if the video doesn't contain clear pick/place actions
   - Check the confidence thresholds in the code

4. **Unicode errors**
   - Fixed in the latest version - no action needed

### Performance Tips

1. **For large videos**: The script processes every 30th frame by default
2. **For better accuracy**: Use Method 3 (dataset images with tags)
3. **For speed**: Use Method 1 (video processing) for quick results

## Advanced Usage

### Customizing Action Detection
You can modify the action detection logic in `action_tracker.py`:

```python
# Modify confidence thresholds
if confidence > 0.7:  # Change from 0.5 to 0.7

# Add new action types
if 'grasp' in tags:
    frame_action = 'grasp'
```

### Processing Multiple Videos
```python
video_paths = [
    "data/raw_videos/video1.mp4",
    "data/raw_videos/video2.mp4"
]

for video_path in video_paths:
    segments_df = integrator.process_video_with_actions(video_path, output_path)
    print(f"Processed {video_path}: {len(segments_df)} segments")
```

## Results Interpretation

### Understanding Confidence Scores
- **0.8-1.0**: High confidence (very likely correct)
- **0.6-0.8**: Medium confidence (probably correct)
- **0.4-0.6**: Low confidence (uncertain)
- **<0.4**: Very low confidence (likely incorrect)

### Action Types Detected
- **pick**: Robot picking up an object
- **place**: Robot placing an object
- **idle**: No significant action (default)

## Next Steps

1. **Analyze Results**: Check the generated CSV/JSON files
2. **Visualize**: Create plots of action sequences over time
3. **Validate**: Compare detected actions with ground truth
4. **Improve**: Adjust thresholds and add new action types as needed

## Example Results from Your Run

Based on your successful run, the action tracker detected:
- **Dataset Images**: Processed 177 images with tag files
- **Tracking Integration**: Detected 1 action segment (IDLE: frames 0-2110)
- **Video Processing**: Successfully processed video1.mp4

The system is working correctly and ready for your robotic annotation project!
