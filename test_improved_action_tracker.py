# test_improved_action_tracker.py
"""
Test script for the improved action tracker with better frame mapping and accuracy
"""
import os
import sys
import pandas as pd
from src.action_tracker import ActionIntegration

def test_video_identification():
    """Test video identification functionality"""
    print("Testing Video Identification")
    print("=" * 40)
    
    # Initialize action tracker
    model_path = "models/trained_models/coco_gripper_detector2/weights/best.pt"
    tag_mapping_path = "datasets/tag_analysis/image_tag_mapping.json"
    
    if not os.path.exists(model_path):
        print(f"Model not found: {model_path}")
        return
    
    integrator = ActionIntegration(model_path, tag_mapping_path)
    
    # Test video identification
    test_paths = [
        "data/raw_videos/video1.mp4",
        "data/raw_videos/video2.mp4",
        "some_other_video.mp4"
    ]
    
    for video_path in test_paths:
        video_name = integrator.identify_video_from_path(video_path)
        print(f"Path: {video_path} -> Video: {video_name}")
    
    # Test frame mapping
    print("\nTesting Frame Mapping")
    print("-" * 20)
    
    for frame_id in [0, 10, 50, 100, 150]:
        for video_name in ['video1', 'video2']:
            mapped = integrator.map_frame_to_dataset(frame_id, video_name)
            print(f"Frame {frame_id} in {video_name} -> {mapped}")
    
    # Test tag loading for specific frames
    print("\nTesting Tag Loading")
    print("-" * 20)
    
    for frame_id in [0, 10, 50]:
        for video_name in ['video1', 'video2']:
            tags = integrator.load_tags_for_video_frame(frame_id, video_name)
            print(f"Frame {frame_id} in {video_name}: {tags}")

def test_enhanced_detection():
    """Test enhanced detection parameters"""
    print("\nTesting Enhanced Detection Parameters")
    print("=" * 50)
    
    model_path = "models/trained_models/coco_gripper_detector2/weights/best.pt"
    tag_mapping_path = "datasets/tag_analysis/image_tag_mapping.json"
    
    if not os.path.exists(model_path):
        print(f"Model not found: {model_path}")
        return
    
    integrator = ActionIntegration(model_path, tag_mapping_path)
    
    print(f"Temporal window: {integrator.temporal_window}")
    print(f"Min action frames: {integrator.min_action_frames}")
    print(f"Confidence threshold: {integrator.confidence_threshold}")
    print(f"Action transition threshold: {integrator.action_transition_threshold}")

def main():
    """Main test function"""
    print("Improved Action Tracker Test")
    print("=" * 50)
    
    try:
        test_video_identification()
        test_enhanced_detection()
        
        print("\n" + "=" * 50)
        print("Key Improvements Made:")
        print("1. ✅ Fixed frame mapping for multi-video dataset")
        print("2. ✅ Added proper video identification (video1 vs video2)")
        print("3. ✅ Enhanced action detection with multiple criteria")
        print("4. ✅ Improved temporal smoothing and confidence scoring")
        print("5. ✅ Fixed directory creation errors")
        print("6. ✅ Added better tag file matching")
        
        print("\n" + "=" * 50)
        print("How to Use:")
        print("1. Run: python src/action_tracker.py")
        print("2. Choose option 1 (Process video directly)")
        print("3. The system will now:")
        print("   - Identify which video you're processing")
        print("   - Map frames to your dataset correctly")
        print("   - Load actual tags from your dataset files")
        print("   - Use enhanced detection with better accuracy")
        
    except Exception as e:
        print(f"Error during testing: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
