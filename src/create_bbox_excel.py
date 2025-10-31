# create_bbox_excel.py
import json
import pandas as pd
import os
from pathlib import Path
import yaml

def create_bbox_excel():
    """
    Create Excel file with bounding box coordinates for all frames in the dataset
    """
    print("📊 Creating Excel file with bounding box coordinates...")
    
    # Paths
    current_dir = Path(os.getcwd())
    yolo_dir = current_dir / "datasets" / "yolov8_final_dataset"
    output_dir = current_dir / "outputs"
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Load class names from data.yaml
    try:
        with open(yolo_dir / "data.yaml", 'r') as f:
            data_config = yaml.safe_load(f)
        class_names = data_config['names']
        print(f"✅ Loaded {len(class_names)} classes: {class_names}")
    except Exception as e:
        print(f"❌ Error loading data.yaml: {e}")
        return
    
    # Prepare data for Excel
    excel_data = []
    
    # Process both train and validation splits
    for split_name in ['train', 'val']:
        labels_dir = yolo_dir / "labels" / split_name
        images_dir = yolo_dir / "images" / split_name
        
        if not labels_dir.exists():
            print(f"⚠️  Labels directory not found: {labels_dir}")
            continue
        
        print(f"📂 Processing {split_name} split...")
        
        # Process each label file
        label_files = list(labels_dir.glob("*.txt"))
        print(f"   Found {len(label_files)} label files")
        
        for label_file in label_files:
            if "_tags" in label_file.name:  # Skip tag files
                continue
                
            image_stem = label_file.stem
            image_file = None
            
            # Find the corresponding image file
            for ext in ['.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG']:
                potential_file = images_dir / f"{image_stem}{ext}"
                if potential_file.exists():
                    image_file = potential_file
                    break
            
            if not image_file:
                print(f"⚠️  Image file not found for: {image_stem}")
                continue
            
            # Read bounding boxes from label file
            try:
                with open(label_file, 'r') as f:
                    lines = f.readlines()
            except Exception as e:
                print(f"❌ Error reading label file {label_file}: {e}")
                continue
            
            frame_number = extract_frame_number(image_stem)
            
            for line_num, line in enumerate(lines):
                parts = line.strip().split()
                if len(parts) == 5:  # YOLO format: class_id x_center y_center width height
                    try:
                        class_id = int(parts[0])
                        x_center = float(parts[1])
                        y_center = float(parts[2])
                        width = float(parts[3])
                        height = float(parts[4])
                        
                        # Get label name
                        if class_id < len(class_names):
                            label_name = class_names[class_id]
                        else:
                            label_name = f"unknown_{class_id}"
                        
                        # Calculate bounding box corners
                        x_min = x_center - width / 2
                        y_min = y_center - height / 2
                        x_max = x_center + width / 2
                        y_max = y_center + height / 2
                        
                        # Add to Excel data
                        excel_data.append({
                            'split': split_name,
                            'image_name': image_file.name,
                            'frame_number': frame_number,
                            'object_label': label_name,
                            'class_id': class_id,
                            'x_center': round(x_center, 6),
                            'y_center': round(y_center, 6),
                            'width': round(width, 6),
                            'height': round(height, 6),
                            'x_min': round(x_min, 6),
                            'y_min': round(y_min, 6),
                            'x_max': round(x_max, 6),
                            'y_max': round(y_max, 6),
                            'coordinates_normalized': 'Yes',
                            'image_path': str(image_file)
                        })
                        
                    except Exception as e:
                        print(f"❌ Error processing line {line_num} in {label_file}: {e}")
                        continue
    
    if not excel_data:
        print("❌ No bounding box data found!")
        return
    
    # Create DataFrame
    df = pd.DataFrame(excel_data)
    
    # Sort by split, frame number, and class_id for better organization
    df = df.sort_values(['split', 'frame_number', 'class_id'])
    
    # Save to Excel
    excel_path = output_dir / "bounding_boxes_complete.xlsx"
    
    try:
        with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
            # Main sheet with all data
            df.to_excel(writer, sheet_name='All_Bounding_Boxes', index=False)
            
            # Summary sheet
            create_summary_sheet(df, class_names, writer)
            
            # Sheets per class
            for class_name in class_names:
                class_df = df[df['object_label'] == class_name]
                if not class_df.empty:
                    # Shorten sheet name if too long
                    sheet_name = class_name[:31]  # Excel sheet name limit
                    class_df.to_excel(writer, sheet_name=sheet_name, index=False)
            
            # Frame summary sheet
            create_frame_summary_sheet(df, writer)
        
        print(f"✅ Excel file created: {excel_path}")
        print(f"   - Total bounding boxes: {len(df)}")
        print(f"   - Total frames: {df['frame_number'].nunique()}")
        print(f"   - Training frames: {df[df['split']=='train']['frame_number'].nunique()}")
        print(f"   - Validation frames: {df[df['split']=='val']['frame_number'].nunique()}")
        print(f"   - Object classes: {df['object_label'].unique().tolist()}")
        
    except Exception as e:
        print(f"❌ Error creating Excel file: {e}")
        return
    
    # Also save as CSV for easy access
    csv_path = output_dir / "bounding_boxes_complete.csv"
    df.to_csv(csv_path, index=False)
    print(f"✅ CSV file created: {csv_path}")
    
    return excel_path, csv_path

def extract_frame_number(image_stem: str) -> int:
    """
    Extract frame number from image filename
    Handles formats like: video1_mp4-0143, video2_mp4-0062, etc.
    """
    try:
        # Look for numbers in the filename
        import re
        numbers = re.findall(r'\d+', image_stem)
        if numbers:
            # Take the last number which is usually the frame number
            return int(numbers[-1])
    except:
        pass
    return 0  # Default if cannot extract

def create_summary_sheet(df: pd.DataFrame, class_names: list, writer):
    """Create summary sheet with statistics"""
    summary_data = []
    
    for split_name in ['train', 'val']:
        split_df = df[df['split'] == split_name]
        
        summary_data.append({
            'split': split_name,
            'total_frames': split_df['frame_number'].nunique(),
            'total_objects': len(split_df),
            'objects_per_frame': len(split_df) / split_df['frame_number'].nunique() if len(split_df) > 0 else 0
        })
        
        for class_name in class_names:
            class_df = split_df[split_df['object_label'] == class_name]
            summary_data.append({
                'split': split_name,
                'class': class_name,
                'total_objects': len(class_df),
                'frames_with_object': class_df['frame_number'].nunique(),
                'avg_objects_per_frame': len(class_df) / class_df['frame_number'].nunique() if len(class_df) > 0 else 0
            })
    
    summary_df = pd.DataFrame(summary_data)
    summary_df.to_excel(writer, sheet_name='Summary', index=False)

def create_frame_summary_sheet(df: pd.DataFrame, writer):
    """Create frame-by-frame summary sheet"""
    frame_summary = []
    
    for (split_name, frame_num), frame_df in df.groupby(['split', 'frame_number']):
        frame_data = {
            'split': split_name,
            'frame_number': frame_num,
            'total_objects': len(frame_df),
            'image_name': frame_df['image_name'].iloc[0] if len(frame_df) > 0 else 'unknown'
        }
        
        # Count objects by class
        class_counts = frame_df['object_label'].value_counts()
        for class_name in class_counts.index:
            frame_data[f'count_{class_name}'] = class_counts[class_name]
        
        frame_summary.append(frame_data)
    
    frame_summary_df = pd.DataFrame(frame_summary)
    frame_summary_df.to_excel(writer, sheet_name='Frame_Summary', index=False)

def main():
    print("🎯 Bounding Box Excel Generator")
    print("=" * 50)
    print("This script creates an Excel file with all bounding box coordinates")
    print("from your YOLO-formatted dataset.")
    print("=" * 50)
    
    try:
        excel_path, csv_path = create_bbox_excel()
        
        if excel_path and csv_path:
            print(f"\n🎉 Successfully created bounding box files!")
            print(f"📊 Excel file: {excel_path}")
            print(f"📄 CSV file: {csv_path}")
            print(f"\n📋 Files contain:")
            print(f"   - All bounding box coordinates (normalized)")
            print(f"   - Object labels and class IDs")
            print(f"   - Frame numbers and image paths")
            print(f"   - Separate sheets for each object class")
            print(f"   - Summary statistics")
        else:
            print("\n❌ Failed to create bounding box files")
            
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()