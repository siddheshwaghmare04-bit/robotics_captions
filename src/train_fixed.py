# # train_coco_fixed.py
# import json
# import yaml
# import shutil
# import os
# from pathlib import Path
# from ultralytics import YOLO

# def check_and_fix_validation_images():
#     """Check and fix validation image paths"""
    
#     current_dir = Path(os.getcwd())
#     coco_base = current_dir / "datasets" / "action_dataset_pen"  # UPDATED PATH
#     val_json = coco_base / "valid" / "_annotations.coco.json"
    
#     print("🔍 Checking validation images...")
    
#     with open(val_json, 'r') as f:
#         val_data = json.load(f)
    
#     # Check which images actually exist
#     existing_images = []
#     missing_images = []
    
#     for image_info in val_data['images']:
#         image_path = coco_base / "valid" / image_info['file_name']
#         if image_path.exists():
#             existing_images.append(image_info)
#         else:
#             missing_images.append(image_info['file_name'])
    
#     print(f"✅ Existing validation images: {len(existing_images)}")
#     print(f"❌ Missing validation images: {len(missing_images)}")
    
#     if len(missing_images) > 0:
#         print("💡 Missing validation images:")
#         for img in missing_images[:5]:  # Show first 5
#             print(f"   - {img}")
#         if len(missing_images) > 5:
#             print(f"   ... and {len(missing_images) - 5} more")
    
#     return len(existing_images) > 0  # Return True if we have some validation images

# def extract_tags_from_coco(coco_json_path):
#     """Extract tags from COCO JSON file"""
#     tags_data = {}
    
#     with open(coco_json_path, 'r') as f:
#         coco_data = json.load(f)
    
#     for image_info in coco_data['images']:
#         if 'extra' in image_info and 'user_tags' in image_info['extra']:
#             tags_data[image_info['id']] = {
#                 'tags': image_info['extra']['user_tags'],
#                 'file_name': image_info['file_name']
#             }
    
#     return tags_data

# def convert_coco_to_yolov8():
#     """Convert COCO format to YOLOv8 format"""
    
#     print("Converting COCO to YOLOv8 format...")
    
#     # Source directories - UPDATED PATHS
#     current_dir = Path(os.getcwd())
#     coco_base = current_dir / "datasets" / "action_dataset_pen"
#     train_json = coco_base / "train" / "_annotations.coco.json"
#     val_json = coco_base / "valid" / "_annotations.coco.json"
    
#     # Extract tags from both train and validation sets
#     print("Extracting tags from COCO files...")
#     train_tags = extract_tags_from_coco(train_json)
    
#     # Check if we have validation images
#     has_validation = check_and_fix_validation_images()
    
#     if not has_validation:
#         print("No validation images found! Using training data for validation.")
#         # Use training data for both train and val
#         val_json = train_json
#         val_tags = train_tags
#     else:
#         val_tags = extract_tags_from_coco(val_json)
    
#     print(f"Found tags for {len(train_tags)} training images and {len(val_tags)} validation images")
    
#     # Destination directory - UPDATED PATH
#     yolo_dir = current_dir / "datasets" / "yolov8_final_dataset"
    
#     # Clean existing directory
#     if yolo_dir.exists():
#         print(f"🧹 Removing existing directory: {yolo_dir}")
#         shutil.rmtree(yolo_dir)
    
#     # Create directory structure
#     (yolo_dir / "images" / "train").mkdir(parents=True, exist_ok=True)
#     (yolo_dir / "images" / "val").mkdir(parents=True, exist_ok=True)
#     (yolo_dir / "labels" / "train").mkdir(parents=True, exist_ok=True)
#     (yolo_dir / "labels" / "val").mkdir(parents=True, exist_ok=True)
    
#     print("Created YOLO directory structure")
    
#     def process_split(coco_json_path, split_name, tags_data, is_validation=False):
#         """Process train or validation split"""
#         print(f"Processing {split_name} data...")
        
#         with open(coco_json_path, 'r') as f:
#             coco_data = json.load(f)
        
#         # Create mappings
#         image_id_to_info = {img['id']: img for img in coco_data['images']}
#         category_id_to_name = {cat['id']: cat['name'] for cat in coco_data['categories']}
#         category_name_to_id = {cat['name']: i for i, cat in enumerate(coco_data['categories'])}
        
#         print(f"   Found {len(coco_data['images'])} images and {len(coco_data['annotations'])} annotations")
        
#         # Group annotations by image
#         image_annotations = {}
#         for ann in coco_data['annotations']:
#             img_id = ann['image_id']
#             if img_id not in image_annotations:
#                 image_annotations[img_id] = []
#             image_annotations[img_id].append(ann)
        
#         processed_count = 0
#         # Process each image
#         for img_id, annotations in image_annotations.items():
#             image_info = image_id_to_info[img_id]
            
#             # Determine source folder
#             if is_validation and split_name == "val":
#                 source_folder = "valid"
#             else:
#                 source_folder = "train"
            
#             # Copy image
#             src_image = coco_base / source_folder / image_info['file_name']
#             if not src_image.exists():
#                 # Try the other folder
#                 alt_src_image = coco_base / "train" / image_info['file_name']
#                 if alt_src_image.exists():
#                     src_image = alt_src_image
#                     print(f"   🔄 Found image in train folder: {image_info['file_name']}")
#                 else:
#                     print(f"   ⚠  Image not found, skipping: {image_info['file_name']}")
#                     continue
                
#             dst_image = yolo_dir / "images" / split_name / image_info['file_name']
#             shutil.copy2(src_image, dst_image)
            
#             # Create YOLO format label file
#             label_file = yolo_dir / "labels" / split_name / f"{Path(image_info['file_name']).stem}.txt"
            
#             with open(label_file, 'w') as f:
#                 for ann in annotations:
#                     bbox = ann['bbox']
#                     img_width = image_info['width']
#                     img_height = image_info['height']
                    
#                     # Convert to YOLO format
#                     x_center = (bbox[0] + bbox[2] / 2) / img_width
#                     y_center = (bbox[1] + bbox[3] / 2) / img_height
#                     width = bbox[2] / img_width
#                     height = bbox[3] / img_height
                    
#                     # Get class ID
#                     class_name = category_id_to_name[ann['category_id']]
#                     class_id = category_name_to_id[class_name]
                    
#                     # Write to label file
#                     if (0 <= x_center <= 1 and 0 <= y_center <= 1 and 
#                         0 < width <= 1 and 0 < height <= 1):
#                         f.write(f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n")
            
#             # Save tags for this image
#             if img_id in tags_data:
#                 tags_file = yolo_dir / "labels" / split_name / f"{Path(image_info['file_name']).stem}_tags.txt"
#                 with open(tags_file, 'w') as f:
#                     for tag in tags_data[img_id]['tags']:
#                         f.write(f"{tag}\n")
            
#             processed_count += 1
        
#         print(f"   Processed {processed_count} images for {split_name}")
#         return processed_count, category_name_to_id
    
#     # Process training split
#     train_count, category_map = process_split(train_json, "train", train_tags)
    
#     # Process validation split
#     if has_validation:
#         val_count, _ = process_split(val_json, "val", val_tags, is_validation=True)
#         val_path = 'images/val'
#     else:
#         # If no validation, use 20% of training data
#         val_count = int(train_count * 0.2)
#         val_path = 'images/train'
#         print(f"   Using {val_count} training images for validation")
    
#     # Create data.yaml
#     categories = list(category_map.keys())
#     yaml_content = {
#         'path': str(yolo_dir.absolute()),
#         'train': 'images/train',
#         'val': val_path,
#         'nc': len(categories),
#         'names': categories
#     }
    
#     with open(yolo_dir / "data.yaml", 'w') as f:
#         yaml.dump(yaml_content, f, default_flow_style=False, sort_keys=False)
    
#     # Create tag summary
#     all_tags = set()
#     for tags_data in [train_tags, val_tags]:
#         for img_id, tag_info in tags_data.items():
#             all_tags.update(tag_info['tags'])
    
#     # Save tag summary
#     tag_summary = {
#         'all_tags': list(all_tags),
#         'tag_counts': {},
#         'action_tags': [],
#         'arm_state_tags': []
#     }
    
#     # Count tag occurrences
#     for tag in all_tags:
#         count = 0
#         for tags_data in [train_tags, val_tags]:
#             for img_id, tag_info in tags_data.items():
#                 if tag in tag_info['tags']:
#                     count += 1
#         tag_summary['tag_counts'][tag] = count
        
#         # Categorize tags
#         if tag in ['pick', 'place']:
#             tag_summary['action_tags'].append(tag)
#         elif any(arm in tag.lower() for arm in ['arm', 'left', 'right']):
#             tag_summary['arm_state_tags'].append(tag)
    
#     with open(yolo_dir / "tag_summary.json", 'w') as f:
#         json.dump(tag_summary, f, indent=2)
    
#     print(f"Conversion complete!")
#     print(f"Training images: {train_count}")
#     print(f"Validation images: {val_count}")
#     print(f"Classes: {categories}")
#     print(f"Tags found: {list(all_tags)}")
#     print(f"Action tags: {tag_summary['action_tags']}")
#     print(f"Arm state tags: {tag_summary['arm_state_tags']}")
#     print(f"YOLO dataset at: {yolo_dir}")
#     print(f"Tag summary saved to: {yolo_dir / 'tag_summary.json'}")
    
#     return yolo_dir / "data.yaml"

# def train_yolov8(yaml_path):
#     """Train YOLOv8 on the converted dataset"""
    
#     if yaml_path is None or not yaml_path.exists():
#         print("❌ YAML file not found, cannot train")
#         return None, None
    
#     print("🚀 Starting YOLOv8 training...")
    
#     try:
#         # Load pre-trained model
#         model = YOLO('yolov8n.pt')
        
#         # Train the model
#         results = model.train(
#             data=str(yaml_path),
#             epochs=30,
#             imgsz=320,
#             batch=8,
#             patience=10,
#             save=True,
#             project='models/trained_models',
#             name='coco_gripper_detector',
#             workers=1,  # Reduced workers for stability
#             amp=False,
#             lr0=0.01,
#             verbose=True
#         )
        
#         print("✅ Training completed!")
        
#         # Validate
#         print("📊 Validating model...")
#         metrics = model.val()
#         print(f"   - mAP50: {metrics.box.map50:.3f}")
#         print(f"   - mAP50-95: {metrics.box.map:.3f}")
        
#         return model, results
        
#     except Exception as e:
#         print(f"❌ Training failed: {e}")
#         return None, None

# def main():
#     print("🎯 COCO to YOLOv8 Conversion & Training")
#     print("=" * 50)
    
#     try:
#         # Step 1: Convert COCO to YOLOv8 format
#         yaml_path = convert_coco_to_yolov8()
        
#         if yaml_path and yaml_path.exists():
#             # Step 2: Train YOLOv8
#             model, results = train_yolov8(yaml_path)
            
#             if model is not None:
#                 print(f"\n💾 Model saved at: models/trained_models/coco_gripper_detector/weights/best.pt")
#                 print("🎉 All done! You can now use this model with your existing tracking code.")
#             else:
#                 print("\n❌ Training failed.")
#         else:
#             print("\n❌ Conversion failed.")
            
#     except Exception as e:
#         print(f"❌ Error: {e}")

# if __name__ == "__main__":  # FIXED: Changed _name_ to __name__
#     main()

# train_coco_fixed.py
import json
import yaml
import shutil
import os
from pathlib import Path
from ultralytics import YOLO

def check_and_fix_validation_images():
    """Check and fix validation image paths"""
    
    current_dir = Path(os.getcwd())
    coco_base = current_dir / "datasets" / "action_dataset_pen"  # UPDATED PATH
    val_json = coco_base / "valid" / "_annotations.coco.json"
    
    print("🔍 Checking validation images...")
    
    with open(val_json, 'r') as f:
        val_data = json.load(f)
    
    # Check which images actually exist
    existing_images = []
    missing_images = []
    
    for image_info in val_data['images']:
        image_path = coco_base / "valid" / image_info['file_name']
        if image_path.exists():
            existing_images.append(image_info)
        else:
            missing_images.append(image_info['file_name'])
    
    print(f"✅ Existing validation images: {len(existing_images)}")
    print(f"❌ Missing validation images: {len(missing_images)}")
    
    if len(missing_images) > 0:
        print("💡 Missing validation images:")
        for img in missing_images[:5]:  # Show first 5
            print(f"   - {img}")
        if len(missing_images) > 5:
            print(f"   ... and {len(missing_images) - 5} more")
    
    return len(existing_images) > 0  # Return True if we have some validation images

def extract_tags_from_coco(coco_json_path):
    """Extract tags from COCO JSON file"""
    tags_data = {}
    
    with open(coco_json_path, 'r') as f:
        coco_data = json.load(f)
    
    for image_info in coco_data['images']:
        if 'extra' in image_info and 'user_tags' in image_info['extra']:
            tags_data[image_info['id']] = {
                'tags': image_info['extra']['user_tags'],
                'file_name': image_info['file_name']
            }
    
    return tags_data

def get_bounding_boxes_with_labels(yolo_dir, split_name="val"):
    """
    Extract bounding box coordinates with label names from YOLO format labels
    
    Args:
        yolo_dir (Path): Path to YOLO dataset directory
        split_name (str): Which split to process ('train' or 'val')
    
    Returns:
        dict: Dictionary with image names as keys and list of bounding boxes with labels as values
    """
    labels_dir = yolo_dir / "labels" / split_name
    images_dir = yolo_dir / "images" / split_name
    
    # Load class names from data.yaml
    with open(yolo_dir / "data.yaml", 'r') as f:
        data_config = yaml.safe_load(f)
    class_names = data_config['names']
    
    bounding_boxes_data = {}
    
    # Process each label file
    for label_file in labels_dir.glob("*.txt"):
        if "_tags" in label_file.name:  # Skip tag files
            continue
            
        image_stem = label_file.stem
        image_file = images_dir / f"{image_stem}.jpg"  # Assuming jpg format
        
        # Try different image extensions if jpg doesn't exist
        if not image_file.exists():
            for ext in ['.png', '.jpeg', '.JPG', '.PNG']:
                image_file = images_dir / f"{image_stem}{ext}"
                if image_file.exists():
                    break
        
        if not image_file.exists():
            print(f"⚠️  Image file not found for: {image_stem}")
            continue
        
        bounding_boxes = []
        
        with open(label_file, 'r') as f:
            lines = f.readlines()
        
        for line in lines:
            parts = line.strip().split()
            if len(parts) == 5:  # YOLO format: class_id x_center y_center width height
                class_id = int(parts[0])
                x_center = float(parts[1])
                y_center = float(parts[2])
                width = float(parts[3])
                height = float(parts[4])
                
                label_name = class_names[class_id]
                
                # Convert from normalized coordinates to pixel coordinates if needed
                # For now, we'll return normalized coordinates with label names
                bbox_info = {
                    'label': label_name,
                    'class_id': class_id,
                    'x_center': x_center,
                    'y_center': y_center,
                    'width': width,
                    'height': height,
                    'coordinates_normalized': True
                }
                
                bounding_boxes.append(bbox_info)
        
        bounding_boxes_data[image_file.name] = {
            'image_path': str(image_file),
            'bounding_boxes': bounding_boxes
        }
    
    return bounding_boxes_data

def convert_coco_to_yolov8():
    """Convert COCO format to YOLOv8 format"""
    
    print("Converting COCO to YOLOv8 format...")
    
    # Source directories - UPDATED PATHS
    current_dir = Path(os.getcwd())
    coco_base = current_dir / "datasets" / "action_dataset_pen"
    train_json = coco_base / "train" / "_annotations.coco.json"
    val_json = coco_base / "valid" / "_annotations.coco.json"
    
    # Extract tags from both train and validation sets
    print("Extracting tags from COCO files...")
    train_tags = extract_tags_from_coco(train_json)
    
    # Check if we have validation images
    has_validation = check_and_fix_validation_images()
    
    if not has_validation:
        print("No validation images found! Using training data for validation.")
        # Use training data for both train and val
        val_json = train_json
        val_tags = train_tags
    else:
        val_tags = extract_tags_from_coco(val_json)
    
    print(f"Found tags for {len(train_tags)} training images and {len(val_tags)} validation images")
    
    # Destination directory - UPDATED PATH
    yolo_dir = current_dir / "datasets" / "yolov8_final_dataset"
    
    # Clean existing directory
    if yolo_dir.exists():
        print(f"🧹 Removing existing directory: {yolo_dir}")
        shutil.rmtree(yolo_dir)
    
    # Create directory structure
    (yolo_dir / "images" / "train").mkdir(parents=True, exist_ok=True)
    (yolo_dir / "images" / "val").mkdir(parents=True, exist_ok=True)
    (yolo_dir / "labels" / "train").mkdir(parents=True, exist_ok=True)
    (yolo_dir / "labels" / "val").mkdir(parents=True, exist_ok=True)
    
    print("Created YOLO directory structure")
    
    def process_split(coco_json_path, split_name, tags_data, is_validation=False):
        """Process train or validation split"""
        print(f"Processing {split_name} data...")
        
        with open(coco_json_path, 'r') as f:
            coco_data = json.load(f)
        
        # Create mappings
        image_id_to_info = {img['id']: img for img in coco_data['images']}
        category_id_to_name = {cat['id']: cat['name'] for cat in coco_data['categories']}
        category_name_to_id = {cat['name']: i for i, cat in enumerate(coco_data['categories'])}
        
        print(f"   Found {len(coco_data['images'])} images and {len(coco_data['annotations'])} annotations")
        
        # Group annotations by image
        image_annotations = {}
        for ann in coco_data['annotations']:
            img_id = ann['image_id']
            if img_id not in image_annotations:
                image_annotations[img_id] = []
            image_annotations[img_id].append(ann)
        
        processed_count = 0
        # Process each image
        for img_id, annotations in image_annotations.items():
            image_info = image_id_to_info[img_id]
            
            # Determine source folder
            if is_validation and split_name == "val":
                source_folder = "valid"
            else:
                source_folder = "train"
            
            # Copy image
            src_image = coco_base / source_folder / image_info['file_name']
            if not src_image.exists():
                # Try the other folder
                alt_src_image = coco_base / "train" / image_info['file_name']
                if alt_src_image.exists():
                    src_image = alt_src_image
                    print(f"   🔄 Found image in train folder: {image_info['file_name']}")
                else:
                    print(f"   ⚠  Image not found, skipping: {image_info['file_name']}")
                    continue
                
            dst_image = yolo_dir / "images" / split_name / image_info['file_name']
            shutil.copy2(src_image, dst_image)
            
            # Create YOLO format label file
            label_file = yolo_dir / "labels" / split_name / f"{Path(image_info['file_name']).stem}.txt"
            
            with open(label_file, 'w') as f:
                for ann in annotations:
                    bbox = ann['bbox']
                    img_width = image_info['width']
                    img_height = image_info['height']
                    
                    # Convert to YOLO format
                    x_center = (bbox[0] + bbox[2] / 2) / img_width
                    y_center = (bbox[1] + bbox[3] / 2) / img_height
                    width = bbox[2] / img_width
                    height = bbox[3] / img_height
                    
                    # Get class ID
                    class_name = category_id_to_name[ann['category_id']]
                    class_id = category_name_to_id[class_name]
                    
                    # Write to label file
                    if (0 <= x_center <= 1 and 0 <= y_center <= 1 and 
                        0 < width <= 1 and 0 < height <= 1):
                        f.write(f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n")
            
            # Save tags for this image
            if img_id in tags_data:
                tags_file = yolo_dir / "labels" / split_name / f"{Path(image_info['file_name']).stem}_tags.txt"
                with open(tags_file, 'w') as f:
                    for tag in tags_data[img_id]['tags']:
                        f.write(f"{tag}\n")
            
            processed_count += 1
        
        print(f"   Processed {processed_count} images for {split_name}")
        return processed_count, category_name_to_id
    
    # Process training split
    train_count, category_map = process_split(train_json, "train", train_tags)
    
    # Process validation split
    if has_validation:
        val_count, _ = process_split(val_json, "val", val_tags, is_validation=True)
        val_path = 'images/val'
    else:
        # If no validation, use 20% of training data
        val_count = int(train_count * 0.2)
        val_path = 'images/train'
        print(f"   Using {val_count} training images for validation")
    
    # Create data.yaml
    categories = list(category_map.keys())
    yaml_content = {
        'path': str(yolo_dir.absolute()),
        'train': 'images/train',
        'val': val_path,
        'nc': len(categories),
        'names': categories
    }
    
    with open(yolo_dir / "data.yaml", 'w') as f:
        yaml.dump(yaml_content, f, default_flow_style=False, sort_keys=False)
    
    # Create tag summary
    all_tags = set()
    for tags_data in [train_tags, val_tags]:
        for img_id, tag_info in tags_data.items():
            all_tags.update(tag_info['tags'])
    
    # Save tag summary
    tag_summary = {
        'all_tags': list(all_tags),
        'tag_counts': {},
        'action_tags': [],
        'arm_state_tags': []
    }
    
    # Count tag occurrences
    for tag in all_tags:
        count = 0
        for tags_data in [train_tags, val_tags]:
            for img_id, tag_info in tags_data.items():
                if tag in tag_info['tags']:
                    count += 1
        tag_summary['tag_counts'][tag] = count
        
        # Categorize tags
        if tag in ['pick', 'place']:
            tag_summary['action_tags'].append(tag)
        elif any(arm in tag.lower() for arm in ['arm', 'left', 'right']):
            tag_summary['arm_state_tags'].append(tag)
    
    with open(yolo_dir / "tag_summary.json", 'w') as f:
        json.dump(tag_summary, f, indent=2)
    
    # NEW: Extract and return bounding boxes with labels
    print("\n📦 Extracting bounding boxes with labels...")
    train_bbox_data = get_bounding_boxes_with_labels(yolo_dir, "train")
    val_bbox_data = get_bounding_boxes_with_labels(yolo_dir, "val")
    
    # Save bounding box data to JSON files
    with open(yolo_dir / "train_bounding_boxes.json", 'w') as f:
        json.dump(train_bbox_data, f, indent=2)
    
    with open(yolo_dir / "val_bounding_boxes.json", 'w') as f:
        json.dump(val_bbox_data, f, indent=2)
    
    print(f"Conversion complete!")
    print(f"Training images: {train_count}")
    print(f"Validation images: {val_count}")
    print(f"Classes: {categories}")
    print(f"Tags found: {list(all_tags)}")
    print(f"Action tags: {tag_summary['action_tags']}")
    print(f"Arm state tags: {tag_summary['arm_state_tags']}")
    print(f"YOLO dataset at: {yolo_dir}")
    print(f"Tag summary saved to: {yolo_dir / 'tag_summary.json'}")
    print(f"Train bounding boxes saved to: {yolo_dir / 'train_bounding_boxes.json'}")
    print(f"Validation bounding boxes saved to: {yolo_dir / 'val_bounding_boxes.json'}")
    
    return yolo_dir / "data.yaml", train_bbox_data, val_bbox_data

def train_yolov8(yaml_path):
    """Train YOLOv8 on the converted dataset"""
    
    if yaml_path is None or not yaml_path.exists():
        print("❌ YAML file not found, cannot train")
        return None, None
    
    print("🚀 Starting YOLOv8 training...")
    
    try:
        # Load pre-trained model
        model = YOLO('yolov8n.pt')
        
        # Train the model
        results = model.train(
            data=str(yaml_path),
            epochs=30,
            imgsz=320,
            batch=8,
            patience=10,
            save=True,
            project='models/trained_models',
            name='coco_gripper_detector',
            workers=1,  # Reduced workers for stability
            amp=False,
            lr0=0.01,
            verbose=True
        )
        
        print("✅ Training completed!")
        
        # Validate
        print("📊 Validating model...")
        metrics = model.val()
        print(f"   - mAP50: {metrics.box.map50:.3f}")
        print(f"   - mAP50-95: {metrics.box.map:.3f}")
        
        return model, results
        
    except Exception as e:
        print(f"❌ Training failed: {e}")
        return None, None

def main():
    print("🎯 COCO to YOLOv8 Conversion & Training")
    print("=" * 50)
    
    try:
        # Step 1: Convert COCO to YOLOv8 format
        yaml_path, train_bbox_data, val_bbox_data = convert_coco_to_yolov8()
        
        # NEW: Print sample bounding box data
        print("\n📊 Sample bounding box data (first 3 validation images):")
        val_images = list(val_bbox_data.keys())[:3]
        for img_name in val_images:
            print(f"  Image: {img_name}")
            for bbox in val_bbox_data[img_name]['bounding_boxes'][:2]:  # First 2 bboxes per image
                print(f"    - Label: {bbox['label']}, Class ID: {bbox['class_id']}")
                print(f"      Coordinates: x_center={bbox['x_center']:.4f}, y_center={bbox['y_center']:.4f}, "
                      f"width={bbox['width']:.4f}, height={bbox['height']:.4f}")
        
        if yaml_path and yaml_path.exists():
            # Step 2: Train YOLOv8
            model, results = train_yolov8(yaml_path)
            
            if model is not None:
                print(f"\n💾 Model saved at: models/trained_models/coco_gripper_detector/weights/best.pt")
                print("🎉 All done! You can now use this model with your existing tracking code.")
            else:
                print("\n❌ Training failed.")
        else:
            print("\n❌ Conversion failed.")
            
    except Exception as e:
        print(f"❌ Error: {e}")

if __name__ == "__main__":  # FIXED: Changed _name_ to __name__
    main()