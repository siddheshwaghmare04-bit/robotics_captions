import xml.etree.ElementTree as ET
import os
import glob

def convert_cvat_to_yolo(xml_file, output_dir, class_mapping):
    tree = ET.parse(xml_file)
    root = tree.getroot()
    
    # Get image dimensions
    size = root.find('size')
    width = int(size.find('width').text)
    height = int(size.find('height').text)
    
    # Process each object in the XML
    for obj in root.findall('object'):
        # Get class name and check if it's in our mapping
        class_name = obj.find('name').text
        if class_name not in class_mapping:
            continue
            
        class_id = class_mapping[class_name]
        
        # Get bounding box coordinates
        bndbox = obj.find('bndbox')
        xmin = float(bndbox.find('xmin').text)
        ymin = float(bndbox.find('ymin').text)
        xmax = float(bndbox.find('xmax').text)
        ymax = float(bndbox.find('ymax').text)
        
        # Convert to YOLO format (normalized center coordinates)
        x_center = (xmin + xmax) / (2.0 * width)
        y_center = (ymin + ymax) / (2.0 * height)
        bbox_width = (xmax - xmin) / width
        bbox_height = (ymax - ymin) / height
        
        # Get frame number from filename or track_id
        # This depends on your CVAT export format
        # You may need to adjust this based on your actual XML structure
        track = obj.find('track')
        if track is not None:
            frame = int(track.get('frame'))
        else:
            frame = 0
        
        # Create output filename
        base_name = os.path.splitext(os.path.basename(xml_file))[0]
        output_file = os.path.join(output_dir, f"{base_name}_{frame:06d}.txt")
        
        # Write YOLO format
        with open(output_file, 'a') as f:
            f.write(f"{class_id} {x_center} {y_center} {bbox_width} {bbox_height}\n")

# Define your class mapping
class_mapping = {
    "gripper": 0,
    # Add other classes if you have them
    # "blue_pen": 1,
    # "red_box": 2,
}

# Convert all XML files
xml_files = glob.glob("data/labels/*.xml")
output_dir = "data/labels_yolo"

os.makedirs(output_dir, exist_ok=True)

for xml_file in xml_files:
    convert_cvat_to_yolo(xml_file, output_dir, class_mapping)

print("Conversion completed!")