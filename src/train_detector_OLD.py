from ultralytics import YOLO
import os
import yaml

def train_detector():
    # Load pre-trained model
    model = YOLO('yolov8m.pt')
    
    # VERIFICATION: Check dataset configuration
    with open('datasets/roboflow_dataset/data.yaml', 'r') as f:
        data_config = yaml.safe_load(f)
    
    print(f"Dataset classes: {data_config['names']}")
    print(f"Number of classes: {data_config['nc']}")
    
    # Train the model with GPU memory optimizations
    results = model.train(
        data='datasets/roboflow_dataset/data.yaml',
        epochs=20,
        imgsz=320,
        batch=8,
        patience=10,
        save=True,
        project='models/trained_models',
        name='gripper_detector_corrected',  # Changed name to avoid overwrite
        workers=4,
        amp=False
    )
    
    return results

if __name__ == "__main__":
    train_detector()