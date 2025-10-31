# config.py
import os

class Config:
    # Dataset paths
    COCO_TRAIN_JSON = "datasets/action_dataset/train/_annotations.coco.json"
    COCO_VALID_JSON = "datasets/action_dataset/valid/_annotations.coco.json"
    TRAIN_IMAGES_DIR = "datasets/action_dataset/train"
    VALID_IMAGES_DIR = "datasets/action_dataset/valid"
    
    # Model settings
    IMG_SIZE = 640
    BATCH_SIZE = 8
    NUM_EPOCHS = 20
    LEARNING_RATE = 0.001
    
    # Output
    MODEL_SAVE_PATH = "models/trained_models/action_detector"
    
    # Action classes (from your tags)
    ACTION_CLASSES = ['pick', 'place', 'idle']
    GRIPPER_CLASSES = [
        'left_arm_open', 'left_arm_partial', 'left_arm_close',
        'right_arm_open', 'right_arm_partial', 'right_arm_close'
    ]

# Create directories
os.makedirs(Config.MODEL_SAVE_PATH, exist_ok=True)