from ultralytics import YOLO

# Load a pre-trained model
model = YOLO('yolov8m.pt')  # Using medium model for balance of speed/accuracy

# Train the model
results = model.train(
    data='data/dataset.yaml',
    epochs=50,
    imgsz=640,
    batch=8,
    patience=10,  # Stop if no improvement for 10 epochs
    save=True,
    device=0  # Use GPU (0) - change to 'cpu' if you have issues
)

print("Training completed!")