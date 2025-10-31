import pandas as pd
import numpy as np

def analyze_actions(csv_path):
    df = pd.read_csv(csv_path)
    
    # Group by tracker_id to analyze object trajectories
    actions = []
    
    for tracker_id in df['tracker_id'].unique():
        obj_df = df[df['tracker_id'] == tracker_id].sort_values('frame')
        
        if len(obj_df) < 2:
            continue
            
        object_class = obj_df['object_class'].iloc[0]
        
        # Simple logic to detect picks and places
        # This is where you'll implement more sophisticated logic
        start_frame = obj_df['frame'].iloc[0]
        end_frame = obj_df['frame'].iloc[-1]
        start_region = obj_df['region'].iloc[0]
        end_region = obj_df['region'].iloc[-1]
        
        # Determine arm based on initial position
        initial_x = obj_df['x_center'].iloc[0]
        arm = "left" if initial_x < 640 else "right"  # Adjust based on your resolution
        
        # Simple action inference
        if object_class == "gripper":
            # Look for interactions with other objects
            pass
        else:
            # For objects, check if they were picked and placed
            if start_region != end_region:
                action = {
                    'arm': arm,
                    'action': 'move',
                    'object': object_class,
                    'start_region': start_region,
                    'end_region': end_region,
                    'start_frame': start_frame,
                    'end_frame': end_frame
                }
                actions.append(action)
    
    return actions

def generate_caption(action):
    """Generate descriptive caption from action data"""
    return f"{action['arm']} arm {action['action']} {action['object']} from {action['start_region']} to {action['end_region']}"

# Analyze the tracking results
actions = analyze_actions('outputs/tracking_results.csv')

# Generate captions
print("\n=== GENERATED ANNOTATIONS ===")
for i, action in enumerate(actions):
    caption = generate_caption(action)
    print(f"Frames {action['start_frame']}-{action['end_frame']}: {caption}")

# Save to file
with open('outputs/generated_annotations.txt', 'w') as f:
    for action in actions:
        caption = generate_caption(action)
        f.write(f"Frames {action['start_frame']}-{action['end_frame']}: {caption}\n")

print("\nAnnotations saved to outputs/generated_annotations.txt")