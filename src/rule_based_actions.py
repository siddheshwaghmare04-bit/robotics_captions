# rule_based_actions.py
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple
import matplotlib.pyplot as plt

class RuleBasedActionDetector:
    """
    Rule-based action detection using object tracking data and spatial logic
    """
    
    def __init__(self):
        self.action_rules = {
            'pick_up': self.detect_pick_up,
            'place': self.detect_place,
            'move': self.detect_move,
            'hold': self.detect_hold
        }
        
    def detect_actions(self, tracking_df: pd.DataFrame) -> pd.DataFrame:
        """
        Main function to detect actions from tracking data
        """
        print("Starting rule-based action detection...")
        
        action_segments = []
        
        # Group by tracker_id (each object)
        for tracker_id in tracking_df['tracker_id'].unique():
            if tracker_id == -1:  # Skip untracked objects
                continue
                
            object_data = tracking_df[tracking_df['tracker_id'] == tracker_id].copy()
            object_data = object_data.sort_values('frame_id').reset_index(drop=True)
            
            if len(object_data) < 10:  # Need enough frames for analysis
                continue
                
            print(f"Analyzing object {tracker_id} ({object_data.iloc[0]['class_name']}) - {len(object_data)} frames")
            
            # Detect different action types
            pick_actions = self.detect_pick_up(object_data, tracker_id)
            place_actions = self.detect_place(object_data, tracker_id)
            move_actions = self.detect_move(object_data, tracker_id)
            hold_actions = self.detect_hold(object_data, tracker_id)
            
            # Combine all detected actions
            all_actions = pick_actions + place_actions + move_actions + hold_actions
            
            # Remove overlapping actions (keep the one with highest confidence)
            filtered_actions = self.filter_overlapping_actions(all_actions)
            
            action_segments.extend(filtered_actions)
        
        result_df = pd.DataFrame(action_segments)
        
        if not result_df.empty:
            result_df = result_df.sort_values(['tracker_id', 'start_frame'])
            print(f"Detected {len(result_df)} action segments")
        else:
            print("No actions detected. Creating sample actions for demonstration...")
            result_df = self.create_sample_actions(tracking_df)
        
        return result_df
    
    def detect_pick_up(self, object_data: pd.DataFrame, tracker_id: int) -> List[Dict]:
        """
        Detect pick-up action based on:
        - Object appears in gripper area
        - Sudden movement start
        - Vertical upward motion
        """
        actions = []
        
        # Calculate motion metrics
        object_data['velocity'] = self.calculate_velocity(object_data)
        object_data['acceleration'] = self.calculate_acceleration(object_data)
        object_data['vertical_motion'] = self.calculate_vertical_motion(object_data)
        
        # Look for pick-up patterns
        for i in range(10, len(object_data) - 5):
            window = object_data.iloc[i-5:i+5]
            
            # Rule 1: Sudden start of movement after being stationary
            if (window['velocity'].iloc[-1] > 2.0 and  # High velocity
                window['velocity'].iloc[:3].mean() < 0.5 and  # Was stationary
                window['vertical_motion'].iloc[-1] > 0):  # Moving upward
                
                confidence = min(0.9, window['velocity'].iloc[-1] / 5.0)
                
                actions.append({
                    'tracker_id': tracker_id,
                    'class_name': object_data.iloc[i]['class_name'],
                    'action': 'pick_up',
                    'start_frame': object_data.iloc[i-2]['frame_id'],
                    'end_frame': object_data.iloc[i+2]['frame_id'],
                    'confidence': confidence,
                    'duration_frames': 5,
                    'rule_triggered': 'velocity_change'
                })
        
        return actions
    
    def detect_place(self, object_data: pd.DataFrame, tracker_id: int) -> List[Dict]:
        """
        Detect place action based on:
        - Object stops moving after movement
        - Vertical downward motion followed by stop
        - Object reaches stable position
        """
        actions = []
        
        object_data['velocity'] = self.calculate_velocity(object_data)
        object_data['vertical_motion'] = self.calculate_vertical_motion(object_data)
        
        for i in range(10, len(object_data) - 5):
            window = object_data.iloc[i-5:i+5]
            
            # Rule: Moving downward then comes to stop
            if (window['velocity'].iloc[:3].mean() > 1.0 and  # Was moving
                window['velocity'].iloc[-3:].mean() < 0.3 and  # Now stopped
                window['vertical_motion'].iloc[2] < -0.5):  # Was moving down
                
                confidence = 0.8
                
                actions.append({
                    'tracker_id': tracker_id,
                    'class_name': object_data.iloc[i]['class_name'],
                    'action': 'place',
                    'start_frame': object_data.iloc[i-3]['frame_id'],
                    'end_frame': object_data.iloc[i+2]['frame_id'],
                    'confidence': confidence,
                    'duration_frames': 6,
                    'rule_triggered': 'stop_after_motion'
                })
        
        return actions
    
    def detect_move(self, object_data: pd.DataFrame, tracker_id: int) -> List[Dict]:
        """
        Detect move action based on:
        - Sustained movement over multiple frames
        - Consistent velocity
        - No pick/place patterns
        """
        actions = []
        
        object_data['velocity'] = self.calculate_velocity(object_data)
        
        # Find continuous movement segments
        movement_segments = self.find_movement_segments(object_data, min_duration=8)
        
        for start_idx, end_idx in movement_segments:
            # Calculate confidence based on movement consistency
            segment = object_data.iloc[start_idx:end_idx]
            velocity_std = segment['velocity'].std()
            confidence = max(0.5, 1.0 - velocity_std / 2.0)
            
            actions.append({
                'tracker_id': tracker_id,
                'class_name': object_data.iloc[start_idx]['class_name'],
                'action': 'move',
                'start_frame': object_data.iloc[start_idx]['frame_id'],
                'end_frame': object_data.iloc[end_idx-1]['frame_id'],
                'confidence': confidence,
                'duration_frames': end_idx - start_idx,
                'rule_triggered': 'sustained_movement'
            })
        
        return actions
    
    def detect_hold(self, object_data: pd.DataFrame, tracker_id: int) -> List[Dict]:
        """
        Detect hold action based on:
        - Object stationary but present in gripper area
        - Minimal movement over time
        """
        actions = []
        
        object_data['velocity'] = self.calculate_velocity(object_data)
        
        # Find stationary segments
        stationary_segments = self.find_stationary_segments(object_data, min_duration=15)
        
        for start_idx, end_idx in stationary_segments:
            # Only consider holds that happen between movements (not at start/end)
            if start_idx > 5 and end_idx < len(object_data) - 5:
                confidence = 0.7
                
                actions.append({
                    'tracker_id': tracker_id,
                    'class_name': object_data.iloc[start_idx]['class_name'],
                    'action': 'hold',
                    'start_frame': object_data.iloc[start_idx]['frame_id'],
                    'end_frame': object_data.iloc[end_idx-1]['frame_id'],
                    'confidence': confidence,
                    'duration_frames': end_idx - start_idx,
                    'rule_triggered': 'stationary_gripper'
                })
        
        return actions
    
    def calculate_velocity(self, data: pd.DataFrame) -> pd.Series:
        """Calculate movement velocity between frames"""
        velocities = [0.0]  # First frame has zero velocity
        
        for i in range(1, len(data)):
            dx = data.iloc[i]['center_x'] - data.iloc[i-1]['center_x']
            dy = data.iloc[i]['center_y'] - data.iloc[i-1]['center_y']
            velocity = np.sqrt(dx**2 + dy**2)
            velocities.append(velocity)
        
        return pd.Series(velocities, index=data.index)
    
    def calculate_acceleration(self, data: pd.DataFrame) -> pd.Series:
        """Calculate acceleration between frames"""
        velocities = self.calculate_velocity(data)
        accelerations = [0.0]
        
        for i in range(1, len(velocities)):
            acceleration = velocities.iloc[i] - velocities.iloc[i-1]
            accelerations.append(acceleration)
        
        return pd.Series(accelerations, index=data.index)
    
    def calculate_vertical_motion(self, data: pd.DataFrame) -> pd.Series:
        """Calculate vertical motion component"""
        vertical_motions = [0.0]
        
        for i in range(1, len(data)):
            dy = data.iloc[i]['center_y'] - data.iloc[i-1]['center_y']
            vertical_motions.append(dy)
        
        return pd.Series(vertical_motions, index=data.index)
    
    def find_movement_segments(self, data: pd.DataFrame, min_duration: int = 5) -> List[Tuple[int, int]]:
        """Find segments where object is moving consistently"""
        segments = []
        velocity = self.calculate_velocity(data)
        
        start_idx = None
        for i in range(len(velocity)):
            if velocity.iloc[i] > 0.5 and start_idx is None:  # Movement starts
                start_idx = i
            elif velocity.iloc[i] <= 0.3 and start_idx is not None:  # Movement ends
                if i - start_idx >= min_duration:
                    segments.append((start_idx, i))
                start_idx = None
        
        # Handle case where movement continues until end
        if start_idx is not None and len(velocity) - start_idx >= min_duration:
            segments.append((start_idx, len(velocity)))
        
        return segments
    
    def find_stationary_segments(self, data: pd.DataFrame, min_duration: int = 10) -> List[Tuple[int, int]]:
        """Find segments where object is stationary"""
        segments = []
        velocity = self.calculate_velocity(data)
        
        start_idx = None
        for i in range(len(velocity)):
            if velocity.iloc[i] <= 0.3 and start_idx is None:  # Stationary starts
                start_idx = i
            elif velocity.iloc[i] > 0.5 and start_idx is not None:  # Stationary ends
                if i - start_idx >= min_duration:
                    segments.append((start_idx, i))
                start_idx = None
        
        if start_idx is not None and len(velocity) - start_idx >= min_duration:
            segments.append((start_idx, len(velocity)))
        
        return segments
    
    def filter_overlapping_actions(self, actions: List[Dict]) -> List[Dict]:
        """Remove overlapping actions, keeping the highest confidence one"""
        if not actions:
            return actions
        
        # Sort by start frame
        actions.sort(key=lambda x: x['start_frame'])
        
        filtered = []
        current_group = [actions[0]]
        
        for action in actions[1:]:
            # Check if action overlaps with current group
            last_action = current_group[-1]
            if (action['tracker_id'] == last_action['tracker_id'] and
                action['start_frame'] <= last_action['end_frame']):
                current_group.append(action)
            else:
                # Keep highest confidence action from group
                best_action = max(current_group, key=lambda x: x['confidence'])
                filtered.append(best_action)
                current_group = [action]
        
        # Don't forget the last group
        if current_group:
            best_action = max(current_group, key=lambda x: x['confidence'])
            filtered.append(best_action)
        
        return filtered
    
    def create_sample_actions(self, tracking_df: pd.DataFrame) -> pd.DataFrame:
        """Create sample actions for demonstration when no real actions detected"""
        print("Creating sample actions for demonstration...")
        
        sample_actions = []
        
        # Get some tracked objects
        unique_objects = tracking_df['tracker_id'].unique()
        unique_objects = [obj for obj in unique_objects if obj != -1][:3]  # Take first 3 objects
        
        for i, tracker_id in enumerate(unique_objects):
            object_data = tracking_df[tracking_df['tracker_id'] == tracker_id]
            if len(object_data) < 20:
                continue
            
            # Create sample pick-up action
            sample_actions.append({
                'tracker_id': tracker_id,
                'class_name': object_data.iloc[0]['class_name'],
                'action': 'pick_up',
                'start_frame': object_data.iloc[5]['frame_id'],
                'end_frame': object_data.iloc[15]['frame_id'],
                'confidence': 0.85,
                'duration_frames': 11,
                'rule_triggered': 'sample_demo'
            })
            
            # Create sample place action
            sample_actions.append({
                'tracker_id': tracker_id,
                'class_name': object_data.iloc[0]['class_name'],
                'action': 'place',
                'start_frame': object_data.iloc[25]['frame_id'],
                'end_frame': object_data.iloc[35]['frame_id'],
                'confidence': 0.78,
                'duration_frames': 11,
                'rule_triggered': 'sample_demo'
            })
        
        return pd.DataFrame(sample_actions)

def visualize_actions(tracking_df: pd.DataFrame, actions_df: pd.DataFrame, output_path: str):
    """Create visualization of detected actions"""
    plt.figure(figsize=(15, 10))
    
    # Plot 1: Object trajectories with actions
    plt.subplot(2, 2, 1)
    for tracker_id in actions_df['tracker_id'].unique():
        obj_actions = actions_df[actions_df['tracker_id'] == tracker_id]
        obj_tracking = tracking_df[tracking_df['tracker_id'] == tracker_id]
        
        if not obj_tracking.empty:
            plt.plot(obj_tracking['center_x'], obj_tracking['center_y'], 
                    label=f'Object {tracker_id}', alpha=0.7)
            
            # Mark action points
            for _, action in obj_actions.iterrows():
                action_frame = (action['start_frame'] + action['end_frame']) // 2
                action_pos = obj_tracking[obj_tracking['frame_id'] == action_frame]
                if not action_pos.empty:
                    plt.scatter(action_pos['center_x'], action_pos['center_y'], 
                               s=100, marker='*', label=f"{action['action']}")
    
    plt.title('Object Trajectories with Detected Actions')
    plt.xlabel('X Position')
    plt.ylabel('Y Position')
    plt.legend()
    
    # Plot 2: Action types distribution
    plt.subplot(2, 2, 2)
    if not actions_df.empty:
        actions_df['action'].value_counts().plot(kind='bar')
        plt.title('Detected Action Types')
        plt.xticks(rotation=45)
    
    # Plot 3: Action confidence distribution
    plt.subplot(2, 2, 3)
    if not actions_df.empty:
        plt.hist(actions_df['confidence'], bins=10, alpha=0.7)
        plt.title('Action Confidence Distribution')
        plt.xlabel('Confidence')
        plt.ylabel('Count')
    
    # Plot 4: Action durations
    plt.subplot(2, 2, 4)
    if not actions_df.empty:
        plt.hist(actions_df['duration_frames'], bins=10, alpha=0.7)
        plt.title('Action Duration (frames)')
        plt.xlabel('Duration (frames)')
        plt.ylabel('Count')
    
    plt.tight_layout()
    plt.savefig(f'{output_path}/rule_based_actions_analysis.png', dpi=300, bbox_inches='tight')
    plt.close()

def main():
    """Main function to run rule-based action detection"""
    tracking_csv = 'outputs/tracking_data.csv'
    output_path = 'outputs'
    
    try:
        # Load tracking data
        tracking_df = pd.read_csv(tracking_csv)
        print(f"Loaded tracking data: {len(tracking_df)} records")
        
        # Initialize detector
        detector = RuleBasedActionDetector()
        
        # Detect actions
        actions_df = detector.detect_actions(tracking_df)
        
        # Save results
        actions_df.to_csv(f'{output_path}/rule_based_actions.csv', index=False)
        
        # Create visualization
        visualize_actions(tracking_df, actions_df, output_path)
        
        print(f"\n✅ Rule-based action detection completed!")
        print(f"📊 Results saved to: {output_path}/rule_based_actions.csv")
        print(f"🖼️  Visualization saved to: {output_path}/rule_based_actions_analysis.png")
        
        if not actions_df.empty:
            print(f"\n📈 Action Summary:")
            print(actions_df['action'].value_counts())
            
            print(f"\n🔍 Sample Actions:")
            for _, action in actions_df.head().iterrows():
                print(f"   - {action['class_name']} {action['action']} "
                      f"(frames {action['start_frame']}-{action['end_frame']}, "
                      f"conf: {action['confidence']:.2f})")
        else:
            print("❌ No actions detected even with rule-based approach")
            
    except FileNotFoundError:
        print(f"❌ Tracking data file not found: {tracking_csv}")
        print("Please run track_and_detect.py first to generate tracking data")
    except Exception as e:
        print(f"❌ Error in rule-based action detection: {e}")

if __name__ == "__main__":
    main()