# temporal_action_detector.py
import pandas as pd
from typing import Dict, List, Any
from collections import deque
import numpy as np

class TemporalActionDetector:
    """
    Detects continuous action segments using temporal consistency
    """
    
    def __init__(self, min_segment_length: int = 5, confidence_threshold: float = 0.7):
        self.min_segment_length = min_segment_length
        self.confidence_threshold = confidence_threshold
        self.temporal_window = deque(maxlen=10)  # Look at last 10 frames
        
    def detect_action_segments(self, frame_predictions: List[Dict]) -> List[Dict]:
        """
        Convert frame-by-frame predictions to continuous action segments
        """
        segments = []
        current_action = None
        start_frame = None
        action_buffer = []
        
        for frame_data in frame_predictions:
            frame_action = self.predict_frame_action(frame_data)
            
            if frame_action != current_action:
                # End previous segment if it meets minimum length
                if current_action and len(action_buffer) >= self.min_segment_length:
                    segment_confidence = self.calculate_segment_confidence(action_buffer)
                    
                    if segment_confidence >= self.confidence_threshold:
                        segments.append({
                            'action': current_action,
                            'start_frame': start_frame,
                            'end_frame': action_buffer[-1]['frame_id'],
                            'confidence': segment_confidence,
                            'frames': len(action_buffer)
                        })
                
                # Start new segment
                current_action = frame_action
                start_frame = frame_data['frame_id']
                action_buffer = [frame_data]
            else:
                # Continue current segment
                action_buffer.append(frame_data)
        
        # Don't forget the last segment
        if current_action and len(action_buffer) >= self.min_segment_length:
            segment_confidence = self.calculate_segment_confidence(action_buffer)
            if segment_confidence >= self.confidence_threshold:
                segments.append({
                    'action': current_action,
                    'start_frame': start_frame,
                    'end_frame': action_buffer[-1]['frame_id'],
                    'confidence': segment_confidence,
                    'frames': len(action_buffer)
                })
        
        return segments
    
    def predict_frame_action(self, frame_data: Dict) -> str:
        """
        Predict action for a single frame using your annotation patterns
        """
        tags = frame_data.get('tags', [])
        
        # Check for explicit action tags first
        if 'pick' in tags:
            return 'pick'
        elif 'place' in tags:
            return 'place'
        
        # If no explicit action tag, infer from gripper states and context
        gripper_states = self.extract_gripper_states(tags)
        
        # Use temporal context for better inference
        self.temporal_window.append(frame_data)
        
        # Infer action based on gripper states and temporal patterns
        inferred_action = self.infer_action_from_context(gripper_states)
        
        return inferred_action or 'idle'
    
    def extract_gripper_states(self, tags: List[str]) -> Dict[str, str]:
        """Extract gripper states from tags"""
        states = {}
        
        for tag in tags:
            if 'left_arm_' in tag:
                states['left_arm'] = tag.replace('left_arm_', '')
            elif 'right_arm_' in tag:
                states['right_arm'] = tag.replace('right_arm_', '')
                
        return states
    
    def infer_action_from_context(self, gripper_states: Dict[str, str]) -> str:
        """
        Infer action from gripper states and temporal context
        """
        # Analyze recent frames for patterns
        if len(self.temporal_window) < 3:
            return 'idle'
        
        recent_frames = list(self.temporal_window)
        
        # Look for pick patterns: gripper closing on object
        if self.detect_pick_pattern(recent_frames, gripper_states):
            return 'pick'
        
        # Look for place patterns: gripper opening after holding
        if self.detect_place_pattern(recent_frames, gripper_states):
            return 'place'
        
        return 'idle'
    
    def detect_pick_pattern(self, recent_frames: List[Dict], current_states: Dict) -> bool:
        """Detect pick action pattern"""
        # Pick pattern: gripper was open, now closed/partial + object proximity
        if 'right_arm' in current_states and current_states['right_arm'] in ['close', 'partial']:
            # Check if gripper was recently open
            for frame in recent_frames[-3:-1]:  # Look at previous frames
                prev_states = self.extract_gripper_states(frame.get('tags', []))
                if prev_states.get('right_arm') == 'open':
                    return True
        return False
    
    def detect_place_pattern(self, recent_frames: List[Dict], current_states: Dict) -> bool:
        """Detect place action pattern"""
        # Place pattern: gripper was closed, now open/partial
        if 'right_arm' in current_states and current_states['right_arm'] in ['open', 'partial']:
            # Check if gripper was recently closed
            for frame in recent_frames[-3:-1]:
                prev_states = self.extract_gripper_states(frame.get('tags', []))
                if prev_states.get('right_arm') == 'close':
                    return True
        return False
    
    def calculate_segment_confidence(self, action_buffer: List[Dict]) -> float:
        """Calculate confidence for an action segment"""
        if not action_buffer:
            return 0.0
        
        # Count how many frames have explicit action tags
        explicit_action_frames = 0
        for frame in action_buffer:
            tags = frame.get('tags', [])
            if any(action in tags for action in ['pick', 'place']):
                explicit_action_frames += 1
        
        # Base confidence on percentage of frames with explicit tags
        base_confidence = explicit_action_frames / len(action_buffer)
        
        # Boost confidence for longer segments
        length_boost = min(0.3, len(action_buffer) * 0.05)
        
        return min(1.0, base_confidence + length_boost)