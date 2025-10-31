"""
improved_action_training.py - Enhanced Action Recognition Training
Supports any object type and works with dual-model detections
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
import xgboost as xgb
import matplotlib.pyplot as plt
import seaborn as sns
import os
from scipy.spatial.distance import euclidean
import joblib
import argparse

class ImprovedActionFeatureEngineer:
    """
    Enhanced feature engineering that works with ANY object type.
    Automatically detects hands, grippers, and objects from data.
    """
    
    def __init__(self, window_size=10):
        self.window_size = window_size
        self.object_size_cache = {}
        
    def safe_rolling(self, series, window, operation='mean'):
        """Safe rolling operation with multiple aggregations"""
        if operation == 'mean':
            return series.rolling(window, min_periods=1).mean()
        elif operation == 'std':
            return series.rolling(window, min_periods=1).std()
        elif operation == 'min':
            return series.rolling(window, min_periods=1).min()
        elif operation == 'max':
            return series.rolling(window, min_periods=1).max()
    
    def extract_hand_features(self, df, hand_col_prefix):
        """
        Extract hand/arm movement features.
        Works with any naming: right_hand, left_hand, RRA, LRA, etc.
        """
        features = {}
        
        x_col = f'{hand_col_prefix}_x_center'
        y_col = f'{hand_col_prefix}_y_center'
        
        if x_col not in df.columns or y_col not in df.columns:
            return features
        
        x = df[x_col].fillna(method='ffill').fillna(method='bfill').fillna(0)
        y = df[y_col].fillna(method='ffill').fillna(method='bfill').fillna(0)
        
        # Basic position
        features[f'{hand_col_prefix}_x'] = x.values
        features[f'{hand_col_prefix}_y'] = y.values
        
        # Velocity (first derivative)
        vel_x = x.diff().fillna(0)
        vel_y = y.diff().fillna(0)
        velocity = np.sqrt(vel_x**2 + vel_y**2)
        
        features[f'{hand_col_prefix}_velocity'] = velocity.values
        features[f'{hand_col_prefix}_velocity_mean'] = self.safe_rolling(velocity, self.window_size, 'mean').values
        features[f'{hand_col_prefix}_velocity_std'] = self.safe_rolling(velocity, self.window_size, 'std').values
        
        # Acceleration (second derivative)
        accel = velocity.diff().fillna(0)
        features[f'{hand_col_prefix}_acceleration'] = accel.values
        
        # Jerk (captures smoothness)
        jerk = accel.diff().abs().fillna(0)
        features[f'{hand_col_prefix}_jerk'] = self.safe_rolling(jerk, self.window_size, 'mean').values
        
        # Direction changes
        direction = np.arctan2(vel_y, vel_x)
        direction_change = direction.diff().abs().fillna(0)
        features[f'{hand_col_prefix}_direction_change'] = self.safe_rolling(direction_change, self.window_size, 'mean').values
        
        # Stationary detection
        velocity_threshold = velocity.quantile(0.1) if len(velocity) > 0 else 0.1
        is_stationary = (velocity < velocity_threshold).astype(int)
        features[f'{hand_col_prefix}_stationary'] = self.safe_rolling(pd.Series(is_stationary), self.window_size, 'mean').values
        
        return features
    
    def extract_distance_features(self, df, obj1_prefix, obj2_prefix, feature_name):
        """
        Extract distance features between any two objects.
        Works with hands, objects, or hand-object pairs.
        """
        features = {}
        
        x1_col = f'{obj1_prefix}_x_center'
        y1_col = f'{obj1_prefix}_y_center'
        x2_col = f'{obj2_prefix}_x_center'
        y2_col = f'{obj2_prefix}_y_center'
        
        required_cols = [x1_col, y1_col, x2_col, y2_col]
        if not all(col in df.columns for col in required_cols):
            return features
        
        x1 = df[x1_col].fillna(method='ffill').fillna(method='bfill').fillna(0)
        y1 = df[y1_col].fillna(method='ffill').fillna(method='bfill').fillna(0)
        x2 = df[x2_col].fillna(method='ffill').fillna(method='bfill').fillna(0)
        y2 = df[y2_col].fillna(method='ffill').fillna(method='bfill').fillna(0)
        
        # Euclidean distance
        distance = np.sqrt((x1 - x2)**2 + (y1 - y2)**2)
        
        features[f'{feature_name}_distance'] = distance.values
        features[f'{feature_name}_distance_mean'] = self.safe_rolling(distance, self.window_size, 'mean').values
        features[f'{feature_name}_distance_min'] = self.safe_rolling(distance, self.window_size, 'min').values
        features[f'{feature_name}_distance_std'] = self.safe_rolling(distance, self.window_size, 'std').values
        
        # Distance change (approaching/leaving)
        distance_change = distance.diff().fillna(0)
        features[f'{feature_name}_approaching'] = (distance_change < 0).astype(int).values
        
        return features
    
    def extract_gripper_features(self, df, left_col, right_col, gripper_name):
        """
        Extract gripper-specific features (opening/closing detection).
        """
        features = {}
        
        # Get basic distance features
        dist_features = self.extract_distance_features(df, left_col, right_col, gripper_name)
        
        if f'{gripper_name}_distance' not in dist_features:
            return features
        
        features.update(dist_features)
        
        gripper_distances = dist_features[f'{gripper_name}_distance']
        
        # Gripper Closure Ratio (GCR)
        gcr_values = []
        for i in range(len(gripper_distances)):
            window_start = max(0, i - self.window_size)
            window_data = gripper_distances[window_start:i+1]
            
            d_max = np.max(window_data) if len(window_data) > 0 else 1
            d_min = np.min(window_data) if len(window_data) > 0 else 0
            d_current = gripper_distances[i]
            
            if (d_max - d_min) > 0:
                gcr = (d_max - d_current) / (d_max - d_min)
            else:
                gcr = 0
            gcr_values.append(np.clip(gcr, 0, 1))
        
        features[f'{gripper_name}_GCR'] = gcr_values
        
        # Gripper state changes
        gcr_series = pd.Series(gcr_values)
        features[f'{gripper_name}_closing'] = (gcr_series.diff() > 0.05).astype(int).values
        features[f'{gripper_name}_opening'] = (gcr_series.diff() < -0.05).astype(int).values
        
        return features
    
    def auto_detect_objects(self, df):
        """
        Automatically detect all hands and objects from DataFrame.
        Returns: (hand_columns, object_columns)
        """
        # Detect hands/arms
        hand_patterns = ['hand', 'arm', 'gripper', 'RRA', 'LRA']
        hands = []
        
        for col in df.columns:
            if '_x_center' in col:
                prefix = col.replace('_x_center', '')
                y_col = f'{prefix}_y_center'
                if y_col in df.columns:
                    if any(pattern.lower() in prefix.lower() for pattern in hand_patterns):
                        hands.append(prefix)
        
        # Detect objects from object_N_name columns
        objects = []
        for i in range(1, 11):
            name_col = f'object_{i}_name'
            x_col = f'object_{i}_x_center'
            y_col = f'object_{i}_y_center'
            
            if name_col in df.columns and x_col in df.columns and y_col in df.columns:
                unique_names = df[name_col].unique()
                for obj_name in unique_names:
                    if obj_name != 'none' and obj_name not in objects:
                        objects.append((i, obj_name))  # Store index and name
        
        return hands, objects
    
    def extract_enhanced_features(self, df):
        """
        Main feature extraction - automatically adapts to data structure.
        """
        print("="*60)
        print("🔧 ENHANCED FEATURE EXTRACTION")
        print("="*60)
        print(f"Input shape: {df.shape}")
        print(f"Columns: {len(df.columns)}")
        
        # Auto-detect hands and objects
        hands, objects = self.auto_detect_objects(df)
        
        print(f"\n✅ Detected {len(hands)} hands/arms: {hands}")
        print(f"✅ Detected {len(objects)} object types:")
        for obj_idx, obj_name in objects:
            count = (df[f'object_{obj_idx}_name'] == obj_name).sum()
            print(f"   - {obj_name}: {count} frames")
        
        all_features = {}
        
        # Extract hand features
        print(f"\n🤚 Extracting hand features...")
        for hand in hands:
            hand_features = self.extract_hand_features(df, hand)
            all_features.update(hand_features)
            print(f"   ✓ {hand}: {len(hand_features)} features")
        
        # Extract gripper features (pair left/right)
        print(f"\n✂️  Extracting gripper features...")
        left_hands = [h for h in hands if 'left' in h.lower()]
        right_hands = [h for h in hands if 'right' in h.lower()]
        
        for left in left_hands:
            base_name = left.lower().replace('left', '').replace('-', '').replace('_', '').strip()
            for right in right_hands:
                right_base = right.lower().replace('right', '').replace('-', '').replace('_', '').strip()
                if base_name == right_base or (not base_name and not right_base):
                    gripper_name = base_name.upper() if base_name else 'gripper'
                    gripper_features = self.extract_gripper_features(df, left, right, gripper_name)
                    all_features.update(gripper_features)
                    print(f"   ✓ {gripper_name}: {len(gripper_features)} features")
        
        # Extract hand-object distance features
        print(f"\n📏 Extracting hand-object distances...")
        for hand in hands:
            for obj_idx, obj_name in objects:
                # Use the specific object column
                obj_prefix = f'object_{obj_idx}'
                feature_name = f'{hand}_{obj_name}'
                
                dist_features = self.extract_distance_features(df, hand, obj_prefix, feature_name)
                all_features.update(dist_features)
                if dist_features:
                    print(f"   ✓ {hand} <-> {obj_name}: {len(dist_features)} features")
        
        # Extract inter-hand distances
        print(f"\n🤝 Extracting inter-hand distances...")
        if len(hands) >= 2:
            for i, hand1 in enumerate(hands):
                for hand2 in hands[i+1:]:
                    feature_name = f'{hand1}_{hand2}'
                    dist_features = self.extract_distance_features(df, hand1, hand2, feature_name)
                    all_features.update(dist_features)
                    print(f"   ✓ {hand1} <-> {hand2}: {len(dist_features)} features")
        
        # Temporal features
        print(f"\n⏱️  Adding temporal features...")
        all_features['frame_no'] = df['frame_no'].values
        all_features['timestamp'] = df['timestamp'].values
        all_features['time_delta'] = df['timestamp'].diff().fillna(0).values
        
        # Create DataFrame
        features_df = pd.DataFrame(all_features, index=df.index)
        
        # Clean data
        features_df = features_df.fillna(method='ffill').fillna(method='bfill').fillna(0)
        features_df = features_df.replace([np.inf, -np.inf], 0)
        
        print(f"\n✅ Feature extraction complete!")
        print(f"📊 Final feature matrix: {features_df.shape}")
        print(f"📋 Total features: {len(features_df.columns)}")
        
        return features_df


class ImprovedActionClassifier:
    """
    Enhanced XGBoost classifier with better handling for imbalanced data.
    """
    
    def __init__(self):
        self.model = None
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.feature_names = None
        
    def train(self, X, y, enable_grid_search=False):
        """
        Train classifier with optional hyperparameter tuning.
        """
        print("\n" + "="*60)
        print("🎯 TRAINING ACTION CLASSIFIER")
        print("="*60)
        
        # Encode labels
        y_encoded = self.label_encoder.fit_transform(y)
        
        print(f"\n📊 Dataset Information:")
        print(f"   Samples: {len(X)}")
        print(f"   Features: {X.shape[1]}")
        print(f"   Classes: {len(self.label_encoder.classes_)}")
        
        print(f"\n📈 Class Distribution:")
        for cls in sorted(self.label_encoder.classes_):
            count = (y == cls).sum()
            percentage = count / len(y) * 100
            print(f"   {cls}: {count} samples ({percentage:.1f}%)")
        
        # Calculate sample weights for imbalanced classes
        class_counts = pd.Series(y_encoded).value_counts().sort_index()
        class_weights = len(y_encoded) / (len(class_counts) * class_counts)
        weight_dict = dict(enumerate(class_weights))
        sample_weights = np.array([weight_dict[cls] for cls in y_encoded])
        
        # Split data
        X_train, X_test, y_train, y_test, weights_train, weights_test = train_test_split(
            X, y_encoded, sample_weights, test_size=0.2, random_state=42, stratify=y_encoded
        )
        
        print(f"\n📦 Data Split:")
        print(f"   Training: {X_train.shape[0]} samples")
        print(f"   Testing: {X_test.shape[0]} samples")
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        if enable_grid_search:
            print("\n🔍 Performing Grid Search (this may take a while)...")
            param_grid = {
                'n_estimators': [100, 150, 200],
                'max_depth': [4, 6, 8],
                'learning_rate': [0.05, 0.1, 0.15],
            }
            
            base_model = xgb.XGBClassifier(random_state=42, n_jobs=-1)
            grid_search = GridSearchCV(
                base_model, param_grid, cv=3, scoring='f1_weighted',
                verbose=1, n_jobs=-1
            )
            grid_search.fit(X_train_scaled, y_train, sample_weight=weights_train)
            
            self.model = grid_search.best_estimator_
            print(f"✅ Best parameters: {grid_search.best_params_}")
        else:
            print("\n🤖 Training XGBoost with default parameters...")
            self.model = xgb.XGBClassifier(
                n_estimators=200,
                max_depth=6,
                learning_rate=0.1,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                n_jobs=-1,
                eval_metric='mlogloss'
            )
            
            self.model.fit(X_train_scaled, y_train, sample_weight=weights_train, verbose=False)
        
        # Evaluate
        y_pred = self.model.predict(X_test_scaled)
        accuracy = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average='weighted')
        
        print(f"\n🎉 Training Complete!")
        print(f"   Accuracy: {accuracy:.4f}")
        print(f"   F1-Score: {f1:.4f}")
        
        return X_test_scaled, y_test, y_pred
    
    def plot_results(self, y_test, y_pred, output_dir):
        """Create visualization of results"""
        os.makedirs(output_dir, exist_ok=True)
        
        # Confusion Matrix
        plt.figure(figsize=(10, 8))
        cm = confusion_matrix(y_test, y_pred)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=self.label_encoder.classes_,
                   yticklabels=self.label_encoder.classes_)
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'confusion_matrix.png'), dpi=300)
        print(f"   📊 Saved: confusion_matrix.png")
        plt.close()
        
        # Feature Importance
        if hasattr(self.model, 'feature_importances_'):
            feature_importance = pd.DataFrame({
                'feature': [f'Feature_{i}' for i in range(len(self.model.feature_importances_))],
                'importance': self.model.feature_importances_
            }).sort_values('importance', ascending=False).head(20)
            
            plt.figure(figsize=(12, 6))
            plt.barh(range(len(feature_importance)), feature_importance['importance'])
            plt.yticks(range(len(feature_importance)), feature_importance['feature'])
            plt.xlabel('Importance')
            plt.title('Top 20 Feature Importances')
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, 'feature_importance.png'), dpi=300)
            print(f"   📊 Saved: feature_importance.png")
            plt.close()
    
    def save(self, output_dir='models/improved'):
        """Save model and preprocessors"""
        os.makedirs(output_dir, exist_ok=True)
        
        joblib.dump(self.model, os.path.join(output_dir, 'action_model.pkl'))
        joblib.dump(self.scaler, os.path.join(output_dir, 'scaler.pkl'))
        joblib.dump(self.label_encoder, os.path.join(output_dir, 'label_encoder.pkl'))
        
        print(f"\n💾 Model saved to: {output_dir}/")


def main():
    parser = argparse.ArgumentParser(description='Train Improved Action Recognition Model')
    parser.add_argument('--data', type=str, default='outputs/actions.csv',
                       help='Path to labeled training data CSV')
    parser.add_argument('--output_dir', type=str, default='models/improved',
                       help='Output directory for trained models')
    parser.add_argument('--grid_search', action='store_true',
                       help='Enable grid search for hyperparameters (slower)')
    parser.add_argument('--window_size', type=int, default=10,
                       help='Window size for temporal features')
    
    args = parser.parse_args()
    
    print("="*60)
    print("🚀 IMPROVED ACTION RECOGNITION TRAINING")
    print("="*60)
    
    # Load data
    if not os.path.exists(args.data):
        print(f"❌ Error: Data file not found: {args.data}")
        print("Please provide labeled training data with 'actions' column")
        return
    
    print(f"\n📂 Loading data from: {args.data}")
    df = pd.read_csv(args.data)
    print(f"✅ Loaded {len(df)} samples")
    
    if 'actions' not in df.columns:
        print(f"❌ Error: 'actions' column not found in data!")
        print(f"Available columns: {df.columns.tolist()}")
        return
    
    # Feature extraction
    feature_engineer = ImprovedActionFeatureEngineer(window_size=args.window_size)
    features_df = feature_engineer.extract_enhanced_features(df)
    
    # Prepare training data
    X = features_df
    y = df['actions']
    
    # Remove any rows with NaN in labels
    mask = ~y.isna()
    X = X[mask]
    y = y[mask]
    
    print(f"\n📊 Final Training Data:")
    print(f"   Samples: {len(X)}")
    print(f"   Features: {X.shape[1]}")
    
    # Train classifier
    classifier = ImprovedActionClassifier()
    X_test, y_test, y_pred = classifier.train(X, y, enable_grid_search=args.grid_search)
    
    # Print detailed report
    print("\n" + "="*60)
    print("📈 CLASSIFICATION REPORT")
    print("="*60)
    print(classification_report(y_test, y_pred, 
                                target_names=[str(c) for c in classifier.label_encoder.classes_]))
    
    # Plot results
    print("\n📊 Creating visualizations...")
    classifier.plot_results(y_test, y_pred, args.output_dir)
    
    # Save model
    classifier.save(args.output_dir)
    
    print("\n" + "="*60)
    print("✅ TRAINING COMPLETED SUCCESSFULLY!")
    print("="*60)
    print(f"📁 Models saved to: {args.output_dir}/")
    print(f"📊 Visualizations saved to: {args.output_dir}/")
    print("\nNext steps:")
    print("1. Review the confusion matrix and classification report")
    print("2. Use improved_action_evaluation.py to test on new videos")


if __name__ == "__main__":
    main()