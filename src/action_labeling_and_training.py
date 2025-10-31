

# import numpy as np
# import pandas as pd
# from sklearn.preprocessing import StandardScaler, LabelEncoder
# from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
# from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
# from sklearn.ensemble import RandomForestClassifier
# import xgboost as xgb
# import matplotlib.pyplot as plt
# import seaborn as sns
# import os
# from scipy import stats
# import joblib

# class HandActionFeatureEngineer:
#     def __init__(self, window_size=10):
#         self.window_size = window_size
        
#     def safe_rolling(self, series, window, operation='mean'):
#         """Safe rolling operation that handles NaN values"""
#         if operation == 'mean':
#             return series.rolling(window, min_periods=1).mean()
#         elif operation == 'std':
#             return series.rolling(window, min_periods=1).std()
#         elif operation == 'min':
#             return series.rolling(window, min_periods=1).min()
#         elif operation == 'max':
#             return series.rolling(window, min_periods=1).max()
    
#     def normalize_features_by_video_scale(self, df):
#         """Normalize features relative to video dimensions and object scales"""
#         print("Normalizing features by video scale...")
        
#         df = df.copy()
        
#         # Calculate video frame dimensions from object positions
#         all_x_coords = []
#         all_y_coords = []
        
#         for col in df.columns:
#             if '_x_center' in col:
#                 all_x_coords.extend(df[col].dropna().values)
#             elif '_y_center' in col:
#                 all_y_coords.extend(df[col].dropna().values)
        
#         if len(all_x_coords) > 0 and len(all_y_coords) > 0:
#             # Use percentiles to avoid outliers
#             frame_width = np.percentile(all_x_coords, 95) - np.percentile(all_x_coords, 5)
#             frame_height = np.percentile(all_y_coords, 95) - np.percentile(all_y_coords, 5)
            
#             # Avoid division by zero
#             frame_width = max(frame_width, 1.0)
#             frame_height = max(frame_height, 1.0)
            
#             print(f"  Estimated frame dimensions: {frame_width:.1f} x {frame_height:.1f}")
            
#             # Normalize all position features
#             for col in df.columns:
#                 if '_x_center' in col:
#                     df[col] = df[col] / frame_width
#                 elif '_y_center' in col:
#                     df[col] = df[col] / frame_height
        
#         return df
        
#     def extract_enhanced_features(self, df):
#         """Extract features with better NaN handling and normalization"""
#         features_list = []
#         feature_names = []
        
#         print("Analyzing data structure...")
        
#         # Normalize by video scale first
#         df = self.normalize_features_by_video_scale(df.copy())
        
#         # Identify the key objects from your data
#         key_objects = {
#             'RRA-right': ('object_2_x_center', 'object_2_y_center'),
#             'RRA-left': ('object_3_x_center', 'object_3_y_center'), 
#             'LRA-left': ('object_4_x_center', 'object_4_y_center'),
#             'Pen': ('object_5_x_center', 'object_5_y_center'),
#             'Pen_holder': ('object_1_x_center', 'object_1_y_center')
#         }
        
#         # 1. Basic position features for key objects
#         for obj_name, (x_col, y_col) in key_objects.items():
#             if x_col in df.columns and y_col in df.columns:
#                 x = df[x_col].fillna(method='ffill').fillna(method='bfill')
#                 y = df[y_col].fillna(method='ffill').fillna(method='bfill')
                
#                 features_list.extend([x.values, y.values])
#                 feature_names.extend([f'{obj_name}_x', f'{obj_name}_y'])
        
#         # 2. Movement features for hands (ENHANCED for better action discrimination)
#         hand_objects = ['RRA-right', 'RRA-left', 'LRA-left']
#         for hand in hand_objects:
#             if f'{hand}_x' in feature_names:
#                 x_idx = feature_names.index(f'{hand}_x')
#                 y_idx = feature_names.index(f'{hand}_y')
                
#                 hand_x = pd.Series(features_list[x_idx])
#                 hand_y = pd.Series(features_list[y_idx])
                
#                 # Velocity (instantaneous and smoothed)
#                 vel_x = hand_x.diff()
#                 vel_y = hand_y.diff()
#                 velocity = np.sqrt(vel_x**2 + vel_y**2)
                
#                 # Acceleration
#                 accel = velocity.diff()
                
#                 # ENHANCED: Add longer-term movement statistics
#                 features_list.extend([
#                     velocity.values,
#                     self.safe_rolling(velocity, self.window_size, 'mean').values,
#                     self.safe_rolling(velocity, self.window_size, 'std').values,
#                     self.safe_rolling(velocity, self.window_size * 2, 'mean').values,  # Longer window
#                     accel.values,
#                     self.safe_rolling(accel, self.window_size, 'mean').values,
#                 ])
#                 feature_names.extend([
#                     f'{hand}_velocity',
#                     f'{hand}_velocity_mean_short',
#                     f'{hand}_velocity_std',
#                     f'{hand}_velocity_mean_long',
#                     f'{hand}_acceleration',
#                     f'{hand}_acceleration_mean',
#                 ])
        
#         # 3. Distance features between key points (CRITICAL for action detection)
#         # Distance between RRA grippers
#         if 'RRA-right_x' in feature_names and 'RRA-left_x' in feature_names:
#             rr_x_idx = feature_names.index('RRA-right_x')
#             rr_y_idx = feature_names.index('RRA-right_y')
#             rl_x_idx = feature_names.index('RRA-left_x')
#             rl_y_idx = feature_names.index('RRA-left_y')
            
#             rra_right = np.column_stack([features_list[rr_x_idx], features_list[rr_y_idx]])
#             rra_left = np.column_stack([features_list[rl_x_idx], features_list[rl_y_idx]])
#             rra_gripper_distance = np.linalg.norm(rra_right - rra_left, axis=1)
            
#             # Add rate of change for gripper distance (important for grasp detection)
#             gripper_distance_change = pd.Series(rra_gripper_distance).diff()
            
#             features_list.extend([
#                 rra_gripper_distance,
#                 self.safe_rolling(pd.Series(rra_gripper_distance), self.window_size, 'mean').values,
#                 self.safe_rolling(pd.Series(rra_gripper_distance), self.window_size, 'min').values,
#                 gripper_distance_change.values,
#                 self.safe_rolling(gripper_distance_change, self.window_size, 'mean').values,
#             ])
#             feature_names.extend([
#                 'RRA_gripper_distance',
#                 'RRA_gripper_distance_mean',
#                 'RRA_gripper_distance_min',
#                 'RRA_gripper_distance_change',
#                 'RRA_gripper_distance_change_mean',
#             ])
        
#         # 4. Hand-Pen distances (critical for grasping detection)
#         if 'RRA-right_x' in feature_names and 'Pen_x' in feature_names:
#             # Right hand to pen distance
#             rr_x_idx = feature_names.index('RRA-right_x')
#             rr_y_idx = feature_names.index('RRA-right_y')
#             pen_x_idx = feature_names.index('Pen_x')
#             pen_y_idx = feature_names.index('Pen_y')
            
#             rra_right = np.column_stack([features_list[rr_x_idx], features_list[rr_y_idx]])
#             pen_pos = np.column_stack([features_list[pen_x_idx], features_list[pen_y_idx]])
#             rra_pen_distance = np.linalg.norm(rra_right - pen_pos, axis=1)
            
#             # Add rate of change (approaching vs leaving)
#             rra_pen_distance_change = pd.Series(rra_pen_distance).diff()
            
#             features_list.extend([
#                 rra_pen_distance,
#                 self.safe_rolling(pd.Series(rra_pen_distance), self.window_size, 'mean').values,
#                 self.safe_rolling(pd.Series(rra_pen_distance), self.window_size, 'min').values,
#                 rra_pen_distance_change.values,
#             ])
#             feature_names.extend([
#                 'RRA_Pen_distance',
#                 'RRA_Pen_distance_mean',
#                 'RRA_Pen_distance_min',
#                 'RRA_Pen_distance_change',
#             ])
        
#         # 5. Left hand to pen distance
#         if 'LRA-left_x' in feature_names and 'Pen_x' in feature_names:
#             lr_x_idx = feature_names.index('LRA-left_x')
#             lr_y_idx = feature_names.index('LRA-left_y')
#             pen_x_idx = feature_names.index('Pen_x')
#             pen_y_idx = feature_names.index('Pen_y')
            
#             lra_left = np.column_stack([features_list[lr_x_idx], features_list[lr_y_idx]])
#             pen_pos = np.column_stack([features_list[pen_x_idx], features_list[pen_y_idx]])
#             lra_pen_distance = np.linalg.norm(lra_left - pen_pos, axis=1)
            
#             lra_pen_distance_change = pd.Series(lra_pen_distance).diff()
            
#             features_list.extend([
#                 lra_pen_distance,
#                 lra_pen_distance_change.values,
#             ])
#             feature_names.extend([
#                 'LRA_Pen_distance',
#                 'LRA_Pen_distance_change',
#             ])
        
#         # 6. Inter-hand distance (for handover detection)
#         if 'RRA-right_x' in feature_names and 'LRA-left_x' in feature_names:
#             rr_x_idx = feature_names.index('RRA-right_x')
#             rr_y_idx = feature_names.index('RRA-right_y')
#             lr_x_idx = feature_names.index('LRA-left_x')
#             lr_y_idx = feature_names.index('LRA-left_y')
            
#             rra_right = np.column_stack([features_list[rr_x_idx], features_list[rr_y_idx]])
#             lra_left = np.column_stack([features_list[lr_x_idx], features_list[lr_y_idx]])
#             hand_distance = np.linalg.norm(rra_right - lra_left, axis=1)
            
#             hand_distance_change = pd.Series(hand_distance).diff()
            
#             features_list.extend([
#                 hand_distance,
#                 self.safe_rolling(pd.Series(hand_distance), self.window_size, 'mean').values,
#                 hand_distance_change.values,
#             ])
#             feature_names.extend([
#                 'inter_hand_distance',
#                 'inter_hand_distance_mean',
#                 'inter_hand_distance_change',
#             ])
        
#         # 7. Gripper Closure Ratio for RRA (ENHANCED)
#         if 'RRA_gripper_distance' in feature_names:
#             gripper_dist_idx = feature_names.index('RRA_gripper_distance')
#             gripper_distances = features_list[gripper_dist_idx]
            
#             gcr_values = []
#             for i in range(len(gripper_distances)):
#                 if i < self.window_size:
#                     window_data = gripper_distances[:i+1]
#                 else:
#                     window_data = gripper_distances[i-self.window_size:i+1]
                
#                 d_max = np.max(window_data) if len(window_data) > 0 else 1
#                 d_min = np.min(window_data) if len(window_data) > 0 else 0
#                 d_current = gripper_distances[i]
                
#                 if (d_max - d_min) > 0:
#                     gcr = (d_max - d_current) / (d_max - d_min)
#                 else:
#                     gcr = 0
#                 gcr_values.append(gcr)
            
#             features_list.append(gcr_values)
#             feature_names.append('RRA_GCR')
        
#         # 8. Frame and time features (normalized)
#         timestamp_normalized = (df['timestamp'] - df['timestamp'].min()) / (df['timestamp'].max() - df['timestamp'].min() + 1e-6)
        
#         features_list.extend([
#             df['frame_no'].values / len(df),
#             timestamp_normalized.values,
#             df['timestamp'].diff().fillna(0).values,
#         ])
#         feature_names.extend([
#             'frame_no_normalized',
#             'timestamp_normalized', 
#             'time_delta'
#         ])
        
#         # Create the features DataFrame
#         print(f"Creating features DataFrame with {len(features_list)} features...")
#         features_df = pd.DataFrame(np.array(features_list).T, columns=feature_names, index=df.index)
        
#         # Fill any remaining NaN values
#         features_df = features_df.fillna(method='ffill').fillna(method='bfill').fillna(0)
        
#         return features_df

# def prepare_data_for_training(df, label_column='actions'):
#     """Prepare features and labels for training with robust handling"""
#     feature_engineer = HandActionFeatureEngineer(window_size=10)
    
#     # Extract features
#     features_df = feature_engineer.extract_enhanced_features(df)
    
#     # Merge with labels
#     merged_df = pd.concat([features_df, df[[label_column]]], axis=1)
    
#     # Remove any remaining NaN values
#     initial_rows = len(merged_df)
#     merged_df = merged_df.replace([np.inf, -np.inf], np.nan).dropna()
#     final_rows = len(merged_df)
    
#     print(f"Removed {initial_rows - final_rows} rows with NaN/Inf values")
#     print(f"Final dataset shape: {merged_df.shape}")
    
#     # Separate features and labels
#     X = merged_df.drop(columns=[label_column])
#     y = merged_df[label_column]
    
#     return X, y, merged_df

# def select_important_features(X, y, threshold=0.01):
#     """Select only important features based on initial model training"""
#     print("\n=== Feature Selection ===")
    
#     label_encoder = LabelEncoder()
#     y_encoded = label_encoder.fit_transform(y)
    
#     # Quick RF model for feature importance
#     rf = RandomForestClassifier(n_estimators=50, random_state=42, max_depth=5, n_jobs=-1)
#     rf.fit(X, y_encoded)
    
#     # Get feature importances
#     importances = pd.DataFrame({
#         'feature': X.columns,
#         'importance': rf.feature_importances_
#     }).sort_values('importance', ascending=False)
    
#     # Select features above threshold
#     selected_features = importances[importances['importance'] >= threshold]['feature'].tolist()
    
#     print(f"Original features: {len(X.columns)}")
#     print(f"Selected features: {len(selected_features)}")
#     print(f"\nTop 15 features:")
#     print(importances.head(15).to_string(index=False))
    
#     return X[selected_features], selected_features

# def cross_validate_model(X, y, n_splits=5):
#     """Perform cross-validation to check generalization"""
#     print("\n=== Cross-Validation ===")
    
#     label_encoder = LabelEncoder()
#     y_encoded = label_encoder.fit_transform(y)
    
#     scaler = StandardScaler()
#     X_scaled = scaler.fit_transform(X)
    
#     # Model with proper regularization for generalization
#     model = xgb.XGBClassifier(
#         n_estimators=120,
#         max_depth=5,
#         learning_rate=0.08,
#         subsample=0.75,
#         colsample_bytree=0.75,
#         colsample_bylevel=0.75,
#         colsample_bynode=0.75,
#         min_child_weight=3,
#         gamma=0.05,
#         reg_alpha=0.3,
#         reg_lambda=0.8,
#         random_state=42,
#         n_jobs=-1
#     )
    
#     skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
#     cv_scores = cross_val_score(model, X_scaled, y_encoded, cv=skf, scoring='accuracy', n_jobs=-1)
    
#     print(f"CV Scores: {cv_scores}")
#     print(f"Mean CV Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
    
#     if cv_scores.std() > 0.1:
#         print("⚠️  WARNING: High variance in CV scores indicates potential overfitting!")
#     else:
#         print("✅ Low variance in CV scores - good generalization expected")
    
#     return cv_scores

# def train_xgboost_model(X, y):
#     """Train XGBoost classifier optimized for temporal stability"""
    
#     # Encode labels
#     label_encoder = LabelEncoder()
#     y_encoded = label_encoder.fit_transform(y)
    
#     print(f"\nClasses: {label_encoder.classes_}")
#     print(f"Class distribution: {pd.Series(y_encoded).value_counts().sort_index()}")
    
#     # Calculate class weights for imbalanced data
#     class_counts = pd.Series(y_encoded).value_counts().sort_index()
#     class_weights = len(y_encoded) / (len(class_counts) * class_counts)
#     weight_dict = dict(enumerate(class_weights))
#     sample_weights = np.array([weight_dict[cls] for cls in y_encoded])
    
#     # Split data with stratification
#     X_train, X_test, y_train, y_test, weights_train, weights_test = train_test_split(
#         X, y_encoded, sample_weights, test_size=0.2, random_state=42, stratify=y_encoded
#     )
    
#     print(f"Training set: {X_train.shape}, Test set: {X_test.shape}")
    
#     # Scale features
#     scaler = StandardScaler()
#     X_train_scaled = scaler.fit_transform(X_train)
#     X_test_scaled = scaler.transform(X_test)
    
#     # XGBoost classifier - Balanced between accuracy and generalization
#     model = xgb.XGBClassifier(
#         n_estimators=120,           # Moderate number
#         max_depth=5,                # Moderate depth - captures patterns without overfitting
#         learning_rate=0.08,         # Moderate learning rate
#         subsample=0.75,             # Moderate row sampling
#         colsample_bytree=0.75,      # Moderate feature sampling
#         colsample_bylevel=0.75,     # Sample features at each tree level
#         colsample_bynode=0.75,      # Sample features at each node
#         min_child_weight=3,         # Moderate - prevents overfitting to rare cases
#         gamma=0.05,                 # Moderate loss reduction requirement
#         reg_alpha=0.3,              # Moderate L1 regularization
#         reg_lambda=0.8,             # Moderate L2 regularization
#         scale_pos_weight=1,
#         random_state=42,
#         n_jobs=-1
#     )
    
#     # Train model with sample weights and early stopping
#     eval_set = [(X_train_scaled, y_train), (X_test_scaled, y_test)]
    
#     print("\nTraining XGBoost model optimized for temporal stability...")
#     model.fit(
#         X_train_scaled, y_train, 
#         sample_weight=weights_train,
#         eval_set=eval_set,
#         verbose=False
#     )
    
#     # Predictions
#     y_pred = model.predict(X_test_scaled)
    
#     # Check for overfitting
#     train_accuracy = accuracy_score(y_train, model.predict(X_train_scaled))
#     test_accuracy = accuracy_score(y_test, y_pred)
    
#     print(f"\nTrain Accuracy: {train_accuracy:.4f}")
#     print(f"Test Accuracy: {test_accuracy:.4f}")
#     print(f"Difference: {abs(train_accuracy - test_accuracy):.4f}")
    
#     if abs(train_accuracy - test_accuracy) > 0.1:
#         print("⚠️  WARNING: Large train-test gap indicates overfitting!")
#     else:
#         print("✅ Train-test gap is acceptable - good generalization")
    
#     return model, scaler, label_encoder, X_test_scaled, y_test, y_pred

# def evaluate_model(model, X_test, y_test, y_pred, label_encoder, feature_names):
#     """Comprehensive model evaluation"""
    
#     accuracy = accuracy_score(y_test, y_pred)
#     print("\n=== Model Evaluation ===")
#     print(f"Test Accuracy: {accuracy:.4f}")
#     print("\nClassification Report:")
#     print(classification_report(y_test, y_pred, target_names=[str(cls) for cls in label_encoder.classes_]))
    
#     # Feature importance
#     feature_importance = pd.DataFrame({
#         'feature': feature_names,
#         'importance': model.feature_importances_
#     }).sort_values('importance', ascending=False)
    
#     print("\nTop 20 Most Important Features:")
#     print(feature_importance.head(20).to_string(index=False))
    
#     # Plot feature importance
#     plt.figure(figsize=(12, 8))
#     top_n = min(20, len(feature_importance))
#     plt.barh(feature_importance['feature'][:top_n], feature_importance['importance'][:top_n])
#     plt.xlabel('Feature Importance')
#     plt.title(f'Top {top_n} Feature Importances')
#     plt.gca().invert_yaxis()
#     plt.tight_layout()
#     plt.savefig('feature_importance.png', dpi=300, bbox_inches='tight')
#     plt.show()
    
#     # Confusion matrix
#     plt.figure(figsize=(12, 10))
#     cm = confusion_matrix(y_test, y_pred)
#     sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
#                 xticklabels=label_encoder.classes_,
#                 yticklabels=label_encoder.classes_)
#     plt.title('Confusion Matrix')
#     plt.ylabel('True Label')
#     plt.xlabel('Predicted Label')
#     plt.xticks(rotation=45, ha='right')
#     plt.yticks(rotation=0)
#     plt.tight_layout()
#     plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
#     plt.show()
    
#     return accuracy

# def analyze_labels(df):
#     """Analyze the label distribution and types"""
#     print("\n=== Label Analysis ===")
#     print(f"Total frames: {len(df)}")
#     print(f"Label distribution:")
#     print(df['actions'].value_counts().sort_index())
    
#     label_map = {
#         0: "Both Idle",
#         10: "Left hand Moving empty", 
#         11: "Right hand Moving empty",
#         20: "Left hand Grasping",
#         21: "Right hand Grasping",
#         30: "Left hand Moving with object grasped",
#         31: "Right hand Moving with object grasped",
#         40: "Left hand leaving the object",
#         41: "Right hand leaving the object",
#         50: "Left hand passing to right hand",
#         51: "Right hand receiving from left hand", 
#         52: "Right hand passing to left hand",
#         53: "Left hand receiving from right hand"
#     }
    
#     print("\nLabel meanings in dataset:")
#     for label_code, meaning in label_map.items():
#         if label_code in df['actions'].values:
#             count = (df['actions'] == label_code).sum()
#             percentage = (count / len(df)) * 100
#             print(f"  {label_code}: {meaning} (count: {count}, {percentage:.1f}%)")

# def load_data(file_path):
#     """Load data from CSV file"""
#     try:
#         if file_path.endswith('.csv'):
#             df = pd.read_csv(file_path)
#         else:
#             raise ValueError("Unsupported file format. Use .csv")
        
#         print(f"Data loaded successfully: {df.shape}")
#         return df
#     except Exception as e:
#         print(f"Error loading data: {e}")
#         return None

# # Main execution
# def main():
#     print("=" * 70)
#     print("ROBOTIC ACTION RECOGNITION - TEMPORAL STABILITY OPTIMIZED")
#     print("=" * 70)
    
#     # Load your data
#     data_path = './outputs/actions.csv'
    
#     if not os.path.exists(data_path):
#         print(f"File not found: {data_path}")
#         return
    
#     df = load_data(data_path)
#     if df is None:
#         return
    
#     # Analyze the labels first
#     analyze_labels(df)
    
#     # Prepare data
#     print("\n" + "=" * 70)
#     print("STEP 1: FEATURE ENGINEERING")
#     print("=" * 70)
#     X, y, processed_df = prepare_data_for_training(df)
    
#     if len(X) == 0:
#         print("ERROR: No data remaining after preprocessing!")
#         return
    
#     print(f"\nFinal features shape: {X.shape}")
#     print(f"Labels distribution:\n{y.value_counts().sort_index()}")
    
#     # Train model if we have enough data
#     if len(X) > 100 and len(y.unique()) > 1:
        
#         # STEP 2: Feature Selection
#         print("\n" + "=" * 70)
#         print("STEP 2: FEATURE SELECTION")
#         print("=" * 70)
#         X_selected, selected_features = select_important_features(X, y, threshold=0.01)
        
#         # STEP 3: Cross-Validation
#         print("\n" + "=" * 70)
#         print("STEP 3: CROSS-VALIDATION")
#         print("=" * 70)
#         cv_scores = cross_validate_model(X_selected, y)
        
#         # STEP 4: Train Final Model
#         print("\n" + "=" * 70)
#         print("STEP 4: TRAINING FINAL MODEL")
#         print("=" * 70)
#         model, scaler, label_encoder, X_test, y_test, y_pred = train_xgboost_model(X_selected, y)
        
#         # STEP 5: Evaluate Model
#         print("\n" + "=" * 70)
#         print("STEP 5: MODEL EVALUATION")
#         print("=" * 70)
#         accuracy = evaluate_model(model, X_test, y_test, y_pred, label_encoder, selected_features)
        
#         # STEP 6: Save Model and Artifacts
#         print("\n" + "=" * 70)
#         print("STEP 6: SAVING MODEL AND ARTIFACTS")
#         print("=" * 70)
        
#         joblib.dump(model, 'hand_action_xgboost_model.pkl')
#         joblib.dump(scaler, 'feature_scaler.pkl')
#         joblib.dump(label_encoder, 'label_encoder.pkl')
#         joblib.dump(selected_features, 'selected_features.pkl')
        
#         print("✅ Model saved: hand_action_xgboost_model.pkl")
#         print("✅ Scaler saved: feature_scaler.pkl")
#         print("✅ Label encoder saved: label_encoder.pkl")
#         print("✅ Selected features saved: selected_features.pkl")
        
#         # Final Summary
#         print("\n" + "=" * 70)
#         print("TRAINING SUMMARY")
#         print("=" * 70)
#         print(f"✅ Test Accuracy: {accuracy:.2%}")
#         print(f"✅ CV Mean Accuracy: {cv_scores.mean():.2%} (+/- {cv_scores.std() * 2:.2%})")
#         print(f"✅ Total Features: {len(selected_features)}")
#         print(f"✅ Classes: {len(label_encoder.classes_)}")
#         print("\nModel is ready for inference with temporal smoothing!")
#         print("=" * 70)
        
#     else:
#         print(f"Insufficient data for training. Got {len(X)} samples and {len(y.unique())} classes.")

# if __name__ == "__main__":
#     main()

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb
import matplotlib.pyplot as plt
import seaborn as sns
import os
from scipy import stats
from scipy.ndimage import uniform_filter1d
import joblib

class HandActionFeatureEngineer:
    def __init__(self, window_size=10):
        self.window_size = window_size
        
    def safe_rolling(self, series, window, operation='mean'):
        """Safe rolling operation that handles NaN values"""
        if operation == 'mean':
            return series.rolling(window, min_periods=1).mean()
        elif operation == 'std':
            return series.rolling(window, min_periods=1).std()
        elif operation == 'min':
            return series.rolling(window, min_periods=1).min()
        elif operation == 'max':
            return series.rolling(window, min_periods=1).max()
        elif operation == 'median':
            return series.rolling(window, min_periods=1).median()
    
    def normalize_features_by_video_scale(self, df):
        """Normalize features relative to video dimensions and object scales"""
        print("Normalizing features by video scale...")
        
        df = df.copy()
        
        # Calculate video frame dimensions from object positions
        all_x_coords = []
        all_y_coords = []
        
        for col in df.columns:
            if '_x_center' in col:
                all_x_coords.extend(df[col].dropna().values)
            elif '_y_center' in col:
                all_y_coords.extend(df[col].dropna().values)
        
        if len(all_x_coords) > 0 and len(all_y_coords) > 0:
            # Use percentiles to avoid outliers
            frame_width = np.percentile(all_x_coords, 95) - np.percentile(all_x_coords, 5)
            frame_height = np.percentile(all_y_coords, 95) - np.percentile(all_y_coords, 5)
            
            # Avoid division by zero
            frame_width = max(frame_width, 1.0)
            frame_height = max(frame_height, 1.0)
            
            print(f"  Estimated frame dimensions: {frame_width:.1f} x {frame_height:.1f}")
            
            # Normalize all position features
            for col in df.columns:
                if '_x_center' in col:
                    df[col] = df[col] / frame_width
                elif '_y_center' in col:
                    df[col] = df[col] / frame_height
        
        return df
    
    def smooth_coordinates(self, df, sigma=2):
        """Apply Gaussian smoothing to raw coordinates to reduce noise"""
        print(f"Applying Gaussian smoothing (sigma={sigma}) to coordinates...")
        df = df.copy()
        
        for col in df.columns:
            if '_x_center' in col or '_y_center' in col:
                # Apply uniform filter for smoothing
                values = df[col].values
                # Fill NaN with forward/backward fill before smoothing
                filled_values = pd.Series(values).fillna(method='ffill').fillna(method='bfill').values
                smoothed = uniform_filter1d(filled_values, size=sigma, mode='nearest')
                df[col] = smoothed
        
        return df
        
    def extract_enhanced_features(self, df):
        """Extract features with better NaN handling, normalization, and action-specific features"""
        features_list = []
        feature_names = []
        
        print("Analyzing data structure...")
        
        # First smooth the raw coordinates
        df = self.smooth_coordinates(df.copy(), sigma=3)
        
        # Normalize by video scale
        df = self.normalize_features_by_video_scale(df.copy())
        
        # Identify the key objects from your data
        key_objects = {
            'RRA-right': ('object_2_x_center', 'object_2_y_center'),
            'RRA-left': ('object_3_x_center', 'object_3_y_center'), 
            'LRA-left': ('object_4_x_center', 'object_4_y_center'),
            'Pen': ('object_5_x_center', 'object_5_y_center'),
            'Pen_holder': ('object_1_x_center', 'object_1_y_center')
        }
        
        # 1. Basic position features for key objects
        for obj_name, (x_col, y_col) in key_objects.items():
            if x_col in df.columns and y_col in df.columns:
                x = df[x_col].fillna(method='ffill').fillna(method='bfill')
                y = df[y_col].fillna(method='ffill').fillna(method='bfill')
                
                features_list.extend([x.values, y.values])
                feature_names.extend([f'{obj_name}_x', f'{obj_name}_y'])
        
        # 2. ENHANCED Movement features with multiple time scales
        hand_objects = ['RRA-right', 'RRA-left', 'LRA-left']
        for hand in hand_objects:
            if f'{hand}_x' in feature_names:
                x_idx = feature_names.index(f'{hand}_x')
                y_idx = feature_names.index(f'{hand}_y')
                
                hand_x = pd.Series(features_list[x_idx])
                hand_y = pd.Series(features_list[y_idx])
                
                # Velocity (multiple time scales)
                vel_x = hand_x.diff()
                vel_y = hand_y.diff()
                velocity = np.sqrt(vel_x**2 + vel_y**2)
                
                # Acceleration
                accel = velocity.diff()
                
                # Jerk (rate of change of acceleration) - important for detecting action transitions
                jerk = accel.diff()
                
                # MULTI-SCALE temporal features
                features_list.extend([
                    velocity.values,
                    self.safe_rolling(velocity, 5, 'mean').values,      # Short-term avg
                    self.safe_rolling(velocity, 10, 'mean').values,     # Medium-term avg
                    self.safe_rolling(velocity, 20, 'mean').values,     # Long-term avg
                    self.safe_rolling(velocity, 10, 'std').values,      # Velocity variability
                    self.safe_rolling(velocity, 10, 'median').values,   # Median velocity (robust to outliers)
                    accel.values,
                    self.safe_rolling(accel, 10, 'mean').values,
                    self.safe_rolling(accel, 10, 'std').values,
                    jerk.values,                                         # NEW: Jerk
                    self.safe_rolling(jerk, 10, 'mean').values,         # NEW: Jerk smoothed
                ])
                feature_names.extend([
                    f'{hand}_velocity',
                    f'{hand}_velocity_mean_5',
                    f'{hand}_velocity_mean_10',
                    f'{hand}_velocity_mean_20',
                    f'{hand}_velocity_std',
                    f'{hand}_velocity_median',
                    f'{hand}_acceleration',
                    f'{hand}_acceleration_mean',
                    f'{hand}_acceleration_std',
                    f'{hand}_jerk',
                    f'{hand}_jerk_mean',
                ])
        
        # 3. ENHANCED Distance features (CRITICAL for action detection)
        # Distance between RRA grippers
        if 'RRA-right_x' in feature_names and 'RRA-left_x' in feature_names:
            rr_x_idx = feature_names.index('RRA-right_x')
            rr_y_idx = feature_names.index('RRA-right_y')
            rl_x_idx = feature_names.index('RRA-left_x')
            rl_y_idx = feature_names.index('RRA-left_y')
            
            rra_right = np.column_stack([features_list[rr_x_idx], features_list[rr_y_idx]])
            rra_left = np.column_stack([features_list[rl_x_idx], features_list[rl_y_idx]])
            rra_gripper_distance = np.linalg.norm(rra_right - rra_left, axis=1)
            
            # Rate of change for gripper distance (CRITICAL for grasp detection)
            gripper_distance_change = pd.Series(rra_gripper_distance).diff()
            gripper_distance_accel = gripper_distance_change.diff()  # NEW: acceleration of gripper closing
            
            features_list.extend([
                rra_gripper_distance,
                self.safe_rolling(pd.Series(rra_gripper_distance), 5, 'mean').values,
                self.safe_rolling(pd.Series(rra_gripper_distance), 10, 'mean').values,
                self.safe_rolling(pd.Series(rra_gripper_distance), 10, 'min').values,
                self.safe_rolling(pd.Series(rra_gripper_distance), 10, 'std').values,  # NEW: variability
                gripper_distance_change.values,
                self.safe_rolling(gripper_distance_change, 5, 'mean').values,
                self.safe_rolling(gripper_distance_change, 10, 'mean').values,
                gripper_distance_accel.values,  # NEW
            ])
            feature_names.extend([
                'RRA_gripper_distance',
                'RRA_gripper_distance_mean_5',
                'RRA_gripper_distance_mean_10',
                'RRA_gripper_distance_min',
                'RRA_gripper_distance_std',
                'RRA_gripper_distance_change',
                'RRA_gripper_distance_change_mean_5',
                'RRA_gripper_distance_change_mean_10',
                'RRA_gripper_distance_change_accel',
            ])
        
        # 4. ENHANCED Hand-Object interaction features
        if 'RRA-right_x' in feature_names and 'Pen_x' in feature_names:
            rr_x_idx = feature_names.index('RRA-right_x')
            rr_y_idx = feature_names.index('RRA-right_y')
            pen_x_idx = feature_names.index('Pen_x')
            pen_y_idx = feature_names.index('Pen_y')
            holder_x_idx = feature_names.index('Pen_holder_x')
            holder_y_idx = feature_names.index('Pen_holder_y')
            
            rra_right = np.column_stack([features_list[rr_x_idx], features_list[rr_y_idx]])
            pen_pos = np.column_stack([features_list[pen_x_idx], features_list[pen_y_idx]])
            holder_pos = np.column_stack([features_list[holder_x_idx], features_list[holder_y_idx]])
            
            # RRA to Pen
            rra_pen_distance = np.linalg.norm(rra_right - pen_pos, axis=1)
            rra_pen_distance_change = pd.Series(rra_pen_distance).diff()
            rra_pen_distance_accel = rra_pen_distance_change.diff()
            
            # RRA to Holder
            rra_holder_distance = np.linalg.norm(rra_right - holder_pos, axis=1)
            rra_holder_distance_change = pd.Series(rra_holder_distance).diff()
            
            # Pen to Holder (detect placement)
            pen_holder_distance = np.linalg.norm(pen_pos - holder_pos, axis=1)
            pen_holder_distance_change = pd.Series(pen_holder_distance).diff()
            
            features_list.extend([
                rra_pen_distance,
                self.safe_rolling(pd.Series(rra_pen_distance), 5, 'mean').values,
                self.safe_rolling(pd.Series(rra_pen_distance), 10, 'mean').values,
                self.safe_rolling(pd.Series(rra_pen_distance), 10, 'min').values,
                rra_pen_distance_change.values,
                self.safe_rolling(rra_pen_distance_change, 5, 'mean').values,
                rra_pen_distance_accel.values,  # NEW
                rra_holder_distance,  # NEW
                rra_holder_distance_change.values,  # NEW
                pen_holder_distance,  # NEW: Critical for detecting placement
                pen_holder_distance_change.values,  # NEW
            ])
            feature_names.extend([
                'RRA_Pen_distance',
                'RRA_Pen_distance_mean_5',
                'RRA_Pen_distance_mean_10',
                'RRA_Pen_distance_min',
                'RRA_Pen_distance_change',
                'RRA_Pen_distance_change_mean_5',
                'RRA_Pen_distance_change_accel',
                'RRA_Holder_distance',
                'RRA_Holder_distance_change',
                'Pen_Holder_distance',
                'Pen_Holder_distance_change',
            ])
        
        # 5. Left hand features (similar pattern)
        if 'LRA-left_x' in feature_names and 'Pen_x' in feature_names:
            lr_x_idx = feature_names.index('LRA-left_x')
            lr_y_idx = feature_names.index('LRA-left_y')
            pen_x_idx = feature_names.index('Pen_x')
            pen_y_idx = feature_names.index('Pen_y')
            
            lra_left = np.column_stack([features_list[lr_x_idx], features_list[lr_y_idx]])
            pen_pos = np.column_stack([features_list[pen_x_idx], features_list[pen_y_idx]])
            lra_pen_distance = np.linalg.norm(lra_left - pen_pos, axis=1)
            
            lra_pen_distance_change = pd.Series(lra_pen_distance).diff()
            
            features_list.extend([
                lra_pen_distance,
                self.safe_rolling(pd.Series(lra_pen_distance), 10, 'mean').values,
                lra_pen_distance_change.values,
                self.safe_rolling(lra_pen_distance_change, 5, 'mean').values,
            ])
            feature_names.extend([
                'LRA_Pen_distance',
                'LRA_Pen_distance_mean',
                'LRA_Pen_distance_change',
                'LRA_Pen_distance_change_mean',
            ])
        
        # 6. Inter-hand coordination features (for handover detection)
        if 'RRA-right_x' in feature_names and 'LRA-left_x' in feature_names:
            rr_x_idx = feature_names.index('RRA-right_x')
            rr_y_idx = feature_names.index('RRA-right_y')
            lr_x_idx = feature_names.index('LRA-left_x')
            lr_y_idx = feature_names.index('LRA-left_y')
            
            rra_right = np.column_stack([features_list[rr_x_idx], features_list[rr_y_idx]])
            lra_left = np.column_stack([features_list[lr_x_idx], features_list[lr_y_idx]])
            hand_distance = np.linalg.norm(rra_right - lra_left, axis=1)
            
            hand_distance_change = pd.Series(hand_distance).diff()
            hand_distance_accel = hand_distance_change.diff()
            
            features_list.extend([
                hand_distance,
                self.safe_rolling(pd.Series(hand_distance), 5, 'mean').values,
                self.safe_rolling(pd.Series(hand_distance), 10, 'mean').values,
                self.safe_rolling(pd.Series(hand_distance), 10, 'min').values,
                hand_distance_change.values,
                self.safe_rolling(hand_distance_change, 5, 'mean').values,
                hand_distance_accel.values,  # NEW
            ])
            feature_names.extend([
                'inter_hand_distance',
                'inter_hand_distance_mean_5',
                'inter_hand_distance_mean_10',
                'inter_hand_distance_min',
                'inter_hand_distance_change',
                'inter_hand_distance_change_mean',
                'inter_hand_distance_change_accel',
            ])
        
        # 7. ENHANCED Gripper Closure Ratio for RRA
        if 'RRA_gripper_distance' in feature_names:
            gripper_dist_idx = feature_names.index('RRA_gripper_distance')
            gripper_distances = features_list[gripper_dist_idx]
            
            gcr_values = []
            gcr_rate_values = []
            prev_gcr = 0
            
            for i in range(len(gripper_distances)):
                if i < self.window_size:
                    window_data = gripper_distances[:i+1]
                else:
                    window_data = gripper_distances[i-self.window_size:i+1]
                
                d_max = np.max(window_data) if len(window_data) > 0 else 1
                d_min = np.min(window_data) if len(window_data) > 0 else 0
                d_current = gripper_distances[i]
                
                if (d_max - d_min) > 0:
                    gcr = (d_max - d_current) / (d_max - d_min)
                else:
                    gcr = 0
                gcr_values.append(gcr)
                
                # Rate of change of GCR
                gcr_rate = gcr - prev_gcr
                gcr_rate_values.append(gcr_rate)
                prev_gcr = gcr
            
            features_list.extend([
                gcr_values,
                self.safe_rolling(pd.Series(gcr_values), 5, 'mean').values,
                gcr_rate_values,  # NEW: Rate of gripper closing
            ])
            feature_names.extend([
                'RRA_GCR',
                'RRA_GCR_mean',
                'RRA_GCR_rate',
            ])
        
        # 8. Action state features (binary indicators)
        # These help the model learn action transitions better
        if 'RRA_gripper_distance' in feature_names:
            gripper_dist_idx = feature_names.index('RRA_gripper_distance')
            gripper_distances = features_list[gripper_dist_idx]
            
            # Binary: Is gripper closing? (distance decreasing)
            gripper_change_idx = feature_names.index('RRA_gripper_distance_change')
            is_closing = (np.array(features_list[gripper_change_idx]) < -0.001).astype(float)
            is_opening = (np.array(features_list[gripper_change_idx]) > 0.001).astype(float)
            is_stable = ((np.abs(np.array(features_list[gripper_change_idx])) <= 0.001)).astype(float)
            
            features_list.extend([
                is_closing,
                is_opening,
                is_stable,
            ])
            feature_names.extend([
                'gripper_is_closing',
                'gripper_is_opening',
                'gripper_is_stable',
            ])
        
        # 9. Velocity magnitude bins (helps with action classification)
        for hand in ['RRA-right', 'RRA-left', 'LRA-left']:
            if f'{hand}_velocity' in feature_names:
                vel_idx = feature_names.index(f'{hand}_velocity')
                velocity = np.array(features_list[vel_idx])
                
                # Binary features for velocity ranges
                is_stationary = (velocity < 0.01).astype(float)
                is_slow = ((velocity >= 0.01) & (velocity < 0.05)).astype(float)
                is_fast = (velocity >= 0.05).astype(float)
                
                features_list.extend([
                    is_stationary,
                    is_slow,
                    is_fast,
                ])
                feature_names.extend([
                    f'{hand}_is_stationary',
                    f'{hand}_is_slow',
                    f'{hand}_is_fast',
                ])
        
        # 10. Frame and time features (normalized)
        timestamp_normalized = (df['timestamp'] - df['timestamp'].min()) / (df['timestamp'].max() - df['timestamp'].min() + 1e-6)
        
        features_list.extend([
            df['frame_no'].values / len(df),
            timestamp_normalized.values,
            df['timestamp'].diff().fillna(0).values,
        ])
        feature_names.extend([
            'frame_no_normalized',
            'timestamp_normalized', 
            'time_delta'
        ])
        
        # Create the features DataFrame
        print(f"Creating features DataFrame with {len(features_list)} features...")
        features_df = pd.DataFrame(np.array(features_list).T, columns=feature_names, index=df.index)
        
        # Fill any remaining NaN values
        features_df = features_df.fillna(method='ffill').fillna(method='bfill').fillna(0)
        
        return features_df

def prepare_data_for_training(df, label_column='actions'):
    """Prepare features and labels for training with robust handling"""
    feature_engineer = HandActionFeatureEngineer(window_size=10)
    
    # Extract features
    features_df = feature_engineer.extract_enhanced_features(df)
    
    # Merge with labels
    merged_df = pd.concat([features_df, df[[label_column]]], axis=1)
    
    # Remove any remaining NaN values
    initial_rows = len(merged_df)
    merged_df = merged_df.replace([np.inf, -np.inf], np.nan).dropna()
    final_rows = len(merged_df)
    
    print(f"Removed {initial_rows - final_rows} rows with NaN/Inf values")
    print(f"Final dataset shape: {merged_df.shape}")
    
    # Separate features and labels
    X = merged_df.drop(columns=[label_column])
    y = merged_df[label_column]
    
    return X, y, merged_df

def select_important_features(X, y, threshold=0.005):
    """Select only important features - LOWERED threshold for more features"""
    print("\n=== Feature Selection ===")
    
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)
    
    # Quick RF model for feature importance
    rf = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=8, n_jobs=-1)
    rf.fit(X, y_encoded)
    
    # Get feature importances
    importances = pd.DataFrame({
        'feature': X.columns,
        'importance': rf.feature_importances_
    }).sort_values('importance', ascending=False)
    
    # Select features above threshold
    selected_features = importances[importances['importance'] >= threshold]['feature'].tolist()
    
    print(f"Original features: {len(X.columns)}")
    print(f"Selected features: {len(selected_features)}")
    print(f"\nTop 20 features:")
    print(importances.head(20).to_string(index=False))
    
    return X[selected_features], selected_features

def train_xgboost_model(X, y):
    """Train XGBoost classifier with enhanced regularization for stability"""
    
    # Encode labels
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)
    
    print(f"\nClasses: {label_encoder.classes_}")
    print(f"Class distribution: {pd.Series(y_encoded).value_counts().sort_index()}")
    
    # Calculate class weights for imbalanced data
    class_counts = pd.Series(y_encoded).value_counts().sort_index()
    class_weights = len(y_encoded) / (len(class_counts) * class_counts)
    weight_dict = dict(enumerate(class_weights))
    sample_weights = np.array([weight_dict[cls] for cls in y_encoded])
    
    # Split data with stratification
    X_train, X_test, y_train, y_test, weights_train, weights_test = train_test_split(
        X, y_encoded, sample_weights, test_size=0.2, random_state=42, stratify=y_encoded
    )
    
    print(f"Training set: {X_train.shape}, Test set: {X_test.shape}")
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # XGBoost with STRONGER regularization for temporal stability
    model = xgb.XGBClassifier(
        n_estimators=150,           # Increased for better learning
        max_depth=6,                # Slightly deeper for complex patterns
        learning_rate=0.05,         # Lower learning rate for stability
        subsample=0.7,              # More aggressive row sampling
        colsample_bytree=0.7,       # More aggressive feature sampling
        colsample_bylevel=0.7,      
        colsample_bynode=0.7,       
        min_child_weight=5,         # Increased - prevent overfitting to noise
        gamma=0.1,                  # Increased - more pruning
        reg_alpha=0.5,              # Increased L1
        reg_lambda=1.2,             # Increased L2
        scale_pos_weight=1,
        random_state=42,
        n_jobs=-1,
        tree_method='hist',         # Faster and more stable
    )
    
    # Train model with early stopping
    eval_set = [(X_train_scaled, y_train), (X_test_scaled, y_test)]
    
    print("\nTraining XGBoost model with enhanced stability...")
    model.fit(
        X_train_scaled, y_train, 
        sample_weight=weights_train,
        eval_set=eval_set,
        verbose=False
    )
    
    # Predictions
    y_pred = model.predict(X_test_scaled)
    
    # Check for overfitting
    train_accuracy = accuracy_score(y_train, model.predict(X_train_scaled))
    test_accuracy = accuracy_score(y_test, y_pred)
    
    print(f"\nTrain Accuracy: {train_accuracy:.4f}")
    print(f"Test Accuracy: {test_accuracy:.4f}")
    print(f"Difference: {abs(train_accuracy - test_accuracy):.4f}")
    
    if abs(train_accuracy - test_accuracy) > 0.08:
        print("⚠️  WARNING: Some train-test gap detected")
    else:
        print("✅ Good generalization - train-test gap is minimal")
    
    return model, scaler, label_encoder, X_test_scaled, y_test, y_pred

def evaluate_model(model, X_test, y_test, y_pred, label_encoder, feature_names):
    """Comprehensive model evaluation"""
    
    accuracy = accuracy_score(y_test, y_pred)
    print("\n=== Model Evaluation ===")
    print(f"Test Accuracy: {accuracy:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=[str(cls) for cls in label_encoder.classes_]))
    
    # Feature importance
    feature_importance = pd.DataFrame({
        'feature': feature_names,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print("\nTop 25 Most Important Features:")
    print(feature_importance.head(25).to_string(index=False))
    
    # Plot feature importance
    plt.figure(figsize=(12, 10))
    top_n = min(25, len(feature_importance))
    plt.barh(feature_importance['feature'][:top_n], feature_importance['importance'][:top_n])
    plt.xlabel('Feature Importance')
    plt.title(f'Top {top_n} Feature Importances')
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig('feature_importance_optimized.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Confusion matrix
    plt.figure(figsize=(14, 12))
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=label_encoder.classes_,
                yticklabels=label_encoder.classes_)
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig('confusion_matrix_optimized.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    return accuracy

def analyze_labels(df):
    """Analyze the label distribution and types"""
    print("\n=== Label Analysis ===")
    print(f"Total frames: {len(df)}")
    print(f"Label distribution:")
    print(df['actions'].value_counts().sort_index())
    
    label_map = {
        0: "Both Idle",
        10: "Left hand Moving empty", 
        11: "Right hand Moving empty",
        20: "Left hand Grasping",
        21: "Right hand Grasping",
        30: "Left hand Moving with object grasped",
        31: "Right hand Moving with object grasped",
        40: "Left hand leaving the object",
        41: "Right hand leaving the object",
        50: "Left hand passing to right hand",
        51: "Right hand receiving from left hand", 
        52: "Right hand passing to left hand",
        53: "Left hand receiving from right hand"
    }
    
    print("\nLabel meanings in dataset:")
    for label_code, meaning in label_map.items():
        if label_code in df['actions'].values:
            count = (df['actions'] == label_code).sum()
            percentage = (count / len(df)) * 100
            print(f"  {label_code}: {meaning} (count: {count}, {percentage:.1f}%)")

def load_data(file_path):
    """Load data from CSV file"""
    try:
        if file_path.endswith('.csv'):
            df = pd.read_csv(file_path)
        else:
            raise ValueError("Unsupported file format. Use .csv")
        
        print(f"Data loaded successfully: {df.shape}")
        return df
    except Exception as e:
        print(f"Error loading data: {e}")
        return None

def cross_validate_model(X, y, n_splits=5):
    """Perform cross-validation to check generalization"""
    print("\n=== Cross-Validation ===")
    
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Model with proper regularization for generalization
    model = xgb.XGBClassifier(
        n_estimators=150,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.7,
        colsample_bytree=0.7,
        colsample_bylevel=0.7,
        colsample_bynode=0.7,
        min_child_weight=5,
        gamma=0.1,
        reg_alpha=0.5,
        reg_lambda=1.2,
        random_state=42,
        n_jobs=-1,
        tree_method='hist',
    )
    
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    cv_scores = cross_val_score(model, X_scaled, y_encoded, cv=skf, scoring='accuracy', n_jobs=-1)
    
    print(f"CV Scores: {cv_scores}")
    print(f"Mean CV Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
    
    if cv_scores.std() > 0.08:
        print("⚠️  WARNING: Moderate variance in CV scores")
    else:
        print("✅ Low variance in CV scores - good generalization expected")
    
    return cv_scores

# Main execution
def main():
    print("=" * 70)
    print("OPTIMIZED ROBOTIC ACTION RECOGNITION - REDUCED JITTER")
    print("=" * 70)
    
    # Load your data
    data_path = './outputs/actions.csv'
    
    if not os.path.exists(data_path):
        print(f"File not found: {data_path}")
        return
    
    df = load_data(data_path)
    if df is None:
        return
    
    # Analyze the labels first
    analyze_labels(df)
    
    # Prepare data
    print("\n" + "=" * 70)
    print("STEP 1: ENHANCED FEATURE ENGINEERING")
    print("=" * 70)
    X, y, processed_df = prepare_data_for_training(df)
    
    if len(X) == 0:
        print("ERROR: No data remaining after preprocessing!")
        return
    
    print(f"\nFinal features shape: {X.shape}")
    print(f"Labels distribution:\n{y.value_counts().sort_index()}")
    
    # Train model if we have enough data
    if len(X) > 100 and len(y.unique()) > 1:
        
        # STEP 2: Feature Selection
        print("\n" + "=" * 70)
        print("STEP 2: FEATURE SELECTION")
        print("=" * 70)
        X_selected, selected_features = select_important_features(X, y, threshold=0.005)
        
        # STEP 3: Cross-Validation
        print("\n" + "=" * 70)
        print("STEP 3: CROSS-VALIDATION")
        print("=" * 70)
        cv_scores = cross_validate_model(X_selected, y)
        
        # STEP 4: Train Final Model
        print("\n" + "=" * 70)
        print("STEP 4: TRAINING FINAL MODEL")
        print("=" * 70)
        model, scaler, label_encoder, X_test, y_test, y_pred = train_xgboost_model(X_selected, y)
        
        # STEP 5: Evaluate Model
        print("\n" + "=" * 70)
        print("STEP 5: MODEL EVALUATION")
        print("=" * 70)
        accuracy = evaluate_model(model, X_test, y_test, y_pred, label_encoder, selected_features)
        
        # STEP 6: Save Model and Artifacts
        print("\n" + "=" * 70)
        print("STEP 6: SAVING MODEL AND ARTIFACTS")
        print("=" * 70)
        
        joblib.dump(model, 'hand_action_xgboost_model.pkl')
        joblib.dump(scaler, 'feature_scaler.pkl')
        joblib.dump(label_encoder, 'label_encoder.pkl')
        joblib.dump(selected_features, 'selected_features.pkl')
        
        print("✅ Model saved: hand_action_xgboost_model.pkl")
        print("✅ Scaler saved: feature_scaler.pkl")
        print("✅ Label encoder saved: label_encoder.pkl")
        print("✅ Selected features saved: selected_features.pkl")
        
        # Final Summary
        print("\n" + "=" * 70)
        print("TRAINING SUMMARY - OPTIMIZED FOR REDUCED JITTER")
        print("=" * 70)
        print(f"✅ Test Accuracy: {accuracy:.2%}")
        print(f"✅ CV Mean Accuracy: {cv_scores.mean():.2%} (+/- {cv_scores.std() * 2:.2%})")
        print(f"✅ Total Features: {len(selected_features)}")
        print(f"✅ Classes: {len(label_encoder.classes_)}")
        print("\nOPTIMIZATIONS APPLIED:")
        print("  • Gaussian smoothing on raw coordinates")
        print("  • Multi-scale temporal features (5, 10, 20 frames)")
        print("  • Jerk features (rate of acceleration change)")
        print("  • Enhanced gripper closure features")
        print("  • Action state binary indicators")
        print("  • Velocity magnitude bins")
        print("  • Stronger regularization (alpha=0.5, lambda=1.2)")
        print("  • Lower learning rate (0.05) for stability")
        print("\nModel is ready for inference with enhanced temporal smoothing!")
        print("=" * 70)
        
    else:
        print(f"Insufficient data for training. Got {len(X)} samples and {len(y.unique())} classes.")

if __name__ == "__main__":
    main()