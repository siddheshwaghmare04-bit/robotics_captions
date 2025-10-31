import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
import xgboost as xgb

def extract_simple_features(df):
    """
    Extract SIMPLE features that work for both training and inference
    No rolling windows, only frame-to-frame features
    """
    features_list = []
    feature_names = []
    
    print("Extracting simple features...")
    
    # 1. Basic object positions (10 features)
    object_mapping = {
        1: 'Pen_holder',
        2: 'RRA-right', 
        3: 'RRA-left',
        4: 'LRA-left', 
        5: 'Pen'
    }
    
    for obj_idx, obj_name in object_mapping.items():
        x_col = f'object_{obj_idx}_x_center'
        y_col = f'object_{obj_idx}_y_center'
        
        features_list.append(df[x_col].values)
        features_list.append(df[y_col].values)
        feature_names.extend([f'{obj_name}_x', f'{obj_name}_y'])
    
    # 2. Distance features (4 features)
    # RRA gripper distance
    rra_right = df[['object_2_x_center', 'object_2_y_center']].values
    rra_left = df[['object_3_x_center', 'object_3_y_center']].values
    rra_dist = np.linalg.norm(rra_right - rra_left, axis=1)
    features_list.append(rra_dist)
    feature_names.append('RRA_gripper_distance')
    
    # RRA to Pen distance
    pen_pos = df[['object_5_x_center', 'object_5_y_center']].values
    rra_pen_dist = np.linalg.norm(rra_right - pen_pos, axis=1)
    features_list.append(rra_pen_dist)
    feature_names.append('RRA_Pen_distance')
    
    # LRA to Pen distance
    lra_left = df[['object_4_x_center', 'object_4_y_center']].values
    lra_pen_dist = np.linalg.norm(lra_left - pen_pos, axis=1)
    features_list.append(lra_pen_dist)
    feature_names.append('LRA_Pen_distance')
    
    # Inter-hand distance
    hand_dist = np.linalg.norm(rra_right - lra_left, axis=1)
    features_list.append(hand_dist)
    feature_names.append('inter_hand_distance')
    
    # 3. Gripper Closure Ratio (1 feature)
    d_max = rra_dist.max()
    d_min = rra_dist.min()
    gcr = (d_max - rra_dist) / (d_max - d_min)
    features_list.append(gcr)
    feature_names.append('RRA_GCR')
    
    # 4. Simple velocities (6 features) - using diff instead of rolling windows
    for obj_idx, obj_name in object_mapping.items():
        if obj_name in ['RRA-right', 'RRA-left', 'LRA-left']:
            x_col = f'object_{obj_idx}_x_center'
            y_col = f'object_{obj_idx}_y_center'
            
            # Velocity (difference from previous frame)
            x_velocity = df[x_col].diff().fillna(0)
            y_velocity = df[y_col].diff().fillna(0)
            
            features_list.extend([x_velocity.values, y_velocity.values])
            feature_names.extend([f'{obj_name}_x_velocity', f'{obj_name}_y_velocity'])
    
    # 5. Metadata (2 features)
    features_list.extend([
        df['frame_no'].values,
        df['timestamp'].values
    ])
    feature_names.extend(['frame_no', 'timestamp'])
    
    # Create features DataFrame
    features_df = pd.DataFrame(np.array(features_list).T, columns=feature_names, index=df.index)
    features_df = features_df.fillna(0)
    
    print(f"Created {len(feature_names)} simple features: {feature_names}")
    
    return features_df

def retrain_model():
    """Retrain the model with simple features"""
    print("🔄 RETRAINING WITH SIMPLE FEATURES")
    
    # Load your data
    df = pd.read_csv('./outputs/actions.csv')
    print(f"Training data: {df.shape}")
    
    # Extract simple features
    X = extract_simple_features(df)
    y = df['actions']
    
    print(f"Features shape: {X.shape}")
    print(f"Labels distribution:\n{y.value_counts()}")
    
    # Encode labels
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
    )
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Store feature names in scaler for later use
    scaler.feature_names_in_ = X.columns.tolist()
    
    # Train XGBoost
    model = xgb.XGBClassifier(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        random_state=42,
        n_jobs=-1
    )
    
    model.fit(X_train_scaled, y_train)
    
    # Evaluate
    y_pred = model.predict(X_test_scaled)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"✅ New model accuracy: {accuracy:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=[str(cls) for cls in label_encoder.classes_]))
    
    # Save new models
    joblib.dump(model, 'hand_action_xgboost_model_simple.pkl')
    joblib.dump(scaler, 'feature_scaler_simple.pkl')
    joblib.dump(label_encoder, 'label_encoder_simple.pkl')
    
    print("✅ New models saved with '_simple' suffix")
    
    return model, scaler, label_encoder, accuracy

if __name__ == "__main__":
    retrain_model()