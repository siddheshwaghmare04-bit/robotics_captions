import joblib
import pandas as pd
import numpy as np

def diagnose_training_issue():
    print("🔍 DIAGNOSING TRAINING ISSUE")
    print("=" * 50)
    
    # Load the trained components
    try:
        model = joblib.load('hand_action_xgboost_model.pkl')
        scaler = joblib.load('feature_scaler.pkl')
        label_encoder = joblib.load('label_encoder.pkl')
        
        print("✅ Model files loaded successfully")
        
        # Check model info
        print(f"\n📊 MODEL INFO:")
        print(f"Model type: {type(model).__name__}")
        print(f"Number of features expected by model: {model.n_features_in_}")
        
        # Check scaler info
        print(f"\n📊 SCALER INFO:")
        if hasattr(scaler, 'feature_names_in_'):
            feature_names = scaler.feature_names_in_
            print(f"Number of features in scaler: {len(feature_names)}")
            print(f"Feature names: {feature_names}")
        else:
            print("❌ No feature names stored in scaler!")
            
        # Check what the model was actually trained on
        print(f"\n📊 TRAINING DATA INFO:")
        print(f"Model was trained on {model.n_features_in_} features")
        
        # Check if feature counts match
        if hasattr(scaler, 'feature_names_in_'):
            if model.n_features_in_ != len(scaler.feature_names_in_):
                print(f"❌ MISMATCH: Model expects {model.n_features_in_} features, but scaler has {len(scaler.feature_names_in_)}")
            else:
                print("✅ Feature counts match between model and scaler")
                
    except Exception as e:
        print(f"❌ Error loading files: {e}")

def check_training_data():
    """Check the training data that was used"""
    print(f"\n📁 CHECKING TRAINING DATA")
    print("=" * 50)
    
    try:
        # Load your original training data
        df = pd.read_csv('./outputs/actions.csv')
        print(f"Training data shape: {df.shape}")
        print(f"Training data columns: {df.columns.tolist()}")
        
        # Check if we have the processed features file
        try:
            processed_df = pd.read_csv('processed_training_features.csv')
            print(f"Processed features shape: {processed_df.shape}")
            print(f"Processed features columns: {processed_df.columns.tolist()}")
        except:
            print("No processed features file found")
            
    except Exception as e:
        print(f"Error checking training data: {e}")

if __name__ == "__main__":
    diagnose_training_issue()
    check_training_data()