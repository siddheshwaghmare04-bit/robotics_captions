# diagnose_overfitting.py
import joblib
import pandas as pd
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix

def diagnose_model():
    # Load model and training data
    model = joblib.load('hand_action_xgboost_model.pkl')
    scaler = joblib.load('feature_scaler.pkl')
    
    # Load training data
    train_df = pd.read_csv('./outputs/actions.csv')
    
    # Check if model memorized sequences
    print("🔍 Analyzing Training Data Patterns...")
    
    # Analyze action transitions
    action_sequence = train_df['actions'].values
    unique_transitions = set()
    
    for i in range(1, len(action_sequence)):
        transition = (action_sequence[i-1], action_sequence[i])
        unique_transitions.add(transition)
    
    print(f"Unique action transitions in training: {len(unique_transitions)}")
    print("Sample transitions:", list(unique_transitions)[:10])
    
    # Check feature importance
    if hasattr(model, 'feature_importances_'):
        feature_importance = pd.DataFrame({
            'feature': range(len(model.feature_importances_)),
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        print("\n📊 Top 10 Feature Importances:")
        print(feature_importance.head(10))

if __name__ == "__main__":
    diagnose_model()