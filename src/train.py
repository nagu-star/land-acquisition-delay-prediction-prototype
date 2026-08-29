import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# pyrefly: ignore [missing-import]
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    mean_squared_error, r2_score, mean_absolute_error
)

try:
    # pyrefly: ignore [missing-import]
    from xgboost import XGBClassifier, XGBRegressor
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

from src.data_pipeline import (
    load_data, CATEGORICAL_COLS, NUMERICAL_COLS, ID_COLS,
    TARGET_CLASSIFICATION, TARGET_REGRESSION, TARGET_CATEGORY
)

def train_and_save(data_path="land_acquisition_delays_dataset_fixed.csv"):
    df = load_data(data_path)
    
    X = df[CATEGORICAL_COLS + NUMERICAL_COLS].copy()
    y_cls = df[TARGET_CLASSIFICATION].values
    y_reg = df[TARGET_REGRESSION].values
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), CATEGORICAL_COLS),
            ('num', StandardScaler(), NUMERICAL_COLS)
        ]
    )
    
    # 80/20 Train/Test Split
    X_train, X_test, y_cls_train, y_cls_test, y_reg_train, y_reg_test = train_test_split(
        X, y_cls, y_reg, test_size=0.2, random_state=42, stratify=y_cls
    )
    
    X_train_trans = preprocessor.fit_transform(X_train)
    X_test_trans = preprocessor.transform(X_test)
    
    cat_feature_names = preprocessor.named_transformers_['cat'].get_feature_names_out(CATEGORICAL_COLS).tolist()
    feature_names = cat_feature_names + NUMERICAL_COLS
    
    X_train_df = pd.DataFrame(X_train_trans, columns=feature_names)
    X_test_df = pd.DataFrame(X_test_trans, columns=feature_names)
    
    # Train Classification Model
    if HAS_XGB:
        clf = XGBClassifier(
            n_estimators=150,
            max_depth=6,
            learning_rate=0.05,
            random_state=42,
            eval_metric='logloss'
        )
    else:
        clf = RandomForestClassifier(n_estimators=150, max_depth=10, random_state=42)
    
    clf.fit(X_train_df, y_cls_train)
    
    # Train Regression Model
    if HAS_XGB:
        reg = XGBRegressor(
            n_estimators=150,
            max_depth=6,
            learning_rate=0.05,
            random_state=42
        )
    else:
        reg = RandomForestRegressor(n_estimators=150, max_depth=10, random_state=42)
        
    reg.fit(X_train_df, y_reg_train)
    
    # Evaluate Classifier on Test Set
    y_cls_pred = clf.predict(X_test_df)
    
    acc = accuracy_score(y_cls_test, y_cls_pred)
    prec = precision_score(y_cls_test, y_cls_pred)
    rec = recall_score(y_cls_test, y_cls_pred)
    f1 = f1_score(y_cls_test, y_cls_pred)
    
    # Evaluate Regressor on Test Set
    y_reg_pred = reg.predict(X_test_df)
    rmse = np.sqrt(mean_squared_error(y_reg_test, y_reg_pred))
    mae = mean_absolute_error(y_reg_test, y_reg_pred)
    r2 = r2_score(y_reg_test, y_reg_pred)
    
    test_metrics = {
        'accuracy': float(acc),
        'precision': float(prec),
        'recall': float(rec),
        'f1': float(f1),
        'rmse': float(rmse),
        'mae': float(mae),
        'r2': float(r2),
        'model_type': 'XGBoost' if HAS_XGB else 'RandomForest'
    }
    
    thresholds = {
        'low_max_days': 217,
        'med_max_days': 284,
        'low_prob_thresh': 0.35,
        'high_prob_thresh': 0.65
    }
    
    model_bundle = {
        'classifier': clf,
        'regressor': reg,
        'preprocessor': preprocessor,
        'feature_names': feature_names,
        'test_metrics': test_metrics,
        'thresholds': thresholds,
        'categorical_cols': CATEGORICAL_COLS,
        'numerical_cols': NUMERICAL_COLS,
        'X_train_sample': X_train_df.iloc[:200]  # Store sample for background in SHAP if needed
    }
    
    os.makedirs('models', exist_ok=True)
    joblib_path = os.path.join('models', 'model_bundle.joblib')
    joblib.dump(model_bundle, joblib_path)
    
    print("=== MODEL TRAINING COMPLETE ===")
    print(f"Model Architecture: {test_metrics['model_type']}")
    print(f"Test Accuracy : {test_metrics['accuracy']:.4f}")
    print(f"Test Precision: {test_metrics['precision']:.4f}")
    print(f"Test Recall   : {test_metrics['recall']:.4f}")
    print(f"Test F1 Score : {test_metrics['f1']:.4f}")
    print(f"Test RMSE (days): {test_metrics['rmse']:.2f}")
    print(f"Test R² Score   : {test_metrics['r2']:.4f}")
    print(f"Saved bundle to: {joblib_path}")
    
    return test_metrics, model_bundle

if __name__ == '__main__':
    train_and_save()
