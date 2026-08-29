import os
import sys
import json
import shutil
import datetime
import joblib
import pandas as pd
import numpy as np

from src.data_pipeline import (
    load_data, CATEGORICAL_COLS, NUMERICAL_COLS, ID_COLS,
    TARGET_CLASSIFICATION, TARGET_REGRESSION
)
from src.train import train_and_save
from src.audit_logger import log_event

MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'models')
VERSIONS_DIR = os.path.join(MODELS_DIR, 'versions')
REGISTRY_PATH = os.path.join(MODELS_DIR, 'version_registry.json')
ACTIVE_BUNDLE_PATH = os.path.join(MODELS_DIR, 'model_bundle.joblib')
BASELINE_CSV = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'land_acquisition_delays_dataset_fixed.csv')
AUGMENTED_CSV = os.path.join(MODELS_DIR, 'augmented_land_dataset.csv')

def _ensure_model_dirs():
    os.makedirs(VERSIONS_DIR, exist_ok=True)
    if not os.path.exists(REGISTRY_PATH):
        # Initialize registry with baseline model if model_bundle exists
        initial_registry = []
        if os.path.exists(ACTIVE_BUNDLE_PATH):
            try:
                bundle = joblib.load(ACTIVE_BUNDLE_PATH)
                v1_entry = {
                    "version_id": "v1.0.0",
                    "timestamp": datetime.datetime.now().isoformat(),
                    "data_points": 1000,
                    "metrics": bundle.get("test_metrics", {}),
                    "bundle_path": os.path.relpath(ACTIVE_BUNDLE_PATH, os.path.dirname(os.path.dirname(__file__))),
                    "status": "Active",
                    "notes": "Baseline model trained on initial 1,000 project dataset",
                    "trained_by": "System Baseline"
                }
                initial_registry.append(v1_entry)
            except Exception:
                pass
        with open(REGISTRY_PATH, 'w') as f:
            json.dump(initial_registry, f, indent=2)

def get_model_history():
    """Return all recorded model versions from version_registry.json."""
    _ensure_model_dirs()
    if not os.path.exists(REGISTRY_PATH):
        return []
    with open(REGISTRY_PATH, 'r') as f:
        try:
            return json.load(f)
        except Exception:
            return []

def get_active_version_info():
    history = get_model_history()
    for v in history:
        if v.get("status") == "Active":
            return v
    return history[0] if history else None

def ingest_new_data_and_retrain(new_df: pd.DataFrame, username: str = "Admin", notes: str = ""):
    """
    Ingest new ground-truth project records, validate schema, combine with baseline dataset,
    retrain model bundle, compute drift, register version, and hot-update active model.
    """
    _ensure_model_dirs()
    
    # 1. Schema Validation
    required_cols = CATEGORICAL_COLS + NUMERICAL_COLS + [TARGET_CLASSIFICATION, TARGET_REGRESSION]
    missing_cols = [c for c in required_cols if c not in new_df.columns]
    if missing_cols:
        raise ValueError(f"Uploaded dataset missing required columns: {missing_cols}")
    
    # Clean incoming data
    new_df = new_df[required_cols].dropna()
    if len(new_df) == 0:
        raise ValueError("Uploaded dataset has no valid non-null rows after schema validation.")
        
    # 2. Combine with Baseline Dataset
    if os.path.exists(AUGMENTED_CSV):
        baseline_df = pd.read_csv(AUGMENTED_CSV)
    else:
        baseline_df = pd.read_csv(BASELINE_CSV)
        
    combined_df = pd.concat([baseline_df, new_df], ignore_index=True)
    combined_df.to_csv(AUGMENTED_CSV, index=False)
    
    # 3. Trigger Retraining
    metrics, new_bundle = train_and_save(data_path=AUGMENTED_CSV)
    
    # 4. Generate New Version ID
    history = get_model_history()
    version_num = len(history) + 1
    version_id = f"v1.{version_num}.0"
    
    # Save copy of bundle in versions directory
    version_bundle_filename = f"model_bundle_{version_id}.joblib"
    version_bundle_path = os.path.join(VERSIONS_DIR, version_bundle_filename)
    joblib.dump(new_bundle, version_bundle_path)
    
    # Save as active model_bundle.joblib as well
    joblib.dump(new_bundle, ACTIVE_BUNDLE_PATH)
    
    # 5. Compute Metric Differences compared to prior active version
    prev_active = get_active_version_info()
    metric_diffs = {}
    if prev_active and "metrics" in prev_active:
        prev_metrics = prev_active["metrics"]
        for k in ['accuracy', 'precision', 'recall', 'f1', 'rmse', 'r2']:
            if k in prev_metrics and k in metrics:
                metric_diffs[k] = round(metrics[k] - prev_metrics[k], 4)
                
    # 6. Archive previous active version & add new active version
    for v in history:
        v["status"] = "Archived"
        
    new_version_entry = {
        "version_id": version_id,
        "timestamp": datetime.datetime.now().isoformat(),
        "data_points": len(combined_df),
        "new_records_added": len(new_df),
        "metrics": metrics,
        "metric_diffs": metric_diffs,
        "bundle_path": os.path.relpath(version_bundle_path, os.path.dirname(os.path.dirname(__file__))),
        "status": "Active",
        "notes": notes or f"Continuous learning update with {len(new_df)} new ground-truth records.",
        "trained_by": username
    }
    
    history.insert(0, new_version_entry)
    with open(REGISTRY_PATH, 'w') as f:
        json.dump(history, f, indent=2)
        
    # Audit log
    log_event(
        username=username,
        role="Admin",
        action="MODEL_RETRAIN",
        status="SUCCESS",
        details={
            "version_id": version_id,
            "new_data_count": len(new_df),
            "total_dataset_size": len(combined_df),
            "accuracy": metrics['accuracy'],
            "f1": metrics['f1'],
            "rmse": metrics['rmse']
        }
    )
    
    return new_version_entry, new_bundle

def rollback_model_version(target_version_id: str, username: str = "Admin"):
    """
    Rollback system to a previously saved model version.
    """
    _ensure_model_dirs()
    history = get_model_history()
    target_entry = None
    for v in history:
        if v["version_id"] == target_version_id:
            target_entry = v
            break
            
    if not target_entry:
        raise ValueError(f"Version ID '{target_version_id}' not found in registry.")
        
    rel_path = target_entry["bundle_path"]
    full_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), rel_path)
    
    if not os.path.exists(full_path):
        raise FileNotFoundError(f"Model bundle file not found for version {target_version_id}: {full_path}")
        
    # Copy bundle to active path
    shutil.copy(full_path, ACTIVE_BUNDLE_PATH)
    
    # Update registry status
    for v in history:
        v["status"] = "Active" if v["version_id"] == target_version_id else "Archived"
        
    with open(REGISTRY_PATH, 'w') as f:
        json.dump(history, f, indent=2)
        
    log_event(
        username=username,
        role="Admin",
        action="MODEL_ROLLBACK",
        status="SUCCESS",
        details={"rolled_back_to": target_version_id}
    )
    
    return target_entry
