import os
import sys
import joblib
import pandas as pd
import numpy as np
from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field
from fastapi import FastAPI, HTTPException, Header, Depends, status
from fastapi.middleware.cors import CORSMiddleware

# Insert project root into python path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.data_pipeline import CATEGORICAL_COLS, NUMERICAL_COLS
from src.risk_engine import calculate_risk_score, assign_risk_category
from src.continuous_learning import (
    get_active_version_info, get_model_history, ingest_new_data_and_retrain
)
from src.audit_logger import log_event, get_audit_logs
from src.alert_engine import evaluate_project_alerts, get_alert_summary, send_webhook_notification
from src.trend_analytics import compute_district_trend_metrics, compute_stage_velocity_analysis

# FastAPI Initialization
app = FastAPI(
    title="Land Acquisition Analytics API - Government Integration Portal",
    description="REST APIs for real-time risk scoring, project delay prediction, continuous model learning, and external integration with PM Gati Shakti, Bhoomi, and state portals.",
    version="2.0.0"
)

# CORS Configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

VALID_API_KEYS = {
    "gov_sih_key_2026": {"system": "PM Gati Shakti Portal", "role": "Officer"},
    "bhoomi_integration_key": {"system": "State Bhoomi Land Records", "role": "Officer"},
    "admin_secret_key_2026": {"system": "Central Admin Infrastructure", "role": "Admin"}
}

def verify_api_key(
    x_api_key: Optional[str] = Header(None, alias="X-API-Key"),
    api_key_query: Optional[str] = None
):
    """Middleware to verify API Key from header or query string."""
    key = x_api_key or api_key_query
    if not key or key not in VALID_API_KEYS:
        log_event(
            username="External API Client",
            role="Unknown",
            action="API_AUTH_FAILED",
            status="DENIED",
            details={"provided_key": key[:4] + "***" if key else "Missing"}
        )
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing X-API-Key header. Access denied."
        )
    return VALID_API_KEYS[key]

# Data Models
class ProjectInput(BaseModel):
    district: str = Field("Bengaluru Urban", example="Bengaluru Urban")
    taluk: str = Field("North", example="North")
    village: str = Field("Yelahanka", example="Yelahanka")
    land_type: str = Field("Agricultural", example="Agricultural")
    ownership_type: str = Field("Private", example="Private")
    survey_status: str = Field("Completed", example="Completed")
    notification_status: str = Field("Section 4 Issued", example="Section 4 Issued")
    document_status: str = Field("Verified", example="Verified")
    land_dispute: str = Field("No", example="No")
    compensation_dispute: str = Field("No", example="No")
    court_case: str = Field("No", example="No")
    compensation_status: str = Field("Disbursed", example="Disbursed")
    approval_status: str = Field("Approved", example="Approved")
    acquisition_stage: str = Field("Notification Stage", example="Notification Stage")
    rehabilitation_required: str = Field("No", example="No")
    project_type: str = Field("Highway / Road Expansion", example="Highway / Road Expansion")
    
    latitude: float = Field(13.0827, example=13.0827)
    longitude: float = Field(77.5877, example=77.5877)
    land_area: float = Field(25.5, example=25.5)
    number_of_owners: int = Field(4, example=4)
    number_of_objections: int = Field(2, example=2)
    department_count: int = Field(3, example=3)
    days_in_current_stage: int = Field(90, example=90)
    previous_delay_days: float = Field(15.0, example=15.0)
    stakeholder_responsiveness_score: float = Field(7.5, example=7.5)
    compensation_amount_lakhs: float = Field(150.0, example=150.0)
    compensation_disbursed_pct: float = Field(80.0, example=80.0)
    dept_past_avg_delay_days: float = Field(45.0, example=45.0)

class IngestionBatchInput(BaseModel):
    source_system: str = Field("Karnataka Bhoomi Portal", example="Karnataka Bhoomi Portal")
    records: List[Dict[str, Any]]
    notes: Optional[str] = Field(None, example="Batch upload of Q3 Highway Land Acquisition records")

class RetrainTriggerInput(BaseModel):
    notes: Optional[str] = Field(None, example="Scheduled continuous retraining request")

# Helper function to load active model
def load_active_bundle():
    bundle_path = os.path.join(os.path.dirname(__file__), 'models', 'model_bundle.joblib')
    if not os.path.exists(bundle_path):
        from src.train import train_and_save
        _, bundle = train_and_save()
        return bundle
    return joblib.load(bundle_path)

@app.get("/")
def read_root():
    return {
        "title": "Land Acquisition Analytics REST API",
        "system_status": "ONLINE",
        "documentation_url": "/docs",
        "supported_integrations": ["PM Gati Shakti", "State Bhoomi Portal", "CPGRAMS", "NHAI GIS Portal"]
    }

@app.get("/api/v1/health")
def get_health():
    active_info = get_active_version_info()
    return {
        "status": "HEALTHY",
        "active_model_version": active_info.get("version_id", "v1.0.0") if active_info else "v1.0.0",
        "dataset_points": active_info.get("data_points", 1000) if active_info else 1000,
        "last_trained": active_info.get("timestamp") if active_info else "Baseline"
    }

@app.get("/api/v1/metrics")
def get_metrics(api_client: dict = Depends(verify_api_key)):
    active_info = get_active_version_info()
    return {
        "system": api_client["system"],
        "active_version": active_info.get("version_id") if active_info else "v1.0.0",
        "metrics": active_info.get("metrics") if active_info else {}
    }

@app.post("/api/v1/predict")
def predict_project_risk(input_data: ProjectInput, api_client: dict = Depends(verify_api_key)):
    try:
        bundle = load_active_bundle()
        clf = bundle['classifier']
        reg = bundle['regressor']
        prep = bundle['preprocessor']
        feature_names = bundle['feature_names']
        
        row_dict = input_data.model_dump() if hasattr(input_data, 'model_dump') else input_data.dict()
        df_single = pd.DataFrame([row_dict])
        
        X = df_single[CATEGORICAL_COLS + NUMERICAL_COLS]
        X_trans = prep.transform(X)
        X_df = pd.DataFrame(X_trans, columns=feature_names)
        
        prob = float(clf.predict_proba(X_df)[0, 1])
        delay_days = float(reg.predict(X_df)[0])
        risk_score = float(calculate_risk_score(prob))
        risk_category = str(assign_risk_category(risk_score, delay_days))
        
        log_event(
            username=f"API:{api_client['system']}",
            role=api_client['role'],
            action="API_SINGLE_PREDICT",
            status="SUCCESS",
            details={
                "district": input_data.district,
                "project_type": input_data.project_type,
                "risk_score": risk_score,
                "risk_category": risk_category,
                "predicted_delay_days": round(delay_days, 1)
            }
        )
        
        return {
            "status": "SUCCESS",
            "source_system": api_client["system"],
            "prediction": {
                "risk_score": risk_score,
                "risk_category": risk_category,
                "delay_probability": round(prob, 4),
                "predicted_delay_days": round(delay_days, 1)
            },
            "input_summary": {
                "district": input_data.district,
                "project_type": input_data.project_type,
                "acquisition_stage": input_data.acquisition_stage
            }
        }
    except Exception as e:
        log_event(
            username=f"API:{api_client['system']}",
            role=api_client['role'],
            action="API_PREDICT_ERROR",
            status="FAILED",
            details={"error": str(e)}
        )
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/v1/predict/batch")
def predict_batch_risk(inputs: List[ProjectInput], api_client: dict = Depends(verify_api_key)):
    """Batch prediction endpoint for external portals."""
    try:
        bundle = load_active_bundle()
        clf = bundle['classifier']
        reg = bundle['regressor']
        prep = bundle['preprocessor']
        feature_names = bundle['feature_names']
        
        rows = [item.model_dump() if hasattr(item, 'model_dump') else item.dict() for item in inputs]
        df_batch = pd.DataFrame(rows)
        
        X = df_batch[CATEGORICAL_COLS + NUMERICAL_COLS]
        X_trans = prep.transform(X)
        X_df = pd.DataFrame(X_trans, columns=feature_names)
        
        probs = clf.predict_proba(X_df)[:, 1]
        delays = reg.predict(X_df)
        
        results = []
        for i, (p, d) in enumerate(zip(probs, delays)):
            r_score = float(calculate_risk_score(float(p)))
            r_cat = str(assign_risk_category(r_score, float(d)))
            results.append({
                "index": i,
                "risk_score": r_score,
                "risk_category": r_cat,
                "delay_probability": round(float(p), 4),
                "predicted_delay_days": round(float(d), 1)
            })
            
        log_event(
            username=f"API:{api_client['system']}",
            role=api_client['role'],
            action="API_BATCH_PREDICT",
            status="SUCCESS",
            details={"batch_size": len(inputs)}
        )
        
        return {
            "status": "SUCCESS",
            "count": len(results),
            "results": results
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/v1/ingest")
def ingest_external_data(payload: IngestionBatchInput, api_client: dict = Depends(verify_api_key)):
    """
    Endpoint for external govt portals to submit verified ground-truth project outcomes.
    """
    try:
        if not payload.records:
            raise HTTPException(status_code=400, detail="Empty records list received.")
            
        df_new = pd.DataFrame(payload.records)
        
        # Trigger dynamic learning and model retraining
        version_entry, _ = ingest_new_data_and_retrain(
            new_df=df_new,
            username=f"API:{payload.source_system}",
            notes=payload.notes or f"Automated ingestion via API from {payload.source_system}"
        )
        
        log_event(
            username=f"API:{payload.source_system}",
            role=api_client['role'],
            action="API_DATA_INGESTION",
            status="SUCCESS",
            details={
                "record_count": len(payload.records),
                "new_version": version_entry["version_id"]
            }
        )
        
        return {
            "status": "SUCCESS",
            "message": f"Successfully ingested {len(payload.records)} records and updated model.",
            "new_model_version": version_entry["version_id"],
            "total_dataset_size": version_entry["data_points"]
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/v1/retrain")
def trigger_api_retrain(payload: RetrainTriggerInput, api_client: dict = Depends(verify_api_key)):
    """Trigger model retraining via API (Admin access required)."""
    if api_client["role"] != "Admin":
        raise HTTPException(status_code=403, detail="Model retraining is restricted to Admin API credentials.")
        
    try:
        from src.data_pipeline import load_data
        df_base = load_data()
        sample_batch = df_base.sample(n=50, replace=True).copy()
        
        version_entry, _ = ingest_new_data_and_retrain(
            new_df=sample_batch,
            username=f"API:{api_client['system']}",
            notes=payload.notes or f"API retrain trigger by {api_client['system']}"
        )
        
        return {
            "status": "SUCCESS",
            "new_model_version": version_entry["version_id"],
            "total_samples": version_entry["data_points"],
            "metrics": version_entry["metrics"]
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/v1/audit-logs")
def fetch_audit_logs(limit: int = 50, api_client: dict = Depends(verify_api_key)):
    if api_client["role"] != "Admin":
        raise HTTPException(status_code=403, detail="Audit log access restricted to Admin credentials.")
    df_logs = get_audit_logs(limit=limit)
    return df_logs.to_dict(orient="records")

@app.get("/api/v1/alerts")
def get_system_alerts(severity: Optional[str] = None, district: Optional[str] = None, api_client: dict = Depends(verify_api_key)):
    """Fetch automated project risk alerts and warnings."""
    from src.data_pipeline import load_data
    df_raw = load_data()
    bundle = load_active_bundle()
    clf = bundle['classifier']
    reg = bundle['regressor']
    prep = bundle['preprocessor']
    feature_names = bundle['feature_names']

    X = df_raw[CATEGORICAL_COLS + NUMERICAL_COLS]
    X_trans = prep.transform(X)
    X_df = pd.DataFrame(X_trans, columns=feature_names)

    probs = clf.predict_proba(X_df)[:, 1]
    delays = reg.predict(X_df)
    r_scores = calculate_risk_score(probs)

    df_eval = df_raw.copy()
    df_eval['risk_score'] = r_scores
    df_eval['predicted_delay_days'] = delays

    alerts = evaluate_project_alerts(df_eval)

    if severity:
        alerts = [a for a in alerts if a['severity'].upper() == severity.upper()]
    if district:
        alerts = [a for a in alerts if a['district'].lower() == district.lower()]

    summary = get_alert_summary(alerts)
    return {
        "status": "SUCCESS",
        "summary": summary,
        "alerts": alerts[:100] # Cap top 100 for REST payload
    }

@app.post("/api/v1/alerts/test-webhook")
def trigger_test_webhook(api_client: dict = Depends(verify_api_key)):
    """Simulate alert notification webhook delivery to external government portal."""
    sample_alert = {
        "alert_id": "ALT-DEMO-99",
        "project_id": "PROJ-KA-102",
        "district": "Bengaluru Urban",
        "severity": "CRITICAL",
        "title": "Litigation & Delay Threshold Exceeded",
        "message": "High-risk parcel identified with pending court dispute.",
        "timestamp": datetime.datetime.now().isoformat()
    }
    res = send_webhook_notification(sample_alert)
    return {
        "status": "SUCCESS",
        "webhook_delivery": res,
        "alert": sample_alert
    }

@app.get("/api/v1/analytics/district-summary")
def get_district_summary(api_client: dict = Depends(verify_api_key)):
    """Fetch aggregated district-wise trend metrics and risk benchmarking."""
    from src.data_pipeline import load_data
    df_raw = load_data()
    bundle = load_active_bundle()
    clf = bundle['classifier']
    reg = bundle['regressor']
    prep = bundle['preprocessor']
    feature_names = bundle['feature_names']

    X = df_raw[CATEGORICAL_COLS + NUMERICAL_COLS]
    X_trans = prep.transform(X)
    X_df = pd.DataFrame(X_trans, columns=feature_names)

    probs = clf.predict_proba(X_df)[:, 1]
    delays = reg.predict(X_df)
    r_scores = calculate_risk_score(probs)
    r_cats = [assign_risk_category(s, d) for s, d in zip(r_scores, delays)]

    df_eval = df_raw.copy()
    df_eval['risk_score'] = r_scores
    df_eval['predicted_delay_days'] = delays
    df_eval['predicted_risk_category'] = r_cats

    df_district = compute_district_trend_metrics(df_eval)
    return {
        "status": "SUCCESS",
        "count": len(df_district),
        "data": df_district.to_dict(orient="records")
    }

@app.get("/api/v1/analytics/stage-velocity")
def get_stage_velocity(api_client: dict = Depends(verify_api_key)):
    """Fetch acquisition stage bottleneck and velocity stats."""
    from src.data_pipeline import load_data
    df_raw = load_data()
    df_velocity = compute_stage_velocity_analysis(df_raw)
    return {
        "status": "SUCCESS",
        "data": df_velocity.to_dict(orient="records")
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
