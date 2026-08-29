import os
import sys
import pandas as pd

# Test imports
from src.auth import authenticate_user, check_permission
from src.audit_logger import log_event, get_audit_logs
from src.continuous_learning import get_model_history, get_active_version_info, ingest_new_data_and_retrain
from src.data_pipeline import load_data
from src.alert_engine import evaluate_project_alerts, get_alert_summary, send_webhook_notification
from src.trend_analytics import compute_district_trend_metrics, compute_stage_velocity_analysis

def run_tests():
    print("--- 1. Testing Auth Module ---")
    admin_user = authenticate_user("admin", "Admin@123")
    assert admin_user is not None, "Admin auth failed!"
    assert admin_user["role"] == "Admin", "Admin role mismatch!"
    
    officer_user = authenticate_user("officer", "Officer@123")
    assert officer_user is not None, "Officer auth failed!"
    assert officer_user["role"] == "Officer", "Officer role mismatch!"
    
    assert check_permission("Admin", "continuous_learning_retrain") == True, "Admin permission error"
    assert check_permission("Officer", "continuous_learning_retrain") == False, "Officer permission error"
    print(" [PASS] Auth Module PASSED")

    print("\n--- 2. Testing Audit Logger Module ---")
    log_entry = log_event("test_user", "Admin", "TEST_ACTION", "SUCCESS", {"key": "value"})
    assert log_entry["username"] == "test_user"
    logs_df = get_audit_logs(limit=10)
    assert not logs_df.empty, "Audit log dataframe is empty!"
    print(" [PASS] Audit Logger Module PASSED")

    print("\n--- 3. Testing Alert Engine ---")
    df_raw = load_data()
    df_raw['risk_score'] = 75.0 # force high risk trigger
    alerts = evaluate_project_alerts(df_raw.head(10))
    assert len(alerts) > 0, "Alert engine generated no alerts!"
    summary = get_alert_summary(alerts)
    assert summary["total_alerts"] == len(alerts)
    res_wh = send_webhook_notification(alerts[0])
    assert "status" in res_wh
    print(f" Generated {len(alerts)} alerts (Critical: {summary['critical']}, Warning: {summary['warning']})")
    print(" [PASS] Alert Engine PASSED")

    print("\n--- 4. Testing Trend Analytics ---")
    df_dist = compute_district_trend_metrics(df_raw)
    assert not df_dist.empty, "District trend summary empty!"
    assert "delay_rate_pct" in df_dist.columns
    df_vel = compute_stage_velocity_analysis(df_raw)
    assert not df_vel.empty, "Stage velocity analysis empty!"
    print(f" Analyzed {len(df_dist)} districts & {len(df_vel)} acquisition stages")
    print(" [PASS] Trend Analytics PASSED")

    print("\n--- 5. Testing Continuous Learning Module ---")
    history = get_model_history()
    print(f"Current Model History versions count: {len(history)}")
    
    sample_new = df_raw.head(20).copy()
    version_entry, new_bundle = ingest_new_data_and_retrain(sample_new, username="TestAdmin", notes="Unit test retraining run")
    print(f"New Version Created: {version_entry['version_id']} with {version_entry['data_points']} records")
    assert version_entry["version_id"] is not None, "Version ID is missing"
    assert "accuracy" in version_entry["metrics"], "Metrics missing from version entry"
    print(" [PASS] Continuous Learning Module PASSED")

if __name__ == "__main__":
    run_tests()
