import os
import json
import uuid
import datetime
import pandas as pd
import requests

SEVERITY_COLORS = {
    "CRITICAL": {"color": "#FF4B4B", "bg": "rgba(255, 75, 75, 0.15)", "border": "#FF4B4B"},
    "WARNING": {"color": "#FFAA00", "bg": "rgba(255, 170, 0, 0.15)", "border": "#FFAA00"},
    "INFO": {"color": "#38BDF8", "bg": "rgba(56, 189, 248, 0.15)", "border": "#38BDF8"}
}

def evaluate_project_alerts(df: pd.DataFrame) -> list:
    """
    Evaluates land acquisition projects against automated risk rules and generates alert items.
    """
    alerts = []
    if df is None or df.empty:
        return alerts

    for _, row in df.iterrows():
        project_id = str(row.get('project_id', 'UNKNOWN'))
        land_id = str(row.get('land_id', 'UNKNOWN'))
        district = str(row.get('district', 'General'))
        risk_score = float(row.get('risk_score', 0))
        predicted_delay_days = float(row.get('predicted_delay_days', 0))
        actual_delay_days = float(row.get('actual_delay_days', 0))
        days_in_stage = float(row.get('days_in_current_stage', 0))
        court_case = str(row.get('court_case', 'No'))
        land_dispute = str(row.get('land_dispute', 'No'))
        comp_disbursed = float(row.get('compensation_disbursed_pct', 100))
        resp_score = float(row.get('stakeholder_responsiveness_score', 10.0))
        stage = str(row.get('acquisition_stage', 'General'))

        # Rule 1: Critical Risk Score or High Predicted Delay
        if risk_score >= 68.0 or predicted_delay_days >= 284:
            alerts.append({
                "alert_id": f"ALT-{str(uuid.uuid4())[:6]}",
                "project_id": project_id,
                "land_id": land_id,
                "district": district,
                "severity": "CRITICAL",
                "title": "Severe Project Delay Risk",
                "message": f"Project risk score ({risk_score:.1f}/100) exceeds high-risk threshold with predicted delay of {predicted_delay_days:.0f} days.",
                "action": "Immediate administrative intervention & Fast-track grievance cell review.",
                "timestamp": datetime.datetime.now().isoformat()
            })

        # Rule 2: Active Litigation & Unsettled Disputes
        if court_case == "Yes" or (land_dispute == "Yes" and comp_disbursed < 50.0):
            alerts.append({
                "alert_id": f"ALT-{str(uuid.uuid4())[:6]}",
                "project_id": project_id,
                "land_id": land_id,
                "district": district,
                "severity": "CRITICAL",
                "title": "Litigation & Compensation Dispute Escalation",
                "message": f"Active court case pending with only {comp_disbursed:.0f}% compensation disbursed in {district}.",
                "action": "Engage District Revenue Officer & Legal Counsel for out-of-court settlement.",
                "timestamp": datetime.datetime.now().isoformat()
            })

        # Rule 3: Acquisition Stage Bottleneck (>120 Days in stage)
        if days_in_stage >= 120:
            alerts.append({
                "alert_id": f"ALT-{str(uuid.uuid4())[:6]}",
                "project_id": project_id,
                "land_id": land_id,
                "district": district,
                "severity": "WARNING",
                "title": "Acquisition Stage Bottleneck",
                "message": f"Parcel has stalled in '{stage}' for {days_in_stage:.0f} days (Threshold: 120 days).",
                "action": "Issue Stage SLA clearance reminder to Tahsildar / Revenue Department.",
                "timestamp": datetime.datetime.now().isoformat()
            })

        # Rule 4: Low Stakeholder Responsiveness Warning
        if resp_score < 4.0:
            alerts.append({
                "alert_id": f"ALT-{str(uuid.uuid4())[:6]}",
                "project_id": project_id,
                "land_id": land_id,
                "district": district,
                "severity": "WARNING",
                "title": "Low Stakeholder Engagement",
                "message": f"Responsiveness score dropped to {resp_score:.1f}/10.0.",
                "action": "Initiate local Gram Sabha consultation & stakeholder outreach camp.",
                "timestamp": datetime.datetime.now().isoformat()
            })

    return alerts

def get_alert_summary(alerts: list) -> dict:
    """Computes aggregate count summary of active alerts."""
    critical_count = sum(1 for a in alerts if a['severity'] == 'CRITICAL')
    warning_count = sum(1 for a in alerts if a['severity'] == 'WARNING')
    info_count = sum(1 for a in alerts if a['severity'] == 'INFO')
    return {
        "total_alerts": len(alerts),
        "critical": critical_count,
        "warning": warning_count,
        "info": info_count
    }

def send_webhook_notification(alert: dict, webhook_url: str = "http://localhost:8000/api/v1/alerts/webhook-demo") -> dict:
    """Simulate or post webhook alert notification to external system endpoint."""
    payload = {
        "event": "LAND_ACQUISITION_RISK_ALERT",
        "alert": alert,
        "system_source": "Land Acquisition Delay Analytics System"
    }
    try:
        response = requests.post(webhook_url, json=payload, timeout=3)
        return {"status": "DELIVERED", "code": response.status_code}
    except Exception as e:
        return {"status": "SIMULATED_SUCCESS", "message": f"Webhook payload prepared: {alert['title']}"}
