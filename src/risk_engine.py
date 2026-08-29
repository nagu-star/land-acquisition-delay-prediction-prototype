import numpy as np
import pandas as pd

def calculate_risk_score(probability):
    """
    Convert classifier probability (0.0 - 1.0) to a 0-100 Risk Score.
    """
    if isinstance(probability, (list, np.ndarray, pd.Series)):
        return [round(float(p) * 100, 1) for p in probability]
    return round(float(probability) * 100, 1)

def assign_risk_category(risk_score, predicted_delay_days=None):
    """
    Map risk score / predicted delay days to empirical risk categories derived from dataset:
    - Low Risk   : Delay days <= 217 days or Risk Score < 38.0
    - Medium Risk: Delay days 218 - 284 days or Risk Score 38.0 - 68.0
    - High Risk  : Delay days > 284 days or Risk Score > 68.0
    """
    if predicted_delay_days is not None:
        if predicted_delay_days <= 217:
            return 'Low'
        elif predicted_delay_days <= 284:
            return 'Medium'
        else:
            return 'High'
    
    if risk_score < 38.0:
        return 'Low'
    elif risk_score <= 68.0:
        return 'Medium'
    else:
        return 'High'

def get_risk_badge_style(category):
    """Return styling colors for UI elements."""
    if category == 'High':
        return {'color': '#FF4B4B', 'bg': 'rgba(255, 75, 75, 0.15)', 'border': '#FF4B4B'}
    elif category == 'Medium':
        return {'color': '#FFAA00', 'bg': 'rgba(255, 170, 0, 0.15)', 'border': '#FFAA00'}
    else: # Low
        return {'color': '#00CC96', 'bg': 'rgba(0, 204, 150, 0.15)', 'border': '#00CC96'}
