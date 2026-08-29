import pandas as pd
import numpy as np

# Rule mapping for feature drivers
RECOMMENDATION_RULES = {
    'court_case': {
        'condition': lambda val, shap_val: shap_val > 0,
        'title': 'Legal Clearance Required',
        'text': 'Expedite legal resolution by referring pending land disputes to the Special Land Acquisition Tribunal or Lok Adalat.'
    },
    'compensation_disbursed_pct': {
        'condition': lambda val, shap_val: shap_val > 0 or float(val) < 50.0,
        'title': 'Disbursement Acceleration',
        'text': 'Accelerate Direct Benefit Transfer (DBT) of compensation payouts to land owners to achieve complete financial settlement.'
    },
    'land_dispute': {
        'condition': lambda val, shap_val: shap_val > 0,
        'title': 'Title Mediation',
        'text': 'Deploy a Revenue Officers Mediation Panel to negotiate and resolve on-site title/boundary conflicts.'
    },
    'compensation_dispute': {
        'condition': lambda val, shap_val: shap_val > 0,
        'title': 'Valuation Review',
        'text': 'Re-evaluate property valuation with District Land Assessment Committee to arrive at mutually agreed award rates.'
    },
    'document_status': {
        'condition': lambda val, shap_val: shap_val > 0 or 'Incomplete' in str(val) or 'Missing' in str(val),
        'title': 'Document Verification Drive',
        'text': 'Set up a special revenue camp to verify and legalize missing land title documents and encumbrance certificates.'
    },
    'dept_past_avg_delay_days': {
        'condition': lambda val, shap_val: shap_val > 0 or float(val) > 60.0,
        'title': 'Inter-Department Coordination',
        'text': 'Form an empowered inter-departmental task force with a strict 14-day approval SLA for high-delay departments.'
    },
    'days_in_current_stage': {
        'condition': lambda val, shap_val: shap_val > 0 or float(val) > 100.0,
        'title': 'Stage Bottleneck Escalation',
        'text': 'Flag stage stagnancy to District Magistrate/Collector for immediate administrative review and stage sign-off.'
    },
    'number_of_objections': {
        'condition': lambda val, shap_val: shap_val > 0 or float(val) >= 2,
        'title': 'Public Grievance Hearing',
        'text': 'Schedule public hearing sessions to listen to landowner objections and offer mitigating rehabilitation options.'
    },
    'survey_status': {
        'condition': lambda val, shap_val: shap_val > 0 or 'Pending' in str(val) or 'Progress' in str(val),
        'title': 'Survey Fast-Tracking',
        'text': 'Deploy DGPS & drone survey teams to expedite field boundary mapping and zero-error plot demarcation.'
    },
    'rehabilitation_required': {
        'condition': lambda val, shap_val: shap_val > 0 or 'Yes' in str(val),
        'title': 'R&R Scheme Allotment',
        'text': 'Fast-track Rehabilitation & Resettlement (R&R) package approval and immediate allotment of resettlement plots.'
    },
    'stakeholder_responsiveness_score': {
        'condition': lambda val, shap_val: float(val) < 5.0 or shap_val > 0,
        'title': 'Nodal Officer Engagement',
        'text': 'Appoint a dedicated Nodal Liaison Officer to maintain direct dialogue with hesitant or non-responsive landowners.'
    }
}

def generate_recommendations(top_shap_df, max_recs=3):
    """
    Generate plain-language recommendations based on top SHAP factor drivers.
    
    Parameters:
        top_shap_df (pd.DataFrame): DataFrame with columns ['feature', 'shap_value', 'feature_value', 'abs_shap']
        max_recs (int): Maximum number of top recommendations to return
        
    Returns:
        list of dicts: [{'title': ..., 'text': ..., 'driver': ..., 'shap_value': ...}]
    """
    recommendations = []
    seen_titles = set()
    
    # Filter for positive SHAP values (risk escalators) first
    positive_drivers = top_shap_df[top_shap_df['shap_value'] > 0].copy()
    if positive_drivers.empty:
        positive_drivers = top_shap_df.copy()
        
    for _, row in positive_drivers.iterrows():
        feat_raw = row['feature']
        shap_val = row['shap_value']
        feat_val = row['feature_value']
        
        # Match feature base name (e.g., 'court_case_Yes' -> 'court_case')
        matched_key = None
        for key in RECOMMENDATION_RULES:
            if key in feat_raw:
                matched_key = key
                break
                
        if matched_key:
            rule = RECOMMENDATION_RULES[matched_key]
            if rule['title'] not in seen_titles:
                recommendations.append({
                    'title': rule['title'],
                    'text': rule['text'],
                    'driver': feat_raw,
                    'shap_value': round(float(shap_val), 4)
                })
                seen_titles.add(rule['title'])
                
        if len(recommendations) >= max_recs:
            break
            
    # Fallback if no specific rule matched
    if not recommendations:
        recommendations.append({
            'title': 'General Administrative Supervision',
            'text': 'Conduct weekly project milestone reviews and audit stage clearance documentation to prevent unexpected delays.',
            'driver': top_shap_df.iloc[0]['feature'] if not top_shap_df.empty else 'General Risk',
            'shap_value': round(float(top_shap_df.iloc[0]['shap_value']), 4) if not top_shap_df.empty else 0.0
        })
        
    return recommendations
