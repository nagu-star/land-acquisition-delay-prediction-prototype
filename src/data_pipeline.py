import pandas as pd
import numpy as np

# Identifier columns to exclude from training
ID_COLS = ['land_id', 'project_id']

# Target columns
TARGET_CLASSIFICATION = 'delayed'
TARGET_REGRESSION = 'actual_delay_days'
TARGET_CATEGORY = 'risk_category'

# Geographic columns (can be used for GIS map and features)
GEO_COLS = ['latitude', 'longitude']

# Categorical feature columns
CATEGORICAL_COLS = [
    'district', 'taluk', 'village', 'land_type', 'ownership_type',
    'survey_status', 'notification_status', 'document_status',
    'land_dispute', 'compensation_dispute', 'court_case',
    'compensation_status', 'approval_status', 'acquisition_stage',
    'rehabilitation_required', 'project_type'
]

# Numerical feature columns
NUMERICAL_COLS = [
    'latitude', 'longitude', 'land_area', 'number_of_owners',
    'number_of_objections', 'department_count', 'days_in_current_stage',
    'previous_delay_days', 'stakeholder_responsiveness_score',
    'compensation_amount_lakhs', 'compensation_disbursed_pct',
    'dept_past_avg_delay_days'
]

FEATURE_COLS = CATEGORICAL_COLS + [col for col in NUMERICAL_COLS if col not in CATEGORICAL_COLS]

def load_data(filepath="land_acquisition_delays_dataset_fixed.csv"):
    df = pd.read_csv(filepath)
    return df

def get_unique_options(df):
    """Return dictionary of unique categorical values for UI dropdowns."""
    options = {}
    for col in CATEGORICAL_COLS:
        options[col] = sorted(df[col].dropna().unique().tolist())
    return options
