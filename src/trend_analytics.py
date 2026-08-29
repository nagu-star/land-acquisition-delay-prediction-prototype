import pandas as pd
import numpy as np

def _ensure_predicted_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure optional columns like predicted_risk_category exist in DataFrame."""
    df_copy = df.copy()
    if 'predicted_delay_days' not in df_copy.columns:
        df_copy['predicted_delay_days'] = df_copy['actual_delay_days'] if 'actual_delay_days' in df_copy.columns else 0.0
    if 'predicted_risk_category' not in df_copy.columns:
        if 'risk_category' in df_copy.columns:
            df_copy['predicted_risk_category'] = df_copy['risk_category']
        else:
            df_copy['predicted_risk_category'] = df_copy['delayed'].apply(lambda x: 'High' if x == 1 else 'Low')
    if 'risk_score' not in df_copy.columns:
        df_copy['risk_score'] = df_copy['delayed'].apply(lambda x: 75.0 if x == 1 else 25.0)
    return df_copy

def compute_district_trend_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """
    Computes comparative district-wise risk metrics, delay rates, and high-risk parcel ratios.
    """
    if df is None or df.empty:
        return pd.DataFrame()

    df = _ensure_predicted_columns(df)

    grouped = df.groupby('district').agg(
        total_projects=('land_id', 'count'),
        delayed_count=('delayed', 'sum'),
        avg_delay_days=('actual_delay_days', 'mean'),
        predicted_avg_delay=('predicted_delay_days', 'mean'),
        high_risk_count=('predicted_risk_category', lambda s: (s == 'High').sum()),
        medium_risk_count=('predicted_risk_category', lambda s: (s == 'Medium').sum()),
        low_risk_count=('predicted_risk_category', lambda s: (s == 'Low').sum()),
        avg_days_in_stage=('days_in_current_stage', 'mean'),
        avg_compensation_disbursed=('compensation_disbursed_pct', 'mean'),
        total_land_area=('land_area', 'sum')
    ).reset_index()

    grouped['delay_rate_pct'] = np.round(grouped['delayed_count'] / grouped['total_projects'] * 100, 1)
    grouped['high_risk_ratio_pct'] = np.round(grouped['high_risk_count'] / grouped['total_projects'] * 100, 1)
    grouped['avg_delay_days'] = np.round(grouped['avg_delay_days'], 1)
    grouped['predicted_avg_delay'] = np.round(grouped['predicted_avg_delay'], 1)
    grouped['avg_days_in_stage'] = np.round(grouped['avg_days_in_stage'], 1)
    grouped['avg_compensation_disbursed'] = np.round(grouped['avg_compensation_disbursed'], 1)
    grouped['total_land_area'] = np.round(grouped['total_land_area'], 1)

    return grouped.sort_values(by='delay_rate_pct', ascending=False)

def compute_stage_velocity_analysis(df: pd.DataFrame) -> pd.DataFrame:
    """
    Computes stage velocity and identifies acquisition stage bottlenecks.
    """
    if df is None or df.empty:
        return pd.DataFrame()

    df = _ensure_predicted_columns(df)

    stage_agg = df.groupby('acquisition_stage').agg(
        total_parcels=('land_id', 'count'),
        avg_days_stalled=('days_in_current_stage', 'mean'),
        max_days_stalled=('days_in_current_stage', 'max'),
        court_case_count=('court_case', lambda s: (s == 'Yes').sum()),
        land_dispute_count=('land_dispute', lambda s: (s == 'Yes').sum()),
        avg_delay_days=('actual_delay_days', 'mean')
    ).reset_index()

    stage_agg['court_case_pct'] = np.round(stage_agg['court_case_count'] / stage_agg['total_parcels'] * 100, 1)
    stage_agg['land_dispute_pct'] = np.round(stage_agg['land_dispute_count'] / stage_agg['total_parcels'] * 100, 1)
    stage_agg['avg_days_stalled'] = np.round(stage_agg['avg_days_stalled'], 1)
    stage_agg['avg_delay_days'] = np.round(stage_agg['avg_delay_days'], 1)

    return stage_agg.sort_values(by='avg_days_stalled', ascending=False)

def compute_project_type_trends(df: pd.DataFrame) -> pd.DataFrame:
    """
    Computes trend breakdown by infrastructure project type.
    """
    if df is None or df.empty:
        return pd.DataFrame()

    df = _ensure_predicted_columns(df)

    proj_agg = df.groupby('project_type').agg(
        total=('land_id', 'count'),
        delayed=('delayed', 'sum'),
        avg_delay=('actual_delay_days', 'mean'),
        avg_risk_score=('risk_score', 'mean'),
        high_risk_count=('predicted_risk_category', lambda s: (s == 'High').sum())
    ).reset_index()

    proj_agg['delay_rate_pct'] = np.round(proj_agg['delayed'] / proj_agg['total'] * 100, 1)
    proj_agg['avg_delay'] = np.round(proj_agg['avg_delay'], 1)
    proj_agg['avg_risk_score'] = np.round(proj_agg['avg_risk_score'], 1)

    return proj_agg.sort_values(by='avg_delay', ascending=False)
