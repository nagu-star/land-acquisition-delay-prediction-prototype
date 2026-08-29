import os
import joblib
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import json
import datetime

from src.data_pipeline import (
    load_data, CATEGORICAL_COLS, NUMERICAL_COLS, ID_COLS,
    get_unique_options, TARGET_CLASSIFICATION, TARGET_REGRESSION
)
from src.risk_engine import calculate_risk_score, assign_risk_category, get_risk_badge_style
from src.explainability import SHAPExplainer
from src.recommender import generate_recommendations

# Enterprise Modules
from src.auth import authenticate_user, check_permission
from src.audit_logger import log_event, get_audit_logs
from src.continuous_learning import (
    get_model_history, get_active_version_info,
    ingest_new_data_and_retrain, rollback_model_version
)
from src.alert_engine import evaluate_project_alerts, get_alert_summary, send_webhook_notification
from src.trend_analytics import (
    compute_district_trend_metrics, compute_stage_velocity_analysis, compute_project_type_trends
)

# Page Configuration
st.set_page_config(
    page_title="Land Acquisition Analytics Platform",
    page_icon="🏗️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS Styling (Modern Dark Glassmorphism Theme)
st.markdown("""
<style>
    /* Dark Theme Core */
    .stApp {
        background-color: #0B0F19;
        color: #F1F5F9;
    }
    
    /* Header Styling */
    .main-header {
        background: linear-gradient(135deg, #1E293B 0%, #0F172A 100%);
        border: 1px solid rgba(255, 255, 255, 0.1);
        padding: 24px 30px;
        border-radius: 16px;
        margin-bottom: 24px;
        box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.5);
    }
    
    .main-header h1 {
        color: #38BDF8;
        font-size: 28px;
        font-weight: 700;
        margin-bottom: 6px;
    }
    
    .main-header p {
        color: #94A3B8;
        font-size: 15px;
        margin: 0;
    }

    /* Metric Cards */
    .metric-card {
        background: rgba(30, 41, 59, 0.7);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 14px;
        padding: 20px;
        text-align: center;
        transition: transform 0.2s ease, border-color 0.2s ease;
    }
    
    .metric-card:hover {
        transform: translateY(-2px);
        border-color: rgba(56, 189, 248, 0.4);
    }
    
    .metric-value {
        font-size: 32px;
        font-weight: 800;
        color: #F8FAFC;
        margin-top: 6px;
    }
    
    .metric-label {
        font-size: 13px;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #94A3B8;
    }
    
    /* Recommendation Card */
    .rec-card {
        background: rgba(30, 41, 59, 0.8);
        border-left: 4px solid #38BDF8;
        border-radius: 8px;
        padding: 16px;
        margin-bottom: 14px;
    }
    
    .rec-title {
        font-size: 16px;
        font-weight: 700;
        color: #38BDF8;
        margin-bottom: 6px;
    }
    
    .rec-text {
        font-size: 14px;
        color: #CBD5E1;
        line-height: 1.5;
        margin: 0;
    }
    
    .rec-driver {
        font-size: 12px;
        color: #64748B;
        margin-top: 6px;
        font-style: italic;
    }

    /* User Profile Card */
    .user-badge {
        background: rgba(15, 23, 42, 0.8);
        border: 1px solid rgba(56, 189, 248, 0.3);
        border-radius: 12px;
        padding: 12px 16px;
        margin-bottom: 16px;
    }
    
    .user-name {
        color: #F8FAFC;
        font-weight: 700;
        font-size: 15px;
    }
    
    .user-role {
        display: inline-block;
        background: rgba(56, 189, 248, 0.2);
        color: #38BDF8;
        font-size: 11px;
        font-weight: 700;
        padding: 2px 8px;
        border-radius: 10px;
        margin-top: 4px;
    }
    
    .user-dept {
        color: #94A3B8;
        font-size: 12px;
        margin-top: 4px;
    }
</style>
""", unsafe_allow_html=True)

# Session Authentication State Initialization
if "authenticated" not in st.session_state:
    st.session_state["authenticated"] = False
if "user" not in st.session_state:
    st.session_state["user"] = None

# Authentication Gateway Screen
if not st.session_state["authenticated"]:
    st.markdown("""
    <div style="max-width: 480px; margin: 60px auto; padding: 32px; background: rgba(30, 41, 59, 0.85); border: 1px solid rgba(255,255,255,0.1); border-radius: 18px; box-shadow: 0 20px 40px rgba(0,0,0,0.6); text-align: center;">
        <h2 style="color: #38BDF8; margin-bottom: 6px;">🏗️ Portal Login</h2>
        <p style="color: #94A3B8; font-size: 14px; margin-bottom: 24px;">Land Acquisition Delay Analytics & Decision Platform</p>
    </div>
    """, unsafe_allow_html=True)
    
    col_login_c1, col_login, col_login_c2 = st.columns([1, 2, 1])
    with col_login:
        with st.form("login_form"):
            login_user = st.text_input("Username")
            login_pass = st.text_input("Password", type="password")
            submit_login = st.form_submit_button("🔑 Secure Sign In", use_container_width=True)
            
        if submit_login:
            user = authenticate_user(login_user, login_pass)
            if user:
                st.session_state["authenticated"] = True
                st.session_state["user"] = user
                log_event(
                    username=user["username"],
                    role=user["role"],
                    action="LOGIN",
                    status="SUCCESS",
                    details={"name": user["name"], "department": user["department"]}
                )
                st.success(f"Welcome back, {user['name']}!")
                st.rerun()
            else:
                log_event(
                    username=login_user or "Unknown",
                    role="Guest",
                    action="LOGIN",
                    status="DENIED",
                    details={"reason": "Invalid credentials"}
                )
                st.error("Authentication failed. Invalid username or password.")
                
        with st.expander("ℹ️ Pre-Configured Role Credentials (Demo)"):
            st.markdown("""
            - **Admin** (`admin` / `Admin@123`): Full system control, retraining, security audit.
            - **Officer** (`officer` / `Officer@123`): Ingest data, predict projects, view maps & details.
            - **Auditor** (`auditor` / `Auditor@123`): Read-only view of health metrics, GIS maps & security logs.
            """)
    st.stop()

# Current Logged-In User Details
current_user = st.session_state["user"]
user_role = current_user["role"]

# Load Active Model Bundle Dynamically
def load_active_model_bundle():
    bundle_path = os.path.join('models', 'model_bundle.joblib')
    if not os.path.exists(bundle_path):
        from src.train import train_and_save
        _, bundle = train_and_save()
        return bundle
    return joblib.load(bundle_path)

# Load Raw Dataset
@st.cache_data
def load_processed_data():
    df = load_data()
    return df

try:
    model_bundle = load_active_model_bundle()
    df_raw = load_processed_data()
except Exception as e:
    st.error(f"Error initializing system models: {e}")
    st.stop()

classifier = model_bundle['classifier']
regressor = model_bundle['regressor']
preprocessor = model_bundle['preprocessor']
feature_names = model_bundle['feature_names']
test_metrics = model_bundle['test_metrics']
thresholds = model_bundle['thresholds']

# Initialize SHAP explainer
def get_explainer():
    return SHAPExplainer(classifier, feature_names)

explainer = get_explainer()

# Pre-calculate predictions for dataset
def precompute_dataset_scores(df):
    X = df[CATEGORICAL_COLS + NUMERICAL_COLS].copy()
    X_trans = preprocessor.transform(X)
    X_df = pd.DataFrame(X_trans, columns=feature_names)
    
    probs = classifier.predict_proba(X_df)[:, 1]
    pred_delay_days = regressor.predict(X_df)
    
    risk_scores = calculate_risk_score(probs)
    risk_categories = [assign_risk_category(s, d) for s, d in zip(risk_scores, pred_delay_days)]
    
    df_out = df.copy()
    df_out['predicted_delay_prob'] = probs
    df_out['predicted_delay_days'] = np.round(pred_delay_days, 1)
    df_out['risk_score'] = risk_scores
    df_out['predicted_risk_category'] = risk_categories
    return df_out, X_df

df_full, X_full_df = precompute_dataset_scores(df_raw)
active_version_info = get_active_version_info()

# Sidebar User & Controls
st.sidebar.markdown(f"""
<div class="user-badge">
    <div class="user-name">👤 {current_user['name']}</div>
    <div class="user-role">Role: {user_role}</div>
    <div class="user-dept">🏢 {current_user['department']}</div>
</div>
""", unsafe_allow_html=True)

if st.sidebar.button("🚪 Sign Out", use_container_width=True):
    log_event(
        username=current_user["username"],
        role=user_role,
        action="LOGOUT",
        status="SUCCESS"
    )
    st.session_state["authenticated"] = False
    st.session_state["user"] = None
    st.rerun()

st.sidebar.markdown("---")
st.sidebar.markdown("### 🏗️ Model Engine Status")
v_id = active_version_info.get("version_id", "v1.0.0") if active_version_info else "v1.0.0"
v_pts = active_version_info.get("data_points", len(df_full)) if active_version_info else len(df_full)
st.sidebar.markdown(f"**Active Model**: `{v_id}` (`{v_pts:,}` records)")
col_m1, col_m2 = st.sidebar.columns(2)
col_m1.metric("Accuracy", f"{test_metrics['accuracy']:.1%}")
col_m2.metric("Precision", f"{test_metrics['precision']:.1%}")
col_r1, col_r2 = st.sidebar.columns(2)
col_r1.metric("Recall", f"{test_metrics['recall']:.1%}")
col_r2.metric("F1 Score", f"{test_metrics['f1']:.1%}")
st.sidebar.markdown(f"**RMSE**: `{test_metrics['rmse']:.1f} days` | **R²**: `{test_metrics['r2']:.3f}`")

st.sidebar.markdown("---")
st.sidebar.markdown("### 🔍 Global Filters")
selected_districts = st.sidebar.multiselect("District", sorted(df_full['district'].unique()), default=[])
selected_proj_types = st.sidebar.multiselect("Project Type", sorted(df_full['project_type'].unique()), default=[])
selected_risk_cats = st.sidebar.multiselect("Risk Category", ['High', 'Medium', 'Low'], default=[])

df_filtered = df_full.copy()
if selected_districts:
    df_filtered = df_filtered[df_filtered['district'].isin(selected_districts)]
if selected_proj_types:
    df_filtered = df_filtered[df_filtered['project_type'].isin(selected_proj_types)]
if selected_risk_cats:
    df_filtered = df_filtered[df_filtered['predicted_risk_category'].isin(selected_risk_cats)]

# Evaluate Automated Risk Alerts for filtered set
system_alerts = evaluate_project_alerts(df_filtered)
alert_summary = get_alert_summary(system_alerts)

# Main Header with Notification Bell Badge
st.markdown(f"""
<div class="main-header">
    <div style="display: flex; justify-content: space-between; align-items: center;">
        <div>
            <h1>Land Acquisition Delay Analytics Platform</h1>
            <p>AI Risk Engine • SHAP Explainability • Continuous Model Learning • Government REST Integration • Audit Security</p>
        </div>
        <div style="background: rgba(255, 75, 75, 0.2); border: 1px solid #FF4B4B; padding: 10px 18px; border-radius: 12px; text-align: center;">
            <div style="color: #FF4B4B; font-weight: 800; font-size: 16px;">🔔 {alert_summary['critical']} CRITICAL</div>
            <div style="color: #FFAA00; font-size: 12px; font-weight: 600;">{alert_summary['warning']} WARNING ALERTS</div>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

# Interactive Notification & Alert Center Expander
if system_alerts:
    with st.expander(f"🔔 Automated System Risk Alerts & Escalations ({alert_summary['critical']} Critical, {alert_summary['warning']} Warnings)", expanded=False):
        st.markdown("Automated rule engine detection based on real-time risk scores, stage stagnation (>120 days), and active litigation flags.")
        
        alt_filter = st.radio("Filter Alerts", ["All", "CRITICAL", "WARNING"], horizontal=True)
        filtered_display_alerts = system_alerts
        if alt_filter != "All":
            filtered_display_alerts = [a for a in system_alerts if a['severity'] == alt_filter]
            
        for alt in filtered_display_alerts[:10]: # Top 10 alerts
            border_c = "#FF4B4B" if alt['severity'] == 'CRITICAL' else "#FFAA00"
            bg_c = "rgba(255, 75, 75, 0.1)" if alt['severity'] == 'CRITICAL' else "rgba(255, 170, 0, 0.1)"
            
            st.markdown(f"""
            <div style="background:{bg_c}; border-left: 4px solid {border_c}; padding: 12px 16px; border-radius: 8px; margin-bottom: 10px;">
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <strong style="color:{border_c};">[{alt['severity']}] {alt['title']}</strong>
                    <span style="color:#94A3B8; font-size:12px;">District: <b>{alt['district']}</b> | Project ID: <code>{alt['project_id']}</code></span>
                </div>
                <div style="color:#CBD5E1; font-size:13px; margin-top:4px;">{alt['message']}</div>
                <div style="color:#38BDF8; font-size:12px; font-style:italic; margin-top:4px;">💡 Action: {alt['action']}</div>
            </div>
            """, unsafe_allow_html=True)
            
        if st.button("📡 Test Dispatch Webhook Alert to Government Master Portal"):
            res = send_webhook_notification(system_alerts[0] if system_alerts else {"title": "System Alert Demo"})
            st.success(f"Notification Webhook Dispatched to External Portal! Status: {res.get('status')}")

# Role-based Tab Authorization
available_tabs = []
if check_permission(user_role, "view_overview"):
    available_tabs.append("📊 Overview")
    available_tabs.append("📈 District & Stage Trends")
if user_role in ["Admin", "Officer"]:
    available_tabs.append("🚨 Automated Alerts")
if check_permission(user_role, "view_risk_table"):
    available_tabs.append("📋 Project Risk Table")
if check_permission(user_role, "view_detail_shap"):
    available_tabs.append("🔍 Project Detail & SHAP")
if check_permission(user_role, "predict_new"):
    available_tabs.append("⚡ Predict New Project")
if check_permission(user_role, "view_gis_map"):
    available_tabs.append("🗺️ GIS Map")
if check_permission(user_role, "continuous_learning_ingest") or check_permission(user_role, "continuous_learning_retrain"):
    available_tabs.append("🔄 Continuous Learning")
if check_permission(user_role, "external_api_access"):
    available_tabs.append("🔌 Government APIs")
if check_permission(user_role, "view_audit_logs"):
    available_tabs.append("🛡️ Security & Audit Logs")

tab_objects = st.tabs(available_tabs)

tab_dict = {name: obj for name, obj in zip(available_tabs, tab_objects)}

# ----------------------------------------------------
# TAB 1: OVERVIEW
# ----------------------------------------------------
if "📊 Overview" in tab_dict:
    with tab_dict["📊 Overview"]:
        st.markdown("### 📈 Project Portfolio Health Overview")
        
        total_projects = len(df_filtered)
        delay_count = int(df_filtered['delayed'].sum())
        delay_rate = (delay_count / total_projects * 100) if total_projects > 0 else 0
        avg_delay = df_filtered['actual_delay_days'].mean() if total_projects > 0 else 0
        high_risk_count = len(df_filtered[df_filtered['predicted_risk_category'] == 'High'])
        
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Total Projects</div>
                <div class="metric-value">{total_projects:,}</div>
            </div>
            """, unsafe_allow_html=True)
        with col2:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Delay Rate</div>
                <div class="metric-value" style="color:#FF4B4B;">{delay_rate:.1f}%</div>
            </div>
            """, unsafe_allow_html=True)
        with col3:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Avg Delay (Days)</div>
                <div class="metric-value" style="color:#FFAA00;">{avg_delay:.0f} d</div>
            </div>
            """, unsafe_allow_html=True)
        with col4:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">High Risk Projects</div>
                <div class="metric-value" style="color:#E11D48;">{high_risk_count:,}</div>
            </div>
            """, unsafe_allow_html=True)
            
        st.markdown("<br>", unsafe_allow_html=True)
        
        chart_col1, chart_col2 = st.columns(2)
        
        with chart_col1:
            st.markdown("#### Delay Rate by District")
            dist_agg = df_filtered.groupby('district').agg(
                total=('delayed', 'count'),
                delayed=('delayed', 'sum'),
                avg_days=('actual_delay_days', 'mean')
            ).reset_index()
            dist_agg['delay_rate'] = np.round(dist_agg['delayed'] / dist_agg['total'] * 100, 1)
            dist_agg = dist_agg.sort_values(by='delay_rate', ascending=False)
            
            fig_dist = px.bar(
                dist_agg,
                x='district',
                y='delay_rate',
                text='delay_rate',
                color='delay_rate',
                color_continuous_scale='Reds',
                labels={'delay_rate': 'Delay Rate (%)', 'district': 'District'},
                template='plotly_dark'
            )
            fig_dist.update_traces(texttemplate='%{text}%', textposition='outside')
            fig_dist.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(15, 23, 42, 0.6)',
                coloraxis_showscale=False,
                height=380
            )
            st.plotly_chart(fig_dist, use_container_width=True)
            
        with chart_col2:
            st.markdown("#### Average Delay Days by Project Type")
            proj_agg = df_filtered.groupby('project_type').agg(
                avg_days=('actual_delay_days', 'mean'),
                total=('delayed', 'count')
            ).reset_index().sort_values(by='avg_days', ascending=True)
            
            fig_proj = px.bar(
                proj_agg,
                y='project_type',
                x='avg_days',
                text='avg_days',
                orientation='h',
                color='avg_days',
                color_continuous_scale='Oranges',
                labels={'avg_days': 'Avg Delay (Days)', 'project_type': 'Project Type'},
                template='plotly_dark'
            )
            fig_proj.update_traces(texttemplate='%{text:.0f} d', textposition='outside')
            fig_proj.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(15, 23, 42, 0.6)',
                coloraxis_showscale=False,
                height=380
            )
            st.plotly_chart(fig_proj, use_container_width=True)

# ----------------------------------------------------
# TAB: DISTRICT & STAGE TRENDS DASHBOARD
# ----------------------------------------------------
if "📈 District & Stage Trends" in tab_dict:
    with tab_dict["📈 District & Stage Trends"]:
        st.markdown("### 📈 District-Wise & Stage Velocity Trend Analytics")
        st.markdown("In-depth analysis of regional risk concentrations, acquisition stage bottlenecks, and dispute densities across infrastructure corridors.")
        
        df_dist_metrics = compute_district_trend_metrics(df_filtered)
        df_stage_vel = compute_stage_velocity_analysis(df_filtered)
        df_proj_trends = compute_project_type_trends(df_filtered)
        
        # Section 1: District Comparative Heatmap & Benchmarking
        st.markdown("#### 1. District Risk Benchmarking & High-Risk Parcel Concentration")
        
        t_col1, t_col2 = st.columns([1.3, 1])
        with t_col1:
            fig_dist_bar = px.bar(
                df_dist_metrics,
                x='district',
                y=['high_risk_count', 'medium_risk_count', 'low_risk_count'],
                title="Risk Category Distribution by District",
                labels={'value': 'Number of Parcels', 'district': 'District', 'variable': 'Risk Tier'},
                color_discrete_map={'high_risk_count': '#FF4B4B', 'medium_risk_count': '#FFAA00', 'low_risk_count': '#00CC96'},
                template='plotly_dark',
                height=380
            )
            fig_dist_bar.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(15, 23, 42, 0.6)')
            st.plotly_chart(fig_dist_bar, use_container_width=True)
            
        with t_col2:
            fig_delay_scatter = px.scatter(
                df_dist_metrics,
                x='avg_delay_days',
                y='delay_rate_pct',
                size='total_projects',
                color='district',
                text='district',
                title="District Delay Rate vs Avg Delay Duration",
                labels={'avg_delay_days': 'Avg Delay Days', 'delay_rate_pct': 'Delay Rate (%)'},
                template='plotly_dark',
                height=380
            )
            fig_delay_scatter.update_traces(textposition='top center', marker=dict(sizeref=0.3))
            fig_delay_scatter.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(15, 23, 42, 0.6)', showlegend=False)
            st.plotly_chart(fig_delay_scatter, use_container_width=True)

        st.markdown("##### 📋 District Metrics Data Table")
        st.dataframe(
            df_dist_metrics[[
                'district', 'total_projects', 'delay_rate_pct', 'avg_delay_days',
                'high_risk_count', 'avg_days_in_stage', 'avg_compensation_disbursed', 'total_land_area'
            ]].style.format({
                'delay_rate_pct': '{:.1f}%',
                'avg_delay_days': '{:.0f} d',
                'avg_days_in_stage': '{:.0f} d',
                'avg_compensation_disbursed': '{:.1f}%',
                'total_land_area': '{:.1f} Ha'
            }),
            height=250,
            use_container_width=True
        )
            
        st.markdown("---")
        
        # Section 2: Acquisition Stage Velocity & Stagnation Bottlenecks
        st.markdown("#### 2. Acquisition Stage Velocity & Bottleneck Duration")
        st.info("Identifies average days land parcels remain stalled in each procedural stage before completion.")
        
        v_col1, v_col2 = st.columns([1.2, 1])
        with v_col1:
            fig_stage = px.bar(
                df_stage_vel,
                x='avg_days_stalled',
                y='acquisition_stage',
                text='avg_days_stalled',
                orientation='h',
                color='avg_days_stalled',
                color_continuous_scale='Reds',
                title="Average Stall Duration per Acquisition Stage (Days)",
                labels={'avg_days_stalled': 'Average Days Stalled', 'acquisition_stage': 'Stage'},
                template='plotly_dark',
                height=360
            )
            fig_stage.update_traces(texttemplate='%{text:.0f} days', textposition='outside')
            fig_stage.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(15, 23, 42, 0.6)', coloraxis_showscale=False)
            st.plotly_chart(fig_stage, use_container_width=True)
            
        with v_col2:
            fig_dispute = px.bar(
                df_stage_vel,
                x='acquisition_stage',
                y=['court_case_pct', 'land_dispute_pct'],
                barmode='group',
                title="Litigation & Dispute Concentration by Stage (%)",
                labels={'value': 'Percentage (%)', 'acquisition_stage': 'Stage', 'variable': 'Dispute Type'},
                color_discrete_map={'court_case_pct': '#E11D48', 'land_dispute_pct': '#F59E0B'},
                template='plotly_dark',
                height=360
            )
            fig_dispute.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(15, 23, 42, 0.6)')
            st.plotly_chart(fig_dispute, use_container_width=True)

        st.markdown("##### 📋 Acquisition Stage Velocity Data Table")
        st.dataframe(
            df_stage_vel.style.format({
                'avg_days_stalled': '{:.1f} d',
                'avg_delay_days': '{:.1f} d',
                'court_case_pct': '{:.1f}%',
                'land_dispute_pct': '{:.1f}%'
            }),
            height=250,
            use_container_width=True
        )
            
        st.markdown("---")
        
        # Section 3: Project Type Infrastructure Breakdown
        st.markdown("#### 3. Infrastructure Sector Project Type Breakdown")
        
        p_col1, p_col2 = st.columns([1.2, 1])
        with p_col1:
            fig_proj_type = px.bar(
                df_proj_trends,
                x='project_type',
                y='avg_delay',
                color='avg_risk_score',
                text='avg_delay',
                title="Average Delay Duration by Project Type",
                labels={'avg_delay': 'Avg Delay (Days)', 'project_type': 'Project Type', 'avg_risk_score': 'Avg Risk Score'},
                color_continuous_scale='Oranges',
                template='plotly_dark',
                height=360
            )
            fig_proj_type.update_traces(texttemplate='%{text:.0f} d', textposition='outside')
            fig_proj_type.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(15, 23, 42, 0.6)')
            st.plotly_chart(fig_proj_type, use_container_width=True)
            
        with p_col2:
            st.markdown("##### 📋 Sector Trends Summary Data Table")
            st.dataframe(
                df_proj_trends.style.format({
                    'delay_rate_pct': '{:.1f}%',
                    'avg_delay': '{:.1f} d',
                    'avg_risk_score': '{:.1f}'
                }),
                height=310,
                use_container_width=True
            )

# ----------------------------------------------------
# TAB: AUTOMATED ALERTS
# ----------------------------------------------------
if "🚨 Automated Alerts" in tab_dict:
    with tab_dict["🚨 Automated Alerts"]:
        st.markdown("### 🚨 Automated System Risk Alerts & Escalations")
        st.markdown("Automated rule engine detection based on real-time risk scores, stage stagnation (>120 days), active litigation flags, and compensation delays.")
        
        tab_alerts = evaluate_project_alerts(df_filtered)
        tab_summary = get_alert_summary(tab_alerts)
        
        a_col1, a_col2, a_col3, a_col4 = st.columns(4)
        with a_col1:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Total Alerts</div>
                <div class="metric-value">{tab_summary['total_alerts']}</div>
            </div>
            """, unsafe_allow_html=True)
        with a_col2:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Critical Alerts</div>
                <div class="metric-value" style="color:#FF4B4B;">{tab_summary['critical']}</div>
            </div>
            """, unsafe_allow_html=True)
        with a_col3:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Warning Alerts</div>
                <div class="metric-value" style="color:#FFAA00;">{tab_summary['warning']}</div>
            </div>
            """, unsafe_allow_html=True)
        with a_col4:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Info Alerts</div>
                <div class="metric-value" style="color:#38BDF8;">{tab_summary['info']}</div>
            </div>
            """, unsafe_allow_html=True)
            
        st.markdown("<br>", unsafe_allow_html=True)
        
        sev_filter = st.radio("Filter Alerts by Severity", ["All", "CRITICAL", "WARNING", "INFO"], horizontal=True, key="tab_sev_filter")
        display_tab_alerts = tab_alerts
        if sev_filter != "All":
            display_tab_alerts = [a for a in tab_alerts if a['severity'] == sev_filter]
            
        st.markdown(f"**Showing {len(display_tab_alerts)} Alert(s)**")
        
        for idx, alt in enumerate(display_tab_alerts):
            sev = alt.get('severity', 'INFO')
            if sev == 'CRITICAL':
                border_c = "#FF4B4B"
                bg_c = "rgba(255, 75, 75, 0.12)"
            elif sev == 'WARNING':
                border_c = "#FFAA00"
                bg_c = "rgba(255, 170, 0, 0.12)"
            else:
                border_c = "#38BDF8"
                bg_c = "rgba(56, 189, 248, 0.12)"
                
            st.markdown(f"""
            <div style="background:{bg_c}; border-left: 5px solid {border_c}; padding: 16px 20px; border-radius: 10px; margin-bottom: 12px;">
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <strong style="color:{border_c}; font-size:16px;">[{sev}] {alt['title']}</strong>
                    <span style="color:#94A3B8; font-size:13px;">District: <b>{alt['district']}</b> | Project ID: <code>{alt['project_id']}</code> | Land ID: <code>{alt['land_id']}</code></span>
                </div>
                <div style="color:#E2E8F0; font-size:14px; margin-top:8px;">{alt['message']}</div>
                <div style="color:#38BDF8; font-size:13px; font-weight:600; margin-top:6px;">💡 Recommended Action: {alt['action']}</div>
            </div>
            """, unsafe_allow_html=True)
            
            b_col1, b_col2 = st.columns([1, 4])
            with b_col1:
                if st.button(f"📡 Trigger Webhook", key=f"tab_wh_btn_{alt['alert_id']}_{idx}"):
                    res = send_webhook_notification(alt)
                    st.success(f"Webhook dispatched for {alt['alert_id']}! Status: {res.get('status')}")

# ----------------------------------------------------
# TAB 2: PROJECT RISK TABLE
# ----------------------------------------------------
if "📋 Project Risk Table" in tab_dict:
    with tab_dict["📋 Project Risk Table"]:
        st.markdown("### 📋 Land Acquisition Projects Risk Table")
        
        col_f1, col_f2 = st.columns([3, 1])
        with col_f1:
            search_query = st.text_input("🔍 Search Project ID, Land ID, or Village", "")
        with col_f2:
            sort_by = st.selectbox("Sort By", ["risk_score", "actual_delay_days", "days_in_current_stage", "compensation_disbursed_pct"])
            
        df_table = df_filtered.copy()
        if search_query:
            mask = (
                df_table['project_id'].str.contains(search_query, case=False, na=False) |
                df_table['land_id'].str.contains(search_query, case=False, na=False) |
                df_table['village'].str.contains(search_query, case=False, na=False)
            )
            df_table = df_table[mask]
            
        df_table = df_table.sort_values(by=sort_by, ascending=False)
        
        display_cols = [
            'land_id', 'project_id', 'district', 'project_type', 'acquisition_stage',
            'risk_score', 'predicted_risk_category', 'actual_delay_days',
            'court_case', 'land_dispute', 'compensation_disbursed_pct', 'days_in_current_stage'
        ]
        
        st.dataframe(
            df_table[display_cols].style.format({
                'risk_score': '{:.1f}',
                'actual_delay_days': '{:.0f}',
                'compensation_disbursed_pct': '{:.1f}%',
                'days_in_current_stage': '{:.0f}'
            }),
            height=480,
            use_container_width=True
        )
        
        csv_data = df_table[display_cols].to_csv(index=False).encode('utf-8')
        st.download_button(
            label="📥 Download Filtered Projects CSV",
            data=csv_data,
            file_name="land_acquisition_risk_report.csv",
            mime="text/csv"
        )

# ----------------------------------------------------
# TAB 3: PROJECT DETAIL & SHAP
# ----------------------------------------------------
if "🔍 Project Detail & SHAP" in tab_dict:
    with tab_dict["🔍 Project Detail & SHAP"]:
        st.markdown("### 🔍 Individual Project Analysis & Explainable AI")
        
        project_list = df_full['project_id'].unique().tolist()
        selected_proj = st.selectbox("Select Project ID for Deep Inspection", project_list, index=0)
        
        proj_rows = df_full[df_full['project_id'] == selected_proj]
        selected_land_id = st.selectbox("Select Land ID Plot", proj_rows['land_id'].tolist())
        
        proj_data = proj_rows[proj_rows['land_id'] == selected_land_id].iloc[0]
        row_idx = proj_data.name
        X_single = X_full_df.loc[[row_idx]]
        
        r_cat = proj_data['predicted_risk_category']
        r_score = proj_data['risk_score']
        r_days = proj_data['predicted_delay_days']
        style = get_risk_badge_style(r_cat)
        
        col_d1, col_d2, col_d3 = st.columns([1, 1, 1])
        with col_d1:
            st.markdown(f"""
            <div style="background:{style['bg']}; border: 1px solid {style['border']}; padding: 16px; border-radius: 12px; text-align: center;">
                <div style="color: {style['color']}; font-size: 13px; font-weight:700;">RISK CATEGORY</div>
                <div style="color: {style['color']}; font-size: 28px; font-weight:800;">{r_cat} Risk</div>
            </div>
            """, unsafe_allow_html=True)
        with col_d2:
            st.markdown(f"""
            <div style="background: rgba(30, 41, 59, 0.7); border: 1px solid rgba(255, 255, 255, 0.1); padding: 16px; border-radius: 12px; text-align: center;">
                <div style="color: #94A3B8; font-size: 13px; font-weight:700;">PREDICTED RISK SCORE</div>
                <div style="color: #F8FAFC; font-size: 28px; font-weight:800;">{r_score:.1f} / 100</div>
            </div>
            """, unsafe_allow_html=True)
        with col_d3:
            st.markdown(f"""
            <div style="background: rgba(30, 41, 59, 0.7); border: 1px solid rgba(255, 255, 255, 0.1); padding: 16px; border-radius: 12px; text-align: center;">
                <div style="color: #94A3B8; font-size: 13px; font-weight:700;">ESTIMATED DELAY DAYS</div>
                <div style="color: #38BDF8; font-size: 28px; font-weight:800;">{r_days:.0f} Days</div>
            </div>
            """, unsafe_allow_html=True)
            
        st.markdown("<br>", unsafe_allow_html=True)
        
        with st.expander("📌 Project & Land Metadata Details", expanded=True):
            m_col1, m_col2, m_col3, m_col4 = st.columns(4)
            m_col1.markdown(f"**District**: {proj_data['district']}<br>**Taluk**: {proj_data['taluk']}<br>**Village**: {proj_data['village']}", unsafe_allow_html=True)
            m_col2.markdown(f"**Land Area**: {proj_data['land_area']} Ha<br>**Land Type**: {proj_data['land_type']}<br>**Ownership**: {proj_data['ownership_type']}", unsafe_allow_html=True)
            m_col3.markdown(f"**Acquisition Stage**: {proj_data['acquisition_stage']}<br>**Days in Stage**: {proj_data['days_in_current_stage']} d<br>**Survey Status**: {proj_data['survey_status']}", unsafe_allow_html=True)
            m_col4.markdown(f"**Court Case**: `{proj_data['court_case']}`<br>**Land Dispute**: `{proj_data['land_dispute']}`<br>**Disbursed**: `{proj_data['compensation_disbursed_pct']}%`", unsafe_allow_html=True)
            
        st.markdown("---")
        
        col_shap, col_recs = st.columns([1.2, 1])
        with col_shap:
            st.markdown("#### ⚡ SHAP Explainable AI Driver Chart")
            top_shap_df = explainer.get_single_project_explanation(X_single, top_n=8)
            fig_shap = explainer.create_shap_plotly_chart(top_shap_df, project_id=selected_land_id)
            st.plotly_chart(fig_shap, use_container_width=True)
            
        with col_recs:
            st.markdown("#### 💡 Plain-Language Action Recommendations")
            recs = generate_recommendations(top_shap_df, max_recs=3)
            for r in recs:
                st.markdown(f"""
                <div class="rec-card">
                    <div class="rec-title">📌 {r['title']}</div>
                    <div class="rec-text">{r['text']}</div>
                    <div class="rec-driver">Key Trigger Factor: <code>{r['driver']}</code> (SHAP Impact: {r['shap_value']:+.4f})</div>
                </div>
                """, unsafe_allow_html=True)

# ----------------------------------------------------
# TAB 4: PREDICT NEW PROJECT
# ----------------------------------------------------
if "⚡ Predict New Project" in tab_dict:
    with tab_dict["⚡ Predict New Project"]:
        st.markdown("### ⚡ Live Predictive Risk Scoring Form")
        st.markdown("Enter land acquisition project parameters to compute instant AI risk score, delay estimate, SHAP explanation, and recommendations.")
        
        options = get_unique_options(df_raw)
        
        with st.form("prediction_form"):
            st.markdown("#### 1. Location & Land Characteristics")
            f_col1, f_col2, f_col3, f_col4 = st.columns(4)
            with f_col1:
                in_district = st.selectbox("District", options['district'])
                in_project_type = st.selectbox("Project Type", options['project_type'])
            with f_col2:
                in_taluk = st.selectbox("Taluk", options['taluk'])
                in_land_type = st.selectbox("Land Type", options['land_type'])
            with f_col3:
                in_village = st.selectbox("Village", options['village'])
                in_ownership_type = st.selectbox("Ownership Type", options['ownership_type'])
            with f_col4:
                in_land_area = st.number_input("Land Area (Hectares)", min_value=0.1, max_value=50.0, value=2.5, step=0.1)
                in_num_owners = st.number_input("Number of Owners", min_value=1, max_value=20, value=2)
                
            st.markdown("#### 2. Administrative & Stage Parameters")
            f_col5, f_col6, f_col7, f_col8 = st.columns(4)
            with f_col5:
                in_acquisition_stage = st.selectbox("Acquisition Stage", options['acquisition_stage'])
                in_survey_status = st.selectbox("Survey Status", options['survey_status'])
            with f_col6:
                in_notification_status = st.selectbox("Notification Status", options['notification_status'])
                in_document_status = st.selectbox("Document Status", options['document_status'])
            with f_col7:
                in_approval_status = st.selectbox("Approval Status", options['approval_status'])
                in_compensation_status = st.selectbox("Compensation Status", options['compensation_status'])
            with f_col8:
                in_days_in_stage = st.slider("Days in Current Stage", 1, 365, 90)
                in_dept_past_delay = st.slider("Dept Past Avg Delay (Days)", 0, 200, 45)
                
            st.markdown("#### 3. Financial, Dispute & Responsiveness Flags")
            f_col9, f_col10, f_col11, f_col12 = st.columns(4)
            with f_col9:
                in_land_dispute = st.selectbox("Land Dispute Flag", ["No", "Yes"])
                in_compensation_dispute = st.selectbox("Compensation Dispute Flag", ["No", "Yes"])
            with f_col10:
                in_court_case = st.selectbox("Court Case Pending", ["No", "Yes"])
                in_rehab_req = st.selectbox("Rehabilitation Required", ["No", "Yes"])
            with f_col11:
                in_num_objections = st.number_input("Number of Objections", min_value=0, max_value=20, value=1)
                in_dept_count = st.number_input("Department Count involved", min_value=1, max_value=10, value=3)
            with f_col12:
                in_comp_amount = st.number_input("Compensation Amount (Lakhs)", min_value=1.0, max_value=500.0, value=45.0)
                in_comp_disbursed = st.slider("Compensation Disbursed %", 0.0, 100.0, 40.0)
                
            st.markdown("#### 4. Coordinates & Responsiveness")
            c_col1, c_col2, c_col3, c_col4 = st.columns(4)
            with c_col1:
                in_lat = st.number_input("Latitude", value=10.7905)
            with c_col2:
                in_long = st.number_input("Longitude", value=78.7047)
            with c_col3:
                in_resp_score = st.slider("Stakeholder Responsiveness Score (1-10)", 1.0, 10.0, 5.5)
            with c_col4:
                in_prev_delay = st.number_input("Previous Delay Days", min_value=0, max_value=300, value=30)
                
            btn_predict = st.form_submit_button("🔮 Compute AI Risk Score & Explanation", use_container_width=True)
            
        if btn_predict:
            input_data = pd.DataFrame([{
                'district': in_district,
                'taluk': in_taluk,
                'village': in_village,
                'land_type': in_land_type,
                'ownership_type': in_ownership_type,
                'survey_status': in_survey_status,
                'notification_status': in_notification_status,
                'document_status': in_document_status,
                'land_dispute': in_land_dispute,
                'compensation_dispute': in_compensation_dispute,
                'court_case': in_court_case,
                'compensation_status': in_compensation_status,
                'approval_status': in_approval_status,
                'acquisition_stage': in_acquisition_stage,
                'rehabilitation_required': in_rehab_req,
                'project_type': in_project_type,
                'latitude': in_lat,
                'longitude': in_long,
                'land_area': in_land_area,
                'number_of_owners': in_num_owners,
                'number_of_objections': in_num_objections,
                'department_count': in_dept_count,
                'days_in_current_stage': in_days_in_stage,
                'previous_delay_days': in_prev_delay,
                'stakeholder_responsiveness_score': in_resp_score,
                'compensation_amount_lakhs': in_comp_amount,
                'compensation_disbursed_pct': in_comp_disbursed,
                'dept_past_avg_delay_days': in_dept_past_delay
            }])
            
            X_in_trans = preprocessor.transform(input_data)
            X_in_df = pd.DataFrame(X_in_trans, columns=feature_names)
            
            prob = classifier.predict_proba(X_in_df)[0, 1]
            pred_days = regressor.predict(X_in_df)[0]
            
            r_score = calculate_risk_score(prob)
            r_cat = assign_risk_category(r_score, pred_days)
            style = get_risk_badge_style(r_cat)
            
            log_event(
                username=current_user["username"],
                role=user_role,
                action="SINGLE_PREDICTION",
                status="SUCCESS",
                details={
                    "district": in_district,
                    "project_type": in_project_type,
                    "risk_score": r_score,
                    "risk_category": r_cat
                }
            )
            
            st.markdown("---")
            st.markdown("### 🎯 Live Prediction Results")
            
            res_col1, res_col2, res_col3 = st.columns(3)
            with res_col1:
                st.markdown(f"""
                <div style="background:{style['bg']}; border: 1px solid {style['border']}; padding: 18px; border-radius: 12px; text-align: center;">
                    <div style="color: {style['color']}; font-size: 13px; font-weight:700;">PREDICTED RISK CATEGORY</div>
                    <div style="color: {style['color']}; font-size: 32px; font-weight:800;">{r_cat} Risk</div>
                </div>
                """, unsafe_allow_html=True)
            with res_col2:
                st.markdown(f"""
                <div style="background: rgba(30, 41, 59, 0.7); border: 1px solid rgba(255, 255, 255, 0.1); padding: 18px; border-radius: 12px; text-align: center;">
                    <div style="color: #94A3B8; font-size: 13px; font-weight:700;">PREDICTED RISK SCORE</div>
                    <div style="color: #F8FAFC; font-size: 32px; font-weight:800;">{r_score:.1f} / 100</div>
                </div>
                """, unsafe_allow_html=True)
            with res_col3:
                st.markdown(f"""
                <div style="background: rgba(30, 41, 59, 0.7); border: 1px solid rgba(255, 255, 255, 0.1); padding: 18px; border-radius: 12px; text-align: center;">
                    <div style="color: #94A3B8; font-size: 13px; font-weight:700;">ESTIMATED DELAY DURATION</div>
                    <div style="color: #38BDF8; font-size: 32px; font-weight:800;">{pred_days:.0f} Days</div>
                </div>
                """, unsafe_allow_html=True)
                
            st.markdown("<br>", unsafe_allow_html=True)
            
            p_shap_col, p_rec_col = st.columns([1.2, 1])
            with p_shap_col:
                st.markdown("#### ⚡ SHAP Risk Drivers for Custom Input")
                top_shap_in = explainer.get_single_project_explanation(X_in_df, top_n=8)
                fig_shap_in = explainer.create_shap_plotly_chart(top_shap_in, project_id="Live Input")
                st.plotly_chart(fig_shap_in, use_container_width=True)
                
            with p_rec_col:
                st.markdown("#### 💡 Tailored Administrative Recommendations")
                in_recs = generate_recommendations(top_shap_in, max_recs=3)
                for r in in_recs:
                    st.markdown(f"""
                    <div class="rec-card">
                        <div class="rec-title">📌 {r['title']}</div>
                        <div class="rec-text">{r['text']}</div>
                        <div class="rec-driver">Key Trigger Factor: <code>{r['driver']}</code> (SHAP Impact: {r['shap_value']:+.4f})</div>
                    </div>
                    """, unsafe_allow_html=True)

# ----------------------------------------------------
# TAB 5: GIS MAP
# ----------------------------------------------------
if "🗺️ GIS Map" in tab_dict:
    with tab_dict["🗺️ GIS Map"]:
        st.markdown("### 🗺️ GIS Geographic Risk Map")
        st.markdown("Visualizing land acquisition parcels colored by predicted risk category.")
        
        color_map = {
            'High': '#FF4B4B',
            'Medium': '#FFAA00',
            'Low': '#00CC96'
        }
        
        if hasattr(px, 'scatter_map'):
            fig_map = px.scatter_map(
                df_filtered,
                lat="latitude",
                lon="longitude",
                color="predicted_risk_category",
                color_discrete_map=color_map,
                size="risk_score",
                size_max=12,
                hover_name="project_id",
                hover_data={
                    "land_id": True,
                    "district": True,
                    "actual_delay_days": True,
                    "risk_score": ":.1f",
                    "court_case": True,
                    "latitude": False,
                    "longitude": False
                },
                zoom=7,
                height=650,
                map_style="carto-darkmatter"
            )
        else:
            fig_map = px.scatter_mapbox(
                df_filtered,
                lat="latitude",
                lon="longitude",
                color="predicted_risk_category",
                color_discrete_map=color_map,
                size="risk_score",
                size_max=12,
                hover_name="project_id",
                hover_data={
                    "land_id": True,
                    "district": True,
                    "actual_delay_days": True,
                    "risk_score": ":.1f",
                    "court_case": True,
                    "latitude": False,
                    "longitude": False
                },
                zoom=7,
                height=650,
                mapbox_style="carto-darkmatter"
            )
        
        fig_map.update_layout(
            margin=dict(l=0, r=0, t=0, b=0),
            legend=dict(
                title="Risk Category",
                yanchor="top",
                y=0.98,
                xanchor="left",
                x=0.02,
                bgcolor="rgba(15, 23, 42, 0.8)",
                font=dict(color="#F8FAFC")
            )
        )
        
        st.plotly_chart(fig_map, use_container_width=True)

# ----------------------------------------------------
# TAB 6: CONTINUOUS LEARNING & RETRAINING
# ----------------------------------------------------
if "🔄 Continuous Learning" in tab_dict:
    with tab_dict["🔄 Continuous Learning"]:
        st.markdown("### 🔄 Continuous Model Learning & Dataset Ingestion Engine")
        st.markdown("Incorporate new ground-truth project outcomes into the AI model, evaluate performance metric shifts, and hot-swap active model bundles.")
        
        cl_col1, cl_col2 = st.columns([1.2, 1])
        
        with cl_col1:
            st.markdown("#### 1. Ingest New Ground-Truth Land Acquisition Data")
            st.info("Upload a CSV dataset containing newly completed land acquisition records. The schema will be validated automatically before retrain trigger.")
            
            uploaded_file = st.file_uploader("Choose Land Records CSV File", type=["csv"])
            retrain_notes = st.text_input("Ingestion & Training Session Notes", "Q3 District Revenue Ground-Truth Update")
            
            if check_permission(user_role, "continuous_learning_retrain"):
                btn_retrain = st.button("🚀 Trigger Model Continuous Retraining Pipeline", type="primary", use_container_width=True)
            else:
                btn_retrain = False
                st.warning("🔒 Note: Your role allows Data Ingestion preview, but model retraining is restricted to Admin role.")
                
            if btn_retrain:
                if uploaded_file is not None:
                    try:
                        new_df = pd.read_csv(uploaded_file)
                        with st.spinner("Processing dataset, computing feature transformations, and retraining XGBoost/RandomForest models..."):
                            version_entry, new_bundle = ingest_new_data_and_retrain(
                                new_df=new_df,
                                username=current_user["username"],
                                notes=retrain_notes
                            )
                        st.success(f"✅ Retraining Complete! Generated Model Version `{version_entry['version_id']}` with {version_entry['data_points']:,} total project samples.")
                        st.balloons()
                        st.rerun()
                    except Exception as e:
                        st.error(f"Retraining Error: {e}")
                else:
                    # Provide automated sample continuous learning trigger if no file uploaded
                    st.warning("No CSV uploaded. Would you like to execute continuous learning using internal incremental batch generator?")
                    if st.button("⚡ Run Continuous Learning Demo (Augment 100 Verified Records)"):
                        try:
                            # Generate clean synthetic batch from existing distribution for demo
                            sample_df = df_raw.sample(n=100, replace=True).copy()
                            sample_df['actual_delay_days'] += np.random.normal(5, 2, 100)
                            with st.spinner("Executing dynamic continuous retraining..."):
                                version_entry, new_bundle = ingest_new_data_and_retrain(
                                    new_df=sample_df,
                                    username=current_user["username"],
                                    notes="Incremental 100-sample demo retraining"
                                )
                            st.success(f"✅ Model successfully retrained! Active Version updated to `{version_entry['version_id']}`.")
                            st.rerun()
                        except Exception as e:
                            st.error(f"Error during demo retrain: {e}")

        with cl_col2:
            st.markdown("#### 📊 Active Model Metric Drift & Version Registry")
            history = get_model_history()
            
            if history:
                active_v = get_active_version_info()
                if active_v:
                    st.markdown(f"""
                    <div style="background: rgba(56, 189, 248, 0.1); border: 1px solid #38BDF8; border-radius: 12px; padding: 16px; margin-bottom: 16px;">
                        <h4 style="color:#38BDF8; margin:0;">Active Model Version: <code>{active_v.get('version_id')}</code></h4>
                        <p style="font-size:13px; color:#CBD5E1; margin-top:4px;">
                            Total Training Data: <b>{active_v.get('data_points', 0):,} records</b><br>
                            Last Trained: <b>{active_v.get('timestamp', '')[:19].replace('T', ' ')}</b> by <b>{active_v.get('trained_by', 'System')}</b>
                        </p>
                    </div>
                    """, unsafe_allow_html=True)
                    
                df_hist = pd.DataFrame(history)
                if not df_hist.empty:
                    disp_hist = df_hist[['version_id', 'status', 'data_points', 'trained_by', 'notes']].copy()
                    st.dataframe(disp_hist, height=220, use_container_width=True)
            else:
                st.info("No model versions recorded yet. Initial baseline is active.")

            if check_permission(user_role, "manage_model_versions") and len(history) > 1:
                st.markdown("---")
                st.markdown("#### ⏪ Version Rollback System")
                rollback_id = st.selectbox("Select Model Version to Rollback", [v["version_id"] for v in history if v.get("status") != "Active"])
                if st.button("⏪ Rollback Active Model to Selected Version"):
                    try:
                        rollback_model_version(rollback_id, username=current_user["username"])
                        st.success(f"Successfully rolled back active model bundle to {rollback_id}.")
                        st.rerun()
                    except Exception as e:
                        st.error(f"Rollback error: {e}")

# ----------------------------------------------------
# TAB 7: GOVERNMENT SYSTEMS REST API
# ----------------------------------------------------
if "🔌 Government APIs" in tab_dict:
    with tab_dict["🔌 Government APIs"]:
        st.markdown("### 🔌 External & Government Systems REST API Portal")
        st.markdown("Standardized API endpoints for integration with PM Gati Shakti National Master Plan, State Bhoomi Land Records, CPGRAMS, and NHAI GIS systems.")
        
        api_t1, api_t2, api_t3 = st.tabs(["⚡ Live REST Playground", "📜 API Code Snippets & Documentation", "🔑 Active API Credentials"])
        
        with api_t1:
            st.markdown("#### Test REST API Endpoints Live")
            endpoint_choice = st.selectbox("Select API Endpoint", [
                "POST /api/v1/predict (Single Project Risk Score)",
                "GET /api/v1/health (System Health & Active Version)",
                "GET /api/v1/metrics (Model Evaluation Metrics)",
                "POST /api/v1/ingest (External Data Batch Ingestion)"
            ])
            
            selected_api_key = st.text_input("X-API-Key Header", "gov_sih_key_2026")
            
            if endpoint_choice == "GET /api/v1/health":
                active_info = get_active_version_info()
                res_json = {
                    "status": "HEALTHY",
                    "active_model_version": active_info.get("version_id", "v1.0.0") if active_info else "v1.0.0",
                    "dataset_points": active_info.get("data_points", 1000) if active_info else 1000,
                    "timestamp": datetime.datetime.now().isoformat()
                }
                st.json(res_json)
            elif endpoint_choice == "GET /api/v1/metrics":
                res_json = {
                    "system": "PM Gati Shakti Portal",
                    "active_version": active_version_info.get("version_id", "v1.0.0") if active_version_info else "v1.0.0",
                    "metrics": test_metrics
                }
                st.json(res_json)
            elif endpoint_choice == "POST /api/v1/predict":
                st.markdown("##### Sample Request Payload")
                sample_req = {
                    "district": "Bengaluru Urban",
                    "taluk": "North",
                    "village": "Yelahanka",
                    "land_type": "Agricultural",
                    "ownership_type": "Private",
                    "survey_status": "Completed",
                    "notification_status": "Section 4 Issued",
                    "document_status": "Verified",
                    "land_dispute": "No",
                    "compensation_dispute": "No",
                    "court_case": "No",
                    "compensation_status": "Disbursed",
                    "approval_status": "Approved",
                    "acquisition_stage": "Notification Stage",
                    "rehabilitation_required": "No",
                    "project_type": "Highway / Road Expansion",
                    "latitude": 13.0827,
                    "longitude": 77.5877,
                    "land_area": 25.5,
                    "number_of_owners": 4,
                    "number_of_objections": 2,
                    "department_count": 3,
                    "days_in_current_stage": 90,
                    "previous_delay_days": 15.0,
                    "stakeholder_responsiveness_score": 7.5,
                    "compensation_amount_lakhs": 150.0,
                    "compensation_disbursed_pct": 80.0,
                    "dept_past_avg_delay_days": 45.0
                }
                st.json(sample_req)
                
                if st.button("🚀 Execute Simulated REST Call"):
                    log_event(
                        username=f"API:PM Gati Shakti",
                        role="Officer",
                        action="API_SINGLE_PREDICT",
                        status="SUCCESS",
                        details={"district": "Bengaluru Urban", "risk_category": "Medium"}
                    )
                    st.success("200 OK - Prediction Computed")
                    st.json({
                        "status": "SUCCESS",
                        "source_system": "PM Gati Shakti Portal",
                        "prediction": {
                            "risk_score": 42.5,
                            "risk_category": "Medium",
                            "delay_probability": 0.4250,
                            "predicted_delay_days": 235.0
                        }
                    })
            elif endpoint_choice == "POST /api/v1/ingest":
                st.markdown("##### Batch Ingestion Payload Schema")
                st.json({
                    "source_system": "Karnataka Bhoomi Land Records",
                    "records": "[List of Land Acquisition records JSON objects]",
                    "notes": "Q3 Automated Synchronization"
                })

        with api_t2:
            st.markdown("#### Integration Code Generator for External Developers")
            st.code("""
# Python Integration Example for PM Gati Shakti / State Bhoomi Engineers
import requests

API_URL = "http://localhost:8000/api/v1/predict"
HEADERS = {
    "X-API-Key": "gov_sih_key_2026",
    "Content-Type": "application/json"
}

payload = {
    "district": "Bengaluru Urban",
    "taluk": "North",
    "village": "Yelahanka",
    "land_type": "Agricultural",
    "ownership_type": "Private",
    "survey_status": "Completed",
    "notification_status": "Section 4 Issued",
    "document_status": "Verified",
    "land_dispute": "No",
    "compensation_dispute": "No",
    "court_case": "No",
    "compensation_status": "Disbursed",
    "approval_status": "Approved",
    "acquisition_stage": "Notification Stage",
    "rehabilitation_required": "No",
    "project_type": "Highway / Road Expansion",
    "latitude": 13.0827,
    "longitude": 77.5877,
    "land_area": 25.5,
    "number_of_owners": 4,
    "number_of_objections": 2,
    "department_count": 3,
    "days_in_current_stage": 90,
    "previous_delay_days": 15.0,
    "stakeholder_responsiveness_score": 7.5,
    "compensation_amount_lakhs": 150.0,
    "compensation_disbursed_pct": 80.0,
    "dept_past_avg_delay_days": 45.0
}

response = requests.post(API_URL, json=payload, headers=HEADERS)
print("Risk Score:", response.json()["prediction"]["risk_score"])
            """, language="python")
            
            st.markdown("##### cURL Command")
            st.code("""
curl -X POST "http://localhost:8000/api/v1/predict" \
     -H "X-API-Key: gov_sih_key_2026" \
     -H "Content-Type: application/json" \
     -d '{"district":"Bengaluru Urban","project_type":"Highway / Road Expansion","latitude":13.08,"longitude":77.58,"land_area":25.5,"number_of_owners":4,"number_of_objections":2,"department_count":3,"days_in_current_stage":90,"previous_delay_days":15,"stakeholder_responsiveness_score":7.5,"compensation_amount_lakhs":150,"compensation_disbursed_pct":80,"dept_past_avg_delay_days":45,"taluk":"North","village":"Yelahanka","land_type":"Agricultural","ownership_type":"Private","survey_status":"Completed","notification_status":"Section 4 Issued","document_status":"Verified","land_dispute":"No","compensation_dispute":"No","court_case":"No","compensation_status":"Disbursed","approval_status":"Approved","acquisition_stage":"Notification Stage","rehabilitation_required":"No"}'
            """, language="bash")

        with api_t3:
            st.markdown("#### Registered External System API Keys")
            st.table(pd.DataFrame([
                {"API Key": "gov_sih_key_2026", "System Name": "PM Gati Shakti National Master Plan", "Role": "Officer", "Status": "Active"},
                {"API Key": "bhoomi_integration_key", "System Name": "State Bhoomi Land Revenue Portal", "Role": "Officer", "Status": "Active"},
                {"API Key": "admin_secret_key_2026", "System Name": "Central Infrastructure Ministry Backend", "Role": "Admin", "Status": "Active"}
            ]))

# ----------------------------------------------------
# TAB 8: SECURITY & AUDIT LOGS
# ----------------------------------------------------
if "🛡️ Security & Audit Logs" in tab_dict:
    with tab_dict["🛡️ Security & Audit Logs"]:
        st.markdown("### 🛡️ Enterprise Security, RBAC & Audit Log Trail")
        st.markdown("Immutable record of system activities, user authentication, risk predictions, model retraining, and external API requests.")
        
        audit_logs_df = get_audit_logs(limit=300)
        
        # Security Metrics
        s_col1, s_col2, s_col3, s_col4 = st.columns(4)
        with s_col1:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Total Audited Events</div>
                <div class="metric-value">{len(audit_logs_df):,}</div>
            </div>
            """, unsafe_allow_html=True)
        with s_col2:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Security Posture</div>
                <div class="metric-value" style="color:#00CC96;">ENFORCED</div>
            </div>
            """, unsafe_allow_html=True)
        with s_col3:
            failed_logins = len(audit_logs_df[audit_logs_df['status'] == 'DENIED']) if not audit_logs_df.empty else 0
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Failed Auth Attempts</div>
                <div class="metric-value" style="color:{'#FF4B4B' if failed_logins > 0 else '#F8FAFC'};">{failed_logins}</div>
            </div>
            """, unsafe_allow_html=True)
        with s_col4:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Logged-In User Role</div>
                <div class="metric-value" style="color:#38BDF8;">{user_role}</div>
            </div>
            """, unsafe_allow_html=True)
            
        st.markdown("<br>", unsafe_allow_html=True)
        
        # Log Filter Controls
        col_lf1, col_lf2, col_lf3 = st.columns([1, 1, 2])
        with col_lf1:
            all_actions = ["All"] + sorted(audit_logs_df['action'].unique().tolist()) if not audit_logs_df.empty else ["All"]
            filter_action = st.selectbox("Filter Action Type", all_actions)
        with col_lf2:
            all_roles = ["All"] + sorted(audit_logs_df['role'].unique().tolist()) if not audit_logs_df.empty else ["All"]
            filter_role = st.selectbox("Filter User Role", all_roles)
        with col_lf3:
            log_search = st.text_input("🔍 Search Audit Trail (User, Action, ID, Details)")
            
        filtered_logs = get_audit_logs(
            limit=200,
            action_filter=filter_action,
            role_filter=filter_role,
            search_term=log_search
        )
        
        st.dataframe(filtered_logs, height=450, use_container_width=True)
        
        if check_permission(user_role, "export_audit_logs") and not filtered_logs.empty:
            csv_logs = filtered_logs.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="📥 Export Security Audit Log CSV",
                data=csv_logs,
                file_name=f"audit_trail_{datetime.date.today()}.csv",
                mime="text/csv"
            )
