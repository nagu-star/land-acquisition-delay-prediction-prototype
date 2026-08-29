# pyrefly: ignore [missing-import]
import shap
import pandas as pd
import numpy as np
# pyrefly: ignore [missing-import]
import plotly.graph_objects as go

class SHAPExplainer:
    def __init__(self, classifier, feature_names):
        self.classifier = classifier
        self.feature_names = feature_names
        try:
            self.explainer = shap.TreeExplainer(self.classifier)
        except Exception:
            self.explainer = shap.Explainer(self.classifier)

    def get_shap_values(self, X_transformed_df):
        """
        Compute SHAP values for given preprocessed DataFrame.
        Returns array of SHAP values for class 1 (delayed).
        """
        raw_shap = self.explainer(X_transformed_df)
        
        if hasattr(raw_shap, 'values'):
            vals = raw_shap.values
        else:
            vals = raw_shap
            
        # Handle 3D array (e.g. multi-class or binary outputs: [samples, features, classes])
        if len(vals.shape) == 3:
            vals = vals[:, :, 1]
            
        return vals

    def get_single_project_explanation(self, X_single_df, top_n=8):
        """
        Get top N feature drivers for a single sample.
        Returns DataFrame sorted by absolute SHAP impact.
        """
        shap_vals = self.get_shap_values(X_single_df)[0]
        feature_vals = X_single_df.iloc[0].values
        
        df_expl = pd.DataFrame({
            'feature': self.feature_names,
            'shap_value': shap_vals,
            'feature_value': feature_vals,
            'abs_shap': np.abs(shap_vals)
        }).sort_values(by='abs_shap', ascending=False)
        
        return df_expl.head(top_n)

    def create_shap_plotly_chart(self, df_top_shap, project_id=""):
        """
        Create a horizontal bar chart of top SHAP drivers using Plotly.
        Red for risk escalators (SHAP > 0), Green/Teal for risk reducers (SHAP < 0).
        """
        df_sorted = df_top_shap.sort_values(by='shap_value', ascending=True)
        
        colors = ['#FF4B4B' if val > 0 else '#00CC96' for val in df_sorted['shap_value']]
        
        fig = go.Figure()
        fig.add_trace(go.Bar(
            y=df_sorted['feature'],
            x=df_sorted['shap_value'],
            orientation='h',
            marker=dict(
                color=colors,
                line=dict(color='rgba(255, 255, 255, 0.2)', width=1)
            ),
            hovertemplate="<b>%{y}</b><br>SHAP Impact: %{x:.4f}<extra></extra>"
        ))
        
        fig.update_layout(
            title=dict(
                text=f"Top Risk Drivers & Mitigators {f'[{project_id}]' if project_id else ''}",
                font=dict(size=16, color="#E0E0E0")
            ),
            xaxis_title="SHAP Value (Impact on Delay Probability)",
            yaxis_title="Feature Driver",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(15, 23, 42, 0.6)",
            font=dict(color="#E2E8F0"),
            margin=dict(l=20, r=20, t=50, b=30),
            xaxis=dict(gridcolor="rgba(255, 255, 255, 0.1)", zerolinecolor="rgba(255, 255, 255, 0.3)"),
            yaxis=dict(gridcolor="rgba(255, 255, 255, 0.1)")
        )
        return fig
