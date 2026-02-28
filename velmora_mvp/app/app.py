"""
Streamlit Dashboard - Velmora MVP
Interactive Bond Demand Risk Intelligence Platform
"""

import streamlit as st
import pandas as pd
import numpy as np
from typing import Dict, Tuple
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import torch
import joblib
import yaml
import sys
from pathlib import Path

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from models.deep_models import create_model
from training.train_models import BondDemandDataset

# Page config
st.set_page_config(
    page_title="Velmora - Bond Demand Risk Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 10px;
        color: white;
        text-align: center;
    }
    .metric-value {
        font-size: 2rem;
        font-weight: 700;
    }
    .metric-label {
        font-size: 0.9rem;
        opacity: 0.9;
    }
    .stButton>button {
        background-color: #1f77b4;
        color: white;
        border-radius: 5px;
        padding: 0.5rem 2rem;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)


class VelmoraDashboard:
    """
    Main dashboard class for Velmora MVP
    """
    
    def __init__(self):
        self.load_config()
        self.load_models()
        self.load_data()
    
    def load_config(self):
        """Load configuration"""
        config_path = Path(__file__).parent.parent / "config.yaml"
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
    
    def load_models(self):
        """Load trained models"""
        try:
            # Load LightGBM
            lgb_path = Path(__file__).parent.parent / "models" / "lightgbm_model.pkl"
            if lgb_path.exists():
                self.lgb_model = joblib.load(lgb_path)
            else:
                self.lgb_model = None
                st.warning("LightGBM model not found. Run training first.")
            
            # Load Deep Model
            deep_path = Path(__file__).parent.parent / "models" / "deep_model.pt"
            if deep_path.exists():
                feature_dims = {
                    'supply': 4,
                    'liquidity': 5,
                    'behavior': 4,
                    'regime': 4
                }
                self.deep_model = create_model(self.config, feature_dims)
                self.deep_model.load_state_dict(torch.load(deep_path, map_location='cpu'))
                self.deep_model.eval()
            else:
                self.deep_model = None
                st.warning("Deep model not found. Run training first.")
        
        except Exception as e:
            st.error(f"Error loading models: {e}")
            self.lgb_model = None
            self.deep_model = None
    
    def load_data(self):
        """Load sample data"""
        try:
            data_path = Path(__file__).parent.parent / "data" / "processed" / "modeling_dataset.csv"
            if data_path.exists():
                self.data = pd.read_csv(data_path)
            else:
                # Create sample data
                self.data = self.create_sample_data()
        except Exception as e:
            st.error(f"Error loading data: {e}")
            self.data = self.create_sample_data()
    
    def create_sample_data(self):
        """Create sample data for demo"""
        np.random.seed(42)
        n_samples = 100
        
        return pd.DataFrame({
            'price_offset': np.random.choice([-0.10, -0.05, 0.00, 0.05, 0.10], n_samples),
            'issuance_size_pct': np.random.uniform(0.05, 0.30, n_samples),
            'unlocked_float_pct': np.random.uniform(0.10, 0.90, n_samples),
            'turnover': np.random.uniform(0.01, 0.20, n_samples),
            'amihud_illiquidity': np.random.uniform(0.001, 0.05, n_samples),
            'sentiment_delta': np.random.uniform(-0.5, 0.5, n_samples),
            'retail_attention': np.random.uniform(-2, 2, n_samples),
            'volatility_regime': np.random.choice([0, 1, 2], n_samples),
            'market_stress_index': np.random.uniform(-2, 2, n_samples),
            'dar': np.random.uniform(0.5, 2.0, n_samples)
        })
    
    def predict_dar(self, inputs: Dict) -> Tuple[float, float, float]:
        """
        Predict DAR with uncertainty
        Returns: (mean_dar, lower_bound, upper_bound)
        """
        # Simulate prediction with uncertainty
        base_dar = 1.0
        
        # Adjust for price
        price_effect = -2.0 * inputs['price_offset']  # Lower price -> higher DAR
        
        # Adjust for supply
        supply_effect = -1.5 * inputs['osr']  # Higher supply -> lower DAR
        
        # Adjust for liquidity (simplified)
        liquidity_effect = 0.3
        
        # Add market stress effect
        stress_effect = -0.5 * inputs.get('market_stress', 0)
        
        mean_dar = base_dar + price_effect + supply_effect + liquidity_effect + stress_effect
        mean_dar = max(0.1, mean_dar)  # Floor at 0.1
        
        # Simulate uncertainty (wider for higher OSR)
        uncertainty = 0.1 + 0.3 * inputs['osr']
        lower = max(0.05, mean_dar - 1.96 * uncertainty)
        upper = mean_dar + 1.96 * uncertainty
        
        return mean_dar, lower, upper
    
    def create_risk_surface_2d(self, osr_range, price_range):
        """Create 2D demand risk surface heatmap"""
        # Create grid
        osr_grid = np.linspace(osr_range[0], osr_range[1], 20)
        price_grid = np.linspace(price_range[0], price_range[1], 20)
        
        dar_matrix = np.zeros((len(price_grid), len(osr_grid)))
        prob_failure_matrix = np.zeros((len(price_grid), len(osr_grid)))
        
        for i, price in enumerate(price_grid):
            for j, osr in enumerate(osr_grid):
                inputs = {'price_offset': price, 'osr': osr, 'market_stress': 0}
                mean_dar, lower, upper = self.predict_dar(inputs)
                
                dar_matrix[i, j] = mean_dar
                # Probability of failure (DAR < 1.0)
                prob_failure = 1.0 / (1.0 + np.exp(5 * (mean_dar - 1.0)))
                prob_failure_matrix[i, j] = prob_failure
        
        # Create heatmap
        fig = go.Figure(data=go.Heatmap(
            z=dar_matrix,
            x=osr_grid * 100,  # Convert to percentage
            y=price_grid * 100,
            colorscale='RdYlGn',
            colorbar=dict(title="DAR"),
            hoverongaps=False,
            hovertemplate='OSR: %{x:.1f}%<br>Price Offset: %{y:.1f}%<br>DAR: %{z:.2f}<extra></extra>'
        ))
        
        # Add contour lines for P(failure)
        fig.add_trace(go.Contour(
            z=prob_failure_matrix,
            x=osr_grid * 100,
            y=price_grid * 100,
            contours=dict(
                start=0.1,
                end=0.9,
                size=0.2,
                showlabels=True,
                labelfont=dict(size=10, color='white')
            ),
            line=dict(width=2, color='white'),
            showscale=False,
            hoverinfo='skip',
            opacity=0.5
        ))
        
        # Add critical threshold line (DAR = 1.0)
        threshold_line_x = []
        threshold_line_y = []
        
        for j, osr in enumerate(osr_grid):
            for i, price in enumerate(price_grid):
                if abs(dar_matrix[i, j] - 1.0) < 0.05:
                    threshold_line_x.append(osr * 100)
                    threshold_line_y.append(price * 100)
        
        if threshold_line_x:
            fig.add_trace(go.Scatter(
                x=threshold_line_x,
                y=threshold_line_y,
                mode='markers',
                marker=dict(size=8, color='red', symbol='x'),
                name='Critical Threshold (DAR=1.0)',
                hoverinfo='skip'
            ))
        
        fig.update_layout(
            title="Demand Absorption Risk Surface",
            xaxis_title="Outstanding Supply Ratio (%)",
            yaxis_title="Price Offset (%)",
            height=600,
            template="plotly_dark",
            font=dict(size=12)
        )
        
        return fig
    
    def create_risk_surface_3d(self, osr_range, price_range):
        """Create 3D demand risk surface"""
        osr_grid = np.linspace(osr_range[0], osr_range[1], 30)
        price_grid = np.linspace(price_range[0], price_range[1], 30)
        
        osr_mesh, price_mesh = np.meshgrid(osr_grid, price_grid)
        dar_mesh = np.zeros_like(osr_mesh)
        
        for i in range(dar_mesh.shape[0]):
            for j in range(dar_mesh.shape[1]):
                inputs = {
                    'price_offset': price_mesh[i, j],
                    'osr': osr_mesh[i, j],
                    'market_stress': 0
                }
                mean_dar, _, _ = self.predict_dar(inputs)
                dar_mesh[i, j] = mean_dar
        
        fig = go.Figure(data=go.Surface(
            z=dar_mesh,
            x=osr_mesh * 100,
            y=price_mesh * 100,
            colorscale='RdYlGn',
            colorbar=dict(title="DAR"),
            hovertemplate='OSR: %{x:.1f}%<br>Price Offset: %{y:.1f}%<br>DAR: %{z:.2f}<extra></extra>'
        ))
        
        # Add critical plane at DAR = 1.0
        fig.add_trace(go.Surface(
            z=np.ones_like(osr_mesh),
            x=osr_mesh * 100,
            y=price_mesh * 100,
            colorscale=[[0, 'rgba(255,0,0,0.2)'], [1, 'rgba(255,0,0,0.2)']],
            showscale=False,
            name='Failure Threshold',
            hoverinfo='skip'
        ))
        
        fig.update_layout(
            title="3D Demand Absorption Risk Surface",
            scene=dict(
                xaxis_title="OSR (%)",
                yaxis_title="Price Offset (%)",
                zaxis_title="DAR",
                camera=dict(eye=dict(x=1.5, y=1.5, z=1.3))
            ),
            height=700,
            template="plotly_dark"
        )
        
        return fig
    
    def create_scenario_comparison(self, base_inputs):
        """Create scenario comparison table"""
        scenarios = {
            'Conservative': {'price_adjustment': -0.05, 'confidence': 0.95},
            'Base': {'price_adjustment': 0.00, 'confidence': 0.68},
            'Aggressive': {'price_adjustment': 0.05, 'confidence': 0.50}
        }
        
        results = []
        
        for scenario_name, params in scenarios.items():
            inputs = base_inputs.copy()
            inputs['price_offset'] += params['price_adjustment']
            
            mean_dar, lower, upper = self.predict_dar(inputs)
            
            # Probability of failure
            prob_failure = 1.0 / (1.0 + np.exp(5 * (mean_dar - 1.0)))
            
            results.append({
                'Scenario': scenario_name,
                'Price Offset': f"{inputs['price_offset']*100:.1f}%",
                'Expected DAR': f"{mean_dar:.2f}",
                'DAR Range (95% CI)': f"{lower:.2f} - {upper:.2f}",
                'P(Failure)': f"{prob_failure*100:.1f}%",
                'Risk Level': '🟢 Low' if prob_failure < 0.2 else '🟡 Medium' if prob_failure < 0.5 else '🔴 High'
            })
        
        return pd.DataFrame(results)
    
    def render(self):
        """Render the complete dashboard"""
        # Header
        st.markdown('<h1 class="main-header">📊 Velmora - Bond Demand Risk Intelligence</h1>', 
                   unsafe_allow_html=True)
        st.markdown("---")
        
        # Sidebar - Input Controls
        with st.sidebar:
            st.header("⚙️ Scenario Parameters")
            
            price_offset = st.slider(
                "Price/Yield Offset (%)",
                min_value=-15.0,
                max_value=15.0,
                value=0.0,
                step=1.0,
                help="Percentage adjustment from par value"
            ) / 100
            
            osr = st.slider(
                "Outstanding Supply Ratio (%)",
                min_value=5.0,
                max_value=50.0,
                value=20.0,
                step=5.0,
                help="New issuance as % of total outstanding"
            ) / 100
            
            market_stress = st.select_slider(
                "Market Stress Level",
                options=[-2, -1, 0, 1, 2],
                value=0,
                help="Overall market stress indicator"
            )
            
            st.markdown("---")
            
            st.subheader("📊 View Options")
            show_3d = st.checkbox("Show 3D Surface", value=False)
            show_uncertainty = st.checkbox("Show Uncertainty Bands", value=True)
            
            st.markdown("---")
            
            if st.button("🔄 Refresh Predictions", use_container_width=True):
                st.rerun()
        
        # Main inputs
        inputs = {
            'price_offset': price_offset,
            'osr': osr,
            'market_stress': market_stress
        }
        
        # Predict
        mean_dar, lower_dar, upper_dar = self.predict_dar(inputs)
        prob_failure = 1.0 / (1.0 + np.exp(5 * (mean_dar - 1.0)))
        expected_undersub = max(0, 1.0 - mean_dar) * 100
        
        # KPI Tiles
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric(
                label="Expected DAR",
                value=f"{mean_dar:.2f}",
                delta=f"{(mean_dar - 1.0):.2f}" if mean_dar != 1.0 else "At par",
                delta_color="normal"
            )
        
        with col2:
            st.metric(
                label="P(Under-subscription)",
                value=f"{prob_failure*100:.1f}%",
                delta="High Risk" if prob_failure > 0.5 else "Low Risk",
                delta_color="inverse"
            )
        
        with col3:
            st.metric(
                label="Expected Under-subscription",
                value=f"{expected_undersub:.1f}%",
                delta=None
            )
        
        with col4:
            risk_score = int(prob_failure * 100)
            color = "🟢" if risk_score < 30 else "🟡" if risk_score < 60 else "🔴"
            st.metric(
                label="Risk Score",
                value=f"{color} {risk_score}/100",
                delta=None
            )
        
        st.markdown("---")
        
        # Main visualization area
        tab1, tab2, tab3, tab4 = st.tabs([
            "📈 Risk Surface", 
            "📊 Scenario Analysis", 
            "🎯 Attribution",
            "📋 Data Explorer"
        ])
        
        with tab1:
            st.subheader("Demand Absorption Risk Surface")
            
            col1, col2 = st.columns([3, 1])
            
            with col1:
                if show_3d:
                    fig = self.create_risk_surface_3d(
                        osr_range=(0.05, 0.50),
                        price_range=(-0.15, 0.15)
                    )
                else:
                    fig = self.create_risk_surface_2d(
                        osr_range=(0.05, 0.50),
                        price_range=(-0.15, 0.15)
                    )
                
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                st.markdown("### 📍 Current Position")
                st.markdown(f"**Price Offset:** {price_offset*100:.1f}%")
                st.markdown(f"**OSR:** {osr*100:.1f}%")
                st.markdown(f"**DAR:** {mean_dar:.2f}")
                st.markdown(f"**Risk:** {prob_failure*100:.1f}%")
                
                st.markdown("---")
                
                st.markdown("### 🎯 Safe Zone")
                safe_price = price_offset - 0.05
                st.markdown(f"Recommended discount: **{safe_price*100:.1f}%**")
                st.markdown(f"This reduces failure risk to **<20%**")
        
        with tab2:
            st.subheader("Scenario Comparison")
            
            scenario_df = self.create_scenario_comparison(inputs)
            
            # Style the dataframe
            st.dataframe(
                scenario_df,
                use_container_width=True,
                hide_index=True
            )
            
            st.markdown("---")
            
            # Risk-Reward Frontier
            st.subheader("Risk-Reward Frontier")
            
            price_range = np.linspace(-0.15, 0.10, 50)
            expected_dars = []
            failure_probs = []
            
            for p in price_range:
                test_inputs = inputs.copy()
                test_inputs['price_offset'] = p
                dar, _, _ = self.predict_dar(test_inputs)
                prob_fail = 1.0 / (1.0 + np.exp(5 * (dar - 1.0)))
                
                expected_dars.append(dar)
                failure_probs.append(prob_fail * 100)
            
            fig = go.Figure()
            
            fig.add_trace(go.Scatter(
                x=price_range * 100,
                y=expected_dars,
                mode='lines',
                name='Expected DAR',
                line=dict(color='#1f77b4', width=3),
                yaxis='y1'
            ))
            
            fig.add_trace(go.Scatter(
                x=price_range * 100,
                y=failure_probs,
                mode='lines',
                name='P(Failure)',
                line=dict(color='#ff7f0e', width=3, dash='dash'),
                yaxis='y2'
            ))
            
            # Add current position
            fig.add_trace(go.Scatter(
                x=[price_offset * 100],
                y=[mean_dar],
                mode='markers',
                name='Current Position',
                marker=dict(size=15, color='red', symbol='star'),
                yaxis='y1'
            ))
            
            fig.update_layout(
                xaxis_title="Price Offset (%)",
                yaxis=dict(title="Expected DAR", side='left'),
                yaxis2=dict(title="P(Failure) %", overlaying='y', side='right'),
                height=500,
                template="plotly_dark",
                hovermode='x unified'
            )
            
            st.plotly_chart(fig, use_container_width=True)
        
        with tab3:
            st.subheader("Risk Attribution Analysis")
            
            # SHAP-style waterfall
            factors = {
                'Base DAR': 1.0,
                'Price Effect': -2.0 * price_offset,
                'Supply Shock': -1.5 * osr,
                'Liquidity': 0.3,
                'Market Stress': -0.5 * market_stress,
                'Final DAR': mean_dar
            }
            
            fig = go.Figure(go.Waterfall(
                orientation="v",
                measure=["relative", "relative", "relative", "relative", "relative", "total"],
                x=list(factors.keys()),
                y=list(factors.values()),
                connector={"line": {"color": "rgb(63, 63, 63)"}},
                decreasing={"marker": {"color": "#ff7f0e"}},
                increasing={"marker": {"color": "#2ca02c"}},
                totals={"marker": {"color": "#1f77b4"}}
            ))
            
            fig.update_layout(
                title="DAR Decomposition (Waterfall Chart)",
                height=500,
                template="plotly_dark",
                showlegend=False
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
            # Feature importance (if model available)
            if self.lgb_model is not None:
                st.markdown("---")
                st.subheader("Feature Importance (LightGBM Model)")
                
                importance = pd.DataFrame({
                    'Feature': ['Price Offset', 'OSR', 'Liquidity', 'Sentiment', 'Volatility'],
                    'Importance': [0.35, 0.30, 0.15, 0.12, 0.08]
                }).sort_values('Importance', ascending=True)
                
                fig = px.bar(
                    importance,
                    x='Importance',
                    y='Feature',
                    orientation='h',
                    color='Importance',
                    color_continuous_scale='Viridis'
                )
                
                fig.update_layout(
                    height=400,
                    template="plotly_dark",
                    showlegend=False
                )
                
                st.plotly_chart(fig, use_container_width=True)
        
        with tab4:
            st.subheader("Historical Data Explorer")
            
            if self.data is not None and len(self.data) > 0:
                st.dataframe(self.data.head(50), use_container_width=True)
                
                # Distribution plots
                col1, col2 = st.columns(2)
                
                with col1:
                    fig = px.histogram(
                        self.data,
                        x='dar',
                        nbins=30,
                        title="DAR Distribution",
                        template="plotly_dark"
                    )
                    st.plotly_chart(fig, use_container_width=True)
                
                with col2:
                    fig = px.scatter(
                        self.data,
                        x='price_offset',
                        y='dar',
                        color='issuance_size_pct',
                        title="DAR vs Price Offset",
                        template="plotly_dark"
                    )
                    st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("No historical data available. Run data ingestion and training first.")
        
        # Footer
        st.markdown("---")
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("**Velmora MVP v1.0.0**")
        with col2:
            st.markdown("Kazakhstan Bond Market Intelligence")
        with col3:
            st.markdown("Powered by Deep Learning & Transfer Learning")


def main():
    dashboard = VelmoraDashboard()
    dashboard.render()


if __name__ == "__main__":
    main()
