# 🚀 Velmora MVP - Quick Start Guide

## 5-Minute Setup

### 1. Install Dependencies (2 minutes)

```bash
# Navigate to project directory
cd velmora_mvp

# Install all requirements
pip install -r requirements.txt
```

### 2. Run Full Pipeline (3 minutes)

```bash
# Run everything: data → features → training → dashboard
python run.py
```

This will:
- ✅ Ingest synthetic bond market data
- ✅ Engineer 20+ features
- ✅ Train LightGBM and Deep Learning models
- ✅ Launch interactive dashboard at http://localhost:8501

### 3. Explore Dashboard

Once the dashboard launches, try these features:

#### 📊 Main Controls (Sidebar)
- **Price Offset Slider**: Adjust pricing from -15% to +15%
- **OSR Slider**: Set Outstanding Supply Ratio (5% to 50%)
- **Market Stress**: Set market stress level (-2 to +2)

#### 🎯 Key Visualizations

**Tab 1: Risk Surface**
- View 2D heatmap or 3D surface of demand absorption
- Identify critical price thresholds
- See iso-probability curves

**Tab 2: Scenario Analysis**
- Compare Conservative/Base/Aggressive strategies
- View risk-reward frontier
- Analyze expected DAR vs. failure probability

**Tab 3: Attribution**
- See SHAP-style waterfall decomposition
- Understand which factors drive DAR
- View feature importance

**Tab 4: Data Explorer**
- Browse historical issuance events
- View DAR distributions
- Analyze correlations

---

## Common Use Cases

### Use Case 1: Evaluate New Bond Issuance

**Scenario**: You're planning to issue a new bond worth 20% of outstanding supply.

**Steps**:
1. Set **OSR = 20%**
2. Keep **Price Offset = 0%** (at par)
3. Check **Expected DAR** metric
4. If **P(Under-subscription) > 50%**, increase discount

**Decision**: If DAR < 1.0 with high probability, consider:
- Reducing price by 3-5%
- Reducing issuance size
- Waiting for better market conditions

### Use Case 2: Find Optimal Pricing

**Scenario**: What discount maximizes demand while minimizing revenue loss?

**Steps**:
1. Go to **Scenario Analysis** tab
2. View **Risk-Reward Frontier** chart
3. Find the "knee" of the curve where:
   - P(Failure) < 20%
   - Discount is minimal

**Typical Finding**: -3% to -5% discount often optimal

### Use Case 3: Stress Testing

**Scenario**: How does market stress affect demand?

**Steps**:
1. Set **Market Stress = +2** (high stress)
2. Observe change in:
   - Expected DAR (typically decreases)
   - P(Failure) (typically increases)
3. Adjust price offset to compensate

**Insight**: Each +1 stress unit typically requires -2% extra discount

---

## Customization Examples

### Example 1: Analyze Specific Bond

```python
# In app/app.py, modify the inputs:

inputs = {
    'price_offset': -0.05,  # 5% discount
    'osr': 0.25,            # 25% of outstanding
    'market_stress': 1,     # Moderate stress
}

mean_dar, lower, upper = self.predict_dar(inputs)
```

### Example 2: Add Custom Scenario

```python
# In app/app.py, extend scenarios:

scenarios = {
    'Conservative': {'price_adjustment': -0.05, 'confidence': 0.95},
    'Base': {'price_adjustment': 0.00, 'confidence': 0.68},
    'Aggressive': {'price_adjustment': 0.05, 'confidence': 0.50},
    'Fire Sale': {'price_adjustment': -0.15, 'confidence': 0.99},  # NEW
}
```

---

## Interpreting Results

### DAR Values

| DAR Range | Interpretation | Action |
|-----------|----------------|---------|
| **> 1.5** | Strong over-subscription | Could price higher |
| **1.0 - 1.5** | Healthy demand | Proceed with confidence |
| **0.7 - 1.0** | Marginal demand | Consider small discount |
| **< 0.7** | Weak demand | Large discount or delay |

### Probability of Failure

| P(DAR < 1) | Risk Level | Recommendation |
|------------|------------|----------------|
| **< 20%** | 🟢 Low Risk | Safe to proceed |
| **20-50%** | 🟡 Medium Risk | Monitor closely |
| **> 50%** | 🔴 High Risk | Reconsider terms |

### Risk Score

| Score | Color | Action |
|-------|-------|--------|
| **0-30** | 🟢 Green | Go ahead |
| **31-60** | 🟡 Yellow | Caution |
| **61-100** | 🔴 Red | Abort or revise |

---

## Troubleshooting

### Dashboard Won't Load

**Problem**: Streamlit fails to start

**Solution**:
```bash
# Check if port 8501 is in use
lsof -i :8501

# Use different port
streamlit run app/app.py --server.port 8502
```

### Models Not Found

**Problem**: "Model file not found" error

**Solution**:
```bash
# Re-run training
python run.py --skip-ingestion --skip-features
```

### Poor Predictions

**Problem**: DAR predictions seem unrealistic

**Solution**:
1. Check that data ingestion completed successfully
2. Verify feature engineering produced valid values
3. Re-train models with more epochs:
   ```python
   # In config.yaml
   deep_net:
     training:
       epochs: 200  # Increase from 100
   ```

### Slow Performance

**Problem**: Dashboard is laggy

**Solution**:
```bash
# Use LightGBM only (faster inference)
python run.py --skip-deep-model

# Or reduce grid resolution in config.yaml
# Change 20x20 grid to 10x10
```

---

## Next Steps

### 1. Connect Real Data

Replace synthetic data in `ingestion/ingest_data.py`:

```python
def fetch_kazakhstan_exchange_data(self):
    # Connect to KASE API
    import requests
    response = requests.get("https://kase.kz/api/bonds")
    return process_response(response)
```

### 2. Add Your Features

Extend `features/feature_engineering.py`:

```python
def compute_proprietary_features(self, df):
    # Add your secret sauce
    df['momentum'] = df['price'].pct_change(20)
    df['relative_volume'] = df['volume'] / df['volume'].rolling(20).mean()
    return df
```

### 3. Deploy to Production

```bash
# Build Docker container
docker build -t velmora-mvp .

# Run container
docker run -p 8501:8501 velmora-mvp

# Or deploy to cloud
# AWS: ECS/Fargate
# GCP: Cloud Run
# Azure: Container Instances
```

### 4. Set Up Monitoring

```python
# Add logging
import logging
logging.basicConfig(level=logging.INFO)

# Track predictions
from prometheus_client import Counter
predictions_counter = Counter('predictions_total', 'Total predictions')
```

---

## Getting Help

- **Documentation**: See [README.md](README.md)
- **Examples**: Check `notebooks/` directory (coming soon)
- **Issues**: GitHub Issues
- **Email**: velmora@example.com

---

## Pro Tips

1. **Start Conservative**: Begin with high confidence scenarios (95%)
2. **Validate Incrementally**: Test on historical data before production
3. **Monitor Continuously**: Track prediction vs. actual DAR
4. **Update Regularly**: Retrain models monthly as new data arrives
5. **Combine Methods**: Use both LightGBM and Deep Learning, ensemble predictions
6. **Respect Uncertainty**: Don't ignore confidence intervals
7. **Domain Knowledge**: ML is a tool, not a replacement for market expertise

---

**Happy Modeling! 📊🚀**
