# 📖 Velmora MVP - Comprehensive Usage Guide

## Table of Contents

1. [Installation](#installation)
2. [Running the System](#running-the-system)
3. [Understanding the Output](#understanding-the-output)
4. [Dashboard User Guide](#dashboard-user-guide)
5. [Configuration](#configuration)
6. [API Usage](#api-usage)
7. [Production Deployment](#production-deployment)
8. [Best Practices](#best-practices)

---

## Installation

### Prerequisites

- Python 3.11 or higher
- 8GB RAM minimum (16GB recommended)
- Internet connection (for initial data download)
- Optional: CUDA-compatible GPU for faster training

### Step-by-Step Installation

```bash
# 1. Extract the ZIP file
unzip velmora_mvp.zip
cd velmora_mvp

# 2. (Optional) Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Verify installation
python -c "import torch; import lightgbm; import streamlit; print('✅ Installation successful!')"
```

---

## Running the System

### Option 1: Full Pipeline (First Time)

```bash
python run.py
```

**What happens**:
1. ⏱️ **Data Ingestion** (~1-2 min)
   - Fetches global bond market data
   - Generates synthetic Kazakhstan bond events
   - Downloads macro and sentiment data

2. ⚙️ **Feature Engineering** (~30 sec)
   - Computes liquidity metrics
   - Calculates behavioral indicators
   - Generates regime features

3. 🤖 **Model Training** (~3-5 min)
   - Trains LightGBM baseline
   - Trains Deep Conditional Demand Network
   - Evaluates on test set

4. 🚀 **Dashboard Launch**
   - Opens browser to http://localhost:8501
   - Interactive interface ready

**Total Time**: ~5-8 minutes

### Option 2: Skip Steps (Faster)

```bash
# Skip data ingestion (use existing data)
python run.py --skip-ingestion

# Skip training (use existing models)
python run.py --skip-training

# Dashboard only (fastest)
python run.py --dashboard-only
```

### Option 3: Individual Components

```bash
# Run data ingestion only
cd ingestion
python ingest_data.py

# Run feature engineering only
cd features
python feature_engineering.py

# Run training only
cd training
python train_models.py

# Run dashboard only
cd app
streamlit run app.py
```

---

## Understanding the Output

### Console Output

```
================================================================================
                    VELMORA MVP - BOND DEMAND PREDICTOR
                  Kazakhstan Bond Market Intelligence
================================================================================

📊 Production-Grade Bond Demand Absorption Prediction System
🎯 Transfer Learning • Deep Learning • Bayesian Modeling
🚀 Interactive Dashboard • Risk Analytics • Scenario Planning

================================================================================

============================================================
STEP 1: DATA INGESTION
============================================================

Fetching global bond market data...
✓ Fetched ^TNX: 1260 rows
✓ Fetched TLT: 1260 rows
✓ Fetched LQD: 1260 rows

Fetching macroeconomic data...
✓ Generated macro data: 1826 rows

Fetching sentiment data...
✓ Generated sentiment data: 365 rows

Generating 50 synthetic issuance events...
✓ Generated 50 issuance events

Generating trading data around issuance events...
✓ Generated trading data: 4500 rows

============================================================
DATA INGESTION COMPLETE
============================================================
```

### Model Training Output

```
============================================================
TRAINING LIGHTGBM BASELINE
============================================================

Train: 200 samples (40 events)
Val: 50 samples (10 events)

[LightGBM] [Info] Start training from score 1.234567
[LightGBM] [Info] Training finished. Best iteration: 234

Validation Metrics:
  MAE: 0.1234
  RMSE: 0.1856

Top 10 Features:
           feature  importance
     price_offset      3245.2
 issuance_size_pct      2134.5
          turnover      1876.3
             ...          ...
```

---

## Dashboard User Guide

### Main Interface

```
┌─────────────────────────────────────────────────────────────┐
│         📊 Velmora - Bond Demand Risk Intelligence          │
├─────────────────────────────────────────────────────────────┤
│ ┌─────────┐ ┌────────────┐ ┌─────────────┐ ┌───────────┐  │
│ │Expected │ │P(Under-sub)│ │Expected US  │ │Risk Score │  │
│ │  DAR    │ │   25.3%    │ │    5.2%     │ │ 🟡 45/100 │  │
│ │  1.15   │ │            │ │             │ │           │  │
│ └─────────┘ └────────────┘ └─────────────┘ └───────────┘  │
├─────────────────────────────────────────────────────────────┤
│ [Risk Surface] [Scenarios] [Attribution] [Data Explorer]   │
└─────────────────────────────────────────────────────────────┘
```

### Sidebar Controls

#### 1. Price/Yield Offset
- **Range**: -15% to +15%
- **Default**: 0% (at par)
- **Interpretation**:
  - **Negative** = Discount (below par, higher yield)
  - **Positive** = Premium (above par, lower yield)
  - **Zero** = At par

**Example**:
- `-5%` = Bond priced at 95 (5% discount)
- `+3%` = Bond priced at 103 (3% premium)

#### 2. Outstanding Supply Ratio (OSR)
- **Range**: 5% to 50%
- **Default**: 20%
- **Definition**: New issuance size ÷ Total outstanding

**Example**:
- Total outstanding: $1 billion
- New issuance: $200 million
- OSR = 20%

**Guidelines**:
- **< 10%**: Small issuance, minimal impact
- **10-25%**: Typical issuance, moderate attention
- **> 25%**: Large issuance, significant supply shock

#### 3. Market Stress Level
- **Range**: -2 to +2
- **Default**: 0 (neutral)
- **Interpretation**:
  - **-2**: Extremely calm, risk-on
  - **-1**: Calm
  - **0**: Neutral
  - **+1**: Elevated stress
  - **+2**: High stress, risk-off

**Indicators**:
- Combine VIX, credit spreads, FX volatility
- Check recent market events
- Assess investor sentiment

### Tab 1: Risk Surface

#### 2D Heatmap

```
     Price Offset (%)
      -15 -10  -5   0  +5 +10 +15
      ┌──┬──┬──┬──┬──┬──┬──┐
  50% │░░│░░│▒▒│▓▓│██│██│██│  Higher
  40% │░░│▒▒│▒▒│▓▓│▓▓│██│██│  OSR
  30% │░░│▒▒│▓▓│▓▓│▓▓│██│██│  ▼
  20% │▒▒│▓▓│▓▓│░░│▒▒│▓▓│██│  Lower
  10% │▓▓│▓▓│░░│░░│▒▒│▒▒│▓▓│  OSR
  5%  │░░│░░│░░│░░│░░│▒▒│▒▒│
      └──┴──┴──┴──┴──┴──┴──┘
       ← Lower Price    Higher Price →

Legend:
░░ = DAR > 1.5 (Strong demand)
▒▒ = DAR 1.0-1.5 (Healthy)
▓▓ = DAR 0.7-1.0 (Marginal)
██ = DAR < 0.7 (Weak)
```

**How to Read**:
1. Locate your OSR on Y-axis
2. Find your price offset on X-axis
3. Color shows expected DAR
4. White contour lines show P(failure)
5. Red X marks critical threshold (DAR = 1.0)

**Example Reading**:
- OSR = 20%, Price = -5%
- Color: Light green (DAR ≈ 1.3)
- Contour: Inside 20% probability line
- ✅ Safe to proceed

#### 3D Surface

**Navigation**:
- **Click + Drag**: Rotate
- **Scroll**: Zoom
- **Right-click + Drag**: Pan
- **Double-click**: Reset view

**Red Plane**: Failure threshold (DAR = 1.0)
- **Above plane**: Over-subscribed
- **Below plane**: Under-subscribed

### Tab 2: Scenario Analysis

#### Scenario Comparison Table

| Scenario | Price Offset | Expected DAR | DAR Range (95% CI) | P(Failure) | Risk Level |
|----------|--------------|--------------|-------------------|------------|------------|
| Conservative | -5.0% | 1.45 | 1.20 - 1.70 | 8.2% | 🟢 Low |
| Base | 0.0% | 1.15 | 0.85 - 1.45 | 25.3% | 🟡 Medium |
| Aggressive | +5.0% | 0.82 | 0.50 - 1.14 | 62.7% | 🔴 High |

**Decision Framework**:

1. **Conservative** (when)
   - First-time issuer
   - Uncertain market conditions
   - Must ensure success
   - Can afford lower proceeds

2. **Base** (when)
   - Established issuer
   - Normal market conditions
   - Balanced risk/return
   - Standard practice

3. **Aggressive** (when)
   - Strong track record
   - Favorable conditions
   - High confidence
   - Premium pricing justified

#### Risk-Reward Frontier

```
DAR
2.0 │                    ╱
1.8 │                  ╱
1.6 │                ╱
1.4 │              ╱
1.2 │            ╱
1.0 │ ─────────╱          ← Critical threshold
0.8 │        ╱
0.6 │      ╱
0.4 │    ╱
    └─────────────────────── Price Offset
      -15  -10  -5   0  +5  +10  +15

    P(Failure) line (dashed)
```

**Optimal Zone**: Where curve is steep
- Small price reduction → Large DAR increase
- Typically around -3% to -5%

### Tab 3: Risk Attribution

#### Waterfall Chart

```
     1.0  Base DAR
     +0.10  Price Effect (+2% price → +0.10 DAR)
     -0.30  Supply Shock (20% OSR → -0.30 DAR)
     +0.15  Liquidity boost
     -0.10  Market stress
     ─────
     0.85  Final DAR
```

**Interpretation**:
- Green bars = Positive contributors
- Red bars = Negative contributors
- Largest bars = Key drivers

**Example Insights**:
- "Supply shock is main risk factor"
- "Price discount partially offsets supply"
- "Market stress adds extra pressure"

### Tab 4: Data Explorer

- **Historical Events**: Browse past issuances
- **DAR Distribution**: See typical outcomes
- **Correlations**: Price vs. DAR relationship
- **Feature Stats**: Summary statistics

---

## Configuration

### Key Config Parameters

```yaml
# config.yaml

data:
  lookback_years: 5  # Historical data window
  
  price_offsets:     # Price points to model
    - -0.10
    - -0.05
    - 0.00
    - +0.05
    - +0.10

models:
  lightgbm:
    learning_rate: 0.05  # Lower = more careful
    num_leaves: 31       # Higher = more complex
    
  deep_net:
    training:
      epochs: 200        # More epochs = better fit
      batch_size: 64     # Memory vs. stability
      early_stopping: 20 # Patience

training:
  validation_split: 0.2  # 20% for validation
  test_split: 0.1        # 10% for testing

risk:
  failure_threshold: 1.0  # DAR threshold
  probability_threshold: 0.5  # Risk flag
```

### Customization Examples

#### Example 1: More Conservative Risk Thresholds

```yaml
risk:
  failure_threshold: 1.2  # Flag if DAR < 1.2
  probability_threshold: 0.3  # Flag at 30% risk
```

#### Example 2: Finer Price Grid

```yaml
data:
  price_offsets:
    - -0.15
    - -0.10
    - -0.05
    - -0.025  # Finer granularity
    - 0.00
    - +0.025
    - +0.05
    - +0.10
    - +0.15
```

---

## Best Practices

### 1. Data Quality
✅ **Do**:
- Validate data sources regularly
- Check for outliers
- Monitor data freshness

❌ **Don't**:
- Use stale data (>1 month old)
- Ignore missing values
- Skip data validation

### 2. Model Usage
✅ **Do**:
- Retrain monthly
- Validate predictions vs. actuals
- Use ensemble (LightGBM + Deep Learning)
- Respect uncertainty intervals

❌ **Don't**:
- Blindly trust predictions
- Ignore confidence intervals
- Use outdated models
- Over-optimize on training data

### 3. Decision Making
✅ **Do**:
- Combine model output with domain expertise
- Consider multiple scenarios
- Document assumptions
- Monitor post-issuance performance

❌ **Don't**:
- Make decisions purely on ML
- Ignore market context
- Skip stress testing
- Forget risk management

### 4. Production Deployment
✅ **Do**:
- Set up monitoring
- Implement logging
- Have rollback plan
- Test thoroughly

❌ **Don't**:
- Deploy without testing
- Ignore errors
- Skip documentation
- Forget maintenance

---

## Troubleshooting

### Common Issues

#### Issue 1: "ModuleNotFoundError"

**Problem**: Missing dependency

**Solution**:
```bash
pip install -r requirements.txt
```

#### Issue 2: "CUDA out of memory"

**Problem**: GPU memory exhausted

**Solution**:
```yaml
# In config.yaml, reduce batch size
deep_net:
  training:
    batch_size: 32  # Reduce from 64
```

Or use CPU:
```python
device = torch.device('cpu')  # Force CPU
```

#### Issue 3: Dashboard not loading

**Problem**: Port in use

**Solution**:
```bash
# Use different port
streamlit run app/app.py --server.port 8502
```

#### Issue 4: Poor predictions

**Problem**: Model not trained well

**Solution**:
1. Check training logs for errors
2. Increase epochs in config.yaml
3. Verify data quality
4. Re-run full pipeline

---

## Support

- **Documentation**: README.md, QUICKSTART.md
- **Configuration**: config.yaml (well-commented)
- **Examples**: This guide
- **Issues**: GitHub repository
- **Email**: velmora@example.com

---

**Remember**: This is a decision support tool, not a replacement for expertise. Always combine ML insights with market knowledge and risk management principles.

**Good luck! 📊🚀**
