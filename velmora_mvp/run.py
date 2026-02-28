"""
Velmora MVP - Main Orchestration Script
End-to-end pipeline: ingest → features → train → evaluate → launch dashboard
"""

import sys
import os
from pathlib import Path
import argparse
import subprocess

# Add project root to path
project_root = Path(__file__).parent
sys.path.append(str(project_root))


def run_ingestion():
    """Run data ingestion"""
    print("\n" + "="*80)
    print(" "*25 + "STEP 1: DATA INGESTION")
    print("="*80 + "\n")
    
    os.chdir(project_root / "ingestion")
    
    from ingestion.ingest_data import BondDataIngestion
    
    ingestion = BondDataIngestion(str(project_root / "config.yaml"))
    data = ingestion.run_ingestion()
    
    # Save data
    for name, df in data.items():
        if isinstance(df, dict):
            # Handle dict of dataframes (global_bonds)
            for ticker, ticker_df in df.items():
                filepath = project_root / "data" / "raw" / f"{name}_{ticker}.csv"
                ticker_df.to_csv(filepath)
                print(f"✓ Saved {filepath}")
        else:
            filepath = project_root / "data" / "raw" / f"{name}.csv"
            df.to_csv(filepath, index=('date' in df.columns or 'Date' in df.columns))
            print(f"✓ Saved {filepath}")
    
    os.chdir(project_root)
    
    print("\n✅ Data ingestion complete!")
    return True


def run_feature_engineering():
    """Run feature engineering"""
    print("\n" + "="*80)
    print(" "*23 + "STEP 2: FEATURE ENGINEERING")
    print("="*80 + "\n")
    
    os.chdir(project_root / "features")
    
    import pandas as pd
    from features.feature_engineering import BondFeatureEngineering
    
    # Load raw data
    events_df = pd.read_csv(project_root / "data" / "raw" / "issuance_events.csv")
    trading_df = pd.read_csv(project_root / "data" / "raw" / "trading.csv")
    sentiment_df = pd.read_csv(project_root / "data" / "raw" / "sentiment.csv", 
                               index_col=0, parse_dates=True)
    macro_df = pd.read_csv(project_root / "data" / "raw" / "macro.csv", 
                           index_col=0, parse_dates=True)
    
    # Create features
    feature_eng = BondFeatureEngineering(str(project_root / "config.yaml"))
    modeling_df = feature_eng.create_modeling_dataset(
        trading_df, events_df, sentiment_df, macro_df
    )
    
    # Save
    output_path = project_root / "data" / "processed" / "modeling_dataset.csv"
    modeling_df.to_csv(output_path, index=False)
    print(f"\n✓ Saved {output_path}")
    
    os.chdir(project_root)
    
    print("\n✅ Feature engineering complete!")
    return True


def run_training():
    """Run model training"""
    print("\n" + "="*80)
    print(" "*26 + "STEP 3: MODEL TRAINING")
    print("="*80 + "\n")
    
    os.chdir(project_root / "training")
    
    import pandas as pd
    from training.train_models import BondDemandTrainer
    
    # Load data
    df = pd.read_csv(project_root / "data" / "processed" / "modeling_dataset.csv")
    
    # Define feature groups
    feature_groups = {
        'supply': ['issuance_size_pct', 'unlocked_float_pct', 
                  'days_since_last_issuance', 'concentration_ratio'],
        'liquidity': ['turnover', 'amihud_illiquidity', 'bid_ask_spread',
                     'volume_elasticity', 'price_impact'],
        'behavior': ['sentiment_delta', 'retail_attention', 
                    'sentiment_elasticity', 'attention_spike'],
        'regime': ['volatility_regime', 'interest_rate_level',
                  'fx_volatility', 'market_stress_index']
    }
    
    # Initialize trainer
    trainer = BondDemandTrainer(str(project_root / "config.yaml"))
    
    # Prepare data
    train_df, val_df, test_df = trainer.prepare_data(df)
    
    # Train LightGBM
    features = (feature_groups['supply'] + feature_groups['liquidity'] + 
               feature_groups['behavior'] + feature_groups['regime'] + 
               ['price_offset'])
    
    try:
        lgb_model = trainer.train_lightgbm(train_df, val_df, features)
        
        # Save LightGBM model
        import joblib
        joblib.dump(lgb_model, project_root / "models" / "lightgbm_model.pkl")
        print("\n✓ Saved LightGBM model")
    except Exception as e:
        print(f"⚠️  LightGBM training failed: {e}")
    
    # Train Deep Model
    try:
        deep_model = trainer.train_deep_model(train_df, val_df, feature_groups, epochs=50)
        
        # Save Deep Model
        import torch
        torch.save(deep_model.state_dict(), project_root / "models" / "deep_model.pt")
        print("\n✓ Saved Deep Model")
    except Exception as e:
        print(f"⚠️  Deep model training failed: {e}")
    
    # Evaluate (if both models trained successfully)
    try:
        if 'lgb_model' in locals():
            lgb_metrics = trainer.evaluate_model(lgb_model, test_df, feature_groups, 'lightgbm')
        
        if 'deep_model' in locals():
            deep_metrics = trainer.evaluate_model(deep_model, test_df, feature_groups, 'deep')
    except Exception as e:
        print(f"⚠️  Evaluation failed: {e}")
    
    os.chdir(project_root)
    
    print("\n✅ Model training complete!")
    return True


def launch_dashboard():
    """Launch Streamlit dashboard"""
    print("\n" + "="*80)
    print(" "*24 + "STEP 4: LAUNCHING DASHBOARD")
    print("="*80 + "\n")
    
    app_path = project_root / "app" / "app.py"
    
    print("🚀 Starting Velmora Dashboard...")
    print(f"📍 Navigate to: http://localhost:8501")
    print("\n💡 Press Ctrl+C to stop the server\n")
    
    subprocess.run([
        "streamlit", "run", str(app_path),
        "--server.port", "8501",
        "--server.address", "localhost"
    ])


def main():
    """Main orchestration function"""
    parser = argparse.ArgumentParser(description="Velmora MVP - Bond Demand Prediction System")
    parser.add_argument(
        "--skip-ingestion", 
        action="store_true",
        help="Skip data ingestion (use existing data)"
    )
    parser.add_argument(
        "--skip-features",
        action="store_true",
        help="Skip feature engineering (use existing features)"
    )
    parser.add_argument(
        "--skip-training",
        action="store_true",
        help="Skip model training (use existing models)"
    )
    parser.add_argument(
        "--dashboard-only",
        action="store_true",
        help="Launch dashboard only (skip all pipeline steps)"
    )
    
    args = parser.parse_args()
    
    # Print header
    print("\n")
    print("="*80)
    print(" "*20 + "VELMORA MVP - BOND DEMAND PREDICTOR")
    print(" "*18 + "Kazakhstan Bond Market Intelligence")
    print("="*80)
    print("\n📊 Production-Grade Bond Demand Absorption Prediction System")
    print("🎯 Transfer Learning • Deep Learning • Bayesian Modeling")
    print("🚀 Interactive Dashboard • Risk Analytics • Scenario Planning\n")
    print("="*80 + "\n")
    
    try:
        if not args.dashboard_only:
            # Step 1: Data Ingestion
            if not args.skip_ingestion:
                run_ingestion()
            else:
                print("\n⏭️  Skipping data ingestion (using existing data)")
            
            # Step 2: Feature Engineering
            if not args.skip_features:
                run_feature_engineering()
            else:
                print("\n⏭️  Skipping feature engineering (using existing features)")
            
            # Step 3: Model Training
            if not args.skip_training:
                run_training()
            else:
                print("\n⏭️  Skipping model training (using existing models)")
        else:
            print("\n⏭️  Skipping pipeline steps (dashboard only mode)")
        
        # Step 4: Launch Dashboard
        launch_dashboard()
    
    except KeyboardInterrupt:
        print("\n\n⚠️  Process interrupted by user")
        sys.exit(0)
    except Exception as e:
        print(f"\n\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
