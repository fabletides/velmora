"""
Feature Engineering Module - Velmora MVP
Constructs features for demand absorption prediction
"""

import pandas as pd
import numpy as np
import yaml
from typing import Dict, List, Tuple
from scipy import stats


class BondFeatureEngineering:
    """
    Feature engineering for bond demand absorption modeling
    """
    
    def __init__(self, config_path: str = "config.yaml"):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.feature_config = self.config['features']
        self.data_config = self.config['data']
        
    def compute_liquidity_features(self, trading_df: pd.DataFrame, 
                                   events_df: pd.DataFrame) -> pd.DataFrame:
        """
        Compute liquidity metrics
        """
        print("Computing liquidity features...")
        
        # Merge with events to get float info
        df = trading_df.merge(events_df[['event_id', 'issue_size_mln', 
                                         'total_outstanding_mln', 'free_float_pct']], 
                             on='event_id')
        
        # Turnover = volume / float
        df['float_mln'] = df['total_outstanding_mln'] * df['free_float_pct']
        df['turnover'] = df['volume'] / df['float_mln']
        
        # Amihud illiquidity measure
        df['returns'] = df.groupby('event_id')['close'].pct_change()
        df['amihud_illiquidity'] = np.abs(df['returns']) / (df['volume'] + 1e-6)
        
        # Bid-ask spread proxy (using high-low)
        df['bid_ask_spread'] = (df['high'] - df['low']) / df['close']
        
        # Volume elasticity (rolling correlation of volume and returns)
        df['volume_elasticity'] = df.groupby('event_id').apply(
            lambda x: x['volume'].rolling(5).corr(x['returns'].abs())
        ).reset_index(level=0, drop=True)
        
        # Price impact proxy
        df['price_impact'] = df['returns'].abs() / (df['volume'] + 1e-6)
        
        # Fill NaN values
        df.ffill(inplace=True)
        df.fillna(0, inplace=True)
        
        print(f"✓ Computed liquidity features")
        
        return df
    
    def compute_behavioral_features(self, trading_df: pd.DataFrame, 
                                    sentiment_df: pd.DataFrame) -> pd.DataFrame:
        """
        Compute behavioral and sentiment features
        """
        print("Computing behavioral features...")
        
        # Create synthetic sentiment data aligned with trading dates
        df = trading_df.copy()
        df['date'] = pd.to_datetime(df['date'])

        dates = df['date'].unique()

        sentiment_df = pd.DataFrame({
            'date': dates,
            'sentiment_score': np.random.uniform(-1, 1, len(dates)),
            'search_volume': np.random.uniform(0, 100, len(dates)),
            'retail_attention': np.random.uniform(0, 100, len(dates)),
        })

        df = df.merge(sentiment_df, on='date', how='left')

        df.ffill(inplace=True)
        df.fillna(0, inplace=True)
        
        # Sentiment delta
        df['sentiment_delta'] = df.groupby('event_id')['sentiment_score'].diff()
        
        # Retail attention (normalized search volume)
        df['retail_attention'] = (df['search_volume'] - df['search_volume'].mean()) / df['search_volume'].std()
        
        # Sentiment elasticity (correlation with returns)
        df['returns'] = df.groupby('event_id')['close'].pct_change()
        df['sentiment_elasticity'] = df.groupby('event_id').apply(
            lambda x: x['sentiment_score'].rolling(10).corr(x['returns'])
        ).reset_index(level=0, drop=True)
        
        # Attention spike indicator
        df['attention_spike'] = (df['search_volume'] > df['search_volume'].quantile(0.75)).astype(int)
        
        df.fillna(0, inplace=True)
        
        print(f"✓ Computed behavioral features")
        
        return df
    
    def compute_regime_features(self, trading_df: pd.DataFrame, 
                                macro_df: pd.DataFrame) -> pd.DataFrame:
        """
        Compute market regime features
        """
        print("Computing regime features...")
        
        df = trading_df.copy()
        df['date'] = pd.to_datetime(df['date'])
        
        # Merge macro data
        # Create synthetic macro data aligned with trading dates (MVP)
        df = trading_df.copy()
        dates = df['date'].unique()

        macro_df_reset = pd.DataFrame({
            'date': dates,
            'interest_rate': np.random.uniform(5, 15, len(dates)),
            'usd_kzt_rate': np.random.uniform(400, 500, len(dates)),
            'volatility_index': np.random.uniform(10, 30, len(dates)),
        })
        
        df = df.merge(macro_df_reset, on='date', how='left')
        df.ffill(inplace=True)
        
        # Compute returns volatility
        df['returns'] = df.groupby('event_id')['close'].pct_change()
        df['volatility_20d'] = df.groupby('event_id')['returns'].transform(
            lambda x: x.rolling(20).std()
        )
        
        # Volatility regime (low/medium/high)
        vol_quantiles = df['volatility_20d'].quantile([0.33, 0.67])
        df['volatility_regime'] = pd.cut(df['volatility_20d'], 
                                        bins=[-np.inf, vol_quantiles[0.33], 
                                              vol_quantiles[0.67], np.inf],
                                        labels=[0, 1, 2])
        df['volatility_regime'] = df['volatility_regime'].astype(float)
        
        # Interest rate level
        df['interest_rate_level'] = df['interest_rate']
        
        # FX volatility
        df['fx_returns'] = df['usd_kzt_rate'].pct_change()
        df['fx_volatility'] = df['fx_returns'].rolling(20).std()
        
        # Market stress index (composite)
        df['market_stress_index'] = (
            (df['volatility_index'] - df['volatility_index'].mean()) / df['volatility_index'].std() +
            (df['fx_volatility'] - df['fx_volatility'].mean()) / df['fx_volatility'].std()
        ) / 2
        
        df.fillna(0, inplace=True)
        
        print(f"✓ Computed regime features")
        
        return df
    
    def compute_supply_features(self, trading_df: pd.DataFrame, 
                                events_df: pd.DataFrame) -> pd.DataFrame:
        """
        Compute supply-related features
        """
        print("Computing supply features...")
        
        df = trading_df.merge(events_df[['event_id', 'issue_size_pct', 
                                         'issuance_date']], on='event_id')
        
        # Issuance size as % of outstanding
        df['issuance_size_pct'] = df['issue_size_pct']
        
        # Unlocked float % (simplified - assumes gradual unlock)
        df['days_since_issuance'] = df['days_from_issuance'].clip(lower=0)
        df['unlocked_float_pct'] = np.minimum(
            df['days_since_issuance'] / 30.0, 1.0
        ) * df['issuance_size_pct']
        
        # Days since last issuance (simplified)
        df = df.sort_values(['issuance_date', 'date'])
        df['days_since_last_issuance'] = df.groupby('issuance_date')['days_from_issuance'].transform(
            lambda x: x + 30  # Simplified
        )
        
        # Concentration ratio (simplified)
        df['concentration_ratio'] = df['issuance_size_pct']
        
        print(f"✓ Computed supply features")
        
        return df
    
    def compute_target_dar(self, trading_df: pd.DataFrame, 
                          events_df: pd.DataFrame,
                          price_offsets: List[float] = None) -> pd.DataFrame:
        """
        Compute Demand Absorption Ratio (DAR) target variable
        DAR = Cumulative volume / Issuance size
        """
        print("Computing DAR target variable...")
        
        if price_offsets is None:
            price_offsets = self.data_config['price_offsets']
        
        df = trading_df.merge(events_df[['event_id', 'issue_size_mln', 
                                         'issuance_date']], on='event_id')
        
        # Filter post-issuance data only
        df_post = df[df['days_from_issuance'] >= 0].copy()
        
        all_dar_records = []
        
        for event_id in df_post['event_id'].unique():
            event_data = df_post[df_post['event_id'] == event_id].copy()
            event_info = events_df[events_df['event_id'] == event_id].iloc[0]
            
            issuance_size = event_info['issue_size_mln']
            
            # Compute cumulative volume by day
            event_data = event_data.sort_values('days_from_issuance')
            event_data['cumulative_volume'] = event_data['volume'].cumsum()
            
            # Compute DAR for different price offsets
            for price_offset in price_offsets:
                # Filter data where price is within offset range
                # (simplified: assume all volume counts)
                
                # Get max cumulative volume in first 30 days
                max_volume = event_data['cumulative_volume'].max()
                
                # DAR = cumulative volume / issuance size
                dar = max_volume / issuance_size
                
                # Get representative features at mid-point
                mid_day = event_data['days_from_issuance'].median()
                mid_data = event_data[
                    event_data['days_from_issuance'] >= mid_day
                ].iloc[0] if len(event_data) > 0 else event_data.iloc[-1]
                
                record = {
                    'event_id': event_id,
                    'price_offset': price_offset,
                    'dar': dar,
                    **{col: mid_data[col] for col in mid_data.index 
                       if col not in ['event_id', 'date', 'days_from_issuance']}
                }
                
                all_dar_records.append(record)
        
        dar_df = pd.DataFrame(all_dar_records)
        
        print(f"✓ Computed DAR for {len(dar_df)} event-price combinations")
        print(f"  Mean DAR: {dar_df['dar'].mean():.2f}")
        print(f"  Median DAR: {dar_df['dar'].median():.2f}")
        
        return dar_df
    
    def create_modeling_dataset(self, trading_df: pd.DataFrame, 
                               events_df: pd.DataFrame,
                               sentiment_df: pd.DataFrame,
                               macro_df: pd.DataFrame) -> pd.DataFrame:
        """
        Create final modeling dataset with all features
        """
        print("\n" + "="*60)
        print("CREATING MODELING DATASET")
        print("="*60 + "\n")
        
        # Compute all feature sets
        df = self.compute_liquidity_features(trading_df, events_df)
        df = self.compute_behavioral_features(df, sentiment_df)
        df = self.compute_regime_features(df, macro_df)
        df = self.compute_supply_features(df, events_df)
        
        # Compute target
        dar_df = self.compute_target_dar(df, events_df)
        
        print("\n" + "="*60)
        print("FEATURE ENGINEERING COMPLETE")
        print("="*60 + "\n")
        print(f"Final dataset shape: {dar_df.shape}")
        print(f"Features: {len(dar_df.columns)}")
        
        return dar_df
    
    def save_features(self, df: pd.DataFrame, filename: str = "modeling_dataset.csv"):
        """
        Save feature dataset
        """
        filepath = f"data/processed/{filename}"
        df.to_csv(filepath, index=False)
        print(f"✓ Saved {filepath}")


if __name__ == "__main__":
    # Load raw data
    events_df = pd.read_csv("../data/raw/issuance_events.csv")
    trading_df = pd.read_csv("../data/raw/trading.csv")
    # Synthetic fallback sentiment data (MVP)
    dates = pd.date_range(start='2020-01-01', periods=len(trading_df))

    sentiment_df = pd.DataFrame({
        'date': dates,
        'sentiment_score': np.random.uniform(-1, 1, len(dates)),
        'search_volume': np.random.uniform(0, 100, len(dates)),
        'retail_attention': np.random.uniform(0, 100, len(dates)),
    })
    macro_df = pd.read_csv("../data/raw/macro.csv")
    
    # Create features
    feature_eng = BondFeatureEngineering("../config.yaml")
    modeling_df = feature_eng.create_modeling_dataset(trading_df, events_df, 
                                                      sentiment_df, macro_df)
    
    # Save
    feature_eng.save_features(modeling_df)
