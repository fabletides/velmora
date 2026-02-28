"""
Data Ingestion Module - Velmora MVP
Fetches bond market data from multiple sources
"""

import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional
import yaml
import random
import string
import warnings

warnings.filterwarnings('ignore')

try:
    from fredapi import Fred
except ImportError:
    Fred = None

try:
    from pytrends.request import TrendReq
except ImportError:
    TrendReq = None


class BondDataIngestion:
    """
    Fetches and preprocesses bond market data from multiple sources
    """
    
    def __init__(self, config_path: str = "config.yaml"):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.data_config = self.config['data']
        self.lookback_years = self.data_config['lookback_years']
        
    def fetch_global_bonds(self) -> pd.DataFrame:
        """
        Fetch global bond market data for transfer learning
        """
        print("Fetching global bond market data...")
        
        tickers = self.data_config['transfer_markets']
        end_date = datetime.now()
        start_date = end_date - timedelta(days=self.lookback_years * 365)
        
        global_data = {}
        
        for ticker in tickers:
            try:
                data = yf.download(ticker, start=start_date, end=end_date, progress=False)
                if not data.empty:
                    global_data[ticker] = data
                    print(f"✓ Fetched {ticker}: {len(data)} rows")
            except Exception as e:
                print(f"✗ Failed to fetch {ticker}: {e}")
        
        return global_data
    
    def fetch_macro_data(self) -> pd.DataFrame:
        """
        Fetch macroeconomic indicators
        """
        print("Fetching macroeconomic data...")
        
        # Simulated macro data (in production, use FRED or local sources)
        end_date = datetime.now()
        start_date = end_date - timedelta(days=self.lookback_years * 365)
        
        dates = pd.date_range(start=start_date, end=end_date, freq='D')
        
        # Generate realistic macro data
        np.random.seed(42)
        
        macro_data = pd.DataFrame({
            'date': dates,
            'interest_rate': 8.0 + np.cumsum(np.random.randn(len(dates)) * 0.05),
            'usd_kzt_rate': 450 + np.cumsum(np.random.randn(len(dates)) * 2),
            'volatility_index': 15 + 10 * np.abs(np.random.randn(len(dates))),
            'inflation_rate': 7.0 + np.cumsum(np.random.randn(len(dates)) * 0.02),
        })
        
        macro_data.set_index('date', inplace=True)
        
        print(f"✓ Generated macro data: {len(macro_data)} rows")
        
        return macro_data
    
    def fetch_sentiment_data(self, keywords: List[str]) -> pd.DataFrame:
        """
        Fetch sentiment and retail attention data
        """
        print("Fetching sentiment data...")
        
        # Simulated sentiment data (in production, use Google Trends, Twitter, etc.)
        end_date = datetime.now()
        start_date = end_date - timedelta(days=365)
        
        dates = pd.date_range(start=start_date, end=end_date, freq='D')
        
        np.random.seed(42)
        
        sentiment_data = pd.DataFrame({
            'date': dates,
            'search_volume': 50 + 30 * np.random.rand(len(dates)),
            'sentiment_score': np.random.uniform(-1, 1, len(dates)),
            'retail_attention': 100 + 50 * np.random.randn(len(dates)),
        })
        
        sentiment_data.set_index('date', inplace=True)
        
        print(f"✓ Generated sentiment data: {len(sentiment_data)} rows")
        
        return sentiment_data
    
    def generate_synthetic_issuance_events(self, n_events: int = 50) -> pd.DataFrame:
        """
        Generate synthetic bond issuance events for MVP
        In production, replace with actual issuance data from Kazakhstan exchanges
        """
        print(f"Generating {n_events} synthetic issuance events...")
        
        np.random.seed(42)
        
        end_date = datetime.now()
        start_date = end_date - timedelta(days=self.lookback_years * 365)
        
        # Generate random issuance dates
        date_range = (end_date - start_date).days
        issuance_dates = [start_date + timedelta(days=int(np.random.uniform(0, date_range))) 
                         for _ in range(n_events)]
        issuance_dates = sorted(issuance_dates)
        
        events = []
        
        for i, issue_date in enumerate(issuance_dates):
            event = {
                'event_id': f'BOND_{i:03d}',
                'isin': 'KZ' + ''.join(random.choices(string.digits, k=10)),
                'issuer': np.random.choice(['Government', 'Corporate_A', 'Corporate_B', 'Financial']),
                'issuance_date': issue_date,
                'maturity_years': np.random.choice([2, 3, 5, 7, 10]),
                'coupon_rate': np.random.uniform(6.0, 12.0),
                'issue_size_mln': np.random.uniform(10, 500),
                'total_outstanding_mln': np.random.uniform(50, 2000),
                'free_float_pct': np.random.uniform(0.2, 0.8),
                'underwriter': np.random.choice(['Bank_A', 'Bank_B', 'Bank_C']),
                'rating': np.random.choice(['BBB', 'BBB+', 'A-', 'A', 'A+']),
            }
            
            events.append(event)
        
        events_df = pd.DataFrame(events)
        events_df['issue_size_pct'] = events_df['issue_size_mln'] / events_df['total_outstanding_mln']
        
        print(f"✓ Generated {len(events_df)} issuance events")
        
        return events_df
    
    def generate_trading_data(self, events_df: pd.DataFrame) -> pd.DataFrame:
        """
        Generate synthetic trading data around issuance events
        """
        print("Generating trading data around issuance events...")
        
        all_trading_data = []
        
        np.random.seed(42)
        
        for _, event in events_df.iterrows():
            issue_date = event['issuance_date']
            
            # Pre-issuance window
            pre_start = issue_date - timedelta(days=self.data_config['pre_issuance_days'])
            pre_dates = pd.date_range(start=pre_start, end=issue_date, freq='D')
            
            # Post-issuance window
            post_end = issue_date + timedelta(days=self.data_config['post_issuance_days'])
            post_dates = pd.date_range(start=issue_date, end=post_end, freq='D')
            
            all_dates = list(pre_dates) + list(post_dates)
            
            # Generate price path (mean-reverting around par)
            base_price = 100.0
            price_vol = 2.0
            prices = [base_price]
            
            for _ in range(len(all_dates) - 1):
                shock = np.random.randn() * price_vol
                mean_reversion = 0.1 * (base_price - prices[-1])
                prices.append(prices[-1] + shock + mean_reversion)
            
            # Generate volumes (spike around issuance)
            base_volume = event['issue_size_mln'] * 0.05
            volumes = []
            
            for i, date in enumerate(all_dates):
                days_from_issue = (date - issue_date).days
                
                # Volume spike around issuance
                if abs(days_from_issue) <= 5:
                    volume = base_volume * np.random.uniform(3, 10)
                else:
                    volume = base_volume * np.random.uniform(0.5, 2)
                
                volumes.append(volume)
            
            # Create trading dataframe
            trading_df = pd.DataFrame({
                'event_id': event['event_id'],
                'date': all_dates,
                'price': prices,
                'volume': volumes,
                'days_from_issuance': [(d - issue_date).days for d in all_dates],
            })
            
            # Add OHLC (simplified)
            trading_df['open'] = trading_df['price'] * np.random.uniform(0.99, 1.00, len(trading_df))
            trading_df['high'] = trading_df['price'] * np.random.uniform(1.00, 1.01, len(trading_df))
            trading_df['low'] = trading_df['price'] * np.random.uniform(0.99, 1.00, len(trading_df))
            trading_df['close'] = trading_df['price']
            
            all_trading_data.append(trading_df)
        
        trading_data = pd.concat(all_trading_data, ignore_index=True)
        
        print(f"✓ Generated trading data: {len(trading_data)} rows")
        
        return trading_data
    
    def save_data(self, data_dict: Dict[str, pd.DataFrame], prefix: str = "raw"):
        """
        Save datasets to disk
        """
        save_path = f"data/{prefix}/"
        
        for name, df in data_dict.items():
            filepath = f"{save_path}{name}.csv"
            df.reset_index().to_csv(filepath, index=False)
            print(f"✓ Saved {filepath}")
    
    def run_ingestion(self) -> Dict[str, pd.DataFrame]:
        """
        Execute full data ingestion pipeline
        """
        print("\n" + "="*60)
        print("VELMORA DATA INGESTION PIPELINE")
        print("="*60 + "\n")
        
        data = {}
        
        # Fetch global bonds for transfer learning
        data['global_bonds'] = self.fetch_global_bonds()
        
        # Fetch macro data
        data['macro'] = self.fetch_macro_data()
        
        # Fetch sentiment data
        data['sentiment'] = self.fetch_sentiment_data(['Kazakhstan bonds', 'KASE'])
        
        # Generate synthetic issuance events
        data['issuance_events'] = self.generate_synthetic_issuance_events(n_events=50)
        
        # Generate trading data
        data['trading'] = self.generate_trading_data(data['issuance_events'])
        
        print("\n" + "="*60)
        print("DATA INGESTION COMPLETE")
        print("="*60 + "\n")
        
        return data


if __name__ == "__main__":
    ingestion = BondDataIngestion("../config.yaml")
    data = ingestion.run_ingestion()
    ingestion.save_data(data)
