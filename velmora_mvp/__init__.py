"""
Velmora MVP - Bond Demand Absorption Prediction System
Version: 1.0.0-MVP
"""

__version__ = "1.0.0-MVP"
__author__ = "Velmora Team"
__description__ = "Kazakhstan Bond Market Demand Absorption Prediction System"

from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
CONFIG_FILE = PROJECT_ROOT / "config.yaml"

# Create directories if they don't exist
DATA_DIR.mkdir(exist_ok=True)
(DATA_DIR / "raw").mkdir(exist_ok=True)
(DATA_DIR / "processed").mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)
