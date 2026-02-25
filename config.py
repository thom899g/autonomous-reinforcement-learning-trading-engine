"""
Configuration management for the trading engine.
Centralizes all settings for easy maintenance and environment-specific adjustments.
"""
import os
from dataclasses import dataclass
from typing import Optional
import firebase_admin
from firebase_admin import credentials, firestore

@dataclass
class TradingConfig:
    """Main configuration container for the trading system."""
    
    # Data Configuration
    DATA_SOURCE: str = "ccxt"  # Options: ccxt, csv, api
    SYMBOLS: tuple = ("BTC/USDT", "ETH/USDT")
    TIME_FRAME: str = "1h"
    LOOKBACK_WINDOW: int = 100
    
    # RL Agent Configuration
    AGENT_TYPE: str = "PPO"  # Options: PPO, DQN, A2C
    LEARNING_RATE: float = 0.0003
    GAMMA: float = 0.99
    BATCH_SIZE: int = 64
    MEMORY_SIZE: int = 10000
    
    # Trading Parameters
    INITIAL_BALANCE: float = 10000.0
    MAX_POSITION_SIZE: float = 0.1  # 10% of portfolio per trade
    TRANSACTION_FEE: float = 0.001  # 0.1% fee
    
    # Risk Management
    STOP_LOSS_PCT: float = 0.02  # 2% stop loss
    TAKE_PROFIT_PCT: float = 0.05  # 5% take profit
    MAX_DRAWDOWN_PCT: float = 0.20  # 20% max drawdown
    
    # Firebase Configuration
    FIREBASE_CREDENTIALS_PATH: Optional[str] = "credentials/firebase.json"
    FIRESTORE_COLLECTION: str = "trading_engine"
    
    # Logging Configuration
    LOG_LEVEL: str = "INFO"
    LOG_TO_FIREBASE: bool = True
    
    def __post_init__(self):
        """Validate configuration after initialization."""
        if self.MAX_POSITION_SIZE <= 0 or self.MAX_POSITION_SIZE > 1:
            raise ValueError("MAX_POSITION_SIZE must be between 0 and 1")
        if self.STOP_LOSS_PCT <= 0:
            raise ValueError("STOP_LOSS_PCT must be positive")
            
    @classmethod
    def from_env(cls):
        """Create configuration from environment variables."""
        config = cls()
        
        # Override with environment variables if they exist
        if "TRADING_SYMBOLS" in os.environ:
            config.SYMBOLS = tuple(os.environ["TRADING_SYMBOLS"].split(","))
        
        if "FIREBASE_CREDENTIALS" in os.environ:
            config.FIREBASE_CREDENTIALS_PATH = os.environ["FIREBASE_CREDENTIALS"]
            
        return config


class FirebaseManager:
    """Singleton manager for Firebase connections."""
    
    _instance = None
    _initialized = False
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    def initialize(self, config: TradingConfig):
        """Initialize Firebase connection."""
        if not self._initialized:
            try:
                if config.FIREBASE_CREDENTIALS_PATH and os.path.exists(config.FIREBASE_CREDENTIALS_PATH):
                    cred = credentials.Certificate(config.FIREBASE_CREDENTIALS_PATH)
                    firebase_admin.initialize_app(cred)
                else:
                    # Try service account from environment
                    firebase_admin.initialize_app()
                    
                self.db = firestore.client()
                self._initialized = True
                print("✅ Firebase initialized successfully")
            except Exception as e:
                print(f"⚠️  Firebase initialization failed: {e}")
                self.db = None
                
    def get_firestore(self):
        """Get Firestore client instance."""
        if not self._initialized:
            raise RuntimeError("Firebase not initialized. Call initialize() first.")
        return self.db


# Global configuration instance
config = TradingConfig.from_env()