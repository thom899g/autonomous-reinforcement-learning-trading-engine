# Autonomous Reinforcement Learning Trading Engine

## Objective
An AI-powered trading system that employs reinforcement learning to autonomously develop and optimize trading strategies in real-time, adapting to market conditions through continuous feedback loops.

## Strategy
Implement reinforcement learning algorithms to simulate and test trading scenarios, integrate real-time market data feeds for dynamic adjustments, incorporate risk management modules for stability, and establish feedback mechanisms for continuous improvement.

## Execution Output
SUMMARY: I architected a comprehensive reinforcement learning trading engine with modular components for data handling, environment simulation, agent training, and real-time execution. The system includes robust error handling, Firebase integration for state management, and comprehensive logging.

OUTPUT:
### FILE: config.py
```python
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
```

### FILE: data_handler.py
```python
"""
Data handler for fetching, preprocessing, and managing market data.
Supports multiple data sources with fallback mechanisms.
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
import logging
from datetime import datetime, timedelta
import ccxt
from config import config

logger = logging.getLogger(__name__)


class DataHandler:
    """Handles all data operations for the trading engine."""
    
    def __init__(self):
        self.exchange = None
        self.initialize_exchange()
        self.data_cache = {}
        
    def initialize_exchange(self):
        """Initialize the cryptocurrency exchange connection."""
        try:
            # Using CCXT for cryptocurrency data
            self.exchange = ccxt.binance({
                'enableRateLimit': True,
                'options': {
                    'defaultType': 'spot'
                }
            })
            
            # Test connection
            self.exchange.load_markets()
            logger.info(f"✅ Exchange initialized: {self.exchange.name}")
            
        except Exception as e:
            logger.error(f"❌ Failed to initialize exchange: {e}")
            self.exchange = None
            
    def fetch_historical_data(
        self, 
        symbol: str, 
        timeframe: str, 
        limit: int = 1000,
        since: Optional[int] = None
    ) -> pd.DataFrame:
        """
        Fetch historical OHLCV data.
        
        Args:
            symbol: Trading pair (e.g., "BTC/USDT")
            timeframe: Candle timeframe (e.g., "1h", "1d")
            limit: Number of candles to fetch
            since: Timestamp to start from (milliseconds)
            
        Returns:
            DataFrame with OHLCV data
        """
        cache_key = f"{symbol}_{timeframe}_{limit}_{since}"
        
        # Check cache first
        if cache_key in self.data_cache:
            logger.debug(f"Retrieving from cache: {cache_key}")
            return self.data_cache[cache_key].copy()
            
        try:
            if self.exchange is None:
                raise ConnectionError("Exchange not initialized")
                
            # Calculate since if not provided
            if since is None:
                timeframe_ms = self._timeframe_to_ms(timeframe)
                since = int((datetime.now() - timedelta(
                    milliseconds=timeframe_ms * limit
                )).timestamp() * 1000)
            
            # Fetch data
            ohlcv = self.exchange.fetch_ohlcv(
                symbol=symbol,
                timeframe=timeframe,
                since=since,
                limit=limit
            )
            
            # Convert to DataFrame
            df = pd.DataFrame(
                ohlcv,
                columns=['timestamp', 'open', 'high', 'low', 'close', 'volume']
            )
            
            # Convert timestamp to datetime
            df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
            df.set_index('timestamp', inplace=True)
            
            # Add technical indicators
            df = self._add_technical_indicators(df)
            
            # Cache the data
            self.data_cache[cache_key] = df.copy()
            
            logger.info(f"✅ F