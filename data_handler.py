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