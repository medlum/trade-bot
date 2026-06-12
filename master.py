#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
🇸🇬 Stock Signal Bot for Singapore Users (Refactored & Production-Ready)
Strategy: Rolling VWAP ± K·σ Bands (Mean Reversion)
Market: US Equities via Alpaca API
Features: Stop-Loss, Time-Exit, P&L Logging, Historical Replay Mode, Live Execution, Global Circuit Breaker, Account Display
"""

import os
import sys
import logging
import asyncio
import csv
from datetime import datetime, timedelta, timezone 
from collections import deque
from dataclasses import dataclass, field
from dotenv import load_dotenv
from zoneinfo import ZoneInfo  # Available in Python 3.9+

# Alpaca APIs for processing market data
from alpaca.data.live.stock import StockDataStream
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame

# Alpaca Trading Execution Clients and Enums
from alpaca.trading.client import TradingClient
from alpaca.trading.requests import MarketOrderRequest, LimitOrderRequest
from alpaca.trading.enums import OrderSide, TimeInForce

# =========================================================
# 1. SYSTEM CONFIGURATION & LOGGING SETUP
# =========================================================
load_dotenv()

# Global Logging Setup: Output simultaneously to a file and stdout console
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("stock_signal_bot.log", encoding="utf-8"),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger("StockSignalBot")

class Config:
    """
    Central configuration management for the trading system.
    
    Purpose: Holds environmental configurations, hardcoded parameters, risk 
    management parameters, and thresholds. Avoids hardcoded magic numbers 
    across other functional engine blocks.
    """
    # 🔑 API Credentials retrieved via environment variables
    API_KEY = os.getenv("PAPERTRADE_API_KEY")
    SECRET_KEY = os.getenv("PAPERTRADE_SECRET_KEY")
    
    # 📈 Watchlist: Specific symbols targeted for monitoring and execution
    SYMBOLS = [
        "ARM", 
        #"CBRS", 
        #"CRDO", 
        #"CDNS", 
        #"CRWV", 
        #"CRWD",
        #"DRAM", 
        #"GOOGL", 
        #"NVDA", 
        #"RGTI", 
        #"RMBS", 
        #"VRT",
    ]
    
    # 📊 Strategy Parameters for calculating indicators
    WINDOW_MINUTES = 15       # The lookback period for rolling statistics (VWAP & Standard Deviation)
    BAND_MULTIPLIER = 2.0     # The K coefficient specifying width of Bollinger-like bands
    MIN_VOLUME_FILTER = 50    # Minimum volume per tick block to be considered valid liquidity
    
    # 🛡️ Risk Controls
    MAX_SIGNALS_PER_HOUR = 4      # Rate limiter: Maximum trade signals allowed per hour per ticker
    ENABLE_PDT_CHECK = True       # Reminder/Check flag for Pattern Day Trader rules ($25k minimum equity)
    STOP_LOSS_PCT = 0.02          # 2% max price erosion allowed per trade before hard stop-loss trigger
    MAX_HOLD_MINUTES = 30         # Time-based exit limit: Forced close after 30 minutes in a position
    WASH_SALE_COOLOFF_HOURS = 24  # Cooling-off duration: Blocks re-entering a ticker after a stop-loss
    
    # 🚨 Global Circuit Breaker Threshold
    MAX_DRAWDOWN_PCT = 0.20       # Absolute loss boundary (20% of starting session equity) to halt strategy

    # 🎬 Replay Mode Settings (Historical Backtesting Control)
    REPLAY_MODE = True            # Toggle: Set to True to backtest historical days, False for Live/Paper
    REPLAY_DAYS = 1               # Number of prior days to fetch for replay testing
    REPLAY_SPEED = 0.02           # Cooldown sleep interval between handling historical bar ticks (seconds)

    # 🕒 End of Day (EOD) Forced Exit Settings (EST / New York Time)
    EOD_EXIT_HOUR = 15            # Hour (3:00 PM EST) to start checking for close-out
    EOD_EXIT_MINUTE = 50          # Minute (3:50 PM EST) representing the absolute deadline to flatten positions

    # 🚫 Entry Cutoff Settings (Prevent opening positions too close to market close)
    ENTRY_CUTOFF_HOUR = 15        # Hour boundary (3:00 PM EST)
    ENTRY_CUTOFF_MINUTE = 30      # Minute boundary (3:30 PM EST) after which no new LONG entries are allowed
    
    @classmethod
    def validate(cls):
        """Validates that necessary API credentials are loaded before starting runtime loops."""
        if not cls.API_KEY or not cls.SECRET_KEY:
            logger.critical("❌ Missing Alpaca credentials. Set PAPERTRADE_API_KEY and PAPERTRADE_SECRET_KEY in .env")
            sys.exit(1)
        if not cls.SYMBOLS:
            logger.warning("⚠️ No symbols configured. Add tickers to Config.SYMBOLS")

def is_liquid(volume: float) -> bool:
    """
    Helper function to filter individual transaction ticks by size.
    
    Returns: True if the tick volume meets or exceeds the minimum size threshold.
    """
    return volume >= Config.MIN_VOLUME_FILTER


# =========================================================
# 2. TRADE LOGGER (P&L Tracking & Analytics)
# =========================================================
@dataclass
class TradeRecord:
    """
    Data capsule representing a single completed round-trip trade transaction.
    
    Purpose: Computes metadata metrics dynamically on instantiation, such as 
    holding durations and specific percentage profit-and-loss margins.
    """
    symbol: str               # Stock ticker symbol
    side: str                 # Trading direction (e.g., 'LONG')
    entry_price: float        # Price at fill execution entry
    entry_time: datetime      # Timestamp when position opened
    exit_price: float         # Price at fill execution exit
    exit_time: datetime       # Timestamp when position closed
    exit_reason: str          # Context behind the close (e.g., STOP_LOSS, VWAP_REVERSION, EOD_EXIT)
    pnl_pct: float = field(init=False)       # Calculated dynamically: Percentage return
    hold_minutes: float = field(init=False)  # Calculated dynamically: Holding timeframe in minutes
    
    def __post_init__(self):
        """Calculates derived metrics immediately following dataclass initialization variables."""
        # Calculate dynamic percentage Return on Capital
        if self.side == "LONG":
            self.pnl_pct = (self.exit_price - self.entry_price) / self.entry_price * 100
        else:
            self.pnl_pct = 0.0  

        # Normalize timestamps by eliminating timezone shifts for delta calculations
        entry_t = self.entry_time.replace(tzinfo=None) if self.entry_time and self.entry_time.tzinfo else self.entry_time
        exit_t = self.exit_time.replace(tzinfo=None) if self.exit_time and self.exit_time.tzinfo else self.exit_time
        
        if entry_t and exit_t:
            self.hold_minutes = (exit_t - entry_t).total_seconds() / 60
        else:
            self.hold_minutes = 0.0
    
    def to_dict(self) -> dict:
        """Converts internal instance fields to standard dictionary structures for file logging output."""
        return {
            "symbol": self.symbol, "side": self.side,
            "entry_price": round(self.entry_price, 2), "entry_time": self.entry_time.isoformat(),
            "exit_price": round(self.exit_price, 2), "exit_time": self.exit_time.isoformat(),
            "exit_reason": self.exit_reason, "pnl_pct": round(self.pnl_pct, 2),
            "hold_minutes": round(self.hold_minutes, 2)
        }

class TradeLogger:
    """
    Performance analytics auditor that writes trade records to file.
    
    Purpose: Manages data parsing to persistent storage media (CSV file), loading 
    historical performance data on startup, and calculating windowed stats 
    like win rate, average profit factor, and holding times.
    """
    def __init__(self, symbols: list, log_file: str = "trades_log.csv"):
        self.symbols = symbols         # Set of configured symbols
        self.log_file = log_file       # File destination path for saving historical execution structures
        self.trades: list[TradeRecord] = [] # Memory list storage containing ongoing performance history
        self.headers = [               # Pre-defined CSV tabular headers
            "symbol", "side", "entry_price", "entry_time", 
            "exit_price", "exit_time", "exit_reason", 
            "pnl_pct", "hold_minutes"
        ]
        self._load_existing_trades()
    
    def _load_existing_trades(self):
        """Parses prior records from disk space into self.trades if a pre-existing log file is found."""
        if os.path.exists(self.log_file):
            try:
                with open(self.log_file, "r", newline="", encoding="utf-8") as f:
                    reader = csv.DictReader(f)
                    for row in reader:
                        self.trades.append(TradeRecord(
                            symbol=row["symbol"], 
                            side=row["side"], 
                            entry_price=float(row["entry_price"]),
                            entry_time=datetime.fromisoformat(row["entry_time"]), 
                            exit_price=float(row["exit_price"]),
                            exit_time=datetime.fromisoformat(row["exit_time"]), 
                            exit_reason=row["exit_reason"]
                        ))
                logger.info(f"📁 Loaded {len(self.trades)} historical trades from {self.log_file}")
            except Exception as e:
                logger.warning(f"⚠️ Could not load trade log: {e}")
    
    def record_trade(self, symbol: str, side: str, entry_price: float, entry_time: datetime,
                     exit_price: float, exit_time: datetime, exit_reason: str):
        """Instantiates a new TradeRecord, appends to the memory tracker, and triggers file saving."""
        trade = TradeRecord(symbol, side, entry_price, entry_time, exit_price, exit_time, exit_reason)
        self.trades.append(trade)
        self._save_trade(trade)
        logger.info(
            f"📊 TRADE CLOSED | {symbol} {side} | Entry: ${entry_price:.2f} @ {entry_time.strftime('%H:%M')} | "
            f"Exit: ${exit_price:.2f} @ {exit_time.strftime('%H:%M')} | P&L: {trade.pnl_pct:+.2f}% | "
            f"Hold: {trade.hold_minutes:.1f}min | Reason: {exit_reason}"
        )
    
    def _save_trade(self, trade: TradeRecord):
        """Appends individual trade records to disk in CSV formatting, writing the header line if the file is new."""
        try:
            file_exists = os.path.exists(self.log_file)
            with open(self.log_file, "a", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=self.headers)
                if not file_exists:
                    writer.writeheader()
                writer.writerow(trade.to_dict())
        except Exception as e:
            logger.error(f"❌ Failed to save trade log: {e}")

    def log_periodic_summary(self, hours: int = 1):
        """
        Aggregates and formats trading data over a specific lookback window.
        
        Calculates: Win Rate, Average P&L percentage, Profit Factor, and average 
        holding duration to help monitor performance trends.
        """
        recent_cutoff = datetime.now() - timedelta(hours=hours)
        recent_trades = []
        for t in self.trades:
            exit_time = t.exit_time.replace(tzinfo=None) if t.exit_time.tzinfo else t.exit_time
            if exit_time >= recent_cutoff:
                recent_trades.append(t)
        
        if not recent_trades: 
            logger.info(f"⏳ PERFORMANCE SUMMARY (Last {hours} hour) | No trades closed in this window.")
            return
        
        pnl_values = [t.pnl_pct for t in recent_trades]
        wins = [p for p in pnl_values if p > 0]
        losses = [p for p in pnl_values if p < 0]
        
        win_rate = len(wins) / len(recent_trades) * 100 if recent_trades else 0
        avg_pnl = sum(pnl_values) / len(pnl_values) if pnl_values else 0
        profit_factor = abs(sum(wins) / sum(losses)) if losses else float('inf')
        avg_hold = sum(t.hold_minutes for t in recent_trades) / len(recent_trades)
        
        logger.info(
            f"📈 PERFORMANCE SUMMARY (Last {hours}h) | Trades: {len(recent_trades)} | "
            f"Win Rate: {win_rate:.1f}% | Avg P&L: {avg_pnl:+.2f}% | "
            f"Profit Factor: {profit_factor:.2f} | Avg Hold: {avg_hold:.1f}min"
        )


# =========================================================
# 3. INDICATOR ENGINE (Rolling VWAP + Std Dev Bands)
# =========================================================
class IndicatorEngine:
    """
    Mathematical engine responsible for technical indicator tracking.
    
    Purpose: Processes high-frequency raw price/volume update ticks into structural 
    one-minute synthetic candles, tracks historical lookbacks using deques, and 
    calculates Volume Weighted Average Price (VWAP) alongside Standard Deviation bands.
    """
    def __init__(self, symbols: list, window_minutes: int):
        self.window = window_minutes  # Size of the historical tracking lookback array (Config.WINDOW_MINUTES)
        self.symbols = symbols         # Set of monitored symbols
        
        # Deque structure mapping for historical 1-minute summarized candle data
        self.bars = {s: deque(maxlen=window_minutes) for s in symbols}
        
        # In-memory tracking cache for aggregating ticks into the current active 1-minute candle
        self.current_candle = {
            s: {"current_minute": None, "cum_price_vol": 0.0, "cum_vol": 0.0, "close": 0.0} 
            for s in symbols
        }

    async def calculate_metrics(self, symbol: str, price: float, volume: float, timestamp: datetime) -> dict:
        """
        Integrates raw incoming trade events to calculate active indicator metrics.
        
        Returns: A dictionary of key technical indicators (VWAP, upper band, 
        lower band) once standard statistical baselines are met.
        """
        # Truncate seconds/microseconds to identify the specific 1-minute candle block
        tick_minute = timestamp.replace(second=0, microsecond=0)
        candle = self.current_candle[symbol]

        # Check if the market stream has advanced into a new minute block
        if candle["current_minute"] is not None and tick_minute != candle["current_minute"]:
            if candle["cum_vol"] > 0:
                # Commit the completed synthetic candle to historical memory deques
                self.bars[symbol].append({"close": candle["close"], "volume": candle["cum_vol"]})
            # Reset properties to evaluate the new 1-minute timeframe block
            candle["cum_price_vol"] = 0.0
            candle["cum_vol"] = 0.0

        # Continuously update the current active minute data structure
        candle["current_minute"] = tick_minute
        candle["close"] = price
        candle["cum_vol"] += volume
        candle["cum_price_vol"] += (price * volume)

        # Aggregate historical candles with the uncommitted active candle data
        hist_bars = list(self.bars[symbol])
        total_vol = sum(b["volume"] for b in hist_bars) + candle["cum_vol"]
        total_pv = sum(b["close"] * b["volume"] for b in hist_bars) + candle["cum_price_vol"]

        if total_vol == 0: 
            return {}
            
        # 1. Calculate Volume Weighted Average Price (VWAP)
        vwap = total_pv / total_vol

        # 2. Calculate Standard Deviation based on close prices across historical windows
        prices = [b["close"] for b in hist_bars] + [price]
        if len(prices) < 2:
            std = 0.0
        else:
            mean = sum(prices) / len(prices)
            variance = sum((x - mean) ** 2 for x in prices) / len(prices)
            std = variance ** 0.5

        # Return structural dictionary output mapping analytical values
        return {
            "price": price, "vwap": vwap,
            "upper_band": vwap + (Config.BAND_MULTIPLIER * std),
            "lower_band": vwap - (Config.BAND_MULTIPLIER * std),
            "std": std, "history_len": len(hist_bars), "timestamp": timestamp
        }


# =========================================================
# 4. SIGNAL ENGINE (State Machine + Risk Management)
# =========================================================
class SignalEngine:
    """
    Finite State Machine (FSM) that evaluates asset states and rule validation.
    
    Purpose: Monitors asset conditions across states ('CASH', 'PENDING_BUY', 
    'LONG', 'PENDING_SELL') and runs strict risk management validation checks, 
    including hard stop-loss limits, time-based exit durations, wash-sale blocks, 
    and end-of-day liquidation rules.
    """
    def __init__(self, symbols: list, trade_logger: 'TradeLogger' = None):
        # Global tracker state defaults to 'CASH' for all configured symbols
        self.states = {s: "CASH" for s in symbols} 
        
        # Deque structure arrays used to enforce maximum signal limits per hour
        self.signal_timestamps = {s: deque(maxlen=60) for s in symbols}
        
        # Tracking states for active trade positions
        self.entry_prices = {s: None for s in symbols}
        self.entry_times = {s: None for s in symbols}
        self.entry_qtys = {s: 0.0 for s in symbols}
        
        # Operational parameters used to enforce wash-sale style cooldown limits
        self.last_stop_loss_time = {s: None for s in symbols} 
        self.trade_logger = trade_logger
    
    def _check_rate_limit(self, symbol: str, current_time: datetime = None) -> bool:
        """
        Internal rate limiter validating message/signal frequency.
        
        Returns: True if historical execution structures fall within bounds of 
        Config.MAX_SIGNALS_PER_HOUR.
        """
        now = current_time or datetime.now()
        now_naive = now.replace(tzinfo=None) if now.tzinfo else now
        cutoff = now_naive - timedelta(hours=1)
        
        # Clean up older records outside the active 1-hour window
        while self.signal_timestamps[symbol]:
            ts = self.signal_timestamps[symbol][0]
            ts_naive = ts.replace(tzinfo=None) if ts.tzinfo else ts
            if ts_naive < cutoff:
                self.signal_timestamps[symbol].popleft()
            else:
                break
        return len(self.signal_timestamps[symbol]) < Config.MAX_SIGNALS_PER_HOUR

    def _record_signal(self, symbol: str, current_time: datetime = None):
        """Appends the signal timestamp to the queue to enforce rate limits."""
        self.signal_timestamps[symbol].append(current_time or datetime.now())

    def _clear_position(self, symbol: str, exit_price: float,
                        exit_reason: str = "VWAP_REVERSION",
                        exit_timestamp: datetime = None):
        """
        Internal state clearing method. Clears tracking variables upon position exit 
        and updates the trade logging history ledger.
        """
        entry_price = self.entry_prices.get(symbol)
        entry_time = self.entry_times.get(symbol)
        actual_exit_time = exit_timestamp or datetime.now(timezone.utc)

        # Apply a wash-sale cooldown filter if the trade was stopped out
        if "STOP_LOSS" in exit_reason:
            self.last_stop_loss_time[symbol] = actual_exit_time

        # Persist finalized records to the CSV trade log
        if entry_price and entry_time and self.trade_logger:
            self.trade_logger.record_trade(
                symbol=symbol, side="LONG", entry_price=entry_price, entry_time=entry_time,
                exit_price=exit_price, exit_time=actual_exit_time, exit_reason=exit_reason
            )

        # Reset the asset state machine back to CASH
        self.states[symbol] = "CASH"
        self.entry_prices[symbol] = None
        self.entry_times[symbol] = None
        self.entry_qtys[symbol] = 0.0

    async def check_conditions(self, symbol: str, metrics: dict) -> str:
        """
        The core operational conditional routing algorithm.
        
        Evaluates active market indicators against risk parameters and state models.
        Returns: A descriptive action string if a state change occurs, or None.
        """
        # Ensure a minimum historical window is built before making trading decisions
        if not metrics or metrics.get("history_len", 0) < 5:
            return None

        price = metrics["price"]
        vwap = metrics["vwap"]
        upper = metrics["upper_band"]
        lower = metrics["lower_band"]
        current_state = self.states[symbol]
        entry_price = self.entry_prices.get(symbol)
        entry_time = self.entry_times.get(symbol)
        event_time = metrics.get("timestamp", datetime.now())

        # 🛡️ STATE LOCK: Ignore incoming ticks while an order is active at the broker
        if current_state in ["PENDING_BUY", "PENDING_SELL"]:
            return None

        # 🛡️ WASH SALE PREVENTION CHECK
        if current_state == "CASH" and self.last_stop_loss_time[symbol]:
            ev_naive = event_time.replace(tzinfo=None) if event_time.tzinfo else event_time
            sl_naive = self.last_stop_loss_time[symbol].replace(tzinfo=None) if self.last_stop_loss_time[symbol].tzinfo else self.last_stop_loss_time[symbol]
            
            time_since_sl = (ev_naive - sl_naive).total_seconds() / 3600
            if time_since_sl < Config.WASH_SALE_COOLOFF_HOURS:
                return None 

        # 🥇 PRIORITY 1 RISK CONTROL: Risk Stop-Loss Evaluation
        if current_state == "LONG" and entry_price is not None:
            if price <= entry_price * (1 - Config.STOP_LOSS_PCT):
                signal = f"🛑 STOP_LOSS LONG @ ${price:.2f} (Entry: ${entry_price:.2f}, Loss: {Config.STOP_LOSS_PCT*100:.1f}%)"
                if Config.REPLAY_MODE:
                    self._clear_position(symbol, exit_price=price, exit_reason="STOP_LOSS", exit_timestamp=event_time)
                else:
                    self.states[symbol] = "PENDING_SELL"
                return signal

        # 🥈 PRIORITY 2 RISK CONTROL: Max Holding Time-Based Exit
        if current_state == "LONG" and entry_time is not None:
            ev_naive = event_time.replace(tzinfo=None) if event_time.tzinfo else event_time
            en_naive = entry_time.replace(tzinfo=None) if entry_time.tzinfo else entry_time
            
            hold_minutes = (ev_naive - en_naive).total_seconds() / 60
            if hold_minutes >= Config.MAX_HOLD_MINUTES:
                signal = f"⏰ TIME_EXIT LONG @ ${price:.2f} (Held {hold_minutes:.1f} min)"
                if Config.REPLAY_MODE:
                    self._clear_position(symbol, exit_price=price, exit_reason="TIME_EXIT", exit_timestamp=event_time)
                else:
                    self.states[symbol] = "PENDING_SELL"
                return signal
            
        # 🥉 PRIORITY 3 RISK CONTROL: End of Day (EOD) Market Forced Liquidation
        if current_state == "LONG" and entry_time is not None:
            try:
                if event_time.tzinfo is None:
                    est_time = event_time.replace(tzinfo=timezone.utc).astimezone(ZoneInfo("US/Eastern"))
                else:
                    est_time = event_time.astimezone(ZoneInfo("US/Eastern"))
            except Exception:
                est_time = event_time
            
            # Check if current time exceeds market-close boundary targets
            is_eod = (est_time.hour > Config.EOD_EXIT_HOUR) or \
                     (est_time.hour == Config.EOD_EXIT_HOUR and est_time.minute >= Config.EOD_EXIT_MINUTE)
            
            if is_eod:
                signal = f"🌅 EOD_EXIT LONG @ ${price:.2f} (Forced close before market close)"
                if Config.REPLAY_MODE:
                    self._clear_position(symbol, exit_price=price, exit_reason="EOD_EXIT", exit_timestamp=event_time)
                else:
                    self.states[symbol] = "PENDING_SELL"
                return signal

        # Rate limits apply strictly when looking to execute NEW entries
        if current_state == "CASH" and not self._check_rate_limit(symbol, current_time=event_time):
            return None
        
        # 🟢 POSITION ENTRY LOGIC
        if current_state == "CASH":
            is_past_cutoff = False
            try:
                if event_time.tzinfo is None:
                    est_time = event_time.replace(tzinfo=timezone.utc).astimezone(ZoneInfo("US/Eastern"))
                else:
                    est_time = event_time.astimezone(ZoneInfo("US/Eastern"))
                
                is_past_cutoff = (est_time.hour > Config.ENTRY_CUTOFF_HOUR) or \
                                 (est_time.hour == Config.ENTRY_CUTOFF_HOUR and est_time.minute >= Config.ENTRY_CUTOFF_MINUTE)
            except Exception:
                pass

            # Block entering new positions late in the session
            if is_past_cutoff:
                return None  
            
            # Trigger conditions if price drops below the statistical lower deviation band
            if price < lower:
                signal = f"ENTER_LONG @ ${price:.2f} (Below Lower Band ${lower:.2f})"
                if Config.REPLAY_MODE:
                    self.states[symbol] = "LONG"
                    self.entry_prices[symbol] = price
                    self.entry_times[symbol] = event_time
                else:
                    self.states[symbol] = "PENDING_BUY"
                self._record_signal(symbol, current_time=event_time)
                return signal

        # ✅ POSITION EXIT LOGIC (Mean Reversion Profit-Take)
        elif current_state == "LONG" and price >= vwap:
            if entry_price is not None and price > entry_price:
                signal = f"EXIT_LONG @ ${price:.2f} (Reached VWAP ${vwap:.2f})"
                if Config.REPLAY_MODE:
                    self._clear_position(symbol, exit_price=price, exit_reason="VWAP_REVERSION", exit_timestamp=event_time)
                else:
                    self.states[symbol] = "PENDING_SELL"
                self._record_signal(symbol, current_time=event_time)
                return signal
        
        return None

    def force_state(self, symbol: str, new_state: str, entry_price: float, qty: float = 0.0):
        """Forces manual state updates. Useful for recovering from failed order executions or system desyncs."""
        self.states[symbol] = new_state
        if new_state not in ["CASH", "PENDING_BUY"]:
            self.entry_prices[symbol] = entry_price
            self.entry_times[symbol] = datetime.now(timezone.utc)
            self.entry_qtys[symbol] = qty
        else:
            self.entry_prices[symbol] = None
            self.entry_times[symbol] = None
            self.entry_qtys[symbol] = 0.0


# =========================================================
# 5. REPLAY ENGINE (Historical Data Testing)
# =========================================================
class MockTick:
    """
    Data capsule representing a simulated trade tick event.
    
    Purpose: Mirrors the structural property fields of live Alpaca trade data objects 
    during historical backtesting replay sessions.
    """
    def __init__(self, symbol: str, price: float, size: float, timestamp: datetime):
        self.symbol = symbol          # Ticker asset tag identification
        self.price = price            # Asset execution print price value
        self.size = size              # Transaction volume or bar size metric
        self.timestamp = timestamp    # Execution clock stamp tracking reference


class ReplayEngine:
    """
    Historical backtesting simulation engine.
    
    Purpose: Fetches historical 1-minute bars using Alpaca's Historical Client APIs, 
    orders events chronologically, and streams them into the central processing pipeline 
    to validate strategies before deployment.
    """
    def __init__(self, symbols: list, days: int, speed: float):
        self.symbols = symbols         # Collection targets assigned for query execution
        self.days = days               # Historical span duration constraints
        self.speed = speed             # Simulation delay between processing ticks
        # Core data client interface initialization structure
        self.hist_client = StockHistoricalDataClient(api_key=Config.API_KEY, secret_key=Config.SECRET_KEY)
        
    async def run_replay(self, bot: 'TradingSystem'):
        """Runs the historical simulation loop by feeding mock events into the central trading pipeline."""
        logger.info(f"🎬 Starting Historical Replay: {self.days} days for {self.symbols}")
        end_date = datetime.now() - timedelta(days=1)
        start_date = end_date - timedelta(days=self.days)
        
        # Build requests mapping multi-symbol data arrays
        request_params = StockBarsRequest(
            symbol_or_symbols=self.symbols, timeframe=TimeFrame.Minute,
            start=start_date, end=end_date
        )
        
        logger.info("⏳ Fetching historical data from Alpaca...")
        try:
            bars = self.hist_client.get_stock_bars(request_params).df
        except Exception as e:
            logger.critical(f"❌ Failed to fetch historical data: {e}")
            return
            
        if bars.empty:
            logger.warning("⚠️ No historical data found for the specified period.")
            return
            
        # Parse data frames into chronological event streams
        events = []
        for symbol in self.symbols:
            try:
                symbol_data = bars.xs(symbol, level='symbol')
                for timestamp, row in symbol_data.iterrows():
                    ts = timestamp.to_pydatetime()
                    if ts.tzinfo is None:
                        ts = ts.replace(tzinfo=timezone.utc)
                    else:
                        ts = ts.astimezone(timezone.utc)
                    events.append(MockTick(symbol=symbol, price=float(row['close']), size=float(row['volume']), timestamp=ts))
            except KeyError:
                continue
                
        # Sort events globally across all tickers to maintain exact chronological order
        events.sort(key=lambda x: x.timestamp)
        logger.info(f"✅ Fetched {len(events)} historical bars. Starting replay at {self.speed}s intervals...")
        
        # Stream elements iteratively back into processing components
        for i, event in enumerate(events):
            await bot.handle_trade_tick(event)
            if self.speed > 0:
                await asyncio.sleep(self.speed)
            if (i + 1) % 1000 == 0:
                logger.info(f"🔄 Replay Progress: {i+1}/{len(events)} events processed")
                
        logger.info("🏁 Historical Replay Complete!")
        bot.trade_logger.log_periodic_summary(hours=9999) # Generate a comprehensive final report


# =========================================================
# 6. CENTRAL TRADING SYSTEM COORDINATOR
# =========================================================
class TradingSystem:
    """
    The orchestrator and central processing backbone of the application.
    
    Purpose: Coordinates the ingestion of market data streams, manages asynchronous worker tasks 
    (heartbeats, order queues, equity monitoring), calculates position sizing based on risk parameters, 
    and interacts with live Alpaca brokerage endpoints.
    """
    def __init__(self):
        Config.validate() # Confirm environment keys exist on startup
        
        # Initialize internal functional engines
        self.trade_logger = TradeLogger(Config.SYMBOLS)
        self.indicators = IndicatorEngine(Config.SYMBOLS, Config.WINDOW_MINUTES)
        self.signals = SignalEngine(Config.SYMBOLS, self.trade_logger)
        
        # Metrics trackers for system health monitoring
        self.start_time = datetime.now()
        self.last_summary_hour = datetime.now().hour
        self.tick_counts = {s: 0 for s in Config.SYMBOLS}
        self.filtered_counts = {s: 0 for s in Config.SYMBOLS}
        self.cached_equity = 100000.0
        self.cached_bp = 100000.0
        
        self.circuit_breaker_triggered = False
        self.starting_equity = None

        # Configure system pathways based on the active operational mode
        if Config.REPLAY_MODE:
            self.replay_engine = ReplayEngine(Config.SYMBOLS, Config.REPLAY_DAYS, Config.REPLAY_SPEED)
            self.trading_client = None
            self.order_queue = None
            self.starting_equity = 100000.0
        else:
            self.replay_engine = None
            # Setup WebSocket live streams using Alpaca Stock Data Clients
            self.stream = StockDataStream(api_key=Config.API_KEY, secret_key=Config.SECRET_KEY)
            self.order_queue = asyncio.Queue()  # Thread-safe async task processing queue
            
            is_paper = os.getenv("ALPACA_PAPER", "true").lower() == "true"
            self.trading_client = TradingClient(api_key=Config.API_KEY, secret_key=Config.SECRET_KEY, paper=is_paper)
            
            try:
                account = self.trading_client.get_account()
                self.starting_equity = float(account.equity)
                env = "🟢 PAPER TRADING" if is_paper else "🔴 LIVE TRADING"
                logger.info(f"✅ Connected to Alpaca ({env}) | Starting Equity: ${self.starting_equity:,.2f}")
                logger.info(f"🛡️ Circuit Breaker Active: Will halt new entries if equity drops by {Config.MAX_DRAWDOWN_PCT*100}% (Threshold: ${self.starting_equity * (1 - Config.MAX_DRAWDOWN_PCT)[...]
                
                self.display_account_details()
                
            except Exception as e:
                logger.critical(f"❌ Failed to connect to Alpaca Trading API: {e}")
                sys.exit(1)

    def display_account_details(self):
        """Fetches and displays account structure information from live brokerage environments."""
        if Config.REPLAY_MODE:
            logger.info("🎬 Replay Mode: Skipping live account details display.")
            return None

        try:
            account = self.trading_client.get_account()
            logger.info("\n" + "="*50)
            logger.info("       🇸🇬 ALPACA ACCOUNT INFORMATION       ")
            logger.info("="*50)
            logger.info(f"Account ID:        {account.id}")
            logger.info(f"Status:            {account.status}")
            logger.info(f"Cash Balance:      ${float(account.cash):,.2f}")
            logger.info(f"Buying Power:      ${float(account.buying_power):,.2f}")
            logger.info(f"Portfolio Value:   ${float(account.portfolio_value):,.2f}")
            logger.info(f"Day Trading Count: {account.daytrade_count}")
            logger.info(f"Is Pattern Trader? {'Yes' if account.pattern_day_trader else 'No'}")
            logger.info("="*50 + "\n")
            return account
        except Exception as e:
            logger.error(f"❌ Failed to retrieve account info: {e}")
            return None

    async def start_order_worker(self):
        """
        Asynchronous infinite-loop worker task.
        
        Purpose: Processes order items dropped into `self.order_queue` sequentially 
        to isolate order execution from the data stream pipeline.
        """
        logger.info("🔄 Order Worker started. Listening for execution tasks...")
        while True:
            try:
                task = await self.order_queue.get()
                symbol = task["symbol"]
                side = task["side"]       
                qty = task["qty"]
                price = task.get("price")  
                reason = task["reason"]
                limit_price = task.get("limit_price")
                
                # Perform dynamic sizing calculations for new BUY orders
                if side == "BUY" and price is not None:
                    stop_multiplier = (1 - Config.STOP_LOSS_PCT)
                    stop_price = price * stop_multiplier
                    # Allocate size risking exactly 1% of total portfolio equity
                    qty = await self.calculate_dynamic_size(symbol, price, stop_price, risk_pct=0.01)
                    
                    if qty <= 0:
                        logger.warning(f"⚠️ Risk calculation returned 0 shares for {symbol}. Order skipped.")
                        self.signals.force_state(symbol, "CASH", None)
                        self.order_queue.task_done()
                        continue
                    
                    self.signals.entry_qtys[symbol] = qty

                logger.info(f"📤 EXECUTING: {reason} | {symbol} {side} {qty} shares")
                await self._execute_order(symbol, side, qty, limit_price, reason=reason)
                self.order_queue.task_done() # Mark task item completed
                
            except asyncio.CancelledError:
                logger.info("🛑 Order Worker shutting down...")
                break
            except Exception as e:
                logger.error(f"❌ Order Worker Error: {e}", exc_info=True)

    async def equity_monitor(self):
        """
        Risk monitoring thread loop running every 15 seconds.
        
        Purpose: Compares current account equity against drawdown targets. 
        Triggers a global circuit breaker if equity drops below the threshold, 
        halting new entries while allowing existing trades to run.
        """
        if Config.REPLAY_MODE:
            return
            
        while True:
            await asyncio.sleep(15)  
            if not self.circuit_breaker_triggered:
                try:
                    account = await asyncio.to_thread(self.trading_client.get_account)
                    current_equity = float(account.equity)
                    threshold = self.starting_equity * (1 - Config.MAX_DRAWDOWN_PCT)
                    
                    if current_equity <= threshold:
                        self.circuit_breaker_triggered = True
                        drawdown_pct = ((self.starting_equity - current_equity) / self.starting_equity) * 100
                        logger.critical(
                            f"\n{'!'*70}\n"
                            f"🚨 GLOBAL CIRCUIT BREAKER TRIGGERED! 🚨\n"
                            f"Current Equity: ${current_equity:,.2f} has fallen below threshold ${threshold:,.2f}.\n"
                            f"Drawdown: {drawdown_pct:.2f}% (Max Allowed: {Config.MAX_DRAWDOWN_PCT*100}%)\n"
                            f"🛑 Halting all NEW signal evaluations immediately.\n"
                            f"⚠️ Existing open positions will continue to be managed until their natural exit.\n"
                            f"{'!'*70}\n"
                        )
                except Exception as e:
                    logger.error(f"❌ Error checking circuit breaker equity: {e}")

    async def handle_trade_tick(self, data):
        """
        Primary transaction parser mapped to data event handlers.
        
        Purpose: Parses data objects, filters out low-liquidity spikes, 
        sends updates to the technical engines, and manages conditional 
        routing to the order workers.
        """
        try:
            symbol = data.symbol
            price = float(data.price)
            volume = float(data.size)
            timestamp = data.timestamp

            self.tick_counts[symbol] = self.tick_counts.get(symbol, 0) + 1

            # Liquidity Filter Check
            if not is_liquid(volume):
                self.filtered_counts[symbol] = self.filtered_counts.get(symbol, 0) + 1
                return

            # Circuit Breaker Block
            if self.circuit_breaker_triggered and self.signals.states.get(symbol) == "CASH":
                return

            # Feed tick data into the IndicatorEngine to calculate technical metrics
            metrics = await self.indicators.calculate_metrics(symbol, price, volume, timestamp)
            if not metrics: 
                return

            # Check for strategy execution signals
            signal = await self.signals.check_conditions(symbol, metrics)

            if signal:
                logger.info(
                    f"\n🚨 SIGNAL [{symbol}]\n→ {signal}\n→ VWAP: ${metrics['vwap']:.2f} | Bands: ${metrics['lower_band']:.2f} - ${metrics['upper_band']:.2f}"
                    f"\n→ Volume: {volume:,.0f} shares | Local Time: {datetime.now().strftime('%H:%M:%S')}\n" + "-"*70
                )
                
                # Route live trading tasks directly to the execution pipeline worker queue
                if not Config.REPLAY_MODE:
                    await self._process_live_order(symbol, signal, price)
                    
        except Exception as e:
            logger.error(f"❌ Error in handle_trade_tick for {getattr(data, 'symbol', 'UNKNOWN')}: {e}", exc_info=True)

    async def _process_live_order(self, symbol: str, signal: str, price: float):
        """Determines order parameters (buy/sell, quantity checks) before adding items to the worker task queue."""
        if "ENTER" in signal:
            order_side = "BUY"
            qty = None  # Dynamic sizing calculation handles this inside the order worker loop
        else:
            order_side = "SELL"
            qty = self.signals.entry_qtys.get(symbol, 0.0)
            
            # Fallback check: Query the brokerage directly if local size parameters look empty
            if not qty or qty <= 0:
                try:
                    position = await asyncio.to_thread(self.trading_client.get_open_position, symbol)
                    if position and hasattr(position, 'qty'):
                        qty = abs(float(position.qty))
                        logger.info(f"✅ Queried live position for {symbol}: {qty} shares")
                    else:
                        logger.warning(f"⚠️ Position object for {symbol} missing qty attribute. Using fallback.")
                        qty = 10.0
                except Exception as e:
                    logger.warning(f"⚠️ Could not query live position for {symbol}: {e}. Using fallback qty=10.0")
                    qty = 10.0

            if order_side == "SELL" and qty < 1.0:
                logger.error(f"🚫 Invalid exit quantity for {symbol}: {qty}. Skipping order to prevent orphan.")
                self.signals.force_state(symbol, "CASH", None)
                return

        # Append structured order data package directly to the async worker queue
        await self.order_queue.put({
            "symbol": symbol,
            "side": order_side,
            "qty": qty,
            "price": price,  
            "reason": signal,
            "limit_price": None 
        })

    async def _execute_order(self, symbol: str, side: str, qty: float, limit_price: float = None, reason: str = None):
        """
        Handles the execution loop for API transactions with Alpaca endpoints.
        
        Purpose: Submits limit orders to improve execution spreads, monitors filled status 
        via short-polling loops, and resets position tracking states if timeouts or errors occur.
        """
        try:
            # Generate structured Limit Order requests to minimize slippage
            order_request = LimitOrderRequest(
                symbol=symbol, qty=qty,
                side=OrderSide.BUY if side == "BUY" else OrderSide.SELL,
                time_in_force=TimeInForce.DAY
            )

            # Offload synchronous execution calls to an external worker thread
            order = await asyncio.to_thread(self.trading_client.submit_order, order_data=order_request)
            
            # Active tracking wait loop for checking filled status changes
            max_wait_seconds = 30
            for _ in range(max_wait_seconds):
                await asyncio.sleep(1)
                updated_order = await asyncio.to_thread(self.trading_client.get_order_by_id, order.id)
                
                if updated_order.status.value == "filled":
                    filled_price = float(updated_order.filled_avg_price)
                    logger.info(f"🎯 ORDER FILLED: {symbol} {side} {qty} shares @ ${filled_price}")
                    
                    # Update local state tracking parameters once verification returns filled status
                    if side == "BUY":
                        self.signals.states[symbol] = "LONG"
                        self.signals.entry_prices[symbol] = filled_price
                        self.signals.entry_times[symbol] = datetime.now(timezone.utc)
                    else:
                        self.signals._clear_position(symbol, exit_price=filled_price, exit_reason=reason or "VWAP_REVERSION")
                    return
                    
                elif updated_order.status.value in ["rejected", "canceled", "expired"]:
                    logger.error(f"🚫 ORDER FAILED: {symbol} | Reverting state.")
                    revert_state = "CASH" if side == "BUY" else "LONG"
                    self.signals.states[symbol] = revert_state
                    return

            # Timeout Handling: Cancel the order if it remains unfilled after 30 seconds
            logger.warning(f"⏳ TIMEOUT: Canceling pending {side} order for {symbol}.")
            await asyncio.to_thread(self.trading_client.cancel_order_by_id, order.id)
            self.signals.states[symbol] = "CASH" if side == "BUY" else "LONG"

        except Exception as e:
            logger.error(f"💥 Execution Error for {symbol}: {e}", exc_info=True)
            self.signals.states[symbol] = "CASH" if side == "BUY" else "LONG"

    async def calculate_dynamic_size(self, symbol: str, entry_price: float, stop_price: float, risk_pct: float = 0.01) -> float:
        """
        Dynamically calculates trade sizing based on specific risk guidelines.
        
        Formula applied: Size = (Portfolio Equity * Target Risk Percentage) / Distance to Stop-Loss Price
        Includes protection constraints to prevent risking more than 20% of available capital on any single trade.
        
        Changed from buying_power to equity-based caps for safer position sizing:
        - Equity represents actual account value, not leveraged buying power
        - Prevents over-leveraging on margin accounts
        - Results in ~50% smaller positions, reducing account risk
        """
        try:
            account = await asyncio.to_thread(self.trading_client.get_account)
            equity = float(account.equity)
            
            risk_amount = equity * risk_pct  # Max cash loss size threshold parameter
            risk_per_share = abs(entry_price - stop_price)
            
            if risk_per_share == 0:
                return 1.0
            
            raw_shares = risk_amount / risk_per_share

            # Use total equity instead of buying power for safety
            # This prevents over-leveraging when using margin leverage
            max_shares_by_equity = (equity * 0.20) / entry_price  # Caps single trade at 20% of equity
            absolute_max_shares = (equity * 0.95) / entry_price   # Emergency cap at 95% of equity

            final_shares = min(raw_shares, max_shares_by_equity, absolute_max_shares)
            return round(final_shares, 4) 
        except Exception as e:
            logger.error(f"❌ Failed to calculate position size: {e}")
            return 0.0

    async def heartbeat(self):
        """Continuous heartbeat logging running every 60 seconds to track application metrics and health."""
        while True:
            await asyncio.sleep(60)
            local_now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            total_ticks = sum(self.tick_counts.values())
            total_filtered = sum(self.filtered_counts.values())
            
            balance_info = ""
            if not Config.REPLAY_MODE:
                try:
                    account = await asyncio.to_thread(self.trading_client.get_account)
                    self.cached_equity = float(account.equity) 
                    self.cached_bp = float(account.buying_power) 
                    balance_info = f"Equity: ${self.cached_equity:,.2f} | Cash: ${float(account.cash):,.2f} | BP: ${self.cached_bp:,.2f}"
                except Exception:
                    balance_info = "Equity: [Error Fetching]"

            logger.info(
                f"💓 Heartbeat | {local_now} | {balance_info} | "
                f"Ticks: {total_ticks:,} | Filtered: {total_filtered:,}"
            )

            # Hour change check: Print a performance summary once per hour
            current_hour = datetime.now().hour
            if current_hour != self.last_summary_hour:
                self.trade_logger.log_periodic_summary(hours=1)
                self.last_summary_hour = current_hour

    def start(self):
        """Initializes core execution components based on the selected simulation or live runtime paths."""
        if Config.REPLAY_MODE:
            logger.info("🎬 MODE: Historical Data Replay")
            logger.info(f"📋 Watchlist: {Config.SYMBOLS} | Days: {Config.REPLAY_DAYS} | Speed: {Config.REPLAY_SPEED}s")
            async def run_replay_async():
                await self.replay_engine.run_replay(self)
            asyncio.run(run_replay_async())
        else:
            logger.info(f"🚀 MODE: Live Market Stream & Execution Layer")
            logger.info(f"📋 Watchlist: {Config.SYMBOLS}")
            if Config.ENABLE_PDT_CHECK:
                logger.warning("⚠️ PDT Mode Enabled: Ensure account equity >= $25k for >3 day trades/5 days")
            
            async def main_loop():
                # Spin up asynchronous execution workers and risk monitoring loops
                worker_task = asyncio.create_task(self.start_order_worker())
                hb_task = asyncio.create_task(self.heartbeat())
                monitor_task = asyncio.create_task(self.equity_monitor()) 
                
                # Subscribe the handle_trade_tick callback method to raw market stream endpoints
                self.stream.subscribe_trades(self.handle_trade_tick, *Config.SYMBOLS)
                stream_task = asyncio.create_task(asyncio.to_thread(self.stream.run))
                
                try:
                    await asyncio.gather(stream_task, worker_task, hb_task, monitor_task)
                except asyncio.CancelledError:
                    pass
                finally:
                    # Clean up and cancel active tasks on shutdown
                    worker_task.cancel()
                    hb_task.cancel()
                    monitor_task.cancel()

                    if not Config.REPLAY_MODE and self.stream:
                        try:
                            self.stream.stop()
                        except Exception as e:
                            logger.info(f"Stream closed gracefully (or was already disconnected).")

            try:
                asyncio.run(main_loop())
            except KeyboardInterrupt:
                logger.info("🛑 Bot execution manually stopped by KeyboardInterrupt.")
            except Exception as e:
                logger.critical(f"💥 Fatal error in execution loop: {e}", exc_info=True)
            finally:
                runtime = datetime.now() - self.start_time
                logger.info(f"👋 Bot stopped. Runtime: {runtime}")

# =========================================================
# ENTRY POINT
# =========================================================
if __name__ == "__main__":
    try:
        bot = TradingSystem()
        bot.start()
    except Exception as e:
        logger.critical(f"Failed to initialize bot: {e}", exc_info=True)
        sys.exit(1)
