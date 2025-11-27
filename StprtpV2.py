#!/usr/bin/env python3
"""
Rolling 15-Day High/Low Breakout Strategy (V2)
---------------------------------------------

Key points:
- Uses previous "block" (biweekly / weekly / monthly / quarterly) high/low as breakout levels.
- Entry:  15:15 price > previous-block high  → BUY (subject to circuit-flat filter)
- Exit:   15:15 price < previous-block low   → SELL
- Flat (circuit) filter: if 15:00–15:15 range <= threshold, defer signals as pending.
- Uses min-5 data for CMP @ 15:15, with sanity checks vs daily close / prev close.
- Block granularity controlled by YAML: strategy.block_mode = biweekly | weekly | monthly | quarterly.

Excel output:
- Summary
- Transactions
- Daily_NAV
- Block_Summary
- Pending_Signals
- Benchmarks

All to_excel calls are pandas-3 compatible (keyword arguments).
"""

import os
import sys
import math
import yaml
import pickle
import hashlib
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any, Set

import numpy as np
import pandas as pd

from openpyxl import load_workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter


# ============================================================================
# Pandas Month-End Compatibility
# ============================================================================

def month_end_alias() -> str:
    """Return month-end alias compatible with installed pandas."""
    try:
        pd.tseries.frequencies.to_offset("ME")
        return "ME"
    except Exception:
        return "M"


def to_month_period(dt_series: pd.Series) -> pd.Series:
    alias = month_end_alias()
    try:
        return dt_series.dt.to_period(alias)
    except Exception:
        return dt_series.dt.to_period("M")


# ============================================================================
# Dataclasses / Config
# ============================================================================

@dataclass
class RunConfig:
    run_id: str
    timezone: str = "Asia/Kolkata"
    capital_base: float = 1_000_000.0
    multiplier: int = 20
    compounding: bool = True
    entry_time: str = "15:15"
    exit_time: str = "15:15"
    start_date: Optional[str] = None
    end_date: Optional[str] = None


@dataclass
class DataConfig:
    root_dir: str
    symbols: List[str] = field(default_factory=list)
    path_pattern_daily: str = "{root}\\{symbol}\\{symbol}_D.parquet"
    path_pattern_min5: str = "{root}\\{symbol}\\{symbol}_5.parquet"
    benchmarks: List[str] = field(default_factory=list)
    benchmark_path_pattern_daily: str = ""
    use_cache: bool = True
    cache_dir: Optional[str] = None
    parallel_load: bool = True


@dataclass
class StrategyConfig:
    max_lots_per_symbol: int = 999999
    circuit_flat_threshold_pct: float = 0.05
    # Price sanity (avoid fake huge gaps due to bad min5 ticks)
    price_sanity_max_gap_pct: float = 40.0
    price_sanity_min_price: float = 0.01
    # Block granularity (from YAML): biweekly / weekly / monthly / quarterly
    block_mode: str = "biweekly"


@dataclass
class CostsConfig:
    brokerage_pct_per_side: float = 0.0


@dataclass
class ReportConfig:
    output_dir: str = "./Reports"
    make_charts: bool = True
    risk_free_rate: float = 0.0
    excel_sheets: Dict[str, bool] = field(default_factory=dict)


@dataclass
class LoggingConfig:
    level: str = "INFO"
    seed: Optional[int] = None


# ============================================================================
# Utilities
# ============================================================================

class Logger:
    def __init__(self, level: str = "INFO"):
        self.level = (level or "INFO").upper()

    def info(self, msg: str):
        if self.level in ("INFO", "DEBUG"):
            print(msg, flush=True)

    def debug(self, msg: str):
        if self.level == "DEBUG":
            print(msg, flush=True)

    def warn(self, msg: str):
        print(f"[WARN] {msg}", flush=True)


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def read_yaml(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def to_tz(series: pd.Series, tz: str) -> pd.Series:
    s = pd.to_datetime(series, errors="coerce").dropna()
    if s.empty:
        return s
    if getattr(s.dt, "tz", None) is None:
        return s.dt.tz_localize(tz, ambiguous="infer", nonexistent="shift_forward")
    return s.dt.tz_convert(tz)


def normalize_ohlc(df: pd.DataFrame, tz: str) -> pd.DataFrame:
    cmap = {c.lower().strip(): c for c in df.columns}

    if "datetime" in cmap:
        dtcol = cmap["datetime"]
    elif "date" in cmap:
        dtcol = cmap["date"]
    else:
        raise ValueError("Expected datetime/date column in OHLC file.")

    out = df.rename(columns={cmap[dtcol.lower()]: "datetime"}).copy()
    out["datetime"] = to_tz(out["datetime"], tz)

    for req in ["open", "high", "low", "close"]:
        if req not in cmap:
            for k, v in cmap.items():
                if k.startswith(req):
                    cmap[req] = v
                    break
        if req not in cmap:
            raise ValueError(f"Missing {req} column")
        out.rename(columns={cmap[req]: req}, inplace=True)

    out = out[["datetime", "open", "high", "low", "close"]].copy()
    out = out.dropna()
    return out


def load_daily_parquet(path: str, tz: str) -> pd.DataFrame:
    df = pd.read_parquet(path)
    return normalize_ohlc(df, tz)


def load_daily_excel(path: str, tz: str) -> pd.DataFrame:
    df = pd.read_excel(path)
    return normalize_ohlc(df, tz)


def load_min5_parquet(path: str, tz: str) -> pd.DataFrame:
    df = pd.read_parquet(path)
    return normalize_ohlc(df, tz)


def load_min5_excel(path: str, tz: str) -> pd.DataFrame:
    df = pd.read_excel(path)
    return normalize_ohlc(df, tz)


def stamp_dt(day: pd.Timestamp, hhmm: str, tz: str) -> pd.Timestamp:
    h, m = map(int, hhmm.split(":"))
    dt = pd.Timestamp(year=day.year, month=day.month, day=day.day, hour=h, minute=m)
    return dt.tz_localize(tz)


# ============================================================================
# XIRR solver
# ============================================================================

def xirr_solver(cash_flows: List[Tuple[pd.Timestamp, float]]) -> float:
    if len(cash_flows) < 2:
        return np.nan

    flows = sorted(cash_flows, key=lambda x: x[0])
    d0 = flows[0][0]

    def npv(rate: float) -> float:
        tot = 0.0
        for d, c in flows:
            years = (d - d0).days / 365.0
            tot += c / ((1 + rate) ** years)
        return tot

    def d_npv(rate: float) -> float:
        tot = 0.0
        for d, c in flows:
            years = (d - d0).days / 365.0
            if years == 0:
                continue
            tot += -(years * c) / ((1 + rate) ** (years + 1))
        return tot

    rate = 0.2
    for _ in range(100):
        f = npv(rate)
        df = d_npv(rate)
        if abs(df) < 1e-12:
            break
        new_rate = rate - f / df
        if abs(new_rate - rate) < 1e-10:
            rate = new_rate
            break
        rate = new_rate

    return rate


# ============================================================================
# Data cache
# ============================================================================

class DataCache:
    def __init__(self, cache_dir: Optional[str] = None):
        self.cache_dir = cache_dir or os.path.join(os.path.dirname(__file__), ".cache")
        os.makedirs(self.cache_dir, exist_ok=True)

    def get_cache_key(self, filepath: str) -> str:
        try:
            mtime = os.path.getmtime(filepath)
        except FileNotFoundError:
            mtime = 0
        key = f"{filepath}_{mtime}"
        return hashlib.md5(key.encode()).hexdigest()

    def load_cached(self, filepath: str, loader_func, *args, **kwargs) -> pd.DataFrame:
        if not os.path.exists(filepath):
            return pd.DataFrame()

        cache_key = self.get_cache_key(filepath)
        cache_path = os.path.join(self.cache_dir, f"{cache_key}.pkl")

        if os.path.exists(cache_path):
            try:
                with open(cache_path, "rb") as f:
                    return pickle.load(f)
            except Exception:
                pass

        data = loader_func(filepath, *args, **kwargs)

        try:
            with open(cache_path, "wb") as f:
                pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)
        except Exception:
            pass

        return data


# ============================================================================
# Lot
# ============================================================================

@dataclass
class Lot:
    symbol: str
    qty: int
    entry_price: float
    entry_dt: pd.Timestamp
    block_id: str
    exit_price: Optional[float] = None
    exit_dt: Optional[pd.Timestamp] = None
    pnl: float = 0.0
    pnl_pct: float = 0.0

    @property
    def holding_days(self) -> int:
        if not self.exit_dt:
            return 0
        return (self.exit_dt.date() - self.entry_dt.date()).days


# ============================================================================
# Backtester
# ============================================================================

class Rolling15HLBacktester:
    def __init__(
        self,
        run_cfg: RunConfig,
        data_cfg: DataConfig,
        strat_cfg: StrategyConfig,
        costs_cfg: CostsConfig,
        report_cfg: ReportConfig,
        log_cfg: LoggingConfig,
    ):
        self.run_cfg = run_cfg
        self.data_cfg = data_cfg
        self.strat_cfg = strat_cfg
        self.costs_cfg = costs_cfg
        self.report_cfg = report_cfg
        self.log_cfg = log_cfg
        self.logger = Logger(log_cfg.level)

        self.daily_data: Dict[str, pd.DataFrame] = {}
        self.min5_data: Dict[str, pd.DataFrame] = {}
        self.benchmark_data: Dict[str, pd.DataFrame] = {}
        self.cache = DataCache(data_cfg.cache_dir) if data_cfg.use_cache else None

        self.cash = run_cfg.capital_base
        self.initial_capital = run_cfg.capital_base
        self.net_realized_pnl = 0.0

        # Track max deployed BASE capital (not including profits)
        self.max_base_capital_deployed = 0.0

        self.open_lots: Dict[str, List[Lot]] = {}
        self.closed_lots: List[Lot] = []

        self.all_days_list: List[pd.Timestamp] = []
        self.daily_equity_series: List[Tuple[pd.Timestamp, float]] = []
        self.daily_invested_series: List[Tuple[pd.Timestamp, float]] = []
        self.transaction_log: List[Dict[str, Any]] = []
        self.daily_snapshot_log: List[Dict[str, Any]] = []
        self.block_summary_log: List[Dict[str, Any]] = []
        self.pending_signals_log: List[Dict[str, Any]] = []

        # Cash flows only for deployed capital XIRR
        self.deployed_capital_cash_flows: List[Tuple[pd.Timestamp, float]] = []

        # Block-level flags
        self.buy_triggered_in_block: Dict[str, Set[str]] = {}
        self.sell_triggered_in_block: Dict[str, Set[str]] = {}

        # Pending signals
        self.pending_buy: Dict[str, Optional[Dict[str, Any]]] = {}
        self.pending_sell: Dict[str, Optional[Dict[str, Any]]] = {}

        # To avoid repeating sanity warnings
        self._sanity_warned: Set[Tuple[str, pd.Timestamp]] = set()

        self.logger.info("🚀 Initializing Rolling 15-Day HL Breakout Backtester (V2)")
        self.logger.info(f"   Capital: ₹{run_cfg.capital_base:,.0f}")
        self.logger.info(f"   Multiplier: {run_cfg.multiplier}")
        self.logger.info(f"   Compounding: {run_cfg.compounding}")
        self.logger.info(f"   Block mode: {self.strat_cfg.block_mode}")

    # ----------------------------------------------------------------------
    # Data loading
    # ----------------------------------------------------------------------

    def _discover_symbols(self, path: str) -> List[str]:
        self.logger.info(f"[DISCOVER] Scanning for symbols in: {path}")
        try:
            dirs = [
                d for d in os.listdir(path)
                if os.path.isdir(os.path.join(path, d)) and not d.startswith(".")
            ]
            self.logger.info(f"[DISCOVER] Found {len(dirs)} potential symbols.")
            return sorted(dirs)
        except Exception as e:
            self.logger.warn(f"[DISCOVER] Error: {e}")
            return []

    def _load_symbol_data(self, symbol: str) -> Optional[Tuple[pd.DataFrame, pd.DataFrame]]:
        daily_path = self.data_cfg.path_pattern_daily.format(root=self.data_cfg.root_dir, symbol=symbol)
        min5_path = self.data_cfg.path_pattern_min5.format(root=self.data_cfg.root_dir, symbol=symbol)

        daily_parq = daily_path.replace(".xlsx", ".parquet")
        daily_xlsx = daily_path.replace(".parquet", ".xlsx")
        min5_parq = min5_path.replace(".xlsx", ".parquet")
        min5_xlsx = min5_path.replace(".parquet", ".xlsx")

        if os.path.exists(daily_parq):
            daily_loader = load_daily_parquet
            daily_path = daily_parq
        elif os.path.exists(daily_xlsx):
            daily_loader = load_daily_excel
            daily_path = daily_xlsx
        else:
            return None

        if os.path.exists(min5_parq):
            min5_loader = load_min5_parquet
            min5_path = min5_parq
        elif os.path.exists(min5_xlsx):
            min5_loader = load_min5_excel
            min5_path = min5_xlsx
        else:
            return None

        if self.cache:
            ddf = self.cache.load_cached(daily_path, daily_loader, self.run_cfg.timezone)
            mdf = self.cache.load_cached(min5_path, min5_loader, self.run_cfg.timezone)
        else:
            ddf = daily_loader(daily_path, self.run_cfg.timezone)
            mdf = min5_loader(min5_path, self.run_cfg.timezone)

        if ddf.empty or mdf.empty:
            return None

        ddf = ddf.set_index("datetime").sort_index()
        mdf = mdf.set_index("datetime").sort_index()
        return ddf, mdf

    def _load_data_parallel(self, symbols: List[str]) -> None:
        from concurrent.futures import ThreadPoolExecutor, as_completed

        self.logger.info(f"Loading {len(symbols)} symbols (parallel)...")
        with ThreadPoolExecutor(max_workers=os.cpu_count() or 4) as ex:
            futs = {ex.submit(self._load_symbol_data, s): s for s in symbols}
            for fut in as_completed(futs):
                s = futs[fut]
                try:
                    res = fut.result()
                    if res:
                        self.daily_data[s], self.min5_data[s] = res
                except Exception as e:
                    self.logger.warn(f"Failed to load {s}: {e}")
        self.logger.info(f"✓ Loaded {len(self.daily_data)} symbols.")

    def _load_data_sequential(self, symbols: List[str]) -> None:
        self.logger.info(f"Loading {len(symbols)} symbols (sequential)...")
        for s in symbols:
            res = self._load_symbol_data(s)
            if res:
                self.daily_data[s], self.min5_data[s] = res
        self.logger.info(f"✓ Loaded {len(self.daily_data)} symbols.")

    def _load_benchmarks(self):
        benches = self.data_cfg.benchmarks
        pat = self.data_cfg.benchmark_path_pattern_daily

        if not benches and pat:
            self.logger.info("No benchmarks in YAML, auto-discovering...")
            try:
                tmp = pat.format(symbol="TEST")
                bench_root = os.path.dirname(tmp)
                benches = self._discover_symbols(bench_root)
                self.data_cfg.benchmarks = benches
            except Exception as e:
                self.logger.warn(f"Benchmark auto-discovery failed: {e}")
                benches = []

        if not benches or not pat:
            return

        self.logger.info(f"\n📈 Loading {len(benches)} benchmarks...")
        for b in benches:
            try:
                bench_path = pat.format(symbol=b)
                bench_parq = bench_path.replace(".xlsx", ".parquet")
                bench_xlsx = bench_path.replace(".parquet", ".xlsx")

                if os.path.exists(bench_parq):
                    loader = load_daily_parquet
                    bench_path = bench_parq
                elif os.path.exists(bench_xlsx):
                    loader = load_daily_excel
                    bench_path = bench_xlsx
                else:
                    continue

                if self.cache:
                    bdf = self.cache.load_cached(bench_path, loader, self.run_cfg.timezone)
                else:
                    bdf = loader(bench_path, self.run_cfg.timezone)

                if not bdf.empty:
                    bdf = bdf.set_index("datetime").sort_index()
                    self.benchmark_data[b] = bdf
                    self.logger.info(f"   ✓ {b}")
            except Exception as e:
                self.logger.warn(f"   ✗ {b}: {e}")

    def load_data(self):
        symbols = self.data_cfg.symbols or self._discover_symbols(self.data_cfg.root_dir)
        self.data_cfg.symbols = symbols

        if self.data_cfg.parallel_load:
            self._load_data_parallel(symbols)
        else:
            self._load_data_sequential(symbols)

        if not self.daily_data:
            raise RuntimeError("No symbol data loaded.")

        self._load_benchmarks()

    # ----------------------------------------------------------------------
    # Price helpers
    # ----------------------------------------------------------------------

    def _daily_row_for_day(self, symbol: str, day: pd.Timestamp) -> Optional[pd.Series]:
        ddf = self.daily_data.get(symbol)
        if ddf is None or ddf.empty:
            return None
        sub = ddf.loc[ddf.index.date == day.date()]
        if sub.empty:
            return None
        return sub.iloc[-1]

    def _prev_daily_close(self, symbol: str, day: pd.Timestamp) -> Optional[float]:
        ddf = self.daily_data.get(symbol)
        if ddf is None or ddf.empty:
            return None
        prev = ddf.loc[ddf.index.date < day.date()]
        if prev.empty:
            return None
        return float(prev["close"].iloc[-1])

    def get_bar_price(self, symbol: str, day: pd.Timestamp, hhmm: str) -> Optional[float]:
        if symbol not in self.min5_data:
            return None
        ts = stamp_dt(day, hhmm, self.run_cfg.timezone)
        mdf = self.min5_data[symbol]
        try:
            if ts in mdf.index:
                p = float(mdf.loc[ts, "close"])
            else:
                p = float(mdf.loc[:ts].iloc[-1]["close"])
        except Exception:
            return None

        if not np.isfinite(p) or p <= self.strat_cfg.price_sanity_min_price:
            return None
        return p

    def get_cmp_1515(self, symbol: str, day: pd.Timestamp) -> Optional[float]:
        """
        15:15 CMP with sanity checks vs prev close / daily range.
        Fallback to daily close / prev close if min5 is weird.
        """
        cand = self.get_bar_price(symbol, day, self.run_cfg.entry_time)

        row_today = self._daily_row_for_day(symbol, day)
        daily_close_today = float(row_today["close"]) if row_today is not None else None
        daily_high_today = float(row_today["high"]) if row_today is not None else None
        daily_low_today = float(row_today["low"]) if row_today is not None else None
        prev_close = self._prev_daily_close(symbol, day)

        # If we don't even have a candidate, fallback
        if cand is None:
            return daily_close_today if daily_close_today is not None else prev_close

        # Huge gap vs previous close? fallback
        if prev_close is not None and prev_close > 0:
            gap_pct = abs(cand - prev_close) / prev_close * 100.0
            if gap_pct > self.strat_cfg.price_sanity_max_gap_pct:
                fb = daily_close_today if daily_close_today is not None else prev_close
                if fb is not None and (symbol, day) not in self._sanity_warned:
                    self._sanity_warned.add((symbol, day))
                    self.logger.warn(
                        f"[SANITY] {symbol} {day.date()} CMP {cand:.2f} vs prev close {prev_close:.2f} "
                        f"gap {gap_pct:.1f}% -> using {fb:.2f}"
                    )
                return fb

        # Outside daily range? fallback
        if daily_high_today is not None and daily_low_today is not None:
            if cand < daily_low_today * 0.90 or cand > daily_high_today * 1.10:
                fb = daily_close_today if daily_close_today is not None else cand
                if (symbol, day) not in self._sanity_warned:
                    self._sanity_warned.add((symbol, day))
                    self.logger.warn(
                        f"[SANITY] {symbol} {day.date()} CMP {cand:.2f} outside daily range "
                        f"({daily_low_today:.2f}-{daily_high_today:.2f}) -> using {fb:.2f}"
                    )
                return fb

        return cand

    def is_circuit_flat(self, symbol: str, day: pd.Timestamp) -> bool:
        closes = []
        for t in ["15:00", "15:10", "15:15"]:
            c = self.get_bar_price(symbol, day, t)
            if c is not None:
                closes.append(c)
        if len(closes) < 2:
            return False
        closes = np.array(closes, dtype=float)
        rng_pct = (closes.max() - closes.min()) / max(closes.min(), 1e-9) * 100.0
        return rng_pct <= self.strat_cfg.circuit_flat_threshold_pct

    # ----------------------------------------------------------------------
    # Blocks
    # ----------------------------------------------------------------------

    def _build_trading_calendar(self) -> List[pd.Timestamp]:
        all_dates = set()
        for df in self.daily_data.values():
            for dt in df.index:
                all_dates.add(pd.Timestamp(dt.date()))
        cal = sorted(all_dates)

        if self.run_cfg.start_date:
            s = pd.Timestamp(self.run_cfg.start_date).date()
            cal = [d for d in cal if d.date() >= s]
        if self.run_cfg.end_date:
            e = pd.Timestamp(self.run_cfg.end_date).date()
            cal = [d for d in cal if d.date() <= e]
        return cal

    def _build_blocks(self, calendar: List[pd.Timestamp]) -> List[Dict[str, Any]]:
        """
        Build blocks depending on strategy.block_mode:

        biweekly (default):  A = 1–15, B = 16–end
        weekly:              W1 = 1–7, W2 = 8–14, W3 = 15–21, W4 = 22–end
        monthly:             M = 1–end
        quarterly:           Q1..Q4 (calendar quarters)
        """
        blocks: List[Dict[str, Any]] = []
        if not calendar:
            return blocks

        mode = getattr(self.strat_cfg, "block_mode", "biweekly")
        if isinstance(mode, str):
            mode = mode.lower().strip()
        else:
            mode = "biweekly"

        valid_modes = {"biweekly", "weekly", "monthly", "quarterly"}
        if mode not in valid_modes:
            self.logger.warn(f"Unknown block_mode '{mode}', defaulting to 'biweekly'.")
            mode = "biweekly"

        cal = sorted(calendar)

        if mode in ("biweekly", "weekly", "monthly"):
            months = sorted({(d.year, d.month) for d in cal})
            for y, m in months:
                month_days = [d for d in cal if d.year == y and d.month == m]
                if not month_days:
                    continue

                if mode == "biweekly":
                    block_specs = [
                        ("A", [d for d in month_days if d.day <= 15]),
                        ("B", [d for d in month_days if d.day >= 16]),
                    ]
                elif mode == "weekly":
                    block_specs = [
                        ("W1", [d for d in month_days if 1 <= d.day <= 7]),
                        ("W2", [d for d in month_days if 8 <= d.day <= 14]),
                        ("W3", [d for d in month_days if 15 <= d.day <= 21]),
                        ("W4", [d for d in month_days if d.day >= 22]),
                    ]
                else:  # monthly
                    block_specs = [("M", month_days)]

                for label, days in block_specs:
                    if not days:
                        continue
                    blocks.append({
                        "id": f"{y}-{m:02d}-{label}",
                        "start": days[0],
                        "end": days[-1],
                        "month": (y, m),
                        "label": label,
                    })

        else:  # quarterly
            quarters = sorted({(d.year, (d.month - 1) // 3 + 1) for d in cal})
            for y, q in quarters:
                q_days = [d for d in cal if d.year == y and (d.month - 1) // 3 + 1 == q]
                if not q_days:
                    continue
                label = f"Q{q}"
                blocks.append({
                    "id": f"{y}-{label}",
                    "start": q_days[0],
                    "end": q_days[-1],
                    "month": (y, q),
                    "label": label,
                })

        return blocks

    def _prev_block_for(self, blocks: List[Dict[str, Any]], idx: int) -> Optional[Dict[str, Any]]:
        if idx == 0:
            return None
        return blocks[idx - 1]

    def _get_prev_range(self, symbol: str, prev_block: Dict[str, Any]) -> Tuple[Optional[float], Optional[float]]:
        ddf = self.daily_data[symbol]
        s = prev_block["start"]
        e = prev_block["end"]
        sub = ddf[(ddf.index.date >= s.date()) & (ddf.index.date <= e.date())]
        if sub.empty:
            return None, None
        return float(sub["high"].max()), float(sub["low"].min())

    # ----------------------------------------------------------------------
    # Trading helpers
    # ----------------------------------------------------------------------

    def _current_capital_for_lot(self) -> float:
        if not self.run_cfg.compounding:
            return self.initial_capital
        return self.initial_capital + self.net_realized_pnl

    def _log_txn(self, rec: Dict[str, Any]):
        self.transaction_log.append(rec)

    def _execute_buy(self, day: pd.Timestamp, symbol: str, price: float, block_id: str, reason: str) -> bool:
        current_cap = self._current_capital_for_lot()
        lot_value = current_cap / float(self.run_cfg.multiplier)
        qty = int(lot_value / max(price, 1e-9))
        qty = max(qty, 1)

        bps = self.costs_cfg.brokerage_pct_per_side
        gross = qty * price
        cost = gross * (1 + bps)

        if cost > self.cash:
            self._log_txn({
                "Date": day, "Symbol": symbol, "Side": "BUY",
                "Price": price, "Qty": qty, "Block": block_id,
                "Reason": reason, "Status": "SKIPPED_NO_CASH"
            })
            return False

        self.cash -= cost
        lot = Lot(symbol=symbol, qty=qty, entry_price=price, entry_dt=day, block_id=block_id)
        self.open_lots.setdefault(symbol, []).append(lot)

        self.deployed_capital_cash_flows.append((day, -cost))

        self._log_txn({
            "Date": day, "Symbol": symbol, "Side": "BUY",
            "Price": price, "Qty": qty,
            "Gross": gross, "Brokerage": gross * bps, "NetCashImpact": -cost,
            "Block": block_id, "Reason": reason, "Status": "EXECUTED"
        })
        return True

    def _execute_sell(self, day: pd.Timestamp, symbol: str, price: float, block_id: str, reason: str) -> bool:
        lots = self.open_lots.get(symbol, [])
        if not lots:
            self._log_txn({
                "Date": day, "Symbol": symbol, "Side": "SELL",
                "Price": price, "Qty": 0, "Block": block_id,
                "Reason": reason, "Status": "SKIPPED_NO_LOTS"
            })
            return False

        lot = lots.pop(0)
        bps = self.costs_cfg.brokerage_pct_per_side

        gross = lot.qty * price
        proceeds = gross * (1 - bps)

        cost_in = lot.qty * lot.entry_price * (1 + bps)
        pnl = proceeds - cost_in
        pnl_pct = pnl / max(lot.qty * lot.entry_price, 1e-9) * 100.0

        lot.exit_price = price
        lot.exit_dt = day
        lot.pnl = pnl
        lot.pnl_pct = pnl_pct
        self.closed_lots.append(lot)

        self.cash += proceeds
        self.net_realized_pnl += pnl

        self.deployed_capital_cash_flows.append((day, proceeds))

        self._log_txn({
            "Date": day, "Symbol": symbol, "Side": "SELL",
            "Price": price, "Qty": lot.qty,
            "EntryPrice": lot.entry_price, "EntryDate": lot.entry_dt,
            "Gross": gross, "Brokerage": gross * bps, "NetCashImpact": proceeds,
            "PnL": pnl, "PnL%": pnl_pct, "HoldingDays": lot.holding_days,
            "Block": block_id, "Reason": reason, "Status": "EXECUTED"
        })
        return True

    def _market_value_positions(self, day: pd.Timestamp) -> float:
        mv = 0.0
        for sym, lots in self.open_lots.items():
            if not lots:
                continue
            price = self.get_cmp_1515(sym, day)
            if price is None:
                # Fallback: use last available daily close
                ddf = self.daily_data.get(sym)
                if ddf is not None:
                    prev = ddf[ddf.index.date <= day.date()]
                    if not prev.empty:
                        price = float(prev["close"].iloc[-1])
            if price is None:
                price = lots[0].entry_price
            qty = sum(l.qty for l in lots)
            mv += qty * price
        return mv

    def _total_cost_positions(self) -> float:
        total = 0.0
        for lots in self.open_lots.values():
            for lot in lots:
                total += lot.qty * lot.entry_price * (1 + self.costs_cfg.brokerage_pct_per_side)
        return total

    def _process_pending(self, day: pd.Timestamp, symbol: str, block_id: str, prev_high: float, prev_low: float):
        pb = self.pending_buy.get(symbol)
        if pb and pb["block_id"] == block_id:
            cmp_ = self.get_cmp_1515(symbol, day)
            if cmp_ is not None and cmp_ > prev_high and not self.is_circuit_flat(symbol, day):
                ok = self._execute_buy(day, symbol, cmp_, block_id, "DEFERRED_BREAKOUT_BUY")
                if ok:
                    self.pending_buy[symbol] = None
                    self.buy_triggered_in_block.setdefault(block_id, set()).add(symbol)

        ps = self.pending_sell.get(symbol)
        if ps and ps["block_id"] == block_id:
            cmp_ = self.get_cmp_1515(symbol, day)
            if cmp_ is not None and cmp_ < prev_low and not self.is_circuit_flat(symbol, day):
                ok = self._execute_sell(day, symbol, cmp_, block_id, "DEFERRED_BREAKDOWN_SELL")
                if ok:
                    self.pending_sell[symbol] = None
                    self.sell_triggered_in_block.setdefault(block_id, set()).add(symbol)

        if pb and pb["block_id"] != block_id:
            self.pending_signals_log.append({
                "Symbol": symbol, "Type": "BUY",
                "FirstTriggered": pb["first_dt"],
                "ExpiredOn": day,
                "PrevBlock": pb["block_id"],
                "NewBlock": block_id,
                "Reason": "BLOCK_CHANGED",
            })
            self.pending_buy[symbol] = None

        if ps and ps["block_id"] != block_id:
            self.pending_signals_log.append({
                "Symbol": symbol, "Type": "SELL",
                "FirstTriggered": ps["first_dt"],
                "ExpiredOn": day,
                "PrevBlock": ps["block_id"],
                "NewBlock": block_id,
                "Reason": "BLOCK_CHANGED",
            })
            self.pending_sell[symbol] = None

    # ----------------------------------------------------------------------
    # Main backtest loop
    # ----------------------------------------------------------------------

    def run_backtest(self):
        calendar = self._build_trading_calendar()
        self.all_days_list = calendar
        blocks = self._build_blocks(calendar)

        if not blocks:
            self.logger.warn("No blocks built.")
            return

        nav = self.cash

        for i, blk in enumerate(blocks):
            block_id = blk["id"]
            prev_blk = self._prev_block_for(blocks, i)

            if prev_blk is None:
                self.logger.info(f"Skipping first block {block_id} (no previous range).")
                continue

            self.buy_triggered_in_block.setdefault(block_id, set())
            self.sell_triggered_in_block.setdefault(block_id, set())

            self.logger.info(
                f"\n🔸 Trading Block {block_id} | Prev={prev_blk['id']} "
                f"| {blk['start'].date()} → {blk['end'].date()}"
            )

            days_in_block = [d for d in calendar if blk["start"] <= d <= blk["end"]]
            if not days_in_block:
                continue

            for day in days_in_block:
                sells_today: List[Tuple[str, float]] = []
                buys_today: List[Tuple[str, float, float]] = []

                for sym in self.data_cfg.symbols:
                    if sym not in self.daily_data:
                        continue

                    prev_high, prev_low = self._get_prev_range(sym, prev_blk)
                    if prev_high is None or prev_low is None:
                        continue

                    self._process_pending(day, sym, block_id, prev_high, prev_low)

                    cmp_ = self.get_cmp_1515(sym, day)
                    if cmp_ is None:
                        continue

                    flat = self.is_circuit_flat(sym, day)

                    # SELL logic first
                    if cmp_ < prev_low and sym not in self.sell_triggered_in_block[block_id]:
                        if flat:
                            if not self.pending_sell.get(sym):
                                self.pending_sell[sym] = {
                                    "block_id": block_id,
                                    "first_dt": day,
                                    "prev_low": prev_low,
                                }
                                self.pending_signals_log.append({
                                    "Symbol": sym, "Type": "SELL",
                                    "FirstTriggered": day,
                                    "Block": block_id,
                                    "PrevLow": prev_low,
                                    "CMP1515": cmp_,
                                    "Reason": "LOWER_CIRCUIT_DEFER",
                                })
                        else:
                            sells_today.append((sym, cmp_))

                    # BUY logic
                    if (
                        cmp_ > prev_high
                        and sym not in self.buy_triggered_in_block[block_id]
                        and len(self.open_lots.get(sym, [])) < self.strat_cfg.max_lots_per_symbol
                    ):
                        if flat:
                            if not self.pending_buy.get(sym):
                                self.pending_buy[sym] = {
                                    "block_id": block_id,
                                    "first_dt": day,
                                    "prev_high": prev_high,
                                }
                                self.pending_signals_log.append({
                                    "Symbol": sym, "Type": "BUY",
                                    "FirstTriggered": day,
                                    "Block": block_id,
                                    "PrevHigh": prev_high,
                                    "CMP1515": cmp_,
                                    "Reason": "UPPER_CIRCUIT_DEFER",
                                })
                        else:
                            # For buy priority: nearer to breakout (less % above)
                            dist = (cmp_ - prev_high) / prev_high * 100.0
                            buys_today.append((sym, cmp_, dist))

                buy_count = 0
                sell_count = 0

                # Execute sells first (as per your rule)
                for sym, price in sells_today:
                    ok = self._execute_sell(day, sym, price, block_id, "BREAKDOWN_SELL")
                    if ok:
                        sell_count += 1
                        self.sell_triggered_in_block[block_id].add(sym)

                # Then buys, sorted by distance to breakout
                buys_today.sort(key=lambda x: x[2])
                for sym, price, _ in buys_today:
                    ok = self._execute_buy(day, sym, price, block_id, "BREAKOUT_BUY")
                    if ok:
                        buy_count += 1
                        self.buy_triggered_in_block[block_id].add(sym)

                mv = self._market_value_positions(day)
                nav = self.cash + mv

                total_cost = self._total_cost_positions()
                capital_not_in_cash = self.initial_capital - self.cash
                base_deployed = max(0.0, min(capital_not_in_cash, total_cost))
                self.max_base_capital_deployed = max(self.max_base_capital_deployed, base_deployed)

                notional_pnl = mv - total_cost

                self.daily_equity_series.append((day, nav))
                self.daily_invested_series.append((day, mv))

                self.daily_snapshot_log.append({
                    "Date": day,
                    "Block": block_id,
                    "Buys": buy_count,
                    "Sells": sell_count,
                    "Cash": self.cash,
                    "Invested": mv,
                    "NAV": nav,
                    "Total_Invested_Cost": total_cost,
                    "Notional_PnL": notional_pnl,
                    "Base_Capital_Deployed": base_deployed,
                })

            self.block_summary_log.append({
                "Block": block_id,
                "Start": blk["start"],
                "End": blk["end"],
                "PrevBlock": prev_blk["id"],
                "Buys": sum(
                    1
                    for t in self.transaction_log
                    if t.get("Block") == block_id and t.get("Side") == "BUY" and t.get("Status") == "EXECUTED"
                ),
                "Sells": sum(
                    1
                    for t in self.transaction_log
                    if t.get("Block") == block_id and t.get("Side") == "SELL" and t.get("Status") == "EXECUTED"
                ),
                "EndNAV": nav,
            })

        self.logger.info(
            f"\n✅ Backtest completed. Final NAV: ₹{nav:,.0f} | "
            f"Cash: ₹{self.cash:,.0f} | Net Realized PnL: ₹{self.net_realized_pnl:,.0f}"
        )

    # ----------------------------------------------------------------------
    # Stats & report
    # ----------------------------------------------------------------------

    def _build_equity_df(self) -> pd.DataFrame:
        if not self.daily_equity_series:
            return pd.DataFrame()
        df = pd.DataFrame(self.daily_equity_series, columns=["Date", "NAV"]).copy()
        df["Date"] = pd.to_datetime(df["Date"])
        df.set_index("Date", inplace=True)
        df.sort_index(inplace=True)
        return df

    def _build_invested_df(self) -> pd.DataFrame:
        if not self.daily_invested_series:
            return pd.DataFrame()
        df = pd.DataFrame(self.daily_invested_series, columns=["Date", "Invested"]).copy()
        df["Date"] = pd.to_datetime(df["Date"])
        df.set_index("Date", inplace=True)
        df.sort_index(inplace=True)
        return df

    # ----------------------------------------------------------------------
    # Helper methods for stats
    # ----------------------------------------------------------------------

    def _max_drawdown(self, nav_series: pd.Series) -> Dict[str, Any]:
        if nav_series.empty:
            return {"max_dd_pct": np.nan}

        running_max = nav_series.cummax()
        dd = nav_series / running_max - 1.0
        max_dd_pct = float(dd.min() * 100.0)

        trough_date = dd.idxmin()
        peak_date = nav_series.loc[:trough_date].idxmax()

        peak_nav = float(nav_series.loc[peak_date])
        recov = nav_series.loc[trough_date:]
        recov_date = recov[recov >= peak_nav].index.min()
        recov_date = recov_date if pd.notna(recov_date) else None

        max_dd_amt = float(peak_nav - nav_series.loc[trough_date])

        return {
            "max_dd_pct": max_dd_pct,
            "max_dd_amt": max_dd_amt,
            "peak_date": peak_date,
            "trough_date": trough_date,
            "recovery_date": recov_date,
        }

    def _calc_cagr(self, start_val: float, end_val: float, days: int) -> float:
        if start_val <= 0 or end_val <= 0 or days <= 0:
            return np.nan
        years = days / 365.0
        return (end_val / start_val) ** (1 / years) - 1

    def _calculate_sharpe_sortino(self, df_equity: pd.DataFrame, cagr: float) -> Tuple[float, float]:
        if len(df_equity) < 2:
            return np.nan, np.nan
        rets = df_equity["nav"].pct_change().fillna(0.0)
        std = rets.std()
        sharpe = np.nan
        if std > 1e-9:
            sharpe = (cagr - self.report_cfg.risk_free_rate/100.0) / (std * np.sqrt(252))
        downside = rets[rets < 0]
        sortino = np.nan
        if len(downside) > 1:
            dstd = downside.std()
            if dstd > 1e-9:
                sortino = (cagr - self.report_cfg.risk_free_rate/100.0) / (dstd * np.sqrt(252))
        return sharpe, sortino

    # ----------------------------------------------------------------------
    # Report Generation
    # ----------------------------------------------------------------------

    def generate_report(self):
        self.logger.info("\n📊 Generating enhanced report...")
        ensure_dir(self.report_cfg.output_dir)
        out_file = os.path.join(self.report_cfg.output_dir, f"{self.run_cfg.run_id}_results.xlsx")

        try:
            with pd.ExcelWriter(out_file, engine="openpyxl") as writer:
                if self.report_cfg.excel_sheets.get("summary", True):
                    self.generate_summary_sheet(writer)
                if self.report_cfg.excel_sheets.get("monthly_summary", True):
                    self.generate_monthly_summary_sheet(writer)
                if self.report_cfg.excel_sheets.get("transactions", True):
                    self.generate_transactions_sheet(writer)
                if self.report_cfg.excel_sheets.get("current_positions", True):
                    self.generate_positions_sheet(writer)
                if self.report_cfg.excel_sheets.get("sold", True):
                    self.generate_sold_sheet(writer)
                if self.report_cfg.excel_sheets.get("stock_analysis", True):
                    self.generate_stock_analysis_sheet(writer)
                if self.report_cfg.excel_sheets.get("action_log", True):
                    self.generate_action_log_sheet(writer)
                if self.report_cfg.excel_sheets.get("capital_usage", True):
                    self.generate_capital_usage_sheet(writer)
                if self.report_cfg.excel_sheets.get("block_summary", True):
                    self.generate_block_summary_sheet(writer)
                if self.report_cfg.excel_sheets.get("pending_signals", True):
                    self.generate_pending_signals_sheet(writer)
                if self.report_cfg.excel_sheets.get("equity_curve", True):
                    self.generate_equity_curve_sheet(writer)
                if self.report_cfg.excel_sheets.get("drawdown_curve", True):
                    self.generate_drawdown_curve_sheet(writer)
                if self.report_cfg.excel_sheets.get("benchmarks", False):
                    self.generate_benchmarks_sheet(writer)

            self._format_excel(out_file)
            self.logger.info(f"✓ Enhanced report saved: {out_file}")

        except Exception as e:
            self.logger.warn(f"Error generating report: {e}")
            import traceback
            traceback.print_exc()

    def generate_summary_sheet(self, writer):
        if not self.all_days_list:
            pd.DataFrame({'Message': ['No data']}).to_excel(writer, sheet_name='Summary', index=False)
            return

        try:
            start_date = self.all_days_list[0]
            end_date = self.all_days_list[-1]
            num_years = (end_date - start_date).days / 365.25
            if num_years <= 0:
                num_years = 1/365.25

            def format_date(d):
                if d is None:
                    return "N/A"
                if isinstance(d, pd.Timestamp):
                    return d.strftime("%Y-%m-%d")
                return str(d)

            df_equity = pd.DataFrame(self.daily_equity_series, columns=['date', 'nav'])
            df_equity['date'] = pd.to_datetime(df_equity['date'])
            df_equity = df_equity.set_index('date').sort_index()

            final_nav = float(df_equity['nav'].iloc[-1]) if not df_equity.empty else self.cash
            final_compounding_capital = self.initial_capital + self.net_realized_pnl
            total_pnl = final_nav - self.initial_capital
            total_return_pct = (total_pnl / self.initial_capital) * 100

            mtm_value = final_nav - self.cash
            total_cost = self._total_cost_positions()
            notional_pnl = mtm_value - total_cost
            booked_profit = self.net_realized_pnl

            strategy_cagr = self._calc_cagr(self.initial_capital, final_nav, (end_date - start_date).days)
            realized_cagr = self._calc_cagr(self.initial_capital, final_compounding_capital, (end_date - start_date).days)

            dd_info = self._max_drawdown(df_equity['nav'])
            max_dd_pct = dd_info.get('max_dd_pct', np.nan)
            max_dd_val = dd_info.get('max_dd_amt', np.nan)

            sharpe, sortino = self._calculate_sharpe_sortino(df_equity.copy(), strategy_cagr)

            tz = self.run_cfg.timezone
            start_date_ts = pd.Timestamp(start_date)
            end_date_ts = pd.Timestamp(end_date)
            if getattr(start_date_ts, "tz", None) is None:
                start_date_ts = start_date_ts.tz_localize(tz)
            if getattr(end_date_ts, "tz", None) is None:
                end_date_ts = end_date_ts.tz_localize(tz)

            nav_cash_flows = [(start_date_ts, -float(self.initial_capital)), (end_date_ts, float(final_nav))]
            nav_xirr = xirr_solver(nav_cash_flows)

            realized_cash_flows = [(start_date_ts, -float(self.initial_capital)), (end_date_ts, float(final_compounding_capital))]
            realized_xirr = xirr_solver(realized_cash_flows)

            deployed_xirr = None
            if self.deployed_capital_cash_flows:
                deployed_flows_final = list(self.deployed_capital_cash_flows)
                last_day_ts = self.all_days_list[-1]
                for sym, lots in self.open_lots.items():
                    price = self.get_cmp_1515(sym, last_day_ts)
                    if price and not pd.isna(price):
                        for lot in lots:
                            deployed_flows_final.append((last_day_ts, price * lot.qty))
                    else:
                        for lot in lots:
                            deployed_flows_final.append((last_day_ts, lot.qty * lot.entry_price))
                deployed_xirr = xirr_solver(deployed_flows_final)

            total_trades = len(self.closed_lots)
            winning_trades = len([t for t in self.closed_lots if t.pnl > 0])
            losing_trades = len([t for t in self.closed_lots if t.pnl <= 0])
            win_rate = (winning_trades / total_trades * 100) if total_trades > 0 else 0

            wins = [t for t in self.closed_lots if t.pnl > 0]
            losses = [t for t in self.closed_lots if t.pnl <= 0]

            total_profit = sum(t.pnl for t in wins) if wins else 0.0
            total_loss = abs(sum(t.pnl for t in losses)) if losses else 0.0
            profit_factor = (total_profit / total_loss) if total_loss > 0 else (math.inf if total_profit > 0 else 0.0)

            avg_win = (total_profit / len(wins)) if wins else 0.0
            avg_loss = (-total_loss / len(losses)) if losses else 0.0

            holding_days = [t.holding_days for t in self.closed_lots if t.holding_days is not None]
            avg_holding_days = sum(holding_days) / len(holding_days) if holding_days else 0.0
            longest_holding = max(holding_days) if holding_days else 0
            shortest_holding = min(holding_days) if holding_days else 0

            universe_name = os.path.basename(os.path.normpath(self.data_cfg.root_dir)) if self.data_cfg.root_dir else ""

            summary_data = {
                'Metric': [
                    "--- Strategy Performance ---", "Run ID", "Strategy", "Block Mode", "Start Date", "End Date", "Duration (Years)",
                    "Starting Capital", "Final Compounding Capital", "Final Equity (NAV)", "Max Base Capital Deployed (₹)",
                    "Booked Profit", "Notional P&L (Open)", "Total P&L", "Total Return %",
                    "CAGR (NAV / Total) %", "CAGR (Realized / Compounded) %",
                    "XIRR (NAV / Total) %", "XIRR (Realized / Compounded) %",
                    "XIRR (Deployed Capital) %",
                    "", "--- Risk & NAV Analysis ---", "Max Drawdown %", "Max Drawdown (₹)",
                    "Max Drawdown Peak Date", "Max Drawdown Trough Date", "Sharpe Ratio", "Sortino Ratio",
                    "", "--- Trade Analysis ---", "Total Trades", "Winning Trades", "Losing Trades", "Win Rate %",
                    "Profit Factor", "Total Profit (₹)", "Total Loss (₹)", "Average Win (₹)", "Average Loss (₹)",
                    "Average Holding Days (Calendar)", "Longest Holding Days", "Shortest Holding Days",
                    "", "--- Strategy Parameters ---", "Stock Universe", "Entry/Exit Time", "Multiplier",
                    "Circuit Flat Threshold %", "Max Lots Per Symbol", "Compounding",
                    "Price Sanity Max Gap %", "Price Sanity Min Price",
                    "", "--- Costs ---", "Brokerage % (Per Side)",
                ],
                'Value': [
                    "", self.run_cfg.run_id, "Rolling 15-Day HL Breakout", self.strat_cfg.block_mode,
                    format_date(start_date), format_date(end_date), f"{num_years:.2f}",
                    f"₹{self.initial_capital:,.0f}", f"₹{final_compounding_capital:,.0f}", f"₹{final_nav:,.0f}",
                    f"₹{self.max_base_capital_deployed:,.0f}",
                    f"₹{booked_profit:,.0f}", f"₹{notional_pnl:,.0f}", f"₹{total_pnl:,.0f}", f"{total_return_pct:.2f}%",
                    f"{strategy_cagr * 100:.2f}%" if not np.isnan(strategy_cagr) else "N/A",
                    f"{realized_cagr * 100:.2f}%" if not np.isnan(realized_cagr) else "N/A",
                    f"{nav_xirr * 100:.2f}%" if not np.isnan(nav_xirr) else "N/A",
                    f"{realized_xirr * 100:.2f}%" if not np.isnan(realized_xirr) else "N/A",
                    f"{deployed_xirr * 100:.2f}%" if deployed_xirr is not None and not np.isnan(deployed_xirr) else "N/A",
                    "", "", f"{max_dd_pct:.2f}%" if not np.isnan(max_dd_pct) else "N/A", f"₹{max_dd_val:,.0f}",
                    format_date(dd_info.get("peak_date")), format_date(dd_info.get("trough_date")),
                    f"{sharpe:.2f}" if not np.isnan(sharpe) else "N/A", f"{sortino:.2f}" if not np.isnan(sortino) else "N/A",
                    "", "", total_trades, winning_trades, losing_trades, f"{win_rate:.2f}%",
                    f"{profit_factor:.2f}" if profit_factor != math.inf else "Inf",
                    f"₹{total_profit:,.0f}", f"₹{total_loss:,.0f}",
                    f"₹{avg_win:,.0f}", f"₹{avg_loss:,.0f}",
                    f"{avg_holding_days:.1f}", longest_holding, shortest_holding,
                    "", "", universe_name, self.run_cfg.entry_time, self.run_cfg.multiplier,
                    self.strat_cfg.circuit_flat_threshold_pct, self.strat_cfg.max_lots_per_symbol, self.run_cfg.compounding,
                    f"{self.strat_cfg.price_sanity_max_gap_pct:.1f}%", f"{self.strat_cfg.price_sanity_min_price:.2f}",
                    "", "", f"{self.costs_cfg.brokerage_pct_per_side:.2f}%",
                ]
            }

            for bench_sym, bench_df in self.benchmark_data.items():
                if bench_df.empty:
                    continue

                bench_filtered = bench_df[(bench_df.index.date >= start_date.date()) &
                                         (bench_df.index.date <= end_date.date())]

                if bench_filtered.empty:
                    continue

                bench_start_price = float(bench_filtered['close'].iloc[0])
                bench_end_price = float(bench_filtered['close'].iloc[-1])
                bench_final_val = self.initial_capital * (bench_end_price / bench_start_price)
                bench_return = (bench_final_val / self.initial_capital - 1) * 100
                bench_cagr = self._calc_cagr(self.initial_capital, bench_final_val, (end_date - start_date).days)

                bench_series = bench_filtered['close'] / bench_filtered['close'].iloc[0] * self.initial_capital
                bench_dd_info = self._max_drawdown(bench_series)

                summary_data['Metric'].extend([
                    "", f"--- Benchmark ({bench_sym}) ---", "Final Value (₹)", "Total Return %", "CAGR %",
                    "Max Drawdown %", "Max Drawdown (₹)", "Max Drawdown Peak Date", "Max Drawdown Trough Date",
                ])
                summary_data['Value'].extend([
                    "", "", f"₹{bench_final_val:,.0f}", f"{bench_return:.2f}%",
                    f"{bench_cagr * 100:.2f}%" if not np.isnan(bench_cagr) else "N/A",
                    f"{bench_dd_info.get('max_dd_pct', np.nan):.2f}%",
                    f"₹{bench_dd_info.get('max_dd_amt', 0):,.0f}",
                    format_date(bench_dd_info.get('peak_date')),
                    format_date(bench_dd_info.get('trough_date')),
                ])

            pd.DataFrame(summary_data).to_excel(writer, sheet_name='Summary', index=False)

        except Exception as e:
            self.logger.warn(f"Error generating summary sheet: {e}")
            import traceback
            traceback.print_exc()
            pd.DataFrame({"Error": [f"Failed to generate summary: {e}"]}).to_excel(writer, sheet_name='Summary', index=False)

    def generate_monthly_summary_sheet(self, writer):
        if not self.daily_snapshot_log:
            pd.DataFrame({'Message': ['No daily snapshot data']}).to_excel(writer, sheet_name='Monthly Summary', index=False)
            return

        try:
            df_daily = pd.DataFrame(self.daily_snapshot_log)
            df_daily["Date"] = pd.to_datetime(df_daily["Date"])
            df_daily["Month"] = to_month_period(df_daily["Date"])

            df_daily['Invested_Amount'] = df_daily['Invested']
            monthly_max_invested = df_daily.groupby('Month')['Invested_Amount'].max().rename("Max_Invested_Amount")
            monthly_max_pocket = df_daily.groupby('Month')['Base_Capital_Deployed'].max().rename("Max_Amount_from_Pocket")

            df_txn = pd.DataFrame(self.transaction_log)
            if not df_txn.empty and "Date" in df_txn.columns:
                df_txn["Date"] = pd.to_datetime(df_txn["Date"])
                df_txn["Month"] = to_month_period(df_txn["Date"])
                df_sells = df_txn[(df_txn["Side"] == "SELL") & (df_txn["Status"] == "EXECUTED")]
                monthly_booked = df_sells.groupby("Month")["PnL"].sum().rename("Profit_Loss_Booked")
            else:
                monthly_booked = pd.Series(dtype=float, name="Profit_Loss_Booked")

            last_rows = df_daily.sort_values("Date").groupby("Month").tail(1).set_index("Month")
            eom_notional = last_rows["Notional_PnL"].rename("Notional_PnL_EOM")
            eom_invested = last_rows["Invested"].rename("Invested_Amount_EOM")

            df_monthly = pd.concat(
                [monthly_max_invested, monthly_max_pocket, monthly_booked, eom_notional, eom_invested],
                axis=1
            ).fillna(0.0)

            df_monthly['%_Profit_on_Max_Invested_Monthly'] = (
                df_monthly['Profit_Loss_Booked'] / df_monthly['Max_Invested_Amount'].replace(0, np.nan)
            ) * 100.0

            df_monthly['%_Notional_EOM'] = (
                df_monthly['Notional_PnL_EOM'] / df_monthly['Invested_Amount_EOM'].replace(0, np.nan)
            ) * 100.0

            df_monthly['Cumulative_Booked_Profit'] = df_monthly['Profit_Loss_Booked'].cumsum()
            df_monthly['Cumulative_Max_Invested'] = df_monthly['Max_Invested_Amount'].cummax()
            df_monthly['Cumulative_Max_Pocket'] = df_monthly['Max_Amount_from_Pocket'].cummax()

            df_monthly['Overall_Profit%_on_Max_Invested'] = (
                df_monthly['Cumulative_Booked_Profit'] / df_monthly['Cumulative_Max_Invested'].replace(0, np.nan)
            ) * 100.0

            df_monthly['Overall_Profit%_on_Max_Pocket'] = (
                df_monthly['Cumulative_Booked_Profit'] / df_monthly['Cumulative_Max_Pocket'].replace(0, np.nan)
            ) * 100.0

            df_monthly['Approx_Annualised_Gains_%'] = df_monthly['Overall_Profit%_on_Max_Pocket'] * 12.0 / np.arange(1, len(df_monthly) + 1)

            df_monthly = df_monthly.replace([np.inf, -np.inf], 0.0)

            df_monthly.index = df_monthly.index.strftime('%b-%Y')
            df_monthly = df_monthly.reset_index().rename(columns={'index': 'Month'})

            final_cols = [
                'Month',
                'Max_Invested_Amount',
                'Max_Amount_from_Pocket',
                'Profit_Loss_Booked',
                'Notional_PnL_EOM',
                'Invested_Amount_EOM',
                '%_Profit_on_Max_Invested_Monthly',
                '%_Notional_EOM',
                'Overall_Profit%_on_Max_Invested',
                'Overall_Profit%_on_Max_Pocket',
                'Approx_Annualised_Gains_%'
            ]

            df_monthly = df_monthly[final_cols]
            df_monthly.to_excel(writer, sheet_name='Monthly Summary', index=False)

        except Exception as e:
            self.logger.warn(f"Error generating monthly summary: {e}")
            import traceback
            traceback.print_exc()

    def generate_transactions_sheet(self, writer):
        df = pd.DataFrame(self.transaction_log) if self.transaction_log else pd.DataFrame({"Message": ["No transactions"]})
        if "Date" in df.columns:
            df["Date"] = pd.to_datetime(df["Date"]).dt.tz_localize(None)
        if "EntryDate" in df.columns:
            df["EntryDate"] = pd.to_datetime(df["EntryDate"]).dt.tz_localize(None)
        df.replace([np.inf, -np.inf], np.nan, inplace=True)
        df.to_excel(writer, sheet_name="Transactions", index=False, float_format="%.2f")

    def generate_positions_sheet(self, writer):
        rows = []
        last_day = self.all_days_list[-1] if self.all_days_list else None
        for sym, lots in self.open_lots.items():
            if not lots:
                continue
            for lot in lots:
                price = self.get_cmp_1515(sym, last_day) if last_day is not None else lot.entry_price
                if price is None or pd.isna(price):
                    price = lot.entry_price
                mv = lot.qty * price
                cost = lot.qty * lot.entry_price * (1 + self.costs_cfg.brokerage_pct_per_side)
                unrealized_pnl = mv - cost
                unrealized_pct = (unrealized_pnl / cost * 100) if cost > 0 else 0.0

                rows.append({
                    "Symbol": sym,
                    "Qty": lot.qty,
                    "EntryPrice": lot.entry_price,
                    "EntryDate": lot.entry_dt,
                    "Block": lot.block_id,
                    "CurrentPrice": price,
                    "MarketValue": mv,
                    "TotalCost": cost,
                    "UnrealizedPnL": unrealized_pnl,
                    "UnrealizedPnL%": unrealized_pct,
                    "HoldingDays": (last_day.date() - lot.entry_dt.date()).days if last_day is not None else 0
                })

        df = pd.DataFrame(rows) if rows else pd.DataFrame({"Message": ["No open positions"]})
        if "EntryDate" in df.columns:
            df["EntryDate"] = pd.to_datetime(df["EntryDate"]).dt.tz_localize(None)
        df.replace([np.inf, -np.inf], np.nan, inplace=True)
        df.to_excel(writer, sheet_name="Current Positions", index=False, float_format="%.2f")

    def generate_sold_sheet(self, writer):
        rows = []
        for lot in self.closed_lots:
            rows.append({
                "Symbol": lot.symbol,
                "Qty": lot.qty,
                "EntryPrice": lot.entry_price,
                "EntryDate": lot.entry_dt,
                "ExitPrice": lot.exit_price,
                "ExitDate": lot.exit_dt,
                "HoldingDays": lot.holding_days,
                "PnL": lot.pnl,
                "PnL%": lot.pnl_pct,
                "Block": lot.block_id
            })
        df = pd.DataFrame(rows) if rows else pd.DataFrame({"Message": ["No sold lots"]})
        for c in ["EntryDate", "ExitDate"]:
            if c in df.columns:
                df[c] = pd.to_datetime(df[c]).dt.tz_localize(None)
        df.replace([np.inf, -np.inf], np.nan, inplace=True)
        df.to_excel(writer, sheet_name="Sold Lots", index=False, float_format="%.2f")

    def generate_stock_analysis_sheet(self, writer):
        rows = []
        all_symbols = set(self.daily_data.keys())
        for sym in all_symbols:
            sold_lots = [l for l in self.closed_lots if l.symbol == sym]
            open_lots = self.open_lots.get(sym, [])
            total_qty_open = sum(l.qty for l in open_lots)
            total_qty_sold = sum(l.qty for l in sold_lots)
            total_qty = total_qty_open + total_qty_sold

            if total_qty == 0:
                continue

            bought_value = sum(l.qty * l.entry_price for l in sold_lots + open_lots)
            sold_value = sum(l.qty * (l.exit_price or 0.0) for l in sold_lots)
            booked_pnl = sum(l.pnl for l in sold_lots)
            avg_sell_price = (sold_value / total_qty_sold) if total_qty_sold > 0 else 0.0
            avg_buy_price = (bought_value / total_qty) if total_qty > 0 else 0.0

            last_day = self.all_days_list[-1] if self.all_days_list else None
            curr_price = self.get_cmp_1515(sym, last_day) if last_day is not None else None
            if curr_price is None or pd.isna(curr_price):
                curr_price = avg_buy_price if avg_buy_price > 0 else None

            mtm_value = total_qty_open * (curr_price or 0.0)
            open_cost = sum(l.qty * l.entry_price for l in open_lots)
            notional_pnl = mtm_value - open_cost

            total_pnl = booked_pnl + notional_pnl
            total_pnl_pct = (total_pnl / bought_value * 100) if bought_value > 0 else 0.0

            rows.append({
                "Symbol": sym,
                "Lots_Bought": len(sold_lots) + len(open_lots),
                "Lots_Sold": len(sold_lots),
                "Qty_Total": total_qty,
                "Qty_Open": total_qty_open,
                "Avg_Buy_Price": avg_buy_price,
                "Avg_Sell_Price": avg_sell_price,
                "Booked_PnL": booked_pnl,
                "Notional_PnL_Open": notional_pnl,
                "Total_PnL": total_pnl,
                "Total_PnL%": total_pnl_pct,
                "CurrentPrice": curr_price
            })

        df = pd.DataFrame(rows) if rows else pd.DataFrame({"Message": ["No stock data"]})
        df.replace([np.inf, -np.inf], np.nan, inplace=True)
        if "Total_PnL%" in df.columns:
            df.sort_values("Total_PnL%", ascending=False, inplace=True)
        df.to_excel(writer, sheet_name="Stock Analysis", index=False, float_format="%.2f")

    def generate_action_log_sheet(self, writer):
        df = pd.DataFrame(self.daily_snapshot_log) if self.daily_snapshot_log else pd.DataFrame({"Message": ["No daily logs"]})
        if "Date" in df.columns:
            df["Date"] = pd.to_datetime(df["Date"]).dt.tz_localize(None)
        df.replace([np.inf, -np.inf], np.nan, inplace=True)
        df.to_excel(writer, sheet_name="Action Log", index=False, float_format="%.2f")

    def generate_capital_usage_sheet(self, writer):
        if not self.daily_snapshot_log:
            pd.DataFrame({"Message": ["No capital usage data"]}).to_excel(writer, sheet_name="Capital Usage", index=False)
            return

        df = pd.DataFrame(self.daily_snapshot_log)
        df["Date"] = pd.to_datetime(df["Date"]).dt.tz_localize(None)
        df["Pocket_Used"] = df["Base_Capital_Deployed"]
        df["Total_In_Cash"] = df["Cash"]
        df["Total_Invested"] = df["Total_Invested_Cost"]
        df["Total_Equity_NAV"] = df["NAV"]
        df = df[["Date", "Block", "Pocket_Used", "Total_Invested", "Notional_PnL", "Total_In_Cash", "Total_Equity_NAV"]]
        df.replace([np.inf, -np.inf], np.nan, inplace=True)
        df.to_excel(writer, sheet_name="Capital Usage", index=False, float_format="%.2f")

    def generate_block_summary_sheet(self, writer):
        df = pd.DataFrame(self.block_summary_log) if self.block_summary_log else pd.DataFrame({"Message": ["No blocks"]})
        if "Start" in df.columns:
            df["Start"] = pd.to_datetime(df["Start"]).dt.tz_localize(None)
        if "End" in df.columns:
            df["End"] = pd.to_datetime(df["End"]).dt.tz_localize(None)
        df.replace([np.inf, -np.inf], np.nan, inplace=True)
        df.to_excel(writer, sheet_name="Block Summary", index=False, float_format="%.2f")

    def generate_pending_signals_sheet(self, writer):
        df = pd.DataFrame(self.pending_signals_log) if self.pending_signals_log else pd.DataFrame({"Message": ["No pending signals"]})
        for c in ["FirstTriggered", "ExpiredOn", "BlockChangedOn"]:
            if c in df.columns:
                df[c] = pd.to_datetime(df[c]).dt.tz_localize(None)
        df.replace([np.inf, -np.inf], np.nan, inplace=True)
        df.to_excel(writer, sheet_name="Pending Signals", index=False, float_format="%.2f")

    def generate_equity_curve_sheet(self, writer):
        if not self.daily_equity_series:
            pd.DataFrame({"Message": ["No equity series"]}).to_excel(writer, sheet_name="Equity Curve", index=False)
            return

        df_equity = pd.DataFrame(self.daily_equity_series, columns=["Date", "NAV"])
        df_equity["Date"] = pd.to_datetime(df_equity["Date"]).dt.tz_localize(None)
        df_equity["Returns%"] = df_equity["NAV"].pct_change().fillna(0.0) * 100.0

        df_equity.to_excel(writer, sheet_name="Equity Curve", index=False, float_format="%.2f")

    def generate_drawdown_curve_sheet(self, writer):
        if not self.daily_equity_series:
            pd.DataFrame({"Message": ["No equity series"]}).to_excel(writer, sheet_name="Drawdown Curve", index=False)
            return

        df_equity = pd.DataFrame(self.daily_equity_series, columns=["Date", "NAV"])
        df_equity["Date"] = pd.to_datetime(df_equity["Date"]).dt.tz_localize(None)
        df_equity = df_equity.set_index("Date").sort_index()

        running_max = df_equity["NAV"].cummax()
        dd = df_equity["NAV"] / running_max - 1.0

        df_dd = pd.DataFrame({
            "Date": df_equity.index,
            "NAV": df_equity["NAV"].values,
            "RunningMax": running_max.values,
            "Drawdown%": dd.values * 100.0
        })
        df_dd.replace([np.inf, -np.inf], np.nan, inplace=True)
        df_dd.to_excel(writer, sheet_name="Drawdown Curve", index=False, float_format="%.2f")

    def generate_benchmarks_sheet(self, writer):
        if not self.benchmark_data or not self.daily_equity_series:
            pd.DataFrame({"Message": ["No benchmarks or equity series"]}).to_excel(
                writer, sheet_name="Benchmarks", index=False
            )
            return

        start_date = self.all_days_list[0]
        end_date = self.all_days_list[-1]

        df_strategy = pd.DataFrame(self.daily_equity_series, columns=["Date", "Strategy_NAV"])
        df_strategy["Date"] = pd.to_datetime(df_strategy["Date"]).dt.tz_localize(None)
        df_strategy = df_strategy.drop_duplicates("Date").set_index("Date").sort_index()

        out = df_strategy.copy()

        for b, bdf in self.benchmark_data.items():
            try:
                if bdf is None or bdf.empty:
                    continue

                bf = bdf[(bdf.index.date >= start_date.date()) & (bdf.index.date <= end_date.date())]
                if bf.empty:
                    continue

                bench_series = bf["close"].copy()
                bench_series.index = pd.to_datetime(bench_series.index).tz_localize(None)
                bench_series = bench_series[~bench_series.index.duplicated(keep="last")].sort_index()

                norm = bench_series / bench_series.iloc[0] * self.initial_capital
                norm_aligned = norm.reindex(out.index, method="ffill")
                norm_aligned = norm_aligned.bfill()

                out[b] = norm_aligned.values

            except Exception as e:
                self.logger.warn(f"Benchmark align failed for {b}: {e}")
                continue

        out = out.reset_index()
        out.to_excel(writer, sheet_name="Benchmarks", index=False, float_format="%.2f")

    def _format_excel(self, out_file: str):
        wb = load_workbook(out_file)

        header_fill = PatternFill("solid", fgColor="1F4E78")
        header_font = Font(color="FFFFFF", bold=True)
        thin = Side(border_style="thin", color="CCCCCC")
        border = Border(left=thin, right=thin, top=thin, bottom=thin)

        for ws in wb.worksheets:
            max_row = ws.max_row
            max_col = ws.max_column

            for c in range(1, max_col + 1):
                cell = ws.cell(1, c)
                cell.fill = header_fill
                cell.font = header_font
                cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
                cell.border = border

            for r in range(2, max_row + 1):
                for c in range(1, max_col + 1):
                    cell = ws.cell(r, c)
                    cell.font = Font(name="Calibri", size=10)
                    cell.alignment = Alignment(vertical="center")
                    cell.border = border

            for col in range(1, max_col + 1):
                letter = get_column_letter(col)
                best = 8
                for r in range(1, min(max_row, 200) + 1):
                    v = ws.cell(r, col).value
                    if v is None:
                        continue
                    best = max(best, len(str(v)) + 2)
                ws.column_dimensions[letter].width = min(best, 45)

        wb.save(out_file)

    # End of class


# ============================================================================
# Config builder
# ============================================================================

def build_configs(cfg: dict) -> Tuple[RunConfig, DataConfig, StrategyConfig, CostsConfig, ReportConfig, LoggingConfig]:
    run = cfg.get("run", {})
    data = cfg.get("data", {})
    strat = cfg.get("strategy", {})
    costs = cfg.get("costs", {})
    report = cfg.get("report", {})
    logging_cfg = cfg.get("logging", {})

    rc_run = RunConfig(
        run_id=run.get("run_id", "Rolling15_HL"),
        timezone=run.get("timezone", "Asia/Kolkata"),
        capital_base=float(run.get("capital_base", 1_000_000.0)),
        multiplier=int(run.get("multiplier", 20)),
        compounding=bool(run.get("compounding", True)),
        entry_time=run.get("entry_time", "15:15"),
        exit_time=run.get("exit_time", "15:15"),
        start_date=run.get("start_date"),
        end_date=run.get("end_date"),
    )

    data_cfg = DataConfig(
        root_dir=data["root_dir"],
        symbols=data.get("symbols", []),
        path_pattern_daily=data.get("path_pattern_daily", "{root}\\{symbol}\\{symbol}_D.parquet"),
        path_pattern_min5=data.get("path_pattern_min5", "{root}\\{symbol}\\{symbol}_5.parquet"),
        benchmarks=data.get("benchmarks", []),
        benchmark_path_pattern_daily=data.get("benchmark_path_pattern_daily", ""),
        use_cache=bool(data.get("use_cache", True)),
        cache_dir=data.get("cache_dir"),
        parallel_load=bool(data.get("parallel_load", True)),
    )

    sc = StrategyConfig(
        max_lots_per_symbol=int(strat.get("max_lots_per_symbol", 999999)),
        circuit_flat_threshold_pct=float(strat.get("circuit_flat_threshold_pct", 0.05)),
        price_sanity_max_gap_pct=float(strat.get("price_sanity_max_gap_pct", 40.0)),
        price_sanity_min_price=float(strat.get("price_sanity_min_price", 0.01)),
        block_mode=strat.get("block_mode", "biweekly"),
    )

    cc = CostsConfig(
        brokerage_pct_per_side=float(costs.get("brokerage_pct_per_side", 0.0))
    )

    rc_report = ReportConfig(
        output_dir=report.get("output_dir", "./Reports"),
        make_charts=bool(report.get("make_charts", True)),
        risk_free_rate=float(report.get("risk_free_rate", 0.0)),
        excel_sheets=dict(report.get("excel_sheets", {})),
    )

    lc = LoggingConfig(
        level=logging_cfg.get("level", "INFO"),
        seed=logging_cfg.get("seed"),
    )

    return rc_run, data_cfg, sc, cc, rc_report, lc


# ============================================================================
# Main
# ============================================================================

def main():
    if len(sys.argv) < 2:
        print("Usage: Stprtp.py <config.yaml>")
        sys.exit(1)

    cfg_path = sys.argv[1]
    cfg = read_yaml(cfg_path)

    run_cfg, data_cfg, strat_cfg, costs_cfg, report_cfg, log_cfg = build_configs(cfg)

    bt = Rolling15HLBacktester(run_cfg, data_cfg, strat_cfg, costs_cfg, report_cfg, log_cfg)
    bt.load_data()
    bt.run_backtest()
    bt.generate_report()


if __name__ == "__main__":
    main()