"""
NSE Short-Term Swing & Pairs Paper-Trading Bot (Post-Market Daily)
Books:
1. SWING_RSI2   : Daily 2-period Wilder RSI pullbacks above SMA_200 (1x cash delivery sim)
2. PAIRS_ZSCORE : Rolling 60-day OLS sector pairs mean reversion (hedged F&O margin sim)

Paper trading only — zero live order placement.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import json
import math
import os
import tempfile
import threading
import time
from typing import Any, Dict, List, Optional, Tuple
import urllib.request

import numpy as np
import pandas as pd
import yfinance as yf

IST = timezone(timedelta(hours=5, minutes=30))

CONFIG: Dict[str, Any] = {
    "NSE_HOLIDAYS": {"2026-12-25", "2027-01-26"},
    "STATE_FILE": "swing_state.json",
    "LEDGER_CSV": "swing_ledger.csv",
    "SPLIT_JUMP_GUARD": 0.25,

    # --- Book A: SWING_RSI2 (₹1,00,000 cash delivery book) ---
    "RSI2_CAPITAL": 100_000.0,
    "RSI2_MAX_SLOTS": 4,
    "RSI2_PER_SLOT_PCT": 0.25,
    "RSI2_PERIOD": 2,
    "RSI2_ENTRY_MAX": 10.0,
    "RSI2_MIN_CLOSE_ABOVE_LOW": 1.015,
    "RSI2_MIN_ADTV_CR": 10.0,
    "RSI2_ATR_STOP_MULT": 3.0,
    "RSI2_MAX_HOLD_DAYS": 8,
    "RSI2_RT_COST_PCT": 0.0032,

    # --- Book B: PAIRS_ZSCORE (₹3,00,000 hedged F&O margin book) ---
    "PAIRS_CAPITAL": 300_000.0,
    "PAIRS_MAX_OPEN": 3,
    "PAIRS_LEG_NOTIONAL": 100_000.0,
    "PAIRS_LOOKBACK": 60,
    "PAIRS_MIN_CORR": 0.72,
    "PAIRS_ENTRY_Z": 2.0,
    "PAIRS_EXIT_Z": 0.25,
    "PAIRS_STOP_Z": 3.2,
    "PAIRS_MAX_HOLD_DAYS": 12,
    "PAIRS_RT_COST_PCT": 0.0020,
}

SECTOR_PAIRS: List[Tuple[str, str, str]] = [
    ("HDFCBANK", "ICICIBANK", "BANKING"),
    ("AXISBANK", "KOTAKBANK", "BANKING"),
    ("SBIN", "BANKBARODA", "PSU_BANK"),
    ("BAJFINANCE", "BAJAJFINSV", "NBFC"),
    ("TCS", "INFY", "IT"),
    ("HCLTECH", "TECHM", "IT"),
    ("HINDALCO", "VEDL", "METALS"),
    ("TATASTEEL", "JSWSTEEL", "METALS"),
    ("NTPC", "POWERGRID", "POWER"),
    ("M&M", "MARUTI", "AUTO"),
    ("SUNPHARMA", "CIPLA", "PHARMA"),
    ("ULTRACEMCO", "GRASIM", "CEMENT"),
]

RSI2_UNIVERSE: List[str] = sorted(
    list(
        {s for p in SECTOR_PAIRS for s in p[:2]}
        | {
            "RELIANCE", "BHARTIARTL", "LT", "ITC", "HINDUNILVR", "ASIANPAINT",
            "TITAN", "ADANIENT", "ADANIPORTS", "ONGC", "COALINDIA", "BEL",
            "HAL", "TRENT", "INDIGO", "DLF", "BAJAJ-AUTO", "EICHERMOT",
            "HEROMOTOCO", "DRREDDY", "DIVISLAB", "APOLLOHOSP", "NESTLEIND",
            "BRITANNIA", "TATACONSUM", "BPCL", "SHRIRAMFIN", "CHOLAFIN",
            "INDUSINDBK", "FEDERALBNK", "POLYCAB", "PERSISTENT", "DIXON",
            "VOLTAS", "BHEL", "ASHOKLEY", "INDHOTEL",
        }
    )
)

LEDGER_FIELDS = [
    "date", "book", "symbol", "side", "entry_date", "entry_px",
    "exit_px", "days_held", "gross_pnl", "cost", "net_pnl", "reason",
]


def now_ist() -> datetime:
    return datetime.now(IST)


def log(msg: str) -> None:
    print(f"[{now_ist().strftime('%H:%M:%S IST')}] {msg}", flush=True)


def init_yf_cache() -> None:
    cache_dir = os.path.join(tempfile.gettempdir(), f"yf_swing_cache_{os.getpid()}")
    os.makedirs(cache_dir, exist_ok=True)
    if hasattr(yf, "set_tz_cache_location"):
        yf.set_tz_cache_location(cache_dir)


def send_discord(webhook_url: str, title: str, fields: List[Dict[str, Any]], color: int = 0x3498DB) -> None:
    url = webhook_url.strip()
    if not url:
        return
    payload = {"embeds": [{"title": title, "color": color, "fields": fields}]}
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json", "User-Agent": "SwingPairsBot/1.0"},
        method="POST",
    )

    def _post() -> None:
        try:
            with urllib.request.urlopen(req, timeout=8) as resp:
                resp.read()
        except Exception as exc:
            log(f"Discord warning: {exc}")

    threading.Thread(target=_post, daemon=True).start()


def default_state() -> Dict[str, Any]:
    return {
        "last_run_date": "",
        "rsi2": {
            "cash": CONFIG["RSI2_CAPITAL"],
            "positions": {},       # sym -> dict
            "pending_entries": [],
            "pending_exits": {},
            "realized_pnl": 0.0,
            "trades": 0,
            "wins": 0,
        },
        "pairs": {
            "cash": CONFIG["PAIRS_CAPITAL"],
            "positions": {},       # pair_key -> dict
            "pending_entries": [],
            "pending_exits": {},
            "realized_pnl": 0.0,
            "trades": 0,
            "wins": 0,
        },
    }


def load_state(path: str) -> Dict[str, Any]:
    base = default_state()
    if not os.path.exists(path):
        return base
    try:
        with open(path, "r", encoding="utf-8") as fh:
            loaded = json.load(fh)
        base["last_run_date"] = str(loaded.get("last_run_date", ""))
        for k in ("rsi2", "pairs"):
            if isinstance(loaded.get(k), dict):
                base[k].update(loaded[k])
        return base
    except Exception as exc:
        log(f"State load warning ({exc}); using fresh state.")
        return base


def save_state(path: str, state: Dict[str, Any]) -> None:
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(state, fh, indent=2)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def append_ledger(path: str, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    exists = os.path.exists(path) and os.path.getsize(path) > 0
    with open(path, "a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=LEDGER_FIELDS)
        if not exists:
            writer.writeheader()
        writer.writerows(rows)
        fh.flush()
        os.fsync(fh.fileno())


def fetch_daily_data(symbols: List[str]) -> Dict[str, pd.DataFrame]:
    tickers = [f"{s}.NS" for s in symbols]
    raw = yf.download(
        tickers=tickers,
        period="15mo",
        interval="1d",
        group_by="ticker",
        auto_adjust=True,
        progress=False,
        threads=False,
    )
    out: Dict[str, pd.DataFrame] = {}
    if raw is None or raw.empty:
        return out
    top_cols = set(raw.columns.get_level_values(0)) if isinstance(raw.columns, pd.MultiIndex) else set()
    for sym in symbols:
        tkr = f"{sym}.NS"
        sub = raw[tkr] if tkr in top_cols else (raw if not top_cols else None)
        if sub is None:
            continue
        df = sub.dropna(subset=["Open", "High", "Low", "Close", "Volume"]).copy()
        if len(df) < 210:
            continue
        df.index = pd.to_datetime(df.index).tz_localize(None)
        df = df[~df.index.duplicated(keep="last")].sort_index()
        df["glitch"] = df["Close"].pct_change().abs() > CONFIG["SPLIT_JUMP_GUARD"]
        df["sma200"] = df["Close"].rolling(200).mean()
        df["ema5"] = df["Close"].ewm(span=5, adjust=False).mean()
        df["adtv_cr"] = (df["Close"] * df["Volume"]).rolling(20).mean() / 1e7

        delta = df["Close"].diff()
        p = int(CONFIG["RSI2_PERIOD"])
        avg_gain = delta.clip(lower=0.0).ewm(alpha=1.0 / p, min_periods=p, adjust=False).mean()
        avg_loss = (-delta).clip(lower=0.0).ewm(alpha=1.0 / p, min_periods=p, adjust=False).mean()
        rs = avg_gain / avg_loss.replace(0.0, np.nan)
        df["rsi2"] = (100.0 - (100.0 / (1.0 + rs))).fillna(100.0)

        prev_c = df["Close"].shift(1)
        tr = pd.concat(
            [df["High"] - df["Low"], (df["High"] - prev_c).abs(), (df["Low"] - prev_c).abs()],
            axis=1,
        ).max(axis=1)
        df["atr14"] = tr.rolling(14).mean()
        out[sym] = df
    return out


def compute_pair_snapshot(df_a: pd.DataFrame, df_b: pd.DataFrame) -> Optional[Dict[str, float]]:
    lb = int(CONFIG["PAIRS_LOOKBACK"])
    j = df_a[["Open", "Close", "glitch"]].rename(columns={"Open": "oa", "Close": "ca", "glitch": "ga"}).join(
        df_b[["Open", "Close", "glitch"]].rename(columns={"Open": "ob", "Close": "cb", "glitch": "gb"}),
        how="inner",
    )
    if len(j) < lb + 5:
        return None
    r = j.iloc[-1]
    if r["ga"] or r["gb"]:
        return None
    log_a = np.log(j["ca"])
    log_b = np.log(j["cb"])
    corr = float(j["ca"].pct_change().tail(lb).corr(j["cb"].pct_change().tail(lb)))
    cov_ab = float(log_a.tail(lb).cov(log_b.tail(lb)))
    var_b = float(log_b.tail(lb).var())
    if var_b <= 0 or math.isnan(corr):
        return None
    beta = float(np.clip(cov_ab / var_b, 0.3, 3.0))
    alpha = float(log_a.tail(lb).mean() - beta * log_b.tail(lb).mean())
    spread = log_a - (alpha + beta * log_b)
    sp_tail = spread.tail(lb)
    std = float(sp_tail.std())
    if std <= 0 or math.isnan(std):
        return None
    z = float((spread.iloc[-1] - sp_tail.mean()) / std)
    return {
        "open_a": float(r["oa"]), "close_a": float(r["ca"]),
        "open_b": float(r["ob"]), "close_b": float(r["cb"]),
        "corr": corr, "beta": beta, "zscore": z,
    }


def main() -> None:
    now = now_ist()
    today_str = now.strftime("%Y-%m-%d")
    if now.weekday() >= 5 or today_str in CONFIG["NSE_HOLIDAYS"]:
        log(f"NSE closed on {today_str}; skipping.")
        return

    init_yf_cache()
    webhook = os.environ.get("DISCORD_WEBHOOK_URL", "")
    state = load_state(CONFIG["STATE_FILE"])
    all_syms = sorted(list(set(RSI2_UNIVERSE) | {s for p in SECTOR_PAIRS for s in p[:2]}))
    data = fetch_daily_data(all_syms)
    if not data:
        log("No market data fetched; exiting.")
        return

    latest_date = max(df.index[-1] for df in data.values())
    bar_date_str = latest_date.strftime("%Y-%m-%d")
    if state.get("last_run_date") == bar_date_str:
        log(f"Already processed daily bar {bar_date_str}; skipping duplicate run.")
        return

    new_ledger_rows: List[Dict[str, Any]] = []

    # ---------------- BOOK A: SWING_RSI2 ----------------
    book_r = state["rsi2"]
    pos_r: Dict[str, Any] = book_r["positions"]
    rt_r = float(CONFIG["RSI2_RT_COST_PCT"])

    for sym, reason in list(book_r.get("pending_exits", {}).items()):
        p = pos_r.pop(sym, None)
        df = data.get(sym)
        if p and df is not None and latest_date in df.index and not df.loc[latest_date, "glitch"]:
            ex_px = float(df.loc[latest_date, "Open"])
            gross = (ex_px - p["entry_px"]) * p["qty"]
            cost = (p["entry_px"] + ex_px) * p["qty"] * (rt_r / 2.0)
            net = gross - cost
            book_r["cash"] += (ex_px * p["qty"]) - cost
            book_r["realized_pnl"] = round(book_r["realized_pnl"] + net, 2)
            book_r["trades"] += 1
            if net > 0:
                book_r["wins"] += 1
            new_ledger_rows.append({
                "date": bar_date_str, "book": "SWING_RSI2", "symbol": sym, "side": "LONG",
                "entry_date": p["entry_date"], "entry_px": round(p["entry_px"], 2),
                "exit_px": round(ex_px, 2), "days_held": p["days_held"] + 1,
                "gross_pnl": round(gross, 2), "cost": round(cost, 2), "net_pnl": round(net, 2),
                "reason": reason,
            })
    book_r["pending_exits"] = {}

    for sym in list(book_r.get("pending_entries", [])):
        if len(pos_r) >= int(CONFIG["RSI2_MAX_SLOTS"]) or sym in pos_r:
            continue
        df = data.get(sym)
        if df is None or latest_date not in df.index or df.loc[latest_date, "glitch"]:
            continue
        entry_px = float(df.loc[latest_date, "Open"])
        atr = float(df["atr14"].iloc[-2]) if len(df) >= 2 else 0.0
        if math.isnan(atr) or atr <= 0:
            continue
        eq = book_r["cash"] + sum(x["entry_px"] * x["qty"] for x in pos_r.values())
        slot_cap = min(book_r["cash"], eq * CONFIG["RSI2_PER_SLOT_PCT"])
        qty = math.floor(slot_cap / entry_px)
        if qty <= 0:
            continue
        entry_cost = entry_px * qty * (rt_r / 2.0)
        if book_r["cash"] < entry_px * qty + entry_cost:
            continue
        book_r["cash"] -= entry_px * qty + entry_cost
        pos_r[sym] = {
            "entry_date": bar_date_str, "entry_px": entry_px, "qty": qty,
            "stop_px": entry_px - CONFIG["RSI2_ATR_STOP_MULT"] * atr, "days_held": 0,
        }
    book_r["pending_entries"] = []

    next_exits_r: Dict[str, str] = {}
    for sym, p in pos_r.items():
        df = data.get(sym)
        if df is None or latest_date not in df.index:
            continue
        p["days_held"] += 1
        row = df.loc[latest_date]
        if float(row["Close"]) <= p["stop_px"]:
            next_exits_r[sym] = "ATR_STOP"
        elif float(row["Close"]) > float(row["ema5"]):
            next_exits_r[sym] = "EMA5_TARGET"
        elif p["days_held"] >= int(CONFIG["RSI2_MAX_HOLD_DAYS"]):
            next_exits_r[sym] = "TIME_STOP"
    book_r["pending_exits"] = next_exits_r

    cands: List[Tuple[float, str]] = []
    for sym in RSI2_UNIVERSE:
        if sym in pos_r or sym not in data:
            continue
        row = data[sym].iloc[-1]
        if row["glitch"] or math.isnan(row["sma200"]) or math.isnan(row["atr14"]):
            continue
        if (
            row["adtv_cr"] >= CONFIG["RSI2_MIN_ADTV_CR"]
            and row["Close"] > row["sma200"]
            and row["rsi2"] < CONFIG["RSI2_ENTRY_MAX"]
            and row["Close"] >= row["Low"] * CONFIG["RSI2_MIN_CLOSE_ABOVE_LOW"]
        ):
            cands.append((float(row["rsi2"]), sym))
    cands.sort(key=lambda x: x[0])
    avail_slots = max(0, int(CONFIG["RSI2_MAX_SLOTS"]) - len(pos_r))
    book_r["pending_entries"] = [sym for _, sym in cands[:avail_slots]]

    # ---------------- BOOK B: PAIRS_ZSCORE ----------------
    book_p = state["pairs"]
    pos_p: Dict[str, Any] = book_p["positions"]
    rt_p = float(CONFIG["PAIRS_RT_COST_PCT"])
    snapshots: Dict[str, Dict[str, float]] = {}

    for a, b, _ in SECTOR_PAIRS:
        if a in data and b in data:
            snap = compute_pair_snapshot(data[a], data[b])
            if snap:
                snapshots[f"{a}/{b}"] = snap

    for pkey, reason in list(book_p.get("pending_exits", {}).items()):
        p = pos_p.pop(pkey, None)
        snap = snapshots.get(pkey)
        if p and snap:
            ex_a, ex_b = snap["open_a"], snap["open_b"]
            gross = p["direction"] * (ex_a - p["entry_a"]) * p["qty_a"] - p["direction"] * (ex_b - p["entry_b"]) * p["qty_b"]
            turnover = (p["entry_a"] + ex_a) * p["qty_a"] + (p["entry_b"] + ex_b) * p["qty_b"]
            cost = turnover * (rt_p / 2.0)
            net = gross - cost
            book_p["cash"] = round(book_p["cash"] + net, 2)
            book_p["realized_pnl"] = round(book_p["realized_pnl"] + net, 2)
            book_p["trades"] += 1
            if net > 0:
                book_p["wins"] += 1
            new_ledger_rows.append({
                "date": bar_date_str, "book": "PAIRS_ZSCORE", "symbol": pkey,
                "side": "LONG_A_SHORT_B" if p["direction"] == 1 else "SHORT_A_LONG_B",
                "entry_date": p["entry_date"], "entry_px": round(p["entry_a"], 2),
                "exit_px": round(ex_a, 2), "days_held": p["days_held"] + 1,
                "gross_pnl": round(gross, 2), "cost": round(cost, 2), "net_pnl": round(net, 2),
                "reason": reason,
            })
    book_p["pending_exits"] = {}

    for item in list(book_p.get("pending_entries", [])):
        pkey, direction = item["pair"], int(item["direction"])
        if len(pos_p) >= int(CONFIG["PAIRS_MAX_OPEN"]) or pkey in pos_p:
            continue
        snap = snapshots.get(pkey)
        if not snap:
            continue
        leg_cap = float(CONFIG["PAIRS_LEG_NOTIONAL"])
        qty_a = math.floor(leg_cap / snap["open_a"])
        qty_b = math.floor((leg_cap * snap["beta"]) / snap["open_b"])
        if qty_a <= 0 or qty_b <= 0:
            continue
        pos_p[pkey] = {
            "entry_date": bar_date_str, "direction": direction,
            "entry_a": snap["open_a"], "entry_b": snap["open_b"],
            "qty_a": qty_a, "qty_b": qty_b, "beta": snap["beta"], "days_held": 0,
        }
    book_p["pending_entries"] = []

    next_exits_p: Dict[str, str] = {}
    for pkey, p in pos_p.items():
        snap = snapshots.get(pkey)
        if not snap:
            continue
        p["days_held"] += 1
        z = snap["zscore"]
        if (p["direction"] == 1 and z >= -CONFIG["PAIRS_EXIT_Z"]) or (p["direction"] == -1 and z <= CONFIG["PAIRS_EXIT_Z"]):
            next_exits_p[pkey] = "MEAN_REVERSION"
        elif (p["direction"] == 1 and z <= -CONFIG["PAIRS_STOP_Z"]) or (p["direction"] == -1 and z >= CONFIG["PAIRS_STOP_Z"]):
            next_exits_p[pkey] = "ZSCORE_STOP"
        elif p["days_held"] >= int(CONFIG["PAIRS_MAX_HOLD_DAYS"]):
            next_exits_p[pkey] = "TIME_STOP"
    book_p["pending_exits"] = next_exits_p

    pair_cands: List[Tuple[float, str, int]] = []
    for pkey, snap in snapshots.items():
        if pkey in pos_p or snap["corr"] < CONFIG["PAIRS_MIN_CORR"]:
            continue
        if snap["zscore"] <= -CONFIG["PAIRS_ENTRY_Z"]:
            pair_cands.append((abs(snap["zscore"]), pkey, 1))
        elif snap["zscore"] >= CONFIG["PAIRS_ENTRY_Z"]:
            pair_cands.append((abs(snap["zscore"]), pkey, -1))
    pair_cands.sort(reverse=True)
    avail_pairs = max(0, int(CONFIG["PAIRS_MAX_OPEN"]) - len(pos_p))
    book_p["pending_entries"] = [{"pair": pk, "direction": d} for _, pk, d in pair_cands[:avail_pairs]]

    append_ledger(CONFIG["LEDGER_CSV"], new_ledger_rows)
    state["last_run_date"] = bar_date_str
    save_state(CONFIG["STATE_FILE"], state)

    r_eq = book_r["cash"] + sum(
        (float(data[s].iloc[-1]["Close"]) if s in data else p["entry_px"]) * p["qty"]
        for s, p in pos_r.items()
    )
    p_mtm = 0.0
    for pkey, p in pos_p.items():
        snap = snapshots.get(pkey)
        if snap:
            p_mtm += p["direction"] * (snap["close_a"] - p["entry_a"]) * p["qty_a"]
            p_mtm -= p["direction"] * (snap["close_b"] - p["entry_b"]) * p["qty_b"]
    p_eq = book_p["cash"] + p_mtm

    log(f"SWING_RSI2 Eq: ₹{r_eq:,.2f} (open={len(pos_r)}, queued={len(book_r['pending_entries'])}) | PAIRS_ZSCORE Eq: ₹{p_eq:,.2f} (open={len(pos_p)}, queued={len(book_p['pending_entries'])})")
    send_discord(
        webhook,
        f"📉 Swing & Pairs Daily Run — {bar_date_str}",
        [
            {"name": "SWING_RSI2", "value": f"Eq: ₹{r_eq:,.0f} | Open: {len(pos_r)} | Queued: {book_r['pending_entries']}", "inline": False},
            {"name": "PAIRS_ZSCORE", "value": f"Eq: ₹{p_eq:,.0f} | Open: {len(pos_p)} | Queued: {book_p['pending_entries']}", "inline": False},
        ],
    )


if __name__ == "__main__":
    main()
