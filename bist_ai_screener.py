import argparse
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

BIST_TICKERS = [
    "THYAO.IS", "ASELS.IS", "KCHOL.IS", "SISE.IS", "TUPRS.IS",
    "BIMAS.IS", "EREGL.IS", "AKBNK.IS", "ISCTR.IS", "YKBNK.IS",
    "SAHOL.IS", "TOASO.IS", "FROTO.IS", "TCELL.IS", "TTKOM.IS",
    "ENKAI.IS", "PGSUS.IS", "SASA.IS", "HEKTS.IS", "MGROS.IS",
]

FEATURE_COLS = [
    "ret_5d", "ret_20d", "dist_sma20", "dist_sma50",
    "trend_up", "macd_diff", "rsi_14", "vol_ratio_20", "atr_pct",
]


def compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0).rolling(period).mean()
    loss = (-delta.clip(upper=0)).rolling(period).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high_low = df["High"] - df["Low"]
    high_close = (df["High"] - df["Close"].shift(1)).abs()
    low_close = (df["Low"] - df["Close"].shift(1)).abs()
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    return tr.rolling(period).mean()


def compute_barrier_labels(
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    atrs: np.ndarray,
    horizon_days: int = 10,
    target_return: float = 0.04,
    atr_stop_mult: float = 2.0,
) -> np.ndarray:
    """
    Her t gunu icin (t+1 .. t+horizon_days) penceresinde:
    - Once stop (close[t] - atr_stop_mult * atr[t]) gorulurse -> 0
    - Once hedef (close[t] * (1 + target_return)) gorulurse -> 1
    - Hicbiri gorulmezse horizon sonundaki kapanis >= hedef ise -> 1, degilse -> 0
    """
    n = len(closes)
    labels = np.full(n, np.nan)

    for i in range(n - horizon_days):
        entry = closes[i]
        atr = atrs[i]
        if np.isnan(entry) or np.isnan(atr) or entry <= 0 or atr <= 0:
            continue

        stop_lvl = entry - atr_stop_mult * atr
        target_lvl = entry * (1.0 + target_return)

        decided = False
        for j in range(1, horizon_days + 1):
            low_j = lows[i + j]
            high_j = highs[i + j]
            if np.isnan(low_j) or np.isnan(high_j):
                continue

            if low_j <= stop_lvl:
                labels[i] = 0.0
                decided = True
                break
            if high_j >= target_lvl:
                labels[i] = 1.0
                decided = True
                break

        if not decided:
            end_close = closes[i + horizon_days]
            labels[i] = 1.0 if (not np.isnan(end_close) and end_close >= target_lvl) else 0.0

    return labels


def prepare_frame(df: pd.DataFrame, horizon_days: int = 10, target_return: float = 0.04) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    close = df["Close"]
    volume = df["Volume"]

    sma_20 = close.rolling(20).mean()
    sma_50 = close.rolling(50).mean()
    ema_12 = close.ewm(span=12, adjust=False).mean()
    ema_26 = close.ewm(span=26, adjust=False).mean()
    atr_14 = compute_atr(df, 14)

    out["open"] = df["Open"]
    out["high"] = df["High"]
    out["low"] = df["Low"]
    out["close"] = close
    out["sma_50"] = sma_50
    out["ret_5d"] = close.pct_change(5)
    out["ret_20d"] = close.pct_change(20)
    out["dist_sma20"] = (close - sma_20) / sma_20
    out["dist_sma50"] = (close - sma_50) / sma_50
    out["trend_up"] = (close > sma_50).astype(int)
    out["macd_diff"] = (ema_12 - ema_26) / close
    out["rsi_14"] = compute_rsi(close, 14)
    out["vol_ratio_20"] = volume / volume.rolling(20).mean().replace(0, np.nan)
    out["atr_14"] = atr_14
    out["atr_pct"] = atr_14 / close
    out["fwd_ret_h"] = close.shift(-horizon_days) / close - 1.0
    out["label"] = compute_barrier_labels(
        highs=df["High"].to_numpy(dtype=float),
        lows=df["Low"].to_numpy(dtype=float),
        closes=close.to_numpy(dtype=float),
        atrs=atr_14.to_numpy(dtype=float),
        horizon_days=horizon_days,
        target_return=target_return,
        atr_stop_mult=2.0,
    )

    return out


def historical_edge_stats_from_slice(feat_slice: pd.DataFrame, lookback: int = 252) -> dict:
    valid = feat_slice.dropna(subset=["fwd_ret_h", "trend_up"]).tail(lookback)
    bull_slice = valid[valid["trend_up"] == 1]
    sample = bull_slice if len(bull_slice) >= 25 else valid

    if len(sample) < 15:
        return {"win_rate": np.nan, "avg_win": np.nan, "avg_loss": np.nan, "expectancy": np.nan}

    wins = sample[sample["fwd_ret_h"] > 0]["fwd_ret_h"]
    losses = sample[sample["fwd_ret_h"] <= 0]["fwd_ret_h"]

    win_rate = len(wins) / len(sample)
    avg_win = wins.mean() if len(wins) > 0 else 0.0
    avg_loss = abs(losses.mean()) if len(losses) > 0 else 0.0
    expectancy = (win_rate * avg_win) - ((1.0 - win_rate) * avg_loss)

    return {
        "win_rate": win_rate,
        "avg_win": avg_win,
        "avg_loss": avg_loss,
        "expectancy": expectancy,
    }


def position_size_tl(capital_tl: float, risk_per_trade: float, entry_price: float, atr: float, atr_mult: float = 2.0) -> int:
    stop_distance = atr * atr_mult
    if stop_distance <= 0 or entry_price <= 0:
        return 0
    max_loss_tl = capital_tl * risk_per_trade
    shares = int(max_loss_tl // stop_distance)
    max_shares_by_cap = int((capital_tl * 0.20) // entry_price)
    return max(0, min(shares, max_shares_by_cap))


def format_trade_alert(row: pd.Series, capital_tl: float, risk_per_trade: float, min_prob: float = 60.0) -> str | None:
    if not bool(row["Filtre_Gecti"]) or float(row["AI_Olasilik"]) < min_prob:
        return None

    shares = int(row["Adet_Lot"])
    price = float(row["Fiyat"])
    stop_price = float(row["Onerilen_Stop"])
    invest_tl = shares * price

    if shares <= 0 or invest_tl <= 0:
        return None

    max_risk_tl = capital_tl * risk_per_trade
    pct_of_capital = (invest_tl / capital_tl) * 100.0

    return (
        f"[UYARI] {row['Hisse']} -> {invest_tl:,.2f} TL ({shares} adet) yatir | "
        f"Giris: {price:.2f} TL | Stop: {stop_price:.2f} TL | "
        f"AI Olasilik: %{row['AI_Olasilik']:.1f} | Beklenen Deger: %{row['Beklenen_Deger_%']:.2f} | "
        f"Maks Risk: {max_risk_tl:,.0f} TL (Butcenin %{pct_of_capital:.1f}'i)"
    )


def fit_model(train_df: pd.DataFrame) -> Pipeline:
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("rf", RandomForestClassifier(
            n_estimators=150,
            max_depth=6,
            min_samples_leaf=15,
            random_state=42,
            n_jobs=1,
        )),
    ])
    model.fit(train_df[FEATURE_COLS], train_df["label"])
    return model


def download_clean_data(tickers: list[str], period: str = "2y") -> tuple[pd.Series, dict[str, pd.DataFrame]]:
    xu100 = yf.download("XU100.IS", period=period, interval="1d", progress=False, auto_adjust=True)
    if isinstance(xu100.columns, pd.MultiIndex):
        xu100.columns = xu100.columns.get_level_values(0)
    xu100_close = xu100["Close"].dropna()

    data_map: dict[str, pd.DataFrame] = {}
    for ticker in tickers:
        df = yf.download(ticker, period=period, interval="1d", progress=False, auto_adjust=True)
        if df is None or df.empty or len(df) < 120:
            continue
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        data_map[ticker] = df

    return xu100_close, data_map


def run_screener(
    xu100_close: pd.Series,
    data_map: dict[str, pd.DataFrame],
    capital_tl: float = 100_000.0,
    risk_per_trade: float = 0.01,
    horizon_days: int = 10,
    target_return: float = 0.04,
    min_prob: float = 60.0,
    ignore_regime: bool = False,
) -> tuple[pd.DataFrame, bool, list[str]]:
    xu100_sma50 = xu100_close.rolling(50).mean()
    market_bullish = bool(xu100_close.iloc[-1] > xu100_sma50.iloc[-1])
    regime_ok = True if ignore_regime else market_bullish

    train_frames = []
    latest_rows = {}

    for ticker, df in data_map.items():
        feat = prepare_frame(df, horizon_days=horizon_days, target_return=target_return)
        historical_only = feat.iloc[:-horizon_days] if len(feat) > horizon_days else feat
        stats = historical_edge_stats_from_slice(historical_only)

        last_valid = feat.dropna(subset=FEATURE_COLS + ["atr_14", "close"]).iloc[-1]
        latest_rows[ticker] = {"row": last_valid, "stats": stats}

        train_slice = feat.dropna(subset=FEATURE_COLS + ["label"]).copy()
        train_frames.append(train_slice)

    if not train_frames or not latest_rows:
        return pd.DataFrame(), market_bullish, []

    full_train = pd.concat(train_frames, ignore_index=True)
    model = fit_model(full_train)

    results = []
    for ticker, pack in latest_rows.items():
        row = pack["row"]
        stats = pack["stats"]

        X_pred = pd.DataFrame([row[FEATURE_COLS]])
        ai_prob = float(model.predict_proba(X_pred)[0][1])

        close_price = float(row["close"])
        atr_val = float(row["atr_14"])
        stop_price = max(0.0, close_price - 2.0 * atr_val)
        shares = position_size_tl(capital_tl, risk_per_trade, close_price, atr_val)

        trend_ok = True if ignore_regime else (int(row["trend_up"]) == 1)
        passes_filter = (
            regime_ok
            and trend_ok
            and float(row["rsi_14"]) < 72.0
            and (pd.isna(stats["expectancy"]) or stats["expectancy"] > 0)
        )

        results.append({
            "Hisse": ticker.replace(".IS", ""),
            "Fiyat": round(close_price, 2),
            "RSI_14": round(float(row["rsi_14"]), 1),
            "Hacim_Oran": round(float(row["vol_ratio_20"]), 2),
            "AI_Olasilik": round(ai_prob * 100, 1),
            "Beklenen_Deger_%": round(float(stats["expectancy"]) * 100, 2) if pd.notna(stats["expectancy"]) else np.nan,
            "Onerilen_Stop": round(stop_price, 2),
            "Adet_Lot": shares,
            "Filtre_Gecti": passes_filter,
        })

    out_df = pd.DataFrame(results).sort_values(by=["Filtre_Gecti", "AI_Olasilik"], ascending=[False, False]).reset_index(drop=True)

    alerts = []
    for _, r in out_df.iterrows():
        msg = format_trade_alert(r, capital_tl=capital_tl, risk_per_trade=risk_per_trade, min_prob=min_prob)
        if msg:
            alerts.append(msg)

    return out_df, market_bullish, alerts


def run_backtest(
    xu100_close: pd.Series,
    data_map: dict[str, pd.DataFrame],
    initial_capital: float = 100_000.0,
    risk_per_trade: float = 0.01,
    horizon_days: int = 10,
    target_return: float = 0.04,
    take_profit_pct: float = 0.11,
    breakeven_trigger_pct: float = 0.04,
    breakeven_buffer_pct: float = 0.005,
    max_open_positions: int = 3,
    max_daily_entries: int = 2,
    min_prob: float = 60.0,
    commission_rate: float = 0.002,
    slippage_rate: float = 0.003,
    test_days: int = 180,
    retrain_every: int = 20,
) -> dict:
    prepared = {}
    all_dates = set(xu100_close.index)
    for ticker, df in data_map.items():
        feat = prepare_frame(df, horizon_days=horizon_days, target_return=target_return)
        prepared[ticker] = feat
        all_dates.update(feat.index)

    dates = sorted(all_dates)
    if len(dates) < 160:
        return {"error": "Yeterli gecmis veri bulunamadi."}

    start_idx = max(100, len(dates) - test_days)
    cash = initial_capital
    positions = []
    closed_trades = []
    equity_curve = []
    model = None

    for idx in range(start_idx, len(dates) - 1):
        curr_date = dates[idx]
        next_date = dates[idx + 1]

        still_open = []
        for pos in positions:
            t_df = prepared.get(pos["ticker"])
            if t_df is None or curr_date not in t_df.index:
                still_open.append(pos)
                continue

            day_row = t_df.loc[curr_date]
            pos["days_held"] += 1
            exit_price = None
            exit_reason = None

            if breakeven_trigger_pct > 0:
                be_trigger_price = pos["entry_price"] * (1.0 + breakeven_trigger_pct)
                if float(day_row["high"]) >= be_trigger_price:
                    be_stop = pos["entry_price"] * (1.0 + breakeven_buffer_pct)
                    if be_stop > pos["stop_price"]:
                        pos["stop_price"] = be_stop
                        pos["be_active"] = True

            tp_price = pos["entry_price"] * (1.0 + take_profit_pct)

            if float(day_row["low"]) <= pos["stop_price"]:
                exit_price = pos["stop_price"] * (1.0 - slippage_rate)
                exit_reason = "BASABAS" if pos.get("be_active") else "STOP"
            elif float(day_row["high"]) >= tp_price:
                exit_price = tp_price * (1.0 - slippage_rate)
                exit_reason = "HEDEF"
            elif pos["days_held"] >= horizon_days:
                exit_price = float(day_row["close"]) * (1.0 - slippage_rate)
                exit_reason = "VADE"

            if exit_price is not None:
                gross_proceeds = pos["shares"] * exit_price
                sell_fee = gross_proceeds * commission_rate
                net_proceeds = gross_proceeds - sell_fee
                pnl_tl = net_proceeds - pos["cost_with_fee"]
                ret_pct = (pnl_tl / pos["cost_with_fee"]) * 100.0 if pos["cost_with_fee"] > 0 else 0.0

                cash += net_proceeds
                closed_trades.append({
                    "Hisse": pos["ticker"].replace(".IS", ""),
                    "Giris": str(pd.Timestamp(pos["entry_date"]).date()),
                    "Cikis": str(pd.Timestamp(curr_date).date()),
                    "Sebep": exit_reason,
                    "Net_TL": round(pnl_tl, 2),
                    "Getiri_%": round(ret_pct, 2),
                })
            else:
                still_open.append(pos)
        positions = still_open

        if model is None or ((idx - start_idx) % retrain_every == 0):
            train_pieces = []
            cutoff_date = dates[max(0, idx - horizon_days)]
            for ticker, feat in prepared.items():
                past_labeled = feat.loc[:cutoff_date].dropna(subset=FEATURE_COLS + ["label"])
                if not past_labeled.empty:
                    train_pieces.append(past_labeled)
            if train_pieces:
                model = fit_model(pd.concat(train_pieces, ignore_index=True))

        xu_hist = xu100_close.loc[:curr_date].dropna()
        if len(xu_hist) < 55 or model is None:
            market_bullish = False
        else:
            market_bullish = bool(xu_hist.iloc[-1] > xu_hist.rolling(50).mean().iloc[-1])

        open_tickers = {p["ticker"] for p in positions}
        daily_entries = 0

        if market_bullish and len(positions) < max_open_positions and daily_entries < max_daily_entries:
            open_mtm = 0.0
            for p in positions:
                p_df = prepared.get(p["ticker"])
                if p_df is not None and curr_date in p_df.index:
                    open_mtm += p["shares"] * float(p_df.loc[curr_date, "close"])
            total_equity_now = cash + open_mtm

            candidates = []
            for ticker, feat in prepared.items():
                if ticker in open_tickers or curr_date not in feat.index or next_date not in feat.index:
                    continue
                row = feat.loc[curr_date]
                if row[FEATURE_COLS + ["atr_14", "close"]].isna().any():
                    continue
                if int(row["trend_up"]) != 1 or float(row["rsi_14"]) >= 72.0:
                    continue

                hist_cutoff = dates[max(0, idx - horizon_days)]
                stats = historical_edge_stats_from_slice(feat.loc[:hist_cutoff])
                if pd.notna(stats["expectancy"]) and stats["expectancy"] <= 0:
                    continue

                prob = float(model.predict_proba(pd.DataFrame([row[FEATURE_COLS]]))[0][1]) * 100.0
                if prob >= min_prob:
                    candidates.append((prob, ticker, row))

            candidates.sort(key=lambda x: x[0], reverse=True)

            for prob, ticker, row in candidates:
                if len(positions) >= max_open_positions or daily_entries >= max_daily_entries:
                    break
                next_open = float(prepared[ticker].loc[next_date, "open"])
                entry_price = next_open * (1.0 + slippage_rate)
                atr_val = float(row["atr_14"])
                stop_price = max(0.01, entry_price - 2.0 * atr_val)

                shares = position_size_tl(total_equity_now, risk_per_trade, entry_price, atr_val)
                if shares <= 0:
                    continue

                gross_cost = shares * entry_price
                buy_fee = gross_cost * commission_rate
                total_cost = gross_cost + buy_fee

                if cash >= total_cost:
                    cash -= total_cost
                    positions.append({
                        "ticker": ticker,
                        "entry_date": next_date,
                        "shares": shares,
                        "entry_price": entry_price,
                        "stop_price": stop_price,
                        "cost_with_fee": total_cost,
                        "days_held": 0,
                        "be_active": False,
                    })
                    open_tickers.add(ticker)
                    daily_entries += 1

        mtm_val = 0.0
        for p in positions:
            p_df = prepared.get(p["ticker"])
            if p_df is not None and curr_date in p_df.index:
                mtm_val += p["shares"] * float(p_df.loc[curr_date, "close"])
            else:
                mtm_val += p["cost_with_fee"]
        equity_curve.append(cash + mtm_val)

    final_equity = equity_curve[-1] if equity_curve else initial_capital
    total_return_pct = ((final_equity - initial_capital) / initial_capital) * 100.0

    eq_series = pd.Series(equity_curve)
    rolling_max = eq_series.cummax()
    drawdown_pct = ((eq_series - rolling_max) / rolling_max.replace(0, np.nan)) * 100.0
    max_drawdown_pct = float(drawdown_pct.min()) if not drawdown_pct.empty else 0.0

    trades_df = pd.DataFrame(closed_trades)
    if not trades_df.empty:
        wins_df = trades_df[trades_df["Net_TL"] > 0]
        losses_df = trades_df[trades_df["Net_TL"] <= 0]
        win_rate = (len(wins_df) / len(trades_df)) * 100.0
        gross_profit = float(wins_df["Net_TL"].sum()) if not wins_df.empty else 0.0
        gross_loss = abs(float(losses_df["Net_TL"].sum())) if not losses_df.empty else 0.0
        profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else (np.inf if gross_profit > 0 else 0.0)
    else:
        win_rate = 0.0
        profit_factor = 0.0

    return {
        "trade_count": len(closed_trades),
        "win_rate_pct": round(win_rate, 1),
        "profit_factor": round(profit_factor, 2) if np.isfinite(profit_factor) else "INF",
        "final_equity": round(final_equity, 2),
        "total_return_pct": round(total_return_pct, 2),
        "max_drawdown_pct": round(max_drawdown_pct, 2),
        "trades_df": trades_df,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="BIST AI Tarama, Uyari ve Backtest Araci")
    parser.add_argument("--butce", type=float, default=100_000.0, help="Toplam butce (TL)")
    parser.add_argument("--risk", type=float, default=0.01, help="Islem basi risk orani (or. 0.01 = %%1)")
    parser.add_argument("--min-olasilik", type=float, default=60.0, help="Uyari icin minimum AI olasilik (%%)")
    parser.add_argument("--hedef", type=float, default=0.11, help="Kar-al hedef orani (or. 0.11 = %%11)")
    parser.add_argument("--basabas-tetik", type=float, default=0.04, help="Basabas stop tetik orani (0 = kapali)")
    parser.add_argument("--basabas-pay", type=float, default=0.005, help="Basabas stop sonrasi tampon orani")
    parser.add_argument("--max-acik", type=int, default=3, help="Ayni anda maksimum acik pozisyon")
    parser.add_argument("--gunluk-limit", type=int, default=2, help="Gunde maksimum yeni pozisyon")
    parser.add_argument("--test-uyari", action="store_true", help="Rejim/trend filtresini gecici bypass edip uyari cikisini test eder")
    parser.add_argument("--backtest", action="store_true", help="Komisyon ve kayma payi dahil walk-forward backtest calistirir")
    parser.add_argument("--backtest-gun", type=int, default=180, help="Backtest penceresi (islem gunu)")
    args = parser.parse_args()

    xu100_close, data_map = download_clean_data(BIST_TICKERS, period="2y")

    df_result, is_bull, alerts = run_screener(
        xu100_close=xu100_close,
        data_map=data_map,
        capital_tl=args.butce,
        risk_per_trade=args.risk,
        horizon_days=10,
        target_return=0.04,
        min_prob=args.min_olasilik,
        ignore_regime=args.test_uyari,
    )

    print(f"XU100 Rejimi (Fiyat > SMA50): {'YUKARI' if is_bull else 'ZAYIF / DUSUS'}")
    if args.test_uyari:
        print("DIKKAT: --test-uyari aktif (Rejim ve SMA50 filtresi devre disi birakildi).")

    print("\n--- UYARILAR ---")
    if alerts:
        for a in alerts:
            print(a)
    else:
        print("Bugun kriterlere uygun alim uyarisi yok. Nakitte/beklemede kal.")

    print("\n--- TUM TARAMA TABLOSU ---")
    print(df_result.to_string(index=False))

    if args.backtest:
        bt = run_backtest(
            xu100_close=xu100_close,
            data_map=data_map,
            initial_capital=args.butce,
            risk_per_trade=args.risk,
            horizon_days=10,
            target_return=0.04,
            take_profit_pct=args.hedef,
            breakeven_trigger_pct=args.basabas_tetik,
            breakeven_buffer_pct=args.basabas_pay,
            max_open_positions=args.max_acik,
            max_daily_entries=args.gunluk_limit,
            min_prob=args.min_olasilik,
            commission_rate=0.002,
            slippage_rate=0.003,
            test_days=args.backtest_gun,
        )
        print("\n--- GERIYE DONUK TEST (BACKTEST) OZETI ---")
        if "error" in bt:
            print(bt["error"])
        else:
            print(f"Kapanan Islem Sayisi : {bt['trade_count']}")
            print(f"Kazanma Orani (Win%) : %{bt['win_rate_pct']}")
            print(f"Profit Factor        : {bt['profit_factor']}")
            print(f"Son Portfoy Degeri   : {bt['final_equity']:,.2f} TL")
            print(f"Toplam Net Getiri    : %{bt['total_return_pct']}")
            print(f"Maksimum Dusus (MDD) : %{bt['max_drawdown_pct']}")
            if not bt["trades_df"].empty:
                print("\n--- ISLEM DETAYLARI ---")
                print(bt["trades_df"].to_string(index=False))