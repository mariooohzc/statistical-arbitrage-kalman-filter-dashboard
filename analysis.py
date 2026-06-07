import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from itertools import product


def compute_ami_beta(stock1, stock2):
    """
    AMI beta(x, y) = covar(x, y) / var(y)
    Then your AMI code rounds hedge_ratio to 2 dp.
    """
    beta = stock1.cov(stock2) / stock2.var()
    return round(beta, 2)


def run_kalman_backtest_ami_aligned(
    prices_path,
    stock1_col,
    stock2_col,
    q,
    r,
    qty1=1.0,
    entry_threshold=2.0,
    exit_threshold=0.5,
    warmup_rows=30,
    transaction_cost_bps=0.0005,
    cooldown_enabled=False,
    cooldown_days=0
):
    df_full = pd.read_csv(prices_path)
    df_full.columns = [c.strip().replace(" ", "_") for c in df_full.columns]

    df_full["Timestamp"] = pd.to_datetime(df_full["Timestamp"])
    df_full = df_full.sort_values("Timestamp").reset_index(drop=True)

    total_rows = len(df_full)
    train_rows = int(total_rows * 0.2)

    if train_rows < 30:
        train_rows = 30

    train = df_full.iloc[:train_rows].copy()
    test = df_full.iloc[train_rows:].copy().reset_index(drop=True)

    beta = compute_ami_beta(train[stock1_col], train[stock2_col])
    qty2 = qty1 * beta

    test["Spread"] = test[stock1_col] - beta * test[stock2_col]

    # AMI Kalman state initialization
    x_hat = 0.0
    P = 1.0
    initialized = False

    current_position = "FLAT"
    entry_spread = 0.0
    cumulative_profit = 0.0
    cumulative_cost = 0.0

    stock1_position = 0.0
    stock2_position = 0.0
    trade_stock1_qty = 0.0
    trade_stock2_qty = 0.0

    last_close_time = None

    signals = []
    trades = []
    open_trade = None

    for i, row in test.iterrows():
        timestamp = row["Timestamp"]
        price1 = float(row[stock1_col])
        price2 = float(row[stock2_col])
        current_spread = float(row["Spread"])

        # -------------------------
        # Kalman logic, AMI-aligned
        # -------------------------
        if q is None or q <= 0:
            q_used = 0.0001
        else:
            q_used = q

        if r is None or r <= 0:
            r_used = 1.0
        else:
            r_used = r

        if P is None or P <= 0:
            P = r_used

        z_score = 0.0

        if not initialized:
            x_hat = current_spread
            P = r_used
            z_score = 0.0
            initialized = True
        else:
            x_hat_pred = x_hat
            P_pred = P + q_used

            innovation = current_spread - x_hat_pred
            innovation_variance = P_pred + r_used

            if innovation_variance <= 0:
                innovation_variance = 1.0

            z_score = innovation / np.sqrt(innovation_variance)

            K = P_pred / innovation_variance
            x_hat = x_hat_pred + K * innovation
            P = (1.0 - K) * P_pred

            if P <= 0:
                P = 0.000001

        # -------------------------
        # Trading logic, AMI-aligned
        # -------------------------
        next_position = current_position
        action = "HOLD"
        current_profit = 0.0

        # cooldown, usually disabled for your baseline
        is_cooling_down = False
        if cooldown_enabled and last_close_time is not None:
            if (timestamp - last_close_time).days < cooldown_days:
                is_cooling_down = True

        signal_count = len(signals)

        if signal_count < warmup_rows:
            action = "WARMING UP"
            next_position = "FLAT"

        else:
            if current_position == "FLAT":

                if is_cooling_down:
                    action = "COOLDOWN"

                elif z_score > entry_threshold:
                    next_position = "SHORT SPREAD"
                    action = "OPEN SHORT"
                    entry_spread = current_spread

                    trade_stock1_qty = qty1
                    trade_stock2_qty = qty2

                    stock1_position = -qty1
                    stock2_position = qty2

                    open_trade = {
                        "Side": "SHORT SPREAD",
                        "Entry_Time": timestamp,
                        "Entry_Spread": current_spread
                    }

                elif z_score < -entry_threshold:
                    next_position = "LONG SPREAD"
                    action = "OPEN LONG"
                    entry_spread = current_spread

                    trade_stock1_qty = qty1
                    trade_stock2_qty = qty2

                    stock1_position = qty1
                    stock2_position = -qty2

                    open_trade = {
                        "Side": "LONG SPREAD",
                        "Entry_Time": timestamp,
                        "Entry_Spread": current_spread
                    }

            elif current_position == "SHORT SPREAD":

                # AMI rule: close short spread when z_score < exit_threshold
                if z_score < exit_threshold:
                    next_position = "FLAT"
                    action = "CLOSE POSITION"

                    current_profit = trade_stock1_qty * (entry_spread - current_spread)
                    cumulative_profit += current_profit

                    if open_trade is not None:
                        trades.append({
                            "Side": open_trade["Side"],
                            "Entry_Time": open_trade["Entry_Time"],
                            "Exit_Time": timestamp,
                            "Entry_Spread": open_trade["Entry_Spread"],
                            "Exit_Spread": current_spread,
                            "Profit": current_profit,
                            "Holding_Days": (timestamp - open_trade["Entry_Time"]).total_seconds() / (60 * 60 * 24),
                            "Status": "CLOSED"
                        })

                    last_close_time = timestamp
                    open_trade = None

                    stock1_position = 0.0
                    stock2_position = 0.0
                    entry_spread = 0.0

            elif current_position == "LONG SPREAD":

                # AMI rule: close long spread when z_score > -exit_threshold
                if z_score > -exit_threshold:
                    next_position = "FLAT"
                    action = "CLOSE POSITION"

                    current_profit = trade_stock1_qty * (current_spread - entry_spread)
                    cumulative_profit += current_profit

                    if open_trade is not None:
                        trades.append({
                            "Side": open_trade["Side"],
                            "Entry_Time": open_trade["Entry_Time"],
                            "Exit_Time": timestamp,
                            "Entry_Spread": open_trade["Entry_Spread"],
                            "Exit_Spread": current_spread,
                            "Profit": current_profit,
                            "Holding_Days": (timestamp - open_trade["Entry_Time"]).total_seconds() / (60 * 60 * 24),
                            "Status": "CLOSED"
                        })

                    last_close_time = timestamp
                    open_trade = None

                    stock1_position = 0.0
                    stock2_position = 0.0
                    entry_spread = 0.0

        # Cost calculation
        # On open: use new position notional.
        # On close: current row stores flat position, so use qty1/qty2 notional.
        if action in ["OPEN SHORT", "OPEN LONG", "CLOSE POSITION"]:
            traded_gross_notional = abs(qty1 * price1) + abs(qty2 * price2)
            transaction_cost = traded_gross_notional * transaction_cost_bps
        else:
            transaction_cost = 0.0

        cumulative_cost += transaction_cost
        net_cumulative_profit = cumulative_profit - cumulative_cost

        gross_notional_after_action = (
            abs(stock1_position * price1) + abs(stock2_position * price2)
        )

        signals.append({
            "TickNo": len(signals) + 1,
            "Timestamp": timestamp,
            "Spread": current_spread,
            "ZScore": z_score,
            "Position": next_position,
            "Action": action,
            "Trade_Stock1_Qty": trade_stock1_qty,
            "Trade_Stock2_Qty": trade_stock2_qty,
            "Stock1_Position": stock1_position,
            "Stock2_Position": stock2_position,
            "Entry_Spread": entry_spread,
            "Profit": current_profit,
            "Cumulative_Profit": cumulative_profit,
            "Transaction_Cost": transaction_cost,
            "Cumulative_Cost": cumulative_cost,
            "Net_Cumulative_Profit": net_cumulative_profit,
            "Gross_Notional": gross_notional_after_action
        })

        current_position = next_position

    signals_df = pd.DataFrame(signals)
    trades_df = pd.DataFrame(trades)

    # -------------------------
    # Daily performance metrics
    # -------------------------
    signals_df["Date"] = signals_df["Timestamp"].dt.date

    signals_df["Gross_Notional_For_Return"] = (
        signals_df["Gross_Notional"]
        .replace(0, np.nan)
        .ffill()
    )

    daily = (
        signals_df.groupby("Date", as_index=False)
        .agg(
            Cumulative_Profit=("Cumulative_Profit", "last"),
            Net_Cumulative_Profit=("Net_Cumulative_Profit", "last"),
            Gross_Notional_For_Return=("Gross_Notional_For_Return", "last"),
            Cumulative_Cost=("Cumulative_Cost", "last")
        )
    )

    daily["Daily_PnL_Change"] = daily["Cumulative_Profit"].diff().fillna(0)
    daily["Net_Daily_PnL_Change"] = daily["Net_Cumulative_Profit"].diff().fillna(0)

    daily["Exposure_Denominator"] = daily["Gross_Notional_For_Return"].shift(1)
    daily["Exposure_Denominator"] = daily["Exposure_Denominator"].fillna(
        daily["Gross_Notional_For_Return"]
    )

    daily["Daily_Return"] = daily["Daily_PnL_Change"] / daily["Exposure_Denominator"]
    daily["Net_Daily_Return"] = daily["Net_Daily_PnL_Change"] / daily["Exposure_Denominator"]

    daily["Daily_Return"] = daily["Daily_Return"].replace([np.inf, -np.inf], np.nan).fillna(0)
    daily["Net_Daily_Return"] = daily["Net_Daily_Return"].replace([np.inf, -np.inf], np.nan).fillna(0)

    gross_returns = daily["Daily_Return"].iloc[1:]
    net_returns = daily["Net_Daily_Return"].iloc[1:]

    annualized_sharpe = np.nan
    net_annualized_sharpe = np.nan

    if gross_returns.std(ddof=1) != 0:
        annualized_sharpe = gross_returns.mean() / gross_returns.std(ddof=1) * np.sqrt(252)

    if net_returns.std(ddof=1) != 0:
        net_annualized_sharpe = net_returns.mean() / net_returns.std(ddof=1) * np.sqrt(252)

    daily["Rolling_Peak"] = daily["Cumulative_Profit"].cummax()
    daily["Drawdown"] = daily["Cumulative_Profit"] - daily["Rolling_Peak"]

    daily["Net_Rolling_Peak"] = daily["Net_Cumulative_Profit"].cummax()
    daily["Net_Drawdown"] = daily["Net_Cumulative_Profit"] - daily["Net_Rolling_Peak"]

    # -------------------------
    # Trade metrics
    # -------------------------
    if len(trades_df) > 0:
        wins = trades_df[trades_df["Profit"] > 0]
        losses = trades_df[trades_df["Profit"] < 0]

        win_rate = len(wins) / len(trades_df)

        gross_profit = wins["Profit"].sum()
        gross_loss = losses["Profit"].sum()

        profit_factor = (
            gross_profit / abs(gross_loss)
            if gross_loss != 0
            else np.nan
        )

        avg_holding_days = trades_df["Holding_Days"].mean()
        best_trade = trades_df["Profit"].max()
        worst_trade = trades_df["Profit"].min()

    else:
        win_rate = np.nan
        profit_factor = np.nan
        avg_holding_days = np.nan
        best_trade = np.nan
        worst_trade = np.nan

    summary = {
        "Q": q,
        "R": r,
        "Beta": beta,
        "Total PnL": daily["Cumulative_Profit"].iloc[-1],
        "Net PnL": daily["Net_Cumulative_Profit"].iloc[-1],
        "Total Cost": daily["Cumulative_Cost"].iloc[-1],
        "Annualized Sharpe": annualized_sharpe,
        "Net Annualized Sharpe": net_annualized_sharpe,
        "Max Drawdown $": daily["Drawdown"].min(),
        "Net Max Drawdown $": daily["Net_Drawdown"].min(),
        "Number of Trades": len(trades_df),
        "Win Rate": win_rate,
        "Profit Factor": profit_factor,
        "Average Holding Days": avg_holding_days,
        "Best Trade": best_trade,
        "Worst Trade": worst_trade
    }

    return summary, signals_df, trades_df, daily


def analyze_signals_with_gross_notional(
    signals_path,
    prices_path,
    stock1_price_col,
    stock2_price_col,
    stock1_position_col,
    stock2_position_col,
    transaction_cost_bps=0.0005   # 0.05%
):
    signals = pd.read_csv(signals_path)
    prices = pd.read_csv(prices_path)

    signals.columns = [c.strip().replace(" ", "_") for c in signals.columns]
    prices.columns = [c.strip().replace(" ", "_") for c in prices.columns]

    signals["Timestamp"] = pd.to_datetime(signals["Timestamp"])
    prices["Timestamp"] = pd.to_datetime(prices["Timestamp"])

    signals["Date"] = signals["Timestamp"].dt.date
    prices["Date"] = prices["Timestamp"].dt.date

    # Prevent duplicate rows if price file has multiple rows per day
    prices_unique = prices.drop_duplicates(subset=["Date"], keep="last")

    df = signals.merge(
        prices_unique[["Date", stock1_price_col, stock2_price_col]],
        on="Date",
        how="left"
    )

    df = df.sort_values("Timestamp").reset_index(drop=True)

    # Check for missing prices after merge
    if df[[stock1_price_col, stock2_price_col]].isna().any().any():
        print("Warning: Some rows have missing price data after merge.")

    # Gross notional exposure
    df["Gross_Notional"] = (
        abs(df[stock1_position_col] * df[stock1_price_col]) +
        abs(df[stock2_position_col] * df[stock2_price_col])
    )

    # When flat, gross notional is 0.
    # Forward-fill previous non-zero exposure for close/flat days.
    df["Gross_Notional_For_Return"] = (
        df["Gross_Notional"]
        .replace(0, np.nan)
        .ffill()
    )

    # Transaction cost only on trade actions
    df["Transaction_Cost"] = 0.0

    action_upper = df["Action"].astype(str).str.upper()

    trade_action_mask = action_upper.isin([
        "OPEN LONG",
        "OPEN SHORT",
        "OPEN LONG SPREAD",
        "OPEN SHORT SPREAD",
        "CLOSE POSITION"
    ])

    df.loc[trade_action_mask, "Transaction_Cost"] = (
        df.loc[trade_action_mask, "Gross_Notional_For_Return"] * transaction_cost_bps
    )

    df["Cumulative_Cost"] = df["Transaction_Cost"].cumsum()
    df["Net_Cumulative_Profit"] = df["Cumulative_Profit"] - df["Cumulative_Cost"]

    # Daily table
    daily = (
        df.groupby("Date", as_index=False)
          .agg(
              Cumulative_Profit=("Cumulative_Profit", "last"),
              Net_Cumulative_Profit=("Net_Cumulative_Profit", "last"),
              Gross_Notional_For_Return=("Gross_Notional_For_Return", "last"),
              Cumulative_Cost=("Cumulative_Cost", "last")
          )
    )

    # Daily PnL changes
    daily["Daily_PnL_Change"] = daily["Cumulative_Profit"].diff().fillna(0)
    daily["Net_Daily_PnL_Change"] = daily["Net_Cumulative_Profit"].diff().fillna(0)

    # Use previous day's exposure as denominator
    daily["Exposure_Denominator"] = daily["Gross_Notional_For_Return"].shift(1)

    # For the first available day, fall back to current exposure
    daily["Exposure_Denominator"] = daily["Exposure_Denominator"].fillna(
        daily["Gross_Notional_For_Return"]
    )

    # Gross-notional-normalized daily returns
    daily["Daily_Return"] = (
        daily["Daily_PnL_Change"] / daily["Exposure_Denominator"]
    )

    daily["Net_Daily_Return"] = (
        daily["Net_Daily_PnL_Change"] / daily["Exposure_Denominator"]
    )

    daily["Daily_Return"] = (
        daily["Daily_Return"]
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0)
    )

    daily["Net_Daily_Return"] = (
        daily["Net_Daily_Return"]
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0)
    )

    # Sharpe
    gross_returns = daily["Daily_Return"].iloc[1:]
    net_returns = daily["Net_Daily_Return"].iloc[1:]

    gross_sharpe = np.nan
    net_sharpe = np.nan

    if gross_returns.std(ddof=1) != 0:
        gross_sharpe = (
            gross_returns.mean() / gross_returns.std(ddof=1)
        ) * np.sqrt(252)

    if net_returns.std(ddof=1) != 0:
        net_sharpe = (
            net_returns.mean() / net_returns.std(ddof=1)
        ) * np.sqrt(252)

    # PnL curve, not true account equity
    daily["PnL_Curve"] = daily["Cumulative_Profit"]
    daily["Net_PnL_Curve"] = daily["Net_Cumulative_Profit"]

    # Dollar drawdown from cumulative PnL
    daily["Rolling_Peak"] = daily["PnL_Curve"].cummax()
    daily["Drawdown"] = daily["PnL_Curve"] - daily["Rolling_Peak"]

    daily["Net_Rolling_Peak"] = daily["Net_PnL_Curve"].cummax()
    daily["Net_Drawdown"] = daily["Net_PnL_Curve"] - daily["Net_Rolling_Peak"]

    return {
        "Total PnL": daily["Cumulative_Profit"].iloc[-1],
        "Net PnL": daily["Net_Cumulative_Profit"].iloc[-1],
        "Total Transaction Cost": daily["Cumulative_Cost"].iloc[-1],
        "Annualized Sharpe": gross_sharpe,
        "Net Annualized Sharpe": net_sharpe,
        "Max Drawdown $": daily["Drawdown"].min(),
        "Net Max Drawdown $": daily["Net_Drawdown"].min(),
        "daily": daily
    }

def analyze_blotter(blotter_path):
    df = pd.read_csv(blotter_path)

    df.columns = [c.strip().replace(" ", "_") for c in df.columns]

    # Only closed trades
    closed = df[df["Status"].str.upper() == "CLOSED"].copy()

    closed["Profit"] = pd.to_numeric(closed["Profit"], errors="coerce")

    num_trades = len(closed)

    if num_trades == 0:
        return {
            "Win Rate": np.nan,
            "Profit Factor": np.nan,
            "Average Holding Days": np.nan,
            "Number of Trades": 0,
            "Best Trade": np.nan,
            "Worst Trade": np.nan
        }

    wins = closed[closed["Profit"] > 0]
    losses = closed[closed["Profit"] < 0]

    win_rate = len(wins) / num_trades

    gross_profit = wins["Profit"].sum()
    gross_loss = losses["Profit"].sum()

    if gross_loss == 0:
        profit_factor = np.nan
    else:
        profit_factor = gross_profit / abs(gross_loss)

    closed["Entry_Time"] = pd.to_datetime(closed["Entry_Time"])
    closed["Exit_Time"] = pd.to_datetime(closed["Exit_Time"])

    closed["Holding_Days"] = (
        closed["Exit_Time"] - closed["Entry_Time"]
    ).dt.total_seconds() / (60 * 60 * 24)

    return {
        "Win Rate": win_rate,
        "Profit Factor": profit_factor,
        "Average Holding Days": closed["Holding_Days"].mean(),
        "Number of Trades": num_trades,
        "Best Trade": closed["Profit"].max(),
        "Worst Trade": closed["Profit"].min()
    }