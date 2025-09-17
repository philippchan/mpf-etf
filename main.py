import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import yfinance as yf
from datetime import datetime

# ----------------------
# Utility / core logic
# ----------------------
def invest_one_year_with_monthly_compounding(current_value, monthly_contribution, net_annual_return):
    """
    Simulate one year with monthly contributions and monthly compounding.
    - current_value: starting balance at beginning of year
    - monthly_contribution: contribution at start of each month
    - net_annual_return: decimal (e.g. 0.07 for 7% gross minus fees effect)
    """
    monthly_rate = net_annual_return / 12.0
    v = float(current_value)
    for _ in range(12):
        v += monthly_contribution  # contribution at start of month
        v *= (1.0 + monthly_rate)
    return v

def calculate_projection(params, historical_returns=None):
    """
    Calculate yearly portfolio values for MPF and ETF strategies using monthly compounding.
    Returns (results_df, annual_returns_used_list)
    """
    # Unpack params
    monthly_contribution = float(params['monthly_contribution'])
    employer_match_amount = float(params['employer_match_amount'])
    investment_years = int(params['investment_years'])
    assumed_annual_return = float(params.get('annual_return', 0.0)) / 100.0  # decimal
    mpf_fee = float(params['mpf_fee']) / 100.0
    etf_fee = float(params['etf_fee']) / 100.0
    simulation_mode = params['simulation_mode']

    # Monthly inputs
    mpf_monthly = monthly_contribution + employer_match_amount
    etf_monthly = monthly_contribution

    # Prepare historical returns as numpy array (oldest -> newest, decimals)
    hist_arr = None
    if historical_returns is not None:
        if hasattr(historical_returns, "values"):
            hist_arr = historical_returns.values / 100.0
        else:
            hist_arr = np.array(historical_returns, dtype=float) / 100.0

    years = list(range(investment_years + 1))
    mpf_values = []
    etf_values = []
    difference_values = []
    annual_returns_used = []

    mpf_current = 0.0
    etf_current = 0.0

    for y in years:
        mpf_values.append(mpf_current)
        etf_values.append(etf_current)
        difference_values.append(abs(mpf_current - etf_current))

        if y < investment_years:
            # choose gross annual return for this year
            if simulation_mode == "Historical Backtest" and hist_arr is not None and y < len(hist_arr):
                year_return = float(hist_arr[y])  # decimal
            else:
                year_return = assumed_annual_return

            # compute net annual return after fees (apply fees multiplicatively):
            # net = (1 + gross) * (1 - fee) - 1
            mpf_net = (1.0 + year_return) * (1.0 - mpf_fee) - 1.0
            etf_net = (1.0 + year_return) * (1.0 - etf_fee) - 1.0

            # simulate monthly compounding for the upcoming year
            mpf_current = invest_one_year_with_monthly_compounding(mpf_current, mpf_monthly, mpf_net)
            etf_current = invest_one_year_with_monthly_compounding(etf_current, etf_monthly, etf_net)

            annual_returns_used.append(year_return * 100.0)  # store as percentage for reporting

    results_df = pd.DataFrame({
        'Year': years,
        'MPF Value': mpf_values,
        'ETF Value': etf_values,
        'Absolute Difference': difference_values
    })
    return results_df, annual_returns_used

# ----------------------
# Historical data fetch
# ----------------------
def get_historical_returns(ticker, years_needed):
    """
    Fetch historical annual returns for a given ETF ticker using first trading day of each year approach.
    Returns (pandas.Series of % returns in chronological order oldest->newest, error_message_or_None)
    """
    try:
        if not ticker or not isinstance(ticker, str):
            return None, "Invalid ticker"

        current_year = datetime.now().year
        start_year = current_year - years_needed - 2  # buffer
        start_date = f"{start_year}-01-01"
        end_date = f"{current_year}-12-31"

        data = yf.download(ticker, start=start_date, end=end_date, progress=False)
        if data is None or data.empty:
            return None, "No data found for this ticker"

        yearly_first = data['Close'].resample('YS').first()
        yearly_returns = yearly_first.pct_change().dropna() * 100.0  # percent

        # Select the most recent `years_needed` entries
        returns = yearly_returns.tail(years_needed)

        if len(returns) == 0:
            return None, "No complete yearly returns found"

        # Ensure chronological order (oldest -> newest)
        returns = returns.sort_index()
        if len(returns) < years_needed:
            available_years = len(returns)
            start_year_actual = returns.index[0].year if len(returns) > 0 else "N/A"
            end_year_actual = returns.index[-1].year if len(returns) > 0 else "N/A"
            return returns, f"Only {len(returns)} years available ({start_year_actual}-{end_year_actual}). Missing years will use assumed fallback return."

        return returns, None

    except Exception as e:
        return None, f"Error fetching data: {str(e)}"

# ----------------------
# Streamlit app
# ----------------------

def main():
    st.set_page_config(page_title="MPF vs ETF Simulator", layout="wide")
    st.title("MPF vs ETF Investment Simulator")
    st.markdown("Compare long-term returns of voluntary MPF contributions vs self-directed ETF investing.")

    with st.sidebar:
        st.header("Investment Parameters")
        simulation_mode = st.radio(
            "Simulation Mode",
            options=["Assumed Return", "Historical Backtest"],
        )

        monthly_contribution = st.number_input("Your Monthly Contribution (HKD)", min_value=0, value=1000, step=500)
        employer_match_amount = st.number_input("Employer Monthly Match (HKD)", min_value=0, value=100, step=100)
        if monthly_contribution > 0:
            st.caption(f"Effective match: {(employer_match_amount/monthly_contribution)*100:.1f}%")

        investment_years = st.slider("Investment Period (Years)", 1, 40, 30)

        st.subheader("Return Assumptions")
        if simulation_mode == "Assumed Return":
            annual_return = st.number_input("Expected Annual Gross Return (%)", 0.0, 20.0, value=7.0, step=0.1, format="%.1f")
            mpf_ticker, etf_tickers, fallback_return = None, [], None
        else:
            mpf_ticker = st.text_input("MPF Benchmark Ticker", value="2833.HK")
            etf_tickers = st.multiselect(
                "ETF Benchmark Tickers",
                ["VOO", "VTI", "QQQ", "2833.HK", "2800.HK", "IWDA"],
                default=["VOO"],
                max_selections=5,
                accept_new_options=True,
            )
            fallback_return = st.number_input(
                "Assumed Return if Missing Years (%)", 0.0, 20.0, value=7.0, step=0.1, format="%.1f"
            )
            annual_return = fallback_return

        mpf_fee = st.number_input("MPF Annual Fee (%)", 0.0, 5.0, value=1.0, step=0.01, format="%.2f")
        etf_fee = st.number_input("ETF Annual Fee (%)", 0.0, 5.0, value=0.5, step=0.01, format="%.2f")

    # ---- Projection ----
    params = {
    'monthly_contribution': monthly_contribution,
    'employer_match_amount': employer_match_amount,
    'investment_years': investment_years,
    'annual_return': annual_return if simulation_mode == "Assumed Return" else fallback_return,
    'mpf_fee': mpf_fee,
    'etf_fee': etf_fee,
    'simulation_mode': simulation_mode
    }


    warnings = []
    info_sentences = []

    # --- MPF projection ---
    if simulation_mode == "Historical Backtest":
        with st.spinner(f"Fetching MPF benchmark {mpf_ticker} data..."):
            mpf_hist, mpf_error = get_historical_returns(mpf_ticker, investment_years)
            if mpf_error:
                warnings.append(f"MPF {mpf_ticker}: {mpf_error}")
            mpf_results, mpf_used = calculate_projection(params, mpf_hist)
            if mpf_used:
                avg_ret = np.mean(mpf_used)
                start_y = mpf_hist.index[0].year if mpf_hist is not None and len(mpf_hist) else "?"
                end_y = mpf_hist.index[-1].year if mpf_hist is not None and len(mpf_hist) else "?"
                info_sentences.append(f"MPF {mpf_ticker}: {len(mpf_used)} years ({start_y}-{end_y}), avg {avg_ret:.1f}% p.a.")
    else:
        mpf_results, mpf_used = calculate_projection(params, None)
        info_sentences.append(f"MPF assumed fixed return {annual_return:.1f}% p.a.")

    # --- ETF projections ---
    etf_results_dict = {}
    if simulation_mode == "Historical Backtest":
        for ticker in etf_tickers:
            with st.spinner(f"Fetching {ticker} data..."):
                hist_returns, error_message = get_historical_returns(ticker, investment_years)
                if error_message:
                    warnings.append(f"{ticker}: {error_message}")
                res, used_returns = calculate_projection(params, hist_returns)
                etf_results_dict[ticker] = (res, used_returns)
                if used_returns:
                    avg_ret = np.mean(used_returns)
                    start_y = hist_returns.index[0].year if hist_returns is not None and len(hist_returns) else "?"
                    end_y = hist_returns.index[-1].year if hist_returns is not None and len(hist_returns) else "?"
                    info_sentences.append(f"{ticker}: {len(used_returns)} years ({start_y}-{end_y}), avg {avg_ret:.1f}% p.a.")
    else:
        res, _ = calculate_projection(params, None)
        etf_results_dict["ETF (assumed)"] = (res, [])
        info_sentences.append(f"ETF assumed fixed return {annual_return:.1f}% p.a.")

    # ---- Messages ----
    if warnings:
        st.warning("⚠️ " + " ".join(sorted(set(warnings))))
    if info_sentences:
        info_sentences.append(f"Monthly Investment: You {monthly_contribution:,} + Employer {employer_match_amount:,} = {monthly_contribution+employer_match_amount:,} (MPF).")
        st.info(" ".join(info_sentences))

    # ---- Metrics ----
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("MPF Final Value", f"HKD {mpf_results['MPF Value'].iloc[-1]:,.0f}")
    with col2:
        for ticker, (df, _) in etf_results_dict.items():
            st.metric(f"{ticker} Final Value", f"HKD {df['ETF Value'].iloc[-1]:,.0f}")
    with col3:
        for ticker, (df, _) in etf_results_dict.items():
            diff = abs(mpf_results['MPF Value'].iloc[-1] - df['ETF Value'].iloc[-1])
            better = "MPF" if mpf_results['MPF Value'].iloc[-1] > df['ETF Value'].iloc[-1] else ticker
            st.metric(f"Difference vs {ticker}", f"HKD {diff:,.0f}", f"Better: {better}")

    # ---- Charts ----
    log_scale = st.toggle("📊 Use Log Scale", value=False)
    st.subheader("Investment Growth Over Time")
    if log_scale:
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.semilogy(mpf_results['Year'], mpf_results['MPF Value']+1, label=f"MPF {mpf_ticker if mpf_ticker else ''}", linewidth=2)
        for ticker, (df, _) in etf_results_dict.items():
            ax.semilogy(df['Year'], df['ETF Value']+1, label=ticker, linewidth=2)
        ax.set_xlabel("Year"); ax.set_ylabel("Portfolio Value (HKD)")
        ax.legend(); ax.grid(True, which="both", ls="--", alpha=0.6)
        st.pyplot(fig)
    else:
        chart_data = mpf_results.set_index('Year')[['MPF Value']].rename(columns={'MPF Value': f"MPF {mpf_ticker if mpf_ticker else ''}"})
        for ticker, (df, _) in etf_results_dict.items():
            chart_data[ticker] = df.set_index('Year')['ETF Value']
        st.line_chart(chart_data)

    st.subheader("Value Difference Over Time (MPF - ETF)")
    diff_chart = pd.DataFrame({'Year': mpf_results['Year']}).set_index('Year')
    for ticker, (df, _) in etf_results_dict.items():
        diff_chart[f"MPF - {ticker}"] = (mpf_results['MPF Value'] - df['ETF Value'])
    st.area_chart(diff_chart)

    # ---- Data expanders ----
    if simulation_mode == "Historical Backtest":
        if mpf_used:
            with st.expander(f"MPF {mpf_ticker} Annual Returns"):
                mpf_df = pd.DataFrame({
                    'Year idx': range(1, len(mpf_used)+1),
                    'Return (%)': mpf_used
                })
                st.dataframe(mpf_df.style.format({'Return (%)':'{:.1f}%'}))
        for ticker, (_, used_returns) in etf_results_dict.items():
            if used_returns:
                with st.expander(f"{ticker} Annual Returns"):
                    returns_df = pd.DataFrame({
                        'Year idx': range(1, len(used_returns)+1),
                        'Return (%)': used_returns
                    })
                    st.dataframe(returns_df.style.format({'Return (%)':'{:.1f}%'}))

    with st.expander("Show Raw Projection Data"):
        merged = mpf_results[['Year','MPF Value']].rename(columns={'MPF Value': f"MPF {mpf_ticker if mpf_ticker else ''}"}).copy()
        for ticker, (df, _) in etf_results_dict.items():
            merged[ticker] = df['ETF Value']
        st.dataframe(merged.style.format("HKD {:,.0f}"))


if __name__ == "__main__":
    main()
