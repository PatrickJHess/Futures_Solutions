# **Solution Capstone Data Pipeline**

# Step 1
## **Imports and Instantiations**
* **Get `financial_quant`**  
* **Import needed libraries and modules**  
* **Instantiate FredReader, MASSIVEReader, and static_futures_data**
```py
# Use Python's built-in urllib to fetch the remote setup script
import urllib.request

# Download, decode, and execute the updater script directly from GitHub
updater_url = "https://raw.githubusercontent.com/PatrickJHess/quant_repo/master/fq_updater.py"
exec(urllib.request.urlopen(updater_url).read().decode('utf-8'))

# Run the installer/updater function and alias the package as 'fq'
fq = import_financial_quant()

import pandas as pd
import numpy as np

# Instantiate the data pipelines from the financial_quant package
fred_data = fq.FredReader()

# Respect Massive free-tier rate limit
massive_data = fq.MASSIVEReader(calls_per_minute=5)
static_futures_data=fq.static_futures_data
```
---
# Step 2
## Required Function

```py
def forward_curve(df,start,end):

  # [Equation] R^{forward}_t = (100 - Settlement_t) / 100
  df['Accrued'] = (100-df['settlement_price'])/100

  # [Variables] T - t: Total days in the calculation period
  total_days=(pd.Timestamp(end)-pd.Timestamp(start)).days

  # Align future and SOFR data
  df_forward=pd.concat([df['Accrued'],sofr_index],axis=1,join='inner')
  df_forward.columns=['Accrued','SOFR_Index']

  # Calculate implied forward rates
  # 1. Safely calculate T-t-n (days remaining) as a numpy array
  days_remaining = (pd.Timestamp(end) - df_forward.index).days

  # 2. Define the rate calculation masks
  # [Theory] See "Handling Reference Period Transitions" -routing data for n <= 0 and n > 0
  base_rate_mask = df_forward.index <= pd.Timestamp(start)
  implied_rate_mask = df_forward.index > pd.Timestamp(start)

  # 3. Assign the pre-reference period rates (base rate)
  # [Theory] On or before Day 0, the forward rate is the implied futures rate.
  # (Note: At exactly Day 0, the complex formula mathematically collapses to this same result).
  df_forward.loc[base_rate_mask, 'SOFR_Index_Ratio'] = 1
  df_forward.loc[base_rate_mask, 'Forward Rate'] = df_forward['Accrued']

  # 4. Combine 'refer_period' with the 'days_remaining >= 1' check to prevent division by zero
  # # [Theory] See "A Mask to Handle Division by Zero" text block
  valid_calc_mask = implied_rate_mask & (days_remaining >= 1)

  # 5. Apply your complex ratio math cleanly using the combined mask
  # [Formula] Calculates the (SOFR Index_t / SOFR Index_t+n) fraction
  df_forward.loc[implied_rate_mask,'SOFR_Index_Ratio']=df_forward['SOFR_Index'][start]/df_forward['SOFR_Index']

  # [Equation] Rearranged algebra for R^{forward}_{t+n}:
  # R_forward = ((1 + R_futures * (T-t)/360) * Index_Ratio - 1) * (360 / (T-t-n))
  df_forward.loc[valid_calc_mask, 'Forward Rate'] = (
      (
          (1 + df_forward.loc[valid_calc_mask, 'Accrued'] * total_days / 360)
          * df_forward.loc[valid_calc_mask, 'SOFR_Index_Ratio'] - 1
      )
      * (360 / days_remaining[valid_calc_mask])
  )

  return df_forward
```
---
---
# Step 3
## Get and Organize Data
```py
# 1. Set the Timeframe
# [Theory] t = September 11 (Roll date, 8 days prior)
# [Theory] T = December 17 (Final daily settle prior to Friday AM expiration)
start_date = '2026-09-11'
end_date = '2026-09-17'

# 2. Fetch the Raw Data
# FRED Data
# [Variables] SP500 closing price and SOFR Index
sp_500=fred_data.get_series(['SP500'],start_date=start_date,end_date=end_date)
sofr_index=fred_data.get_series(['SOFRINDEX'],start_date=start_date,end_date=end_date)

# MASSIVE Data
# [Variables] SR3U6 (for R^futures), ESZ6 (for F)
df_sofr_sep= massive_data.get_futures_data('SR3U6', start_date, end_date)
df_sp500_dec = massive_data.get_futures_data('ESZ6', start_date, end_date)

# Static Data
# FV(DIV_t,T)
dividend_data = static_futures_data('SP_Quarterly_Dividends',
                                    start_date=start_date,end_date=end_date)

# [Data Pipeline] Convert string index to DatetimeIndex to align dates across SOFR and Futures DataFrames
dividend_data.index = pd.to_datetime(dividend_data.index)

# 3. Confirm downloads
display(sp_500.iloc[-10:-4])
display(sofr_index.iloc[-10:-4])
display(df_sofr_sep.iloc[-10:-4])
display(df_sp500_dec.iloc[-10:-4])
display(dividend_data.iloc[-10:-4])

## Required Functions
```py
# Re-index both futures contracts to their official CME settlement date ('session_end_date')
# so holiday sessions (such as Labor Day) align cleanly before joining with external series
df_sp500_dec_aligned = fq.futures_session_end_index(df_sp500_dec)
df_sofr_sep_aligned = fq.futures_session_end_index(df_sofr_sep)

# Inspect a slice of rows around the holiday window to verify the DatetimeIndex alignment
display(df_sp500_dec_aligned.iloc[-10:-4])
display(df_sofr_sep_aligned.iloc[-10:-4])
```
```py
# 1. Calculate forward rates
# [Theory] Execute forward_curve to generate R^{forward}_{t+n} for the interest rate leg.
# [Equation] Calculates R^forward_{t+n} using the derived formula:
# R_forward = ((1 + R_futures * (T-t)/360) * (Index_t / Index_t+n) - 1) * (360 / (T-t-n))

df0=df_sofr_sep.set_index(['session_end_date'])
df0.index = pd.to_datetime(df0.index)
df_forward = forward_curve(df0,start_date,end_date)

# Copy the data for December 15
last_row = df_forward.iloc[-1]
last_date = df_forward.index[-1]

# Add December 16, 17, and 18
last_date = pd.Timestamp(last_date)

next_date_1 = last_date + pd.DateOffset(days=1)  # 2026-12-16
next_date_2 = last_date + pd.DateOffset(days=2)  # 2026-12-17
next_date_3 = last_date + pd.DateOffset(days=3)  # 2026-12-18

# Create a DataFrame from the new rows
new_rows = pd.DataFrame([last_row.values, last_row.values,last_row.values],
                        columns=df_forward.columns,
                        index=[next_date_1, next_date_2,next_date_3])

# A simple `concat` appends the rows
df_forward = pd.concat([df_forward, new_rows])

# 2. Merge and Align
# [Theory] Frictionless market alignment: join='inner' aligns data when markets are not.
# It enforces strict timeline alignment (e.g., dropping mismatched bank/bond vs. equity holidays),
# keeping only days where we have actionable closing prices across all markets.
df1=df_sp500_dec.set_index(['session_end_date'])
df1.index = pd.to_datetime(df1.index)
df = pd.concat([sp_500, sofr_index,df_forward,df1,dividend_data],
               axis=1, join='inner').dropna()


# 3. Clean and Isolate
# [Theory] Rename columns for clarity and isolate core variables into a pristine DataFrame.
df.rename(columns={'SP500': 'Spot',
                   'S&P 500 Dividend Points Index (Quarterly)':'Q_Dividends',
                   'settlement_price':'Futures'},
           inplace=True)

# [Pandas Pro-Tip] Isolate our variables into a clean DataFrame using .copy()
# This explicitly prevents SettingWithCopyWarnings when calculating basis later.
market_data = df[['Futures', 'Spot', 'Forward Rate','Q_Dividends']].copy()

# [Theory] Document that dividends are reset to zero at the contract expiration.
display(market_data.head(7))
display(market_data.tail(10))
```
---
---
# Step 4
## Compute Daily Dividend FV and Implied Repo Rates
```py
# 1. Define the reset mask to isolate the quarterly expiration date
# This pinpoints the exact day the cumulative dividend index resets
reset_mask = market_data.index == pd.Timestamp('2026-09-16')

# 2. Extract discrete daily dividends using safe conditional logic
# np.where(condition, value_if_true, value_if_false)
div_col=market_data['Q_Dividends']
market_data['Daily_Dividend'] = np.where(
    reset_mask,
    div_col,       # TRUE (Reset Date): Keep the raw starting value to avoid a massive negative artifact
    div_col.diff() # FALSE (Normal Day): Subtract yesterday's total from today's to get the daily cash flow
)
# 3. Model the ex-date to pay-date delay
# Add a standard 3-week (21 day) lag to calculate when the cash actually arrives
market_data['Pay Date']=market_data.index+pd.DateOffset(days=21)

# 4. Verify the transformation
print("--- Data on the Reset Date ---")
display(market_data[reset_mask])

print("\n--- Start of DataFrame ---")
display(market_data.head())

print("\n--- End of DataFrame ---")
display(market_data.tail())
```
```py
```py
# Create an empty dictionary to store our daily totals
daily_fv_totals = {}
expiration_date = pd.to_datetime('2026-12-18')

# Walk through each day in our market data
for current_date in market_data.index:

    # 1. Lock in the Daily Rate
    current_rate = market_data.loc[current_date, 'Forward Rate']

    # 2. Filter the Remaining Dividends (ex_date on or after today)
    remaining_divs = market_data[market_data.index > current_date].copy()

    # If no dividends remain in the quarter, the value is zero
    if remaining_divs.empty:
        daily_fv_totals[current_date] = 0
        continue

    remaining_divs['applied_rate'] = current_rate

    # Use the .dt accessor to extract the days from the Timedelta Series
    remaining_divs['days_to_expiration'] = (expiration_date - remaining_divs['Pay Date']).dt.days

    # 3. Calculate the Future Value of the pool using TODAY'S rate
    # 💡 Notice our mathematical freebie is still at work!
    # Negative days_to_expiration will automatically discount the late payments.
    remaining_divs['fv'] = remaining_divs['Daily_Dividend'] * (
        1 + remaining_divs['applied_rate'] * (remaining_divs['days_to_expiration'] / 360)
    )

    # 4. Sum and Store the total for this specific date
    daily_fv_totals[current_date] = remaining_divs['fv'].sum()

# Add this perfect daily calculation back into our main market data
market_data['FV_Dividends'] = pd.Series(daily_fv_totals)

# Display the results
print("--- Daily Expected Future Value of Dividends ---")
display(market_data[['Spot', 'Futures', 'Forward Rate','Daily_Dividend','Pay Date', 'FV_Dividends']].tail(10))
```
```py
# 1. Calculate the days to expiration for the actual futures contract
expiration_date = pd.to_datetime('2026-12-18')
market_data['days_to_expiration'] = (expiration_date - market_data.index).days

# 🛑 Safety Check: Avoid dividing by zero!
# As we approach expiration day, days_to_expiration hits zero.
# We only calculate IRR for days strictly before expiration.
pricing_days = market_data['days_to_expiration'] > 0

# 2. Calculate the Implied Repo Rate using our formula
market_data.loc[pricing_days, 'Implied Repo Rate'] = (
    (
        (market_data['Futures'] + market_data['FV_Dividends']) / market_data['Spot']
    ) - 1
) * (360 / market_data['days_to_expiration'])

# 3. Clean up the view to compare the Implied Rate vs the Actual Market Rate
final_columns = ['Spot', 'Futures', 'FV_Dividends', 'Forward Rate', 'Implied Repo Rate']

print("--- Final Implied Repo Rate vs. Foward SOFR ---")
display(market_data.loc[pricing_days, final_columns].dropna())
```
---
---
# Step 5
## Define Arbitrage Bands
```py
sofr_rate=market_data['Forward Rate']
upper_band=sofr_rate+0.006+0.0005*360/market_data['days_to_expiration']
lower_band=sofr_rate-0.0045-0.0005*360/market_data['days_to_expiration']
```
# Step 6
## Visualize the Arbitrage Corridor
```py
# 1. Define data to be plotted
plot_data=[market_data['Forward Rate']*100,
           market_data['Implied Repo Rate']*100,
           upper_band*100,
           lower_band*100]

# 2. Define the series
series=['Forward Rate',
        'Implied Repo Rate',
        'Upper Band',
        'Lower Band']

# 3. x_axis dates
x_axis=market_data.index

size=(7,5)
markers=['']*4
colors=['b','g','r','c']

# use nanmin and nanmax so that nan is ignogred
y_lower=np.nanmin(plot_data)-1
y_upper=np.nanmax(plot_data)+1


ylim=[0,5.5]
title='Forward SOFR vs. Implied Repo Rate: September 2026 E-mini S&P 500 Contract'
xlabel='Trading Date'
ylabel='Annualized Rate (%)'
_=fq.one_y_axis(x_axis, plot_data, title=title, series_labels=series, xlabel=xlabel,
              y_limits=ylim,ylabel=ylabel, markers=markers,colors=colors,
              figure_size=size)
```



