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

# Import libraries and modules
import pandas as pd
import numpy as np


# Instantiate the data pipelines from the financial_quant package
fred_data = fq.FredReader()
massive_data = fq.MASSIVEReader(calls_per_minute=5)
static_futures_data from fq.static_futures_data
```
---
# Step 2

## **Mark-to-Market, Margin, and. Notional Return (ESZ6)**

```py
# 1. Futures Data
df_dec_2026=massive_data.get_futures_data('ESZ6','2026-11-01', '2026-12-15')

# Daily variation in margin 50 times change in Settlement
# Settlement Price change
delta_settlement=df_dec_2026['settlement_price'].diff()

# Daily variation
delta_margin=delta_settlement*50

# Create margin DataFrame
df_margin=pd.concat([df_dec_2026['settlement_price'],delta_settlement,delta_margin],axis=1)

# Rename the columns and disply
df_margin.columns=['Settlement Price','Delta Settlement','Delta Margin']
display(df_margin)

# Show the total margin change in $
formatted_value = f"{'-' if delta_margin.sum() < 0 else ''}${abs(delta_margin.sum()):,.2f}"
display(formatted_value)
```
---


# Step 3

## **SOFR Fixing Clock, Variance Decay & Hedging Math (SR3U6)**
```py
import numpy as np
df_sofr_sep_2026=massive_data.get_futures_data('SR3U6','2026-11-01','2026-12-15')
plot_data=[df_sofr_sep_2026['volume']]
reference_start=pd.to_datetime('2026-09-16')


# 1. Calculate the raw number of days elapsed (extracting just the integer '.days')
days_elapsed = (df_sofr_sep_2026.index - reference_start).days

# 2. Apply the logic: if date is before start, 0. Otherwise, days_elapsed / 91
realized_percent = np.where(df_sofr_sep_2026.index < reference_start, 0, days_elapsed / 91)

# 3. (Optional) Assign it as a new column in your DataFrame
x_axis=realized_percent
series=['3-Month SOFR Sep 2026']
ylabel='Daily Volume'
xlabel='% Days Realized '
size=(7,5)
markers=['']*1
colors=['b']

# use nanmin and nanmax so that nan is ignogred
y_lower=np.nanmin(plot_data)-1
y_upper=np.nanmax(plot_data)+1


ylim=[y_lower,y_upper]
title='Decline In Volume And Volatility: 3-Month'
fq.one_y_axis(x_axis, plot_data, title=title, series_labels=series, xlabel=xlabel,
              y_limits=ylim,ylabel=ylabel, markers=markers,colors=colors,
              figure_size=size)
```
---
# Step 4
## **Physical Delivery & Embedded Options (ZNM6)**

```py
df_10note_dec_2026=massive_data.get_futures_data('ZNZ6','2026-11-01','2026-12-16')

# Daily variation in margin 2500 times change in Settlement
# Settlement Price change

delta_settlement=df_10note_dec_2026['settlement_price'].diff()

# Daily variation
delta_margin=delta_settlement*1000

# Create margin DataFrame
df_margin=pd.concat([df_10note_dec_2026['settlement_price'],delta_settlement,delta_margin],axis=1)

# Rename the columns and disply
df_margin.columns=['Settlement Price','Delta Settlement','Delta Margin']
display(df_margin)

# Show the total margin change in $
formatted_value = f"{'-' if delta_margin.sum() < 0 else ''}${abs(delta_margin.sum()):,.2f}"
display(formatted_value)
```

---


