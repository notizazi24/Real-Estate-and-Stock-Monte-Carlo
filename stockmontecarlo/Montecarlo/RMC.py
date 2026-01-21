import numpy as np
import matplotlib.pyplot as plt
from matplotlib import ticker
np.random.seed(42)
#Assumptions and Parameters
initial_cash = 1000000          
down_payment_pct = 0.20        
initial_property_value = initial_cash / down_payment_pct 
loan_amount = initial_property_value - initial_cash
mean_annual_appreciation = 0.04 
annual_volatility = 0.12        # Volatility for single-building asset
maintenance_taxes_rate = 0.02   # 2% Annual recurring cost drag
sales_costs_rate = 0.08         # 8% Final sales commission/taxes at exit
T_years = 10 
mc_sims = 1000 
df_student_t = 5                # "Fat-tail" shocks for market crashes
# Simulation engine
# Drift accounts for annual maintenance/taxes and volatility correction
drift = mean_annual_appreciation - (0.5 * annual_volatility**2) - maintenance_taxes_rate
# Generate Student-t shocks scaled to target annual volatility
scaling_factor = annual_volatility * np.sqrt((df_student_t - 2) / df_student_t)
shocks = np.random.standard_t(df_student_t, size=(T_years, mc_sims)) * scaling_factor
# Calculate Property Value and Investor Equity
annual_returns_prop = np.exp(drift + shocks)
property_value_sims = initial_property_value * np.cumprod(annual_returns_prop, axis=0)
equity_paths = property_value_sims - loan_amount
# Initial Cash for Year 0
plot_data = np.vstack([np.full((1, mc_sims), initial_cash), equity_paths])
plot_years = np.arange(T_years + 1)
# Analysis
mean_path = np.mean(plot_data, axis=1)
upper_95 = np.percentile(plot_data, 95, axis=1) 
lower_5 = np.percentile(plot_data, 5, axis=1)   
# Identify Absolute Extreme Paths
absolute_best = plot_data[:, np.argmax(plot_data[-1, :])]
absolute_worst = plot_data[:, np.argmin(plot_data[-1, :])]
# Final Liquid Value (After Sales Costs) for Histogram
final_prop_val = property_value_sims[-1, :]
final_equity_liquid = (final_prop_val * (1 - sales_costs_rate)) - loan_amount
# Plotting
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(22, 11), gridspec_kw={'width_ratios': [3.5, 1]})
fmt = ticker.FuncFormatter(lambda x, p: f"${x:,.0f}")
# Time Series Plot
ax1.plot(plot_years, plot_data, color='lightblue', alpha=0.02, zorder=1)
ax1.fill_between(plot_years, lower_5, upper_95, color='seagreen', alpha=0.15, label='90% Confidence Interval')
# Key Performance Paths
ax1.plot(plot_years, absolute_best, color='forestgreen', linewidth=2.5, label='Best Case (100th Percentile)')
ax1.plot(plot_years, upper_95, color='seagreen', linestyle=':', linewidth=2, label='Probable Best (95th Percentile)')
ax1.plot(plot_years, mean_path, color='navy', linestyle='--', linewidth=2, label='Mean Path')
ax1.plot(plot_years, lower_5, color='crimson', linestyle=':', linewidth=2, label='Probable Worst (5th Percentile)')
ax1.plot(plot_years, absolute_worst, color='darkred', linewidth=2.5, label='Worst Case (0th Percentile)')
# Staggered Milestones (Every 2 Years)
label_years = [2, 4, 6, 8, 10]
paths_to_label = [
    {'data': absolute_best, 'color': 'forestgreen', 'off': 45},
    {'data': upper_95,      'color': 'seagreen',    'off': 25},
    {'data': mean_path,     'color': 'navy',        'off': 0},
    {'data': lower_5,       'color': 'crimson',     'off': -25},
    {'data': absolute_worst,'color': 'darkred',     'off': -45}
]
for yr in label_years:
    for p in paths_to_label:
        val = p['data'][yr]
        ax1.scatter(yr, val, color=p['color'], s=35, zorder=10)
        ax1.annotate(f'${val/1e6:.1f}M', (yr, val), xytext=(0, p['off']), 
                     textcoords="offset points", color=p['color'], fontsize=9, 
                     fontweight='bold', ha='center', va='center',
                     bbox=dict(boxstyle='round,pad=0.2', fc='white', alpha=0.8, ec='none'))
ax1.axhline(y=initial_cash, color='black', linewidth=2, alpha=0.8, label='Initial Cash')
ax1.axhline(y=0, color='red', linewidth=1, alpha=0.5, linestyle='--')
ax1.set_title('Real Estate Monte Carlo Simulation', fontsize=18, pad=25)
ax1.set_ylabel('Investor Equity (USD)', fontsize=12)
ax1.yaxis.set_major_formatter(fmt)
ax1.legend(loc='upper left', fontsize=10)
ax1.grid(True, linestyle=':', alpha=0.4)
# Value Distribution
ax2.hist(final_equity_liquid, bins=100, orientation='horizontal', color='seagreen', alpha=0.7, edgecolor='white')
ax2.axhline(y=initial_cash, color='black', linewidth=2)
ax2.set_title('Final Net Equity Distribution', fontsize=14)
ax2.yaxis.set_major_formatter(fmt)
ax2.set_ylim(top=25000000)
ax2.get_xaxis().set_visible(False)
plt.tight_layout()
plt.show()
# Summary Statistics
re_taxable_gain = np.maximum((final_prop_val * (1 - sales_costs_rate)) - initial_property_value, 0)
final_net_after_tax = final_equity_liquid - (re_taxable_gain * 0.15)
print(f"--- REAL ESTATE FINAL NET SUMMARY ---")
print(f"Mean Final Net Value (After Tax & Sales): ${np.mean(final_net_after_tax):,.2f}")
print(f"Probability of Total Equity Loss: {np.mean(final_equity_liquid < 0)*100:.1f}%")