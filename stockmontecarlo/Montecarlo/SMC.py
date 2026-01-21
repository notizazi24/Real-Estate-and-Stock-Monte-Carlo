import numpy as np
import matplotlib.pyplot as plt
from matplotlib import ticker
from scipy.stats import t
np.random.seed(42)
#Assumptions and Parameters
initial_investment = 1000000
target_weights = np.array([0.5, 0.5]) # 50% SPY, 50% QQQ
expense_ratio = 0.00145               # 0.145% annual drag
df_fat_tails = 5                      # Student-t Degrees of Freedom
mc_sims = 1000
T_years = 10
T_days = T_years * 252
# Daily Stats
mu = np.array([0.00045, 0.0006])
vol = np.array([0.010, 0.015])
corr_val = 0.8
cov_matrix = np.array([[vol[0]**2, corr_val*vol[0]*vol[1]],
                       [corr_val*vol[0]*vol[1], vol[1]**2]])
L = np.linalg.cholesky(cov_matrix)
#Simulation engine
portfolio_paths = np.zeros((T_days + 1, mc_sims))
portfolio_paths[0, :] = initial_investment
for s in range(mc_sims):
    # Generate Student-t shocks for "Fat Tails"
    shocks = t.rvs(df_fat_tails, size=(T_days, 2))
    daily_ret_raw = mu + (shocks @ L.T)
    current_assets = initial_investment * target_weights
    path = [initial_investment]
    for d in range(T_days):
        current_assets *= (1 + daily_ret_raw[d] - (expense_ratio/252))
        # Annual Rebalancing
        if (d + 1) % 252 == 0:
            total_val = np.sum(current_assets)
            current_assets = total_val * target_weights
        path.append(np.sum(current_assets))
    portfolio_paths[:, s] = path
#Analysis
plot_years = np.linspace(0, T_years, T_days + 1)
mean_path = np.mean(portfolio_paths, axis=1)
upper_95 = np.percentile(portfolio_paths, 95, axis=1)
lower_5 = np.percentile(portfolio_paths, 5, axis=1)
# Identify Extreme Paths
absolute_best = portfolio_paths[:, np.argmax(portfolio_paths[-1, :])]
absolute_worst = portfolio_paths[:, np.argmin(portfolio_paths[-1, :])]
# Final Value for Histogram (After 15% CGT on profit)
final_gross = portfolio_paths[-1, :]
stock_gains = np.maximum(final_gross - initial_investment, 0)
final_net_stock = final_gross - (stock_gains * 0.15)
# Plotting
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(22, 11), gridspec_kw={'width_ratios': [3.5, 1]})
fmt = ticker.FuncFormatter(lambda x, p: f"${x:,.0f}")
#Time Series Plot
ax1.plot(plot_years, portfolio_paths, color='lightblue', alpha=0.01, zorder=1)
ax1.fill_between(plot_years, lower_5, upper_95, color='royalblue', alpha=0.15, label='90% Confidence Interval')
# Key Performance Paths
ax1.plot(plot_years, absolute_best, color='forestgreen', linewidth=2.5, label='Best Case (100th Percentile)')
ax1.plot(plot_years, upper_95, color='royalblue', linestyle=':', linewidth=2, label='Probable Best (95th Percentile)')
ax1.plot(plot_years, mean_path, color='navy', linestyle='--', linewidth=2, label='Mean Path')
ax1.plot(plot_years, lower_5, color='crimson', linestyle=':', linewidth=2, label='Probable Worst (5th Percentile)')
ax1.plot(plot_years, absolute_worst, color='darkred', linewidth=2.5, label='Worst Case (0th Percentile)')
#Milestones (Every 2 Years)
label_days = [252*2, 252*4, 252*6, 252*8, 252*10]
paths_to_label = [
    {'data': absolute_best, 'color': 'forestgreen', 'off': 45},
    {'data': upper_95,      'color': 'royalblue',   'off': 25},
    {'data': mean_path,     'color': 'navy',        'off': 0},
    {'data': lower_5,       'color': 'crimson',     'off': -25},
    {'data': absolute_worst,'color': 'darkred',     'off': -45}
]
for day in label_days:
    year = day / 252
    for p in paths_to_label:
        val = p['data'][int(day)]
        ax1.scatter(year, val, color=p['color'], s=35, zorder=10)
        ax1.annotate(f'${val/1e6:.1f}M', (year, val), xytext=(0, p['off']), 
                     textcoords="offset points", color=p['color'], fontsize=9, 
                     fontweight='bold', ha='center', va='center',
                     bbox=dict(boxstyle='round,pad=0.2', fc='white', alpha=0.8, ec='none'))
ax1.axhline(y=initial_investment, color='black', linewidth=2, alpha=0.8, label='Initial Investment')
ax1.set_title('Stock Portfolio Monte Carlo', fontsize=18, pad=25)
ax1.set_ylabel('Portfolio Value (USD)', fontsize=12)
ax1.yaxis.set_major_formatter(fmt)
ax1.legend(loc='upper left', fontsize=10)
ax1.grid(True, linestyle=':', alpha=0.4)
# Value Distribution Plot
ax2.hist(final_net_stock, bins=100, orientation='horizontal', color='royalblue', alpha=0.7, edgecolor='white')
ax2.axhline(y=initial_investment, color='black', linewidth=2)
ax2.set_title('Final Net Value Distribution', fontsize=14)
ax2.yaxis.set_major_formatter(fmt)
ax2.set_ylim(top=20000000) 
ax2.get_xaxis().set_visible(False)
plt.tight_layout()
plt.show()
# Summary Statistics
print(f"--- STOCK PORTFOLIO FINAL NET SUMMARY ---")
print(f"Mean Final Net Value (After 15% Tax): ${np.mean(final_net_stock):,.2f}")
print(f"Probability of Principal Loss: {np.mean(final_net_stock < initial_investment)*100:.1f}%")