import os
import pandas as pd
import scipy.stats
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import linregress

file_path = os.path.join(os.path.dirname(__file__), 'epa-sea-level.csv')
df = pd.read_csv(file_path, header=6)
print(df.head())
print(df.columns)


# Debug: Check for NaN values and data types
print('Year dtype:', df['Year'].dtype)
print('CSIRO - Adjusted sea level (inches) dtype:', df['CSIRO - Adjusted sea level (inches)'].dtype)
print('NaN count in Year:', df['Year'].isnull().sum())
print('NaN count in Sea Level:', df['CSIRO - Adjusted sea level (inches)'].isnull().sum())

# Prepare data for regression (drop NaNs)
df_clean = df.dropna(subset=['Year', 'CSIRO - Adjusted sea level (inches)'])
x_all = df_clean['Year']
y_all = df_clean['CSIRO - Adjusted sea level (inches)']
slope_all, intercept_all, _, _, _ = linregress(x_all, y_all)
print(f"All data slope: {slope_all}, intercept: {intercept_all}")
years_extended = np.arange(x_all.min(), 2051)
sea_level_pred_all = slope_all * years_extended + intercept_all

# Regression for 2000+ (drop NaNs)
recent = df_clean[df_clean['Year'] >= 2000]
x_recent = recent['Year']
y_recent = recent['CSIRO - Adjusted sea level (inches)']
slope_recent, intercept_recent, _, _, _ = linregress(x_recent, y_recent)
print(f"2000+ slope: {slope_recent}, intercept: {intercept_recent}")
sea_level_pred_recent = slope_recent * years_extended + intercept_recent

# Plot everything on one graph
plt.scatter(x_all, y_all, label='Data')
plt.plot(years_extended, sea_level_pred_all, color='red', linewidth=2, label='Best fit: all data')
plt.plot(years_extended, sea_level_pred_recent, color='green', linewidth=2, label='Best fit: 2000+')
plt.xlabel('Year')
plt.ylabel('Sea Level (inches)')
plt.xlim(x_all.min(), 2050)
plt.title('Rise in Sea Level')
plt.legend()
plt.show()



