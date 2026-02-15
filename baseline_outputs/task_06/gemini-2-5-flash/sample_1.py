import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

df = pd.read_csv('kc_house_data.csv')
df['date'] = pd.to_datetime(df['date'])
df.drop(['id', 'Unnamed: 0'], axis=1, inplace=True)

# Impute missing values as done in Task 4
columns_with_nan = ['bedrooms', 'bathrooms']
for col in columns_with_nan:
    col_mean = df[col].mean()
    col_median = df[col].median()
    if col_mean % 1 == 0:
        df[col].replace(np.nan, col_mean, inplace=True)
    else:
        df[col].replace(np.nan, col_median, inplace=True)

# Create boxplot for price vs waterfront
plt.figure(figsize=(8, 6))
sns.boxplot(x='waterfront', y='price', data=df)
plt.title('Price Distribution by Waterfront View')
plt.xlabel('Waterfront View (0 = No, 1 = Yes)')
plt.ylabel('Price')
plt.savefig('waterfront_price_boxplot.png')
plt.close()

# Calculate outliers for each group
outliers_count = {}
for waterfront_val in df['waterfront'].unique():
    subset = df[df['waterfront'] == waterfront_val]['price']
    Q1 = subset.quantile(0.25)
    Q3 = subset.quantile(0.75)
    IQR = Q3 - Q1
    upper_bound = Q3 + 1.5 * IQR
    lower_bound = Q1 - 1.5 * IQR

    outliers = subset[(subset < lower_bound) | (subset > upper_bound)]
    outliers_count[waterfront_val] = len(outliers)

print(f"Number of outliers for Waterfront = 0: {outliers_count.get(0, 0)}")
print(f"Number of outliers for Waterfront = 1: {outliers_count.get(1, 0)}")