import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

df = pd.read_csv('kc_house_data.csv')

df.drop(['id', 'Unnamed: 0'], axis=1, inplace=True)

for column in df.columns:
    if df[column].isnull().any():
        mean_val = df[column].mean()
        if mean_val == int(mean_val):
            df[column].fillna(mean_val, inplace=True)
        else:
            median_val = df[column].median()
            df[column].fillna(median_val, inplace=True)

plt.figure(figsize=(10, 6))
sns.scatterplot(x='sqft_above', y='price', data=df)
plt.title('Relationship between Sqft_Above and Price')
plt.xlabel('Square Feet Above Ground (sqft_above)')
plt.ylabel('Price')
plt.grid(True)
plt.savefig('sqft_above_price_scatter.png')

correlation = df['sqft_above'].corr(df['price'])
print(f"Pearson correlation between sqft_above and price: {correlation}")