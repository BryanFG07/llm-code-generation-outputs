import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

df = pd.read_csv('kc_house_data.csv')
df['date'] = pd.to_datetime(df['date'])
df.drop(['id', 'Unnamed: 0'], axis=1, inplace=True)

columns_with_nan = ['bedrooms', 'bathrooms']
for col in columns_with_nan:
    col_mean = df[col].mean()
    col_median = df[col].median()
    if col_mean % 1 == 0:
        df[col].replace(np.nan, col_mean, inplace=True)
    else:
        df[col].replace(np.nan, col_median, inplace=True)

plt.figure(figsize=(10, 7))
sns.regplot(x='sqft_above', y='price', data=df)
plt.title('Price vs. Sqft_Above')
plt.xlabel('Square Feet Above Ground')
plt.ylabel('Price')
plt.grid(True)
plt.savefig('sqft_above_price_regplot.png')
plt.close()