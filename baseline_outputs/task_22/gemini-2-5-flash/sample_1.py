import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

pd.set_option('display.max_rows', None)
pd.set_option('display.max_columns', None)

df = pd.read_csv('kc_house_data.csv')

df.drop(['id', 'Unnamed: 0'], axis=1, inplace=True)

for column in df.select_dtypes(exclude='object'):
    mean_val = df[column].mean()
    replacement_value = mean_val if pd.isna(mean_val) or mean_val == int(mean_val) else df[column].median()
    df[column].fillna(replacement_value, inplace=True)

plt.figure(figsize=(8, 6))
sns.boxplot(x='waterfront', y='price', data=df)
plt.title('Price Distribution by Waterfront View')
plt.xlabel('Waterfront View (0: No, 1: Yes)')
plt.ylabel('Price')
plt.xticks(ticks=[0, 1], labels=['No Waterfront', 'Waterfront'])
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.savefig('waterfront_price_boxplot.png')
plt.close()