import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

# Load the dataset
df = pd.read_csv('kc_house_data.csv')

# Remove the columns 'id' and 'Unnamed: 0' from axis 1, modifying the original dataframe directly
df.drop(['id', 'Unnamed: 0'], axis=1, inplace=True)

# Iterate through each column to replace missing values (from previous tasks)
for column in df.columns:
    if df[column].isnull().any():
        mean_value = df[column].mean()
        if mean_value == int(mean_value):
            df[column].fillna(mean_value, inplace=True)
        else:
            median_value = df[column].median()
            df[column].fillna(median_value, inplace=True)

# Create a scatter plot with a regression line
plt.figure(figsize=(10, 7))
sns.regplot(x='sqft_above', y='price', data=df, scatter_kws={'alpha':0.6}, line_kws={'color':'red'})
plt.title('Relationship Between Square Footage Above Ground and House Price')
plt.xlabel('Square Footage Above Ground (sqft_above)')
plt.ylabel('Price')
plt.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()
plt.savefig('sqft_above_price_scatter.png')
plt.close()