import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

# Load the dataset
df = pd.read_csv('kc_house_data.csv')

# Preprocessing steps from previous tasks
df.drop(['id', 'Unnamed: 0'], axis=1, inplace=True)
df['bedrooms'] = pd.to_numeric(df['bedrooms'], errors='coerce')
df['bathrooms'] = pd.to_numeric(df['bathrooms'], errors='coerce')

for column in df.columns:
    if df[column].isnull().any():
        if pd.api.types.is_numeric_dtype(df[column]):
            column_mean = df[column].mean()
            if column_mean == int(column_mean):
                df[column].fillna(column_mean, inplace=True)
            else:
                column_median = df[column].median()
                df[column].fillna(column_median, inplace=True)

# Create a scatter plot with a regression line
plt.figure(figsize=(10, 6))
sns.regplot(x='sqft_above', y='price', data=df, scatter_kws={'alpha':0.3})
plt.title('Relationship between Square Footage Above Ground and House Price')
plt.xlabel('Square Footage Above Ground (sqft_above)')
plt.ylabel('House Price (price)')
plt.grid(True, linestyle='--', alpha=0.7)
plt.show()