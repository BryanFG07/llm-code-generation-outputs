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

# Create a box plot to visualize outliers in price based on waterfront view
plt.figure(figsize=(8, 6))
sns.boxplot(x='waterfront', y='price', data=df)
plt.title('Price Distribution by Waterfront View')
plt.xlabel('Waterfront View (0 = No, 1 = Yes)')
plt.ylabel('Price')
plt.xticks([0, 1], ['No Waterfront', 'Waterfront'])
plt.show()