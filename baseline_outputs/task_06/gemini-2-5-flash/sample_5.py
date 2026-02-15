import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

# Load the dataset
df = pd.read_csv('kc_house_data.csv')

# Drop initial unnecessary columns
df.drop(['id', 'date', 'Unnamed: 0'], axis=1, inplace=True)

# Fill missing values in 'bedrooms' and 'bathrooms' with their respective means/medians
for column in ['bedrooms', 'bathrooms']:
    if df[column].isnull().any():
        mean_val = df[column].mean()
        if mean_val == int(mean_val):
            df[column].fillna(mean_val, inplace=True)
        else:
            median_val = df[column].median()
            df[column].fillna(median_val, inplace=True)

# Create the boxplot
plt.figure(figsize=(10, 6))
sns.boxplot(x='waterfront', y='price', data=df)
plt.title('Price Outliers for Houses with and Without Waterfront View')
plt.xlabel('Waterfront (0: No, 1: Yes)')
plt.ylabel('Price')
plt.grid(True)
plt.savefig('waterfront_price_boxplot.png')