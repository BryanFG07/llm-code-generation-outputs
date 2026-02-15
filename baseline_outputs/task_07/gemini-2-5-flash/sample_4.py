import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

# Load the dataset
df = pd.read_csv('kc_house_data.csv')

# Drop columns 'id' and 'Unnamed: 0' to maintain DataFrame state
df.drop(['id', 'Unnamed: 0'], axis=1, inplace=True)

# Replace missing values for 'bedrooms' and 'bathrooms' to maintain DataFrame state
for column in df.columns:
    if pd.api.types.is_numeric_dtype(df[column]) and df[column].isnull().any():
        mean_val = df[column].mean()
        if float(mean_val).is_integer():
            df[column].replace(np.nan, mean_val, inplace=True)
        else:
            median_val = df[column].median()
            df[column].replace(np.nan, median_val, inplace=True)

# Create the regression plot
plt.figure(figsize=(10, 7))
sns.regplot(x='sqft_above', y='price', data=df)
plt.title('Correlation between sqft_above and Price')
plt.xlabel('Square Feet Above Ground')
plt.ylabel('Price')
plt.tight_layout()
plt.savefig('sqft_above_price_regplot.png')
plt.close()