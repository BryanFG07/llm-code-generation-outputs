import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Load the dataset
df = pd.read_csv('kc_house_data.csv')

# Create a scatter plot with a regression line
plt.figure(figsize=(10, 6))
sns.regplot(x='sqft_above', y='price', data=df, scatter_kws={'alpha':0.6}, line_kws={'color':'red'})
plt.title('Relationship between Square Footage Above Ground and House Price')
plt.xlabel('Square Footage Above Ground (sqft_above)')
plt.ylabel('House Price (price)')
plt.grid(axis='both', linestyle='--', alpha=0.7)
plt.savefig('sqft_above_price_scatter.png')