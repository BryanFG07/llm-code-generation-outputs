import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Load the dataset
df = pd.read_csv('kc_house_data.csv')

# Create a box plot to visualize price distribution for waterfront vs. non-waterfront homes
plt.figure(figsize=(10, 6))
sns.boxplot(x='waterfront', y='price', data=df)
plt.title('Price Distribution by Waterfront View')
plt.xlabel('Waterfront View (0: No, 1: Yes)')
plt.ylabel('Price')
plt.xticks(ticks=[0, 1], labels=['No Waterfront', 'Waterfront'])
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.savefig('waterfront_price_boxplot.png')