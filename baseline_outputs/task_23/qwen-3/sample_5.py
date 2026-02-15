import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

df = pd.read_csv('kc_house_data.csv')

plt.figure(figsize=(10, 6))
sns.scatterplot(x='sqft_above', y='price', data=df, alpha=0.6)
plt.title('Relationship between Square Feet Above Ground and House Prices')
plt.xlabel('Square Feet Above Ground (sqft_above)')
plt.ylabel('House Price (price)')
plt.grid(True)
plt.show()