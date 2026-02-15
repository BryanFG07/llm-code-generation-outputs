import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

df = pd.read_csv('kc_house_data.csv')

plt.figure(figsize=(10, 6))
sns.boxplot(x='waterfront', y='price', data=df)
plt.title('Price Distribution by Waterfront Status')
plt.xlabel('Waterfront View (0=No, 1=Yes)')
plt.ylabel('Price ($)')
plt.show()

waterfront_stats = df.groupby('waterfront')['price'].describe()
print(waterfront_stats)