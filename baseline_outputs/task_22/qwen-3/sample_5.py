import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

df = pd.read_csv('kc_house_data.csv')

plt.figure(figsize=(8, 6))
sns.boxplot(x='waterfront', y='price', data=df)
plt.xlabel('Waterfront View (0 = No, 1 = Yes)')
plt.ylabel('House Price')
plt.title('House Prices by Waterfront View with Outliers Displayed')
plt.show()