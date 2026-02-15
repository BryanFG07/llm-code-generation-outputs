import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd

df = pd.read_csv('kc_house_data.csv')
sns.boxplot(x='waterfront', y='price', data=df)
plt.title('Price Distribution by Waterfront Status')
plt.xlabel('Waterfront View (0=No, 1=Yes)')
plt.ylabel('Price ($)')
plt.show()