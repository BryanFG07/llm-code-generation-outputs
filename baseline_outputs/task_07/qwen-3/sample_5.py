import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

df = pd.read_csv('kc_house_data.csv')
sns.regplot(x='sqft_above', y='price', data=df, scatter_kws={'alpha':0.6})
plt.title('Regression Plot of Price vs Sqft Above')
plt.xlabel('Sqft Above')
plt.ylabel('Price')
plt.show()