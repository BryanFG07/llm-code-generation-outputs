import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
df = pd.read_csv('kc_house_data.csv')
sns.regplot(x='sqft_above', y='price', data=df)
plt.title('Correlation between sqft_above and price')
plt.xlabel('Sqft above')
plt.ylabel('Price')
plt.show()
