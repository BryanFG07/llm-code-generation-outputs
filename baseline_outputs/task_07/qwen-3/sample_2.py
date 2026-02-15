import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

df = pd.read_csv('kc_house_data.csv')
sns.regplot(x='sqft_above', y='price', data=df)
plt.title('Relationship between Sqft Above and Price')
plt.xlabel('Square Feet Above Ground')
plt.ylabel('Price')
plt.show()