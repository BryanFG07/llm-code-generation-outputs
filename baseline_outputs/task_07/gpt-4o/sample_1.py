import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

df = pd.read_csv('kc_house_data.csv')
sns.regplot(x='sqft_above', y='price', data=df)
plt.show()