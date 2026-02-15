import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

df = pd.read_csv("kc_house_data.csv")
df.drop(['id', 'Unnamed: 0'], axis=1, inplace=True)

sns.regplot(x='sqft_above', y='price', data=df, line_kws={'color': 'red'})
plt.show()