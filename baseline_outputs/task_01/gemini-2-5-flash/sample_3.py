import pandas as pd

# Load the dataset (assuming it's already loaded in the environment or re-load it if necessary for a self-contained script)
df = pd.read_csv('kc_house_data.csv')

# Show the data types of each column
print(df.dtypes)