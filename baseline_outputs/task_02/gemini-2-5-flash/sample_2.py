import pandas as pd

# Load the dataset (assuming it's already loaded in the environment or needs to be reloaded)
df = pd.read_csv('kc_house_data.csv')

# Get the statistical summary
print(df.describe().to_markdown(numalign="left", stralign="left"))