import pandas as pd

def load_csv(file_path):
    df = pd.read_csv(file_path)
    return df
data = load_csv('sample_heart_rate.csv')
print("Loaded CSV data:")
print(data)
print(data.head())
print(data.describe())
print(data.info())
print(data['heart_rate_bpm'].value_counts().sort_index())
