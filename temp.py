import pandas as pd 

t = pd.read_pickle("output/models/poc_model.pkl")
p = pd.read_parquet("output/predictions/predictions.parquet")

print(p)