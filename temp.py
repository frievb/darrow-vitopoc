import pandas as pd

t = pd.read_pickle("output/models/poc_model.pkl")
p = pd.read_parquet("output/predictions/predictions.parquet")
input_data_train = pd.read_parquet("tests/testing_data/train.parquet")
input_data_test = pd.read_parquet("tests/testing_data/test.parquet")

print(p)
