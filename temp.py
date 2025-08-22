import pandas as pd

# t = pd.read_pickle("output/models/poc_model.pkl")
# p = pd.read_parquet("output/predictions/predictions.parquet")
input_data_train_level = pd.read_parquet("tests/testing_data/in/train.parquet")
# input_data_train_discharge = pd.read_parquet("tests/testing_data/in/train24hr.parquet")
input_data_train = pd.read_parquet("tests/testing_data/in/train24hr_not_resc_full.parquet")
input_data_test = pd.read_parquet("tests/testing_data/in/test24hr_not_resc_full.parquet")

input_data_test_level = pd.read_parquet("tests/testing_data/in/test.parquet")
# input_data_test_discharge = pd.read_parquet("tests/testing_data/in/test24hr.parquet")




train_discharge = input_data_train_level [input_data_train_level.TYPE.isin(['DISCHARGE'])]
train_new_input = pd.concat([input_data_train, train_discharge], axis=0)


test_discharge = input_data_test_level [input_data_test_level.TYPE.isin(['DISCHARGE'])]
test_new_input = pd.concat([input_data_train, test_discharge], axis=0)


train_new_input.to_parquet("tests/testing_data/in/train24hr_not_resc_full.parquet")
test_new_input.to_parquet("tests/testing_data/in/test24hr_not_resc_full.parquet")


print("p")
