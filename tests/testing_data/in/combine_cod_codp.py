import pandas as pd

# Load both Parquet files
df_feq = pd.read_parquet("test_block2_CODfeq.parquet")
df_eq = pd.read_parquet("test_block2_CODeq.parquet")

# # Identify overlapping columns
# overlap = list(set(df_feq["TYPE"].unique()) & set(df_eq["TYPE"].unique()))
#
# # Drop overlapping column(s) from one of the DataFrames (e.g., df_eq)
# df_eq_deduped = df_eq[~df_eq['TYPE'].str.contains("CODeq", na=False)]

# Concatenate along columns (axis=1)
combined_df = pd.concat([df_feq, df_eq], axis=0)

# Save the combined DataFrame to a new Parquet file
combined_df.to_parquet("test_block2_codp_combined.parquet")

# Load both Parquet files
df_feq = pd.read_parquet("train_block2_CODfeq.parquet")
df_eq = pd.read_parquet("train_block2_CODeq.parquet")

# # Identify overlapping columns
# overlap = list(set(df_feq["TYPE"].unique()) & set(df_eq["TYPE"].unique()))
#
# # Drop overlapping column(s) from one of the DataFrames (e.g., df_eq)
# df_eq_deduped = df_eq[~df_eq['TYPE'].str.contains("CODeq", na=False)]

# Concatenate along columns (axis=1)
combined_df = pd.concat([df_feq, df_eq], axis=0)

# Save the combined DataFrame to a new Parquet file
combined_df.to_parquet("train_block2_codp_combined.parquet")

