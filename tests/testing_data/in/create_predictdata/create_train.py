### file creating test and train datasets from available data
import pandas as pd

## import data from parquet file
data_concentration = pd.read_parquet(r"tests\testing_data\in\create_predictdata\darrow_concentration_prediction.parquet")
data_flow = pd.read_parquet(r"tests\testing_data\in\create_predictdata\darrow_inflow_prediction.parquet")[["TIME", "ID", "TYPE", "VALUE"]]
data_ph = pd.read_parquet(r"tests\testing_data\in\create_predictdata\darrow_ph.parquet")
data_combined = pd.concat([data_concentration, data_flow, data_ph], ignore_index=True).drop_duplicates(subset=["TIME", "ID", "TYPE"])


tags_inflow= [       
    "WDD_DARROW_TILBURG:DARROW_TENANT_PRECIPITATION_PREDICTION",
    "WDD_DARROW_TILBURG_AT2:DARROW_AERATION_T_TEMP_onl",
    "WDD_DARROW_TILBURG_INFLUENT:DARROW_INFLUENT_LIQ_LEVL_onl"
]

tags_concentration_ph = [
    "WDD_DARROW_TILBURG:DARROW_TENANT_PRECIPITATION_PREDICTION",
    "WDD_DARROW_TILBURG_INFLUENT:DARROW_INFLUENT_LIQ_PH_onl",
]

tags_concentration_nh4 = [
    "WDD_DARROW_TILBURG_INFLUENT:DARROW_INFLUENT_LIQ_COND_onl",
    "WDD_DARROW_TILBURG:DARROW_TENANT_PRECIPITATION_PREDICTION",
]

tags_concentration_cod_go = [
    "WDD_DARROW_TILBURG_INFLUENT:DARROW_INFLUENT_LIQ_COND_onl",
    "WDD_DARROW_TILBURG:DARROW_TENANT_PRECIPITATION_PREDICTION",
]
tags_concentration_tss = [
    "WDD_DARROW_TILBURG_INFLUENT:DARROW_INFLUENT_LIQ_COND_onl",
    "WDD_DARROW_TILBURG:DARROW_TENANT_PRECIPITATION_PREDICTION",
]

tags_concentration_Ntot = [
    "WDD_DARROW_TILBURG_INFLUENT:DARROW_INFLUENT_LIQ_COND_onl",
    "WDD_DARROW_TILBURG:DARROW_TENANT_PRECIPITATION_PREDICTION",
]
tags_concentration_no3 = [
    "WDD_DARROW_TILBURG_INFLUENT:DARROW_INFLUENT_LIQ_COND_onl",
    "WDD_DARROW_TILBURG:DARROW_TENANT_PRECIPITATION_PREDICTION",
]
tags_concentration_Ptot = [
    "WDD_DARROW_TILBURG_INFLUENT:DARROW_INFLUENT_LIQ_COND_onl",
    "WDD_DARROW_TILBURG:DARROW_TENANT_PRECIPITATION_PREDICTION",
]
tags_concentration_bod = [
    "WDD_DARROW_TILBURG_INFLUENT:DARROW_INFLUENT_LIQ_COND_onl",
    "WDD_DARROW_TILBURG:DARROW_TENANT_PRECIPITATION_PREDICTION",
]

# Add a column "ID_TYPE" for easier filtering
data_combined["ID_TYPE"] = data_combined["ID"] + ":" + data_combined["TYPE"]

def select_and_fill(data, tags):
    # Select only relevant rows
    selected = data[data["ID_TYPE"].isin(tags)].copy()
    # Find missing tags
    missing_tags = [tag for tag in tags if tag not in selected["ID_TYPE"].unique()]
    # For missing tags, duplicate first available tag's rows and change ID/TYPE
    if missing_tags and not selected.empty:
        first_tag = selected["ID_TYPE"].iloc[0]
        dummy_rows = selected[selected["ID_TYPE"] == first_tag].copy()
        for tag in missing_tags:
            id_part, type_part = tag.split(":")
            dummy = dummy_rows.copy()
            dummy["ID_TYPE"] = tag
            dummy["ID"] = id_part
            dummy["TYPE"] = type_part
            selected = pd.concat([selected, dummy], ignore_index=True)
    # Ensure all tags cover the same time span (start and end date)
    # Find the global min and max TIME for this selection
    if not selected.empty:
        min_time = selected["TIME"].min()
        max_time = selected["TIME"].max()
        for tag in tags:
            tag_rows = selected[selected["ID_TYPE"] == tag]
            if tag_rows.empty:
                # If tag is missing, copy from another tag
                ref_rows = selected[selected["ID_TYPE"] != tag]
                if not ref_rows.empty:
                    ref_rows = ref_rows.copy()
                    ref_rows["ID_TYPE"] = tag
                    id_part, type_part = tag.split(":")
                    ref_rows["ID"] = id_part
                    ref_rows["TYPE"] = type_part
                    selected = pd.concat([selected, ref_rows], ignore_index=True)
            else:
                tag_min = tag_rows["TIME"].min()
                tag_max = tag_rows["TIME"].max()
                # If tag does not cover full range, fill missing start/end
                freq = tag_rows["TIME"].sort_values().diff().min() or pd.Timedelta("1H")
                # Fill missing start
                if tag_min.ceil('h') > min_time.round('h'):
                    all_times = pd.date_range(start=min_time, end=tag_min, freq=freq)[:-1]
                    if not all_times.empty:
                        first_row = tag_rows.iloc[0]
                        new_rows = pd.DataFrame([first_row] * len(all_times))
                        new_rows = new_rows.reset_index(drop=True)
                        new_rows["TIME"] = all_times
                        selected = pd.concat([selected, new_rows], ignore_index=True)
                # Fill missing end
                if tag_max.floor('h') < max_time.round('h'):
                    all_times = pd.date_range(start=tag_max, end=max_time, freq=freq)[1:]
                    if not all_times.empty:
                        last_row = tag_rows.iloc[-1]
                        new_rows = pd.DataFrame([last_row] * len(all_times))
                        new_rows = new_rows.reset_index(drop=True)
                        new_rows["TIME"] = all_times
                        selected = pd.concat([selected, new_rows], ignore_index=True)
        print(f"Filled missing time ranges for tags: {tags}")


    # Ensure output has all tags in the same order as input tags
    selected["ID_TYPE"] = pd.Categorical(selected["ID_TYPE"], categories=tags, ordered=True)
    selected = selected.sort_values(["TIME", "ID_TYPE"])
    return selected.drop(columns=["ID_TYPE"])

tag_lists = {
    "inflow": tags_inflow,
    "concentration_ph": tags_concentration_ph,
    "concentration_nh4": tags_concentration_nh4,#
    # "concentration_cod_go": tags_concentration_cod_go,#
    # "concentration_tss": tags_concentration_tss,#
    # "concentration_Ntot": tags_concentration_Ntot,#
    # "concentration_no3": tags_concentration_no3,#
    # "concentration_Ptot": tags_concentration_Ptot,#
    # "concentration_bod": tags_concentration_bod,#
}

equal_list = ["concentration_nh4", "concentration_cod_go", "concentration_tss", "concentration_Ntot", "concentration_no3", "concentration_Ptot", "concentration_bod"]

for name, tags in tag_lists.items():
    if name == "inflow" or name == "concentration_ph":
        data_selected = select_and_fill(data_combined, tags)
        data_selected.to_parquet(f"tests/testing_data/in/test_{name}.parquet")

    if name == "concentration_nh4":
        data_selected = select_and_fill(data_combined, tags)
        for name in equal_list:
            data_selected.to_parquet(f"tests/testing_data/in/test_{name}.parquet")



### read some files
data = pd.read_parquet(r"tests\testing_data\in\train_block2_codp_combined.parquet")
