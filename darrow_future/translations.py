MAPPING = {
    "TIME": "TIME",
    "Debietmeting_Supply screw pumping station 2": "WDD_DARROW_TILBURG_INFLUENT:DARROW_INFLUENT_LIQ_FLOW_onl", #"DARROW_VITO_PUMP:DISCHARGE", # this is sensor 1106FT01, this is in the excel-list, but does not have a unitType or UnitTag yet
    "precip": "DARROW_VITO_PUMP:PRECIPITATION",
    "rolling_precip": "DARROW_VITO_PUMP:rolling_precipitation",
    "time_of_day_sin": "time_of_day_sin",
    "day_of_week_sin": "day_of_week_sin",
    # "day_of_year_sin": "DARROW_VITO_PUMP:day_of_year_sin",
    "time_of_day_cos": "time_of_day_cos",
    "day_of_week_cos": "day_of_week_cos",
    # "day_of_year_cos": "DARROW_VITO_PUMP:day_of_year_cos",
    "dwf": "DARROW_VITO_PUMP:dwf",
    "precip_prediction": "WDD_DARROW_TILBURG:DARROW_TENANT_PRECIPITATION_PREDICTION",
    "dwf_level": "DARROW_VITO_PUMP:DWFLEVEL",
    "Niveaumeting 1 Ontvangtpunt VG1": "WDD_DARROW_TILBURG_INFLUENT:DARROW_INFLUENT_LIQ_LEVL_onl", #"DARROW_VITO_PUMP:LEVEL", # this is sensor 1106LT01, this is in the excel-list, but does not have a unitType or UnitTag yet.
    # "predict_precip_0": "DARROW_VITO_PUMP:PRECIPITATION0",
    # "predict_precip_1": "DARROW_VITO_PUMP:PRECIPITATION1",
    # "predict_precip_2": "DARROW_VITO_PUMP:PRECIPITATION2",
    # "predict_precip_3": "DARROW_VITO_PUMP:PRECIPITATION3",
    # "predict_precip_4": "DARROW_VITO_PUMP:PRECIPITATION4",
    "temp": "DARROW_VITO_PUMP:TEMPERATURE", # This needs to be the water temperature sensor closest to inlet. In the list now this seems to be 1613TT11= WDD_DARROW_TILBURG_AT2:DARROW_AERATION_T_TEMP_onl
    "pH meting _VW 1": "WDD_DARROW_TILBURG_INFLUENT:DARROW_INFLUENT_LIQ_PH_onl",
     "predict_rwzi_precip": "WDD_DARROW_TILBURG:DARROW_TENANT_PRECIPITATION_PREDICTION",
     "pred_time_of_day_sin": "pred_time_of_day_sin",
     "pred_time_of_day_cos": "pred_time_of_day_cos",
     "pred_day_of_week_sin": "pred_day_of_week_sin",
     "pred_day_of_week_cos": "pred_day_of_week_cos",
    #  "pred_holidays": "DARROW_VITO_PUMP:pred_holidays",
    #  "pred_temp": "DARROW_VITO_PUMP:pred_temp",
    "NH4": "DARROW_VITO_PUMP:NH4",# training data available in tests/testing_data (from temporary sensor)
    "Geleidsbaarheidmeting_Manifold 1": "WDD_DARROW_TILBURG_INFLUENT:DARROW_INFLUENT_LIQ_COND_onl", # = sensor 1207QT07, unittype and unittag not available yet
    "CODeq": "DARROW_VITO_PUMP:CODeq",# training data available in tests/testing_data (from temporary sensor)
    "CODfeq": "DARROW_VITO_PUMP:CODfeq", # training data available in tests/testing_data (from temporary sensor)
    "predict_precip_rhdhv_nowcast": "WDD_DARROW_TILBURG:DARROW_TENANT_PRECIPITATION_PREDICTION", # = precipitation 
    
    "DARROW_VITO_PUMP:DISCHARGE": "WDD_DARROW_TILBURG_INFLUENT:DARROW_INFLUENT_LIQ_FLOW_onl",
    "DARROW_VITO_PUMP:LEVEL": "WDD_DARROW_TILBURG_INFLUENT:DARROW_INFLUENT_LIQ_LEVL_onl",
    "DARROW_VITO_PUMP:TEMPERATURE": "WDD_DARROW_TILBURG_AT2:DARROW_AERATION_T_TEMP_onl",
    "BODeq": "DARROW_VITO_PUMP:BODeq", # training data available in tests/testing_data (from temporary sensor)
    "TSS": "DARROW_VITO_PUMP:TSS", # training data available
    "Ptotal": "DARROW_VITO_PUMP:Ptotal", # training data available
    "Ntotal": "DARROW_VITO_PUMP:Ntotal", # training data
    "NO3eq": "DARROW_VITO_PUMP:NO3eq", # training data available
}
