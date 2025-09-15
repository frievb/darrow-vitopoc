# Changelog

## Version 0.0.9
- proper testing data added
- sin and cos time series based on day of week and week of year constructed in prediction method
- resampling to hourly data added for prediction method
- fix some naming issues in prediction method - minor change needed in training to avoid issue in prediction
- plotting in predict method discarded, still possible in new method check_predictions
- future_other_metamodel: ensured correct training data used for each individual method 

## Version 0.0.8

- Renamed all the darrow-vitopoc mentions. 
- Renamed models for clarity.
- Removed linting pipeline. 
- Added some unit tags for InflowLevel and CODP. 
- Added time index to NH4 model.
- Fixed prediction output format.

## Version 0.0.7

- test_interface for all 4 model structures
- tags in flow model adapted to tags in Haskoning infrastructure (as much as possible)
- circumvent potential creation of nans in dataframe to output
- fix train and test data for flow model
- requirements file adapted: necessary package versions added

## Version 0.0.6

- Extend to 24 hour predictions, not just 12 hours.

## Version 0.0.5

- add pre-commit-config.yaml.
- resolve conflicts with `master`.
- add `PRECIPITATION_FORECAST` to `get_data_config_template`.

## Version 0.0.4

- adjust testing data by removing processed data
- add `"INSERTION_TIMESTAMP"` to mock data and filter it out in `preprocess`
- make sure `performance_value` in `train` method is a `float`
- reduced number of epochs of model to `50` for testing purposes
- add linting and testing github actions pipeline `validate_pipeline.yml`
- add `max_lookback` to `DataLabelConfigTemplate` (other infra does not predict ahead).
- add `predict_ahead_hours` attribute to `load` method (needed for making predictions when using forecasting model).

## Version 0.0.3

- add build pipeline for package and upload to darrow artifacts feed

## Version 0.0.2

- Remove `darrow-poc` code
- Refactor tests
- Update `requirements.txt`
- Update `README.md`

## Version 0.0.1

Initial version of `vito-poc`. Works with Mock-executors and passes `isinstance` check with `ModelInterfaceV4`.
