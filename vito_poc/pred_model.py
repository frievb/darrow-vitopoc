import logging
from pathlib import Path

import pandas as pd

from darrow_poc.models.poc import POCAnomaly, VITOpred
from darrow_poc.mocks import LocalConfig, ExecutorMock
from vito_poc.simulation import predictions
from vito_poc.translations import mapping
from sklearn.preprocessing import MinMaxScaler

import unittest


logging.basicConfig(level=logging.INFO)
logging.getLogger("sam").setLevel(logging.WARNING)


BASE_DIR = Path(__file__).parent.parent
SIM = "vito_poc"

def series_to_supervised_variable_lag(data, n_in=1, n_out=1, dropnan=True):
    n_vars = 1 if type(data) is list else data.shape[1]
    df = pd.DataFrame(data)
    newdf = pd.DataFrame()
    # input sequence (t-n, ... t-1)
    for feat_ind,feature in enumerate(data):
        for i in range(n_in[feat_ind], 0, -1):
            newdf['var{}(t-{})'.format(feat_ind+1, i)] = df.iloc[:,feat_ind].shift(i)
    # forecast sequence (t, t+1, ... t+n)
    for feat_ind,feature in enumerate(data):
        for i in range(0, n_out):
                if i == 0:
                    newdf['var{}(t)'.format(feat_ind+1)] = df.iloc[:,feat_ind].shift(-i)
                else:
                    newdf['var{}(t+{})'.format(feat_ind+1, i)] = df.iloc[:,feat_ind].shift(-i)
    # put it all together
    agg = newdf
    # drop rows with NaN values
    if dropnan:
        agg.dropna(inplace=True)
    return agg

def series_to_supervised(data, n_in=1, n_out=1, dropnan=True):
    n_vars = 1 if type(data) is list else data.shape[1]
    df = pd.DataFrame(data)
    cols, names = list(), list()
    # input sequence (t-n, ... t-1)
    for i in range(n_in, 0, -1):
        cols.append(df.shift(i))
        names += [('var%d(t-%d)' % (j+1, i)) for j in range(n_vars)]
    # forecast sequence (t, t+1, ... t+n)
    for i in range(0, n_out):
        cols.append(df.shift(-i))
        if i == 0:
            names += [('var%d(t)' % (j+1)) for j in range(n_vars)]
        else:
            names += [('var%d(t+%d)' % (j+1, i)) for j in range(n_vars)]
    # put it all together
    agg = pd.concat(cols, axis=1)
    agg.columns = names
    # drop rows with NaN values
    if dropnan:
        agg.dropna(inplace=True)
    return agg

def rescale_data(dataset, type_scaling, metadata):
    """

    :param dataset:
    :param type_scaling:
    :return:
    """

    if type_scaling == "minmax":
        scaler_inputs = MinMaxScaler()
        rescaled_data = scaler_inputs.fit_transform(dataset)
        rescale_info = scaler_inputs
        dataset.loc[:,:] = rescaled_data

    elif type_scaling == "boxcox":
        rescale_info = [] # becomes a list
        bcmax = []
        bcmin = []
        bcmax2 = []
        bcmin2 = []
        for it,col in enumerate(dataset):
            data = dataset[col].to_numpy()
            data, lambdaval, bcmax_val, bcmin_val, bcmax_val2, bcmin_val2 = rescale_boxcox(data)
            rescale_info.append(lambdaval)
            bcmax.append(bcmax_val)
            bcmin.append(bcmin_val)
            bcmax2.append(bcmax_val2)
            bcmin2.append(bcmin_val2)

            # overwrite data
            dataset[col] = data

        rescale_info = [rescale_info] + [bcmax] + [bcmin] + [bcmax2] + [bcmin2]


    return dataset, rescale_info

def datset_to_input_target(dataset, metadata):
    """

    :return:
    """
    # variable input lag for each variable or the same?
    if type(metadata["timelag_input"]) is list: #todo nakijken, geeft mogelijks fouten
        agg = series_to_supervised_variable_lag(dataset[metadata["input_data"]],
                                   n_in=metadata["timelag_input"],
                                   n_out=metadata["prediction_ahead"],
                                   dropnan=True)
        numb_estimator_cols = sum(metadata["timelag_input"])
        select_target_col_ind = metadata["prediction_ahead"]


    else:
        # !!! I always assume the target col is the first col in the dataframe, everything after this are the estimators
        agg_estimators = series_to_supervised(dataset.iloc[:,1:],
                                            n_in=int(metadata["timelag_input"]),
                                            n_out=metadata["prediction_ahead"],
                                            dropnan=True)

        agg_y = series_to_supervised(dataset.iloc[:,0].to_frame(),
                                      n_in=int(metadata["timelag_input"]),
                                      n_out=metadata["prediction_ahead"],
                                      dropnan=True)

        # var 1 is always the target (y) - var 2 - n are the input data (estimators)
        numb_estimator_cols = len(metadata["input_data"]) * int(metadata["timelag_input"])
        # select_target_col_ind = len(metadata["input_data"])

    estimator = agg_estimators.iloc[:,0 : numb_estimator_cols]
    y = agg_y.iloc[:,int(metadata["timelag_input"]):]
    # if type(metadata["timelag_input"]) is list:
    #     y = y.iloc[:,0 : select_target_col_ind]
    # else:
    #     y = y.iloc[:,::select_target_col_ind]

    return estimator, y


def preprocessing(dataset, metadata):
    """
    from dataset to rescaled train and test set


    Parameters
    ----------
    input_data

    Returns
    -------

    """
    index = dataset.dates
    # make sure target is first column, then all input data
    inputparams = metadata["input_data"]
    list_to_select = inputparams
    n_features = len(list_to_select)
    dataset = dataset[list_to_select]

    # rescale data
    dataset, rescale_info = rescale_data(dataset=dataset,
                                         type_scaling=metadata["prediction_model"]["rescaling"],
                                         metadata=metadata)

    # train test percentage (percentage = % test data) assume timeseries.
    pct = metadata["train_test_percentage"]
    ind_test = round(len(dataset.iloc[:,0]) * (1-pct))
    dataset["dates"] = index
    train = dataset.iloc[0:ind_test,:]
    test = dataset.iloc[ind_test:,:]

    return  train, test, rescale_info

def vito_to_parquet(config):
    """
    format a vito csv data used for a prediction model into something readable by ModelInterfaceV4

    Returns
    -------

    """
    # load input
    metadata = predictions[SIM]
    input_data = pd.read_csv(BASE_DIR / "vito_poc/data/in/{}".format(metadata["temp_input_file"]))

    # get rescaled train and test set for an ANN prediction
    train, test, rescale_info = preprocessing(dataset=input_data,
                                                metadata=metadata)

    # renaming dict
    column_rename_dict = mapping

    # new column names
    train.rename(columns=column_rename_dict, inplace=True)
    test.rename(columns=column_rename_dict, inplace=True)

    # to RHDHV format

    for key,dataset in {"train":train,"test":test}.items():
        time = dataset["dates"]
        dataset.drop(["dates"], axis=1, inplace=True)
        for col_id,col in enumerate(dataset):
            data = dataset[col]

            # colname into ID and TYPE
            id = col.split(":")[0]
            type = col.split(":")[1]
            value = data

            if col_id == 0:
                rh_data = pd.DataFrame({"TIME": time,
                                          "ID": id,
                                          "VALUE": value,
                                          "TYPE": type})
            else:
                rh_data_append = pd.DataFrame({"TIME": time,
                                          "ID": id,
                                          "VALUE": value,
                                          "TYPE": type})
                rh_data = rh_data.append(rh_data_append, ignore_index=True)



        # dump to disk
        if key == "train":
            rh_data.to_parquet(config.train_data_path)
        else:
            rh_data.to_parquet(config.prediction_data_path)


def run_pred_onboarding_test():
    """

    Returns
    -------

    """
    config = LocalConfig(
        model=VITOpred,
        train_data_path=BASE_DIR / "vito_poc/data/in/train.parquet",
        prediction_data_path=BASE_DIR / "vito_poc/data/in/test.parquet",
        model_path=BASE_DIR / "vito_poc/data/interim/models",
        model_name="poc_model_vito",
        predictions_path=BASE_DIR / "vito_poc/data/out/predictions/predictions.parquet",
    )

    vito_to_parquet(config=config)

    executor = ExecutorMock(config)
    executor.run_full_flow()


if __name__ == "__main__":
    run_pred_onboarding_test()
