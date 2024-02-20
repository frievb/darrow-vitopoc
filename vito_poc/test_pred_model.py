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
                rh_data = pd.DataFrame({"TIME": pd.to_datetime(time),
                                          "ID": id,
                                          "VALUE": value,
                                          "TYPE": type})
            else:
                rh_data_append = pd.DataFrame({"TIME": pd.to_datetime(time),
                                          "ID": id,
                                          "VALUE": value,
                                          "TYPE": type})
                rh_data = rh_data.append(rh_data_append, ignore_index=True)



        # dump to disk
        if key == "train":
            rh_data.to_parquet(config.train_data_path)
        else:
            rh_data.to_parquet(config.prediction_data_path)


class TestModelWithLocalExecutor(unittest.TestCase):

    def run_pred_onboarding_test(self):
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
        assert True


if __name__ == "__main__":
    unittest.main()