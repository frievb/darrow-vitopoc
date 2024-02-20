from os import PathLike
import os
from pathlib import Path
import datetime
import random

import dill as pickle
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from sklearn.metrics import mean_squared_error

from twinn_ml_interface.input_data import InputData
from twinn_ml_interface.interface import ModelInterfaceV4
from twinn_ml_interface.objectmodels import (
    Configuration,
    DataLabelConfigTemplate,
    DataLevel,
    MetaDataLogger,
    ModelCategory,
    PredictionType,
    Tag,
    TrainWindowSizePriority,
    UnitTagTemplate,
    UnitTag,
    Unit,
    WindowViability,
)

import keras
from tensorflow.keras import regularizers
from keras.models import Sequential # for assembling a Neural Network model
from keras.layers import Dense # adding layers to the Neural Network model
from keras.layers import LSTM
from vito_poc.simulation import predictions
from vito_poc.translations import mapping
SIM = "vito_poc"


from .anomaly_detection import get_anomalies
from .validation_model import ValidationModel


class POCAnomaly:
    model_type_name: str = "pocanomaly"
    # Model category is based on the output of the model.
    model_category: ModelCategory = ModelCategory.ANOMALY
    # Features used to train the model. If not supplied, equal to get_data_config_template().
    base_features: dict[DataLevel, list[UnitTag]] | None = None
    # This is only needed when get_target_template returns UnitTagTemplate
    target: UnitTag | None = None

    def __init__(self, target: UnitTag):
        self.target = target

    @staticmethod
    def get_target_template() -> UnitTagTemplate | UnitTag:
        """Get the UnitTag that will be the target of the model.

        Returns:
            UnitTagTemplate | UnitTag: The unit tag of the model target,
            either as template or as literal.
        """
        return UnitTag(Unit("STAH", "DISCHARGE_STATION", True), Tag("DISCHARGE"))

    @staticmethod
    def get_data_config_template() -> list[DataLabelConfigTemplate] | list[UnitTag]:
        """The specification of data needed to train and predict with the model.

        NOTE:
        Using DataLabelConfigTemplate is more complicated, but allows refering to relative relationships
        between units (e.g. selecting all children of the target). Specifying UnitTags directly is simpler,
        but requires you to know the exact units necessary for the model.

        Result:
            list[DataLabelConfigTemplate] | list[UnitTag]: The data needed to train and predict with the model,
                either as template or as list of literals.
        """
        return [
            UnitTag.from_string("altenburg1:disc"),
            UnitTag.from_string("eschweiler:disc"),
            UnitTag.from_string("herzogenrath1:disc"),
            UnitTag.from_string("juelich:disc"),
            UnitTag.from_string("stah:disc"),
            UnitTag.from_string("evap:evap"),
            UnitTag.from_string("middenroer:prec"),
            UnitTag.from_string("urft:prec"),
        ]

    @staticmethod
    def get_result_template() -> UnitTagTemplate | UnitTag:
        """The tag to post the predictions/results on.

        Returns:
           UnitTagTemplate, UnitTag: The unit tag of the model's output, either as template or as literal.
        """
        return UnitTag(Unit("STAHROER", "DISCHARGE_STATION", True), Tag("DISCHARGE_FORECAST"))

    @staticmethod
    def get_train_window_finder_config_template() -> (
        tuple[list[DataLabelConfigTemplate], TrainWindowSizePriority] | None
    ):
        """The config for running the train window finder.

        Returns:
            list[DataLabelConfigTemplate] | None: a template for getting the tags needed to run
                the train window finder. Defaults to None, then no train window finder will be
                used.
        """
        return None

    @classmethod
    def initialize(cls, configuration: Configuration, logger: MetaDataLogger) -> ModelInterfaceV4:
        """Post init function to pass metadata logger and some config to the model.

        NOTE:
        This is used, because we cannot inherit an __init__() from the Protocol, and because
        passing configuration and logger to each method where they are needed would be a little
        tedious.

        Args:
            configuration (Configuration): an API-like object to retrieve configuration.
            logger (MetaDataLogger): A MetaDataLogger object to write logs to MLflow later.
        """
        model = cls(configuration.target_name)
        model.configuration = configuration
        model.logger = logger
        return model

    def preprocess(self, input_data: InputData) -> InputData:
        """Preprocess input data before training.

        Args:
            data (InputData): Input data.

        Returns:
            InputData: Preprocessed input data.

        """
        return input_data

    def validate_input_data(
        self,
        input_data: InputData,
    ) -> WindowViability:
        """Validate if input data is usable for training.

        Args:
            data (InputData): Training data.

        Returns:
            WindowViability: For each PredictionType you get
                bool: Whether the data can be used for training. Default always true.
                str: Additional information about the window.
        """
        return {PredictionType.ML: (True, None)}

    def train(self, input_data: InputData, **kwargs) -> tuple[float, object]:
        """Train a model.

        Args:
            input_data (InputData): Preprocessed and validated training data.

        Returns:
            float: Number between (-inf, inf) indicating the model performance
            object: Any other object that can be used for testing. This object will be ignored
                by the infrastructure
        """
        train = pd.concat(input_data.values(), axis=1)
        validator = ValidationModel(
            train,
            model_type="lasso",
            n_features=5,
            use_precipitation_features=False,
            training_end_date="2010-01-04 00:00:00",
        )
        _, num_obs, _, r2_by_target = validator.fit_and_evaluate(str(self.target))
        r2_by_missing_sensor = validator._flatten_output(r2_by_target, "r2")
        self.logger.log_params(r2_by_missing_sensor)  # This will be logged to mlflow
        self.logger.log_params({f"samples_{k}": v for k, v in num_obs.items()})

        self._model = validator
        return np.mean([float(x) for x in r2_by_missing_sensor.values()]), None

    def predict(self, input_data: InputData, **kwargs) -> tuple[list[pd.DataFrame], object]:
        """Run a prediction with a trained model.

        Args:
            input_data (InputData): Prediction data.

        Returns:
            list[pd.DataFrame]: List of dataframes with predictions
            object: Any other object that can be used for testing. This object will be ignored
                by the infrastructure
        """
        target_channel = str(self.target)
        model = self._model
        X = pd.concat(input_data.values(), axis=1)
        predictions = model.predict(X, target_channel)
        anomalies = get_anomalies(predictions, X, target_channel)

        return [pd.DataFrame({target_channel: anomalies})], None

    def dump(self, foldername: PathLike, filename: str) -> None:
        """
        Writes the following files:
        * filename.pkl
        * filename.h5
        to the folder given by foldername.

        Args:
            foldername (PathLike): configurable folder name
            filename (str): name of the file
        """
        with open(Path(foldername) / (filename + ".pkl"), "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(
        foldername: PathLike, filename: str, configuration: Configuration, logger: MetaDataLogger
    ) -> ModelInterfaceV4:
        """
        Reads the following files:
        * prefix.pkl
        * prefix.h5
        from the folder given by foldername.
        Output is an entire instance of the fitted model that was saved.
        Just as with `initialize`, configuration and logger are passed for you to use.

        Args:
            foldername (PathLike): configurable folder name
            filename (str): name of the file
            configuration (Configuration): an API-like object to retrieve configuration.
            logger (MetaDataLogger): A MetaDataLogger object to write logs to MLflow later.

        Returns:
            Model class with everything (except data) contained within to call the
            `predict()` method
        """
        with open(Path(foldername) / (filename + ".pkl"), "rb") as f:
            model = pickle.load(f)

        model.configuration = configuration
        model.logger = logger

        return model

class NEPOCHLogger(keras.callbacks.Callback):
    def __init__(self, per_epoch=100):
        """
        display: Number of batches to wait before outputting loss
        """
        super().__init__()
        self.seen = 0
        self.per_epoch = per_epoch

    def on_epoch_end(self, epoch, logs=None):
        if epoch % self.per_epoch == 0:
            print('Epoch {}, loss {:.2f}, val_loss {:.2f}, mae {:.2f}, val_mae {:.2f}, mse {:.2f}, val_mse {:.2f}'
                  .format(epoch, logs['loss'], logs['val_loss'], logs['mae'], logs['val_mae'], logs['mse'],
                          logs['val_mse']))

class VITOpred:
    model_type_name: str = "vitoprediction"
    # Model category is based on the output of the model.
    model_category: ModelCategory = ModelCategory.PREDICTION
    # Features used to train the model. If not supplied, equal to get_data_config_template().
    base_features: dict[DataLevel, list[UnitTag]] | None = None
    # This is only needed when get_target_template returns UnitTagTemplate
    target: UnitTag | None = None

    def __init__(self, target: UnitTag):
        self.target = target
        self.load_metadata(SIM)

    @staticmethod
    def get_target_template() -> UnitTagTemplate | UnitTag:
        """Get the UnitTag that will be the target of the model.

        Returns:
            UnitTagTemplate | UnitTag: The unit tag of the model target,
            either as template or as literal.
        """
        return UnitTag(Unit("STAH", "DISCHARGE_STATION", True), Tag("DISCHARGE"))

    @staticmethod
    def get_data_config_template() -> list[DataLabelConfigTemplate] | list[UnitTag]:
        """The specification of data needed to train and predict with the model.

        NOTE:
        Using DataLabelConfigTemplate is more complicated, but allows refering to relative relationships
        between units (e.g. selecting all children of the target). Specifying UnitTags directly is simpler,
        but requires you to know the exact units necessary for the model.

        Result:
            list[DataLabelConfigTemplate] | list[UnitTag]: The data needed to train and predict with the model,
                either as template or as list of literals.
        """
        return [
            UnitTag.from_string("altenburg1:disc"),
            UnitTag.from_string("eschweiler:disc"),
            UnitTag.from_string("herzogenrath1:disc"),
            UnitTag.from_string("juelich:disc"),
            UnitTag.from_string("stah:disc"),
            UnitTag.from_string("evap:evap"),
            UnitTag.from_string("middenroer:prec"),
            UnitTag.from_string("urft:prec"),
        ]

    @staticmethod
    def get_result_template() -> UnitTagTemplate | UnitTag:
        """The tag to post the predictions/results on.

        Returns:
           UnitTagTemplate, UnitTag: The unit tag of the model's output, either as template or as literal.
        """
        return UnitTag(Unit("STAHROER", "DISCHARGE_STATION", True), Tag("DISCHARGE_FORECAST"))

    @staticmethod
    def get_train_window_finder_config_template() -> (
        tuple[list[DataLabelConfigTemplate], TrainWindowSizePriority] | None
    ):
        """The config for running the train window finder.

        Returns:
            list[DataLabelConfigTemplate] | None: a template for getting the tags needed to run
                the train window finder. Defaults to None, then no train window finder will be
                used.
        """
        return None

    @classmethod
    def initialize(cls, configuration: Configuration, logger: MetaDataLogger) -> ModelInterfaceV4:
        """Post init function to pass metadata logger and some config to the model.

        NOTE:
        This is used, because we cannot inherit an __init__() from the Protocol, and because
        passing configuration and logger to each method where they are needed would be a little
        tedious.

        Args:
            configuration (Configuration): an API-like object to retrieve configuration.
            logger (MetaDataLogger): A MetaDataLogger object to write logs to MLflow later.
        """
        model = cls(configuration.target_name)
        model.configuration = configuration
        model.logger = logger
        return model

    def load_metadata(self,SIM):
        """

        Returns
        -------

        """
        self.metadata = predictions[SIM]

    def preprocess(self, input_data: InputData) -> InputData:
        """Preprocess input data before training.

        Args:
            data (InputData): Input data.

        Returns:
            InputData: Preprocessed input data.

        """
        return input_data

    def validate_input_data(
        self,
        input_data: InputData,
    ) -> WindowViability:
        """Validate if input data is usable for training.

        Args:
            data (InputData): Training data.

        Returns:
            WindowViability: For each PredictionType you get
                bool: Whether the data can be used for training. Default always true.
                str: Additional information about the window.
        """
        return {PredictionType.ML: (True, None)}

    def create_model(self,input_dim=1, output_dim=1, hidden_layers=0, neurons=1, regl1=0.001, regl2=0.0001,
                     activation="relu", input_dim2=None):
        """
        create a tensorflow/keras model

        Parameters
        ----------
        input_dim
        output_dim
        hidden_layers
        neurons
        regl1
        regl2
        activation
        input_dim2

        Returns
        -------

        """
        inputs = keras.Input(shape=(input_dim,))
        layer = inputs
        for i in range(0, hidden_layers):
            layer = keras.layers.Dense(neurons,
                                       activation=activation,
                                       kernel_regularizer=regularizers.l2(l2=regl2),
                                       )(layer)
        outputs = keras.layers.Dense(output_dim, name='predictions')(layer)
        model = keras.Model(inputs=inputs, outputs=outputs)
        model.compile(loss='mse', optimizer=keras.optimizers.Adam(), metrics=['mae', 'mse'])
        return model

    def series_to_supervised_variable_lag(self, data, n_in=1, n_out=1, dropnan=True):
        n_vars = 1 if type(data) is list else data.shape[1]
        df = pd.DataFrame(data)
        newdf = pd.DataFrame()
        # input sequence (t-n, ... t-1)
        for feat_ind, feature in enumerate(data):
            for i in range(n_in[feat_ind], 0, -1):
                newdf['var{}(t-{})'.format(feat_ind + 1, i)] = df.iloc[:, feat_ind].shift(i)
        # forecast sequence (t, t+1, ... t+n)
        for feat_ind, feature in enumerate(data):
            for i in range(0, n_out):
                if i == 0:
                    newdf['var{}(t)'.format(feat_ind + 1)] = df.iloc[:, feat_ind].shift(-i)
                else:
                    newdf['var{}(t+{})'.format(feat_ind + 1, i)] = df.iloc[:, feat_ind].shift(-i)
        # put it all together
        agg = newdf
        # drop rows with NaN values
        if dropnan:
            agg.dropna(inplace=True)
        return agg

    def series_to_supervised(self,data, n_in=1, n_out=1, dropnan=True):
        n_vars = 1 if type(data) is list else data.shape[1]
        df = pd.DataFrame(data)
        cols, names = list(), list()
        # input sequence (t-n, ... t-1)
        for i in range(n_in, 0, -1):
            cols.append(df.shift(i))
            names += [('var%d(t-%d)' % (j + 1, i)) for j in range(n_vars)]
        # forecast sequence (t, t+1, ... t+n)
        for i in range(0, n_out):
            cols.append(df.shift(-i))
            if i == 0:
                names += [('var%d(t)' % (j + 1)) for j in range(n_vars)]
            else:
                names += [('var%d(t+%d)' % (j + 1, i)) for j in range(n_vars)]
        # put it all together
        agg = pd.concat(cols, axis=1)
        agg.columns = names
        # drop rows with NaN values
        if dropnan:
            agg.dropna(inplace=True)
        return agg

    def dataset_to_input_target(self,dataset,metadata):
        """
        from ModelInterfacev4 to workable x_train and y_train dataframes for a keras ANN model
        Returns
        -------

        """
        # darrow poc specific
        # add target to the dataset (it becomes the first column)
        translated_target = mapping[self.metadata["target_data"]]
        dataset_target = dataset[translated_target]
        dataset.insert(0,translated_target + "_target", dataset_target)
        self.target_from_prediction = translated_target

        # variable input lag for each variable or the same?
        if type(self.metadata["timelag_input"]) is list:  # todo nakijken, geeft mogelijks fouten
            agg = self.series_to_supervised_variable_lag(dataset[self.metadata["input_data"]],
                                                    n_in=self.metadata["timelag_input"],
                                                    n_out=self.metadata["prediction_ahead"],
                                                    dropnan=True)
            numb_estimator_cols = sum(self.metadata["timelag_input"])
            select_target_col_ind = self.metadata["prediction_ahead"]

        else:
            # !!! I always assume the target col is the first col in the dataframe, everything after this are the estimators
            agg_estimators = self.series_to_supervised(dataset.iloc[:, 1:],
                                                  n_in=int(self.metadata["timelag_input"]),
                                                  n_out=self.metadata["prediction_ahead"],
                                                  dropnan=True)

            agg_y = self.series_to_supervised(dataset.iloc[:, 0].to_frame(),
                                         n_in=int(self.metadata["timelag_input"]),
                                         n_out=self.metadata["prediction_ahead"],
                                         dropnan=True)

            # var 1 is always the target (y) - var 2 - n are the input data (estimators)
            numb_estimator_cols = len(self.metadata["input_data"]) * int(self.metadata["timelag_input"])
            # select_target_col_ind = len(metadata["input_data"])

        estimator = agg_estimators.iloc[:, 0: numb_estimator_cols]
        y = agg_y.iloc[:, int(self.metadata["timelag_input"]):]
        # if type(metadata["timelag_input"]) is list:
        #     y = y.iloc[:,0 : select_target_col_ind]
        # else:
        #     y = y.iloc[:,::select_target_col_ind]

        return estimator, y


    def train(self, input_data: InputData, **kwargs) -> tuple[float, object]:
        """Train a model.

        Args:
            input_data (InputData): Preprocessed and validated training data.

        Returns:
            float: Number between (-inf, inf) indicating the model performance
            object: Any other object that can be used for testing. This object will be ignored
                by the infrastructure
        """
        # from input data to VITO x_train, y_train
        unpacked_data = pd.concat(input_data.values(), axis=1)
        x_train, y_train = self.dataset_to_input_target(dataset=unpacked_data,
                                                        metadata=self.metadata)

        # define model
        model = self.create_model(
                             input_dim=x_train.shape[1],
                                output_dim=self.metadata["prediction_model"]["output_dim"],
                                hidden_layers=self.metadata["prediction_model"]["hidden_layers"],
                                neurons=self.metadata["prediction_model"]["neurons"],
                                regl1=self.metadata["prediction_model"]["regl1"],
                                regl2=self.metadata["prediction_model"]["regl2"],
                                activation=self.metadata["prediction_model"]["activation"],
                                input_dim2=None)

        # Callback to stop training if validation loss does not improve for 100 epochs.
        early_stop = keras.callbacks.EarlyStopping(monitor='val_loss', patience=100, min_delta=0.01)
        history = model.fit(x_train,
                            y_train,
                            batch_size=256,
                            epochs=2000,
                            validation_split=0.1,
                            verbose=0,
                            callbacks=[early_stop, NEPOCHLogger(per_epoch=100)])

        self._model = model

        return history

    def flatten_results_with_lag_timeseries(self,y_predict, ref, predahead):
        """

        :return:
        """
        new_y_predict = []
        new_ref = []
        timestamp4plot = []
        lst = list(range(len(y_predict.index)))
        lst = lst[0::predahead]
        for ind in lst:
            new_y_predict.append(y_predict.iloc[ind, :].values)
            new_ref.append(ref.iloc[ind, :].values)
            timestamp4plot.append([(ref.index[ind] + datetime.timedelta(minutes=60 * x)) for x in
                                   range(predahead)])  # todo 60 is hardcoded
        timestamp4plot_flat = [item for sublist in timestamp4plot for item in sublist]
        new_y_predict = [item for sublist in new_y_predict for item in sublist]
        new_y_predict_flat = pd.DataFrame(new_y_predict, index=timestamp4plot_flat)
        new_ref = pd.DataFrame(new_ref)
        new_ref_flat = pd.DataFrame(new_ref.values.flatten(), index=timestamp4plot_flat)
        predictdata = new_y_predict_flat
        targetdata = new_ref_flat

        return [predictdata, targetdata]


    def flatten_results_with_lag_timeseries_random(self,y_predict, ref, predahead):
        """

        :return:
        """
        lst = list(range(len(y_predict.index)))
        new_y_predict = []
        new_ref = []
        timestamp4plot = []
        for ind, _ in enumerate(lst):
            time_ind = ref.index[ind]
            new_curr_timeind = [(ref.index[ind] + datetime.timedelta(minutes=30 * x)) for x in range(predahead)]
            timestamp4plot.append(new_curr_timeind)  # todo
            new_ref.append(list(ref.iloc[ind, :].values))
            new_y_predict.append(list(y_predict.iloc[ind, :].values))
        temp_pred = [item for sublist in new_y_predict for item in sublist]
        temp_y = [item for sublist in new_ref for item in sublist]
        timestamp4plot = [item for sublist in timestamp4plot for item in sublist]
        new_y_predict_flat = pd.DataFrame(temp_pred, index=timestamp4plot).sort_index()
        new_ref_flat = pd.DataFrame(temp_y, index=timestamp4plot).sort_index()
        predictdata = new_y_predict_flat
        targetdata = new_ref_flat


        return [predictdata, targetdata]

    def plot_batch_trend_results(self,dataconcat, pred_batch_label):

        # load data
        dataconcat["label"] = pred_batch_label
        print("start plotting the trend of the batches")
        # loop over 48 interval labels
        tar_data_trends = []
        pred_data_trends = []
        for btch in range(max(pred_batch_label)):
            # get the sub df
            sub_data = dataconcat[dataconcat["label"] == btch]

            # select first and last
            pred_date = [sub_data["prediction"].iloc[0],
                         sub_data["prediction"].iloc[len(sub_data["prediction"]) - 1]]
            tar_date = [sub_data["targets"].iloc[0],
                        sub_data["targets"].iloc[len(sub_data["targets"]) - 1]]
            # get data of these for both target and pred
            # calculate difference
            tar_diff = tar_date[1] - tar_date[0]
            pred_diff = pred_date[1] - pred_date[0]

            # store in list
            tar_data_trends.append(tar_diff)
            pred_data_trends.append(pred_diff)

        # 1:1 plot
        plt.figure()
        plt.scatter(pred_data_trends, tar_data_trends)
        plt.xlabel("predictions")
        plt.ylabel("targets")
        max_pred = np.max(pred_data_trends)
        max_test = np.max(tar_data_trends)
        min_pred = np.min(pred_data_trends)
        min_test = np.min(tar_data_trends)
        plt.plot([min_pred, max_pred], [min_test, max_test])
        plt.title('Difference in first and last value of 24h prediction batch')
        plt.show()

    def scatter_prediction(self,y_predict, ref, filename, metadata, saveplot=False, plot_lag_correction=False, predahead=0):
        """

        :return:
        """
        if plot_lag_correction:
            if metadata["prediction_model"]["splitdata"] in ["timeseries", "balanced_rainfall"]:
                [predictdata, targetdata] = self.flatten_results_with_lag_timeseries(y_predict, ref,
                                                                                metadata["prediction_model"][
                                                                                    "output_dim"])
            elif metadata["prediction_model"]["splitdata"] == "random":
                [predictdata, targetdata] = self.flatten_results_with_lag_timeseries_random(y_predict, ref,
                                                                                       metadata["prediction_model"][
                                                                                           "output_dim"])

        else:
            predictdata = y_predict
            if isinstance(ref, np.ndarray):
                targetdata = pd.DataFrame(ref)
            else:
                targetdata = ref
        resultplot = pd.concat([predictdata, targetdata], axis=1)

        # todo weg
        resultplot["time"] = np.arange(len(resultplot))

        # figure
        if metadata["prediction_ahead"] > 1:
            plotcol = resultplot["time"]
            a_frac = 0.2
        else:
            plotcol = 'k'
            a_frac = 1
        fig = plt.figure(figsize=(9, 9))
        plt.scatter(resultplot.iloc[:, 0],
                    resultplot.iloc[:, 1],
                    alpha=a_frac,
                    c=plotcol)
        if metadata["prediction_ahead"] > 1:
            plt.colorbar(label="time", orientation="horizontal")
        max_pred = np.max(resultplot.iloc[:, 0])
        max_test = np.max(resultplot.iloc[:, 1])
        plt.plot([0, max_pred], [0, max_test])
        plt.xlabel("Prediction")
        plt.ylabel("Target data")

        rsmecalc = mean_squared_error(resultplot.iloc[:, 0], resultplot.iloc[:, 1], squared=False)
        rsmecalc = round(np.mean(rsmecalc), 2)
        plt.title("{} \n Performance on the test set. RSME = {}".format(filename, rsmecalc))
        plt.show()
        if saveplot:
            figpath = os.path.join(metadata["fig_dir"], filename)
            fig.savefig(figpath)

    def plot_model_performance(self,y_predict, ref, filename, metadata, saveplot=False, plot_lag_correction=False,
                               predahead=0, targetname=None, label_pred_batch=False):
        if plot_lag_correction:
            if metadata["prediction_model"]["splitdata"] in ["timeseries", "balanced_rainfall"]:
                [predictdata, targetdata] = self.flatten_results_with_lag_timeseries(y_predict, ref,
                                                                                metadata["prediction_model"][
                                                                                    "output_dim"])
            elif metadata["prediction_model"]["splitdata"] == "random":
                [predictdata, targetdata] = self.flatten_results_with_lag_timeseries_random(y_predict, ref,
                                                                                       metadata["prediction_model"][
                                                                                           "output_dim"])

        else:
            predictdata = y_predict
            if isinstance(ref, np.ndarray):
                targetdata = pd.DataFrame(ref)
            else:
                targetdata = ref

        # optional: add label for the prediction batch
        num_batch = int(len(predictdata) / metadata["prediction_ahead"])
        pred_batch_label = random.sample(range(0, num_batch), num_batch)
        pred_batch_label = np.repeat(pred_batch_label, metadata["prediction_ahead"])

        fig = plt.figure(figsize=(12, 5))
        dataconcat = pd.concat([predictdata, targetdata], axis=1)
        # temp mask
        # mask = (dataconcat.index > "2021-01-01") & (dataconcat.index <= "2021-01-03")
        # dataconcat = dataconcat.loc[mask]
        dataconcat.columns = ["prediction", "targets"]

        if label_pred_batch:
            plt.scatter(dataconcat.index,
                        dataconcat["prediction"],
                        label="prediction",
                        c=pred_batch_label,
                        cmap="Pastel1")
        else:
            plt.scatter(dataconcat.index, dataconcat["prediction"], label="prediction")
        plt.scatter(dataconcat.index, dataconcat["targets"], label="target")
        plt.xlabel("time")
        plt.ylabel(targetname)
        plt.legend()

        # if saveplot:
        #     figpath = os.path.join(metadata['fig_dir'], filename)
        #     fig.savefig(figpath)
        # else:
        plt.show()

        if metadata["plot_trend_batch_preds"]:
            self.plot_batch_trend_results(dataconcat, pred_batch_label)

    def timeseries_to_dump(self, predictdata):
        """
        convert a single pd dataframe with predictions into a list
        change the column name to the official darrow name (fe. stah:discharge)


        Parameters
        ----------
        predictdata

        Returns
        -------

        """
        predictdata.columns = [self.target_from_prediction]
        predictdata_list = []
        predictdata_list.append(predictdata)

        return predictdata_list

    def predict(self, input_data: InputData, **kwargs) -> tuple[list[pd.DataFrame], object]:
        """Run a prediction with a trained model.

        Args:
            input_data (InputData): Prediction data.

        Returns:
            list[pd.DataFrame]: List of dataframes with predictions
            object: Any other object that can be used for testing. This object will be ignored
                by the infrastructure
        """
        # from input data to VITO x_train, y_train
        unpacked_data = pd.concat(input_data.values(), axis=1)
        x_test, y_test = self.dataset_to_input_target(dataset=unpacked_data,
                                                        metadata=self.metadata)

        # predict
        model = self._model
        y_predict = pd.DataFrame(model.predict(x_test))

        # test plots
        self.scatter_prediction(y_predict=y_predict,
                                ref=y_test,
                                filename="temp",
                                metadata=self.metadata,
                                saveplot=False,
                                plot_lag_correction=True,
                                predahead=self.metadata["prediction_model"]["output_dim"])

        plot_lag_correction = False
        if self.metadata["prediction_ahead"] > 1:
            plot_lag_correction = True
        self.plot_model_performance(y_predict,
                               y_test,
                               filename="temp",
                               metadata=self.metadata,
                               saveplot=self.metadata["save_plot"],
                               plot_lag_correction=plot_lag_correction,
                               predahead=self.metadata["prediction_model"]["output_dim"],
                               targetname=self.metadata["target_type"],
                               label_pred_batch=True)

        # prediction metric
        # prediction_mse = prediction_metric(y_predict,y_test)
        plot_lag_correction = False
        if self.metadata["prediction_ahead"] > 1:
            plot_lag_correction = True
        if plot_lag_correction:
            if self.metadata["prediction_model"]["splitdata"] in ["timeseries", "balanced_rainfall"]:
                [predictdata, targetdata] = self.flatten_results_with_lag_timeseries(y_predict, y_test,
                                                                                self.metadata["prediction_model"][
                                                                                    "output_dim"])
            elif self.metadata["prediction_model"]["splitdata"] == "random":
                [predictdata, targetdata] = self.flatten_results_with_lag_timeseries_random(y_predict, y_test,
                                                                                       self.metadata["prediction_model"][
                                                                                           "output_dim"])

        else:
            predictdata = y_predict
            targetdata = y_test
        resultplot = pd.concat([predictdata, targetdata], axis=1)
        rsmecalc = mean_squared_error(resultplot.iloc[:, 0], resultplot.iloc[:, 1], squared=False)

        # prep results for data dump
        predictdata = self.timeseries_to_dump(predictdata)

        return predictdata, None

    def dump(self, foldername: PathLike, filename: str) -> None:
        """
        Writes the following files:
        * filename.pkl
        * filename.h5
        to the folder given by foldername.

        Args:
            foldername (PathLike): configurable folder name
            filename (str): name of the file
        """
        with open(Path(foldername) / (filename + ".pkl"), "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(
        foldername: PathLike, filename: str, configuration: Configuration, logger: MetaDataLogger
    ) -> ModelInterfaceV4:
        """
        Reads the following files:
        * prefix.pkl
        * prefix.h5
        from the folder given by foldername.
        Output is an entire instance of the fitted model that was saved.
        Just as with `initialize`, configuration and logger are passed for you to use.

        Args:
            foldername (PathLike): configurable folder name
            filename (str): name of the file
            configuration (Configuration): an API-like object to retrieve configuration.
            logger (MetaDataLogger): A MetaDataLogger object to write logs to MLflow later.

        Returns:
            Model class with everything (except data) contained within to call the
            `predict()` method
        """
        with open(Path(foldername) / (filename + ".pkl"), "rb") as f:
            model = pickle.load(f)

        model.configuration = configuration
        model.logger = logger

        return model