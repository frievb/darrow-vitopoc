from os import PathLike
import os
from pathlib import Path
import datetime
from datetime import timedelta

import random

import dill as pickle
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import load_model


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

from ..simulation import predictions
from ..translations import MAPPING

SIM = "finetune_optuna_final24hr_relu_corr_best250"  #
SIM2 = "level2flow_simple"
BASE_DIR = Path(__file__).parent.parent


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
            print(
                "Epoch {}, loss {:.2f}, val_loss {:.2f}, mae {:.2f}, val_mae {:.2f}, mse {:.2f}, val_mse {:.2f}".format(
                    epoch, logs["loss"], logs["val_loss"], logs["mae"], logs["val_mae"], logs["mse"], logs["val_mse"]
                )
            )

class FutureInfluentLevel:
    model_type_name: str = "future_influent_level"

    # Model category is based on the output of the model.
    model_category: ModelCategory = ModelCategory.PREDICTION
    # Features used to train the model. If not supplied, equal to get_data_config_template().
    base_features: dict[DataLevel, list[UnitTag]] | None = None
    # This is only needed when get_target_template returns UnitTagTemplate
    target: UnitTag | None = None

    def __init__(self, target: UnitTag):
        self.target = target
        self.load_metadata(SIM)
        self.load_metadata2(SIM2)

    @staticmethod
    def get_target_template() -> UnitTagTemplate | UnitTag:
        """Get the UnitTag that will be the target of the model.

        Returns:
            UnitTagTemplate | UnitTag: The unit tag of the model target,
            either as template or as literal.
        """
        return UnitTag(Unit("DARROW_VITO_PUMP", "PURE_DARROW_VITO_PUMP", True), Tag("DISCHARGE"))

    @staticmethod
    def get_data_config_template() -> list[DataLabelConfigTemplate]:
        """The specification of data needed to train and predict with the model.

        NOTE:
        Using DataLabelConfigTemplate is more complicated, but allows refering to relative relationships
        between units (e.g. selecting all children of the target). Specifying UnitTags directly is simpler,
        but requires you to know the exact units necessary for the model.

        Result:
            list[DataLabelConfigTemplate]: The data needed to train and predict with the model,
                either as template.
        """
        return [
            DataLabelConfigTemplate(
                data_level=DataLevel.SENSOR,
                unit_tag_templates=[
                    UnitTag.from_string("WDD_DARROW_TILBURG_INFLUENT:DARROW_INFLUENT_LIQ_LEVL_onl"),
                ],
                max_lookback=datetime.timedelta(hours=24 * 3),
            ),
            DataLabelConfigTemplate(
                data_level=DataLevel.SENSOR,
                unit_tag_templates=[
                    UnitTag.from_string(
                        "WDD_DARROW_TILBURG_AT2:DARROW_AERATION_T_TEMP_onl"),
                ],
                max_lookback=datetime.timedelta(hours=24 * 3),
            ),
            DataLabelConfigTemplate(
                data_level=DataLevel.WEATHER,
                unit_tag_templates=[
                    UnitTag.from_string("WDD_DARROW_TILBURG_NOORD:PURE_DARROW_VITO_PRECIPITATION_PREDICTION"),
                ],
                max_lookback=datetime.timedelta(hours=24 * 3),
                horizon=datetime.timedelta(hours=24),
            ),
        ]

    @staticmethod
    def get_result_template() -> UnitTagTemplate | UnitTag:
        """The tag to post the predictions/results on.

        Returns:
           UnitTagTemplate, UnitTag: The unit tag of the model's output, either as template or as literal.
        """
        return UnitTag.from_string("WDD_DARROW_TILBURG_INFLUENT:DARROW_INFLUENT_LIQ_LEVL_PREDICTION")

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

    def load_metadata(self, sim):
        """

        Returns
        -------

        """
        self.metadata = predictions[sim]

    def load_metadata2(self, sim):
        """

        Returns
        -------

        """
        self.metadata2 = predictions[sim]

    def preprocess(self, input_data: InputData) -> InputData:
        """Preprocess input data before training.

        Args:
            data (InputData): Input data.

        Returns:
            InputData: Preprocessed input data.

        """
        # TODO: 
        # note Maarten: Probably the things now happening in `pred_model.py` should happen here,
        # but then based on the `input_data`. Also, all derived data should be created here.
        # Raw data coming in are only DISCHARGE, PRECIPITATION and possibly PRECIPITATION_FORECAST.
        # Anything else we need to discuss with de Dommel if it's possible to have it as raw data.
        
        # renaming input data (in case coming from local names)
        keys_to_remove = []
        dict_to_append = {}
        for k, v in input_data.items():
            if k in MAPPING:
                dict_to_append[MAPPING[k]] = v.rename(MAPPING, axis = 1)
                keys_to_remove.append(k)

        temp =[input_data.pop(k, None) for k in keys_to_remove]
        input_data.update(dict_to_append)

        return InputData({k: pd.DataFrame(v[k]) for k, v in input_data.items()})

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

    def create_model(
        self,
        input_dim=1,
        output_dim=1,
        hidden_layers=0,
        neurons=1,
        regl1=0.001,
        regl2=0.0001,
        activation="relu",
        input_dim2=None,
    ):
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
            layer = keras.layers.Dense(
                neurons,
                activation=activation,
                kernel_regularizer=regularizers.l2(l2=regl2),
            )(layer)
        outputs = keras.layers.Dense(output_dim, name="predictions")(layer)
        model = keras.Model(inputs=inputs, outputs=outputs)
        model.compile(loss="mse", optimizer=keras.optimizers.Adam(), metrics=["mae", "mse"])
        return model

    def create_model_LSTM(self,
                          input_dim=1,
                          output_dim=1,
                          hidden_layers=0,
                          neurons=1,
                          regl1=0.001,
                          regl2=0.0001,
                          activation="relu",
                          input_dim2=None,
                          adamParam={"lr": 0.001,
                                     "b1": 0.9,
                                     "b2": 0.999,
                                     "e": 1e-7}):
        """
        LSTM model in keras

        :param input_dim:
        :param output_dim:
        :param hidden_layers:
        :param neurons:
        :param regl1:
        :param regl2:
        :param activation:
        :param input_dim2:
        :return:
        """
        model = keras.models.Sequential()
        if hidden_layers == 1:
            model.add(keras.layers.LSTM(neurons,
                                        input_shape=input_dim2,
                                        activation=activation,
                                        kernel_regularizer=regularizers.l2(regl2)))
        else:
            model.add(keras.layers.LSTM(neurons,
                                        input_shape=input_dim2,
                                        activation=activation,
                                        kernel_regularizer=regularizers.l2(regl2),
                                        return_sequences=True))
            additional_layers = hidden_layers - 1
            for layer in range(additional_layers):
                model.add(keras.layers.LSTM(neurons,
                                            activation=activation,
                                            kernel_regularizer=regularizers.l2(regl2),
                                            return_sequences=True))
            model.add(keras.layers.LSTM(neurons))
        model.add(keras.layers.Dense(output_dim))
        model.compile(loss='mse',
                      optimizer=keras.optimizers.Adam(learning_rate=adamParam["lr"],
                                                        beta_1=adamParam["b1"],
                                                        beta_2=adamParam["b2"],
                                                        epsilon=adamParam["e"]),metrics=['mae','mse'])

        return model


    def series_to_supervised_variable_lag(self, data, n_in=1, n_out=1, dropnan=True):
        1 if type(data) is list else data.shape[1]  # noqa: E721
        df = pd.DataFrame(data)
        newdf = pd.DataFrame()
        # input sequence (t-n, ... t-1)
        for feat_ind, feature in enumerate(data):
            for i in range(n_in[feat_ind], 0, -1):
                newdf["var{}(t-{})".format(feat_ind + 1, i)] = df.iloc[:, feat_ind].shift(i)
        # forecast sequence (t, t+1, ... t+n)
        for feat_ind, feature in enumerate(data):
            for i in range(0, n_out):
                if i == 0:
                    newdf["var{}(t)".format(feat_ind + 1)] = df.iloc[:, feat_ind].shift(-i)
                else:
                    newdf["var{}(t+{})".format(feat_ind + 1, i)] = df.iloc[:, feat_ind].shift(-i)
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
        if n_in == 0:
            cols.append(df.shift(0))
            names += [('var%d(t)' % (j + 1)) for j in range(n_vars)]
        else:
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

    def rescale_data(self,dataset, type_scaling):
        """

        :param dataset:
        :param type_scaling:
        :return:
        """

        metadata = self.metadata

        if type_scaling == "minmax":
            scaler_inputs = MinMaxScaler()
            rescaled_data = scaler_inputs.fit_transform(dataset)
            rescale_info = scaler_inputs
            dataset.loc[:, :] = rescaled_data


        return dataset, rescale_info

    def dataset_to_input_target(self, dataset, metadata, dropnan = True):
        """
        from ModelInterfacev4 to workable x_train and y_train dataframes for a keras ANN model
        Returns
        -------

        """
        # darrow poc specific
        # add target to the dataset (it becomes the first column)
        translated_target = MAPPING[self.metadata["target_data"]]
        dataset_target = dataset[translated_target]
        dataset.insert(0, translated_target + "_target", dataset_target)
        self.target_from_prediction = translated_target

        # rescale data
        dataset, self.rescale_info = self.rescale_data(dataset=dataset,
                                                 type_scaling=metadata["prediction_model"]["rescaling"])

        # variable input lag for each variable or the same?
        if type(self.metadata["timelag_input"]) is list:  # todo nakijken, geeft mogelijks fouten  # noqa: E721
            self.series_to_supervised_variable_lag(
                dataset[self.metadata["input_data"]],
                n_in=self.metadata["timelag_input"],
                n_out=self.metadata["prediction_ahead"],
                dropnan=dropnan,
            )
            numb_estimator_cols = sum(self.metadata["timelag_input"])
            self.metadata["prediction_ahead"]

        else:
            # !!! I always assume the target col is the first col in the dataframe,
            # everything after this are the estimators
            agg_estimators = self.series_to_supervised(
                dataset.iloc[:, 1:],
                n_in=int(self.metadata["timelag_input"]),
                n_out=self.metadata["prediction_ahead"],
                dropnan=dropnan,
            )

            agg_y = self.series_to_supervised(
                dataset.iloc[:, 0].to_frame(),
                n_in=int(self.metadata["timelag_input"]),
                n_out=self.metadata["prediction_ahead"],
                dropnan=dropnan,
            )

            # var 1 is always the target (y) - var 2 - n are the input data (estimators)
            if metadata["timelag_input"] == 0:
                numb_estimator_cols = len(metadata["input_data"])
            else:
                numb_estimator_cols = len(metadata["input_data"]) * int(metadata["timelag_input"])
            # select_target_col_ind = len(metadata["input_data"])

        estimator = agg_estimators.iloc[:, 0: numb_estimator_cols]
        if (metadata["timelag_input"] == 0) and (metadata["prediction_ahead"] <= 1):
            y = agg_y.iloc[:, 0]
        elif (metadata["timelag_input"] == 0) and (metadata["prediction_ahead"] > 1):
            y = agg_y.iloc[:, 1:]
        else:
            y = agg_y.iloc[:, int(metadata["timelag_input"]):]

        return estimator, y

    def dataset_to_input_target_discharge(self, dataset, metadata):
        """
        from ModelInterfacev4 to workable x_train and y_train dataframes for a keras ANN model
        Returns
        -------

        """
        self.target_from_prediction = metadata["target_data"]

        # rescale data
        dataset, self.rescale_info = self.rescale_data(dataset=dataset,
                                                 type_scaling=metadata["prediction_model"]["rescaling"])

        # variable input lag for each variable or the same?
        if type(metadata["timelag_input"]) is list:  # todo nakijken, geeft mogelijks fouten  # noqa: E721
            self.series_to_supervised_variable_lag(
                dataset[metadata["input_data"]],
                n_in=metadata["timelag_input"],
                n_out=metadata["prediction_ahead"],
                dropnan=True,
            )
            numb_estimator_cols = sum(metadata["timelag_input"])
            metadata["prediction_ahead"]

        else:
            # !!! I always assume the target col is the first col in the dataframe,
            # everything after this are the estimators
            agg_estimators = self.series_to_supervised(
                dataset.iloc[:, 1:],
                n_in=int(metadata["timelag_input"]),
                n_out=metadata["prediction_ahead"],
                dropnan=True,
            )

            agg_y = self.series_to_supervised(
                dataset.iloc[:, 0].to_frame(),
                n_in=int(metadata["timelag_input"]),
                n_out=metadata["prediction_ahead"],
                dropnan=True,
            )

            # var 1 is always the target (y) - var 2 - n are the input data (estimators)
            if metadata["timelag_input"] == 0:
                numb_estimator_cols = len(metadata["input_data"])
            else:
                numb_estimator_cols = len(metadata["input_data"]) * int(metadata["timelag_input"])
            # select_target_col_ind = len(metadata["input_data"])

        estimator = agg_estimators.iloc[:, 0: numb_estimator_cols]
        if (metadata["timelag_input"] == 0) and (metadata["prediction_ahead"] <= 1):
            y = agg_y.iloc[:, 0]
        elif (metadata["timelag_input"] == 0) and (metadata["prediction_ahead"] > 1):
            y = agg_y.iloc[:, 1:]
        else:
            y = agg_y.iloc[:, int(metadata["timelag_input"]):]

        return estimator, y

    def lstm_reshaping(self, data, features):
        """

        go from 2D input (rows = samples, columns = features AND timesteps, var1 t+1 var2 t+1 var 1 t+2 var2 t+2 etc)
        to a 3D input for keras LSTM: (samples, timesteps, features)

        :return:
        """
        output = []
        for df in data:
            for var in range(features):
                columns_with_var = [col for col in df.columns if 'var{}(t'.format(var + 1) in col]
                sliced2d = df[columns_with_var]  # (samples, timestap)
                sliced2darr = np.array(sliced2d)
                if var == 0:
                    sliced3d = sliced2darr
                    sliced3d = np.expand_dims(sliced3d, axis=2)
                else:
                    sliced3d = np.concatenate((sliced3d, np.expand_dims(sliced2darr, axis=2)), axis=2)
            output.append(sliced3d)

        x_train = output[0]


        return x_train



    def train(self, input_data: InputData, **kwargs) -> tuple[float, object]:
        """Train a model.

        Args:
            input_data (InputData): Preprocessed and validated training data.

        Returns:
            float: Number between (-inf, inf) indicating the model performance
            object: Any other object that can be used for testing. This object will be ignored
                by the infrastructure
        """
        
        # LEVEL MODEL
        # -----------
        # from input data to VITO x_train, y_train
        unpacked_data_original = pd.concat(input_data.values(), axis=1)
        # discharge_col = unpacked_data_original.columns[unpacked_data_original.columns.str.contains("DISCHARGE")].values[0]
        unpacked_data = unpacked_data_original.drop(["WDD_DARROW_TILBURG_INFLUENT:DARROW_INFLUENT_LIQ_FLOW_onl"], axis=1) 
        ## precipitation data to one column and give it correct name
        unpacked_data = unpacked_data[[
            'DARROW_VITO_PUMP:DWFLEVEL', 'DARROW_VITO_PUMP:PRECIPITATION0',
            'WDD_DARROW_TILBURG_INFLUENT:DARROW_INFLUENT_LIQ_LEVL_onl',
            'WDD_DARROW_TILBURG_AT2:DARROW_AERATION_T_TEMP_onl'
        ]]
        unpacked_data = unpacked_data.rename(columns = {'DARROW_VITO_PUMP:PRECIPITATION0': "WDD_DARROW_TILBURG:DARROW_TENANT_PRECIPITATION_PREDICTION"})
        self.metadata["input_data"] = unpacked_data.columns
        # x_train y_train, since data fed to this was already preselected to be only training data
        x_train, y_train = self.dataset_to_input_target(dataset=unpacked_data, metadata=self.metadata)

        # LSTM reshaping
        x_train = self.lstm_reshaping(data=[x_train],
                                      features=len(self.metadata["input_data"]))

        input_dim2 = (x_train.shape[1], x_train.shape[2])

        # define model
        model = self.create_model_LSTM(
            input_dim=x_train.shape[1],
            output_dim=self.metadata["prediction_model"]["output_dim"],
            hidden_layers=self.metadata["prediction_model"]["hidden_layers"],
            neurons=self.metadata["prediction_model"]["neurons"],
            regl1=self.metadata["prediction_model"]["regl1"],
            regl2=self.metadata["prediction_model"]["regl2"],
            activation=self.metadata["prediction_model"]["activation"],
            input_dim2=input_dim2,
        )

        # Callback to stop training if validation loss does not improve for 100 epochs.
        early_stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=100, min_delta=0.01)
        history = model.fit(
            x_train,
            y_train,
            batch_size=self.metadata["prediction_model"]["batch_size"],
            epochs=self.metadata["prediction_model"]["epochs"],
            validation_split=0.1,
            verbose=0,
            callbacks=[early_stop, NEPOCHLogger(per_epoch=100)],
        )

        # FLOW MODEL
        # ----------
        unpacked_data_flow = unpacked_data_original[["WDD_DARROW_TILBURG_INFLUENT:DARROW_INFLUENT_LIQ_FLOW_onl",
                                                "WDD_DARROW_TILBURG_INFLUENT:DARROW_INFLUENT_LIQ_LEVL_onl"]]
        x_train, y_train = self.dataset_to_input_target_discharge(dataset=unpacked_data_flow,
                                                                  metadata=self.metadata2)

        # define model
        model_flow = self.create_model(
            input_dim=x_train.shape[1],
            output_dim=self.metadata2["prediction_model"]["output_dim"],
            hidden_layers=self.metadata2["prediction_model"]["hidden_layers"],
            neurons=self.metadata2["prediction_model"]["neurons"],
            regl1=self.metadata2["prediction_model"]["regl1"],
            regl2=self.metadata2["prediction_model"]["regl2"],
            activation=self.metadata2["prediction_model"]["activation"],
        )

        flow_history =  model_flow.fit(
            x_train,
            y_train,
            batch_size=self.metadata2["prediction_model"]["batch_size"],
            epochs=self.metadata2["prediction_model"]["epochs"],
            validation_split=0.1,
            verbose=0,
            callbacks=[early_stop, NEPOCHLogger(per_epoch=100)],
        )

        # add models to self
        # ------------------
        self._model = model
        self._model_flow = model_flow

        return float(history.model.get_metrics_result()["mse"]), None

    def flatten_results_with_lag_timeseries(self, y_predict, ref, predahead):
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
            timestamp4plot.append(
                [(ref.index[ind] + datetime.timedelta(minutes=60 * x)) for x in range(predahead)]
            )  # todo 60 is hardcoded
        timestamp4plot_flat = [item for sublist in timestamp4plot for item in sublist]
        new_y_predict = [item for sublist in new_y_predict for item in sublist]
        new_y_predict_flat = pd.DataFrame(new_y_predict, index=timestamp4plot_flat)
        new_ref = pd.DataFrame(new_ref)
        new_ref_flat = pd.DataFrame(new_ref.values.flatten(), index=timestamp4plot_flat)
        predictdata = new_y_predict_flat
        targetdata = new_ref_flat

        return [predictdata, targetdata]

    def flatten_results_with_lag_timeseries_random(self, y_predict, ref, predahead):
        """

        :return:
        """
        lst = list(range(len(y_predict.index)))
        new_y_predict = []
        new_ref = []
        timestamp4plot = []
        for ind, _ in enumerate(lst):
            ref.index[ind]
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

    def plot_batch_trend_results(self, dataconcat, pred_batch_label):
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
            pred_date = [sub_data["prediction"].iloc[0], sub_data["prediction"].iloc[len(sub_data["prediction"]) - 1]]
            tar_date = [sub_data["targets"].iloc[0], sub_data["targets"].iloc[len(sub_data["targets"]) - 1]]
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
        plt.title("Difference in first and last value of 24h prediction batch")
        plt.show()

    def scatter_prediction(
        self, y_predict, ref, filename, metadata, saveplot=False, plot_lag_correction=False, predahead=0
    ):
        """

        :return:
        """
        if plot_lag_correction:
            if metadata["prediction_model"]["splitdata"] in ["timeseries", "balanced_rainfall"]:
                [predictdata, targetdata] = self.flatten_results_with_lag_timeseries(
                    y_predict, ref, metadata["prediction_model"]["output_dim"]
                )
            elif metadata["prediction_model"]["splitdata"] == "random":
                [predictdata, targetdata] = self.flatten_results_with_lag_timeseries_random(
                    y_predict, ref, metadata["prediction_model"]["output_dim"]
                )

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
            plotcol = "k"
            a_frac = 1
        fig = plt.figure(figsize=(9, 9))
        plt.scatter(resultplot.iloc[:, 0], resultplot.iloc[:, 1], alpha=a_frac, c=plotcol)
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

    def plot_model_performance(
        self,
        y_predict,
        ref,
        filename,
        metadata,
        saveplot=False,
        plot_lag_correction=False,
        predahead=0,
        targetname=None,
        label_pred_batch=False,
    ):
        if plot_lag_correction:
            if metadata["prediction_model"]["splitdata"] in ["timeseries", "balanced_rainfall"]:
                [predictdata, targetdata] = self.flatten_results_with_lag_timeseries(
                    y_predict, ref, metadata["prediction_model"]["output_dim"]
                )
            elif metadata["prediction_model"]["splitdata"] == "random":
                [predictdata, targetdata] = self.flatten_results_with_lag_timeseries_random(
                    y_predict, ref, metadata["prediction_model"]["output_dim"]
                )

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

        plt.figure(figsize=(12, 5))
        dataconcat = pd.concat([predictdata, targetdata], axis=1)
        # temp mask
        # mask = (dataconcat.index > "2021-01-01") & (dataconcat.index <= "2021-01-03")
        # dataconcat = dataconcat.loc[mask]
        dataconcat.columns = ["prediction", "targets"]

        if label_pred_batch:
            plt.scatter(
                dataconcat.index, dataconcat["prediction"], label="prediction", c=pred_batch_label, cmap="Pastel1"
            )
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

    def convert_predictions(self,data, minval=0, maxval=1):
        """

        :param data:
        :param scalerinfo:
        :return:
        """
        if self.metadata["prediction_model"]["rescaling"] == "minmax":
            # assuming we always put target as first column in dataset
            scalar_max = self.rescale_info.data_max_[0]
            scalar_min = self.rescale_info.data_min_[0]

            #  rescale back
            X = (((data - minval) / (maxval - minval)) * (scalar_max - scalar_min)) + scalar_min


        return X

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
        # Haskoning requires the prediction to be a continuous timeseries so we made these changes.
        # It might be possible that we get rid of the nowcast part in case of infrastructure limitations.

        # Getting all the nowcasts until the newest point
        nowcast = predictdata.iloc[:-1, 0]
        nowcast.name = "Mu"
        # Getting the 24hr forecast
        forecast = predictdata.iloc[-1, :]

        # This name is actually the last timestamp (as  Timestamp object)
        forecast_start_index = forecast.name
        forecast.index = pd.date_range(start=forecast_start_index, periods=len(forecast), freq='H')
        forecast.name = "Mu"
        prediction = pd.concat([nowcast, forecast], axis="rows").to_frame()

        return [prediction]

    def convert_level2flow(self, predictdata):
        """

        Parameters
        ----------
        predictdata

        Returns
        -------

        """
        level2flow_model = "level2flow_simple___2024_11_06_T08_12_26"
        model_path = os.path.join(BASE_DIR, "darrow_future", "tests", "testing_data", "in",
                                  level2flow_model, "kerasmodel.h5")
        model = load_model(model_path)

    def resample(self, df, rule="H"):
        """
        resample the dataframe to a certain frequency

        :param df:
        :param rule:
        :return:
        """
        df_resampled = df.resample(rule).mean()
        return df_resampled
    
    def get_dwf_level(self, waterline_daily_merge):
        """

        :return:
        """
        BASE_DIR = Path(__file__).parent.parent.parent

        abs_file_path = BASE_DIR / "tests/testing_data/in/dwf_full_timerange_level_tz_cor.csv"
        dwf = pd.read_csv(abs_file_path)

        # get week and day averages
        dwf["datetime"] = pd.to_datetime(dwf["ds"])
        dwf['hour'] = dwf['datetime'].dt.hour
        dwf['day_of_week'] = dwf['datetime'].dt.dayofweek
        averages = dwf.groupby(['hour', 'day_of_week'])['additive_terms'].mean().reset_index()

        # link DWF for specific week - day combinations
        waterline_daily_merge['day_of_week'] = waterline_daily_merge.index.dayofweek
        waterline_daily_merge['hour'] = waterline_daily_merge.index.hour
        waterline_daily_merge2 = pd.merge(waterline_daily_merge, averages, on=['hour', 'day_of_week'], how='left')
        waterline_daily_merge2.rename(columns={'additive_terms':"dwf_level"},inplace=True)
        waterline_daily_merge2 = waterline_daily_merge2[["dwf_level"]]
        waterline_daily_merge2.index = waterline_daily_merge.index

        return waterline_daily_merge2

    
    def predict(self, input_data: InputData, plot:bool=False, **kwargs) -> tuple[list[pd.DataFrame], object]:
        """Run a prediction with a trained model.

        Args:
            input_data (InputData): Prediction data.

        Returns:
            list[pd.DataFrame]: List of dataframes with predictions
            object: Any other object that can be used for testing. This object will be ignored
                by the infrastructure
        """
        # LEVEL PREDICTION
        # -----------------
        for key, value in input_data.items():
            input_data[key] = self.resample(value, rule="H")
        # from input data to VITO x_train, y_train
        unpacked_data = pd.concat(input_data.values(), axis=1)
        # unpacked_data = unpacked_data_original.drop(["WDD_DARROW_TILBURG_INFLUENT:DARROW_INFLUENT_LIQ_FLOW_onl"], axis=1)

        ## add dwflevel 
        dwf_level = self.get_dwf_level(unpacked_data.copy())
        unpacked_data["DARROW_VITO_PUMP:DWFLEVEL"] = dwf_level
        
        self.metadata["input_data"] = unpacked_data.columns

        x_test, y_test = self.dataset_to_input_target(dataset=unpacked_data, metadata=self.metadata, dropnan = True)
        indices_predicted = x_test.index

        # LSTM reshaping
        x_test = self.lstm_reshaping(data=[x_test],
                                      features=len(self.metadata["input_data"]))

        input_dim2 = (x_test.shape[1], x_test.shape[2])

        # predict
        model = self._model
        y_predict = pd.DataFrame(model.predict(x_test))

        # transform back to original values
        y_predict = self.convert_predictions(data=y_predict)
        # y_test = self.convert_predictions(data=y_test)

        # LEVEL 2 FLOW
        # ------------
        self.target_from_prediction = "WDD_DARROW_TILBURG_INFLUENT:DARROW_INFLUENT_LIQ_FLOW_onl" # "DARROW_VITO_PUMP:DISCHARGE"

        ##?? ensure correct data in right place below
        unpacked_data_discharge = unpacked_data[[#"WDD_DARROW_TILBURG_INFLUENT:DARROW_INFLUENT_LIQ_FLOW_onl",
                                                "WDD_DARROW_TILBURG_INFLUENT:DARROW_INFLUENT_LIQ_LEVL_onl"]]
        unpacked_data_discharge["WDD_DARROW_TILBURG_INFLUENT:DARROW_INFLUENT_LIQ_FLOW_onl"] = 0 # this data later expected, but in the end nothing done with this
        unpacked_data_discharge = unpacked_data_discharge[[
            "WDD_DARROW_TILBURG_INFLUENT:DARROW_INFLUENT_LIQ_FLOW_onl",
            "WDD_DARROW_TILBURG_INFLUENT:DARROW_INFLUENT_LIQ_LEVL_onl"
        ]]
        x_test, y_test = self.dataset_to_input_target_discharge(dataset=unpacked_data_discharge, metadata=self.metadata2)
        y_test = pd.DataFrame(y_test)
        x_test = x_test[x_test.index.isin(indices_predicted)]
        # get prediction data
        # flatten predictions, get corresponding flow observations
        # --------------------------------------------------------
        indices = []
        values = []
        # y_predict.columns = y_test.columns #y_predict is the result of previous model
        y_predict.index = indices_predicted
        for index_start, row in y_predict.iterrows():
            for it_col, col in enumerate(y_predict.columns):
                indices.append(index_start + timedelta(hours=it_col))
                # print(y_predict.loc[index_start].loc[col])
                values.append(y_predict.loc[index_start].loc[col]) # values.append(y_predict.loc[index_start, col]) #values.append(y_predict.loc[index_start].loc[col])
        level_prepared = pd.DataFrame(values, index=indices)
        level_prepared.columns = ["pred_level"]
        #potential introduction of nans, later dealt with it
        flow_corresponding = pd.DataFrame(unpacked_data_discharge[self.metadata2["target_data"]].reindex(level_prepared.index))

        dataset_level2flow = pd.concat([level_prepared, flow_corresponding],axis=1)
        dataset_level2flow_resc, self.rescale_info = self.rescale_data(dataset=dataset_level2flow,
                                                                        type_scaling=self.metadata2["prediction_model"]["rescaling"])

        # Prediction/ convert to flow
        # ---------------------------
        x_test_discharge = dataset_level2flow_resc.iloc[:,0]
        y_test_discharge = dataset_level2flow_resc.iloc[:,1]
        # take care of nans in predicted level
        if x_test_discharge.isna().sum() != 0:
            x_test_discharge = x_test_discharge.dropna()
            y_test_discharge= y_test_discharge.loc[y_test_discharge.index.intersection(x_test_discharge.index)]

        model_flow = self._model_flow
        y_predict_flow = pd.DataFrame(model_flow.predict(x_test_discharge))

        # transform back to original values
        y_predict_flow = self.convert_predictions(data=y_predict_flow)
        # y_test_flow = self.convert_predictions(data=y_test_discharge)
        y_predict_flow.index = x_test_discharge.index

        # go from flat list again to 24 columns (each for one hr pred ahead)
        # ------------------------------------------------------------------
        def unflatten(df):
            transformed_rows = []
            indices = []
            df.columns = ["value"]
            # Loop over the DataFrame with a step of 24
            for i in range(0, len(df) - 23, 24):
                # Grab 24 consecutive rows (current row + 23 following rows)
                row_window = df.iloc[i:i + 24]["value"].values
                indices.append(df.index[i])

                # Append this window as a new row in the list
                transformed_rows.append(row_window)

            # Convert the list of transformed rows into a DataFrame
            result_df = pd.DataFrame(transformed_rows, index=indices)

            # Rename columns to desired format
            result_df.columns = ['var_t'] + [f'var_t+{j}' for j in range(1, 24)]
            print(indices)
            print(len(indices))

            return result_df

        y_predict_flow_transformed = unflatten(y_predict_flow)

        self.metadata2["prediction_ahead"] = 24
        self.metadata2["prediction_model"]["output_dim"] = 2

        predictdata = y_predict


        # prep results for data dump
        predictdata_flow = self.timeseries_to_dump(predictdata)

        return predictdata_flow, None
    
    def check_prediction(self, input_data: InputData, plot:bool=False, **kwargs) -> tuple[list[pd.DataFrame], object]:
        """Run a prediction with a trained model.

        Args:
            input_data (InputData): Prediction data.

        Returns:
            list[pd.DataFrame]: List of dataframes with predictions
            object: Any other object that can be used for testing. This object will be ignored
                by the infrastructure
        """
        # LEVEL PREDICTION
        # -----------------
        # from input data to VITO x_train, y_train
        unpacked_data_original = pd.concat(input_data.values(), axis=1)
        unpacked_data = unpacked_data_original.drop(["WDD_DARROW_TILBURG_INFLUENT:DARROW_INFLUENT_LIQ_FLOW_onl"], axis=1)
        self.metadata["input_data"] = unpacked_data.columns
        x_test, y_test = self.dataset_to_input_target(dataset=unpacked_data, metadata=self.metadata)


        # LSTM reshaping
        x_test = self.lstm_reshaping(data=[x_test],
                                      features=len(self.metadata["input_data"]))

        input_dim2 = (x_test.shape[1], x_test.shape[2])

        # predict
        model = self._model
        y_predict = pd.DataFrame(model.predict(x_test))

        # transform back to original values
        y_predict = self.convert_predictions(data=y_predict)
        y_test = self.convert_predictions(data=y_test)

        if plot:
            # test plots
            self.scatter_prediction(
                y_predict=y_predict,
                ref=y_test,
                filename="temp",
                metadata=self.metadata,
                saveplot=False,
                plot_lag_correction=True,
                predahead=self.metadata["prediction_model"]["output_dim"],
            )
            plot_lag_correction = False
            if self.metadata["prediction_ahead"] > 1:
                plot_lag_correction = True
            self.plot_model_performance(
                y_predict,
                y_test,
                filename="temp",
                metadata=self.metadata,
                saveplot=self.metadata["save_plot"],
                plot_lag_correction=plot_lag_correction,
                predahead=self.metadata["prediction_model"]["output_dim"],
                targetname=self.metadata["target_type"],
                label_pred_batch=True,
            )

        # prediction metric
        # prediction_mse = prediction_metric(y_predict,y_test)
        plot_lag_correction = False
        if self.metadata["prediction_ahead"] > 1:
            plot_lag_correction = True
        if plot_lag_correction:
            if self.metadata["prediction_model"]["splitdata"] in ["timeseries", "balanced_rainfall"]:
                [predictdata, targetdata] = self.flatten_results_with_lag_timeseries(
                    y_predict, y_test, self.metadata["prediction_model"]["output_dim"]
                )
            elif self.metadata["prediction_model"]["splitdata"] == "random":
                [predictdata, targetdata] = self.flatten_results_with_lag_timeseries_random(
                    y_predict, y_test, self.metadata["prediction_model"]["output_dim"]
                )

        else:
            predictdata = y_predict
            targetdata = y_test
        resultplot = pd.concat([predictdata, targetdata], axis=1)
        mean_squared_error(resultplot.iloc[:, 0], resultplot.iloc[:, 1], squared=False)


        # LEVEL 2 FLOW
        # ------------
        self.target_from_prediction = "WDD_DARROW_TILBURG_INFLUENT:DARROW_INFLUENT_LIQ_FLOW_onl" # "DARROW_VITO_PUMP:DISCHARGE"
        unpacked_data_discharge = unpacked_data_original[["WDD_DARROW_TILBURG_INFLUENT:DARROW_INFLUENT_LIQ_FLOW_onl",
                                                "WDD_DARROW_TILBURG_INFLUENT:DARROW_INFLUENT_LIQ_LEVL_onl"]]
        # x_test, y_test = self.dataset_to_input_target_discharge(dataset=unpacked_data_discharge, metadata=self.metadata2)

        # get prediction data
        # flatten predictions, get corresponding flow observations
        # --------------------------------------------------------
        indices = []
        values = []
        y_predict.columns = y_test.columns
        y_predict.index = y_test.index
        for index_start, row in y_predict.iterrows():
            for it_col, col in enumerate(y_predict.columns):
                indices.append(index_start + timedelta(hours=it_col))
                values.append(y_predict.loc[index_start].loc[col]) # values.append(y_predict.loc[index_start, col]) #values.append(y_predict.loc[index_start].loc[col])
        level_prepared = pd.DataFrame(values, index=indices)
        level_prepared.columns = ["pred_level"]
        #potential introduction of nans, later dealt with it
        flow_corresponding = pd.DataFrame(unpacked_data_discharge[self.metadata2["target_data"]].reindex(level_prepared.index))

        dataset_level2flow = pd.concat([level_prepared, flow_corresponding],axis=1)
        dataset_level2flow_resc, self.rescale_info = self.rescale_data(dataset=dataset_level2flow,
                                                                        type_scaling=self.metadata2["prediction_model"]["rescaling"])

        # Prediction/ convert to flow
        # ---------------------------
        x_test_discharge = dataset_level2flow_resc.iloc[:,1]
        y_test_discharge = dataset_level2flow_resc.iloc[:,0]
        # take care of nans in predicted level
        if x_test_discharge.isna().sum() != 0:
            x_test_discharge = x_test_discharge.dropna()
            y_test_discharge= y_test_discharge.loc[y_test_discharge.index.intersection(x_test_discharge.index)]

        model_flow = self._model_flow
        y_predict_flow = pd.DataFrame(model_flow.predict(x_test_discharge))

        # transform back to original values
        y_predict_flow = self.convert_predictions(data=y_predict_flow)
        y_test_flow = self.convert_predictions(data=y_test_discharge)
        y_predict_flow.index = y_test_flow.index

        if plot:
            # test plots
            self.scatter_prediction(
                y_predict=y_predict_flow,
                ref=y_test_flow,
                filename="temp",
                metadata=self.metadata2,
                saveplot=False,
                plot_lag_correction=False,
                predahead=self.metadata2["prediction_model"]["output_dim"],
            )

        # go from flat list again to 24 columns (each for one hr pred ahead)
        # ------------------------------------------------------------------
        def unflatten(df):
            transformed_rows = []
            indices = []
            df.columns = ["value"]
            # Loop over the DataFrame with a step of 24
            for i in range(0, len(df) - 23, 24):
                # Grab 24 consecutive rows (current row + 23 following rows)
                row_window = df.iloc[i:i + 24]["value"].values
                indices.append(df.index[i])

                # Append this window as a new row in the list
                transformed_rows.append(row_window)

            # Convert the list of transformed rows into a DataFrame
            result_df = pd.DataFrame(transformed_rows, index=indices)

            # Rename columns to desired format
            result_df.columns = ['var_t'] + [f'var_t+{j}' for j in range(1, 24)]
            print(indices)
            print(len(indices))

            return result_df

        y_test_flow_transformed = unflatten(pd.DataFrame(y_test_flow))
        y_predict_flow_transformed = unflatten(y_predict_flow)

        self.metadata2["prediction_ahead"] = 24
        self.metadata2["prediction_model"]["output_dim"] = 24
        if plot:
            plot_lag_correction = False
            if self.metadata2["prediction_ahead"] > 1:
                plot_lag_correction = True
            self.plot_model_performance(
                y_predict_flow_transformed,
                y_test_flow_transformed,
                filename="temp",
                metadata=self.metadata2,
                saveplot=self.metadata2["save_plot"],
                plot_lag_correction=plot_lag_correction,
                predahead=self.metadata2["prediction_model"]["output_dim"],
                targetname=self.metadata2["target_type"],
                label_pred_batch=True,
            )

        # prediction metric
        # prediction_mse = prediction_metric(y_predict,y_test)
        plot_lag_correction = False
        if self.metadata2["prediction_ahead"] > 1:
            plot_lag_correction = True
        if plot_lag_correction:
            if self.metadata2["prediction_model"]["splitdata"] in ["timeseries", "balanced_rainfall"]:
                [predictdata, targetdata] = self.flatten_results_with_lag_timeseries(
                    y_predict_flow_transformed, y_test_flow_transformed, self.metadata["prediction_model"]["output_dim"]
                )
            elif self.metadata2["prediction_model"]["splitdata"] == "random":
                [predictdata, targetdata] = self.flatten_results_with_lag_timeseries_random(
                    y_predict_flow_transformed, y_test_flow_transformed, self.metadata2["prediction_model"]["output_dim"]
                )

        else:
            predictdata = y_predict
            targetdata = y_test
        resultplot = pd.concat([predictdata, targetdata], axis=1)
        mean_squared_error(resultplot.iloc[:, 0], resultplot.iloc[:, 1], squared=False)

        # prep results for data dump
        predictdata_flow = self.timeseries_to_dump(predictdata)

        return predictdata_flow, None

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
        model.load_metadata(SIM)
        model.predict_ahead_hours = model.metadata["prediction_ahead"]  # needed for prediction models

        return model
