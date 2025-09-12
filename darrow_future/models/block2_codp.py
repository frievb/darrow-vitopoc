from os import PathLike
import os
from pathlib import Path
import datetime
import random

import dill as pickle
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
import matplotlib.cm as cm
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import MinMaxScaler
from scipy import stats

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
from tensorflow.keras import initializers
import tensorflow as tf

from ..simulation import predictions
from ..translations import MAPPING

SIM_COD = "b2_cod_go"
SIM_CODp = "b2_cod_feq2"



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
class LinregressResult:
        def __init__(self, slope, intercept, rvalue, pvalue, stderr, intercept_stderr):
            self.slope = slope
            self.intercept = intercept
            self.rvalue = rvalue
            self.pvalue = pvalue
            self.stderr = stderr
            self.intercept_stderr = intercept_stderr

class FutureCODP:
    model_type_name: str = "future_codp"

    # Model category is based on the output of the model.
    model_category: ModelCategory = ModelCategory.PREDICTION
    # Features used to train the model. If not supplied, equal to get_data_config_template().
    base_features: dict[DataLevel, list[UnitTag]] | None = None
    # This is only needed when get_target_template returns UnitTagTemplate
    target: UnitTag | None = None

    def __init__(self, target: UnitTag):
        self.target = target
        self.load_metadata_codp(SIM_COD,SIM_CODp)

    @staticmethod
    def get_target_template() -> UnitTagTemplate | UnitTag:
        """Get the UnitTag that will be the target of the model.

        Returns:
            UnitTagTemplate | UnitTag: The unit tag of the model target,
            either as template or as literal.
        """
        return UnitTag.from_string("WDD_DARROW_TILBURG_INFLUENT:DARROW_INFLUENT_LIQ_COND_onl")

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
                    UnitTag.from_string("WDD_DARROW_TILBURG_INFLUENT:DARROW_INFLUENT_LIQ_COND_onl"),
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
        # TODO Communicate result tag with Ton and change if necessary
        return UnitTag.from_string("WDD_DARROW_TILBURG_INFLUENT:DARROW_INFLUENT_CODP_CONC_PREDICTION")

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

    def load_metadata_codp(self, sim_cod,sim_codp):
        """

        Returns
        -------

        """
        self.cod_metadata = predictions[sim_cod]
        self.cod_metadata_codp = predictions[sim_codp]

    def preprocess(self, input_data: InputData) -> InputData:
        """Preprocess input data before training.

        Args:
            data (InputData): Input data.

        Returns:
            InputData: Preprocessed input data.

        """
        # TODO: Probably the things now happening in `pred_model.py` should happen here,
        # but then based on the `input_data`. Also, all derived data should be created here.
        # Raw data coming in are only DISCHARGE, PRECIPITATION and possibly PRECIPITATION_FORECAST.
        # Anything else we need to discuss with de Dommel if it's possible to have it as raw data.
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

    @staticmethod
    def linregress_keras(x, y=None):
        """
        Perform linear regression on TensorFlow tensors.

        Parameters
        ----------
        x : tf.Tensor
            Tensor containing the independent variable.
        y : tf.Tensor
            Tensor containing the dependent variable. If `y` is None, `x` must
            be a 2D tensor of shape (2, N), where one dimension has length 2.

        Returns
        -------
        LinregressResult
            A result object containing slope, intercept, rvalue, and standard errors.
        """

        if y is None:
            if x.shape[0] == 2:
                x, y = x[0], x[1]
            elif x.shape[1] == 2:
                x, y = x[:, 0], x[:, 1]
            else:
                raise ValueError("If only `x` is given, it must be of shape (2, N) or (N, 2).")

        x = tf.convert_to_tensor(x, dtype=tf.float32)
        y = tf.convert_to_tensor(y, dtype=tf.float32)

        # Means of x and y
        x_mean = tf.reduce_mean(x)
        y_mean = tf.reduce_mean(y)

        # Covariances and variances
        ssxm = tf.reduce_mean((x - x_mean) ** 2)
        ssxym = tf.reduce_mean((x - x_mean) * (y - y_mean))
        ssym = tf.reduce_mean((y - y_mean) ** 2)

        # Slope and intercept
        slope = ssxym / ssxm
        intercept = y_mean - slope * x_mean

        # Correlation coefficient
        r = ssxym / tf.sqrt(ssxm * ssym)
        r = tf.clip_by_value(r, -1.0, 1.0)  # Ensure r is in [-1, 1]

        # Standard error
        n = tf.cast(tf.shape(x)[0], tf.float32)
        df = n - 2
        stderr = tf.sqrt((1 - r ** 2) * ssym / ssxm / df)

        # Standard error of intercept
        intercept_stderr = stderr * tf.sqrt(ssxm + x_mean ** 2)

        # Placeholder for p-value (not calculated here to simplify implementation)
        pvalue = tf.constant(float('nan'))

        return LinregressResult(slope, intercept, r, pvalue, stderr, intercept_stderr)

    @staticmethod
    def R2MSEloss(y_true, y_pred):
        result = VITOpred_ph.linregress_keras(y_true, y_pred)

        r2 = result.rvalue ** 2

        r2 = 1 - r2

        # Ensure tensors are float32 for stability
        y_true = tf.cast(y_true, tf.float32)
        y_pred = tf.cast(y_pred, tf.float32)

        # MSE
        mse = tf.reduce_mean(tf.square(y_true - y_pred))

        r2mse = r2 + tf.exp(
            mse) / 2.718  # todo I forgot why I chose this specific value, and why not use fe 0.5 0.5 split in weights...

        return r2mse


    def create_model_R2MSE(self,input_dim=1, output_dim=1, hidden_layers=0, neurons=1, regl1=0.001, regl2=0.0001,
                           activation="relu", input_dim2=None, adamParam={"lr": 0.001,
                                                                          "b1": 0.9,
                                                                          "b2": 0.999,
                                                                          "e": 1e-7},
                           lossfun="R2MSEloss2", r2mse_ratio=1):
        """

        :param input_dim:
        :param output_dim:
        :param hidden_layers:
        :param neurons:
        :param regl1:
        :param regl2:
        :param activation:
        :param input_dim2:
        :param adamParam:
        :param lossfun:
        :param w_r2:
        :param w_mse:
        :return:
        """
        inputs = keras.Input(shape=(input_dim,))
        layer = inputs
        initializer = initializers.HeNormal()
        for i in range(0, hidden_layers):
            layer = keras.layers.Dense(neurons,
                                       activation=activation,
                                       kernel_regularizer=regularizers.l2(l2=regl2),
                                       kernel_initializer=initializer
                                       )(layer)
        outputs = keras.layers.Dense(output_dim, name='predictions')(layer)
        model = keras.Model(inputs=inputs, outputs=outputs)

        # loss function
        if lossfun == "R2MSEloss":
            loss_sel = VITOpred_ph.R2MSEloss
        else:
            loss_sel = lossfun

        # compile
        # --------
        model.compile(loss=loss_sel,
                      optimizer=keras.optimizers.Adam(learning_rate=adamParam["lr"],
                                                      beta_1=adamParam["b1"],
                                                      beta_2=adamParam["b2"],
                                                      epsilon=adamParam["e"]),
                      metrics=['mae', 'mse'])
        # plot_model(model, to_file='model_plot_ann.png', show_shapes=True, show_layer_names=True)
        return model

    def train_model(self,model, x_train, y_train, batch_size=16, epochs=250, patience=50, restore_weights=False,
                    combo=False):
        # Callback to stop training if validation loss does not improve for 100 epochs.
        early_stop = keras.callbacks.EarlyStopping(monitor='val_loss', patience=patience, min_delta=0.01,
                                                   restore_best_weights=restore_weights)

        callback_ES = [early_stop, NEPOCHLogger(per_epoch=5)]

        history = model.fit(x_train,
                            y_train,
                            batch_size=batch_size,
                            epochs=epochs,
                            validation_split=0.2,
                            verbose=0,
                            callbacks=callback_ES)
        return history

    def train_to_val(self,x_train, y_train, percentage_val):
        """
        select a part of the training set for validation (so we have train, validation AND testing)
        percentage_val shoul be around 10% of the training set +-

        :param x_train:
        :param y_train:
        :return:
        """
        ind_for_cut = int(percentage_val / 100 * len(x_train))

        # define x_val and y_val
        x_train_ori = x_train
        y_train_ori = y_train
        x_train = x_train_ori[:-ind_for_cut]  # todo is this right, or other way around
        x_val = x_train_ori[-ind_for_cut:]
        y_train = y_train_ori[:-ind_for_cut]
        y_val = y_train_ori[-ind_for_cut:]

        return x_train, x_val, y_train, y_val


    def series_to_supervised_single_target(self,df, n_in=1, target_timestep=1, input_vars=None, target_vars=None,
                                               dropnan=True):
            n_vars = df.shape[1]
            cols, names = list(), list()

            if input_vars is None:
                input_vars = df.columns.tolist()
            if target_vars is None:
                target_vars = df.columns.tolist()

            # Input sequence
            for i in range(n_in, 0, -1):
                shifted = df[input_vars].shift(i)
                cols.append(shifted)
                names += [f'{col}(t-{i})' for col in input_vars]

            # Target sequence
            shifted = df[target_vars].shift(-target_timestep)
            cols.append(shifted)
            names += [f'{col}(t+{target_timestep})' for col in target_vars]

            agg = pd.concat(cols, axis=1)
            agg.columns = names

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

    def series_to_supervised_variable_lag(self,data, n_in=1, n_out=1, dropnan=True):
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

    def datset_to_input_target(self,dataset, metadata):
        """

        :return:
        """
        if metadata["strategy"] not in ("direct", "direct_single"):
            # variable input lag for each variable or the same?
            if type(metadata["timelag_input"]) is list:  # todo nakijken, geeft mogelijks fouten
                agg = self.series_to_supervised_variable_lag(dataset[metadata["input_data"]],
                                                        n_in=metadata["timelag_input"],
                                                        n_out=metadata["prediction_ahead"],
                                                        dropnan=True)
                numb_estimator_cols = sum(metadata["timelag_input"])
                select_target_col_ind = metadata["prediction_ahead"]


            else:
                # !!! I always assume the target col is the first col in the dataframe, everything after this are the estimators
                # select 2nd col to end .iloc[:,1;] (everything but target, but can include "target" if it's also an input
                agg_estimators = self.series_to_supervised(dataset.iloc[:, 1:],
                                                      n_in=int(metadata["timelag_input"]),
                                                      n_out=metadata["prediction_ahead"],
                                                      dropnan=True)

                # select .iloc[:,0] aka target
                agg_y = self.series_to_supervised(dataset.iloc[:, 0].to_frame(),
                                             n_in=int(metadata["timelag_input"]),
                                             n_out=metadata["prediction_ahead"],
                                             dropnan=True)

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

        elif metadata["strategy"] in ("direct", "direct_single"):
            agg = self.series_to_supervised_single_target(
                dataset,
                n_in=metadata["timelag_input"],
                target_timestep=metadata["single_timestep"],
                input_vars=metadata["input_data"],
                target_vars=[metadata["target_data"]]
            )

            numb_estimator_cols = len(metadata["input_data"]) * metadata["timelag_input"]
            estimator = agg.iloc[:, :numb_estimator_cols]
            y = agg.iloc[:, numb_estimator_cols:]

        return estimator, y

    def rescale_boxcox(self, data, metadata, testplots=False):
        """

        :return:
        """
        if testplots:
            plt.figure(figsize=(10, 6))
            gs = gridspec.GridSpec(4, 2, width_ratios=[3, 1])
            ax0 = plt.subplot(gs[0])
            ax0.plot(data)
            ax1 = plt.subplot(gs[1])
            ax1.hist(data, bins=30, color='skyblue', edgecolor='black')  # Adjust the number of bins as needed

        # 0 - 1: avoid negative values for boxcox, add +0.000001 at the end to avoid zero
        targets_max_bc = np.nanmax(data)
        targets_min_bc = np.nanmin(data)
        data = ((data - targets_min_bc) / (targets_max_bc - targets_min_bc)) + 0.000001
        if testplots:
            ax0 = plt.subplot(gs[2])
            ax0.plot(data)
            ax1 = plt.subplot(gs[3])
            ax1.hist(data, bins=30, color='skyblue', edgecolor='black')  # Adjust the number of bins as needed

        # boxcox
        if metadata["prediction_model"]["rescaling"] == "cuberoot":
            data = np.cbrt(data)
            bc_lambda = None
        else:
            targets_boxcox, bc_lambda = stats.boxcox(data)
            data = targets_boxcox
        if testplots:
            ax0 = plt.subplot(gs[4])
            ax0.plot(data)
            ax1 = plt.subplot(gs[5])
            ax1.hist(data, bins=30, color='skyblue', edgecolor='black')  # Adjust the number of bins as needed

        # again 0 - 1
        targets_max_bc2 = np.nanmax(data)
        targets_min_bc2 = np.nanmin(data)
        data = ((data - targets_min_bc2) / (targets_max_bc2 - targets_min_bc2))
        if testplots:
            ax0 = plt.subplot(gs[6])
            ax0.plot(data)
            ax1 = plt.subplot(gs[7])
            ax1.hist(data, bins=30, color='skyblue', edgecolor='black')  # Adjust the number of bins as needed
            plt.tight_layout()
            plt.show()

        return data, bc_lambda, targets_max_bc, targets_min_bc, targets_max_bc2, targets_min_bc2


    def rescale_data(self,dataset, type_scaling, metadata,mode):
        """

        :param dataset:
        :param type_scaling:
        :return:
        """

        if type_scaling == "minmax":
            # when training, data needs to be rescaled, when predicting, re-use scaling from training
            if mode == "train":
                scaler_inputs = MinMaxScaler()
                rescaled_data = scaler_inputs.fit_transform(dataset)
            # i need to reuse scale from train set, so that raw data is treated the same way as in train
            elif mode == "predict":
                scaler_inputs = self._rescale_info[metadata["single_timestep"]]
                # Align dataset columns with scaler's expected features
                expected_cols = scaler_inputs.feature_names_in_
                # Add missing columns as zeros (or np.nan, or another fill value as appropriate)
                for col in expected_cols:
                    if col not in dataset.columns:
                        dataset[col] = 0  # or np.nan, or another default value
                # Ensure correct column order
                dataset = dataset[expected_cols]
                rescaled_data = scaler_inputs.transform(dataset)
                # Convert back to DataFrame to preserve structure
                rescaled_df = pd.DataFrame(rescaled_data, columns=expected_cols, index=dataset.index)
                # Replace only the scaled columns in the original dataset
                dataset.loc[:, expected_cols] = rescaled_df
                # NOTE: dataset contains now also target column, which contains dummy values. This is because code further on expects this. However, nothing is used of this in the end.
            rescale_info = scaler_inputs

        elif (type_scaling == "boxcox") | (type_scaling == "cuberoot"):
            rescale_info = []  # becomes a list
            bcmax = []
            bcmin = []
            bcmax2 = []
            bcmin2 = []
            for it, col in enumerate(dataset):
                data = dataset.iloc[:, it].to_numpy()
                data, lambdaval, bcmax_val, bcmin_val, bcmax_val2, bcmin_val2 = self.rescale_boxcox(data,
                                                                                               metadata=metadata,
                                                                                               testplots=True)
                rescale_info.append(lambdaval)
                bcmax.append(bcmax_val)
                bcmin.append(bcmin_val)
                bcmax2.append(bcmax_val2)
                bcmin2.append(bcmin_val2)

                # overwrite data
                dataset.iloc[:, it] = data

            rescale_info = [rescale_info] + [bcmax] + [bcmin] + [bcmax2] + [bcmin2]

        return dataset, rescale_info


    def remove_input(self,dataset, metadata):
        """
        remove input data

        :param dataset:
        :return:
        """
        returndata = dataset.copy()
        if metadata["remove_input"] == "radar":
            for col in dataset.columns:
                if col.startswith("precip_"):
                    returndata.drop(col, axis=1, inplace=True)
        metadata["input_data"] = [s for s in metadata["input_data"] if not s.startswith("precip_")]

        return returndata, metadata


    def clip_to_target(self,dataset):
        """
        clip the dataset to timeindex of non-nan values of the target data (the first col)


        :param dataset:
        :return:
        """
        subset_df = dataset.dropna(subset=[dataset.columns[0]])

        return subset_df

    def clip_to_estimators(self,dataset):
        """
        clip the dataset to


        :param dataset:
        :return:
        """
        subset_df = dataset.dropna()
        return subset_df

    def trim_dataset(self,dataset, metadata):
        # Check if 'trim_dataset' is a key in the metadata dictionary and not None
        if "trim_dataset" in metadata and metadata["trim_dataset"] is not None:
            # Ensure it's a list with at least two elements (start and end datetime)
            if isinstance(metadata["trim_dataset"], list) and len(metadata["trim_dataset"]) >= 2:
                start_datetime_str = metadata["trim_dataset"][0]
                end_datetime_str = metadata["trim_dataset"][1]

                # Convert the provided dates from "DD-MM-YYYY" format to datetime objects
                start_datetime = pd.to_datetime(start_datetime_str, format="%d-%m-%Y", utc=True)
                end_datetime = pd.to_datetime(end_datetime_str, format="%d-%m-%Y", utc=True)

                # # Ensure the index is in datetime format (if it's not already)
                # if not pd.api.types.is_datetime64_any_dtype(dataset.index):
                #     dataset.index = pd.to_datetime(dataset.index, format="%d-%m-%Y")

                # Trim the dataset based on the start and end datetime
                trimmed_dataset = dataset[(dataset.index >= start_datetime) & (dataset.index <= end_datetime)]
                return trimmed_dataset
            else:
                print("'trim_dataset' should be a list with at least two elements.")
                return dataset
        else:
            # Return the dataset unmodified if 'trim_dataset' is not present or None
            return dataset
        
    def get_time_dayweek(self, df, cols):
        """
        datetime must be included in the df's index

        :return:
        """
        df_changed = df.copy()
        max_time_of_day = 24  # Maximum value will be reached every day
        max_day_of_week = 7  # Maximum value will be reached every week
        df_changed['time_of_day'] = df.index.hour
        df_changed['day_of_week'] = df.index.dayofweek

        # Calculate sine-like functions for each time component
        for col in cols:
            if col == "pred_time_of_day_sin":
                df_changed['pred_time_of_day_sin'] = np.sin((2 * np.pi * df_changed['time_of_day']) / max_time_of_day)

            elif col == "pred_day_of_week_sin":
                df_changed['pred_day_of_week_sin'] = np.sin((2 * np.pi * df_changed['day_of_week']) / max_day_of_week)

            elif col == "pred_time_of_day_cos":
                df_changed['pred_time_of_day_cos'] = np.cos((2 * np.pi * df_changed['time_of_day']) / max_time_of_day)

            elif col == "pred_day_of_week_cos":
                df_changed['pred_day_of_week_cos'] = np.cos((2 * np.pi * df_changed['day_of_week']) / max_day_of_week)

        # clean up
        df_changed = df_changed[cols]
        return df_changed
    
    def input_preprocessing_test(self,metadata, dataset):
        """
        helper function - deal with raw input data and prep it for ANN

        :return:
        """
        # ---------------------------
        # 2 - Various "minor" things
        # ---------------------------
        target = metadata["target_data"] 
        inputparams = metadata["input_data"]
        # if metadata[
        #     "target_data"] == "DARROW_VITO_PUMP:pH meting _VW 1":  # todo super hacky, data processing doesnt handle both direct strat + a param that occurs as input and as target
        #     list_to_select = []
        # else:
        list_to_select = [target] ## cf. geen ph in dit model format

        # add input features to list
        list_to_select.extend(inputparams)
        n_features = len(list_to_select)
        # dataset = dataset[list_to_select]

        # metadata updates
        resolution = pd.to_timedelta(metadata["resolution"])
        one_hour = pd.to_timedelta('1H')
        metadata["resolution_correctionfact"] = resolution / one_hour
        metadata["resolution_in_minutes"] = int(metadata["resolution"].split("T")[0])

        # clip all data to target data (aka the first col)
        # dataset = self.clip_to_target(dataset)
        # dataset_ori = dataset.copy()  # used just to save to disk

        # if there is missing data with the estimators, also remove these rows for all y and estimators
        # be mindfull that this will create samples (1-24hr) that "jump time"
        dataset = self.clip_to_estimators(dataset)

        # if metadata["remove_input"] is not None:
        #     dataset, metadata = self.remove_input(dataset=dataset, metadata=metadata)

        ## add sin and cos time series
        # select inputparams that contain 'cos' or 'sin'
        time_features = [col for col in inputparams if 'cos' in col or 'sin' in col]
        if time_features:
            time_features_df = self.get_time_dayweek(dataset, time_features)
            # Add these columns to the dataset in one go
            dataset[time_features_df.columns] = time_features_df
        # --------------------
        # 3 - rescale data
        # --------------------
        dataset, rescale_info = self.rescale_data(dataset=dataset,
                                            type_scaling=metadata["prediction_model"]["rescaling"],
                                            metadata=metadata,
                                            mode="predict")



        # --------------------------------------------
        # 4 - get inputs and target (estimator and y)
        # --------------------------------------------
        estimator, y = self.datset_to_input_target(dataset=dataset, metadata=metadata) # y = rescaled zeros, not needed that it is created here, so not ideal, but easiest solution for now

 
        return  estimator, dataset, rescale_info, metadata


    def input_preprocessing(self,metadata, dataset, mode="train"):
        """
        helper function - deal with raw input data and prep it for ANN

        :return:
        """
        if mode == "train" or mode == "check":
            # -------------------------
            # 1 - trim the dataframe
            # -------------------------
            # trim the dataframe "dataset" according to selected time-ranges in metadata["trim_dataset"]
            # check if "trim_dataset" is a provided key in the metadata dictionary. If its not a key, or the key is
            # defined as none, don't trim the dataset. If there is a list, trim the dataframe based on the first and second element
            #: the start and end datetime respectively.
            dataset = self.trim_dataset(dataset=dataset,
                                        metadata=metadata)

            # ---------------------------
            # 2 - Various "minor" things
            # ---------------------------
            target = metadata["target_data"]
            inputparams = metadata["input_data"]

            if metadata[
                "target_data"] == "DARROW_VITO_PUMP:pH meting _VW 1":  # todo super hacky, data processing doesnt handle both direct strat + a param that occurs as input and as target
                list_to_select = []
            else:
                list_to_select = [target]

            # add input features to list
            list_to_select.extend(inputparams)
            n_features = len(list_to_select)
            dataset = dataset[list_to_select]

            # metadata updates
            resolution = pd.to_timedelta(metadata["resolution"])
            one_hour = pd.to_timedelta('1H')
            metadata["resolution_correctionfact"] = resolution / one_hour
            metadata["resolution_in_minutes"] = int(metadata["resolution"].split("T")[0])

            # clip all data to target data (aka the first col)
            dataset = self.clip_to_target(dataset)
            dataset_ori = dataset.copy()  # used just to save to disk

            # if there is missing data with the estimators, also remove these rows for all y and estimators
            # be mindfull that this will create samples (1-24hr) that "jump time"
            dataset = self.clip_to_estimators(dataset)

            if metadata["remove_input"] is not None:
                dataset, metadata = self.remove_input(dataset=dataset, metadata=metadata)


            # --------------------
            # 3 - rescale data
            # --------------------
            dataset, rescale_info = self.rescale_data(dataset=dataset,
                                                type_scaling=metadata["prediction_model"]["rescaling"],
                                                metadata=metadata,
                                                mode=mode)



            # --------------------------------------------
            # 4 - get inputs and target (estimator and y)
            # --------------------------------------------
            estimator, y = self.datset_to_input_target(dataset=dataset, metadata=metadata)

            # --------------------------------------------------
            # 5 - subset selection (RWA, DWF, omit bad data,...)
            # --------------------------------------------------
            # not needed for RHDHV onboarding, but available in VITO code

            # --------------------
            # 6 - train test set
            # --------------------
            # not needed for RHDHV onboarding, this is done apriori (cf train.parquet and test.parquet


            if metadata["create_val_set"]:
                x_train, x_val, y_train, y_val = self.train_to_val(x_train=estimator,
                                                            y_train=y,
                                                            percentage_val=metadata["percentage_val"])
            else:
                x_val = None
                y_val = None

            # --------------------
            # 7 - RNN/LSTM Things
            # --------------------
            # not needed for RHDHV onboarding, but available in VITO code
            input_dim2 = None
            
            return x_val, y_val, input_dim2, estimator, y, dataset, rescale_info, metadata, dataset_ori
        elif mode == "predict":
            estimator, dataset, rescale_info, metadata = self.input_preprocessing_test(metadata, dataset)
            return estimator, dataset, rescale_info, metadata



    def train(self, input_data: InputData, **kwargs) -> tuple[float, object]:
        """Train a model.

        Args:
            input_data (InputData): Preprocessed and validated training data.

        Returns:
            float: Number between (-inf, inf) indicating the model performance
            object: Any other object that can be used for testing. This object will be ignored
                by the infrastructure
        """

        # STEP 1: TRAIN COD MODEL
        # ------------------------
        # unpack the data
        dataset = pd.concat(input_data.values(), axis=1)
        MODE = "train"

        # rename variables to RHDHV
        self.cod_metadata["target_data"] = MAPPING[self.cod_metadata["target_data"]]
        self.cod_metadata["input_data"] = [MAPPING[x] for x in self.cod_metadata["input_data"]]

        dataset = dataset.rename(columns={ #suboptimal solution, but cannot be added to translations (doesn't work)
            'DARROW_VITO_PUMP:Geleidsbaarheidmeting_Manifold 1': "WDD_DARROW_TILBURG_INFLUENT:DARROW_INFLUENT_LIQ_COND_onl",
            'DARROW_VITO_PUMP:pred_day_of_week_cos':"pred_day_of_week_cos",
            'DARROW_VITO_PUMP:pred_day_of_week_sin':"pred_day_of_week_sin",
            'DARROW_VITO_PUMP:pred_time_of_day_cos':"pred_time_of_day_cos",
            'DARROW_VITO_PUMP:pred_time_of_day_sin':"pred_time_of_day_sin",
            'DARROW_VITO_PUMP:predict_precip_rhdhv_nowcast':"WDD_DARROW_TILBURG:DARROW_TENANT_PRECIPITATION_PREDICTION",
       })
        
        self.cod_metadata["simname"] = SIM_COD

        # START LOOP - A MODEL FOR EACH HOUR
        # ----------------------------------
        self._model_container = dict()  # to store models
        self._rescale_info = dict()
        for direct_t in range(self.cod_metadata["prediction_ahead"]):
            dataset_copy = dataset.copy()

            # get inputs and target (estimator and y)
            self.cod_metadata["single_timestep"] = direct_t

            x_val, y_val, input_dim2, estimator, y, dataset_copy, rescale_info, metadata, dataset_ori = self.input_preprocessing(
                self.cod_metadata, dataset_copy, mode=MODE)

            # Launches the model specified in simulation.py - usually, create_model is used here (model_type)
            model = self.create_model_R2MSE(
                input_dim=estimator.shape[1],
                output_dim=1,
                hidden_layers=self.cod_metadata["prediction_model"]["hidden_layers"],
                neurons=self.cod_metadata["prediction_model"]["neurons"],
                regl1=self.cod_metadata["prediction_model"]["regl1"],
                regl2=self.cod_metadata["prediction_model"]["regl2"],
                activation=self.cod_metadata["prediction_model"]["activation"],
                input_dim2=input_dim2,
                adamParam={"lr": self.cod_metadata["prediction_model"]["learning_rate"],
                           "b1": 0.9,
                           "b2": 0.999,
                           "e": 1e-7},
                lossfun=self.cod_metadata["prediction_model"]["lossfun"],
                r2mse_ratio=self.cod_metadata["prediction_model"]["r2mse_ratio"]
            )

            history = self.train_model(model,
                                       estimator,
                                       y,
                                       batch_size=self.cod_metadata["prediction_model"]["batch_size"],
                                       epochs=self.cod_metadata["prediction_model"]["epochs"],
                                       patience=self.cod_metadata["prediction_model"]["patience"],
                                       restore_weights=self.cod_metadata["prediction_model"]["restore_weights"])
            self._rescale_info[direct_t] = rescale_info
            self._model_container[direct_t] = model
            self._model = model

        # redo scaling here just for COD, since I only need this one (the on used in create_prediction_direct contains more columns other than TSS)
        scaler_cod = MinMaxScaler()
        cod_values = dataset[["DARROW_VITO_PUMP:CODeq"]]  # must be 2D
        rescaled_data = scaler_cod.fit_transform(cod_values)
        rescale_info_cod = scaler_cod
        self._rescale_info_cod = rescale_info_cod

        # STEP 2 : TRAIN COD feq MODEL
        # -----------------------------
        self.cod_metadata_codp["target_data"] = MAPPING[self.cod_metadata_codp["target_data"]]
        self.cod_metadata_codp["input_data"] = [MAPPING[x] for x in self.cod_metadata_codp["input_data"]]

        dataset = dataset.rename(columns={
                        'DARROW_VITO_PUMP:time_of_day_sin': 'time_of_day_sin', 
                        'DARROW_VITO_PUMP:time_of_day_cos': 'time_of_day_cos', 
                        'DARROW_VITO_PUMP:day_of_week_sin': 'day_of_week_sin', 
                        "DARROW_VITO_PUMP:day_of_week_cos": 'day_of_week_cos'
        })
        self.cod_metadata_codp["simname"] = SIM_CODp
        x_val, y_val, input_dim2, estimator, y, dataset, rescale_info, metadata, dataset_ori = self.input_preprocessing(
            self.cod_metadata_codp, dataset, mode="train")

        # Launches the model specified in simulation.py - usually, create_model is used here (model_type)
        model = self.create_model_R2MSE(
            input_dim=estimator.shape[1],
            output_dim=self.cod_metadata_codp["prediction_model"]["output_dim"],
            hidden_layers=self.cod_metadata_codp["prediction_model"]["hidden_layers"],
            neurons=self.cod_metadata_codp["prediction_model"]["neurons"],
            regl1=self.cod_metadata_codp["prediction_model"]["regl1"],
            regl2=self.cod_metadata_codp["prediction_model"]["regl2"],
            activation=self.cod_metadata_codp["prediction_model"]["activation"],
            input_dim2=input_dim2,
            adamParam={"lr": self.cod_metadata_codp["prediction_model"]["learning_rate"],
                       "b1": 0.9,
                       "b2": 0.999,
                       "e": 1e-7},
            lossfun=self.cod_metadata_codp["prediction_model"]["lossfun"],
            r2mse_ratio=self.cod_metadata_codp["prediction_model"]["r2mse_ratio"]
        )

        history = self.train_model(model,
                                   estimator,
                                   y,
                                   batch_size=self.cod_metadata_codp["prediction_model"]["batch_size"],
                                   epochs=self.cod_metadata_codp["prediction_model"]["epochs"],
                                   patience=self.cod_metadata_codp["prediction_model"]["patience"],
                                   restore_weights=self.cod_metadata_codp["prediction_model"]["restore_weights"])
        self._rescale_info_codp = rescale_info
        self._model_codp = model



        return float(history.model.get_metrics_result()["mse"]), None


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

    def flatten_results_with_lag_timeseries_direct(self,y_predict, ref, metadata):
        """

        :param y_predict:
        :param ref:
        :param metadata:
        :return:
        """
        # new arrays
        new_y_predict = []
        new_ref = []
        timestamp4plot = []
        new_ref_timestamps = []

        # indices for every prediction
        lst = list(range(len(y_predict.index)))
        lst = lst[0:: metadata["prediction_model"]["output_dim"]]

        # grab the nth prediction + target data from y_predict and "ref" aka target
        for ind in lst:
            new_y_predict.append(y_predict.iloc[ind, :].values)
            new_ref.append(ref.iloc[ind, :].values)
            # ref_timestamps = ref.index[ind]

            # grab correct timestamp
            timestamp4plot.append([ref.index[ind] + (
                        datetime.timedelta(minutes=metadata["resolution_in_minutes"]) * metadata["single_timestep"])])

        # cleaning up
        timestamp4plot_flat = [item for sublist in timestamp4plot for item in sublist]
        new_y_predict = [item for sublist in new_y_predict for item in sublist]
        new_y_predict_flat = pd.DataFrame(new_y_predict, index=timestamp4plot_flat)
        new_ref = pd.DataFrame(new_ref)
        new_ref_flat = pd.DataFrame(new_ref.values.flatten(), index=timestamp4plot_flat)
        predictdata = new_y_predict_flat
        targetdata = new_ref_flat

        return [predictdata, targetdata]

    def flatten_results_with_lag_timeseries(self,y_predict, ref, predahead, metadata):
        """

        :return:
        """
        minutes = int(metadata["resolution"].replace("T", ""))
        new_y_predict = []
        new_ref = []
        timestamp4plot = []
        lst = list(range(len(y_predict.index)))
        lst = lst[0::predahead]
        for ind in lst:
            new_y_predict.append(y_predict.iloc[ind, :].values)
            new_ref.append(ref.iloc[ind, :].values)
            timestamp4plot.append(
                [(ref.index[ind] + datetime.timedelta(minutes=minutes * x)) for x in range(predahead)])
        timestamp4plot_flat = [item for sublist in timestamp4plot for item in sublist]
        new_y_predict = [item for sublist in new_y_predict for item in sublist]
        new_y_predict_flat = pd.DataFrame(new_y_predict, index=timestamp4plot_flat)
        new_ref = pd.DataFrame(new_ref)
        new_ref_flat = pd.DataFrame(new_ref.values.flatten(), index=timestamp4plot_flat)
        predictdata = new_y_predict_flat
        targetdata = new_ref_flat

        return [predictdata, targetdata]


    def flatten_results_with_lag_timeseries_random(self,y_predict, ref, predahead, metadata, test_plot=False):
        """

        :return:
        """
        minutes = int(metadata["resolution"].replace("T", ""))

        # set up
        lst = list(range(len(y_predict.index)))
        new_y_predict = []
        new_ref = []
        timestamp4plot = []

        # loop over the full pred/ref dataset
        for ind, _ in enumerate(lst):
            # get datetimes for t t+1 t+2 ... because we only have a datetime for t
            new_curr_timeind = [(ref.index[ind] + datetime.timedelta(minutes=minutes * x)) for x in range(predahead)]
            timestamp4plot.append(new_curr_timeind)  # can be done in 1 line but ok

            # grab the values: ref and predict
            new_ref.append(list(ref.iloc[ind, :].values))
            new_y_predict.append(list(y_predict.iloc[ind, :].values))

        # unlist: pred - ref - datetimes
        temp_pred = [item for sublist in new_y_predict for item in sublist]
        temp_y = [item for sublist in new_ref for item in sublist]
        timestamp4plot_list = timestamp4plot
        timestamp4plot = [item for sublist in timestamp4plot for item in sublist]

        # create DataFrames
        new_y_predict_flat = pd.DataFrame(temp_pred, index=timestamp4plot).sort_index()
        new_ref_flat = pd.DataFrame(temp_y, index=timestamp4plot).sort_index()

        # set the dataframes to new variables for output (not necessary but ok)
        predictdata = new_y_predict_flat
        targetdata = new_ref_flat

        if test_plot:
            plt.figure()
            for timeindex, ref, predict in zip(timestamp4plot_list, new_ref, new_y_predict):
                plt.scatter(timeindex, ref, c='k')
                plt.scatter(timeindex, predict)
            plt.show()

        # group detailed data for detailed plot
        detail_data = [timestamp4plot_list, new_ref, new_y_predict]

        return [predictdata, targetdata, detail_data]

    def invboxcox(self,y, ld):
        if ld == 0:
            return (np.exp(y))
        else:
            return (np.exp(np.log(ld * y + 1) / ld))

    def convert_predictions(self,data, scalerinfo, metadata, minval=0, maxval=1):
        """

        :param data:
        :param scalerinfo:
        :return:
        """
        if metadata["prediction_model"]["rescaling"] == "minmax":
            # assuming we always put target as first column in dataset
            scalar_max = scalerinfo.data_max_[0]
            scalar_min = scalerinfo.data_min_[0]

            #  rescale back
            X = (((data - minval) / (maxval - minval)) * (scalar_max - scalar_min)) + scalar_min
        elif (metadata["prediction_model"]["rescaling"] == "boxcox") | (
                metadata["prediction_model"]["rescaling"] == "cuberoot"):

            # select bc lambda list
            lmbda = scalerinfo[0]  # 0 = bc lamda 1 = minmax max 2 = minmax min

            # select min max lists
            bcmax = scalerinfo[1]
            bcmin = scalerinfo[2]
            bcmax2 = scalerinfo[3]
            bcmin2 = scalerinfo[4]

            # inverse BC
            y_new = []
            for indx, col in enumerate(data):

                # inverse min max 2
                data1 = data[col]
                Xtemp = (data1 * (bcmax2[0] - bcmin2[0])) + bcmin2[0]

                # box cox
                if metadata["prediction_model"]["rescaling"] == "boxcox":
                    Xtemp = self.invboxcox(y=Xtemp,
                                      ld=lmbda[0])  # here we assume target always first column in dataset

                    # inverse min max
                    Xtemp = ((Xtemp - 0.000001) * (bcmax[0] - bcmin[0])) + bcmin[0]

                elif metadata["prediction_model"]["rescaling"] == "cuberoot":
                    Xtemp = np.power(Xtemp, 3)

                # put in list
                data[col] = Xtemp
            X = data

        return X

    def get_time_dayweekyear(self,df, test_plot=False):
        """
        datetime must be included in the df's index

        :return:
        """
        df['time_of_day'] = df.index.hour
        df['day_of_week'] = df.index.dayofweek
        df['day_of_year'] = df.index.dayofyear

        # Calculate sine-like functions for each time component
        max_time_of_day = 24  # Maximum value will be reached every day
        max_day_of_week = 7  # Maximum value will be reached every week
        max_day_of_year = 365  # Maximum value will be reached every year

        df['time_of_day_sin'] = np.sin((2 * np.pi * df['time_of_day']) / max_time_of_day)
        df['day_of_week_sin'] = np.sin((2 * np.pi * df['day_of_week']) / max_day_of_week)
        df['day_of_year_sin'] = np.sin((2 * np.pi * df['day_of_year']) / max_day_of_year)

        df['time_of_day_cos'] = np.cos((2 * np.pi * df['time_of_day']) / max_time_of_day)
        df['day_of_week_cos'] = np.cos((2 * np.pi * df['day_of_week']) / max_day_of_week)
        df['day_of_year_cos'] = np.cos((2 * np.pi * df['day_of_year']) / max_day_of_year)

        # clean up
        keep_these_cols = ["time_of_day_sin",
                           "day_of_week_sin",
                           "day_of_year_sin",
                           "time_of_day_cos",
                           "day_of_week_cos",
                           "day_of_year_cos"
                           ]
        df = df[keep_these_cols]

        # tesplot
        if test_plot:
            plt.figure(figsize=(15, 5))
            plt.subplot(3, 1, 1)
            plt.plot(df['time_of_day_sin'])
            plt.plot(df['time_of_day_cos'])
            plt.title('day')

            plt.subplot(3, 1, 2)
            plt.plot(df['day_of_week_sin'])
            plt.plot(df['day_of_week_cos'])
            plt.title('week')

            plt.subplot(3, 1, 3)
            plt.plot(df['day_of_year_sin'])
            plt.plot(df['day_of_year_cos'])
            plt.title('year')

            plt.show()

        df2 = df.copy()
        df2.rename(columns=MAPPING, inplace=True)

        return df2
    
    def compare_true_predicted_y(self, model, x_test, y_test, metadata, rescale_info):
        """
        wrapper for prediction and transformation to final results an evaluation criteria
        :return:
        """
        y_predict = pd.DataFrame(model.predict(x_test))

        # transform back to original values
        y_predict = self.convert_predictions(data=y_predict,
                                        metadata=metadata,
                                        scalerinfo=rescale_info)

        # prediction metric
        # prediction_mse = prediction_metric(y_predict,y_test)
        plot_lag_correction = False
        if metadata["prediction_ahead"] > 1:
            plot_lag_correction = True
        if plot_lag_correction:
            if metadata["prediction_model"]["splitdata"] in ["timeseries", "balanced_rainfall"]:
                if metadata["strategy"] not in ("direct", "direct_single"):
                    [predictdata, targetdata] = self.flatten_results_with_lag_timeseries(y_predict,
                                                                                    y_test,
                                                                                    metadata["prediction_model"][
                                                                                        "output_dim"],
                                                                                    metadata=metadata)
                else:
                    [predictdata, targetdata] = self.flatten_results_with_lag_timeseries_direct(y_predict, y_test, metadata)
            elif metadata["prediction_model"]["splitdata"] in ["random", "random_ts"]:
                [predictdata, targetdata, _] = self.flatten_results_with_lag_timeseries_random(y_predict, y_test,
                                                                                          metadata["prediction_model"][
                                                                                              "output_dim"],
                                                                                          metadata=metadata)

        else:
            if metadata["prediction_model"]["splitdata"] == "random":
                predictdata = y_predict
                targetdata = y_test
            elif metadata["prediction_model"]["splitdata"] == "timeseries":
                predictdata = y_predict
                predictdata.index = y_test.index
                targetdata = y_test
        rmsecalc = mean_squared_error(predictdata, targetdata, squared=False)
        return y_predict, y_test, rmsecalc

    def predict_and_transform(self, model, x_test, metadata, rescale_info, direct_t):
        """
        wrapper for prediction and transformation to final results

        :return:
        """
        y_predict = pd.DataFrame(model.predict(x_test), index = x_test.index, columns=[direct_t])

        # transform back to original values
        y_predict = self.convert_predictions(data=y_predict,
                                        metadata=metadata,
                                        scalerinfo=rescale_info)
        return y_predict

    def resample(self, df, rule="H"):
        """
        resample the dataframe to a certain frequency

        :param df:
        :param rule:
        :return:
        """
        df_resampled = df.resample(rule).mean()
        return df_resampled
    
    def predict(self, input_data: InputData, plot:bool = False, **kwargs) -> tuple[list[pd.DataFrame], object]:
        """Run a prediction with a trained model.

        Args:
            input_data (InputData): Prediction data.

        Returns:
            list[pd.DataFrame]: List of dataframes with predictions
            object: Any other object that can be used for testing. This object will be ignored
                by the infrastructure
        """
        MODE = "predict"

        ## resample input data to hourly
        for key, value in input_data.items():
            input_data[key] = self.resample(value, rule="H")

        dataset = pd.concat(input_data.values(), axis=1)
        # if a nan occurs in first line, remove it

        # STEP 1 - predict COD
        # ---------------------------------

        # START LOOP - A MODEL FOR EACH HOUR
        # ----------------------------------
        for direct_t in range(self.cod_metadata["prediction_ahead"]):
            dataset_copy = dataset.copy()

            # get inputs and target (estimator and y)
            self.cod_metadata["single_timestep"] = direct_t
            estimator, dataset_copy, rescale_info, metadata= self.input_preprocessing(
                self.cod_metadata, dataset_copy,mode=MODE)
            # NOTE: dataset contains now also target column, which contains dummy values. This is because code further on expects this. However, nothing is used of this in the end.

            # prepare for prediction
            model = self._model_container[direct_t]
            x_test = estimator

            # predict
            y_predict = self.predict_and_transform(model, x_test, metadata, rescale_info, direct_t)

            # assimilate data for next stage model - collect all predictions in one dataframe
            # --------------------------------------------------------------------------------
            if direct_t == 0:
                predict_assemble = y_predict
            else:
                predict_assemble = pd.concat([predict_assemble, y_predict], axis=1)
            
            ## NOTE: performance seems off for this model with new data!!! Checked whether correct rescaling is done and if correct model is used each time, this seems fine TODO: OR is this due to faster training??
        
        ## TODO: remove
        # Quick plot of predict_assemble
        # fig, ax = plt.subplots(figsize=(10, 5))
        # for i, col in enumerate(predict_assemble.columns):
        #     predict_assemble[col].plot(ax=ax, label=f"Horizon t+{i}")
        # ax.set_title("Predicted COD for each forecast horizon")
        # ax.set_xlabel("Time")
        # ax.set_ylabel("Predicted COD")
        # ax.legend(title="Horizon")
        # fig.tight_layout()
        # fig.show()
        # plt.close(fig)
        # STEP 2 COD to CODp transformation
        # ----------------------------------
        # PREDICT CODp (convert COD results to CODp)
        # ------------------------------------------
        # time of COD value
        cod_times = predict_assemble.index 

        # placeholder resulting df
        cod_feq_all = pd.DataFrame(index=cod_times)  # or use cod_times if that's more accurate

        for it, cod_value_col in enumerate(predict_assemble):
            time_indices_of_interest_shifted = cod_times + pd.to_timedelta(it, unit="h")
            data_to_scale = pd.DataFrame(predict_assemble[cod_value_col]) 
            data_to_scale.columns = ["DARROW_VITO_PUMP:CODeq"]
            cod_value_rescaled = self._rescale_info_cod.transform(data_to_scale)
            cod_df = pd.DataFrame(cod_value_rescaled, index=time_indices_of_interest_shifted)
            input_data_time = self.get_time_dayweekyear(cod_df.copy(), test_plot=False)
            cols2keep = [col for col in self.cod_metadata_codp["input_data"] if col != "DARROW_VITO_PUMP:CODeq"]
            input_data_time = input_data_time[cols2keep]
            scaler_time = MinMaxScaler()
            rescaled_data_time = scaler_time.fit_transform(input_data_time)
            # Convert rescaled_data_time (numpy array) back to DataFrame
            rescaled_data_time = pd.DataFrame(
                rescaled_data_time,
                index=input_data_time.index  # same index as cod_df
            )
            # Merge cod_df and rescaled_data_time
            merged_df = pd.concat([cod_df, rescaled_data_time], axis=1)

            # predict (convert COD to) cod feq
            cod_feq = self._model_codp.predict(merged_df)
            cod_feq_rescaled = self.convert_predictions(data=cod_feq,
                                                   metadata=self.cod_metadata_codp,
                                                   scalerinfo=self._rescale_info_codp)

            # append
            # -------
            # Make sure cod_feq_rescaled is a flat array
            cod_feq_rescaled = np.ravel(cod_feq_rescaled)  # ensures it's 1D

            # Add to DataFrame
            cod_feq_all[f"t+{it}"] = cod_feq_rescaled

        predict_data = self.timeseries_to_dump(cod_feq_all)

        return predict_data, None
    
    def check_prediction(self, input_data: InputData, plot:bool = False, **kwargs) -> tuple[list[pd.DataFrame], object]:
        """Run a prediction with a trained model, with data for which the true values are known, to enable performance evaluation.

        Args:
            input_data (InputData): Prediction data.

        Returns:
            list[pd.DataFrame]: List of dataframes with predictions
            object: Any other object that can be used for testing. This object will be ignored
                by the infrastructure
        """
        MODE = "check"
        dataset = pd.concat(input_data.values(), axis=1)

        # STEP 1 - predict COD
        # ---------------------------------

        # START LOOP - A MODEL FOR EACH HOUR
        # ----------------------------------
        for direct_t in range(self.cod_metadata["prediction_ahead"]):
            dataset_copy = dataset.copy()

            # get inputs and target (estimator and y)
            self.cod_metadata["single_timestep"] = direct_t
            x_val, y_val, input_dim2, estimator, y, dataset_copy, rescale_info, metadata, dataset_ori = self.input_preprocessing(
                self.cod_metadata, dataset_copy,mode=MODE)

            # prepare for prediction
            model = self._model_container[direct_t]
            x_test = estimator
            y_test = y

            # predict
            y_predict, y_test, rsmecalc = self.compare_true_predicted_y(model, x_test, y_test, metadata, rescale_info,
                                                                dataset_copy)


            # assimilate data for overview plot
            # ---------------------------------
            if direct_t == 0:
                y_predict.index = y_test.index
                predict_assemble = y_predict
                target_assemble = y_test
            else:
                y_predict.index = y_test.index
                predict_assemble = pd.concat([predict_assemble, y_predict], axis=1)
                target_assemble = pd.concat([target_assemble, y_test], axis=1)

        # plot overall results
        # --------------------

        # 1:1
        # Set up the plot
        predict_assemble.columns = target_assemble.columns
        columns = predict_assemble.columns
        predict_assemble = predict_assemble.dropna()
        target_assemble = target_assemble.dropna()

        if plot:
            fig = plt.figure(figsize=(8, 8))
            colors = cm.viridis(np.linspace(0, 1, len(columns)))

            # Plot 1:1 line
            plt.plot([target_assemble.min().min(), target_assemble.max().max()],
                     [target_assemble.min().min(), target_assemble.max().max()],
                     'k--', label='1:1 line')

            # Plot each time step
            nRMSE_list = []
            for i, col in enumerate(columns):
                y_true = target_assemble[col]
                y_pred = predict_assemble[col]
                rmse = mean_squared_error(y_true, y_pred, squared=False)
                target_min = y_true.min()
                target_max = y_true.max()
                nrmse = rmse / (target_max - target_min)
                nRMSE_list.append(nrmse)
                plt.scatter(y_true, y_pred, alpha=0.5, color=colors[i], label=f'{col} (RMSE={rmse:.2f})')
            avg_nRMSE = np.mean(nRMSE_list)

            # Final plot adjustments
            plt.xlabel('Actual')
            plt.ylabel('Predicted')
            plt.title(f'1:1 Scatter Plot of Predictions vs Actuals. normalized RMSE={avg_nRMSE:.2f}')
            plt.legend(loc='best', fontsize='small')
            plt.grid(True)
            plt.axis('equal')
            plt.tight_layout()

            plt.show()

        # STEP 2 COD to CODp transformation
        # ----------------------------------
        # PREDICT CODp (convert COD results to CODp)
        # ------------------------------------------
        # time of COD value
        cod_times = predict_assemble.index

        # placeholder resulting df
        cod_feq_all = pd.DataFrame(index=predict_assemble.index)  # or use cod_times if that's more accurate

        for it, cod_value_col in enumerate(predict_assemble):
            time_indices_of_interest_shifted = cod_times + pd.to_timedelta(it, unit="h")
            data_to_scale = pd.DataFrame(predict_assemble[cod_value_col])
            data_to_scale.columns = ["DARROW_VITO_PUMP:CODeq"]
            cod_value_rescaled = self._rescale_info_cod.transform(data_to_scale)
            cod_df = pd.DataFrame(cod_value_rescaled, index=time_indices_of_interest_shifted)
            input_data_time = self.get_time_dayweekyear(cod_df.copy(), test_plot=False)
            cols2keep = [col for col in self.cod_metadata_codp["input_data"] if col != "DARROW_VITO_PUMP:CODeq"]
            input_data_time = input_data_time[cols2keep]
            scaler_time = MinMaxScaler()
            rescaled_data_time = scaler_time.fit_transform(input_data_time)
            # Convert rescaled_data_time (numpy array) back to DataFrame
            rescaled_data_time = pd.DataFrame(
                rescaled_data_time,
                index=input_data_time.index  # same index as cod_df
            )
            # Merge cod_df and rescaled_data_time
            merged_df = pd.concat([cod_df, rescaled_data_time], axis=1)

            # predict (convert COD to) cod feq
            cod_feq = self._model_codp.predict(merged_df)
            cod_feq_rescaled = self.convert_predictions(data=cod_feq,
                                                   metadata=self.cod_metadata_codp,
                                                   scalerinfo=self._rescale_info_codp)

            # append
            # -------
            # Make sure cod_feq_rescaled is a flat array
            cod_feq_rescaled = np.ravel(cod_feq_rescaled)  # ensures it's 1D

            # Add to DataFrame
            cod_feq_all[f"t+{it}"] = cod_feq_rescaled

        # Sanity check plotting
        # ---------------------
        # Parameters
        n_examples_to_plot = 5
        max_examples = min(n_examples_to_plot, len(predict_assemble))

        # Choose random row indices
        example_indices = random.sample(range(len(predict_assemble)), max_examples)

        # Get forecast horizon length
        horizon = cod_feq_all.shape[1]
        time_steps = [f"t+{i}" for i in range(horizon)]

        # Plot
        if plot:
            fig, axs = plt.subplots(max_examples, 1, figsize=(10, 3 * max_examples), sharex=True)

            if max_examples == 1:
                axs = [axs]  # make it iterable

            for ax, idx in zip(axs, example_indices):
                cod_series = predict_assemble.iloc[idx].values
                true_series = target_assemble.iloc[idx].values

                pred_series = cod_feq_all.iloc[idx].values

                ax.plot(time_steps, cod_series, label='Predicted COD', marker='o')
                ax.plot(time_steps, true_series, label='Target COD', marker='.')
                ax.plot(time_steps, pred_series, label='Predicted CODfeq', marker='x')
                ax.set_title(f"Sample index: {idx}")
                ax.set_ylabel("COD")
                ax.legend()

            axs[-1].set_xlabel("Forecast Horizon")
            plt.tight_layout()
            plt.show()

        predict_data = self.timeseries_to_dump(cod_feq_all)

        return predict_data, None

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
        model.load_metadata(SIM_CODp)
        model.predict_ahead_hours = model.metadata["prediction_ahead"]  # needed for prediction models

        return model
