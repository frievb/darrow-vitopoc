from os import PathLike
from pathlib import Path

import dill as pickle
import numpy as np
import pandas as pd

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