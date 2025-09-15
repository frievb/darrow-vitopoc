from twinn_ml_interface.interface import ModelInterfaceV4
import logging

from os import PathLike
from pathlib import Path
import pickle
import datetime
from copy import deepcopy

import pandas as pd
import numpy as np

from twinn_ml_interface.input_data import InputData
from twinn_ml_interface.objectmodels import (
    Configuration,
    DataLabelConfigTemplate,
    DataLevel,
    MetaDataLogger,
    ModelCategory,
    PredictionType,
    TrainWindowSizePriority,
    UnitTag,
    UnitTagTemplate,
    WindowViability,
    RelativeType,
    Tag,
    Unit,
)
from .. import FutureOther


class FutureOtherMetaModel:
    model_type_name: str = "futureothermetamodel"
    # It's a bit weird that this is anomaly but the way the predictions work in the infrastructure
    # makes anomaly more suitable for the output of these models
    model_category: ModelCategory = ModelCategory.ANOMALY
    base_features: dict[DataLevel, list[UnitTag]] | None = {
        DataLevel.SENSOR: ["WDD_DARROW_TILBURG_AT2:DARROW_AERATION_T_TEMP_onl",
                           "WDD_DARROW_TILBURG_INFLUENT:DARROW_INFLUENT_LIQ_FLOW_onl"],
        DataLevel.WEATHER: ["WDD_DARROW_TILBURG:DARROW_TENANT_PRECIPITATION_PREDICTION"]
    }
    target: str | None = None
    targets: list[str] | None = None

    def __init__(self, target: str):
        self.target = target  # This is not used

    @staticmethod
    def get_target_template() -> UnitTagTemplate | UnitTag:
        """
        This is a fake target
        """
        return UnitTag.from_string("WDD_DARROW_TILBURG_INFLUENT:DARROW_INFLUENT_LIQ_COND_onl")

    @staticmethod
    def get_data_config_template() -> list[DataLabelConfigTemplate]:
        return [
            DataLabelConfigTemplate(
                data_level=DataLevel.SENSOR,
                unit_tag_templates=[
                    UnitTagTemplate(
                        [RelativeType.SELF],
                        [
                            Tag(mapping={"DARROW_INFLUENT": "DARROW_INFLUENT_INTERNAL_LIQ_FLOW_onl"}),
                            Tag(mapping={"DARROW_INFLUENT": "DARROW_INFLUENT_INTERNAL_LIQ_PH_onl"}) # Needed only for the pH model
                        ]
                    ),
                    UnitTag.from_string("WDD_DARROW_TILBURG_AT2:DARROW_AERATION_T_TEMP_onl"),
                ],
                max_lookback=datetime.timedelta(hours=24 * 3),
            ),
            DataLabelConfigTemplate(
                data_level=DataLevel.WEATHER,
                unit_tag_templates=[
                    UnitTag.from_string(
                        "WDD_DARROW_TILBURG_NOORD:PURE_DARROW_VITO_PRECIPITATION_PREDICTION"),
                ],
                max_lookback=datetime.timedelta(hours=24 * 3),
            )
        ]

    @staticmethod
    def get_result_template() -> UnitTagTemplate | UnitTag:
        return UnitTagTemplate(
            [RelativeType.SELF],
            [
                Tag("DARROW_INFLUENT_PH_PREDICTION"),
                Tag("DARROW_INFLUENT_BOD_CONC_PREDICTION"),
                Tag("DARROW_INFLUENT_COD_CONC_PREDICTION"),
                Tag("DARROW_INFLUENT_PTOT_CONC_PREDICTION"),
                Tag("DARROW_INFLUENT_NTOT_CONC_PREDICTION"),
                Tag("DARROW_INFLUENT_TSS_CONC_PREDICTION"),
                Tag("DARROW_INFLUENT_NO3_CONC_PREDICTION"),
            ],
        )

    @staticmethod
    def get_train_window_finder_config_template() -> (
            tuple[list[DataLabelConfigTemplate], TrainWindowSizePriority] | None
    ):
        return None

    @classmethod
    def initialize(cls, configuration: Configuration, logger: MetaDataLogger) -> ModelInterfaceV4:
        model = cls(configuration.target_name)
        model.configuration = configuration
        model.logger = logger
        model.targets = [f"{configuration.modelled_unit_code}:{tag.name}" for tag in
                         model.get_result_template().tags]
        return model

    def preprocess(self, input_data: InputData) -> InputData:
        return input_data

    def validate_input_data(
            self,
            input_data: InputData,
    ) -> WindowViability:
        return {PredictionType.ML: (True, None)}

    def create_models(self) -> dict[str, ModelInterfaceV4]:
        # Define SIM depending on the target
        SIM_dict = {
            ':DARROW_INFLUENT_PH_PREDICTION': "b2_ph", 
            ':DARROW_INFLUENT_BOD_CONC_PREDICTION': "b2_bod_2", 
            ':DARROW_INFLUENT_COD_CONC_PREDICTION': "b2_cod_go", 
            ':DARROW_INFLUENT_PTOT_CONC_PREDICTION':"b2_total_p" , 
            ':DARROW_INFLUENT_NTOT_CONC_PREDICTION': 'b2_total_n', 
            ':DARROW_INFLUENT_TSS_CONC_PREDICTION': "b2_tss_b", 
            ':DARROW_INFLUENT_NO3_CONC_PREDICTION': "b2_no3"

        }
        return {target: FutureOther(target, SIM_dict[target]) for target in self.targets}

    def train(self, input_data: InputData, **kwargs) -> tuple[float, object]:
        self.models = self.create_models()
        r2s = []
        for target, model in self.models.items():
            logging.info(f"Training for target {target}...")
            r2, _ = model.train(input_data, **kwargs)
            r2s.append(r2)
        return np.mean(r2s), {}

    def predict(self, input_data: InputData, **kwargs) -> tuple[list[pd.DataFrame], object]:
        predictions = []
        for target, model in self.models.items():
            logging.info(f"Predicting for target {target}...")
            list_df, _ = model.predict(deepcopy(input_data), **kwargs)
            if len(list_df) != 1:
                raise ValueError("Only one df should be returned")
            predictions.append(list_df[0])
        return predictions, {}

    def dump(self, foldername: PathLike, filename: str) -> None:
        """Dump from original models is ignored"""
        with open(Path(foldername) / (filename + ".pkl"), "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(
            foldername: PathLike, filename: str, configuration: Configuration,
            logger: MetaDataLogger
    ) -> ModelInterfaceV4:
        """Load from original models is ignored"""
        with open(Path(foldername) / (filename + ".pkl"), "rb") as f:
            model = pickle.load(f)

        model.configuration = configuration
        model.logger = logger

        return model


