import logging
from pathlib import Path

from twinn_ml_interface.interface import ModelInterfaceV4
from twinn_ml_interface.mocks import LocalConfig, ExecutorMock
import unittest

from darrow_future import FutureOther
from darrow_future.models.future_other_metamodel import FutureOtherMetaModel

logging.basicConfig(level=logging.INFO)
logging.getLogger("sam").setLevel(logging.WARNING)


BASE_DIR = Path(__file__).parent.parent


class TestModelWithLocalExecutor(unittest.TestCase):
    def test_model_with_local_executor(self):

        def create_models(self) -> dict[str, ModelInterfaceV4]:
            models = {}
            SIM_dict = {
                ':DARROW_INFLUENT_PH_PREDICTION': "b2_ph", 
                ':DARROW_INFLUENT_BOD_CONC_PREDICTION': "b2_bod_2", 
                ':DARROW_INFLUENT_COD_CONC_PREDICTION': "b2_cod_go", 
                ':DARROW_INFLUENT_PTOT_CONC_PREDICTION':"b2_total_p" , 
                ':DARROW_INFLUENT_NTOT_CONC_PREDICTION': 'b2_total_n', 
                ':DARROW_INFLUENT_TSS_CONC_PREDICTION': "b2_tss_b", 
                ':DARROW_INFLUENT_NO3_CONC_PREDICTION': "b2_no3"

            }
            for target in self.targets:
                model = FutureOther(target, SIM_dict[target])
                model.metadata['prediction_model']["epochs"] = 1
                models[target] = model
            return models

        FutureOtherMetaModel.create_models = create_models

        config = LocalConfig(
            model=FutureOtherMetaModel,
            train_data_path=BASE_DIR / "tests/testing_data/in/train_block2_combined_others.parquet",
            prediction_data_path=BASE_DIR / "tests/testing_data/in/test_other_conc.parquet",
            model_path=BASE_DIR / "tests/testing_data/interim/models",
            model_name="poc_model_vito_ph",
            predictions_path=BASE_DIR / "tests/testing_data/out/predictions/predictions.parquet",
        )

        executor = ExecutorMock(config)
        executor.run_full_flow()
        assert True


if __name__ == "__main__":
    unittest.main()
