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
            for target in self.targets:
                model = FutureOther(target)
                model.metadata['prediction_model']["epochs"] = 1
                models[target] = model
            return models

        FutureOtherMetaModel.create_models = create_models

        config = LocalConfig(
            model=FutureOtherMetaModel,
            train_data_path=BASE_DIR / "tests/testing_data/in/train_block2_pH meting _VW 1.parquet",
            prediction_data_path=BASE_DIR / "tests/testing_data/in/test_block2_pH meting _VW 1.parquet",
            model_path=BASE_DIR / "tests/testing_data/interim/models",
            model_name="poc_model_vito_ph",
            predictions_path=BASE_DIR / "tests/testing_data/out/predictions/predictions.parquet",
        )

        executor = ExecutorMock(config)
        executor.run_full_flow()
        assert True


if __name__ == "__main__":
    unittest.main()
