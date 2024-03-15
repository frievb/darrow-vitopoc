import logging
from pathlib import Path

from twinn_ml_interface.mocks import LocalConfig, ExecutorMock

from vito_poc.models.poc import VITOpred
from vito_poc.pred_model import vito_to_parquet

import unittest


logging.basicConfig(level=logging.INFO)
logging.getLogger("sam").setLevel(logging.WARNING)


BASE_DIR = Path(__file__).parent.parent


class TestModelWithLocalExecutor(unittest.TestCase):
    def test_model_with_local_executor(self):
        config = LocalConfig(
            model=VITOpred,
            train_data_path=BASE_DIR / "tests/testing_data/in/train.parquet",
            prediction_data_path=BASE_DIR / "tests/testing_data/in/test.parquet",
            model_path=BASE_DIR / "tests/testing_data/interim/models",
            model_name="poc_model_vito",
            predictions_path=BASE_DIR / "tests/testing_data/out/predictions/predictions.parquet",
        )
        input_data_path = BASE_DIR / "tests/testing_data/in/inflow_input_pre_dwf.csv"
        vito_to_parquet(config, input_data_path)

        executor = ExecutorMock(config)
        executor.run_full_flow()
        assert True


if __name__ == "__main__":
    unittest.main()
