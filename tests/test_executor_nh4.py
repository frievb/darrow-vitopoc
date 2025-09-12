import logging
from pathlib import Path

from twinn_ml_interface.mocks import LocalConfig, ExecutorMock

from darrow_future.models.block2_nh4 import FutureNH4

import unittest


logging.basicConfig(level=logging.INFO)
logging.getLogger("sam").setLevel(logging.WARNING)


BASE_DIR = Path(__file__).parent.parent


class TestModelWithLocalExecutor(unittest.TestCase):
    def test_model_with_local_executor(self):

        def load_metadata(self, sim):
            from darrow_future.simulation import predictions
            self.metadata = predictions[sim]
            self.metadata['prediction_model']["epochs"] = 1

        FutureNH4.load_metadata = load_metadata

        config = LocalConfig(
            model=FutureNH4,
            train_data_path=BASE_DIR / "tests/testing_data/in/train_block2_NH4.parquet",
            prediction_data_path=BASE_DIR / "tests/testing_data/in/test_concentration_nh4.parquet",
            model_path=BASE_DIR / "tests/testing_data/interim/models",
            model_name="poc_model_vito_nh4",
            predictions_path=BASE_DIR / "tests/testing_data/out/predictions/predictions.parquet",
        )

        executor = ExecutorMock(config)
        executor.run_full_flow()
        assert True


if __name__ == "__main__":
    unittest.main()
