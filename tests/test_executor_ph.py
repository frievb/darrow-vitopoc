import logging
from pathlib import Path

from twinn_ml_interface.mocks import LocalConfig, ExecutorMock

from darrow_future.models.block2_ph import FutureOther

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

        FutureOther.load_metadata = load_metadata

        config = LocalConfig(
            model=FutureOther,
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
