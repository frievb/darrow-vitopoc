import logging
from pathlib import Path

from twinn_ml_interface.mocks import LocalConfig, ExecutorMock

from darrow_vitopoc.models.block2_codp import VITOpred_codp

import unittest


logging.basicConfig(level=logging.INFO)
logging.getLogger("sam").setLevel(logging.WARNING)


BASE_DIR = Path(__file__).parent.parent


class TestModelWithLocalExecutor(unittest.TestCase):
    def test_model_with_local_executor(self):
        config = LocalConfig(
            model=VITOpred_codp,
            train_data_path=BASE_DIR / "tests/testing_data/in/train_block2_codp_combined.parquet",
            prediction_data_path=BASE_DIR / "tests/testing_data/in/test_block2_codp_combined.parquet",
            model_path=BASE_DIR / "tests/testing_data/interim/models",
            model_name="poc_model_vito_codp",
            predictions_path=BASE_DIR / "tests/testing_data/out/predictions/predictions.parquet",
        )

        executor = ExecutorMock(config)
        executor.run_full_flow()
        assert True


if __name__ == "__main__":
    unittest.main()
