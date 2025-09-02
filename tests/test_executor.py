import logging
from pathlib import Path

from twinn_ml_interface.mocks import LocalConfig, ExecutorMock

from darrow_future.models.poc_24hr_full import FutureInfluentLevel

import unittest


logging.basicConfig(level=logging.INFO)
logging.getLogger("sam").setLevel(logging.WARNING)


BASE_DIR = Path(__file__).parent.parent


# class TestModelWithLocalExecutor(unittest.TestCase):
#     def test_model_with_local_executor(self):
#         config = LocalConfig(
#             model=VITOpred,
#             train_data_path=BASE_DIR / "tests/testing_data/in/train.parquet",
#             prediction_data_path=BASE_DIR / "tests/testing_data/in/test.parquet",
#             model_path=BASE_DIR / "tests/testing_data/interim/models",
#             model_name="poc_model_vito",
#             predictions_path=BASE_DIR / "tests/testing_data/out/predictions/predictions.parquet",
#         )
#         executor = ExecutorMock(config)
#         executor.run_full_flow()
#         assert True

# class TestModelWithLocalExecutor(unittest.TestCase):
#     def test_model_with_local_executor(self):
#         config = LocalConfig(
#             model=VITOpred_flow_24hr,
#             train_data_path=BASE_DIR / "tests/testing_data/in/train24hr_not_resc.parquet",
#             prediction_data_path=BASE_DIR / "tests/testing_data/in/test24hr_not_resc.parquet",
#             model_path=BASE_DIR / "tests/testing_data/interim/models",
#             model_name="poc_model_vito_24hr",
#             predictions_path=BASE_DIR / "tests/testing_data/out/predictions/predictions.parquet",
#         )
#
#         executor = ExecutorMock(config)
#         executor.run_full_flow()
#         assert True

class TestModelWithLocalExecutor(unittest.TestCase):
    def test_model_with_local_executor(self):


        def load_metadata(self, sim):
            from darrow_future.simulation import predictions
            self.metadata = predictions[sim]
            self.metadata['prediction_model']["epochs"] = 1

        FutureInfluentLevel.load_metadata = load_metadata

        config = LocalConfig(
            model=FutureInfluentLevel,
            train_data_path=BASE_DIR / "tests/testing_data/in/train24hr_not_resc_full.parquet",
            prediction_data_path=BASE_DIR / "tests/testing_data/in/test24hr_not_resc_full.parquet",
            model_path=BASE_DIR / "tests/testing_data/interim/models",
            model_name="poc_model_vito_24hr_full",
            predictions_path=BASE_DIR / "tests/testing_data/out/predictions/predictions.parquet",
        )
        executor = ExecutorMock(config)
        executor.run_full_flow()
        assert True



if __name__ == "__main__":
    unittest.main()
