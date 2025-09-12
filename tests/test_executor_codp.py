import logging
from pathlib import Path

from twinn_ml_interface.mocks import LocalConfig, ExecutorMock

from darrow_future.models.block2_codp import FutureCODP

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

        def load_metadata_codp(self, sim_cod, sim_codp):
            from darrow_future.simulation import predictions
            self.cod_metadata = predictions[sim_cod]
            self.cod_metadata_codp = predictions[sim_codp]

            self.cod_metadata['prediction_model']["epochs"] = 1
            self.cod_metadata_codp['prediction_model']["epochs"] = 1

        FutureCODP.load_metadata = load_metadata
        FutureCODP.load_metadata_codp = load_metadata_codp


        config = LocalConfig(
            model=FutureCODP,
            train_data_path=BASE_DIR / "tests/testing_data/in/train_block2_codp_combined.parquet",
            prediction_data_path=BASE_DIR / "tests/testing_data/in/test_concentration_cod_go.parquet",
            model_path=BASE_DIR / "tests/testing_data/interim/models",
            model_name="poc_model_vito_codp",
            predictions_path=BASE_DIR / "tests/testing_data/out/predictions/predictions.parquet",
        )

        executor = ExecutorMock(config)
        executor.run_full_flow()
        assert True


if __name__ == "__main__":
    unittest.main()
