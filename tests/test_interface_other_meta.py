from twinn_ml_interface.interface import ModelInterfaceV4
from twinn_ml_interface.objectmodels import MetaDataLogger, Unit, UnitTag, Tag

from twinn_ml_interface.mocks import ConfigurationMock
import unittest

import logging

from darrow_future.models.future_other_metamodel import FutureOtherMetaModel

logging.basicConfig(level=logging.DEBUG)


class TestModelFollowsInterface(unittest.TestCase):
    def test_model_follows_interface(self):
        configuration_mock = ConfigurationMock(
            target_name="DARROW_VITO_PUMP:TEST",
            modelled_unit_code="DARROW_VITO_PUMP",
            unit_properties=None,
            units=[Unit("DARROW_VITO_PUMP", "PURE_DARROW_VITO_PUMP", True)],
            unit_tags=[
                UnitTag(Unit("DARROW_VITO_PUMP", "PURE_DARROW_VITO_PUMP", True), Tag("DISCHARGE")),
                UnitTag(Unit("DARROW_VITO_PUMP", "PURE_DARROW_VITO_PUMP", True), Tag("PRECIPITATION")),
            ],
        )
        future_other = FutureOtherMetaModel.initialize(configuration_mock, MetaDataLogger())
        if not isinstance(future_other, ModelInterfaceV4):
            raise TypeError(f"{FutureOtherMetaModel.__name__} does not conform to the Protocol {ModelInterfaceV4.__name__}.")


if __name__ == "__main__":
    unittest.main()
