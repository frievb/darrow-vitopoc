from twinn_ml_interface.interface import ModelInterfaceV4
from twinn_ml_interface.objectmodels import MetaDataLogger, Unit, UnitTag, Tag

from darrow_vitopoc.models.poc_24hr_full import VITOpred_flow_24hr_full
from twinn_ml_interface.mocks import ConfigurationMock
import unittest

import logging


logging.basicConfig(level=logging.DEBUG)


class TestModelFollowsInterface(unittest.TestCase):
    def test_model_follows_interface(self):
        configuration_mock = ConfigurationMock(
            target_name="DARROW_VITO_PUMP:DISCHARGE",
            modelled_unit_code="DARROW_VITO_PUMP",
            unit_properties=None,
            units=[Unit("DARROW_VITO_PUMP", "PURE_DARROW_VITO_PUMP", True)],
            unit_tags=[
                UnitTag(Unit("DARROW_VITO_PUMP", "PURE_DARROW_VITO_PUMP", True), Tag("DISCHARGE")),
                UnitTag(Unit("DARROW_VITO_PUMP", "PURE_DARROW_VITO_PUMP", True), Tag("PRECIPITATION")),
            ],
        )
        pocanomaly = VITOpred_flow_24hr_full.initialize(configuration_mock, MetaDataLogger())
        if not isinstance(pocanomaly, ModelInterfaceV4):
            raise TypeError(f"{VITOpred_flow_24hr_full.__name__} does not conform to the Protocol {ModelInterfaceV4.__name__}.")


if __name__ == "__main__":
    unittest.main()
