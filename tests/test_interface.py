from twinn_ml_interface.interface import ModelInterfaceV4
from twinn_ml_interface.objectmodels import MetaDataLogger

from vito_poc.models.poc import VITOpred
from darrow_poc.mocks import InfraConfigurationMock
import unittest

import logging


logging.basicConfig(level=logging.DEBUG)


class TestModelFollowsInterface(unittest.TestCase):
    def test_model_follows_interface(self):
        pocanomaly = VITOpred.initialize(InfraConfigurationMock(), MetaDataLogger())
        if not isinstance(pocanomaly, ModelInterfaceV4):
            raise TypeError(f"{VITOpred.__name__} does not conform to the Protocol {ModelInterfaceV4.__name__}.")


if __name__ == "__main__":
    unittest.main()
