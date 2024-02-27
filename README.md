# VITO-POC

A proof of concept implementation of a VITO model with `ModelInterfaceV4` to test the onboarding onto the DARROW platform.

Notes:
- Made a new folder called vito_poc
- My “onboarding” script is in vito_poc\pred_model.py
- You can see I added a VITOpred class inside darrow_poc\mocks\poc.py, this is where I did most of the “heavy lifting”
- Some functions are in vito_poc\pred_model.py however, for the creation of the train and test.parquet files, but this can be changed if needed.
- I also tried to run the unit tests in vito_poc\test_pred_model.py, but unit testing is something I have never done before so I’m not sure how to approach this 😊
- Vito_poc\simulation.py contains all my metadata I use for the ANN etc
- Vito_poc\readme.md and vitoreq.txt can guide you how I set up my environment + packages
-