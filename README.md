# VITO-POC

A proof of concept implementation of a VITO model with `ModelInterfaceV4` to test the onboarding onto the DARROW platform.

## Getting started

* conda/pip venv python 3.10 (Maarten used conda)
* clone [twinn-ml-interface](https://github.com/RoyalHaskoningDHV/twinn-ml-interface)
* clone [annotation-protocol](https://github.com/RoyalHaskoningDHV/annotation-protocol)
* clone [darrow-poc](https://github.com/RoyalHaskoningDHV/darrow-poc)

* first install annotation-protocol:
  * go to terminal
  * activate conda/pip venv

  ```shell
  cd ./path/to/annotation-protocol
  pip install .
  cd ./path/to/twinn-ml-interface
  pip install .
  cd ./path/to/darrow-poc
  pip install .
  ```

* install requirements: ```conda install --file requirements.txt```

## Hierarchy

The preliminary hierarchy for the proof of concept is very simple. It consists of only one unit, which has three tags associated with it:

![Hierarchy](./images/hierarchy.png)
