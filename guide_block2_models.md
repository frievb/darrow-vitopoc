# pH model
this model will also work for: 
•	BOD, 
•	COD,
•	TotalP,
•	TotalN,
•	TSS
•	NO3

but VITO needs to export a data dump for these params (not done yet)
and the correct dictionary needs to be added in the simulation.py file (not done yet)

## DATA: The train and test data
* train and test data are made from the VITO repo:
  * the train and test parquet files are made in input_preprocessing.
  * Info for VITO:
```python
RHDHV_OUT_BLOCK2 = True
if RHDHV_OUT_BLOCK2:
    dataset2parquest4rhdhv_block2(dataset,metadata,pct=0.2)
    print('done')
```
* I just run that from a run_model.py run (specify the sim you want to generate data for cf. internal VITO word file!), and pause at `print('done')`

## Test the VITO code in RHDHV repo
* run `test_executor_ph.py` to test the full VITO code.
* models/block2_ph.py contains the block2 code
* i added references to this in the __init__.py's
* poc holds the inflow model (fyi)

## inside test_executor_ph.py
* we go to:
````python
executor.run_full_flow()
````
* ...to start the workflow.
* in `run_train_flow`, the following is called, but nothing really happens here
````python
preprocessed_data = model.preprocess(input_data)
````

# The specific B2 model: block2_ph.py
* see `darrow_vitopoc/models/block2_ph.py`, class VITOpred_ph`
* To pick your model, change `SIM = "b2_ph"` at row 41 of `block2_ph`, this refers to the different metadata files inside `darrow_vitopoc/simulation.py`
  * many block2 models use the exact same architecture, so you can just change this in `simulation.py`
  * NH4 and CODp however, will need a seperate onboarding, they don't follow this architecture!
* the rescaling etc, is done inside ```train``` itself
* we loop over 24 hours, and make 24 seperate models, cf:
````python
# START LOOP - A MODEL FOR EACH HOUR
# ----------------------------------
for direct_t in range(self.metadata["prediction_ahead"]):
    dataset_copy = dataset.copy()
````

* after training, i need to store each model & rescale info to self, and later load it for predict:
````python
self._rescale_info[direct_t] = rescale_info
self._model_container[direct_t] = model
````

* with ``direct_t`` being the T+N predictions (1-24 hour ahead prediction)

## the simulation.py config file

* currently, the simulation is set to run for 500 epochs. This will take quite some time. Recude this for testing
* The input data currently includes `pred_temp`, a prediction for air temperature and `pred_holidays`, indicating (0 or 1) the school holidays.
* I have ran the model without these 2, and it works fine, so if this is too difficult, it can be left out.

# NH4 model
* cf. test_executor_nh4.py
* cf. models/block2_nh4.py
I made some changes compared to the VITO repo to let it run smoothly.
* mse as loss function, and not our custom R2MSE loss function (had some issues getting it to run)
* slightly different selection of train/test (I did something fancy in the VITO repo, now its just 70/30 standard timeseries split)

# CODp model
#todo
