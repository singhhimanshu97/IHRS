# Data

Everything needed to run the experiments is in this folder (about 18 MB).

| File | Rows | Source | Used for |
|---|---|---|---|
| `hcahps/ratings.csv` | 4,615 hospitals | CMS HCAHPS patient survey | 9 feature star ratings and the overall `Hospital Rating` (target) |
| `hcahps/<feature>.csv`, `hcahps/overall.csv` | 4,615 each | CMS HCAHPS patient survey | sub-questions (percentages, linear mean scores) for stage 1 of EEHRP; last column = star rating of the feature |
| `severity/epileptic_seizure.csv` | 11,500 | [Epileptic Seizure Recognition, Kaggle](https://www.kaggle.com/datasets/harunshimanto/epileptic-seizure-recognition) | severity prediction, 5 classes with 2,300 samples each |
| `severity/fetal_health.csv` | 2,126 | [Cardiotocography, UCI](https://doi.org/10.24432/C51S4N) | severity prediction, 3 classes (1,655 / 295 / 176) |
| `medicare/hospitals.csv` | 2,558 hospitals | CMS Medicare Inpatient Hospitals by Provider and Service (2022), geocoded | hospital locations; `ccn` equals `id` in HCAHPS |
| `medicare/hospital_services.csv` | 123,772 | same | average total payment per hospital and DRG = medical test cost |
| `patients/patients.csv` | 1,338 patients | insurance records (age, sex, BMI, children, smoker, region, charges) with an assigned disease group | patients of the recommendation study |

## Processing

* **Missing ratings.** CMS publishes no overall star rating for 1,542 of the 4,615 hospitals. Their overall rating
  is set to 3 (the median). `results/tables/Rating_models_rated_hospitals_only.txt` scores all models only on test
  hospitals with an official rating.
* **Medicare.** `scripts/prepare_medicare.py` builds both files from the CMS table with geocoded coordinates and a
  disease group per DRG. Rows without coordinates or disease group are dropped.

## Simulated quantities

No public dataset links patients to hospitals, so these are drawn with the fixed seed in
`ihrs/recommendation/scenario.py`: patient home locations, the severity samples each patient holds, transport
charges, consultation times and accommodation price factors.
