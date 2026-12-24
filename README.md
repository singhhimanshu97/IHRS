# IHRS: Intelligent Hospital Recommendation System

Code, data and results for

> **Intelligent Hospital Recommendation System using Federated Ensemble Learning and Cost-optimal Matching**
> [Himanshu Singh](https://scholar.google.com/citations?user=tCCF5r0AAAAJ&hl=en), [Ajay Pratap](https://iitbhu.ac.in/dept/cse/people/ajaycse), [Sajal K. Das](https://scholar.google.com/citations?user=mbaG-mQAAAAJ&hl=en)

IHRS predicts hospital star ratings, predicts patient severity, and assigns patients to hospitals at minimum total cost.

| Part | Proposed | Baselines |
|---|---|---|
| Hospital rating (Alg. 1) | **EEHRP** `ihrs/rating/eehrp.py` | 1D CNN, SCNN, TFNN, XGBoost, KNN, RF `ihrs/rating/baselines.py`; FedAvg `ihrs/rating/fedavg.py` |
| Patient severity (Alg. 2) | **FVBSP** `ihrs/severity/fvbsp.py` | FedAvg, MuPFL, DeepRF `ihrs/severity/baselines.py` |
| Hospital recommendation (Alg. 3) | **CHR** `ihrs/recommendation/chr.py` | TCSM, FCFS `ihrs/recommendation/baselines.py` |

* All results on one page: [`results/RESULTS.md`](results/RESULTS.md)
* All hyperparameters: [`docs/HYPERPARAMETERS.md`](docs/HYPERPARAMETERS.md) (set in `ihrs/config.py`)
* All datasets: [`data/README.md`](data/README.md) (included, no download needed)

## Run the experiments

```bash
git clone https://github.com/singhhimanshu97/IHRS.git
cd IHRS
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python run_all.py --quick            # test run with small settings, about 3 minutes, writes to results_quick/
python run_all.py                    # all experiments, about 25 minutes, writes to results/
```

No GPU is needed. The times are for a 2-core CPU with 8 GB of memory. The pinned versions need Python 3.12 or newer (tested with 3.13).

| Command | Results |
|---|---|
| `python run_all.py --only rating` | Figs. 5b, 6, 7, 8 |
| `python run_all.py --only rating_robustness` | Tables 5, 6 |
| `python run_all.py --only rating_latency` | Fig. 9a |
| `python run_all.py --only severity` | Figs. 9b, 10, 11, Tables 7, 8 |
| `python run_all.py --only recommendation` | Figs. 3, 4, 5a, Table 4 |

Other options: `--seed 1` changes the random seed, `--out folder` the output folder, and `--seizure-task binary` uses
seizure vs. non-seizure labels instead of the five severity classes.

## Outputs

The results are numbers in tab-separated text files; no plots are drawn. The numbers behind every figure are in
`results/figure_data/<name>.txt` and the tables in `results/tables/<name>.txt`.

| Paper | File name | Paper | File name |
|---|---|---|---|
| Fig. 3a | `Treatment_cost` | Fig. 7b | `MAE` |
| Fig. 3b | `Patients_ratings` | Fig. 8 | `SHAP`, `SHAP_values` |
| Fig. 4a | `Total_cost` | Fig. 9a | `Latency_MAE` |
| Fig. 4b | `Ablation_total_cost`, `Ablation_increase` | Fig. 9b | `FVBSP_noise` |
| Fig. 5a | `Distance_threshold` | Fig. 10a | `Balanced_accuracy_SMOTE` |
| Fig. 5b | `MAPE` | Fig. 10b | `Loss_SMOTE` |
| Fig. 6a | `R2` | Fig. 11a | `FVBSP_seizure` |
| Fig. 6b | `RMSE` | Fig. 11b | `FVBSP_fetal` |
| Fig. 7a | `Explained_variance` | Tables 4-8 | `Table4_...` to `Table8_...` |

Other values quoted in the text are in `Headline_percentages`, `Consultation_time_minutes`,
`Assigned_patients` and `Assigned_patients_vs_threshold`. `Accuracy_SMOTE` is an additional result. In the text files CHR is called `Proposed`.

## Repository layout

```
run_all.py            runs the experiments and writes results/
ihrs/                 library
  config.py           all parameters
  data.py             dataset loaders
  federated.py        federated learning: client split, class-balanced loss (Eq. 7), aggregation
  network.py          5G and wired latency model
  export.py           collects all numbers in results/RESULTS.md
  rating/             EEHRP and rating baselines
  severity/           FVBSP and severity baselines
  recommendation/     scenario, cost model (Eqs. 3-13), CHR and its baselines
experiments/          one script per group of results
data/                 datasets
docs/                 hyperparameters
results/              text files with all numbers, RESULTS.md
scripts/              preparation of the Medicare files
```

## Implementation notes

* **Inputs of the rating models.** The baselines use the 9 HCAHPS feature ratings. EEHRP predicts these ratings from
  the HCAHPS sub-questions first and passes its predictions to the random forest. For the recommendation study every
  hospital gets a rating from a model that was not trained on it (5-fold out-of-fold prediction).
* **FVBSP.** The federated network is trained on the patients' local data. The gradient boosting model, like the
  random forest of DeepRF and SMOTE, is fitted on the pooled training set in this simulation. The two predictions are
  combined by voting; if they disagree, the more confident one is used.
* **Metrics.** Precision, recall and F1 are weighted by class size, so recall equals accuracy.
* **MuPFL and TCSM** are our own implementations of the cited methods. For TCSM only the allocation rule (lowest
  treatment cost wins) is simulated; payments do not enter the cost model.
* **Evaluation of the recommendation.** Each method decides with predicted ratings and severities. All assignments
  are then scored with the official HCAHPS rating and the true severity.

## Reproducibility

All random choices use one seed (default 42). Repeated runs on the same machine give identical numbers. Other library
versions or processors can change the last digits.

## Citation

```bibtex
@article{singh2026ihrs,
  title  = {Intelligent Hospital Recommendation System using Federated Ensemble Learning and Cost-optimal Matching},
  author = {Singh, Himanshu and Pratap, Ajay and Das, Sajal K.},
  year   = {2026}
}
```

## License

The code is released under the [MIT License](LICENSE). The datasets are not covered by it: they belong to their
original providers (see `data/README.md`). Please cite them when you use them.
