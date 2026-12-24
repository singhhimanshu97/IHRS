# Hyperparameters

Every value below is set in `ihrs/config.py` unless another file is named. The same values are used on every
dataset. They are fixed: **no hyperparameter search was run**, neither for the proposed models nor for the baselines.
Random seed: 42 (`--seed`).

## Hospital rating prediction

Data split: 80 % training, 20 % test (3,692 / 923 hospitals). Inputs are standardised with training statistics.

| Model | Setting |
|---|---|
| **EEHRP, stage 1** (one CNN per HCAHPS feature, `ihrs/rating/eehrp.py`) | Conv1D(32, 3)-BN-ReLU, Conv1D(64, 3)-BN-ReLU, global average pooling, Dense(32)-ReLU, dropout 0.1, Dense(1); Adam, learning rate 1e-3, batch 64, at most 150 epochs, early stopping patience 15 |
| **EEHRP, stage 2** | Random Forest, B = 100 trees, m = all 9 features per split, bootstrap |
| 1D CNN | 16 layers: 3 x [Conv1D(64; kernels 6, 3, 3)-ReLU, BN, max pooling (3, 2, 2), dropout 0.2], flatten, Dense(64), Dense(32), Dense(1) |
| SCNN | Conv1D(64, 3), max pooling 2, flatten, Dense(32), Dense(1) |
| TFNN | token embedding 16 with learned positions, 4-head self-attention (key size 8), 2 x LayerNorm, Conv1D(64, 1)-ReLU, flatten, Dense(64), Dense(1) |
| Training of 1D CNN, SCNN, TFNN | Adam, learning rate 1e-4, batch 64, at most 200 epochs, early stopping patience 20 |
| All neural rating models | MSE loss, last 20 % of the training rows for validation, learning rate halved after 5 epochs without improvement (minimum 1e-6) |
| XGBoost | 100 trees, library defaults otherwise |
| KNN | k = 5 |
| RF | 100 trees |
| FedAvg (Fig. 10a) | MLP 32-16-1, 20 clients (hospitals grouped by state), 5 random clients per round, 40 rounds, 5 local epochs, SGD, learning rate 0.01, momentum 0.9, batch 32 |

## Patient severity prediction

Data split: 80 % training, 20 % test, stratified. 50 patient clients, Dirichlet(0.5) label split.

| Model | Setting |
|---|---|
| Federated training (FVBSP, FedAvg, MuPFL, DeepRF) | N = 20 global rounds, E = 5 local epochs, SGD, learning rate 0.01, momentum 0.9, batch 32 |
| **FVBSP, federated part** | MLP 64-32-softmax, class-balanced loss with gamma = 0.999, upload probability 0.9, sample-size weighted aggregation |
| **FVBSP, boosting part** | histogram gradient boosting, at most 200 iterations, learning rate 0.1 (scikit-learn's automatic early stopping applies above 10,000 training samples) |
| FedAvg | MLP 16-8-softmax, cross-entropy, unweighted averaging, every client uploads |
| MuPFL | MLP 16-8-softmax, 3 clusters, neurons below the 20 % activation quantile are pruned |
| DeepRF | the 8-dimensional features of the trained FedAvg network + Random Forest, 100 trees |
| SMOTE | fetal training set only, imbalanced-learn default of 5 neighbours |

## Hospital recommendation

| Quantity | Value |
|---|---|
| Distance threshold Th_dist | 50 km (sensitivity: 25, 50, 75, 100 km) |
| Hospital capacity K_max | 30 patients |
| Severity samples per patient I | 5 |
| Additional transport charge alpha | U(5, 25) USD |
| Distance charge beta | U(2, 5) USD per mile, per hospital |
| Accommodation OPD / IPD / ICU | 500 / 2,800 / 4,300 USD x hospital factor U(0.8, 1.2) |
| Mean consultation time P | U(0.2, 22.5) minutes, per hospital |
| Maximum consultation time I | 22.5 minutes |
| Distance between a patient's home and a hospital treating the disease | U(2, 40) km |
| Confidence intervals | 100 bootstrap replications |

## Network model

90 MHz bandwidth, at least 200 kHz per patient, transmit power 23-30 dBm, noise power 1e-12 W, device distance
50-500 m, 3GPP urban macro path loss, 32 bits per model parameter, 100 Mbps wired hospital link.
