"""
Central configuration for every experiment in the paper.

All values that appear in Section 5 ("Simulation setup") of the paper are
collected here so that each experiment script reads the same settings.
Change a value here and every experiment picks it up.
"""
import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = Path(os.environ.get("IHRS_RESULTS", ROOT / "results"))      # set by run_all.py --out
FIGURES = RESULTS / "figure_data"
TABLES = RESULTS / "tables"

SEED = 42


# --------------------------------------------------------------------------
# Section 4.1 / Algorithm 1 -- EEHRP (CNN -> Random Forest -> TreeSHAP)
# --------------------------------------------------------------------------
@dataclass
class RatingConfig:
    test_size: float = 0.20              # 80/20 hospital split
    # Stage-1 CNN (one per HCAHPS input feature, predicts its star rating
    # from its sub-questions)
    cnn_epochs: int = 150
    cnn_batch: int = 64
    cnn_lr: float = 1e-3
    cnn_patience: int = 15
    # Stage-2 Random Forest (B trees, m = feature subset size)
    rf_trees: int = 100                  # B
    rf_max_features: float = 1.0         # m (fraction of the d features)
    # Keras-style deep baselines (1D CNN, SCNN, TFNN)
    nn_epochs: int = 200
    nn_batch: int = 64
    nn_lr: float = 1e-4
    nn_patience: int = 20
    xgb_trees: int = 100
    knn_k: int = 5
    # Robustness studies (Tables 5 and 6)
    fractions: tuple = (0.2, 0.4, 0.6, 0.8, 1.0)
    noise_std_max: float = 1.0           # Gaussian noise sigma ~ U(0, 1)
    # Hospital-side FedAvg baseline (Fig. 10a)
    fl_hospital_clients: int = 20
    fl_selected_clients: int = 5
    fl_rounds: int = 40
    fl_local_epochs: int = 5
    hospital_counts: tuple = (1000, 2000, 3000, 4615)


# --------------------------------------------------------------------------
# Section 4.2 / Algorithm 2 -- FVBSP (FL + Gradient Boosting + voting)
# --------------------------------------------------------------------------
@dataclass
class SeverityConfig:
    test_size: float = 0.20
    num_clients: int = 50                # P patients taking part in training
    global_rounds: int = 20              # N
    local_epochs: int = 5                # E   (20 x 5 = 100 "rounds" of Fig. 11)
    batch_size: int = 32                 # B
    lr: float = 0.01                     # eta
    momentum: float = 0.9
    hidden: tuple = (64, 32)             # FVBSP local model
    baseline_hidden: tuple = (16, 8)     # FedAvg / MuPFL / DeepRF (Sec. 5)
    cb_gamma: float = 0.999              # class-balanced loss gamma, Eq. (7)
    upload_prob: float = 0.9             # P(delta_{n,p} = 1)
    dirichlet_alpha: float = 0.5         # non-IID / long-tailed client split
    gb_estimators: int = 200
    gb_lr: float = 0.1
    rf_trees: int = 100                  # DeepRF
    mupfl_clusters: int = 3
    mupfl_bavd_quantile: float = 0.2     # prune neurons below this activation quantile
    use_smote: bool = True               # SMOTE on the (imbalanced) fetal training set
    # "5class": the five seizure severity classes; "binary": seizure vs. non-seizure
    seizure_task: str = "5class"
    fractions: tuple = (0.2, 0.4, 0.6, 0.8, 1.0)
    noise_std_max: float = 1.0


# --------------------------------------------------------------------------
# Section 3 / Algorithm 3 -- cost model and CHR recommendation
# --------------------------------------------------------------------------
@dataclass
class RecommenderConfig:
    dist_threshold_km: float = 50.0      # Th_dist, constraint (13c)
    threshold_grid: tuple = (25.0, 50.0, 75.0, 100.0)   # Fig. 5
    capacity: int = 30                   # K_h^max, constraint (13a)
    patient_counts: tuple = (250, 500, 750, 1000, 1330)
    samples_per_patient: int = 5         # I in Eq. (11)
    # Transport cost, Eq. (3)
    alpha_charge: tuple = (5.0, 25.0)    # alpha_{p,h}: parking / toll booth (USD)
    beta_per_mile: tuple = (2.0, 5.0)    # beta: USD per mile (Sec. 5.1)
    # Accommodation cost M_{p,h} (USD/day) for OPD / IPD / ICU, Eq. (10)
    accommodation: tuple = (500.0, 2800.0, 4300.0)
    hospital_price_factor: tuple = (0.8, 1.2)
    # Consultation time window (minutes): 12 s .. 22.5 min (Sec. 5.1)
    consult_min: float = 0.2
    consult_max: float = 22.5
    # Patient homes are placed this far (km) from a random hospital that
    # treats their disease
    home_radius_km: tuple = (2.0, 40.0)
    ci_replications: int = 100           # J in Eq. (16)
    ci_levels: tuple = (0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 0.99)


# --------------------------------------------------------------------------
# 5G uplink model (Sec. 5.1) used for latency in Fig. 10a and Table 8
# --------------------------------------------------------------------------
@dataclass
class NetworkConfig:
    bandwidth_hz: float = 90e6           # total 5G bandwidth
    tx_power_dbm: tuple = (23.0, 30.0)   # per-device transmit power
    noise_w: float = 1e-12               # noise power
    min_bw_hz: float = 200e3             # minimum per-patient bandwidth
    cell_radius_km: tuple = (0.05, 0.5)  # device-to-base-station distance
    bits_per_param: int = 32
    wired_rate_bps: float = 1e8          # hospital -> cloud wired link (100 Mbps)
    patient_counts: tuple = (500, 750, 1000, 1330)


@dataclass
class Config:
    rating: RatingConfig = field(default_factory=RatingConfig)
    severity: SeverityConfig = field(default_factory=SeverityConfig)
    rec: RecommenderConfig = field(default_factory=RecommenderConfig)
    net: NetworkConfig = field(default_factory=NetworkConfig)
    seed: int = SEED
    quick: bool = False                  # smoke-test mode (much smaller runs)

    def quicken(self):
        """Shrink every expensive loop so the whole pipeline runs in minutes."""
        self.quick = True
        r, s, c = self.rating, self.severity, self.rec
        r.cnn_epochs, r.nn_epochs, r.fl_rounds = 15, 15, 5
        r.fractions = (0.2, 1.0)
        s.global_rounds, s.local_epochs, s.num_clients = 4, 2, 10
        s.gb_estimators = 30
        s.fractions = (0.2, 1.0)
        c.ci_replications = 10
        c.patient_counts = (250, 1330)
        self.net.patient_counts = (500, 1330)
        return self


def get_config(quick: bool = False) -> Config:
    cfg = Config()
    return cfg.quicken() if quick else cfg
