"""Hospital star-rating prediction: EEHRP (proposed) and its baselines."""
from .baselines import BASELINES, fit_predict_baseline
from .eehrp import EEHRP
from .fedavg import state_clients, train_fedavg_regressor
from .split import gaussian_noise, rating_split
