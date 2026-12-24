"""5G uplink model used for the latency results (Fig. 10a, Table 8).

Parameters follow Sec. 5.1: 90 MHz total bandwidth shared equally, 23-30 dBm
transmit power, noise power 1e-12 W, at least 200 kHz per patient. Path loss
uses the 3GPP urban macro model PL(dB) = 128.1 + 37.6 log10(d[km]).
"""
from __future__ import annotations

import math

import numpy as np

from .config import NetworkConfig


def channel_gains(n: int, cfg: NetworkConfig, rng: np.random.Generator):
    d = rng.uniform(*cfg.cell_radius_km, size=n)
    pl_db = 128.1 + 37.6 * np.log10(d)
    gain = 10 ** (-pl_db / 10)
    p_w = 10 ** ((rng.uniform(*cfg.tx_power_dbm, size=n) - 30) / 10)
    return gain, p_w


def rate_bps(bw_hz, gain, p_w, cfg: NetworkConfig):
    return bw_hz * np.log2(1.0 + p_w * gain / cfg.noise_w)


def fl_round_latency(n_clients: int, model_bits: float, cfg: NetworkConfig,
                     rng: np.random.Generator) -> float:
    """Upload latency (s) of one FL round when ``n_clients`` upload a model.

    Bandwidth is split equally; if that would give a client less than the
    minimum bandwidth, clients are served in consecutive groups (TDMA), each
    group sharing the full band. Round latency = sum over groups of the
    slowest client in the group.
    """
    gain, p_w = channel_gains(n_clients, cfg, rng)
    per_slot = max(1, int(cfg.bandwidth_hz // cfg.min_bw_hz))
    n_slots = math.ceil(n_clients / per_slot)
    order = rng.permutation(n_clients)
    total = 0.0
    for s in range(n_slots):
        members = order[s * per_slot:(s + 1) * per_slot]
        bw = cfg.bandwidth_hz / len(members)
        total += float(np.max(model_bits / rate_bps(bw, gain[members], p_w[members], cfg)))
    return total


def best_single_client(n_clients: int, model_bits: float, cfg: NetworkConfig,
                       rng: np.random.Generator):
    """Client-selection baseline: only the client with the best channel uploads
    (full bandwidth). Returns (client index, latency in s)."""
    gain, p_w = channel_gains(n_clients, cfg, rng)
    r = rate_bps(cfg.bandwidth_hz, gain, p_w, cfg)
    i = int(np.argmax(r))
    return i, float(model_bits / r[i])


def wired_upload_latency(n_bits: float, cfg: NetworkConfig) -> float:
    return n_bits / cfg.wired_rate_bps
