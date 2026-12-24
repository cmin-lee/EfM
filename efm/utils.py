import os
import random

import numpy as np

# Set before torch creates a cuBLAS handle: with the default workspace, a transposed double
# GEMM (A^T A) silently overwrote unrelated GPU memory on torch 2.4 + CUDA 11.8.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch  # noqa: E402


def setup_determinism(seed=0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def lame_to_E_nu(mu, lam):
    d = lam + mu
    E = mu * (3 * lam + 2 * mu) / d if d > 0 else -1.0
    E = E if E > 0 else float("nan")
    nu = lam / (2 * d) if d != 0 else float("nan")
    return E, nu


def E_nu_to_lame(E, nu):
    return E / (2 * (1 + nu)), E * nu / ((1 + nu) * (1 - 2 * nu))
