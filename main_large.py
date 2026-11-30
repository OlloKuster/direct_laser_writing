import cupy as cp
import numpy as np
import tidy3d as td

from main_0 import main
from settings._setting_loader import setting_loader


if __name__ == "__main__":
    # The cupy pool (heat solver) keeps freed memory, the limit leaves the rest of the VRAM to JAX.
    # Also start with XLA_PYTHON_CLIENT_PREALLOCATE=false, otherwise JAX reserves 75 % of the VRAM at startup.
    cp.get_default_memory_pool().set_limit(size=6 * 1024**3)

    td.config.local_cache.directory = "/scratch/local/okuster/tmp/"

    setting = setting_loader("metalens_large", "dlw_robust")
    resolution = 10  # 1 / ConfigSim.dl, hatching (0.2 um) and slicing (0.3 um) are whole voxels
    betas = [8, 16, np.inf]

    loss_hist, em_loss_hist = main(resolution, betas, setting, [], [], opt="nlopt", max_evals=25, eval=True,
                                   run_id=0)

