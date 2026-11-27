from enum import Enum

from problems.metalens._run import run as run_lens
from problems.power_splitter._run import run as run_power_splitter


def run_lens_large(*args, **kwargs):
    """
    Runs the large metalens. It is only imported when it is used, so the other problems do not depend on its modules.
    """
    from problems.metalens_large._run import run
    return run(*args, **kwargs)


class Dispenser(Enum):
    """
    Add the respective problems  here and their setup, problem and config classes as the call. Plot and data saving
    are also passed here.
    """
    LENS3D = run_lens  # Working
    POWERSPLITTER = run_power_splitter  # Working
    LENS_LARGE = run_lens_large