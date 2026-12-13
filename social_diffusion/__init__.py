import torch
import os
from os.path import join, isdir
from os import listdir, makedirs
import shutil
from sys import platform
from pathlib import Path

# ---------------------------------------------------------------------------
# Path configuration. All paths are resolved relative to the repository root,
# so scripts work no matter which directory they are launched from.
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = REPO_ROOT / "data"  # static objects + standardization stats
STATS_FILE = ASSETS_DIR / "standardization_stats_kitchens_ABC_new_nocanon.npz"  # HiK
HOIM3_STATS_FILE = ASSETS_DIR / "standardization_stats_hoim3_fixed.npz"


def get_hik_dir() -> str:
    """
    Location of the Humans-in-Kitchens dataset (folders `poses/`, `scenes/`,
    `body_models/` and the file `hik_test.json`).
    Set it via the environment variable HIK_DATA_DIR (or the `--hik_dir`
    argument of the scripts). Defaults to <repo>/data/hik.
    """
    return os.environ.get("HIK_DATA_DIR", str(ASSETS_DIR / "hik"))


def set_hik_dir(path):
    if path is not None:
        os.environ["HIK_DATA_DIR"] = str(Path(path).expanduser().resolve())


def get_hoim3_dir() -> str:
    """
    Location of the preprocessed HOI-M3 dataset (folders `poses/` and `objects/`).
    Set it via the environment variable HOIM3_DATA_DIR (or the `--hoim3_dir`
    argument of the scripts). Defaults to <repo>/data/hoim3.
    """
    return os.environ.get("HOIM3_DATA_DIR", str(ASSETS_DIR / "hoim3"))


def set_hoim3_dir(path):
    if path is not None:
        os.environ["HOIM3_DATA_DIR"] = str(Path(path).expanduser().resolve())


def get_static_objects_path(scene_name: str) -> str:
    """Pre-computed static object features of kitchen <scene_name> (A/B/C/D)."""
    return str(ASSETS_DIR / f"{scene_name}_static_objects.npy")


def create_training_dir(path: str):
    """
    :param path
    """
    if isdir(path):
        for elem in listdir(path):
            if elem.endswith(".txt"):
                continue
            if not elem.endswith(".pt"):
                raise ValueError(
                    f"The path <{path}> has a file that seems suspicious for deletion: {elem}"  # noqa E501
                )
        shutil.rmtree(path)
    makedirs(path)


def get_number_of_processes():
    if platform == "linux" or platform == "linux2":
        # linux
        return 10
    elif platform == "darwin":
        # OS X
        return 0  # noqa E501 weird fork bug with <get_LocalMultiPersonDataset.<locals>.create_batch_entry_fn>
    elif platform == "win32":
        # Windows...
        return 10
    raise ValueError(f"cannot determine platform {platform}")


def get_device():
    if torch.backends.mps.is_available() and torch.backends.mps.is_built():
        return torch.device("mps")
    elif torch.cuda.is_available():
        return torch.device("cuda")
    else:
        return torch.device("cpu")


def get_cache_dir() -> str:
    cache_dir = join(REPO_ROOT, ".cache")
    if not isdir(cache_dir):
        os.makedirs(cache_dir)
    return cache_dir


def get_data_dir() -> str:
    data_dir = get_hik_dir()
    if not isdir(data_dir):
        raise ValueError(f"We require the data path to exist: {data_dir}")
    return data_dir


def get_video_dir(video_name) -> str:
    return join(get_output_dir(), f"vid/{video_name}")


def get_output_dir() -> str:
    cache_dir = join(REPO_ROOT, "output")
    if not isdir(cache_dir):
        os.makedirs(cache_dir)
    return cache_dir


class WeirdShapeError(ValueError):
    def __init__(self, message):
        super().__init__(message)