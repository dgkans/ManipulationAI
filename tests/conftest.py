import pytest

from manipai.config import load_config
from manipai.env import PickPlaceEnv


@pytest.fixture(scope="session")
def cfg():
    return load_config()


@pytest.fixture(scope="session")
def env(cfg):
    return PickPlaceEnv(cfg, render=False)
