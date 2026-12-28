import pytest
from ml.train import train_and_evaluate
from simulation.network import build_devices
from simulation.traffic import generate_dataset


@pytest.fixture(scope="session")
def bundle():
    """Small, fast model bundle shared by tests."""
    return train_and_evaluate(generate_dataset(build_devices(), n=2500, seed=1), seed=1)
