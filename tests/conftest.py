# Author: Rajib Dash
import numpy as np
import pytest

from dpi6g.config import TrainConfig
from dpi6g.data import generate_flows
from dpi6g.features import build_dataset
from dpi6g.training import train_network


@pytest.fixture(scope="session")
def data():
    return build_dataset(generate_flows(1200, seed=1))


@pytest.fixture(scope="session")
def train(data):
    return data.subset(np.arange(900))


@pytest.fixture(scope="session")
def test(data):
    return data.subset(np.arange(900, 1200))


@pytest.fixture(scope="session")
def dnn(train):
    return train_network("dnn", train, TrainConfig(epochs=8, batch_size=64), seed=0)
