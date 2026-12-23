import numpy as np
import pandas as pd

from src import config
from src.data.build_dataset import _parse_confidence, sample_cell_days


def test_confidence_accepts_viirs_letter_codes():
    values = pd.Series(["l", "n", "h", "low", "Nominal", "HIGH", "73", 40])
    assert _parse_confidence(values).tolist() == [20, 50, 80, 20, 50, 80, 73, 40]


def test_negatives_include_burned_cells_on_other_days():
    days = pd.date_range("2024-03-01", periods=10)
    fires = pd.DataFrame({"cell_lat": [1.0] * 2, "cell_lon": [2.0] * 2, "date": days[:2]})
    samples = sample_cell_days(fires, [(1.0, 2.0)], days, np.random.default_rng(0))
    negatives = samples[samples["is_fire_seed"] == 0]
    assert len(negatives) == min(2 * config.NEG_RATIO, 8)
    assert not set(negatives["date"]) & set(fires["date"])
    assert not samples.duplicated(["cell_lat", "cell_lon", "date"]).any()
