"""Positions and sample numbers of the toxin monitoring stations (used in the maps)."""
import pandas as pd
from paths import RAW_FILE, TRAIN_TEST_FILE


def station_table():
    """
    One row per station of the modelling table: location, lat, lon (median position
    in the raw monitoring data) and n_samples (samples in train_test.csv, without
    duplicated rows). Stations without coordinates are left out.
    """
    raw = pd.read_csv(RAW_FILE, usecols=["location", "lat", "lon"])
    coords = raw.groupby("location")[["lat", "lon"]].median()
    df = pd.read_csv(TRAIN_TEST_FILE)
    df = df[~df.duplicated()]
    stations = df.groupby("location").size().rename("n_samples").to_frame().join(coords)
    stations = stations.dropna(subset=["lat", "lon"])
    stations.index.name = "location"
    return stations.reset_index()[["location", "lat", "lon", "n_samples"]]
