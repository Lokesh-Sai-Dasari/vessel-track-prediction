"""Load NOAA AIS broadcasts, clean them, and cut them into vessel tracks.

AIS is the radio system ships use to broadcast their identity, position, speed (SOG)
and course (COG) every few seconds to minutes. NOAA publishes one file per day of
everything US coastal receivers heard (MarineCadastre.gov, public domain).
"""
from __future__ import annotations

import zipfile
from dataclasses import dataclass

import numpy as np
import pandas as pd

# Chesapeake Bay and the Hampton Roads / Norfolk approaches
REGION = {"lat": (36.70, 39.60), "lon": (-77.40, -75.50)}
EARTH_R = 6_371_000.0
COLS = ["MMSI", "BaseDateTime", "LAT", "LON", "SOG", "COG", "VesselType"]


@dataclass
class Track:
    mmsi: int
    vessel_type: float
    t: np.ndarray    # seconds since midnight UTC
    x: np.ndarray    # metres east of the region centre
    y: np.ndarray    # metres north of the region centre
    sog: np.ndarray  # metres per second
    cog: np.ndarray  # radians, clockwise from north


def load_day(path: str, region: dict = REGION, nrows: int | None = None) -> pd.DataFrame:
    with zipfile.ZipFile(path) as z:
        name = [n for n in z.namelist() if n.endswith(".csv")][0]
        chunks = []
        with z.open(name) as fh:
            for ch in pd.read_csv(fh, usecols=COLS, chunksize=1_000_000, nrows=nrows):
                ch = ch[ch.LAT.between(*region["lat"]) & ch.LON.between(*region["lon"])]
                chunks.append(ch)
    df = pd.concat(chunks, ignore_index=True)
    ts = pd.to_datetime(df.BaseDateTime)
    df["t"] = (ts - ts.dt.normalize()).dt.total_seconds()
    return df.drop(columns="BaseDateTime")


def project(lat: np.ndarray, lon: np.ndarray, region: dict = REGION) -> tuple[np.ndarray, np.ndarray]:
    """Local flat-earth projection; error is well under 0.1% across a 300 km region."""
    lat0, lon0 = np.mean(region["lat"]), np.mean(region["lon"])
    x = np.radians(lon - lon0) * EARTH_R * np.cos(np.radians(lat0))
    y = np.radians(lat - lat0) * EARTH_R
    return x, y


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df[(df.SOG >= 0) & (df.SOG < 60) & (df.COG >= 0) & (df.COG < 360)]  # 102.3 / 360 mean "not available"
    df = df[(df.MMSI >= 100_000_000) & (df.MMSI <= 999_999_999)]
    return df.drop_duplicates(["MMSI", "t"]).sort_values(["MMSI", "t"]).reset_index(drop=True)


def split_tracks(df: pd.DataFrame, max_gap_s: float = 600, max_speed_ms: float = 30,
                 min_points: int = 20, region: dict = REGION) -> list[Track]:
    """One track per continuous stretch: a new track starts after a long silence or an
    impossible jump (two ships sharing an MMSI, or a bad GPS fix)."""
    x, y = project(df.LAT.to_numpy(), df.LON.to_numpy(), region)
    df = df.assign(x=x, y=y)
    tracks = []
    for mmsi, g in df.groupby("MMSI", sort=False):
        t, gx, gy = g.t.to_numpy(), g.x.to_numpy(), g.y.to_numpy()
        dt = np.diff(t)
        speed = np.hypot(np.diff(gx), np.diff(gy)) / np.maximum(dt, 1)
        cuts = np.nonzero((dt > max_gap_s) | (speed > max_speed_ms))[0] + 1
        for seg in np.split(np.arange(len(g)), cuts):
            if len(seg) >= min_points:
                s = g.iloc[seg]
                tracks.append(Track(int(mmsi), float(s.VesselType.iloc[0]) if pd.notna(s.VesselType.iloc[0]) else -1,
                                    s.t.to_numpy(float), s.x.to_numpy(), s.y.to_numpy(),
                                    s.SOG.to_numpy() * 0.514444, np.radians(s.COG.to_numpy())))
    return tracks
