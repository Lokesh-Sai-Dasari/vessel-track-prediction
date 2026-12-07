"""Score ship-position forecasts on one real day of AIS traffic.

    python run.py --smoke                 # first 2 million broadcasts of the day
    python run.py                         # the whole day (about 7 million broadcasts nationwide)

For every moving ship, every 5 minutes along its track, each method sees only the
reports up to that moment and predicts where the ship will be 5, 10 and 15 minutes
later. The truth is the ship's own later report, interpolated to the exact second.
Writes out/metrics.json and out/RESULTS.md.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import time
import urllib.request

import numpy as np

from vtrack.ais import Track, clean, load_day, split_tracks
from vtrack.lanes import LaneModel
from vtrack.predict import METHODS, kalman_cv_state

DAY = "2023_06_01"
URL = f"https://coast.noaa.gov/htdata/CMSP/AISDataHandler/2023/AIS_{DAY}.zip"
HORIZONS = (300, 600, 900)


def truth_at(tr, when, max_bracket_s=120):
    """Linearly interpolated position at `when`, if reports close enough bracket it."""
    k = np.searchsorted(tr.t, when)
    if k == 0 or k >= len(tr.t) or tr.t[k] - tr.t[k - 1] > max_bracket_s:
        return None
    a = (when - tr.t[k - 1]) / (tr.t[k] - tr.t[k - 1])
    return tr.x[k - 1] + a * (tr.x[k] - tr.x[k - 1]), tr.y[k - 1] + a * (tr.y[k] - tr.y[k - 1]), k


def anchors(tr, step_s=300, history_s=300, min_speed=1.0):
    """Moments to forecast from: enough history behind, ship actually under way."""
    out, nxt = [], tr.t[0] + history_s
    for i in range(len(tr.t)):
        if tr.t[i] >= nxt and tr.sog[i] >= min_speed:
            out.append(i)
            nxt = tr.t[i] + step_s
    return out


LANE = "learned shipping lanes (morning traffic)"
SPLIT_S = 12 * 3600  # lanes learn from 00:00-12:00 UTC, every forecast is made after 12:00


def evaluate(tracks, lanes, split_s, history_s=600):
    rows = []
    for tr in tracks:
        for i in anchors(tr):
            if tr.t[i] < split_s:
                continue
            lo = np.searchsorted(tr.t, tr.t[i] - history_s)
            hist = (tr.t[lo:i + 1], tr.x[lo:i + 1], tr.y[lo:i + 1], tr.sog[lo:i + 1], tr.cog[lo:i + 1])
            for h in HORIZONS:
                tru = truth_at(tr, tr.t[i] + h)
                if tru is None:
                    continue
                # did the ship turn more than 20 degrees during the forecast window?
                turn = np.degrees(abs(np.angle(np.exp(1j * (tr.cog[tru[2]] - tr.cog[i])))))
                rec = {"h": h, "turning": bool(turn > 20)}
                for name, fn in METHODS.items():
                    px, py = fn(*hist, h)
                    rec[name] = float(np.hypot(px - tru[0], py - tru[1]))
                # lanes: use the Kalman-smoothed position/velocity as the query; fall back
                # to the Kalman straight line where too few past ships passed this way
                st = kalman_cv_state(*hist)
                v, hd = float(np.hypot(st[2], st[3])), float(np.arctan2(st[2], st[3]))
                lp = lanes.predict(st[0], st[1], v, hd, h)
                rec["lane_used"] = lp is not None
                if lp is None:
                    lp = (st[0] + st[2] * h, st[1] + st[3] * h)
                rec[LANE] = float(np.hypot(lp[0] - tru[0], lp[1] - tru[1]))
                rows.append(rec)
    return rows


def summarize(rows):
    names = list(METHODS) + [LANE]
    out = {}
    for h in HORIZONS:
        for subset in ("all", "turning"):
            sel = [r for r in rows if r["h"] == h and (subset == "all" or r["turning"])]
            out[f"{h // 60}min_{subset}"] = {"n": len(sel), **{
                name: {"median_m": float(np.median([r[name] for r in sel])) if sel else None,
                       "p90_m": float(np.percentile([r[name] for r in sel], 90)) if sel else None}
                for name in names}}
            out[f"{h // 60}min_{subset}"]["lane_coverage"] = float(np.mean([r["lane_used"] for r in sel])) if sel else None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--data", default=f"data/AIS_{DAY}.zip")
    ap.add_argument("--out", default="out")
    a = ap.parse_args()
    t0 = time.time()
    if not os.path.exists(a.data):
        os.makedirs(os.path.dirname(a.data), exist_ok=True)
        print("downloading one day of AIS (344 MB) ...", flush=True)
        urllib.request.urlretrieve(URL, a.data)
    df = clean(load_day(a.data, nrows=2_000_000 if a.smoke else None))
    tracks = split_tracks(df)
    print(f"{len(df):,} reports in the region, {len(tracks):,} tracks, "
          f"{df.MMSI.nunique():,} vessels ({time.time() - t0:.0f}s)", flush=True)
    t1 = time.time()
    split_s = float(np.median(df.t)) if a.smoke else SPLIT_S  # the smoke slice covers only part of the day
    # cut tracks at the split so the lane model never sees afternoon positions
    morning = [Track(tr.mmsi, tr.vessel_type, *(arr[tr.t < split_s] for arr in (tr.t, tr.x, tr.y, tr.sog, tr.cog)))
               for tr in tracks if (tr.t < split_s).sum() >= 2]
    lanes = LaneModel(morning, HORIZONS)
    rows = evaluate(tracks, lanes, split_s)
    secs = time.time() - t1
    summ = summarize(rows)
    res = {"date_run": datetime.date.today().isoformat(), "ais_day": DAY, "region": "Chesapeake Bay / Hampton Roads",
           "reports": int(len(df)), "vessels": int(df.MMSI.nunique()), "tracks": len(tracks),
           "forecasts": len(rows), "forecasts_per_second": len(rows) * (len(METHODS) + 1) / secs,
           "results": summ, "smoke": a.smoke}
    os.makedirs(a.out, exist_ok=True)
    json.dump(res, open(os.path.join(a.out, "metrics.json"), "w"), indent=2)
    names = list(METHODS) + [LANE]
    lines = [f"# Results: AIS {DAY.replace('_', '-')}, Chesapeake Bay / Hampton Roads", "",
             f"{res['reports']:,} position reports from {res['vessels']:,} vessels, cut into {res['tracks']:,} tracks; "
             f"{res['forecasts']:,} forecast checks, all made after 12:00 UTC; the lane model learned only from "
             f"traffic before 12:00. Median error in metres (90th percentile in brackets).", "",
             "| Horizon | Ships | n | " + " | ".join(names) + " |", "|---" * (3 + len(names)) + "|"]
    for h in HORIZONS:
        for subset, label in (("all", "all moving"), ("turning", "turning >20 deg")):
            s = summ[f"{h // 60}min_{subset}"]
            if not s["n"]:
                continue
            cells = [f"{s[n]['median_m']:.0f} ({s[n]['p90_m']:.0f})" for n in names]
            lines.append(f"| {h // 60} min | {label} | {s['n']:,} | " + " | ".join(cells) + " |")
    cov = summ["10min_all"]["lane_coverage"]
    lines += ["", f"The lane model had enough past ships nearby for {100 * cov:.0f}% of 10-minute forecasts; "
              "elsewhere it falls back to the Kalman straight line."]
    lines += ["", f"Evaluation speed: {res['forecasts_per_second']:,.0f} forecasts per second on one CPU core.",
              f"Total run time {(time.time() - t0) / 60:.1f} min."]
    open(os.path.join(a.out, "RESULTS.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
