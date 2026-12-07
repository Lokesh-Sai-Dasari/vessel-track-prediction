# Vessel track prediction

Ships broadcast their position, speed and course over AIS, the marine radio system, every few seconds to minutes. Traffic-management and simulation tools have to guess where each ship will be a few minutes from now. This repo takes one real day of US Coast Guard AIS traffic in the Chesapeake Bay and the Norfolk / Hampton Roads approaches. It compares several ways of making that guess, checking each against where the ships actually went.

## Methods compared

1. **Hold position.** The floor that any method has to beat.
2. **Dead reckoning.** A straight line at the speed and course the ship last reported.
3. **Kalman filter, straight line.** Fuses each GPS fix with the ship's reported velocity to smooth both, then projects a straight line.
4. **Kalman filter + turn rate.** Adds the rate at which the course has been changing over the last three minutes, so the forecast curves.
5. **Learned shipping lanes.** For every report from ships seen *before noon*, it stores where that ship went next, relative to its own heading and speed. To forecast an afternoon ship, it finds morning reports near the same spot with a similar heading and replays their median path. Where too few ships passed, it falls back to method 3.

The forecasts are scored every 5 minutes along every moving ship's track at 5, 10 and 15 minutes ahead. The truth is the ship's own later report, interpolated to the second. All scored forecasts are made after 12:00 UTC, and the lane model only sees traffic before 12:00, so it never peeks at the answer.

## Run it

```
pip install -r requirements.txt
pytest -q
python run.py --smoke   # first 2 million broadcasts, about 20 s after the download
python run.py           # the full day (downloads 344 MB from NOAA once)
```

A CI file is in `ci/github-actions.yml`. Copy it to `.github/workflows/` to enable it.

## Results

See [RESULTS.md](RESULTS.md). In short, the physics models barely beat the ship's own reported course, and none of them can see a turn coming. Learning where earlier ships turned is what helps with turns.

## Data

NOAA Office for Coastal Management and BOEM, *AIS Data Handler* (MarineCadastre.gov), 1 June 2023. It is public domain, downloaded at run time and not redistributed here.

Built with AI pair-programming (Claude Code); I reviewed and ran it.
