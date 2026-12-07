Command: `python run.py`  
Date: 2026-12-07  
Hardware: laptop, Intel Core i7-11800H, Windows 11, Python 3.12

# Results: AIS 2023-06-01, Chesapeake Bay / Hampton Roads

386,343 position reports from 1,180 vessels, cut into 1,958 tracks; 45,904 forecast checks, all made after 12:00 UTC; the lane model learned only from traffic before 12:00. Median error in metres (90th percentile in brackets).

| Horizon | Ships | n | hold position | dead reckoning (reported speed/course) | Kalman filter, straight line | Kalman filter + turn rate | learned shipping lanes (morning traffic) |
|---|---|---|---|---|---|---|---|
| 5 min | all moving | 15,833 | 1029 (1960) | 103 (682) | 101 (690) | 101 (692) | 95 (643) |
| 5 min | turning >20 deg | 4,647 | 912 (1879) | 419 (1303) | 419 (1313) | 419 (1313) | 371 (1245) |
| 10 min | all moving | 15,204 | 2030 (3798) | 307 (1816) | 300 (1813) | 302 (1821) | 264 (1664) |
| 10 min | turning >20 deg | 5,813 | 1837 (3738) | 955 (2762) | 957 (2786) | 957 (2785) | 799 (2652) |
| 15 min | all moving | 14,867 | 2984 (5491) | 600 (3026) | 597 (3035) | 602 (3041) | 498 (2769) |
| 15 min | turning >20 deg | 6,648 | 2705 (5256) | 1511 (4306) | 1503 (4328) | 1505 (4330) | 1251 (4045) |

The lane model had enough past ships nearby for 31% of 10-minute forecasts; elsewhere it falls back to the Kalman straight line.

Evaluation speed: 2,761 forecasts per second on one CPU core.
Total run time 1.7 min.
