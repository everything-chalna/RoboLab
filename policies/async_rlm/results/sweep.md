### calibrated

Cell: sim time to success / wall time (s), or fail.

| condition | clock | d=0s | d=1s | d=2s | d=4s | d=8s | d=16s |
|---|---|---|---|---|---|---|---|
| A | paused | 5.7 / 23.7 | 5.7 / 41.7 | 5.7 / 59.7 | 5.7 / 95.7 | 5.7 / 167.7 | 5.7 / 311.7 |
| A | non_pausing | 23.7 / 23.7 | 41.8 / 41.8 | 59.9 / 59.9 | 95.7 / 95.7 | fail | fail |
| B | paused | 3.7 / 4.7 | 3.7 / 5.7 | 3.7 / 6.7 | 3.7 / 8.7 | 3.7 / 12.7 | 3.7 / 20.7 |
| B | non_pausing | 4.7 / 4.7 | 5.7 / 5.7 | 6.7 / 6.7 | 8.7 / 8.7 | 12.7 / 12.7 | 20.7 / 20.7 |
| C | paused | 3.7 / 13.7 | 3.7 / 23.7 | 3.7 / 33.7 | 3.7 / 53.7 | 3.7 / 93.7 | 3.7 / 173.7 |
| C | non_pausing | 4.7 / 4.7 | 5.7 / 5.7 | 6.7 / 6.7 | 8.7 / 8.7 | 12.7 / 12.7 | 20.7 / 20.7 |

### miscalibrated

Cell: sim time to success / wall time (s), or fail.

| condition | clock | d=0s | d=1s | d=2s | d=4s | d=8s | d=16s |
|---|---|---|---|---|---|---|---|
| A | paused | 9.7 / 39.7 | 9.7 / 69.7 | 9.7 / 99.7 | 9.7 / 159.7 | 9.7 / 279.7 | 9.7 / 519.7 |
| A | non_pausing | 39.7 / 39.7 | 69.8 / 69.8 | 99.9 / 99.9 | fail | fail | fail |
| B | paused | fail | fail | fail | fail | fail | fail |
| B | non_pausing | fail | fail | fail | fail | fail | fail |
| C | paused | 5.7 / 22.7 | 5.7 / 39.7 | 5.7 / 56.7 | 5.7 / 90.7 | 5.7 / 158.7 | 5.7 / 294.7 |
| C | non_pausing | 8.9 / 8.9 | 12.9 / 12.9 | 14.9 / 14.9 | 22.9 / 22.9 | 38.9 / 38.9 | 70.9 / 70.9 |

### faulty_rewrite

Cell: sim time to success / wall time (s), or fail.

| condition | clock | d=0s | d=1s | d=2s | d=4s | d=8s | d=16s |
|---|---|---|---|---|---|---|---|
| A | paused | 9.7 / 39.7 | 9.7 / 69.7 | 9.7 / 99.7 | 9.7 / 159.7 | 9.7 / 279.7 | 9.7 / 519.7 |
| A | non_pausing | 39.7 / 39.7 | 69.8 / 69.8 | 99.9 / 99.9 | fail | fail | fail |
| B | paused | fail | fail | fail | fail | fail | fail |
| B | non_pausing | fail | fail | fail | fail | fail | fail |
| C | paused | 9.4 / 37.4 | 9.4 / 65.4 | 9.4 / 93.4 | 9.4 / 149.4 | 9.4 / 261.4 | 9.4 / 485.4 |
| C | non_pausing | 14.9 / 14.9 | 20.9 / 20.9 | 26.9 / 26.9 | 37.9 / 37.9 | 65.9 / 65.9 | fail |

### unsafe_rewrite

Cell: sim time to success / wall time (s), or fail.

| condition | clock | d=0s | d=1s | d=2s | d=4s | d=8s | d=16s |
|---|---|---|---|---|---|---|---|
| A | paused | 9.7 / 39.7 | 9.7 / 69.7 | 9.7 / 99.7 | 9.7 / 159.7 | 9.7 / 279.7 | 9.7 / 519.7 |
| A | non_pausing | 39.7 / 39.7 | 69.8 / 69.8 | 99.9 / 99.9 | fail | fail | fail |
| B | paused | fail | fail | fail | fail | fail | fail |
| B | non_pausing | fail | fail | fail | fail | fail | fail |
| C | paused | 8.3 / 33.3 | 8.3 / 58.3 | 8.3 / 83.3 | 8.3 / 133.3 | 8.3 / 233.3 | 8.3 / 433.3 |
| C | non_pausing | 13.9 / 13.9 | 20.9 / 20.9 | 24.9 / 24.9 | 35.9 / 35.9 | 63.9 / 63.9 | 119.9 / 119.9 |
