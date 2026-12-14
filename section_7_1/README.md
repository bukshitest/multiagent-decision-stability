# Section 7.1: KPI illustrations

Run all commands from the repository root. Requirements: Python 3.10 or later, NumPy (and pandas for `kpi_build.py`).

## Three-row illustration

`three_row_example.py` reproduces the three-alternative calculation (utilities, margin, Proposition 4 radius, first loss of unique optimality at radius 0.06376923, Table 14) and the conditional check with three source assessments (`data/three_row_example.csv`). Output: `three_row_results.json`.

```
python section_7_1/three_row_example.py
```

## Full-roster calculation (Table 15)

| File | Description |
|---|---|
| `F0.npy` | Source matrices, NumPy array (3, 35, 3): source × department × criterion, min–max normalized to [0, 1]. Sources: 0 = DSc or professor group, 1 = PhD or associate-professor group, 2 = staff without a degree or title. Criteria: 1 = research, 2 = teaching and methodological work, 3 = international activity. |
| `data_summary.json` | Aggregate description: staff and department counts per source, empty and small cells, raw criterion ranges, the KPI items assigned to each criterion and the excluded items. |
| `kpi_verify.py` | Adaptive consensus, mean and median aggregation and the interval verifier on `F0.npy`, using `section_6_12/sim.py`. |
| `results.json` | Output of `kpi_verify.py` (all values in Table 15). |
| `kpi_build.py` | Builds `F0.npy` from the raw staff-level export and a private code key. Neither input is distributed. |

```
python section_7_1/kpi_verify.py section_7_1/F0.npy > section_7_1/results.json
```

Settings: mean absolute distance, eta = 50, alpha = 0.3, w_min = 0.05, epsilon = 0.01, iteration cap 100, weights (0.40, 0.35, 0.25).

### Department codes and data protection

The codes D01–D35 are a random permutation of the departments. The key is kept by the authors and is not distributed, and department sizes are not released. Eight department-by-group cells contain one or two staff members; their values are released only as normalized means under these random codes.

### Processing (kpi_build.py)

1. One duplicated staff record (identical data) is removed, leaving 1,087 staff in 35 departments.
2. KPI item scores are summed into three criteria (see `data_summary.json`).
3. Scores are averaged within each department and degree group. The three cells without DSc or professor staff are filled with that source's criterion median.
4. Each criterion is min–max normalized over all source cells.
