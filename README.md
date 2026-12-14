# Multi-agent decision stability: reproduction package

Code and data for the manuscript *Error Propagation and Exact Interval Verification of Pareto–Chebyshev Decisions in Trust-Adaptive Multi-Agent Systems*.

## Contents

| Path | Manuscript section | Description |
|---|---|---|
| `section_6_12/sim.py` | 6.12 | Independent implementation of the decision pipeline and the exact interval verifier; budget slack, sampling and shared-bias experiments (Tables 12–13) |
| `section_7_1/` | 7.1 | Three-row illustration and full-roster calculation (Tables 14–15); see its README |
| `data/three_row_example.csv` | 7.1 | Rounded source assessments of the three-row illustration |
| `data/KPI_export_schema.csv` | 7.2 | Empty export template for institutional validation (no data) |
| `data/KPI_data_dictionary_uz.txt` | 7.2 | Field descriptions for the export template (Uzbek) |
| `verify_kpi.py` | 7.2 | Optional verifier for complete normalized matrices in the export format |

## Scope

This repository covers Sections 6.12, 7.1 and 7.2. The scripts and archived outputs of the factorial experiments in Sections 6.1–6.11 are not included in this release.

## Quick start

Python 3.10 or later (reference environment 3.13.5). From the repository root:

```bash
python -m pip install -r requirements.txt
python section_6_12/sim.py rows.json rows_bias.json          # Section 6.12 (Tables 12-13); writes the two JSON files
python section_7_1/three_row_example.py                       # Section 7.1, three-row illustration (Table 14)
python section_7_1/kpi_verify.py section_7_1/F0.npy           # Section 7.1, full-roster calculation (Table 15)
python verify_kpi.py my_export.csv --cycle 2026Q1 --common-budget 0.10   # Section 7.2, own data
```

`verify_kpi.py` reads a long-format CSV with the columns `cycle_id, source_id, alternative_id, criterion_id, normalized_score, criterion_weight` and reports whether the consensus choice is certified for the supplied budgets. Add `--small-budget` and `--minimum-reliable` for the count-constrained test.

## Data protection

No staff-level records, names or department names are included. `section_7_1/F0.npy` contains department-by-group means on a normalized scale under randomly assigned department codes; the key linking codes to departments and the raw export are kept by the authors. Department sizes are not released.

## Notes

Certificates are conditional: they assume that the supplied error budgets and source counts are valid. A zero gap does not certify strict uniqueness. The synthetic experiments do not establish institutional validation.

## License

LICENSE_TO_BE_CHOSEN_BY_AUTHORS
