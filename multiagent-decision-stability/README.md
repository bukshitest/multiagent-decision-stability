# Multi-Agent Decision Stability

**Research topic:** Error propagation and decision stability in trust-adaptive multi-agent multi-criteria decision making.

Journal-independent reproduction package for the working research manuscript (version 16; not yet published). This repository contains the retained Python scripts, archived generated CSV results, and the rounded three-alternative dissertation example. No confidential faculty-level KPI records are included. The synthetic experiments do not establish full institutional validation.

## Repository

Intended repository name: `multiagent-decision-stability`. The hosting URL should be verified after the repository is created and the files are uploaded.

## Quick start

Use Python 3.13 (reference environment: 3.13.5). The pinned dependencies reflect the current packaging environment; other Python versions and platforms have not been qualified. From the repository root:

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py check
python reproduce.py run v16
python reproduce.py run v08
```

`check` checks archived record counts and certificate outcomes against the manuscript. `run` copies each experiment to an isolated directory under `outputs/` before executing, preserving the original archived files. `python reproduce.py run v09` regenerates the main matched and stress experiments and compares them with the archived predecessor outcomes. This can take substantially longer than a smoke test. `python reproduce.py run figures` rebuilds all four figures from archived matched results, including high-resolution TIFF and vector SVG/EPS. For all stages use `python reproduce.py run all`. Runtime measurements are hardware-dependent and are not expected to reproduce bit-for-bit. All archived CSVs remain available under `experiments/`.

## Experiment map

| Stage | Script | Evidence |
| --- | --- | --- |
| V01 | v01_experiment.py | Initial finite-iteration error checks |
| V02 | v02_experiment.py | Synthetic matched profiles and error bounds |
| V03 | v03_certificate.py | Interval certificates |
| V04 | verify_v04.py | MILP cross-check and runtime |
| V05 | verify_v05.py | Count-constrained certificates |
| V06 | verify_v06.py | Premise sensitivity |
| V07 | verify_v07.py | Bounded branch-and-bound search |
| V08 | audit_exact.py | Exact-integer small-grid checks |
| V09 | v09_validation.py | Matched comparison, margin stress, paired bootstrap |
| V14–V16 | figures.py | Publication figures regenerated from archived CSV |
| V16 | dissertation_case.py | Rounded Table 3.1, three alternatives, hypothetical budgets |

The main matched dataset contains 1,080 synthetic profiles and 7,560 method-runs. Four adaptive methods produce 4,320 method-runs, not independent observations. Valid source-count information certifies 2,675 runs; common budgets certify 92; known source-specific budgets certify 2,735. The 480 separate stress profiles produce 1,440 runs. These are conditional certificates and assume the true reference lies inside the specified feasible set. A zero gap does not certify strict uniqueness. The V16 case is a sensitivity illustration, not a measured error-budget study.

## Optional institutional input

`data/KPI_export_schema.csv` is an empty template. `verify_kpi.py` provides a separate, optional diagnostic on complete normalized matrices. It does not infer error budgets, invent missing scores, or identify reliable agents. For a valid certificate, a qualified independent audit must justify the supplied common budget and (if used) the small budget and minimum reliable source count. A reference benchmark is optional and not necessarily ground truth. The tool returns an inconclusive result when the combination limit is exceeded. The default selected candidate is computed by the mean-distance adaptive consensus configuration (eta=50, alpha=0.3, tolerance=0.01, cap=100); the selection rule uses the positive criterion weights from the CSV. This input adapter was added for release convenience and is not evidence of new institutional validation.

```bash
python verify_kpi.py private_data/kpi.csv --cycle 2026Q1 --common-budget 0.25
python verify_kpi.py private_data/kpi.csv --cycle 2026Q1 --common-budget 0.25 --small-budget 0.15 --minimum-reliable 2
```

The numbers above are examples, not calibrated recommendations. Do not publish personal records or restricted institutional aggregates. Keep such files outside Git or under `private_data/`.

## Publication and attribution

Manuscript authors should verify the code, figures, institutional permissions, contribution statements and AI-use disclosure before public release. No license or DOI has been assigned; the rights holders must choose a license before public reuse is authorized. The repository does not claim publication, acceptance or endorsement by any journal. Cite the software version and the verified repository or release URL; include a manuscript DOI only after one is assigned. The separate related manuscript on consensus convergence and evaluation-mode learning is not part of this distribution.
