# Clause-Level Attribution of Geometric Design Standards on 3D Mountainous Highway Alignment Optimization

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.13](https://img.shields.io/badge/Python-3.13-3776AB.svg)](requirements-lock.txt)

Companion code, frozen standard matrices, open geospatial corridors, and experimental logs (`650` multi-seed optimization runs) for the research article:

> **Clause-Level Attribution of Geometric Design Standards on Three-Dimensional Mountainous Highway Alignment Cost, Structure Ratio, and Operational Safety: China JTG D20-2017 versus AASHTO Green Book**

---

## 1. Scientific Overview

This repository provides a standard-parameterized, feasibility-preserving three-dimensional (3D) highway alignment optimization (HAO) engine supporting surgical clause-level swaps (`G1`–`G6`) between China's **JTG D20-2017** (`JTG_LIMIT` and `JTG_GENERAL`) and the U.S. **AASHTO Green Book (2018)** (`AASHTO_MIN`) for four-lane, `80 km/h` (`e_max = 8%`) mountainous expressways.

Across `650` multi-seed experiments (`635/635` repaired runs `100%` feasible) spanning three public Copernicus GLO-30 DEM + OpenStreetMap corridors and dual structural cost regimes (`REGIME_CN_BASE` `1.0x` vs. `REGIME_INTL_HIGH_STRUCT` `1.3x` bridge / `1.8x` tunnel), the key verified findings are:

| Metric / Research Question | Corridor B (Mountain) | Corridor C (Deep Canyon) | Statistical Summary |
| :--- | :---: | :---: | :--- |
| **RQ1 CAPEX Gap** (`JTG_LIMIT - AASHTO_MIN`, `CN_BASE`) | `+$67.42M` (`$268.36M` vs. `$200.95M`) | `+$87.07M` (`$416.82M` vs. `$329.74M`) | $p_{\mathrm{Holm}} = 0.0004$, Cliff's $\delta = +1.00$ (`n=15`) |
| **RQ1 BTR Gap** (`JTG_LIMIT - AASHTO_MIN`, `CN_BASE`) | `+26.2 pp` (`61.8%` vs. `35.6%`) | `+6.3 pp` (`75.3%` vs. `69.0%`) | `JTG_GENERAL` incurs zero CAPEX penalty ($p_{\mathrm{Holm}} \ge 0.0905$) |
| **RQ3 Dual Cost Regime** (`INTL_HIGH_STRUCT`) | `+$159.88M` (`$392.89M` vs. `$233.01M`) | `+$118.53M` (`$620.52M` vs. `$502.00M`) | $p_{\mathrm{Holm}} = 0.0004$, Cliff's $\delta = +1.00$ (`n=15`) |
| **RQ2 Vertical-Envelope Drivers** (`+G6` / `+G4` / `+G4+G6`) | `+$75.81M` / `+$59.92M` / `+$83.38M` | `+$97.93M` / `+$28.50M` / `+$99.37M` | 100% of sig. positive premiums (`88%–98%` point est.; $p_{\mathrm{Holm}} = 0.0137$, `n=10`) |
| **RQ2 Cross-Section Offset** (`+G1`) | `-$25.33M` (`-7.8 pp` BTR) | `-$27.94M` (`-6.1 pp` BTR) | Steeper JTG cut slopes & narrower tunnel bore ($p_{\mathrm{Holm}} = 0.0137$) |
| **RQ2 Horizontal & SSD Rules** (`+G2`, `+G3`, `+G5`) | `+$4.00M`, `+$5.37M`, `+$9.23M` | `+$1.18M`, `+$1.21M`, `-$9.52M` | Non-significant ($p_{\mathrm{Holm}} \ge 0.4805$, `n=10`) |
| **RQ4 Safety & 30-Yr Social LCC** | Lamm `GOOD` (`6.0 km/h`) vs. `37.8 km/h` trk drop | Social LCC crossover `~20k vpd` (Corr B `CN_BASE`) | `-$84.0M` Social LCC net benefit at `35k vpd` |

---

## 2. Repository Structure

```text
.
├── CITATION.cff                    # Machine-readable citation metadata (CFF 1.2.0)
├── LICENSE                         # MIT open-source license
├── README.md                       # Repository overview & reproduction guide
├── requirements.txt                # Minimum package bounds
├── requirements-lock.txt           # Exact Python 3.13.5 verified environment versions
├── data/
│   ├── standards_80kmh.json        # Frozen 36-parameter JTG D20-2017 & AASHTO (2018) matrix
│   ├── corridors/                  # Corridor coordinates & measured Copernicus DEM/OSM stats
│   ├── cost_params/                # Dual cost regimes & 30-year LCC valuation parameters
│   ├── dem/                        # Reprojected 30 m Copernicus GLO-30 UTM GeoTIFFs
│   └── osm/                        # Rasterized OpenStreetMap Tier 1/2 constraint masks
├── src/
│   ├── terrain/                    # DEM loader, slope/TRI metrics & OSM mask sampler
│   ├── geometry/                   # Clothoid spirals, parabolic vertical curves & 3D sampling
│   ├── standards/                  # Standard loader, surgical clause-swapper & G2-G6 checker
│   ├── cost_model/                 # Earthwork, bridge/tunnel triggers, mass-haul, V85 & LCC
│   └── optimizer/                  # Stage 1 Dijkstra seeding, repair codec, JADE & baselines
├── scripts/
│   ├── run_phase4_experiments.py   # Multi-core resumable Phase 4 experimental suite (650 runs)
│   ├── analyze_phase4_results.py   # Wilcoxon + Holm-Bonferroni + Cliff's delta & Figs. 4-7, S1
│   ├── decompose_g1_effect.py      # Reproducible fixed-alignment vs. re-opt G1 decomposition
│   └── generate_manuscript_figures.py # Generates all 8 publication figures into figures/
├── experiments/phase4/             # Raw 650-run JSONL logs, summary JSON & markdown tables
└── tests/                          # 37 unit tests covering geometry, standards, cost & optimizer
```

*(Note: Unpublished manuscript drafts are intentionally omitted from the public archive during peer review; full source code, frozen parameter matrices, open terrain layers, unit tests, and all 650 experiment logs are included for complete reproducibility.)*

---

## 3. Quickstart & Reproduction

### Environment Setup

```bash
python -m venv .venv
source .venv/bin/activate      # On Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

*(Exact tested versions are recorded in `requirements-lock.txt`.)*

### Verify Unit Tests (37 Tests)

```bash
python -m unittest discover -s tests -v
```

### Reproduce Statistical Tables, Decomposition, and Figures (from Logged `650` Runs)

```bash
python scripts/analyze_phase4_results.py
python scripts/decompose_g1_effect.py
python scripts/generate_manuscript_figures.py
```

### Full Optimization Re-Execution (Optional, 650 Runs, Multi-Core)

```bash
python scripts/run_phase4_experiments.py --workers 14
```

Resumable JSONL checkpoints are written per stage to `experiments/phase4/` (`exp1_main_matrix.jsonl`, `exp2_clause_ablation.jsonl`, `exp3_algo_benchmark.jsonl`, `exp4_osm_off_ablation.jsonl`, `exp5_sensitivity.jsonl`).

---

## 4. Open Geospatial Data Attribution

- **Topographic Elevation Data:** Copernicus DEM GLO-30 (`10.5270/ESA-c5d3d65`). *© DLR e.V. 2010–2014 and © Airbus Defence and Space GmbH 2014–2018 provided under COPERNICUS by the European Union and ESA; all rights reserved.*
- **Vector Infrastructure & Land-Cover Constraints:** OpenStreetMap contributors (`https://www.openstreetmap.org`), extracted via the Overpass API and rasterized into non-proprietary Tier 1/2 constraint masks (`data/osm/`).

---

## 5. License and Citation

Source code and original experiment configurations are released under the [MIT License](LICENSE). Citation metadata is provided in [CITATION.cff](CITATION.cff).
