# Phase 4 Statistical Summary & Publication Tables

## Table 1: Fair Algorithm & Seeding Benchmark (Corridor B, JTG_LIMIT, 15 Seeds x 1,500 NFE)

| Algorithm | Feas. Rate | Median CAPEX ($M) | IQR ($M) | Best ($M) | Cliff's δ (vs Proposed) | Holm p-value |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| TwoStageHybrid | 15/15 (100%) | 291.83 | 58.73 | 245.11 | — | — |
| PSO+Repair | 15/15 (100%) | 323.25 | 6.59 | 306.00 | -0.51 | 0.0067 |
| JADE+Repair(NoStage1) | 15/15 (100%) | 334.61 | 13.85 | 311.16 | -0.73 | 0.0005 |
| GA+Repair | 15/15 (100%) | 331.32 | 21.37 | 290.10 | -0.66 | 0.0031 |
| DE+Repair | 15/15 (100%) | 344.38 | 7.29 | 333.88 | -0.96 | 0.0002 |
| StandardDE | 0/15 (0%) | — | — | — | — | — |
*Note: Paired two-sided Wilcoxon signed-rank tests vs. `TwoStageHybrid` with Holm-Bonferroni correction across the m=4 repaired baselines (`StandardDE` excluded: 0/15 feasible).*

## Table 2: Main Multi-Seed Matrix (15 Seeds x 3 Corridors x 3 Standards x 2 Cost Regimes)

| Corridor | Regime | Standard | Feas. | CAPEX Med (IQR) $M | Best ($M) | BTR Med (IQR) % | Lamm II (km/h) | Truck Drop (km/h) | 20k Social LCC ($M) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Corridor A (Hills) | CN_BASE | JTG_LIMIT | 15/15 | 43.55 (2.72) | 37.95 | 1.0 (0.1) | 9.22 | 19.6 | 894.4 |
| Corridor A (Hills) | CN_BASE | JTG_GENERAL | 15/15 | 43.93 (2.34) | 40.46 | 1.0 (0.2) | 5.50 | 18.5 | 897.6 |
| Corridor A (Hills) | CN_BASE | AASHTO_MIN | 15/15 | 45.47 (2.39) | 41.89 | 1.0 (0.1) | 9.04 | 24.5 | 895.2 |
| Corridor A (Hills) | INTL_HIGH_STRUCT | JTG_LIMIT | 15/15 | 42.30 (3.13) | 41.21 | 1.0 (0.2) | 8.07 | 17.5 | 889.7 |
| Corridor A (Hills) | INTL_HIGH_STRUCT | JTG_GENERAL | 15/15 | 45.03 (3.12) | 41.93 | 1.0 (0.0) | 5.69 | 18.9 | 884.7 |
| Corridor A (Hills) | INTL_HIGH_STRUCT | AASHTO_MIN | 15/15 | 44.45 (2.37) | 41.29 | 1.0 (0.2) | 8.75 | 20.4 | 898.3 |
| Corridor B (Mountain) | CN_BASE | JTG_LIMIT | 15/15 | 268.36 (50.82) | 233.71 | 61.8 (23.5) | 9.12 | 19.2 | 1275.1 |
| Corridor B (Mountain) | CN_BASE | JTG_GENERAL | 15/15 | 270.18 (24.91) | 241.77 | 59.9 (20.1) | 6.00 | 18.9 | 1266.1 |
| Corridor B (Mountain) | CN_BASE | AASHTO_MIN | 15/15 | 200.95 (14.51) | 185.79 | 35.6 (7.5) | 11.77 | 37.8 | 1270.1 |
| Corridor B (Mountain) | INTL_HIGH_STRUCT | JTG_LIMIT | 15/15 | 392.89 (73.10) | 288.74 | 57.6 (17.0) | 8.58 | 19.1 | 1399.3 |
| Corridor B (Mountain) | INTL_HIGH_STRUCT | JTG_GENERAL | 15/15 | 357.30 (56.83) | 290.53 | 45.8 (10.6) | 6.06 | 19.4 | 1364.4 |
| Corridor B (Mountain) | INTL_HIGH_STRUCT | AASHTO_MIN | 15/15 | 233.01 (22.11) | 216.61 | 31.3 (3.6) | 12.73 | 37.8 | 1299.4 |
| Corridor C (Canyon) | CN_BASE | JTG_LIMIT | 15/15 | 416.82 (24.16) | 363.39 | 75.3 (3.2) | 12.27 | 19.0 | 1617.3 |
| Corridor C (Canyon) | CN_BASE | JTG_GENERAL | 15/15 | 424.45 (28.71) | 381.07 | 75.6 (4.6) | 6.87 | 19.0 | 1616.2 |
| Corridor C (Canyon) | CN_BASE | AASHTO_MIN | 15/15 | 329.74 (13.77) | 310.22 | 69.0 (3.9) | 12.35 | 37.8 | 1567.9 |
| Corridor C (Canyon) | INTL_HIGH_STRUCT | JTG_LIMIT | 15/15 | 620.52 (45.03) | 572.61 | 72.3 (5.7) | 13.07 | 19.0 | 1842.3 |
| Corridor C (Canyon) | INTL_HIGH_STRUCT | JTG_GENERAL | 15/15 | 648.75 (45.28) | 600.35 | 74.2 (5.5) | 5.92 | 18.8 | 1892.3 |
| Corridor C (Canyon) | INTL_HIGH_STRUCT | AASHTO_MIN | 15/15 | 502.00 (22.64) | 474.56 | 60.1 (5.3) | 12.68 | 37.8 | 1782.2 |

### Main Pairwise Wilcoxon + Holm-Bonferroni Tests (`JTG_LIMIT` vs `AASHTO_MIN`)

| Cell | Median ΔCAPEX ($M) | Cliff's δ | Holm p-value |
| :--- | :---: | :---: | :---: |
| C0|REGIME_CN_BASE|JTG_LIMIT_vs_AASHTO | -1.92 | -0.50 | 0.0479 |
| C0|REGIME_INTL_HIGH_STRUCT|JTG_LIMIT_vs_AASHTO | -2.15 | -0.42 | 0.0249 |
| C1|REGIME_CN_BASE|JTG_LIMIT_vs_AASHTO | +67.42 | +1.00 | 0.0004 |
| C1|REGIME_INTL_HIGH_STRUCT|JTG_LIMIT_vs_AASHTO | +159.88 | +1.00 | 0.0004 |
| C2|REGIME_CN_BASE|JTG_LIMIT_vs_AASHTO | +87.07 | +1.00 | 0.0004 |
| C2|REGIME_INTL_HIGH_STRUCT|JTG_LIMIT_vs_AASHTO | +118.53 | +1.00 | 0.0004 |

### Subset Dominance Check (`JTG_GENERAL` vs `JTG_LIMIT`)

| Cell | Cliff's δ | Holm p-value |
| :--- | :---: | :---: |
| C0|REGIME_CN_BASE|JTG_GENERAL_vs_JTG_LIMIT | +0.14 | 0.7183 |
| C0|REGIME_INTL_HIGH_STRUCT|JTG_GENERAL_vs_JTG_LIMIT | +0.43 | 0.1767 |
| C1|REGIME_CN_BASE|JTG_GENERAL_vs_JTG_LIMIT | -0.06 | 0.9780 |
| C1|REGIME_INTL_HIGH_STRUCT|JTG_GENERAL_vs_JTG_LIMIT | -0.32 | 0.6753 |
| C2|REGIME_CN_BASE|JTG_GENERAL_vs_JTG_LIMIT | +0.28 | 0.6879 |
| C2|REGIME_INTL_HIGH_STRUCT|JTG_GENERAL_vs_JTG_LIMIT | +0.51 | 0.0905 |
*Note: Paired two-sided Wilcoxon signed-rank tests (n=15 seeds) with Holm-Bonferroni correction applied separately per pairwise family (m=6 for `JTG_LIMIT vs AASHTO_MIN`; m=6 for `JTG_GENERAL vs JTG_LIMIT`).*

## Table 3: Clause-by-Clause Attribution (Swapping JTG Clauses into AASHTO_MIN, 10 Seeds, CN_BASE)

| Corridor | Swapped Clause(s) | Feas. | Med CAPEX ($M) | ΔCAPEX vs AASHTO ($M) | Med BTR (%) | ΔBTR (pp) | Holm p-value |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Corridor B (Mountain) | +G1 | 10/10 | 175.59 | -25.33 | 27.1 | -7.8 | 0.0137 |
| Corridor B (Mountain) | +G2 | 10/10 | 204.92 | +4.00 | 34.2 | -0.7 | 0.9668 |
| Corridor B (Mountain) | +G3 | 10/10 | 206.29 | +5.37 | 37.7 | +2.9 | 0.9668 |
| Corridor B (Mountain) | +G4 | 10/10 | 260.84 | +59.92 | 45.0 | +10.1 | 0.0137 |
| Corridor B (Mountain) | +G5 | 10/10 | 210.15 | +9.23 | 33.4 | -1.5 | 0.9668 |
| Corridor B (Mountain) | +G6 | 10/10 | 276.72 | +75.81 | 48.7 | +13.8 | 0.0137 |
| Corridor B (Mountain) | +G4+G6 | 10/10 | 284.30 | +83.38 | 48.1 | +13.2 | 0.0137 |
| Corridor C (Canyon) | +G1 | 10/10 | 301.35 | -27.94 | 63.9 | -6.1 | 0.0137 |
| Corridor C (Canyon) | +G2 | 10/10 | 330.46 | +1.18 | 71.2 | +1.2 | 1.0000 |
| Corridor C (Canyon) | +G3 | 10/10 | 330.50 | +1.21 | 71.1 | +1.1 | 1.0000 |
| Corridor C (Canyon) | +G4 | 10/10 | 357.79 | +28.50 | 70.7 | +0.7 | 0.0137 |
| Corridor C (Canyon) | +G5 | 10/10 | 319.76 | -9.52 | 70.1 | +0.1 | 0.4805 |
| Corridor C (Canyon) | +G6 | 10/10 | 427.22 | +97.93 | 77.4 | +7.4 | 0.0137 |
| Corridor C (Canyon) | +G4+G6 | 10/10 | 428.66 | +99.37 | 75.2 | +5.2 | 0.0137 |
*Note: Paired two-sided Wilcoxon signed-rank tests vs. `AASHTO_MIN` baseline (seeds 0–9, n=10) with Holm-Bonferroni correction per corridor (m=7 tests per corridor).*

## Table 4: OSM-Off De-Confounding Check (Matched Seeds 0–9, n=10, CN_BASE)

| Corridor | OSM-On Med JTG / AASHTO ($M) | OSM-Off Med JTG / AASHTO ($M) | OSM-On Δ ($M) | OSM-Off Δ ($M) | OSM-Off Cliff's δ | OSM-Off Holm p |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Corridor A (Hills) | 43.76 / 44.51 | 38.86 / 39.62 | -0.75 | -0.75 | -0.32 | 0.1602 |
| Corridor B (Mountain) | 262.19 / 200.92 | 276.51 / 160.43 | +61.27 | +116.08 | +1.00 | 0.0059 |
| Corridor C (Canyon) | 417.50 / 329.29 | 418.38 / 323.82 | +88.21 | +94.56 | +1.00 | 0.0059 |
*Note: Strictly matched seeds 0–9 (n=10) for both OSM-On (`exp1`) and OSM-Off (`exp4`). Paired two-sided Wilcoxon signed-rank tests for OSM-Off `JTG_LIMIT vs AASHTO_MIN` with Holm-Bonferroni correction across the m=3 corridors.*

## Table 5: Unit-Cost (+/-30%) & Alpine e_max=6% Sensitivity (5 Seeds, CN_BASE)

| Corridor | Scenario Tag | Standard | Feas. | Med CAPEX ($M) | Med BTR (%) |
| :--- | :--- | :--- | :---: | :---: | :---: |
| Corridor B (Mountain) | alpine_emax6 | AASHTO_MIN | 5/5 | 212.00 | 39.6 |
| Corridor B (Mountain) | alpine_emax6 | JTG_LIMIT | 5/5 | 265.80 | 55.0 |
| Corridor B (Mountain) | earth_minus30 | AASHTO_MIN | 5/5 | 184.91 | 31.2 |
| Corridor B (Mountain) | earth_minus30 | JTG_LIMIT | 5/5 | 253.79 | 56.0 |
| Corridor B (Mountain) | earth_plus30 | AASHTO_MIN | 5/5 | 210.81 | 38.2 |
| Corridor B (Mountain) | earth_plus30 | JTG_LIMIT | 5/5 | 300.05 | 64.2 |
| Corridor B (Mountain) | struct_minus30 | AASHTO_MIN | 5/5 | 183.82 | 50.2 |
| Corridor B (Mountain) | struct_minus30 | JTG_LIMIT | 5/5 | 208.39 | 65.3 |
| Corridor B (Mountain) | struct_plus30 | AASHTO_MIN | 5/5 | 232.72 | 31.8 |
| Corridor B (Mountain) | struct_plus30 | JTG_LIMIT | 5/5 | 323.24 | 51.5 |
| Corridor C (Canyon) | earth_minus30 | AASHTO_MIN | 5/5 | 312.29 | 66.7 |
| Corridor C (Canyon) | earth_minus30 | JTG_LIMIT | 5/5 | 370.40 | 71.1 |
| Corridor C (Canyon) | earth_plus30 | AASHTO_MIN | 5/5 | 347.82 | 73.8 |
| Corridor C (Canyon) | earth_plus30 | JTG_LIMIT | 5/5 | 427.35 | 78.2 |
| Corridor C (Canyon) | struct_minus30 | AASHTO_MIN | 5/5 | 249.15 | 73.4 |
| Corridor C (Canyon) | struct_minus30 | JTG_LIMIT | 5/5 | 308.63 | 80.8 |
| Corridor C (Canyon) | struct_plus30 | AASHTO_MIN | 5/5 | 397.80 | 64.4 |
| Corridor C (Canyon) | struct_plus30 | JTG_LIMIT | 5/5 | 512.15 | 72.2 |
