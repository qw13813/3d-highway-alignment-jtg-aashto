# Source Modules (`src/`)

Modular Python 3.13 engine for standard-parameterized 3D highway alignment optimization and evaluation:

- `terrain/`: `CorridorTerrain` 30 m GeoTIFF elevation/slope/TRI loader and `OSMConstraints` water/built-up/crossing mask sampler.
- `geometry/`: Analytical horizontal clothoid–circle–clothoid alignment, symmetric parabolic vertical profile, and 20 m 3D centerline sampling.
- `standards/`: `spec_loader` (`G1–G6` matrix loader + surgical clause-swapper) and `compliance_checker` (bidirectional `G2–G6` constraint auditor).
- `cost_model/`: Two-layer earthwork & symmetric 100 m mass-haul balance, bridge/tunnel triggers, dual-regime CAPEX objective, and post-hoc 3D `V85`/truck/30-yr LCC evaluator.
- `optimizer/`: Stage 1 valley/contour Dijkstra seeder, deterministic H/V feasibility repair codec, and adaptive `TwoStageHybrid` (JADE) + baseline solvers (`StandardDE`, `DE+Repair`, `GA+Repair`, `PSO+Repair`).
