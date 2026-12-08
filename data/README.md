# Public Geospatial & Standard Parameters (`data/`)

- `standards_80kmh.json`: Frozen 36-parameter `G1–G6` standard matrix for four-lane `80 km/h` (`e_max = 8%`) highways comparing China `JTG_LIMIT`, `JTG_GENERAL` (`JTG D20-2017`), and U.S. `AASHTO_MIN` (`AASHTO 2018`).
- `corridors/corridors_spec.json`: Geographic bounds, O–D coordinates, and measured Copernicus GLO-30 DEM and OpenStreetMap coverage statistics across Corridors A (Hills), B (Mountain), and C (Deep Canyon).
- `cost_params/dual_cost_regimes.json`: Normalized `REGIME_CN_BASE` (`1.0x`) and `REGIME_INTL_HIGH_STRUCT` (`1.3x` bridge / `1.8x` tunnel) unit prices, structural trigger thresholds, and 30-year LCC parameters.
- `dem/` and `osm/`: Reprojected 30 m UTM GeoTIFF elevation grids and rasterized Tier 1/2 OSM exclusion/crossing masks (non-proprietary open data).
