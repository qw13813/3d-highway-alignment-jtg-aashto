"""Standards loader, clause-ablation builder, and verified geometric checks.

All numeric thresholds are loaded directly from `data/standards_80kmh.json`,
which was verified by the author against JTG D20-2017 and AASHTO Green Book (2018).
"""

from __future__ import annotations

import copy
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

ALL_GROUPS: tuple[str, ...] = ("G1", "G2", "G3", "G4", "G5", "G6")
DEFAULT_STANDARDS_PATH: Path = (
    Path(__file__).resolve().parents[2] / "data" / "standards_80kmh.json"
)


@dataclass(frozen=True)
class StandardProfile:
    """Frozen 4-lane 80 km/h highway geometric standard profile."""

    name: str
    label: str
    standard_family: str
    groups: dict[str, dict[str, Any]]
    metadata: dict[str, Any]

    def group(self, group_id: str) -> dict[str, Any]:
        """Return parameter dictionary for clause group `G1`..`G6`."""
        if group_id not in self.groups:
            raise KeyError(f"Unknown clause group '{group_id}'. Expected one of {ALL_GROUPS}.")
        return self.groups[group_id]


def _load_raw_standards(path: Path | None = None) -> dict[str, Any]:
    target = Path(path) if path is not None else DEFAULT_STANDARDS_PATH
    with target.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def load_standard_profile(
    name: str,
    standards_path: Path | None = None,
) -> StandardProfile:
    """Load a frozen baseline profile (`JTG_LIMIT`, `JTG_GENERAL`, or `AASHTO_MIN`)."""
    raw = _load_raw_standards(standards_path)
    profiles = raw["profiles"]
    if name not in profiles:
        available = ", ".join(sorted(profiles.keys()))
        raise KeyError(f"Unknown profile '{name}'. Available profiles: {available}")

    entry = profiles[name]
    groups = {g: copy.deepcopy(entry[g]) for g in ALL_GROUPS}
    return StandardProfile(
        name=name,
        label=entry["label"],
        standard_family=entry["standard_family"],
        groups=groups,
        metadata=copy.deepcopy(raw["metadata"]),
    )


def build_ablation_profile(
    base: str,
    donor: str,
    swap_groups: Iterable[str],
    standards_path: Path | None = None,
) -> StandardProfile:
    """Create a hybrid profile by swapping selected clause groups `G1`..`G6` from `donor` into `base`.

    Used in Phase 4 factorial/ablation experiments to attribute cost and bridge-tunnel
    differences to individual specification clause groups.
    """
    base_prof = load_standard_profile(base, standards_path=standards_path)
    donor_prof = load_standard_profile(donor, standards_path=standards_path)

    swap_list = list(swap_groups)
    for grp in swap_list:
        if grp not in ALL_GROUPS:
            raise ValueError(f"Invalid clause group '{grp}'. Expected one of {ALL_GROUPS}.")

    merged_groups = copy.deepcopy(base_prof.groups)
    for grp in swap_list:
        merged_groups[grp] = copy.deepcopy(donor_prof.groups[grp])

    swap_tag = "+".join(swap_list) if swap_list else "NONE"
    return StandardProfile(
        name=f"{base}_SWAP_{donor}[{swap_tag}]",
        label=f"{base_prof.name} with {swap_tag} from {donor_prof.name}",
        standard_family=f"{base_prof.standard_family} (ablation: {swap_tag} <- {donor_prof.standard_family})",
        groups=merged_groups,
        metadata=base_prof.metadata,
    )


def aashto_min_spiral_length(
    radius_m: float,
    speed_kmh: float = 80.0,
    p_min: float = 0.20,
    C: float = 1.2,
) -> float:
    """Compute AASHTO Green Book 2018 minimum spiral length (Eq. 3-26 ~ 3-28, Section 3.3.8.4.3).

    Returns max(sqrt(24 * p_min * R), 0.0214 * V^3 / (R * C)).
    """
    if radius_m <= 0:
        raise ValueError("radius_m must be positive.")
    if speed_kmh <= 0 or p_min <= 0 or C <= 0:
        raise ValueError("speed_kmh, p_min, and C must be positive.")

    lateral_offset_term = math.sqrt(24.0 * p_min * radius_m)
    comfort_term = 0.0214 * (speed_kmh**3) / (radius_m * C)
    return max(lateral_offset_term, comfort_term)


def aashto_ssd_grade_adjusted(
    speed_kmh: float,
    grade_decimal: float,
    t_r: float = 2.5,
    decel_m_s2: float = 3.4,
) -> float:
    """Compute AASHTO 2018 metric stopping sight distance adjusted for grade (Eq. 3-2 & Eq. 3-3).

    Args:
        speed_kmh: Design speed in km/h (e.g., 80.0).
        grade_decimal: Longitudinal grade as decimal (+ upgrade, - downgrade, e.g. -0.06 for -6%).
        t_r: Brake reaction time in seconds (default 2.5 s).
        decel_m_s2: Comfortable deceleration rate in m/s^2 (default 3.4 m/s^2).
    """
    if speed_kmh <= 0 or t_r <= 0 or decel_m_s2 <= 0:
        raise ValueError("speed_kmh, t_r, and decel_m_s2 must be positive.")

    effective_friction = (decel_m_s2 / 9.81) + grade_decimal
    if effective_friction <= 0:
        raise ValueError("Downgrade exceeds braking deceleration capability.")

    reaction_dist = 0.278 * speed_kmh * t_r
    braking_dist = (speed_kmh**2) / (254.0 * effective_friction)
    return reaction_dist + braking_dist


def design_superelevation_pct(radius_m: float, profile: StandardProfile) -> float:
    """Estimate design superelevation rate (%) from curve radius using AASHTO/JTG Method 5-style interpolation."""
    g2 = profile.group("G2")
    r_min = float(g2.get("e_max_radius_m") or g2["min_radius_m"])
    r_no_sup = float(g2["no_superelevation_radius_m"])
    e_max = float(g2["e_max_pct"])
    nc = float(g2.get("normal_crown_pct") or 2.0)

    if radius_m >= r_no_sup - 1e-6:
        return 0.0
    if radius_m <= r_min + 1e-6:
        return e_max
    frac = ((1.0 / radius_m) - (1.0 / r_no_sup)) / max((1.0 / r_min) - (1.0 / r_no_sup), 1e-12)
    e_val = e_max * (max(0.0, min(1.0, frac)) ** 0.75)
    return float(max(nc, min(e_max, e_val)))


def min_superelevation_runoff_and_runout_m(radius_m: float, profile: StandardProfile) -> tuple[float, float]:
    """Compute minimum superelevation runoff L_r (m) and tangent runout L_t (m) for 2-lane rotation."""
    e_pct = design_superelevation_pct(radius_m, profile)
    if e_pct <= 1e-9:
        return 0.0, 0.0
    g2 = profile.group("G2")
    nc = float(g2.get("normal_crown_pct") or 2.0)
    w_rot = float(g2.get("superelevation_rotation_width_m") or 7.5)
    delta_pct = float(g2.get("superelevation_delta_pct") or 0.50)
    bw = float(g2.get("lane_adjustment_bw") or 1.0)
    l_r = (w_rot * e_pct * bw) / max(delta_pct, 1e-6)
    l_t = l_r * (nc / e_pct)
    return float(l_r), float(l_t)


def _interpolate_table_8_3_5(
    avg_grade_pct: float,
    limits: list[dict[str, float]],
) -> tuple[float, float]:
    """Conservatively interpolate (max_length_km, max_delta_h_m) from JTG Table 8.3.5."""
    sorted_rows = sorted(limits, key=lambda r: r["avg_grade_pct"])
    if avg_grade_pct <= sorted_rows[0]["avg_grade_pct"]:
        return sorted_rows[0]["max_length_km"], sorted_rows[0]["max_delta_h_m"]

    if avg_grade_pct > sorted_rows[-1]["avg_grade_pct"]:
        # Beyond 6.0% average grade violates max grade itself; return strictest limit
        return sorted_rows[-1]["max_length_km"], sorted_rows[-1]["max_delta_h_m"]

    for i in range(len(sorted_rows) - 1):
        low = sorted_rows[i]
        high = sorted_rows[i + 1]
        if low["avg_grade_pct"] <= avg_grade_pct <= high["avg_grade_pct"]:
            span = high["avg_grade_pct"] - low["avg_grade_pct"]
            ratio = (avg_grade_pct - low["avg_grade_pct"]) / span if span > 0 else 0.0
            max_len = low["max_length_km"] + ratio * (high["max_length_km"] - low["max_length_km"])
            max_dh = low["max_delta_h_m"] + ratio * (high["max_delta_h_m"] - low["max_delta_h_m"])
            return max_len, max_dh

    return sorted_rows[-1]["max_length_km"], sorted_rows[-1]["max_delta_h_m"]


def check_jtg_table_8_3_5_downhill(
    avg_grade_pct: float,
    length_km: float,
    delta_h_m: float,
    profile: StandardProfile,
) -> tuple[bool, str]:
    """Check continuous steep downhill segment against JTG D20-2017 Table 8.3.5 (80 km/h).

    Returns `(is_compliant, reason)`. If the profile has no Table 8.3.5 limits (e.g., AASHTO_MIN),
    returns `(True, "Not constrained by JTG Table 8.3.5")`.
    """
    g4 = profile.group("G4")
    limits = g4.get("jtg_table_8_3_5_downhill_limits") or []
    unconstrained_below = g4.get("downhill_unconstrained_below_pct")

    if not limits:
        return True, "Not constrained by JTG Table 8.3.5."

    abs_grade = abs(avg_grade_pct)
    if unconstrained_below is not None and abs_grade < float(unconstrained_below):
        return True, f"Average downhill grade {abs_grade:.2f}% < {unconstrained_below:.1f}% (unconstrained)."

    max_allowed_grade = float(g4["max_grade_pct"])
    if abs_grade > max_allowed_grade + 1e-9:
        return False, f"Average grade {abs_grade:.2f}% exceeds profile max grade {max_allowed_grade:.2f}%."

    max_len_km, max_dh_m = _interpolate_table_8_3_5(abs_grade, limits)
    violations: list[str] = []
    if length_km > max_len_km + 1e-9:
        violations.append(f"length {length_km:.2f} km > limit {max_len_km:.2f} km")
    if delta_h_m > max_dh_m + 1e-9:
        violations.append(f"elevation drop {delta_h_m:.1f} m > limit {max_dh_m:.1f} m")

    if violations:
        return False, f"Violates JTG Table 8.3.5 at {abs_grade:.2f}%: " + "; ".join(violations)
    return True, (
        f"Complies with JTG Table 8.3.5 at {abs_grade:.2f}% "
        f"(len {length_km:.2f}<={max_len_km:.2f} km, dH {delta_h_m:.1f}<={max_dh_m:.1f} m)."
    )


def check_tunnel_grade(
    grade_pct: float,
    tunnel_length_m: float,
    profile: StandardProfile,
    allow_jtg_exception: bool = False,
) -> tuple[bool, str]:
    """Check longitudinal grade inside a tunnel against `G6` and `G4` limits.

    Handles JTG D20-2017 Sec. 8.2.5 (<100 m short-tunnel exemption, 0.3% min drainage grade,
    3.0% standard max grade, optional 4.0% justified exception) vs. AASHTO Green Book 2018.
    """
    if tunnel_length_m <= 0:
        raise ValueError("tunnel_length_m must be positive.")

    g4 = profile.group("G4")
    g6 = profile.group("G6")
    abs_grade = abs(grade_pct)

    exempt_len = g6.get("tunnel_short_exempt_length_m")
    if exempt_len is not None and tunnel_length_m < float(exempt_len):
        road_max = float(g4["max_grade_pct"])
        if abs_grade <= road_max + 1e-9:
            return True, (
                f"Short tunnel ({tunnel_length_m:.1f} m < {exempt_len:.1f} m) exempt from 3% cap and 0.3% min; "
                f"grade {abs_grade:.2f}% <= roadway max {road_max:.2f}%."
            )
        return False, f"Short tunnel grade {abs_grade:.2f}% exceeds roadway max {road_max:.2f}%."

    min_grade = float(g6["tunnel_min_grade_pct"])
    if abs_grade < min_grade - 1e-9:
        return False, f"Tunnel grade {abs_grade:.2f}% < minimum drainage grade {min_grade:.2f}%."

    max_grade = (
        float(g6["tunnel_max_grade_exception_pct"])
        if allow_jtg_exception
        else float(g6["tunnel_max_grade_pct"])
    )
    if abs_grade > max_grade + 1e-9:
        return False, (
            f"Tunnel grade {abs_grade:.2f}% exceeds G6 tunnel max {max_grade:.2f}% "
            f"(length {tunnel_length_m:.1f} m)."
        )

    return True, f"Tunnel grade {abs_grade:.2f}% complies with limit <= {max_grade:.2f}%."
