"""Design standards loader and clause-swapping utilities (JTG D20-2017 & AASHTO 2018)."""

from .compliance_checker import ComplianceReport, check_alignment_compliance
from .spec_loader import (
    ALL_GROUPS,
    DEFAULT_STANDARDS_PATH,
    StandardProfile,
    aashto_min_spiral_length,
    aashto_ssd_grade_adjusted,
    build_ablation_profile,
    check_jtg_table_8_3_5_downhill,
    check_tunnel_grade,
    design_superelevation_pct,
    load_standard_profile,
    min_superelevation_runoff_and_runout_m,
)

__all__ = [
    "ALL_GROUPS",
    "ComplianceReport",
    "DEFAULT_STANDARDS_PATH",
    "StandardProfile",
    "aashto_min_spiral_length",
    "aashto_ssd_grade_adjusted",
    "build_ablation_profile",
    "check_alignment_compliance",
    "check_jtg_table_8_3_5_downhill",
    "check_tunnel_grade",
    "design_superelevation_pct",
    "load_standard_profile",
    "min_superelevation_runoff_and_runout_m",
]
