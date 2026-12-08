"""Generate publication-ready Figures 1-7 and Fig. S1 into figures/."""

from __future__ import annotations

from collections import defaultdict
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.colors import LightSource
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch
import matplotlib.patheffects as pe
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.cost_model import evaluate_alignment_3d, evaluate_operating_speed_safety, load_cost_config
from src.optimizer.encoding import CorridorCodec
from src.optimizer.stage2_joint_3d import is_fully_feasible
from src.standards import load_standard_profile
from src.terrain import CorridorTerrain, OSMConstraints

PHASE4_DIR = ROOT / "experiments" / "phase4"
PHASE4_FIG_DIR = PHASE4_DIR / "figures"
MS_FIG_DIR = ROOT / "figures"

CORRIDOR_SHORT = {
    0: "Corridor A (Hills)",
    1: "Corridor B (Mountain)",
    2: "Corridor C (Canyon)",
}
CORRIDOR_FULL = {
    0: "Corridor A: Moderate Hills",
    1: "Corridor B: Rugged Mountain",
    2: "Corridor C: Deep Canyon",
}
OKABE_ITO_STD = {
    "JTG_LIMIT": ("#D55E00", "-", 2.2),
    "AASHTO_MIN": ("#0072B2", "--", 2.1),
    "JTG_GENERAL": ("#009E73", ":", 2.3),
}


def generate_fig1_methodology_framework(out_path: Path) -> None:
    """Render a clean 4-stage methodology & clause-attribution flowchart."""
    fig, ax = plt.subplots(figsize=(14.8, 5.6), dpi=300)
    ax.set_xlim(0.0, 100.0)
    ax.set_ylim(0.0, 42.0)
    ax.axis("off")

    stages = [
        {
            "x": 2.0,
            "w": 21.5,
            "title": "Stage 1: Open Geospatial\n& Dual Cost Inputs",
            "hdr_col": "#0072B2",
            "fill_col": "#F0F6FA",
            "boxes": [
                ("Terrain Corridors (30 m DEM)", "Copernicus GLO-30 across 3 tiers:\nHills (A), Mountain (B), Canyon (C)"),
                ("OSM Tier 1 & 2 Control Layers", "Major rivers, streams, built-up\nzones, protected areas, road/rail"),
                ("Dual Structural Cost Regimes", "REGIME_CN_BASE (1.0x)\nINTL_HIGH_STRUCT (Br 1.3x / Tun 1.8x)"),
            ],
        },
        {
            "x": 26.8,
            "w": 21.5,
            "title": "Stage 2: Standard-Parameterized\n3D Engine (80 km/h)",
            "hdr_col": "#009E73",
            "fill_col": "#EFF8F4",
            "boxes": [
                ("Unified G1-G6 Clause Matrix", "JTG_LIMIT, JTG_GENERAL,\nand AASHTO_MIN (2018)"),
                ("Surgical Clause-Swap Engine", "Single swaps (+G1..+G6) & coupled\n(+G4+G6) injected into AASHTO_MIN"),
                ("3D Structural & Mass-Haul Cost", "Two-layer soil/rock cut, 100 m\nhaul, bridge piers, dual-bore tunnels"),
            ],
        },
        {
            "x": 51.6,
            "w": 21.5,
            "title": "Stage 3: Two-Stage Feasibility-\nPreserving HAO",
            "hdr_col": "#D55E00",
            "fill_col": "#FDF4EE",
            "boxes": [
                ("Step 3A: Multi-Corridor Seeding", "2D valley & hillside contour-tracking\nDijkstra paths (DEM + OSM)"),
                ("Step 3B: Block-Aware JADE", "Decaying p_top, H/V/Joint crossover,\ncoordinate polish, 3,500 NFE"),
                ("Step 3C: Deterministic H/V Repair", "Polytope grade/K/Lv projection, portal\nH-V consistency & Deb selection"),
            ],
        },
        {
            "x": 76.4,
            "w": 21.6,
            "title": "Stage 4: Multi-Dimensional\nAudit & Attribution",
            "hdr_col": "#CC79A7",
            "fill_col": "#FAF2F7",
            "boxes": [
                ("Economic & Structure Metrics", "CAPEX, Bridge-Tunnel Ratio (BTR),\ntunnel/bridge breakdown (n=15)"),
                ("3D Safety Consistency Metrics", "Lamm Crit. II |dV85| & bidirectional\nheavy-truck drop dV_trk"),
                ("30-Yr LCC & Nonparametric Stats", "Agency vs. Social LCC (10k-35k vpd);\nWilcoxon + Holm + Cliff's delta"),
            ],
        },
    ]

    for idx, st in enumerate(stages):
        x, w = st["x"], st["w"]
        outer = FancyBboxPatch(
            (x, 2.2),
            w,
            37.6,
            boxstyle="round,pad=0.3,rounding_size=1.1",
            facecolor=st["fill_col"],
            edgecolor=st["hdr_col"],
            linewidth=1.5,
            zorder=1,
        )
        ax.add_patch(outer)

        hdr = FancyBboxPatch(
            (x + 0.4, 32.8),
            w - 0.8,
            6.5,
            boxstyle="round,pad=0.15,rounding_size=0.8",
            facecolor=st["hdr_col"],
            edgecolor="none",
            zorder=2,
        )
        ax.add_patch(hdr)
        ax.text(
            x + w / 2.0,
            36.05,
            st["title"],
            ha="center",
            va="center",
            fontsize=9.3,
            fontweight="bold",
            color="white",
            zorder=3,
        )

        y_tops = [23.2, 13.4, 3.6]
        for (b_title, b_body), yb in zip(st["boxes"], y_tops):
            sub = FancyBboxPatch(
                (x + 0.9, yb),
                w - 1.8,
                8.2,
                boxstyle="round,pad=0.15,rounding_size=0.6",
                facecolor="white",
                edgecolor="#BBBBBB",
                linewidth=0.9,
                zorder=2,
            )
            ax.add_patch(sub)
            ax.text(
                x + w / 2.0,
                yb + 6.4,
                b_title,
                ha="center",
                va="center",
                fontsize=8.2,
                fontweight="bold",
                color="#1A1A1A",
                zorder=3,
            )
            ax.text(
                x + w / 2.0,
                yb + 2.8,
                b_body,
                ha="center",
                va="center",
                fontsize=7.35,
                color="#333333",
                linespacing=1.25,
                zorder=3,
            )

        if idx < len(stages) - 1:
            x_start = x + w + 0.35
            x_end = stages[idx + 1]["x"] - 0.35
            arr = FancyArrowPatch(
                (x_start, 21.0),
                (x_end, 21.0),
                arrowstyle="-|>,head_length=6.5,head_width=4.2",
                lw=2.0,
                color="#333333",
                zorder=4,
            )
            ax.add_patch(arr)

    fig.tight_layout(pad=0.35)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def _render_osm_terrain_panel(
    ax: plt.Axes,
    fig: plt.Figure,
    corr: dict[str, Any],
    ter: CorridorTerrain,
    osm: OSMConstraints,
    ls: LightSource,
    halo: list[Any],
    add_contours: bool = False,
) -> None:
    extent = [
        ter.bounds.left / 1000.0,
        ter.bounds.right / 1000.0,
        ter.bounds.bottom / 1000.0,
        ter.bounds.top / 1000.0,
    ]
    elev_nup = ter.elev[::-1, :]
    shade = ls.hillshade(elev_nup, vert_exag=1.6, dx=ter.dx, dy=ter.dy)
    im_elev = ax.imshow(elev_nup, extent=extent, origin="upper", cmap="Greys_r", alpha=0.82, aspect="equal")
    ax.imshow(shade, extent=extent, origin="upper", cmap="gray", alpha=0.35, aspect="equal")
    if add_contours:
        ax.contour(
            ter.xs / 1000.0,
            ter.ys / 1000.0,
            ter.elev,
            levels=8,
            colors="#222222",
            linewidths=0.35,
            alpha=0.35,
        )
    cbar = fig.colorbar(im_elev, ax=ax, fraction=0.036, pad=0.02)
    cbar.set_label("Elev. (m)", fontsize=8.8)
    cbar.ax.tick_params(labelsize=8.2)

    h_osm, w_osm = osm.shape
    ov = np.zeros((h_osm, w_osm, 4), dtype=np.float32)
    ov[osm.sensitive > 0] = [0.18, 0.55, 0.22, 0.16]
    ov[osm.water == 1] = [0.34, 0.71, 0.91, 0.65]
    ov[osm.water == 2] = [0.00, 0.30, 0.80, 0.88]
    ov[osm.crossing > 0] = [0.42, 0.28, 0.18, 0.80]
    ov[osm.built > 0] = [0.35, 0.08, 0.32, 0.78]
    ax.imshow(ov, extent=extent, origin="upper", aspect="equal")

    # 2 km scale bar (bottom-left) + North arrow (top-right)
    x0_s = extent[0] + 0.06 * (extent[1] - extent[0])
    y0_s = extent[2] + 0.06 * (extent[3] - extent[2])
    ax.plot([x0_s, x0_s + 2.0], [y0_s, y0_s], color="black", lw=2.8, solid_capstyle="butt", path_effects=halo, zorder=9)
    ax.text(x0_s + 1.0, y0_s + 0.28, "2 km", ha="center", va="bottom", fontsize=8.5, fontweight="bold", path_effects=halo, zorder=9)
    ax.annotate(
        "N",
        xy=(0.93, 0.94),
        xytext=(0.93, 0.83),
        xycoords="axes fraction",
        ha="center",
        va="center",
        fontsize=9.0,
        fontweight="bold",
        arrowprops={"arrowstyle": "-|>", "lw": 1.3, "color": "black"},
        path_effects=halo,
        zorder=9,
    )


def generate_fig2_study_corridors(spec: dict[str, Any], out_path: Path) -> None:
    """Publication-quality 3-panel DEM + OSM study corridor overview map."""
    fig, axes = plt.subplots(1, 3, figsize=(17.0, 5.9), dpi=300)
    ls = LightSource(azdeg=315, altdeg=45)
    halo = [pe.Stroke(linewidth=3.5, foreground="white"), pe.Normal()]
    panel_tags = ["(a)", "(b)", "(c)"]

    for cidx, (ax, corr) in enumerate(zip(axes, spec["corridors"])):
        ter = CorridorTerrain(ROOT / corr["local_dem_tif"])
        osm = OSMConstraints(ROOT / corr["local_osm_tif"])
        stats = corr["measured_dem_stats"]
        ox_km, oy_km = stats["od_utm_origin_m"][0] / 1000.0, stats["od_utm_origin_m"][1] / 1000.0
        dx_km, dy_km = stats["od_utm_dest_m"][0] / 1000.0, stats["od_utm_dest_m"][1] / 1000.0

        _render_osm_terrain_panel(ax, fig, corr, ter, osm, ls, halo, add_contours=True)
        ax.plot([ox_km, dx_km], [oy_km, dy_km], color="#E69F00", ls="--", lw=1.8, path_effects=halo, zorder=7)
        ax.scatter([ox_km], [oy_km], marker="^", s=74, facecolor="white", edgecolor="black", lw=1.2, zorder=8)
        ax.scatter([dx_km], [dy_km], marker="s", s=64, facecolor="white", edgecolor="black", lw=1.2, zorder=8)
        o_off = (-0.62, -0.35) if cidx == 1 else (0.25, 0.22)
        ax.text(ox_km + o_off[0], oy_km + o_off[1], "O", fontsize=9.2, fontweight="bold", color="black", path_effects=halo, zorder=9)
        ax.text(dx_km + 0.25, dy_km + 0.22, "D", fontsize=9.2, fontweight="bold", color="black", path_effects=halo, zorder=9)

        ax.set_title(
            f"{panel_tags[cidx]} {CORRIDOR_FULL[cidx]}\n"
            f"O-D: {stats['od_straight_dist_km']:.1f} km | Relief: {stats['relief_m']:.0f} m | "
            f"Slope: {stats['mean_slope_deg']:.1f}° | TRI: {stats['mean_tri_m']:.1f} m",
            fontsize=9.4,
            fontweight="bold",
            pad=6,
        )
        ax.set_xlabel(f"UTM Easting (km) [{corr['utm_epsg']}]", fontsize=9.0)
        ax.set_ylabel("UTM Northing (km)", fontsize=9.0)
        ax.tick_params(labelsize=8.4)

    legend_handles = [
        Line2D([0], [0], color="#E69F00", ls="--", lw=2.0, label="O-D Reference Chord"),
        Line2D([0], [0], marker="^", color="w", markerfacecolor="w", markeredgecolor="k", ms=8, label="Origin (O)"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor="w", markeredgecolor="k", ms=7.5, label="Destination (D)"),
        Patch(facecolor="#004DCC", alpha=0.85, label="Major River (OSM)"),
        Patch(facecolor="#56B4E9", alpha=0.65, label="Minor Stream (OSM)"),
        Patch(facecolor="#6B472E", alpha=0.80, label="Existing Road/Rail (OSM)"),
        Patch(facecolor="#591452", alpha=0.78, label="Built-Up Zone (OSM)"),
        Patch(facecolor="#2E8B57", alpha=0.28, label="Protected Area (OSM)"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=4,
        fontsize=8.8,
        frameon=True,
        facecolor="white",
        bbox_to_anchor=(0.5, 0.01),
    )
    fig.tight_layout(rect=[0.0, 0.11, 1.0, 0.99])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def generate_fig3_representative_alignments(spec: dict[str, Any], out_path: Path) -> dict[str, Any]:
    """Select median-seed Phase 4 CN_BASE alignments, verify <$0.01M re-decode, and plot 4x3 Plan+Profile."""
    exp1_path = PHASE4_DIR / "exp1_main_matrix.jsonl"
    rows: list[dict[str, Any]] = []
    with exp1_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                rows.append(json.loads(s))

    cells: dict[tuple[int, str], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        if r["regime_name"] == "REGIME_CN_BASE" and r["is_feasible"]:
            cells[(r["corridor_idx"], r["profile_name"])].append(r)

    cfg = load_cost_config()
    tun_thresh = float(cfg["structure_triggers"]["tunnel_cut_threshold_m"])
    br_thresh = float(cfg["structure_triggers"]["bridge_fill_threshold_m"])

    rep_records: dict[str, Any] = {}
    profiles_plot: dict[str, dict[str, Any]] = {}

    for cidx, corr in enumerate(spec["corridors"]):
        cid = corr["id"]
        ter = CorridorTerrain(ROOT / corr["local_dem_tif"])
        osm = OSMConstraints(ROOT / corr["local_osm_tif"])
        stats = corr["measured_dem_stats"]
        origin_xy = tuple(stats["od_utm_origin_m"])
        dest_xy = tuple(stats["od_utm_dest_m"])
        origin_z = float(stats["origin_elev_m"])
        dest_z = float(stats["dest_elev_m"])
        profiles_plot[cid] = {}

        for pname in ("JTG_LIMIT", "AASHTO_MIN", "JTG_GENERAL"):
            cands = cells.get((cidx, pname), [])
            if not cands:
                raise RuntimeError(f"No feasible CN_BASE candidates for corridor={cidx}, profile={pname}")
            med_cost = float(np.median([r["total_cost_musd"] for r in cands]))
            ordered = sorted(cands, key=lambda r: (abs(r["total_cost_musd"] - med_cost), r["seed"]))
            prof = load_standard_profile(pname)
            codec = CorridorCodec(
                origin_xy=origin_xy,
                dest_xy=dest_xy,
                origin_elev_m=origin_z,
                dest_elev_m=dest_z,
                terrain=ter,
                profile=prof,
                n_h_pis=7,
                n_v_pvis=16,
                max_lateral_m=5000.0,
                tunnel_cut_threshold_m=tun_thresh,
                bridge_fill_threshold_m=br_thresh,
                osm=osm,
            )

            chosen = None
            for cand in ordered:
                x_vec = np.asarray(cand["best_x"], dtype=np.float64)
                al = codec.decode(x_vec, apply_repair=True)
                ev = evaluate_alignment_3d(al, ter, osm, prof, regime_name="REGIME_CN_BASE", cost_cfg=cfg, ds=20.0)
                redec_cost_musd = ev.cost.total_cost_usd / 1e6
                diff_musd = abs(redec_cost_musd - cand["total_cost_musd"])
                if is_fully_feasible(ev) and diff_musd < 0.01:
                    chosen = (cand, al, ev, redec_cost_musd, diff_musd)
                    break

            if chosen is None:
                raise RuntimeError(
                    f"No candidate satisfied is_fully_feasible & <$0.01M re-decode match for corridor={cidx}, profile={pname}"
                )

            cand, al, ev, redec_cost_musd, diff_musd = chosen
            samp = ev.sampled_3d
            st = ev.structures
            c = ev.cost
            saf = evaluate_operating_speed_safety(al, samp, design_speed_kmh=80.0)
            key = f"C{cidx}|{pname}"
            rep_records[key] = {
                "corridor_idx": cidx,
                "corridor_id": cid,
                "profile_name": pname,
                "cell_median_cost_musd": round(med_cost, 3),
                "selected_seed": int(cand["seed"]),
                "logged_cost_musd": round(float(cand["total_cost_musd"]), 3),
                "redecoded_cost_musd": round(float(redec_cost_musd), 3),
                "redecode_diff_musd": round(float(diff_musd), 6),
                "total_length_km": round(c.total_length_m / 1000.0, 3),
                "bridge_length_km": round(c.bridge_length_m / 1000.0, 3),
                "tunnel_length_km": round(c.tunnel_length_m / 1000.0, 3),
                "btr_pct": round(c.bridge_tunnel_ratio_pct, 2),
                "lamm_crit2_kmh": round(saf.lamm_crit2_max_delta_v85_kmh, 2),
                "max_truck_speed_drop_kmh": round(saf.max_truck_speed_drop_kmh, 2),
            }
            profiles_plot[cid][pname] = {
                "seed": int(cand["seed"]),
                "x": samp.x,
                "y": samp.y,
                "s": samp.s,
                "z_ground": samp.z_ground,
                "z_design": samp.z_design,
                "total_cost_musd": c.total_cost_usd / 1e6,
                "bridge_length_km": c.bridge_length_m / 1000.0,
                "tunnel_length_km": c.tunnel_length_m / 1000.0,
                "btr_pct": c.bridge_tunnel_ratio_pct,
                "bridges": [[float(sp.start_station_m), float(sp.end_station_m)] for sp in st.bridges],
                "tunnels": [[float(sp.start_station_m), float(sp.end_station_m)] for sp in st.tunnels],
            }
            print(
                f"  Representative C{cidx}|{pname:11s}: seed={cand['seed']:2d} | "
                f"logged=${cand['total_cost_musd']:.2f}M vs redec=${redec_cost_musd:.2f}M (diff=${diff_musd:.5f}M) | "
                f"Br={c.bridge_length_m/1000.0:.2f}km Tun={c.tunnel_length_m/1000.0:.2f}km BTR={c.bridge_tunnel_ratio_pct:.1f}%",
                flush=True,
            )

    rep_json_path = PHASE4_DIR / "phase4_representative_alignments.json"
    rep_json_path.write_text(json.dumps(rep_records, indent=2, allow_nan=False), encoding="utf-8")

    # Plot 4x3 figure without suptitle
    fig, axes = plt.subplots(
        4,
        3,
        figsize=(19.5, 16.0),
        dpi=300,
        gridspec_kw={"height_ratios": [1.35, 0.85, 0.85, 0.85]},
    )
    ls = LightSource(azdeg=315, altdeg=45)
    halo = [pe.Stroke(linewidth=3.8, foreground="white"), pe.Normal()]
    panel_tags = [
        ["(a)", "(b)", "(c)"],
        ["(d)", "(e)", "(f)"],
        ["(g)", "(h)", "(i)"],
        ["(j)", "(k)", "(l)"],
    ]

    for col_idx, corr in enumerate(spec["corridors"]):
        cname = CORRIDOR_FULL[col_idx]
        cid = corr["id"]
        prof_by_std = profiles_plot[cid]
        ter = CorridorTerrain(ROOT / corr["local_dem_tif"])
        osm = OSMConstraints(ROOT / corr["local_osm_tif"])
        stats = corr["measured_dem_stats"]
        ox_km, oy_km = stats["od_utm_origin_m"][0] / 1000.0, stats["od_utm_origin_m"][1] / 1000.0
        dx_km, dy_km = stats["od_utm_dest_m"][0] / 1000.0, stats["od_utm_dest_m"][1] / 1000.0

        ax_plan = axes[0, col_idx]
        _render_osm_terrain_panel(ax_plan, fig, corr, ter, osm, ls, halo, add_contours=False)
        for pname in ("JTG_GENERAL", "AASHTO_MIN", "JTG_LIMIT"):
            col, lstyle, lw_p = OKABE_ITO_STD[pname]
            pdata = prof_by_std[pname]
            px = np.asarray(pdata["x"], dtype=np.float64) / 1000.0
            py = np.asarray(pdata["y"], dtype=np.float64) / 1000.0
            ax_plan.plot(px, py, color=col, ls=lstyle, lw=lw_p, path_effects=halo, zorder=5 if pname == "JTG_LIMIT" else 4)

        ax_plan.scatter([ox_km], [oy_km], marker="^", s=74, facecolor="white", edgecolor="black", lw=1.2, zorder=8)
        ax_plan.scatter([dx_km], [dy_km], marker="s", s=64, facecolor="white", edgecolor="black", lw=1.2, zorder=8)
        o_off = (-0.45, -0.35) if col_idx == 1 else (0.25, 0.20)
        ax_plan.text(ox_km + o_off[0], oy_km + o_off[1], "O", fontsize=9.5, fontweight="bold", color="black", path_effects=halo, zorder=9)
        ax_plan.text(dx_km + 0.25, dy_km + 0.20, "D", fontsize=9.5, fontweight="bold", color="black", path_effects=halo, zorder=9)
        ax_plan.set_title(f"{panel_tags[0][col_idx]} {cname}: Plan View", fontsize=11.2, fontweight="bold")
        ax_plan.set_xlabel(f"UTM Easting (km) [{corr['utm_epsg']}]", fontsize=9.4)
        ax_plan.set_ylabel("UTM Northing (km)", fontsize=9.4)
        ax_plan.tick_params(labelsize=8.6)

        jtg_p = prof_by_std["JTG_LIMIT"]
        aas_p = prof_by_std["AASHTO_MIN"]
        gen_p = prof_by_std["JTG_GENERAL"]
        z_all = np.concatenate([
            jtg_p["z_ground"], jtg_p["z_design"],
            aas_p["z_ground"], aas_p["z_design"],
            gen_p["z_ground"], gen_p["z_design"],
        ])
        z_min_col = float(np.min(z_all)) - 45.0
        z_max_col = float(np.max(z_all)) + 45.0
        x_max_col = max(float(jtg_p["s"][-1]), float(aas_p["s"][-1]), float(gen_p["s"][-1])) / 1000.0 * 1.02

        for row_idx, std_name, pdata in (
            (1, "JTG_LIMIT", jtg_p),
            (2, "AASHTO_MIN", aas_p),
            (3, "JTG_GENERAL", gen_p),
        ):
            col, lstyle, _ = OKABE_ITO_STD[std_name]
            ax_prof = axes[row_idx, col_idx]
            s_km = np.asarray(pdata["s"], dtype=np.float64) / 1000.0
            zg = np.asarray(pdata["z_ground"], dtype=np.float64)
            zd = np.asarray(pdata["z_design"], dtype=np.float64)

            ax_prof.fill_between(s_km, z_min_col, zg, color="#d9d2c5", alpha=0.72)
            for sp_start, sp_end in pdata["bridges"]:
                ax_prof.axvspan(sp_start / 1000.0, sp_end / 1000.0, color="#56B4E9", alpha=0.22)
            for sp_start, sp_end in pdata["tunnels"]:
                ax_prof.axvspan(sp_start / 1000.0, sp_end / 1000.0, color="#444444", alpha=0.22)
            ax_prof.plot(s_km, zd, color=col, ls=lstyle, lw=2.0)

            ax_prof.set_xlim(0.0, x_max_col)
            ax_prof.set_ylim(z_min_col, z_max_col)
            ax_prof.set_title(
                f"{panel_tags[row_idx][col_idx]} {std_name} (Seed {pdata['seed']}): ${pdata['total_cost_musd']:.1f}M | "
                f"Br {pdata['bridge_length_km']:.2f}km | Tun {pdata['tunnel_length_km']:.2f}km | "
                f"BTR {pdata['btr_pct']:.1f}%",
                fontsize=10.2,
                fontweight="bold",
            )
            if row_idx == 3:
                ax_prof.set_xlabel("Station Chainage (km)", fontsize=9.4)
            ax_prof.set_ylabel("Elevation (m)", fontsize=9.4)
            ax_prof.tick_params(labelsize=8.6)
            ax_prof.grid(True, alpha=0.28)

    shared_handles = [
        Line2D([0], [0], color="#D55E00", ls="-", lw=2.4, label="JTG_LIMIT Grade / Route"),
        Line2D([0], [0], color="#0072B2", ls="--", lw=2.4, label="AASHTO_MIN Grade / Route"),
        Line2D([0], [0], color="#009E73", ls=":", lw=2.4, label="JTG_GENERAL Grade / Route"),
        Patch(facecolor="#d9d2c5", edgecolor="#999999", alpha=0.75, label="Centerline Ground Profile"),
        Patch(facecolor="#56B4E9", alpha=0.35, label="Bridge Span"),
        Patch(facecolor="#444444", alpha=0.35, label="Tunnel Span"),
        Patch(facecolor="#004DCC", alpha=0.80, label="Major River (OSM)"),
        Patch(facecolor="#56B4E9", alpha=0.62, label="Minor Stream (OSM)"),
        Patch(facecolor="#6B472E", alpha=0.78, label="Existing Road/Rail (OSM)"),
        Patch(facecolor="#591452", alpha=0.75, label="Built-Up (OSM)"),
        Patch(facecolor="#2E8B57", alpha=0.25, label="Protected Area (OSM)"),
        Line2D([0], [0], marker="^", color="w", markerfacecolor="w", markeredgecolor="k", ms=8, label="Origin (O) / Dest (D, □)"),
    ]
    fig.legend(
        handles=shared_handles,
        loc="lower center",
        ncol=6,
        fontsize=9.1,
        frameon=True,
        facecolor="white",
        bbox_to_anchor=(0.5, 0.008),
    )
    fig.tight_layout(rect=[0, 0.055, 1, 0.99])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return rep_records


def sync_phase4_figures() -> None:
    """Copy polished Phase 4 figures into figures/ with sequential figure numbering."""
    mapping = [
        ("fig1_algo_benchmark_15seed.png", "fig3_algo_benchmark_15seed.png"),
        ("fig2_main_capex_btr_regimes.png", "fig4_main_capex_btr_regimes.png"),
        ("fig3_clause_tornado_attribution.png", "fig6_clause_tornado_attribution.png"),
        ("fig4_safety_lcc_aadt_crossover.png", "fig7_safety_lcc_aadt_crossover.png"),
        ("fig5_osm_deconfounding_and_sensitivity.png", "figS1_osm_deconfounding_and_sensitivity.png"),
    ]
    for src_name, dst_name in mapping:
        src = PHASE4_FIG_DIR / src_name
        dst = MS_FIG_DIR / dst_name
        if not src.exists():
            raise FileNotFoundError(f"Expected Phase 4 figure not found: {src}")
        shutil.copy2(src, dst)
        print(f"Synced {src.name} -> {dst}", flush=True)


def main() -> int:
    MS_FIG_DIR.mkdir(parents=True, exist_ok=True)
    for stale_name in (
        "fig3_phase4_representative_3d_alignments.png",
        "fig4_algo_benchmark_15seed.png",
        "fig5_main_capex_btr_regimes.png",
    ):
        stale_path = MS_FIG_DIR / stale_name
        if stale_path.exists():
            stale_path.unlink()

    spec = json.loads((ROOT / "data" / "corridors" / "corridors_spec.json").read_text(encoding="utf-8"))

    print("Generating Fig. 1 (Methodology Framework)...", flush=True)
    generate_fig1_methodology_framework(MS_FIG_DIR / "fig1_methodology_framework.png")

    print("Generating Fig. 2 (Study Corridors DEM & OSM Overview)...", flush=True)
    generate_fig2_study_corridors(spec, MS_FIG_DIR / "fig2_study_corridors_dem_osm.png")

    print("Generating Fig. 5 (Phase 4 Representative 4x3 Plan & Profile Alignments)...", flush=True)
    generate_fig3_representative_alignments(spec, MS_FIG_DIR / "fig5_phase4_representative_3d_alignments.png")

    print("Syncing polished Phase 4 figures -> figures/...", flush=True)
    sync_phase4_figures()
    print(f"Done. All 8 publication figures ready in {MS_FIG_DIR}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
