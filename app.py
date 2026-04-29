import io
import json
import math
import textwrap
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

try:
    from sklearn.ensemble import GradientBoostingRegressor
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import r2_score, mean_absolute_error
    SKLEARN_AVAILABLE = True
except Exception:
    SKLEARN_AVAILABLE = False

APP_NAME = "Navon MinePlan Optimiser™"
APP_TAGLINE = "Short- and long-term mine planning, production scheduling, stockpile blending and NPV optimisation."
DATA_DIR = Path("data")
ASSETS_DIR = Path("assets")
LOGO_PATH = ASSETS_DIR / "navon_labs_logo.png"
COPPER_SAMPLE = DATA_DIR / "copper_block_model.csv"
DIAMOND_SAMPLE = DATA_DIR / "diamond_block_model.csv"

DATA_DIR.mkdir(exist_ok=True)
ASSETS_DIR.mkdir(exist_ok=True)

# -----------------------------
# Streamlit page + styling
# -----------------------------
st.set_page_config(
    page_title=f"{APP_NAME} – Mine Planning",
    page_icon="⛏️",
    layout="wide",
)

st.markdown(
    """
    <style>
      .stApp {
        background:
          radial-gradient(circle at top left, rgba(234, 179, 8, 0.13), transparent 24%),
          radial-gradient(circle at top right, rgba(20, 184, 166, 0.13), transparent 27%),
          linear-gradient(180deg, #f7f8fb 0%, #eef3f6 100%);
      }
      .block-container { padding-top: 1.05rem; padding-bottom: 2.4rem; }
      .mine-hero {
        padding: 1.3rem 1.4rem;
        border-radius: 24px;
        background: linear-gradient(135deg, rgba(15, 23, 42, 0.98), rgba(8, 47, 73, 0.95), rgba(15, 118, 110, 0.88));
        color: #f8fafc;
        border: 1px solid rgba(15, 23, 42, 0.12);
        box-shadow: 0 18px 42px rgba(15, 23, 42, 0.14);
      }
      .hero-muted { color: rgba(226, 232, 240, 0.90); font-size: 0.98rem; }
      .tag {
        display:inline-block; padding: 0.26rem 0.7rem; border-radius: 999px;
        border: 1px solid rgba(255,255,255,0.20); background: rgba(255,255,255,0.12);
        color: #f8fafc; font-size: 0.82rem; margin-right: 0.38rem; margin-top: 0.38rem;
      }
      .section-card {
        padding: 1.05rem 1.1rem;
        border-radius: 20px;
        border: 1px solid rgba(15, 23, 42, 0.08);
        background: rgba(255,255,255,0.77);
        box-shadow: 0 8px 22px rgba(15, 23, 42, 0.055);
      }
      .metric-card {
        padding: 1rem 1.05rem;
        border-radius: 18px;
        border: 1px solid rgba(15, 23, 42, 0.08);
        background: rgba(255,255,255,0.86);
        box-shadow: 0 12px 28px rgba(15, 23, 42, 0.06);
      }
      .mini-stat {
        padding: 0.82rem 0.92rem;
        border-radius: 16px;
        background: rgba(255,255,255,0.10);
        border: 1px solid rgba(255,255,255,0.13);
        min-height: 94px;
      }
      .mini-stat .label {
        color: rgba(226, 232, 240, 0.85);
        font-size: 0.82rem;
        text-transform: uppercase;
        letter-spacing: 0.045em;
      }
      .mini-stat .value {
        color: #ffffff;
        font-size: 1.55rem;
        font-weight: 750;
        margin-top: 0.35rem;
      }
      .mini-stat .detail {
        color: rgba(226, 232, 240, 0.88);
        font-size: 0.84rem;
        margin-top: 0.2rem;
      }
      .small-muted { color: rgba(15, 23, 42, 0.64); font-size: 0.94rem; }
      .warning-box {
        padding: 0.95rem 1.0rem;
        border-radius: 18px;
        border: 1px solid rgba(245, 158, 11, 0.22);
        background: rgba(255, 251, 235, 0.88);
      }
      .success-box {
        padding: 0.95rem 1.0rem;
        border-radius: 18px;
        border: 1px solid rgba(16, 185, 129, 0.22);
        background: rgba(236, 253, 245, 0.88);
      }
      div[data-testid="stMetric"] {
        background: rgba(255,255,255,0.84);
        border: 1px solid rgba(15, 23, 42, 0.07);
        padding: 0.85rem 0.9rem;
        border-radius: 18px;
        box-shadow: 0 8px 20px rgba(15, 23, 42, 0.045);
      }
    </style>
    """,
    unsafe_allow_html=True,
)

# -----------------------------
# Utility functions
# -----------------------------
def fmt_money(x):
    if pd.isna(x):
        return "$0"
    sign = "-" if x < 0 else ""
    x = abs(float(x))
    if x >= 1e9:
        return f"{sign}${x/1e9:,.2f}B"
    if x >= 1e6:
        return f"{sign}${x/1e6:,.2f}M"
    if x >= 1e3:
        return f"{sign}${x/1e3:,.1f}k"
    return f"{sign}${x:,.0f}"


def fmt_tonnes(x):
    if pd.isna(x):
        return "0 t"
    x = float(x)
    if abs(x) >= 1e6:
        return f"{x/1e6:,.2f} Mt"
    if abs(x) >= 1e3:
        return f"{x/1e3:,.1f} kt"
    return f"{x:,.0f} t"


def grade_label(commodity):
    return "%Cu" if commodity == "Copper" else "cpht"


def unit_label(commodity):
    return "t Cu" if commodity == "Copper" else "carats"


def safe_float(value, default):
    try:
        if value is None or (isinstance(value, float) and math.isnan(value)):
            return default
        return float(value)
    except Exception:
        return default


# -----------------------------
# Synthetic block models
# -----------------------------
def generate_block_model(commodity="Copper", nx=12, ny=10, nz=5, seed=42):
    """Generate a realistic demonstration block model with simplified slope precedence."""
    rng = np.random.default_rng(seed)
    rows = []
    cx, cy = (nx - 1) / 2, (ny - 1) / 2

    for bench in range(nz):
        bench_depth = bench * 12
        for x in range(nx):
            for y in range(ny):
                # Pit narrows with depth; leave corners as waste/air to create pushback shape
                normalized_radius = ((x - cx) ** 2 / max(cx, 1) ** 2 + (y - cy) ** 2 / max(cy, 1) ** 2) ** 0.5
                if normalized_radius > 1.22 - 0.085 * bench:
                    continue

                tonnes = float(rng.normal(120_000 if commodity == "Copper" else 85_000, 12_000))
                tonnes = max(45_000, tonnes)
                density = float(rng.uniform(2.55, 2.85) if commodity == "Copper" else rng.uniform(2.25, 2.72))
                hardness = float(rng.uniform(35, 85))
                phase = int(1 + (x > cx) + 2 * (y > cy))

                lens = np.exp(-(((x - cx) ** 2) / (2 * (nx * 0.22) ** 2) + ((y - cy) ** 2) / (2 * (ny * 0.22) ** 2)))
                bench_factor = 1.0 + 0.06 * bench
                noise = rng.normal(0, 0.045 if commodity == "Copper" else 6.0)

                if commodity == "Copper":
                    grade = 0.12 + 0.88 * lens * bench_factor + noise
                    grade = float(np.clip(grade, 0.03, 1.65))
                    cutoff = 0.28
                    ore_factor = 1.0 if grade >= cutoff else 0.0
                    ore_tonnes = tonnes * ore_factor
                    recovery = float(np.clip(rng.normal(0.88 + 0.02 * lens, 0.018), 0.78, 0.94))
                    mining_cost = float(rng.normal(3.2 + 0.18 * bench + 0.008 * hardness, 0.22))
                    processing_cost = float(rng.normal(10.5 + 0.02 * hardness, 0.75)) if ore_factor else 0.0
                    price = 9_000.0
                    selling_cost = 380.0
                    material = "Ore" if ore_factor else "Waste"
                    geo_domain = rng.choice(["Porphyry", "Breccia", "Skarn", "Waste Halo"], p=[0.42, 0.25, 0.16, 0.17])
                else:
                    # Kimberlite pipe style: carats per hundred tonnes; highest grade around pipe core
                    pipe = np.exp(-(((x - cx) ** 2) / (2 * (nx * 0.18) ** 2) + ((y - cy) ** 2) / (2 * (ny * 0.18) ** 2)))
                    grade = 8 + 135 * pipe * (1.02 + 0.03 * bench) + noise
                    grade = float(np.clip(grade, 0.0, 230.0))
                    cutoff = 28.0
                    ore_factor = 1.0 if grade >= cutoff else 0.0
                    ore_tonnes = tonnes * ore_factor
                    recovery = float(np.clip(rng.normal(0.82 + 0.04 * pipe, 0.03), 0.68, 0.93))
                    mining_cost = float(rng.normal(4.8 + 0.22 * bench + 0.005 * hardness, 0.35))
                    processing_cost = float(rng.normal(16.5 + 0.015 * hardness, 1.2)) if ore_factor else 0.0
                    price = float(np.clip(rng.normal(118 + 25 * pipe, 12), 65, 190))
                    selling_cost = 5.0
                    material = "Kimberlite Ore" if ore_factor else "Waste/Low Grade"
                    geo_domain = rng.choice(["K1 Kimberlite", "K2 Kimberlite", "Country Rock", "Basalt"], p=[0.36, 0.28, 0.22, 0.14])

                block_id = f"{commodity[:3].upper()}_B{bench:02d}_X{x:02d}_Y{y:02d}"
                rows.append({
                    "block_id": block_id,
                    "commodity": commodity,
                    "x": x,
                    "y": y,
                    "z": -bench_depth,
                    "bench": bench,
                    "phase": phase,
                    "tonnes": round(tonnes, 2),
                    "ore_tonnes": round(ore_tonnes, 2),
                    "grade": round(grade, 5),
                    "grade_unit": grade_label(commodity),
                    "density_t_m3": round(density, 3),
                    "recovery": round(recovery, 4),
                    "material": material,
                    "geo_domain": geo_domain,
                    "hardness_index": round(hardness, 2),
                    "mining_cost_usd_t": round(max(0.5, mining_cost), 3),
                    "processing_cost_usd_t": round(max(0.0, processing_cost), 3),
                    "selling_cost_usd_unit": round(selling_cost, 3),
                    "commodity_price_usd_unit": round(price, 3),
                    "stockpile_eligible": bool(ore_factor),
                    "predecessor_ids": "",
                })

    df = pd.DataFrame(rows)
    df = add_precedence(df)
    return df


def add_precedence(df):
    """Create simple 45-degree style slope precedence from block coordinates and benches."""
    df = df.copy()
    id_lookup = {(int(r.bench), int(r.x), int(r.y)): r.block_id for r in df.itertuples()}
    preds = []
    for r in df.itertuples():
        if int(r.bench) == 0:
            preds.append("")
            continue
        above = int(r.bench) - 1
        p = []
        for dx in [-1, 0, 1]:
            for dy in [-1, 0, 1]:
                bid = id_lookup.get((above, int(r.x) + dx, int(r.y) + dy))
                if bid is not None:
                    p.append(bid)
        preds.append(",".join(sorted(set(p))))
    df["predecessor_ids"] = preds
    return df


def write_sample_data():
    if not COPPER_SAMPLE.exists():
        generate_block_model("Copper", seed=31).to_csv(COPPER_SAMPLE, index=False)
    if not DIAMOND_SAMPLE.exists():
        generate_block_model("Diamond", seed=77).to_csv(DIAMOND_SAMPLE, index=False)


write_sample_data()

# -----------------------------
# Data preparation + economics
# -----------------------------
COLUMN_SYNONYMS = {
    "block_id": ["block", "blockid", "id", "name"],
    "commodity": ["mine_type", "product", "ore_type"],
    "x": ["easting", "col", "i", "x_coord"],
    "y": ["northing", "row", "j", "y_coord"],
    "z": ["elevation", "rl", "z_coord"],
    "bench": ["bench_id", "level"],
    "phase": ["pushback", "stage", "pit_phase"],
    "tonnes": ["tonnage", "mass", "total_tonnes", "rock_tonnes"],
    "ore_tonnes": ["ore", "oretons", "ore_tons", "ore_tonnes"],
    "grade": ["cu", "cu_pct", "cu_percent", "grade_pct", "cpht", "carats_per_hundred_tonnes", "diamond_grade"],
    "grade_unit": ["unit", "grade_units"],
    "density_t_m3": ["density", "sg"],
    "recovery": ["met_recovery", "plant_recovery", "rec"],
    "material": ["material_type", "rock_type", "ore_waste"],
    "geo_domain": ["domain", "geology", "lithology"],
    "hardness_index": ["hardness", "bwi", "ucs_proxy"],
    "mining_cost_usd_t": ["mining_cost", "mine_cost", "cost_mining"],
    "processing_cost_usd_t": ["processing_cost", "plant_cost", "process_cost"],
    "selling_cost_usd_unit": ["selling_cost", "refining_cost", "royalty_cost"],
    "commodity_price_usd_unit": ["price", "metal_price", "diamond_price", "value_per_carat", "copper_price"],
    "stockpile_eligible": ["stockpile", "stockpile_flag", "can_stockpile"],
    "predecessor_ids": ["predecessors", "precedence", "precedence_ids"],
}

REQUIRED_COLS = ["block_id", "x", "y", "z", "bench", "tonnes", "grade"]


def infer_column_mapping(df):
    mapping = {}
    lower_cols = {c.lower().replace(" ", "_"): c for c in df.columns}
    for target, aliases in COLUMN_SYNONYMS.items():
        candidates = [target] + aliases
        for candidate in candidates:
            key = candidate.lower().replace(" ", "_")
            if key in lower_cols:
                mapping[target] = lower_cols[key]
                break
    return mapping


def standardize_block_model(raw, commodity):
    raw = raw.copy()
    mapping = infer_column_mapping(raw)
    out = pd.DataFrame()
    for target in set(list(mapping.keys()) + REQUIRED_COLS):
        if target in mapping:
            out[target] = raw[mapping[target]]

    missing = [c for c in REQUIRED_COLS if c not in out.columns]
    if missing:
        raise ValueError(f"Missing required columns after automatic mapping: {missing}. Please rename your CSV columns or use the sample template.")

    # Fill optional columns with sensible defaults
    out["block_id"] = out["block_id"].astype(str)
    out["commodity"] = commodity
    for c in ["x", "y", "z", "bench", "tonnes", "grade"]:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    out = out.dropna(subset=["x", "y", "bench", "tonnes", "grade"]).copy()
    out["bench"] = out["bench"].astype(int)
    out["x"] = out["x"].astype(int)
    out["y"] = out["y"].astype(int)

    if "ore_tonnes" not in out.columns:
        cutoff = 0.28 if commodity == "Copper" else 28.0
        out["ore_tonnes"] = np.where(out["grade"] >= cutoff, out["tonnes"], 0.0)
    else:
        out["ore_tonnes"] = pd.to_numeric(out["ore_tonnes"], errors="coerce").fillna(0.0)

    defaults = {
        "grade_unit": grade_label(commodity),
        "density_t_m3": 2.7 if commodity == "Copper" else 2.55,
        "recovery": 0.88 if commodity == "Copper" else 0.82,
        "material": "Ore",
        "geo_domain": "Uploaded",
        "hardness_index": 55.0,
        "mining_cost_usd_t": 3.5 if commodity == "Copper" else 4.8,
        "processing_cost_usd_t": 11.0 if commodity == "Copper" else 16.0,
        "selling_cost_usd_unit": 380.0 if commodity == "Copper" else 5.0,
        "commodity_price_usd_unit": 9000.0 if commodity == "Copper" else 120.0,
        "stockpile_eligible": True,
        "phase": 1,
        "predecessor_ids": "",
    }
    for col, default in defaults.items():
        if col not in out.columns:
            out[col] = default
    if "predecessor_ids" not in out.columns or out["predecessor_ids"].fillna("").eq("").all():
        out = add_precedence(out)
    if out["stockpile_eligible"].dtype == bool:
        out["stockpile_eligible"] = out["stockpile_eligible"].fillna(False)
    else:
        out["stockpile_eligible"] = out["stockpile_eligible"].astype(str).str.lower().isin(["true", "1", "yes", "y", "ore"])
    return out


def parse_pred_list(text):
    if pd.isna(text) or str(text).strip() == "":
        return []
    return [p.strip() for p in str(text).split(",") if p.strip()]


def compute_economics(df, settings):
    df = df.copy()
    commodity = settings["commodity"]

    # Override price and costs from scenario settings if the user chooses
    if settings.get("override_economics", True):
        df["commodity_price_usd_unit"] = settings["commodity_price"]
        df["mining_cost_usd_t"] = settings["mining_cost"]
        df["processing_cost_usd_t"] = np.where(df["ore_tonnes"] > 0, settings["processing_cost"], 0.0)
        df["selling_cost_usd_unit"] = settings["selling_cost"]
        df["recovery"] = settings["recovery"]

    if commodity == "Copper":
        df["contained_units"] = df["ore_tonnes"] * (df["grade"] / 100.0) * df["recovery"]
    else:
        df["contained_units"] = df["ore_tonnes"] * (df["grade"] / 100.0) * df["recovery"]

    df["gross_revenue_usd"] = df["contained_units"] * df["commodity_price_usd_unit"]
    df["mining_cost_total_usd"] = df["tonnes"] * df["mining_cost_usd_t"]
    df["processing_cost_total_usd"] = df["ore_tonnes"] * df["processing_cost_usd_t"]
    df["selling_cost_total_usd"] = df["contained_units"] * df["selling_cost_usd_unit"]
    df["undiscounted_block_cashflow_usd"] = (
        df["gross_revenue_usd"] - df["mining_cost_total_usd"] - df["processing_cost_total_usd"] - df["selling_cost_total_usd"]
    )
    df["value_per_tonne_usd"] = df["undiscounted_block_cashflow_usd"] / df["tonnes"].replace(0, np.nan)
    df["ore_flag"] = df["ore_tonnes"] > 0
    df["pred_list"] = df["predecessor_ids"].apply(parse_pred_list)

    # successor count approximates how valuable it is to mine a block to unlock deeper blocks
    successor_count = {bid: 0 for bid in df["block_id"]}
    for preds in df["pred_list"]:
        for p in preds:
            if p in successor_count:
                successor_count[p] += 1
    df["successor_count"] = df["block_id"].map(successor_count).fillna(0).astype(int)
    return df


# -----------------------------
# Scheduling engine
# -----------------------------
ACTIONS = {
    "Value First": {"value": 1.00, "grade": 0.25, "unlock": 0.05, "blend": 0.10, "stockpile_bias": -0.10},
    "Balanced": {"value": 0.65, "grade": 0.35, "unlock": 0.22, "blend": 0.25, "stockpile_bias": 0.00},
    "Blend Control": {"value": 0.45, "grade": 0.55, "unlock": 0.10, "blend": 0.65, "stockpile_bias": 0.05},
    "Stockpile Builder": {"value": 0.52, "grade": 0.25, "unlock": 0.15, "blend": 0.25, "stockpile_bias": 0.45},
    "Pushback Unlock": {"value": 0.35, "grade": 0.15, "unlock": 0.75, "blend": 0.15, "stockpile_bias": -0.05},
}


def availability_mask(df, mined_set, unmined_set):
    ids = []
    for r in df[df["block_id"].isin(unmined_set)].itertuples():
        if all(p in mined_set for p in r.pred_list):
            ids.append(r.block_id)
    return ids


def score_available(avail_df, settings, action_name, period):
    w = ACTIONS.get(action_name, ACTIONS["Balanced"])
    df = avail_df.copy()
    # Normalize robustly
    def norm(s):
        s = s.astype(float)
        rng = s.max() - s.min()
        if not np.isfinite(rng) or rng < 1e-9:
            return pd.Series(np.zeros(len(s)), index=s.index)
        return (s - s.min()) / rng

    value_n = norm(df["value_per_tonne_usd"].fillna(-999))
    grade_n = norm(df["grade"].fillna(0))
    unlock_n = norm(df["successor_count"].fillna(0))
    target_grade = settings["target_grade"]
    blend_distance = abs(df["grade"] - target_grade)
    blend_n = 1 - norm(blend_distance)

    # Discount late negative-value waste stripping less aggressively if it unlocks ore.
    period_penalty = 0.015 * period
    df["schedule_score"] = (
        w["value"] * value_n + w["grade"] * grade_n + w["unlock"] * unlock_n + w["blend"] * blend_n
        - period_penalty * (df["value_per_tonne_usd"] < 0).astype(float)
    )
    return df.sort_values("schedule_score", ascending=False)


def stockpile_grade(stockpile):
    tonnes = sum(item["ore_tonnes_remaining"] for item in stockpile)
    if tonnes <= 0:
        return 0.0
    return sum(item["grade"] * item["ore_tonnes_remaining"] for item in stockpile) / tonnes


def run_one_period(df, state, settings, period, action_name, collect_entries=True):
    discount = 1.0 / ((1.0 + settings["discount_rate"]) ** (period + 1))
    mine_remaining = settings["mine_capacity"]
    plant_remaining = settings["plant_capacity"]
    cashflow = 0.0
    mined_tonnes = 0.0
    processed_ore = 0.0
    contained_units = 0.0
    mined_blocks = 0
    direct_processed_blocks = 0
    stockpiled_blocks = 0
    dumped_blocks = 0
    period_entries = []

    available_ids = availability_mask(df, state["mined_set"], state["unmined_set"])
    if available_ids:
        avail_df = df[df["block_id"].isin(available_ids)]
        ranked = score_available(avail_df, settings, action_name, period)
    else:
        ranked = pd.DataFrame(columns=df.columns)

    # Mine available blocks until mining capacity is reached.
    for r in ranked.itertuples():
        if r.block_id not in state["unmined_set"]:
            continue
        if mine_remaining <= 0:
            break
        if r.tonnes > mine_remaining * 1.12 and mined_blocks > 0:
            continue

        tonnes_to_mine = min(float(r.tonnes), mine_remaining)
        # This prototype schedules whole blocks; if capacity is slightly short, allow the last block.
        if tonnes_to_mine < 0.65 * float(r.tonnes):
            continue

        mine_remaining -= float(r.tonnes)
        mined_tonnes += float(r.tonnes)
        mined_blocks += 1
        state["mined_set"].add(r.block_id)
        state["unmined_set"].remove(r.block_id)

        mining_cost = float(r.tonnes) * float(r.mining_cost_usd_t)
        period_cash = -mining_cost
        destination = "Waste Dump"
        revenue = 0.0
        proc_cost = 0.0
        sell_cost = 0.0
        proc_ore = 0.0
        cont_units = 0.0

        is_ore = bool(r.ore_flag) and float(r.ore_tonnes) > 0
        stockpile_capacity_remaining = max(0.0, settings["max_stockpile"] - sum(item["ore_tonnes_remaining"] for item in state["stockpile"]))

        if is_ore:
            high_grade = float(r.grade) >= settings["cutoff_grade"]
            stockpile_preferred = (
                settings["allow_stockpile"]
                and action_name == "Stockpile Builder"
                and float(r.grade) < settings["target_grade"] * 1.18
                and stockpile_capacity_remaining >= float(r.ore_tonnes)
            )

            # Direct plant feed when capacity exists, except when stockpile builder intentionally stores medium ore.
            if plant_remaining >= float(r.ore_tonnes) and high_grade and not stockpile_preferred:
                destination = "Plant"
                proc_ore = float(r.ore_tonnes)
                cont_units = float(r.contained_units)
                revenue = float(r.gross_revenue_usd)
                proc_cost = float(r.ore_tonnes) * float(r.processing_cost_usd_t)
                sell_cost = float(r.contained_units) * float(r.selling_cost_usd_unit)
                period_cash += revenue - proc_cost - sell_cost
                plant_remaining -= proc_ore
                processed_ore += proc_ore
                contained_units += cont_units
                direct_processed_blocks += 1
            elif settings["allow_stockpile"] and stockpile_capacity_remaining >= float(r.ore_tonnes) and high_grade:
                destination = "Stockpile"
                state["stockpile"].append({
                    "block_id": r.block_id,
                    "commodity": r.commodity,
                    "ore_tonnes_remaining": float(r.ore_tonnes),
                    "grade": float(r.grade),
                    "contained_units_remaining": float(r.contained_units),
                    "gross_revenue_remaining": float(r.gross_revenue_usd),
                    "processing_cost_usd_t": float(r.processing_cost_usd_t),
                    "selling_cost_usd_unit": float(r.selling_cost_usd_unit),
                    "source_period": period + 1,
                    "mining_cost_already_paid": True,
                })
                stockpiled_blocks += 1
            else:
                dumped_blocks += 1
        else:
            dumped_blocks += 1

        cashflow += period_cash
        if collect_entries:
            period_entries.append({
                "period": period + 1,
                "policy_action": action_name,
                "source": "Mine",
                "block_id": r.block_id,
                "destination": destination,
                "bench": int(r.bench),
                "phase": int(r.phase),
                "x": int(r.x),
                "y": int(r.y),
                "z": float(r.z),
                "material": str(r.material),
                "geo_domain": str(r.geo_domain),
                "tonnes_mined": float(r.tonnes),
                "ore_tonnes_processed": proc_ore,
                "grade": float(r.grade),
                "contained_units_processed": cont_units,
                "revenue_usd": revenue,
                "mining_cost_usd": mining_cost,
                "processing_cost_usd": proc_cost,
                "selling_cost_usd": sell_cost,
                "rehandle_cost_usd": 0.0,
                "cashflow_usd": period_cash,
                "discounted_cashflow_usd": period_cash * discount,
            })

    # Reclaim from stockpile to fill unused plant capacity.
    if settings["allow_stockpile"] and plant_remaining > 0 and state["stockpile"]:
        if action_name == "Blend Control":
            state["stockpile"].sort(key=lambda item: abs(item["grade"] - settings["target_grade"]))
        else:
            state["stockpile"].sort(key=lambda item: item["grade"], reverse=True)

        new_stockpile = []
        for item in state["stockpile"]:
            remaining = item["ore_tonnes_remaining"]
            if plant_remaining <= 0:
                new_stockpile.append(item)
                continue
            take = min(remaining, plant_remaining)
            if take <= 0:
                new_stockpile.append(item)
                continue

            frac = take / remaining if remaining > 0 else 0
            revenue = item["gross_revenue_remaining"] * frac
            units = item["contained_units_remaining"] * frac
            proc_cost = take * item["processing_cost_usd_t"]
            sell_cost = units * item["selling_cost_usd_unit"]
            rehandle_cost = take * settings["stockpile_rehandle_cost"]
            period_cash = revenue - proc_cost - sell_cost - rehandle_cost
            cashflow += period_cash
            processed_ore += take
            contained_units += units
            plant_remaining -= take

            if collect_entries:
                period_entries.append({
                    "period": period + 1,
                    "policy_action": action_name,
                    "source": "Stockpile",
                    "block_id": item["block_id"],
                    "destination": "Plant from Stockpile",
                    "bench": np.nan,
                    "phase": np.nan,
                    "x": np.nan,
                    "y": np.nan,
                    "z": np.nan,
                    "material": "Stockpiled Ore",
                    "geo_domain": "Stockpile reclaim",
                    "tonnes_mined": 0.0,
                    "ore_tonnes_processed": take,
                    "grade": item["grade"],
                    "contained_units_processed": units,
                    "revenue_usd": revenue,
                    "mining_cost_usd": 0.0,
                    "processing_cost_usd": proc_cost,
                    "selling_cost_usd": sell_cost,
                    "rehandle_cost_usd": rehandle_cost,
                    "cashflow_usd": period_cash,
                    "discounted_cashflow_usd": period_cash * discount,
                })

            leftover = remaining - take
            if leftover > 1e-6:
                item = dict(item)
                item["ore_tonnes_remaining"] = leftover
                item["contained_units_remaining"] *= (1 - frac)
                item["gross_revenue_remaining"] *= (1 - frac)
                new_stockpile.append(item)
        state["stockpile"] = new_stockpile

    # Constraint diagnostics for the period.
    avg_grade = 0.0
    if period_entries:
        proc = [e for e in period_entries if e["ore_tonnes_processed"] > 0]
        denom = sum(e["ore_tonnes_processed"] for e in proc)
        if denom > 0:
            avg_grade = sum(e["grade"] * e["ore_tonnes_processed"] for e in proc) / denom

    grade_penalty = 0.0
    if processed_ore > 0:
        if avg_grade < settings["min_feed_grade"]:
            grade_penalty += (settings["min_feed_grade"] - avg_grade) * 10.0
        if avg_grade > settings["max_feed_grade"]:
            grade_penalty += (avg_grade - settings["max_feed_grade"]) * 5.0

    plant_util = processed_ore / settings["plant_capacity"] if settings["plant_capacity"] > 0 else 0
    utilisation_penalty = max(0.0, settings["min_plant_utilisation"] - plant_util) * 3.0
    reward = cashflow / 1_000_000.0 - grade_penalty - utilisation_penalty

    summary = {
        "period": period + 1,
        "policy_action": action_name,
        "mined_tonnes": mined_tonnes,
        "ore_processed_tonnes": processed_ore,
        "contained_units": contained_units,
        "avg_feed_grade": avg_grade,
        "plant_utilisation": plant_util,
        "stockpile_tonnes_end": sum(item["ore_tonnes_remaining"] for item in state["stockpile"]),
        "stockpile_grade_end": stockpile_grade(state["stockpile"]),
        "cashflow_usd": cashflow,
        "discounted_cashflow_usd": cashflow * discount,
        "mined_blocks": mined_blocks,
        "direct_processed_blocks": direct_processed_blocks,
        "stockpiled_blocks": stockpiled_blocks,
        "dumped_blocks": dumped_blocks,
        "reward": reward,
    }

    if collect_entries:
        state["entries"].extend(period_entries)
        state["period_summaries"].append(summary)
    return state, summary


def initial_state(df):
    return {
        "mined_set": set(),
        "unmined_set": set(df["block_id"].astype(str)),
        "stockpile": [],
        "entries": [],
        "period_summaries": [],
    }


def run_schedule(df, settings, policy_actions):
    state = initial_state(df)
    periods = int(settings["periods"])
    for p in range(periods):
        action = policy_actions[p] if p < len(policy_actions) else policy_actions[-1]
        state, _ = run_one_period(df, state, settings, p, action, collect_entries=True)
    entries = pd.DataFrame(state["entries"])
    period_summary = pd.DataFrame(state["period_summaries"])
    if entries.empty:
        entries = pd.DataFrame(columns=["period", "policy_action", "source", "block_id", "destination", "cashflow_usd", "discounted_cashflow_usd"])
    return entries, period_summary, state


def normal_policy(settings):
    if settings["allow_stockpile"]:
        base = ["Value First", "Balanced", "Blend Control"]
    else:
        base = ["Value First", "Balanced"]
    return [base[i % len(base)] for i in range(settings["periods"])]


def train_q_learning_policy(df, settings, episodes=90, alpha=0.25, gamma=0.88, epsilon=0.30, seed=123):
    rng = np.random.default_rng(seed)
    action_names = list(ACTIONS.keys())
    periods = int(settings["periods"])
    q = np.zeros((periods, len(action_names)))

    for ep in range(int(episodes)):
        state = initial_state(df)
        eps = max(0.04, epsilon * (1 - ep / max(1, episodes)))
        for p in range(periods):
            if rng.random() < eps:
                a_idx = int(rng.integers(0, len(action_names)))
            else:
                a_idx = int(np.argmax(q[p]))
            action = action_names[a_idx]
            state, summary = run_one_period(df, state, settings, p, action, collect_entries=False)
            next_best = 0.0 if p == periods - 1 else np.max(q[p + 1])
            target = summary["reward"] + gamma * next_best
            q[p, a_idx] = (1 - alpha) * q[p, a_idx] + alpha * target
    policy = [action_names[int(np.argmax(q[p]))] for p in range(periods)]
    q_df = pd.DataFrame(q, columns=action_names)
    q_df.insert(0, "period", np.arange(1, periods + 1))
    return policy, q_df


def summarize_schedule(entries, period_summary, state, settings):
    if period_summary.empty:
        return {
            "npv": 0, "cashflow": 0, "mined": 0, "processed": 0, "avg_grade": 0,
            "stockpile_end": 0, "blocks_mined": 0, "constraint_alerts": 0
        }
    processed = entries[entries.get("ore_tonnes_processed", 0) > 0] if not entries.empty else pd.DataFrame()
    avg_grade = 0.0
    if not processed.empty and processed["ore_tonnes_processed"].sum() > 0:
        avg_grade = (processed["grade"] * processed["ore_tonnes_processed"]).sum() / processed["ore_tonnes_processed"].sum()
    alerts = 0
    if not period_summary.empty:
        alerts += int((period_summary["plant_utilisation"] < settings["min_plant_utilisation"]).sum())
        alerts += int(((period_summary["avg_feed_grade"] < settings["min_feed_grade"]) & (period_summary["ore_processed_tonnes"] > 0)).sum())
        alerts += int((period_summary["avg_feed_grade"] > settings["max_feed_grade"]).sum())
    return {
        "npv": float(period_summary["discounted_cashflow_usd"].sum()),
        "cashflow": float(period_summary["cashflow_usd"].sum()),
        "mined": float(period_summary["mined_tonnes"].sum()),
        "processed": float(period_summary["ore_processed_tonnes"].sum()),
        "avg_grade": float(avg_grade),
        "stockpile_end": float(period_summary["stockpile_tonnes_end"].iloc[-1]) if not period_summary.empty else 0.0,
        "blocks_mined": int(period_summary["mined_blocks"].sum()) if not period_summary.empty else 0,
        "constraint_alerts": alerts,
    }


def make_download_zip_like_report(settings, normal_summary, rl_summary, normal_period, rl_period):
    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "app": APP_NAME,
        "scenario_settings": settings,
        "normal_method_summary": normal_summary,
        "reinforcement_learning_summary": rl_summary,
    }
    text = json.dumps(payload, indent=2)
    return text.encode("utf-8")


# -----------------------------
# Sidebar controls
# -----------------------------
def render_sidebar():
    if LOGO_PATH.exists():
        st.sidebar.image(str(LOGO_PATH), width=185)
    st.sidebar.markdown(f"### {APP_NAME}")
    st.sidebar.caption("by Navon Labs")
    page = st.sidebar.radio(
        "Navigation",
        ["Executive Overview", "Data Manager", "Optimisation Workspace", "Stockpile & Blending", "Analytics", "How to Use"],
    )
    st.sidebar.divider()
    commodity = st.sidebar.selectbox("Mine / commodity scenario", ["Copper", "Diamond"], index=0)
    plan_mode = st.sidebar.selectbox("Planning horizon", ["Short-term monthly", "Long-term yearly"], index=0)
    return page, commodity, plan_mode


def default_constraints(commodity, plan_mode):
    if plan_mode == "Short-term monthly":
        periods = 12
        mine_cap = 650_000 if commodity == "Copper" else 420_000
        plant_cap = 310_000 if commodity == "Copper" else 190_000
        discount_rate = 0.010
    else:
        periods = 7
        mine_cap = 7_500_000 if commodity == "Copper" else 4_800_000
        plant_cap = 3_700_000 if commodity == "Copper" else 2_300_000
        discount_rate = 0.095

    if commodity == "Copper":
        return {
            "commodity": commodity,
            "periods": periods,
            "mine_capacity": mine_cap,
            "plant_capacity": plant_cap,
            "discount_rate": discount_rate,
            "cutoff_grade": 0.28,
            "min_feed_grade": 0.30,
            "target_grade": 0.65,
            "max_feed_grade": 1.30,
            "max_stockpile": 850_000 if plan_mode == "Short-term monthly" else 2_500_000,
            "allow_stockpile": True,
            "stockpile_rehandle_cost": 0.85,
            "min_plant_utilisation": 0.72,
            "commodity_price": 9000.0,
            "mining_cost": 3.50,
            "processing_cost": 11.20,
            "selling_cost": 380.0,
            "recovery": 0.88,
            "override_economics": True,
            "rl_episodes": 95 if plan_mode == "Short-term monthly" else 75,
        }
    return {
        "commodity": commodity,
        "periods": periods,
        "mine_capacity": mine_cap,
        "plant_capacity": plant_cap,
        "discount_rate": discount_rate,
        "cutoff_grade": 28.0,
        "min_feed_grade": 30.0,
        "target_grade": 85.0,
        "max_feed_grade": 185.0,
        "max_stockpile": 520_000 if plan_mode == "Short-term monthly" else 1_900_000,
        "allow_stockpile": True,
        "stockpile_rehandle_cost": 1.25,
        "min_plant_utilisation": 0.70,
        "commodity_price": 120.0,
        "mining_cost": 4.80,
        "processing_cost": 16.40,
        "selling_cost": 5.0,
        "recovery": 0.82,
        "override_economics": True,
        "rl_episodes": 95 if plan_mode == "Short-term monthly" else 75,
    }


def render_constraints(defaults):
    with st.sidebar.expander("Optimisation constraints", expanded=True):
        settings = defaults.copy()
        settings["periods"] = st.number_input("Number of periods", min_value=2, max_value=36, value=int(defaults["periods"]), step=1)
        settings["mine_capacity"] = st.number_input("Mining capacity per period (t)", min_value=10_000, value=int(defaults["mine_capacity"]), step=10_000)
        settings["plant_capacity"] = st.number_input("Plant capacity per period (ore t)", min_value=5_000, value=int(defaults["plant_capacity"]), step=5_000)
        settings["discount_rate"] = st.number_input("Discount rate per period", min_value=0.0, max_value=0.5, value=float(defaults["discount_rate"]), step=0.005, format="%.3f")
        unit = grade_label(defaults["commodity"])
        c1, c2 = st.columns(2)
        with c1:
            settings["cutoff_grade"] = st.number_input(f"Cut-off grade ({unit})", value=float(defaults["cutoff_grade"]), step=0.01 if defaults["commodity"] == "Copper" else 1.0)
            settings["target_grade"] = st.number_input(f"Target feed grade ({unit})", value=float(defaults["target_grade"]), step=0.01 if defaults["commodity"] == "Copper" else 1.0)
        with c2:
            settings["min_feed_grade"] = st.number_input(f"Minimum feed grade ({unit})", value=float(defaults["min_feed_grade"]), step=0.01 if defaults["commodity"] == "Copper" else 1.0)
            settings["max_feed_grade"] = st.number_input(f"Maximum feed grade ({unit})", value=float(defaults["max_feed_grade"]), step=0.01 if defaults["commodity"] == "Copper" else 1.0)
        settings["min_plant_utilisation"] = st.slider("Minimum plant utilisation target", 0.0, 1.0, float(defaults["min_plant_utilisation"]), 0.02)
        settings["allow_stockpile"] = st.checkbox("Enable stockpile option", value=bool(defaults["allow_stockpile"]))
        settings["max_stockpile"] = st.number_input("Maximum stockpile capacity (ore t)", min_value=0, value=int(defaults["max_stockpile"]), step=10_000)
        settings["stockpile_rehandle_cost"] = st.number_input("Stockpile rehandle cost (USD/t)", min_value=0.0, value=float(defaults["stockpile_rehandle_cost"]), step=0.05)
    with st.sidebar.expander("Economic assumptions", expanded=False):
        settings["override_economics"] = st.checkbox("Use sidebar economics for all blocks", value=True)
        settings["commodity_price"] = st.number_input(f"Commodity price (USD/{unit_label(defaults['commodity'])})", min_value=0.0, value=float(defaults["commodity_price"]), step=50.0 if defaults["commodity"] == "Copper" else 1.0)
        settings["mining_cost"] = st.number_input("Mining cost (USD/t mined)", min_value=0.0, value=float(defaults["mining_cost"]), step=0.1)
        settings["processing_cost"] = st.number_input("Processing cost (USD/t ore)", min_value=0.0, value=float(defaults["processing_cost"]), step=0.1)
        settings["selling_cost"] = st.number_input(f"Selling/refining cost (USD/{unit_label(defaults['commodity'])})", min_value=0.0, value=float(defaults["selling_cost"]), step=1.0)
        settings["recovery"] = st.slider("Plant recovery", 0.4, 0.98, float(defaults["recovery"]), 0.01)
    with st.sidebar.expander("Reinforcement learning", expanded=False):
        settings["rl_episodes"] = st.slider("Q-learning training episodes", 10, 250, int(defaults["rl_episodes"]), 5)
    return settings


# -----------------------------
# Session data
# -----------------------------
def load_default_data(commodity):
    path = COPPER_SAMPLE if commodity == "Copper" else DIAMOND_SAMPLE
    return pd.read_csv(path)


def get_active_data(commodity):
    key = f"active_data_{commodity}"
    if key not in st.session_state:
        st.session_state[key] = load_default_data(commodity)
    return st.session_state[key]


def set_active_data(commodity, df):
    st.session_state[f"active_data_{commodity}"] = df.copy()


# -----------------------------
# UI components
# -----------------------------
def render_hero(df, settings, plan_mode):
    ore = df[df["ore_tonnes"] > 0]
    avg_grade = (ore["grade"] * ore["ore_tonnes"]).sum() / ore["ore_tonnes"].sum() if not ore.empty and ore["ore_tonnes"].sum() > 0 else 0
    total_value = df["undiscounted_block_cashflow_usd"].sum() if "undiscounted_block_cashflow_usd" in df.columns else 0
    st.markdown(
        f"""
        <div class="mine-hero">
          <div style="display:flex; align-items:center; justify-content:space-between; gap:1rem; flex-wrap:wrap;">
            <div>
              <h1 style="margin:0; font-size:2.05rem;">{APP_NAME}</h1>
              <p class="hero-muted" style="margin:0.45rem 0 0 0; max-width:950px;">{APP_TAGLINE}</p>
              <div>
                <span class="tag">{settings['commodity']} scenario</span>
                <span class="tag">{plan_mode}</span>
                <span class="tag">Greedy scheduling + Q-learning RL</span>
                <span class="tag">Stockpile & blending enabled</span>
              </div>
            </div>
          </div>
          <div style="display:grid; grid-template-columns: repeat(4, minmax(150px, 1fr)); gap:0.75rem; margin-top:1rem;">
            <div class="mini-stat"><div class="label">Blocks</div><div class="value">{len(df):,}</div><div class="detail">with slope precedence</div></div>
            <div class="mini-stat"><div class="label">Total tonnes</div><div class="value">{fmt_tonnes(df['tonnes'].sum())}</div><div class="detail">mineable material</div></div>
            <div class="mini-stat"><div class="label">Avg ore grade</div><div class="value">{avg_grade:,.2f}</div><div class="detail">{grade_label(settings['commodity'])}</div></div>
            <div class="mini-stat"><div class="label">Undiscounted value</div><div class="value">{fmt_money(total_value)}</div><div class="detail">before schedule timing</div></div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def run_optimisations(df_raw, settings):
    df = standardize_block_model(df_raw, settings["commodity"])
    df = compute_economics(df, settings)
    normal_actions = normal_policy(settings)
    normal_entries, normal_period, normal_state = run_schedule(df, settings, normal_actions)
    rl_actions, q_table = train_q_learning_policy(df, settings, episodes=settings["rl_episodes"])
    rl_entries, rl_period, rl_state = run_schedule(df, settings, rl_actions)
    normal_sum = summarize_schedule(normal_entries, normal_period, normal_state, settings)
    rl_sum = summarize_schedule(rl_entries, rl_period, rl_state, settings)
    return {
        "df": df,
        "normal_actions": normal_actions,
        "normal_entries": normal_entries,
        "normal_period": normal_period,
        "normal_state": normal_state,
        "normal_summary": normal_sum,
        "rl_actions": rl_actions,
        "q_table": q_table,
        "rl_entries": rl_entries,
        "rl_period": rl_period,
        "rl_state": rl_state,
        "rl_summary": rl_sum,
    }


@st.cache_data(show_spinner=False)
def cached_run(df_json, settings_json):
    df_raw = pd.read_json(io.StringIO(df_json), orient="split")
    settings = json.loads(settings_json)
    return run_optimisations(df_raw, settings)


def get_results(df_raw, settings):
    df_json = df_raw.to_json(orient="split")
    settings_json = json.dumps(settings, sort_keys=True)
    return cached_run(df_json, settings_json)


# -----------------------------
# Pages
# -----------------------------
def page_overview(df_raw, settings, plan_mode):
    df = compute_economics(standardize_block_model(df_raw, settings["commodity"]), settings)
    render_hero(df, settings, plan_mode)
    st.write("")
    c1, c2, c3 = st.columns([1.1, 1, 1])
    with c1:
        st.markdown("<div class='section-card'>", unsafe_allow_html=True)
        st.subheader("What this app does")
        st.write(
            "This prototype turns a block model into a period-by-period production schedule. "
            "It respects simplified precedence, mining capacity, processing capacity, feed-grade limits, "
            "stockpile capacity and rehandle costs, then compares a conventional economic scheduling heuristic "
            "against a lightweight reinforcement-learning policy."
        )
        st.markdown("</div>", unsafe_allow_html=True)
    with c2:
        st.markdown("<div class='section-card'>", unsafe_allow_html=True)
        st.subheader("Planning methods")
        st.write("**Normal method:** greedy NPV ranking with grade/blend and pushback-unlock logic.")
        st.write("**Machine learning:** tabular Q-learning chooses scheduling actions per period to maximise rewarded discounted cash flow.")
        st.markdown("</div>", unsafe_allow_html=True)
    with c3:
        st.markdown("<div class='warning-box'>", unsafe_allow_html=True)
        st.subheader("Important")
        st.write(
            "This is a decision-support demonstration, not a certified reserve statement or production plan. "
            "For operational deployment, validate with site geotechnical constraints, pit phases, haulage, fleet, blending chemistry, "
            "cut-off policy and approved mine planning procedures."
        )
        st.markdown("</div>", unsafe_allow_html=True)

    st.write("")
    st.subheader("Block model view")
    fig = px.scatter_3d(
        df,
        x="x",
        y="y",
        z="z",
        color="grade",
        size="tonnes",
        hover_data=["block_id", "bench", "phase", "material", "value_per_tonne_usd"],
        color_continuous_scale="Viridis",
        title=f"{settings['commodity']} synthetic block model coloured by grade ({grade_label(settings['commodity'])})",
    )
    fig.update_layout(height=620, margin=dict(l=0, r=0, b=0, t=40))
    st.plotly_chart(fig, use_container_width=True)


def page_data_manager(df_raw, settings):
    st.header("Data Manager")
    st.write("Upload your own block model CSV or use the built-in copper and diamond demonstration datasets.")

    col1, col2 = st.columns([1.2, 1])
    with col1:
        uploaded = st.file_uploader("Upload block model CSV", type=["csv"])
        if uploaded is not None:
            try:
                candidate = pd.read_csv(uploaded)
                standardized = standardize_block_model(candidate, settings["commodity"])
                set_active_data(settings["commodity"], standardized)
                st.success(f"Uploaded and mapped {len(standardized):,} blocks successfully.")
                df_raw = standardized
            except Exception as e:
                st.error(str(e))

        if st.button("Reset to sample dataset"):
            set_active_data(settings["commodity"], load_default_data(settings["commodity"]))
            st.success("Sample dataset restored.")
            st.rerun()

    with col2:
        st.markdown("<div class='section-card'>", unsafe_allow_html=True)
        st.subheader("Minimum CSV columns")
        st.code("block_id, x, y, z, bench, tonnes, grade", language="text")
        st.caption("Optional columns include ore_tonnes, recovery, mining_cost_usd_t, processing_cost_usd_t, commodity_price_usd_unit and predecessor_ids.")
        st.markdown("</div>", unsafe_allow_html=True)

    df = compute_economics(standardize_block_model(df_raw, settings["commodity"]), settings)
    st.subheader("Current dataset preview")
    st.dataframe(df.head(50), use_container_width=True)

    c1, c2, c3 = st.columns(3)
    c1.download_button("Download copper sample CSV", data=pd.read_csv(COPPER_SAMPLE).to_csv(index=False).encode(), file_name="copper_block_model.csv", mime="text/csv")
    c2.download_button("Download diamond sample CSV", data=pd.read_csv(DIAMOND_SAMPLE).to_csv(index=False).encode(), file_name="diamond_block_model.csv", mime="text/csv")
    c3.download_button("Download active dataset CSV", data=df.to_csv(index=False).encode(), file_name=f"active_{settings['commodity'].lower()}_block_model.csv", mime="text/csv")

    st.subheader("Column mapping detected")
    mapping = infer_column_mapping(df_raw)
    map_df = pd.DataFrame([{"standard_column": k, "detected_source_column": v} for k, v in mapping.items()])
    st.dataframe(map_df, use_container_width=True)


def page_optimisation(df_raw, settings, plan_mode):
    st.header("Optimisation Workspace")
    st.write("Run the production schedule and compare the normal economic heuristic with the reinforcement-learning policy.")
    with st.spinner("Running scheduling engines and reinforcement-learning episodes..."):
        results = get_results(df_raw, settings)

    df = results["df"]
    render_hero(df, settings, plan_mode)
    st.write("")

    nsum = results["normal_summary"]
    rsum = results["rl_summary"]
    delta = rsum["npv"] - nsum["npv"]
    best_name = "RL policy" if delta >= 0 else "Normal method"

    st.subheader("Optimisation result comparison")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Normal method NPV", fmt_money(nsum["npv"]))
    c2.metric("RL policy NPV", fmt_money(rsum["npv"]), delta=fmt_money(delta))
    c3.metric("Best schedule", best_name)
    c4.metric("RL improvement", f"{(delta / abs(nsum['npv']) * 100) if nsum['npv'] else 0:,.2f}%")

    comparison = pd.DataFrame([
        {"method": "Normal method", "NPV": nsum["npv"], "Cash flow": nsum["cashflow"], "Mined tonnes": nsum["mined"], "Ore processed": nsum["processed"], "Average grade": nsum["avg_grade"], "Ending stockpile": nsum["stockpile_end"], "Constraint alerts": nsum["constraint_alerts"]},
        {"method": "RL policy", "NPV": rsum["npv"], "Cash flow": rsum["cashflow"], "Mined tonnes": rsum["mined"], "Ore processed": rsum["processed"], "Average grade": rsum["avg_grade"], "Ending stockpile": rsum["stockpile_end"], "Constraint alerts": rsum["constraint_alerts"]},
    ])
    st.dataframe(comparison, use_container_width=True)

    st.subheader("Period-by-period cash flow and NPV")
    normal_period = results["normal_period"].copy()
    rl_period = results["rl_period"].copy()
    normal_period["method"] = "Normal method"
    rl_period["method"] = "RL policy"
    combined_period = pd.concat([normal_period, rl_period], ignore_index=True)
    if not combined_period.empty:
        combined_period["cumulative_npv"] = combined_period.groupby("method")["discounted_cashflow_usd"].cumsum()
        fig = px.line(combined_period, x="period", y="cumulative_npv", color="method", markers=True, title="Cumulative discounted cash flow / NPV")
        fig.update_layout(height=430, yaxis_title="Cumulative NPV (USD)")
        st.plotly_chart(fig, use_container_width=True)

        c1, c2 = st.columns(2)
        with c1:
            fig2 = px.bar(combined_period, x="period", y="mined_tonnes", color="method", barmode="group", title="Mining tonnes per period")
            fig2.update_layout(height=390, yaxis_title="Tonnes mined")
            st.plotly_chart(fig2, use_container_width=True)
        with c2:
            fig3 = px.bar(combined_period, x="period", y="ore_processed_tonnes", color="method", barmode="group", title="Plant feed per period")
            fig3.update_layout(height=390, yaxis_title="Ore tonnes processed")
            st.plotly_chart(fig3, use_container_width=True)

    st.subheader("RL policy learned per period")
    policy_df = pd.DataFrame({"period": range(1, settings["periods"] + 1), "normal_action": results["normal_actions"], "rl_action": results["rl_actions"]})
    st.dataframe(policy_df, use_container_width=True)

    with st.expander("Q-learning value table"):
        st.dataframe(results["q_table"], use_container_width=True)

    st.subheader("Scheduled block map")
    chosen = st.selectbox("Visualise schedule", ["RL policy", "Normal method"])
    entries = results["rl_entries"] if chosen == "RL policy" else results["normal_entries"]
    mine_entries = entries[entries["source"] == "Mine"].copy() if not entries.empty else pd.DataFrame()
    if not mine_entries.empty:
        fig4 = px.scatter_3d(
            mine_entries,
            x="x", y="y", z="z",
            color="period", symbol="destination", size="tonnes_mined",
            hover_data=["block_id", "bench", "grade", "destination", "cashflow_usd"],
            title=f"Scheduled extraction sequence – {chosen}",
        )
        fig4.update_layout(height=620, margin=dict(l=0, r=0, b=0, t=40))
        st.plotly_chart(fig4, use_container_width=True)

    c1, c2, c3 = st.columns(3)
    c1.download_button("Download normal schedule CSV", data=results["normal_entries"].to_csv(index=False).encode(), file_name="normal_method_schedule.csv", mime="text/csv")
    c2.download_button("Download RL schedule CSV", data=results["rl_entries"].to_csv(index=False).encode(), file_name="rl_schedule.csv", mime="text/csv")
    c3.download_button("Download scenario summary JSON", data=make_download_zip_like_report(settings, nsum, rsum, results["normal_period"], results["rl_period"]), file_name="mineplan_summary.json", mime="application/json")


def page_stockpile(df_raw, settings):
    st.header("Stockpile & Blending")
    st.write("Inspect how the schedule uses direct plant feed, stockpiling, rehandle and stockpile reclaim.")
    results = get_results(df_raw, settings)
    entries = results["rl_entries"].copy()
    period = results["rl_period"].copy()

    if entries.empty or period.empty:
        st.info("No scheduled material available under the current constraints.")
        return

    c1, c2, c3 = st.columns(3)
    c1.metric("Ending stockpile", fmt_tonnes(period["stockpile_tonnes_end"].iloc[-1]))
    c2.metric("Ending stockpile grade", f"{period['stockpile_grade_end'].iloc[-1]:,.2f} {grade_label(settings['commodity'])}")
    c3.metric("Total rehandle cost", fmt_money(entries["rehandle_cost_usd"].sum()))

    fig1 = px.area(period, x="period", y="stockpile_tonnes_end", title="Stockpile inventory over time")
    fig1.update_layout(height=390, yaxis_title="Ore tonnes in stockpile")
    st.plotly_chart(fig1, use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        dest = entries.groupby(["period", "destination"], as_index=False)["ore_tonnes_processed"].sum()
        fig2 = px.bar(dest, x="period", y="ore_tonnes_processed", color="destination", title="Processed ore by destination")
        fig2.update_layout(height=400, yaxis_title="Ore tonnes processed")
        st.plotly_chart(fig2, use_container_width=True)
    with c2:
        fig3 = px.line(period, x="period", y="avg_feed_grade", markers=True, title=f"Average plant feed grade ({grade_label(settings['commodity'])})")
        fig3.add_hline(y=settings["min_feed_grade"], line_dash="dash", annotation_text="Min grade")
        fig3.add_hline(y=settings["target_grade"], line_dash="dot", annotation_text="Target grade")
        fig3.add_hline(y=settings["max_feed_grade"], line_dash="dash", annotation_text="Max grade")
        fig3.update_layout(height=400)
        st.plotly_chart(fig3, use_container_width=True)

    st.subheader("Stockpile-related schedule rows")
    stock_rows = entries[entries["destination"].str.contains("Stockpile", case=False, na=False)]
    st.dataframe(stock_rows, use_container_width=True)


def page_analytics(df_raw, settings):
    st.header("Analytics")
    results = get_results(df_raw, settings)
    df = results["df"]

    st.subheader("Economic distribution")
    c1, c2 = st.columns(2)
    with c1:
        fig1 = px.histogram(df, x="value_per_tonne_usd", nbins=45, title="Block value distribution")
        fig1.update_layout(height=390, xaxis_title="USD/t")
        st.plotly_chart(fig1, use_container_width=True)
    with c2:
        fig2 = px.scatter(df, x="grade", y="value_per_tonne_usd", color="bench", size="tonnes", hover_data=["block_id", "material"], title="Grade vs value per tonne")
        fig2.update_layout(height=390, xaxis_title=f"Grade ({grade_label(settings['commodity'])})", yaxis_title="Value (USD/t)")
        st.plotly_chart(fig2, use_container_width=True)

    st.subheader("Phase and bench diagnostics")
    c1, c2 = st.columns(2)
    with c1:
        bench = df.groupby("bench", as_index=False).agg(tonnes=("tonnes", "sum"), ore_tonnes=("ore_tonnes", "sum"), avg_grade=("grade", "mean"), value=("undiscounted_block_cashflow_usd", "sum"))
        st.dataframe(bench, use_container_width=True)
    with c2:
        phase = df.groupby("phase", as_index=False).agg(tonnes=("tonnes", "sum"), ore_tonnes=("ore_tonnes", "sum"), avg_grade=("grade", "mean"), value=("undiscounted_block_cashflow_usd", "sum"))
        st.dataframe(phase, use_container_width=True)

    st.subheader("Optional ML surrogate: block value predictor")
    if SKLEARN_AVAILABLE:
        features = ["x", "y", "z", "bench", "tonnes", "grade", "recovery", "hardness_index", "successor_count"]
        model_df = df.dropna(subset=features + ["undiscounted_block_cashflow_usd"]).copy()
        if len(model_df) > 50:
            X = model_df[features]
            y = model_df["undiscounted_block_cashflow_usd"]
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)
            model = GradientBoostingRegressor(random_state=42)
            model.fit(X_train, y_train)
            pred = model.predict(X_test)
            r2 = r2_score(y_test, pred)
            mae = mean_absolute_error(y_test, pred)
            c1, c2 = st.columns(2)
            c1.metric("Surrogate R²", f"{r2:,.3f}")
            c2.metric("Surrogate MAE", fmt_money(mae))
            imp = pd.DataFrame({"feature": features, "importance": model.feature_importances_}).sort_values("importance", ascending=False)
            fig = px.bar(imp, x="importance", y="feature", orientation="h", title="Feature importance for block value surrogate")
            fig.update_layout(height=390, yaxis={"categoryorder": "total ascending"})
            st.plotly_chart(fig, use_container_width=True)
            st.caption("This surrogate is not the RL agent. It simply explains which block attributes most influence synthetic block value in the active dataset.")
        else:
            st.info("Upload or generate more blocks to train the value surrogate.")
    else:
        st.info("scikit-learn is not installed, so the optional value surrogate is disabled.")


def page_how_to_use(settings):
    st.header("How to Use")
    st.markdown(
        f"""
        ### 1. Upload or use sample data
        The app already includes a copper block model and a diamond block model. To use your own data, upload a CSV in **Data Manager**.

        ### 2. Set constraints
        Use the sidebar to set mining capacity, processing capacity, discount rate, cut-off grade, plant feed grade limits, stockpile capacity and economic assumptions.

        ### 3. Run optimisation
        Open **Optimisation Workspace**. The app compares:
        - **Normal method:** greedy economic scheduling with precedence, blending and stockpile logic.
        - **Reinforcement learning:** a tabular Q-learning agent that learns which scheduling action to apply in each period.

        ### 4. Export outputs
        Download the generated schedules as CSV and use them in reports, Excel, Power BI or further optimisation.

        ### Required block model fields
        `block_id, x, y, z, bench, tonnes, grade`

        ### Optional fields
        `ore_tonnes, recovery, material, geo_domain, phase, mining_cost_usd_t, processing_cost_usd_t, selling_cost_usd_unit, commodity_price_usd_unit, predecessor_ids`

        ### Diamond note
        For diamond scheduling, the app treats grade as **{grade_label('Diamond')}** and revenue as recoverable carats multiplied by value per carat. The same production scheduling logic applies, but feed constraints are based on diamond grade rather than copper grade.
        """
    )


# -----------------------------
# Main app
# -----------------------------
page, commodity, plan_mode = render_sidebar()
settings = render_constraints(default_constraints(commodity, plan_mode))
df_raw = get_active_data(commodity)

try:
    if page == "Executive Overview":
        page_overview(df_raw, settings, plan_mode)
    elif page == "Data Manager":
        page_data_manager(df_raw, settings)
    elif page == "Optimisation Workspace":
        page_optimisation(df_raw, settings, plan_mode)
    elif page == "Stockpile & Blending":
        page_stockpile(df_raw, settings)
    elif page == "Analytics":
        page_analytics(df_raw, settings)
    else:
        page_how_to_use(settings)
except Exception as exc:
    st.error("The app could not complete the requested operation.")
    st.exception(exc)
