# config.py
"""
Brewery PoC - Configuration and Physical Parameters
This file contains the physical, chemical, and operational parameters of the simulation.
"""

import numpy as np

# Randomness Seed for Reproducibility
SEED = 42

# Time Parameters
SIM_DURATION_DAYS = 7.0
SAMPLE_INTERVAL_MINUTES = 10.0
TOTAL_STEPS = int((SIM_DURATION_DAYS * 24 * 60) / SAMPLE_INTERVAL_MINUTES)

# Chemical Fermentation Parameters (Ideal Conditions)
ORIGINAL_GRAVITY = 1.050
FINAL_GRAVITY = 1.010
IDEAL_TEMP_C = 20.0
TEMP_TOLERANCE_C = 1.0  # Ideal fermentation temperature range [19.0, 21.0]
BASE_ATTENUATION_RATE = 0.0005  # Attenuation rate coefficient
BIOMASS_GROWTH_RATE = 0.001     # Biomass growth rate coefficient

# Tank Parameters
TANK_A_CONFIG = {
    "name": "Factory A (German Geteil)",
    "seed_offset": 0,
    "capacity_hl": 100.0,
    "thermal_mass": 100.0,       # Small thermal mass, temperature changes quickly
    "cooling_capacity": 0.15,    # Max temperature decrease rate per minute (°C/min)
    "ambient_heat_transfer": 0.002, # Ambient heat transfer coefficient
    "temp_unit": "C",
    "actuator_type": "analog",   # Proportional valve [%0 - %100]
    "tag_temp": "de.tank101.temp_pv",
    "tag_actuator": "de.tank101.cool_valve_out",
    "pid_kp": 8.0,
    "pid_ki": 0.05,
    "pid_kd": 2.0
}

TANK_B_CONFIG = {
    "name": "Factory B (US Retrofit)",
    "seed_offset": 10_000,
    "capacity_hl": 250.0,
    "thermal_mass": 280.0,       # Large thermal mass, slow response (high inertia)
    "cooling_capacity": 0.08,    # Weaker cooling power due to single jacket
    "ambient_heat_transfer": 0.001,
    "temp_unit": "F",
    "actuator_type": "solenoid", # On/Off Solenoid valve [0 or 1]
    "tag_temp": "us.tank_b.temp_f",
    "tag_actuator": "us.tank_b.solenoid_status",
    "hysteresis_band": 0.5       # Temperature tolerance for on/off (in Fahrenheit)
}

TANK_C_CONFIG = {
    "name": "Factory C (Nordic Compact)",
    "seed_offset": 20_000,
    "capacity_hl": 160.0,
    "thermal_mass": 175.0,
    "cooling_capacity": 0.11,
    "ambient_heat_transfer": 0.0015,
    "temp_unit": "C",
    "actuator_type": "analog",
    "tag_temp": "se.fermenter_7.product_temp",
    "tag_actuator": "se.fermenter_7.glycol_valve",
    "pid_kp": 6.5,
    "pid_ki": 0.035,
    "pid_kd": 1.2
}

# Fermentation runs for three different sites: different total volume, different equipment
# topology, different units, and actuators. The process contract makes these three sites
# comparable using volume-independent (intensive) features.
TOPOLOGY_SITE_CONFIGS = {
    "Topology_A": {
        "name": "Single 200 HL Fermenter",
        "topology": "single_vessel",
        "vessel_count": 1,
        "vessel_capacity_hl": 200.0,   # Total 200 HL
        "tank_template": "A",
        "shared_cooling": False,
    },
    "Topology_B": {
        "name": "Parallel 4 x 100 HL Fermenter",
        "topology": "parallel_vessels",
        "vessel_count": 4,
        "vessel_capacity_hl": 100.0,   # Total 400 HL
        "tank_template": "B",
        "shared_cooling": False,
    },
    "Topology_C": {
        "name": "2 x 150 HL + Shared Glycol Utility",
        "topology": "parallel_shared_utility",
        "vessel_count": 2,
        "vessel_capacity_hl": 150.0,   # Total 300 HL
        "tank_template": "C",
        "shared_cooling": True,
    },
}

# Total active volumes of the sites are intentionally different (200 / 400 / 300 HL).
# Raw asset tags carry absolute scale and unit, making them incomparable across sites;
# whereas process contract intensive features remain constant.
TOPOLOGY_SITE_VOLUMES_HL = {
    site_id: site["vessel_count"] * site["vessel_capacity_hl"]
    for site_id, site in TOPOLOGY_SITE_CONFIGS.items()
}

# Environmental Conditions
AMBIENT_TEMP_C = 25.0  # Factory indoor temperature (fermentation tank must be cooled)
GLYCOL_SUPPLY_TEMP_C = -2.0  # Cooling cannot bring product below this approach temperature

# Noise Coefficients (Measurement Errors)
TEMP_NOISE_STD_C = 0.1
GRAVITY_NOISE_STD = 0.0002

# Inter-Batch Natural Variation (reproducible Monte Carlo parameters)
INITIAL_TEMP_BATCH_STD_C = 0.25
ORIGINAL_GRAVITY_BATCH_STD = 0.0008
ATTENUATION_RATE_BATCH_STD_PCT = 0.06
AMBIENT_TEMP_BATCH_STD_C = 0.5
TEMP_SENSOR_BIAS_STD_C = 0.05
GRAVITY_SENSOR_BIAS_STD = 0.0001
NUM_BATCHES_PER_CLASS = 10

# Anomaly Scenario Configuration
ANOMALY_START_STEP = int(TOTAL_STEPS * 0.3)  # Around day 2 (most active phase of fermentation)

ANOMALIES = {
    "HEALTHY": {"type": "none"},
    "OVERHEATING": {
        "type": "cooling_failure",
        "description": "Cooling valve stuck closed, yeast overheated and died.",
        "signal": "temperature",
    },
    "COLD_CRASH": {
        "type": "cooling_stuck_open",
        "description": "Cooling valve stuck 100% open, temperature dropped, yeast went dormant.",
        "signal": "temperature",
    },
    "STUCK_FERMENTATION": {
        "type": "attenuation_stall",
        "description": "Yeast activity stopped; temperature under control but gravity does not drop.",
        "signal": "gravity",  # Only gravity features detect this; temperature appears normal
    },
    "SENSOR_DRIFT": {
        "type": "sensor_drift",
        "description": "Single temperature measurement point drifting; vessel average normal, spread degrades.",
        "signal": "intra_vessel_spread",  # Only intra-vessel spread detects this
    },
}

# Canonical anomaly order for classification (constant in raw vs process comparisons)
ANOMALY_CLASSES = list(ANOMALIES.keys())

# ---------------------------------------------------------------------------
# PRODUCT / RECIPE DIMENSION (SKU = not a key, but a mutable attribute)
# The same process (fermentation) can run with different product profiles. "Normal"
# behavior is product-conditioned; the contract carries the product as an attribute.
# ---------------------------------------------------------------------------
PRODUCTS = {
    "Pilsner": {
        "original_gravity": 1.048,
        "final_gravity": 1.010,
        "ideal_temp_c": 12.0,     # Cold lager fermentation
        "pitch_temp_c": 10.0,
        "attenuation_scale": 1.00,
    },
    "Ale": {
        "original_gravity": 1.056,
        "final_gravity": 1.014,
        "ideal_temp_c": 20.0,     # Warm ale fermentation
        "pitch_temp_c": 18.0,
        "attenuation_scale": 1.15,
    },
}
PRODUCT_IDS = list(PRODUCTS.keys())

# ---------------------------------------------------------------------------
# INTRA-VESSEL MULTI-ZONE GRANULARITY
# A real fermentation tank contains multiple temperature measurement points + cooling zones.
# Vessel-mean can mask a single zone failure; intra-vessel spread captures it.
# ---------------------------------------------------------------------------
TEMP_SENSOR_POINTS_PER_VESSEL = 3          # e.g., top / middle / bottom
ZONE_OFFSET_STD_C = 0.15                    # normal stratification noise
SENSOR_DRIFT_C_PER_HOUR = 0.9              # Drifting rate of single point in SENSOR_DRIFT fault

# ---------------------------------------------------------------------------
# SECOND EQUIPMENT TYPE — CONDITIONING (MATURATION) PHASE
# A process run is not limited to a single equipment type. After fermentation,
# the product matures in a different equipment type (Brite/conditioning tank).
# The signals measured in this tank are structurally DIFFERENT from the fermenter: temperature +
# tank pressure (carbonation) + diacetyl (VDK) quality variable. In the fermenter's raw
# schema (temperature/valve/gravity), these signals DO NOT EXIST. Therefore, the only
# analytical unit spanning the run end-to-end is ProcessRun; separate asset rows per
# equipment-type cannot be stacked into the same model space (incommensurable grain).
# ---------------------------------------------------------------------------
FERMENTER_ROLE = "Fermenter"
CONDITIONING_ROLE = "ConditioningTank"
EQUIPMENT_TYPES = [FERMENTER_ROLE, CONDITIONING_ROLE]

# The conditioning phase also runs with different equipment compositions, units, and pressure units
# (arbitrary composition applies to the second equipment type as well).
CONDITIONING_SITE_CONFIGS = {
    "Topology_A": {
        "vessel_count": 1,
        "vessel_capacity_hl": 200.0,   # 200 HL, same product volume as fermentation
        "temp_unit": "C",
        "pressure_unit": "bar",
    },
    "Topology_B": {
        "vessel_count": 2,
        "vessel_capacity_hl": 200.0,   # 2 x 200 HL = 400 HL
        "temp_unit": "F",
        "pressure_unit": "psi",
    },
    "Topology_C": {
        "vessel_count": 1,
        "vessel_capacity_hl": 300.0,   # 300 HL
        "temp_unit": "C",
        "pressure_unit": "bar",
    },
}

# Conditioning physics: cold maturation temperature, target carbonation pressure,
# and initial diacetyl (VDK) level are product-conditioned.
CONDITIONING_PRODUCT_PARAMS = {
    "Pilsner": {
        "cond_temp_c": 0.5,        # cold lager maturation
        "pressure_setpoint_bar": 1.3,
        "vdk_initial_ppb": 130.0,
        "vdk_target_ppb": 20.0,
    },
    "Ale": {
        "cond_temp_c": 4.0,        # warmer ale conditioning
        "pressure_setpoint_bar": 1.1,
        "vdk_initial_ppb": 110.0,
        "vdk_target_ppb": 25.0,
    },
}

CONDITIONING_START_TEMP_MARGIN_C = 2.0   # product starts slightly above the fermentation setpoint
COOLDOWN_RATE_C_PER_MIN = 0.02           # maturation cooling rate
PRESSURE_BUILD_RATE_PER_MIN = 0.0015     # bar/min carbonation build rate
VDK_REDUCTION_RATE_PER_MIN = 0.00039     # healthy diacetyl reduction rate (decreases to target throughout the run)
VDK_REST_TEMP_C = 12.0                   # temperature scale where diacetyl rest is effective
PRESSURE_NOISE_STD_BAR = 0.01
VDK_NOISE_STD_PPB = 1.2

CONDITIONING_ANOMALIES = {
    "HEALTHY": {"type": "none", "signal": None},
    "DIACETYL_STALL": {
        "type": "vdk_stall",
        "description": "Diacetyl rest skipped/cooled early; VDK remained stuck high.",
        "signal": "diacetyl",   # detects only VDK feature; this signal does NOT exist in fermenter schema
    },
    "PRESSURE_LOSS": {
        "type": "pressure_leak",
        "description": "Tank pressure leaking; carbonation cannot reach setpoint.",
        "signal": "pressure",   # detects only pressure feature; does NOT exist in fermenter schema
    },
}
CONDITIONING_CLASSES = list(CONDITIONING_ANOMALIES.keys())

# ---------------------------------------------------------------------------
# MODEL REGISTRY — same data layer, different algorithm (algorithm-agnosticism)
# ---------------------------------------------------------------------------
MODEL_REGISTRY = {
    "OneClassSVM": {"kernel": "rbf", "gamma": "scale", "nu": 0.01},
    "IsolationForest": {"n_estimators": 200, "contamination": 0.05},
}

# ---------------------------------------------------------------------------
# MULTI-SEED MONTE CARLO — distributional results (not a single number, mean ± std)
# ---------------------------------------------------------------------------
MONTE_CARLO_SEEDS = [42, 7, 13, 23, 71, 101]
MC_BATCHES_PER_CLASS = 8   # Reduced batch count to limit runtime in sweeps

# ---------------------------------------------------------------------------
# CURATED ENGINEERING ATTRIBUTES
# Raw asset registry only carries identity/topology; volume/unit/thermal parameters
# DO NOT exist in the asset model and are defined by curation in the contract layer.
# This distinction is represented by excluding the following fields from the "raw registry".
# ---------------------------------------------------------------------------
CURATED_ATTRIBUTE_FIELDS = [
    "capacity_hl",
    "temp_unit",
    "thermal_mass",
    "cooling_capacity",
    "actuator_type",
]
RAW_REGISTRY_FIELDS = [
    "equipment_id",
    "site_id",
    "topology",
    "equipment_role",
    "parent_utility_id",
]
