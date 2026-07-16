"""Represent one process run across different asset topologies."""

import copy
import json
import os

import numpy as np
import pandas as pd

import config
from simulator import simulate_batch, simulate_conditioning_batch


CLASSES = config.ANOMALY_CLASSES
SITE_ORDER = ["Topology_A", "Topology_B", "Topology_C"]
TRAIN_BATCHES_PER_CLASS = 7  # ilk 7 batch train (yalnız healthy kullanılır), 7-9 test
TEMPLATE_CONFIGS = {
    "A": config.TANK_A_CONFIG,
    "B": config.TANK_B_CONFIG,
    "C": config.TANK_C_CONFIG,
}


def product_config(product_id):
    return {**config.PRODUCTS[product_id], "_id": product_id}


def vessel_config(site_id, vessel_index):
    site = config.TOPOLOGY_SITE_CONFIGS[site_id]
    tank = copy.deepcopy(TEMPLATE_CONFIGS[site["tank_template"]])
    site_number = SITE_ORDER.index(site_id) + 1
    vessel_number = vessel_index + 1
    unit_suffix = "f" if tank["temp_unit"] == "F" else "c"
    tank.update(
        {
            "name": f"{site_id} Vessel {vessel_number}",
            "seed_offset": 30_000 + site_number * 10_000 + vessel_number * 1_000,
            "capacity_hl": site["vessel_capacity_hl"],
            "thermal_mass": site["vessel_capacity_hl"]
            * (TEMPLATE_CONFIGS[site["tank_template"]]["thermal_mass"]
               / TEMPLATE_CONFIGS[site["tank_template"]]["capacity_hl"]),
            "tag_temp": f"{site_id.lower()}.vessel_{vessel_number}.temp_{unit_suffix}",
            "tag_actuator": (
                f"{site_id.lower()}.vessel_{vessel_number}.valve_pct"
                if tank["actuator_type"] == "analog"
                else f"{site_id.lower()}.vessel_{vessel_number}.solenoid"
            ),
        }
    )
    return tank


def conditioning_product_config(product_id):
    return {
        **config.PRODUCTS[product_id],
        **config.CONDITIONING_PRODUCT_PARAMS[product_id],
        "_id": product_id,
    }


def conditioning_vessel_config(site_id, vessel_index):
    """Config for one conditioning (Brite) tank — a different equipment type."""
    site = config.CONDITIONING_SITE_CONFIGS[site_id]
    site_number = SITE_ORDER.index(site_id) + 1
    vessel_number = vessel_index + 1
    unit_suffix = "f" if site["temp_unit"] == "F" else "c"
    prefix = f"{site_id.lower()}.brite_{vessel_number}"
    return {
        "name": f"{site_id} Brite {vessel_number}",
        "seed_offset": 60_000 + site_number * 10_000 + vessel_number * 1_000,
        "capacity_hl": site["vessel_capacity_hl"],
        "temp_unit": site["temp_unit"],
        "pressure_unit": site["pressure_unit"],
        "tag_cond_temp": f"{prefix}.cond_temp_{unit_suffix}",
        "tag_pressure": f"{prefix}.pressure_{site['pressure_unit']}",
        "tag_vdk": f"{prefix}.vdk_ppb",
    }


def pressure_bar(values, unit):
    return values / 14.5038 if unit == "psi" else values


def normalized_actuator(values, tank):
    return values / 100.0 if tank["actuator_type"] == "analog" else values


def temperature_c(values, unit):
    return (values - 32.0) / 1.8 if unit == "F" else values


def _build_source_frames(seed, batches_per_class):
    """Build long-form equipment/utility frames and wide raw schemas in memory."""
    equipment_frames = []
    utility_frames = []
    raw_by_site = {site_id: [] for site_id in SITE_ORDER}

    for site_id in SITE_ORDER:
        site = config.TOPOLOGY_SITE_CONFIGS[site_id]
        run_counter = 0
        for product_id in config.PRODUCT_IDS:
            product = product_config(product_id)
            for anomaly_class in CLASSES:
                for batch_index in range(batches_per_class):
                    batch_id = run_counter
                    run_counter += 1
                    run_id = f"{site_id}_{product_id}_{anomaly_class}_{batch_index:02d}"
                    split = "train" if batch_index < TRAIN_BATCHES_PER_CLASS else "test"
                    wide_batch = None
                    cooling_effect_parts = []
                    for vessel_index in range(site["vessel_count"]):
                        tank = vessel_config(site_id, vessel_index)
                        equipment_anomaly = anomaly_class if vessel_index == 0 else "HEALTHY"
                        vessel = simulate_batch(tank, product, equipment_anomaly, batch_id, seed=seed)
                        vessel_number = vessel_index + 1
                        temp_values = vessel[tank["tag_temp"]]
                        spread_native = vessel[tank["tag_temp"] + ".spread"]
                        actuator_values = vessel[tank["tag_actuator"]]
                        measured_temp_c = temperature_c(temp_values, tank["temp_unit"])
                        cooling_headroom = np.clip(
                            (measured_temp_c - config.GLYCOL_SUPPLY_TEMP_C)
                            / (product["ideal_temp_c"] - config.GLYCOL_SUPPLY_TEMP_C),
                            0.0,
                            1.0,
                        )
                        cooling_effect = (
                            normalized_actuator(actuator_values, tank)
                            * tank["cooling_capacity"]
                            * tank["capacity_hl"]
                            * cooling_headroom
                        )
                        cooling_effect_parts.append(cooling_effect.to_numpy())

                        equipment_frames.append(
                            pd.DataFrame(
                                {
                                    "timestamp": vessel["timestamp"],
                                    "batch_id": batch_id,
                                    "run_id": run_id,
                                    "site_id": site_id,
                                    "topology": site["topology"],
                                    "product": product_id,
                                    "split": split,
                                    "equipment_id": f"{site_id}_FV_{vessel_number}",
                                    "equipment_role": config.FERMENTER_ROLE,
                                    "stage": "fermentation",
                                    "active_volume_hl": tank["capacity_hl"],
                                    "temperature_value": temp_values,
                                    "temperature_unit": tank["temp_unit"],
                                    "temperature_intra_spread": spread_native,
                                    "gravity_value": vessel["raw_gravity"],
                                    "actuator_value": actuator_values,
                                    "actuator_type": tank["actuator_type"],
                                    "cooling_capacity_c_per_min": tank["cooling_capacity"],
                                    "equipment_anomaly_class": equipment_anomaly,
                                    "anomaly_class": anomaly_class,
                                }
                            )
                        )

                        if wide_batch is None:
                            wide_batch = pd.DataFrame(
                                {
                                    "timestamp": vessel["timestamp"],
                                    "batch_id": batch_id,
                                    "run_id": run_id,
                                    "product": product_id,
                                    "split": split,
                                    "anomaly_class": anomaly_class,
                                }
                            )
                        prefix = f"{site_id.lower()}.vessel_{vessel_number}"
                        wide_batch[tank["tag_temp"]] = temp_values.to_numpy()
                        wide_batch[f"{prefix}.temp_spread"] = spread_native.to_numpy()
                        wide_batch[f"{prefix}.gravity"] = vessel["raw_gravity"].to_numpy()
                        if not site["shared_cooling"]:
                            wide_batch[tank["tag_actuator"]] = actuator_values.to_numpy()

                    total_cooling_effect = np.sum(cooling_effect_parts, axis=0)
                    utility_tag = f"{site_id.lower()}.cooling.total_effect_hl_c_per_min"
                    wide_batch[utility_tag] = total_cooling_effect
                    utility_frames.append(
                        pd.DataFrame(
                            {
                                "timestamp": wide_batch["timestamp"],
                                "batch_id": batch_id,
                                "run_id": run_id,
                                "site_id": site_id,
                                "product": product_id,
                                "split": split,
                                "utility_id": (
                                    f"{site_id}_Shared_Glycol"
                                    if site["shared_cooling"]
                                    else f"{site_id}_Cooling_Total"
                                ),
                                "utility_scope": "shared" if site["shared_cooling"] else "aggregated",
                                "cooling_effect_hl_c_per_min": total_cooling_effect,
                                "allocation_to_equipment_available": not site["shared_cooling"],
                            }
                        )
                    )
                    raw_by_site[site_id].append(wide_batch)

    equipment = pd.concat(equipment_frames, ignore_index=True)
    utility = pd.concat(utility_frames, ignore_index=True)
    raw_by_site = {site_id: pd.concat(frames, ignore_index=True) for site_id, frames in raw_by_site.items()}
    return equipment, utility, raw_by_site


def generate_frames(seed, batches_per_class):
    """In-memory process contract + raw asset features for a Monte Carlo seed."""
    equipment, utility, _ = _build_source_frames(seed, batches_per_class)
    process = aggregate_process_contract(equipment, utility)
    raw_features = build_raw_asset_features(equipment, utility)
    return process, raw_features


def generate_topology_dataset():
    """Persist wide source schemas plus long-form equipment and utility records.

    Iterates products x fault-classes x batches; every vessel reports a native-unit
    representative temperature and an intra-vessel spread (multi-zone granularity).
    Also emits the split between a raw asset registry (identity/topology only) and a
    curated engineering-attribute table (volume/unit/thermal), which the asset model
    does not contain.
    """
    os.makedirs("data", exist_ok=True)
    equipment, utility, raw_by_site = _build_source_frames(
        config.SEED, config.NUM_BATCHES_PER_CLASS
    )
    for site_id, frame in raw_by_site.items():
        frame.to_csv(f"data/{site_id.lower()}_asset_raw.csv", index=False)
    equipment.to_csv("data/topology_equipment_observations.csv", index=False)
    utility.to_csv("data/topology_utility_observations.csv", index=False)
    _emit_registry_and_curated_attributes()

    # İkinci ekipman tipi: conditioning (olgunlaştırma) aşaması
    cond_equipment, cond_raw_by_site = _build_conditioning_frames(
        config.SEED, config.NUM_BATCHES_PER_CLASS
    )
    for site_id, frame in cond_raw_by_site.items():
        frame.to_csv(f"data/{site_id.lower()}_conditioning_raw.csv", index=False)
    cond_equipment.to_csv("data/conditioning_equipment_observations.csv", index=False)

    print(
        "Topoloji ham verileri üretildi: 1x200, 4x100 ve 2x150 + ortak utility; "
        f"{len(config.PRODUCT_IDS)} ürün x {len(CLASSES)} arıza sınıfı; "
        f"+ conditioning aşaması ({len(config.CONDITIONING_CLASSES)} sınıf)"
    )


def _emit_registry_and_curated_attributes():
    """Split the asset picture into a raw registry (identity/topology only) and a
    separately curated engineering-attribute table (volume/unit/thermal).

    The raw registry deliberately omits every field in ``CURATED_ATTRIBUTE_FIELDS``,
    mirroring that a real asset hierarchy stores where equipment is but not its
    physical parameters. The process contract cannot compute intensive features
    without joining the curated table.
    """
    registry_rows = []
    curated_rows = []
    for site_id in SITE_ORDER:
        site = config.TOPOLOGY_SITE_CONFIGS[site_id]
        for vessel_index in range(site["vessel_count"]):
            tank = vessel_config(site_id, vessel_index)
            equipment_id = f"{site_id}_FV_{vessel_index + 1}"
            parent_utility = (
                f"{site_id}_Shared_Glycol" if site["shared_cooling"] else f"{site_id}_Cooling_Total"
            )
            registry_rows.append(
                {
                    "equipment_id": equipment_id,
                    "site_id": site_id,
                    "topology": site["topology"],
                    "equipment_role": "Fermenter",
                    "parent_utility_id": parent_utility,
                }
            )
            curated_rows.append(
                {
                    "equipment_id": equipment_id,
                    "capacity_hl": tank["capacity_hl"],
                    "temp_unit": tank["temp_unit"],
                    "thermal_mass": tank["thermal_mass"],
                    "cooling_capacity": tank["cooling_capacity"],
                    "actuator_type": tank["actuator_type"],
                }
            )
    pd.DataFrame(registry_rows).to_csv("data/asset_registry_raw.csv", index=False)
    pd.DataFrame(curated_rows).to_csv("data/curated_engineering_attributes.csv", index=False)


def aggregate_process_contract(equipment, utility):
    """Aggregate arbitrary fermenter counts into one topology-neutral process run."""
    equipment = equipment.copy()
    equipment["standardized_temp_c"] = np.where(
        equipment["temperature_unit"] == "F",
        (equipment["temperature_value"] - 32.0) / 1.8,
        equipment["temperature_value"],
    )
    equipment["intra_spread_c"] = np.where(
        equipment["temperature_unit"] == "F",
        equipment["temperature_intra_spread"] / 1.8,
        equipment["temperature_intra_spread"],
    )
    equipment["weighted_temp"] = (
        equipment["standardized_temp_c"] * equipment["active_volume_hl"]
    )
    equipment["weighted_gravity"] = (
        equipment["gravity_value"] * equipment["active_volume_hl"]
    )
    keys = [
        "timestamp",
        "batch_id",
        "run_id",
        "site_id",
        "topology",
        "product",
        "split",
        "anomaly_class",
    ]
    process = (
        equipment.groupby(keys, sort=False)
        .agg(
            active_volume_hl=("active_volume_hl", "sum"),
            active_equipment_count=("equipment_id", "nunique"),
            weighted_temp=("weighted_temp", "sum"),
            temp_min_c=("standardized_temp_c", "min"),
            temp_max_c=("standardized_temp_c", "max"),
            intra_vessel_spread_c=("intra_spread_c", "max"),
            weighted_gravity=("weighted_gravity", "sum"),
            gravity_min=("gravity_value", "min"),
            gravity_max=("gravity_value", "max"),
            temperature_measurements=("standardized_temp_c", "count"),
            gravity_measurements=("gravity_value", "count"),
        )
        .reset_index()
    )
    process["process_temp_mean_c"] = process["weighted_temp"] / process["active_volume_hl"]
    process["process_temp_spread_c"] = process["temp_max_c"] - process["temp_min_c"]
    process["gravity_weighted_mean"] = (
        process["weighted_gravity"] / process["active_volume_hl"]
    )
    process["gravity_spread"] = process["gravity_max"] - process["gravity_min"]
    expected_counts = process["site_id"].map(
        {site_id: site["vessel_count"] for site_id, site in config.TOPOLOGY_SITE_CONFIGS.items()}
    )
    process["measurement_coverage_pct"] = (
        (process["temperature_measurements"] + process["gravity_measurements"])
        / (2 * expected_counts)
        * 100
    )
    utility_columns = [
        "timestamp",
        "batch_id",
        "run_id",
        "site_id",
        "utility_scope",
        "cooling_effect_hl_c_per_min",
        "allocation_to_equipment_available",
    ]
    process = process.merge(utility[utility_columns], on=["timestamp", "batch_id", "run_id", "site_id"])
    process["cooling_intensity_c_per_min"] = (
        process["cooling_effect_hl_c_per_min"] / process["active_volume_hl"]
    )
    process["elapsed_step"] = process.groupby(["site_id", "batch_id"], sort=False).cumcount()
    process["phase_progress_pct"] = process["elapsed_step"] / (config.TOTAL_STEPS - 1)
    return process[
        [
            "timestamp",
            "batch_id",
            "run_id",
            "site_id",
            "topology",
            "product",
            "split",
            "anomaly_class",
            "elapsed_step",
            "phase_progress_pct",
            "active_volume_hl",
            "active_equipment_count",
            "process_temp_mean_c",
            "process_temp_spread_c",
            "intra_vessel_spread_c",
            "gravity_weighted_mean",
            "gravity_spread",
            "cooling_intensity_c_per_min",
            "measurement_coverage_pct",
            "utility_scope",
            "allocation_to_equipment_available",
        ]
    ]


def build_raw_asset_features(equipment, utility):
    """Native-unit asset schema with no harmonization.

    This is the honest asset-centric layer: each site's PRIMARY fermenter is read
    in its own raw units (temperature in °C or °F, actuator as valve % or 0/1
    solenoid) and the site's total cooling effect is kept as an absolute quantity
    that scales with vessel volume. No °F→°C conversion, no volume weighting and no
    per-HL normalization is applied. A model trained on one site's raw distribution
    therefore sees another site's raw values as out-of-distribution.
    """
    primary = equipment[equipment["equipment_id"].str.endswith("_FV_1")].copy()
    primary = primary.rename(
        columns={
            "temperature_value": "raw_temp",
            "temperature_intra_spread": "raw_intra_spread",
            "actuator_value": "raw_actuator",
            "gravity_value": "raw_gravity",
        }
    )
    utility_totals = utility[
        ["timestamp", "batch_id", "run_id", "site_id", "cooling_effect_hl_c_per_min"]
    ].rename(columns={"cooling_effect_hl_c_per_min": "raw_cooling_total"})
    raw = primary.merge(
        utility_totals, on=["timestamp", "batch_id", "run_id", "site_id"]
    )
    raw["elapsed_step"] = raw.groupby(["site_id", "batch_id"], sort=False).cumcount()
    raw["phase_progress_pct"] = raw["elapsed_step"] / (config.TOTAL_STEPS - 1)
    return raw[
        [
            "timestamp",
            "batch_id",
            "run_id",
            "site_id",
            "topology",
            "product",
            "split",
            "anomaly_class",
            "elapsed_step",
            "phase_progress_pct",
            "raw_temp",
            "temperature_unit",
            "raw_intra_spread",
            "raw_actuator",
            "actuator_type",
            "raw_gravity",
            "raw_cooling_total",
        ]
    ]


def _asset_adapter(site_id, raw):
    """Site-specific wide-schema mapping used as the asset-centric control."""
    site = config.TOPOLOGY_SITE_CONFIGS[site_id]
    temp_series = []
    gravity_series = []
    spread_series = []
    for vessel_index in range(site["vessel_count"]):
        tank = vessel_config(site_id, vessel_index)
        vessel_number = vessel_index + 1
        prefix = f"{site_id.lower()}.vessel_{vessel_number}"
        temp_series.append(temperature_c(raw[tank["tag_temp"]], tank["temp_unit"]))
        gravity_series.append(raw[f"{prefix}.gravity"])
        spread = raw[f"{prefix}.temp_spread"]
        spread_series.append(spread / 1.8 if tank["temp_unit"] == "F" else spread)
    temperatures = pd.concat(temp_series, axis=1)
    gravities = pd.concat(gravity_series, axis=1)
    spreads = pd.concat(spread_series, axis=1)
    result = raw[["timestamp", "batch_id", "run_id", "product", "split", "anomaly_class"]].copy()
    result["site_id"] = site_id
    result["topology"] = site["topology"]
    result["elapsed_step"] = result.groupby("batch_id", sort=False).cumcount()
    result["phase_progress_pct"] = result["elapsed_step"] / (config.TOTAL_STEPS - 1)
    result["active_volume_hl"] = site["vessel_count"] * site["vessel_capacity_hl"]
    result["active_equipment_count"] = site["vessel_count"]
    result["process_temp_mean_c"] = temperatures.mean(axis=1)
    result["process_temp_spread_c"] = temperatures.max(axis=1) - temperatures.min(axis=1)
    result["intra_vessel_spread_c"] = spreads.max(axis=1)
    result["gravity_weighted_mean"] = gravities.mean(axis=1)
    result["gravity_spread"] = gravities.max(axis=1) - gravities.min(axis=1)
    utility_tag = f"{site_id.lower()}.cooling.total_effect_hl_c_per_min"
    result["cooling_intensity_c_per_min"] = raw[utility_tag] / result["active_volume_hl"]
    result["measurement_coverage_pct"] = 100.0
    result["utility_scope"] = "shared" if site["shared_cooling"] else "aggregated"
    result["allocation_to_equipment_available"] = not site["shared_cooling"]
    return result


def adapt_asset_a(raw):
    return _asset_adapter("Topology_A", raw)


def adapt_asset_b(raw):
    return _asset_adapter("Topology_B", raw)


def adapt_asset_c(raw):
    return _asset_adapter("Topology_C", raw)


def run_topology_harmonization():
    equipment = pd.read_csv("data/topology_equipment_observations.csv")
    utility = pd.read_csv("data/topology_utility_observations.csv")
    process = aggregate_process_contract(equipment, utility)
    process.to_csv("data/topology_process_contract.csv", index=False)

    raw_features = build_raw_asset_features(equipment, utility)
    raw_features.to_csv("data/topology_asset_raw_features.csv", index=False)

    adapters = {
        "Topology_A": adapt_asset_a,
        "Topology_B": adapt_asset_b,
        "Topology_C": adapt_asset_c,
    }
    adapted_frames = []
    raw_columns = {}
    for site_id, adapter in adapters.items():
        raw = pd.read_csv(f"data/{site_id.lower()}_asset_raw.csv")
        adapted = adapter(raw)
        adapted["adapter_id"] = f"{site_id}_custom_adapter"
        adapted_frames.append(adapted)
        raw_columns[site_id] = [
            column
            for column in raw.columns
            if column not in {"timestamp", "batch_id", "run_id", "product", "split", "anomaly_class"}
        ]
    asset_adapted = pd.concat(adapted_frames, ignore_index=True)
    asset_adapted.to_csv("data/topology_asset_adapted.csv", index=False)

    genealogy = build_blend_genealogy(process)
    genealogy.to_csv("data/topology_blend_genealogy.csv", index=False)

    # İkinci ekipman tipi: conditioning run-seviyesi sözleşmesi + dürüst ham katman
    cond_equipment = pd.read_csv("data/conditioning_equipment_observations.csv")
    conditioning = aggregate_conditioning_contract(cond_equipment)
    conditioning.to_csv("data/conditioning_process_contract.csv", index=False)
    cond_raw = build_conditioning_raw_features(cond_equipment)
    cond_raw.to_csv("data/conditioning_asset_raw_features.csv", index=False)

    comparable_columns = [
        "process_temp_mean_c",
        "process_temp_spread_c",
        "intra_vessel_spread_c",
        "gravity_weighted_mean",
        "gravity_spread",
        "cooling_intensity_c_per_min",
        "measurement_coverage_pct",
    ]
    equality = {}
    for site_id in SITE_ORDER:
        process_site = process[process["site_id"] == site_id].reset_index(drop=True)
        asset_site = asset_adapted[asset_adapted["site_id"] == site_id].reset_index(drop=True)
        equality[site_id] = bool(
            np.allclose(
                process_site[comparable_columns].to_numpy(),
                asset_site[comparable_columns].to_numpy(),
                rtol=1e-9,
                atol=1e-9,
            )
        )
    n_sites = len(SITE_ORDER)
    manifest = {
        "site_volumes_hl": config.TOPOLOGY_SITE_VOLUMES_HL,
        "site_volumes_are_distinct": len(set(config.TOPOLOGY_SITE_VOLUMES_HL.values()))
        == len(config.TOPOLOGY_SITE_VOLUMES_HL),
        "products": config.PRODUCT_IDS,
        "fault_classes": config.ANOMALY_CLASSES,
        "raw_feature_columns": raw_columns,
        "raw_feature_counts": {site: len(columns) for site, columns in raw_columns.items()},
        "raw_schemas_identical": len({tuple(columns) for columns in raw_columns.values()}) == 1,
        "raw_transfer_feature_layer": "native units (°C/°F, valve %/solenoid, absolute cooling)",
        "asset_specific_adapter_count": len(adapters),
        "generic_process_aggregator_count": 1,
        "canonical_outputs_numerically_equal": equality,
        "shared_utility_site": "Topology_C",
        "shared_utility_allocation_available": False,
        "curated_attributes": {
            "registry_omits": config.CURATED_ATTRIBUTE_FIELDS,
            "raw_registry_fields": config.RAW_REGISTRY_FIELDS,
            "intensive_features_need_curation": True,
        },
        "ownership_cost": {
            "asset_definitions_for_n_sites": "N (one adapter per topology)",
            "process_definitions_for_n_sites": "1 (single generic aggregator)",
            "current_sites": n_sites,
            "asset_definitions_now": n_sites,
            "process_definitions_now": 1,
            "definition_reuse_ratio": float(n_sites),
            "equipment_types": config.EQUIPMENT_TYPES,
            "asset_definitions_multi_type_now": n_sites * len(config.EQUIPMENT_TYPES),
            "process_definitions_multi_type_now": 1,
            "multi_type_reuse_ratio": float(n_sites * len(config.EQUIPMENT_TYPES)),
        },
        "cross_equipment": {
            "equipment_types": config.EQUIPMENT_TYPES,
            "fermenter_measurement_columns": FERMENTER_MEASUREMENT_COLUMNS,
            "conditioning_measurement_columns": CONDITIONING_MEASUREMENT_COLUMNS,
            "raw_schemas_disjoint": set(FERMENTER_MEASUREMENT_COLUMNS).isdisjoint(
                CONDITIONING_MEASUREMENT_COLUMNS
            ),
            "conditioning_topologies": {
                site_id: {
                    "vessel_count": site["vessel_count"],
                    "active_volume_hl": site["vessel_count"] * site["vessel_capacity_hl"],
                    "temp_unit": site["temp_unit"],
                    "pressure_unit": site["pressure_unit"],
                }
                for site_id, site in config.CONDITIONING_SITE_CONFIGS.items()
            },
            "conditioning_only_faults": [
                fault for fault in config.CONDITIONING_CLASSES if fault != "HEALTHY"
            ],
            "fault_carrying_signals_absent_from_fermenter": {
                fault: meta["signal"]
                for fault, meta in config.CONDITIONING_ANOMALIES.items()
                if meta.get("signal")
            },
            "note": (
                "one ProcessRun spans Fermenter + ConditioningTank; per-equipment-type "
                "asset rows have disjoint schemas and cannot be stacked into one model"
            ),
        },
        "genealogy": {
            "blend_lots": int(genealogy["blend_lot_id"].nunique()),
            "many_to_one_supported": True,
            "note": "asset hierarchy cannot express batch<->tank many-to-many or cross-stage blend",
        },
    }
    with open("data/topology_contract_manifest.json", "w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=2)
    print("Proses sözleşmesi, asset-adapter, genealogy ve küratör kontrolü oluşturuldu")


def build_blend_genealogy(process):
    """Model a many-to-one blend: several fermentation runs merge into one lot.

    The asset hierarchy cannot express this (a lot spanning/merging vessels across
    stages); the process contract can, and detection is evaluated at blend-lot level:
    a blend is anomalous if any parent run is anomalous.
    """
    site_id = "Topology_B"
    run_meta = (
        process[process["site_id"] == site_id]
        .groupby("run_id", sort=False)
        .agg(
            product=("product", "first"),
            split=("split", "first"),
            anomaly_class=("anomaly_class", "first"),
            active_volume_hl=("active_volume_hl", "first"),
        )
        .reset_index()
    )
    rows = []
    blend_index = 0
    for product_id, product_runs in run_meta.groupby("product", sort=False):
        test_runs = product_runs[product_runs["split"] == "test"]
        healthy = test_runs[test_runs["anomaly_class"] == "HEALTHY"]["run_id"].tolist()
        if not healthy:
            continue
        anomalous = test_runs[test_runs["anomaly_class"] != "HEALTHY"]
        # Pozitif blend lotları: bir anomalili + bir sağlıklı run
        for position, (_, run) in enumerate(anomalous.iterrows()):
            partner = healthy[position % len(healthy)]
            blend_lot_id = f"BLEND_{product_id}_{blend_index:02d}"
            blend_index += 1
            for parent in (run["run_id"], partner):
                rows.append(
                    {
                        "blend_lot_id": blend_lot_id,
                        "product": product_id,
                        "parent_run_id": parent,
                        "parent_volume_hl": float(
                            run_meta.loc[run_meta["run_id"] == parent, "active_volume_hl"].iloc[0]
                        ),
                        "blend_truth_anomaly": 1,
                    }
                )
        # Negatif blend lotları: iki sağlıklı run
        for position in range(0, len(healthy) - 1, 2):
            blend_lot_id = f"BLEND_{product_id}_{blend_index:02d}"
            blend_index += 1
            for parent in (healthy[position], healthy[position + 1]):
                rows.append(
                    {
                        "blend_lot_id": blend_lot_id,
                        "product": product_id,
                        "parent_run_id": parent,
                        "parent_volume_hl": float(
                            run_meta.loc[run_meta["run_id"] == parent, "active_volume_hl"].iloc[0]
                        ),
                        "blend_truth_anomaly": 0,
                    }
                )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# İKİNCİ EKİPMAN TİPİ — CONDITIONING (OLGUNLAŞTIRMA) AŞAMASI
# ProcessRun fermantasyondan sonra farklı bir ekipman tipinde (Brite tankı)
# devam eder. Bu ekipmanın ölçüm şeması fermentörünkinden ayrıktır (disjoint):
# sıcaklık + basınç + diacetyl. Aşağıdaki fonksiyonlar bu aşamanın kaynak
# kayıtlarını, kanonik run-seviyesi sözleşmesini ve dürüst ham asset katmanını
# üretir.
# ---------------------------------------------------------------------------
CONDITIONING_MEASUREMENT_COLUMNS = [
    "cond_temp_value",
    "cond_temp_intra_spread",
    "pressure_value",
    "vdk_value",
]
FERMENTER_MEASUREMENT_COLUMNS = [
    "temperature_value",
    "temperature_intra_spread",
    "gravity_value",
    "actuator_value",
]


def _build_conditioning_frames(seed, batches_per_class):
    """Long-form conditioning equipment records plus per-site wide raw schemas."""
    equipment_frames = []
    raw_by_site = {site_id: [] for site_id in SITE_ORDER}

    for site_id in SITE_ORDER:
        site = config.CONDITIONING_SITE_CONFIGS[site_id]
        run_counter = 0
        for product_id in config.PRODUCT_IDS:
            product = conditioning_product_config(product_id)
            for anomaly_class in config.CONDITIONING_CLASSES:
                for batch_index in range(batches_per_class):
                    batch_id = run_counter
                    run_counter += 1
                    run_id = f"{site_id}_{product_id}_{anomaly_class}_{batch_index:02d}"
                    split = "train" if batch_index < TRAIN_BATCHES_PER_CLASS else "test"
                    wide_batch = None
                    for vessel_index in range(site["vessel_count"]):
                        tank = conditioning_vessel_config(site_id, vessel_index)
                        equipment_anomaly = anomaly_class if vessel_index == 0 else "HEALTHY"
                        vessel = simulate_conditioning_batch(
                            tank, product, equipment_anomaly, batch_id, seed=seed
                        )
                        vessel_number = vessel_index + 1
                        cond_temp = vessel[tank["tag_cond_temp"]]
                        cond_spread = vessel[tank["tag_cond_temp"] + ".spread"]
                        pressure = vessel[tank["tag_pressure"]]
                        vdk = vessel[tank["tag_vdk"]]

                        equipment_frames.append(
                            pd.DataFrame(
                                {
                                    "timestamp": vessel["timestamp"],
                                    "batch_id": batch_id,
                                    "run_id": run_id,
                                    "site_id": site_id,
                                    "product": product_id,
                                    "split": split,
                                    "equipment_id": f"{site_id}_BT_{vessel_number}",
                                    "equipment_role": config.CONDITIONING_ROLE,
                                    "stage": "conditioning",
                                    "active_volume_hl": tank["capacity_hl"],
                                    "cond_temp_value": cond_temp,
                                    "temp_unit": tank["temp_unit"],
                                    "cond_temp_intra_spread": cond_spread,
                                    "pressure_value": pressure,
                                    "pressure_unit": tank["pressure_unit"],
                                    "vdk_value": vdk,
                                    "equipment_anomaly_class": equipment_anomaly,
                                    "anomaly_class": anomaly_class,
                                }
                            )
                        )

                        if wide_batch is None:
                            wide_batch = pd.DataFrame(
                                {
                                    "timestamp": vessel["timestamp"],
                                    "batch_id": batch_id,
                                    "run_id": run_id,
                                    "product": product_id,
                                    "split": split,
                                    "anomaly_class": anomaly_class,
                                }
                            )
                        prefix = f"{site_id.lower()}.brite_{vessel_number}"
                        wide_batch[tank["tag_cond_temp"]] = cond_temp.to_numpy()
                        wide_batch[f"{prefix}.cond_spread"] = cond_spread.to_numpy()
                        wide_batch[tank["tag_pressure"]] = pressure.to_numpy()
                        wide_batch[tank["tag_vdk"]] = vdk.to_numpy()
                    raw_by_site[site_id].append(wide_batch)

    equipment = pd.concat(equipment_frames, ignore_index=True)
    raw_by_site = {
        site_id: pd.concat(frames, ignore_index=True) for site_id, frames in raw_by_site.items()
    }
    return equipment, raw_by_site


def aggregate_conditioning_contract(equipment):
    """Aggregate arbitrary Brite-tank counts into one topology-neutral conditioning run.

    Same volume-weighted, role-based aggregation pattern as the fermentation
    contract — a second equipment type needs no new per-topology machinery.
    """
    equipment = equipment.copy()
    equipment["cond_temp_c"] = np.where(
        equipment["temp_unit"] == "F",
        (equipment["cond_temp_value"] - 32.0) / 1.8,
        equipment["cond_temp_value"],
    )
    equipment["cond_intra_c"] = np.where(
        equipment["temp_unit"] == "F",
        equipment["cond_temp_intra_spread"] / 1.8,
        equipment["cond_temp_intra_spread"],
    )
    equipment["pressure_bar"] = np.where(
        equipment["pressure_unit"] == "psi",
        equipment["pressure_value"] / 14.5038,
        equipment["pressure_value"],
    )
    equipment["weighted_temp"] = equipment["cond_temp_c"] * equipment["active_volume_hl"]
    equipment["weighted_pressure"] = equipment["pressure_bar"] * equipment["active_volume_hl"]
    equipment["weighted_vdk"] = equipment["vdk_value"] * equipment["active_volume_hl"]
    keys = ["timestamp", "batch_id", "run_id", "site_id", "product", "split", "anomaly_class"]
    contract = (
        equipment.groupby(keys, sort=False)
        .agg(
            active_volume_hl=("active_volume_hl", "sum"),
            active_equipment_count=("equipment_id", "nunique"),
            weighted_temp=("weighted_temp", "sum"),
            temp_min_c=("cond_temp_c", "min"),
            temp_max_c=("cond_temp_c", "max"),
            intra_vessel_spread_c=("cond_intra_c", "max"),
            weighted_pressure=("weighted_pressure", "sum"),
            pressure_min=("pressure_bar", "min"),
            pressure_max=("pressure_bar", "max"),
            weighted_vdk=("weighted_vdk", "sum"),
            vdk_min=("vdk_value", "min"),
            vdk_max=("vdk_value", "max"),
        )
        .reset_index()
    )
    contract["cond_temp_mean_c"] = contract["weighted_temp"] / contract["active_volume_hl"]
    contract["cond_temp_spread_c"] = contract["temp_max_c"] - contract["temp_min_c"]
    contract["pressure_mean_bar"] = contract["weighted_pressure"] / contract["active_volume_hl"]
    contract["pressure_spread_bar"] = contract["pressure_max"] - contract["pressure_min"]
    contract["diacetyl_ppb_mean"] = contract["weighted_vdk"] / contract["active_volume_hl"]
    contract["diacetyl_spread_ppb"] = contract["vdk_max"] - contract["vdk_min"]
    contract["elapsed_step"] = contract.groupby(["site_id", "batch_id"], sort=False).cumcount()
    contract["phase_progress_pct"] = contract["elapsed_step"] / (config.TOTAL_STEPS - 1)
    return contract[
        [
            "timestamp",
            "batch_id",
            "run_id",
            "site_id",
            "product",
            "split",
            "anomaly_class",
            "elapsed_step",
            "phase_progress_pct",
            "active_volume_hl",
            "active_equipment_count",
            "cond_temp_mean_c",
            "cond_temp_spread_c",
            "intra_vessel_spread_c",
            "pressure_mean_bar",
            "pressure_spread_bar",
            "diacetyl_ppb_mean",
            "diacetyl_spread_ppb",
        ]
    ]


def build_conditioning_raw_features(equipment):
    """Honest native-unit asset layer for the PRIMARY Brite tank (no harmonization).

    Deliberately disjoint from the fermenter raw schema: its measurement columns are
    conditioning temperature, tank pressure and VDK — none present in any fermenter
    tag. This is what makes per-equipment-type asset rows incommensurable.
    """
    primary = equipment[equipment["equipment_id"].str.endswith("_BT_1")].copy()
    primary = primary.rename(
        columns={
            "cond_temp_value": "raw_cond_temp",
            "cond_temp_intra_spread": "raw_cond_spread",
            "pressure_value": "raw_pressure",
            "vdk_value": "raw_vdk",
        }
    )
    primary["elapsed_step"] = primary.groupby(["site_id", "batch_id"], sort=False).cumcount()
    primary["phase_progress_pct"] = primary["elapsed_step"] / (config.TOTAL_STEPS - 1)
    return primary[
        [
            "timestamp",
            "batch_id",
            "run_id",
            "site_id",
            "product",
            "split",
            "anomaly_class",
            "elapsed_step",
            "phase_progress_pct",
            "raw_cond_temp",
            "temp_unit",
            "raw_cond_spread",
            "raw_pressure",
            "pressure_unit",
            "raw_vdk",
        ]
    ]


def main():
    generate_topology_dataset()
    run_topology_harmonization()


if __name__ == "__main__":
    main()
