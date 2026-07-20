"""Evaluate asset-local and shared models on a topology-neutral process contract."""

import json
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
)
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

import config
import topology


np.random.seed(config.SEED)

PRIMARY_ALGORITHM = "OneClassSVM"
MODEL_PARAMS = config.MODEL_REGISTRY[PRIMARY_ALGORITHM]
BOOTSTRAP_ITERATIONS = 500


def training_mask(df):
    return (df["anomaly_class"] == "HEALTHY") & (df["split"] == "train")


def evaluation_mask(df):
    """Held-out (test-split) runs: healthy negatives plus every fault class."""
    return df["split"] == "test"


def ground_truth(df):
    return (
        (df["anomaly_class"].to_numpy() != "HEALTHY")
        & (df["elapsed_step"].to_numpy() >= config.ANOMALY_START_STEP)
    ).astype(int)


def calculate_metrics(y_true, y_pred):
    """Return prevalence-aware metrics and the underlying confusion counts."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    recall = recall_score(y_true, y_pred, zero_division=0)
    return {
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "balanced_accuracy": float((recall + specificity) / 2),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "fpr": float(fp / (fp + tn) if (fp + tn) else 0.0),
        "predicted_anomaly_rate": float(np.mean(y_pred)),
        "support": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def bootstrap_intervals(df, y_true, y_pred):
    """Estimate 95% intervals by resampling whole batches, not correlated rows."""
    rng = np.random.default_rng(config.SEED)
    batch_keys = list(df.groupby(["anomaly_class", "batch_id"], sort=False).indices.values())
    samples = {"macro_f1": [], "balanced_accuracy": [], "fpr": []}
    for _ in range(BOOTSTRAP_ITERATIONS):
        selected = rng.integers(0, len(batch_keys), len(batch_keys))
        indices = np.concatenate([batch_keys[index] for index in selected])
        metrics = calculate_metrics(y_true[indices], y_pred[indices])
        for metric_name in samples:
            samples[metric_name].append(metrics[metric_name])
    return {
        metric_name: {
            "low": float(np.percentile(values, 2.5)),
            "high": float(np.percentile(values, 97.5)),
        }
        for metric_name, values in samples.items()
    }


def detection_summary(df, y_pred):
    """Summarize post-injection detection delay at batch level."""
    delays = []
    detected = 0
    anomalous = df[df["anomaly_class"] != "HEALTHY"]
    for _, batch in anomalous.groupby(["anomaly_class", "batch_id"], sort=False):
        positions = batch.index.to_numpy()
        eligible = batch["elapsed_step"].to_numpy() >= config.ANOMALY_START_STEP
        detections = batch.loc[eligible, "elapsed_step"].to_numpy()[y_pred[positions][eligible] == 1]
        if len(detections):
            detected += 1
            delay_steps = max(0, int(detections[0]) - config.ANOMALY_START_STEP)
            delays.append(delay_steps * config.SAMPLE_INTERVAL_MINUTES / 60)
    total = anomalous.groupby(["anomaly_class", "batch_id"]).ngroups
    return {
        "detected_batches": detected,
        "total_anomaly_batches": total,
        "detection_rate": float(detected / total if total else 0.0),
        "median_delay_hours": float(np.median(delays)) if delays else None,
    }


def evaluate(df, y_pred):
    df = df.reset_index(drop=True)
    y_true = ground_truth(df)
    metrics = calculate_metrics(y_true, y_pred)
    metrics["confidence_95"] = bootstrap_intervals(df, y_true, y_pred)
    metrics["detection"] = detection_summary(df, y_pred)
    metrics["by_scenario"] = {}
    for scenario, scenario_df in df.groupby("anomaly_class", sort=False):
        positions = scenario_df.index.to_numpy()
        metrics["by_scenario"][scenario] = calculate_metrics(
            y_true[positions], y_pred[positions]
        )
    return metrics


def build_model(algorithm):
    if algorithm == "OneClassSVM":
        return OneClassSVM(**config.MODEL_REGISTRY["OneClassSVM"])
    if algorithm == "IsolationForest":
        return IsolationForest(random_state=config.SEED, **config.MODEL_REGISTRY["IsolationForest"])
    raise ValueError(f"Unknown algorithm: {algorithm}")


def fit_model(train_df, features, algorithm=PRIMARY_ALGORITHM):
    scaler = StandardScaler()
    train_values = scaler.fit_transform(train_df[features].to_numpy())
    model = build_model(algorithm)
    model.fit(train_values)
    return scaler, model


def predict(model_bundle, df, features):
    scaler, model = model_bundle
    values = scaler.transform(df[features].to_numpy())
    return np.where(model.predict(values) == -1, 1, 0)


def topology_features():
    """Product-relative, topology-neutral feature contract (covers all fault signals)."""
    return [
        "temp_setpoint_error_c",   # temperature faults (product-relative)
        "process_temp_spread_c",   # spread between equipment
        "intra_vessel_spread_c",   # intra-vessel (SENSOR_DRIFT)
        "gravity_attenuation",     # product-normalized fermentation progress
        "gravity_spread",
        "gravity_drop_2h",         # STUCK_FERMENTATION
        "cooling_intensity_c_per_min",
        "phase_progress_pct",
        "temp_rate",
    ]


def _join_product_attrs(df):
    df = df.copy()
    df["ideal_temp_c"] = df["product"].map({p: v["ideal_temp_c"] for p, v in config.PRODUCTS.items()})
    df["product_og"] = df["product"].map({p: v["original_gravity"] for p, v in config.PRODUCTS.items()})
    df["product_fg"] = df["product"].map({p: v["final_gravity"] for p, v in config.PRODUCTS.items()})
    return df


def add_topology_features(df):
    df = _join_product_attrs(df)
    df = df.sort_values(["site_id", "batch_id", "elapsed_step"]).reset_index(drop=True)
    df["temp_setpoint_error_c"] = df["process_temp_mean_c"] - df["ideal_temp_c"]
    df["gravity_attenuation"] = (
        (df["product_og"] - df["gravity_weighted_mean"]) / (df["product_og"] - df["product_fg"])
    )
    grouped = df.groupby(["site_id", "batch_id"], sort=False)
    df["temp_rate"] = (
        grouped["process_temp_mean_c"].diff().fillna(0.0) / config.SAMPLE_INTERVAL_MINUTES
    )
    df["gravity_drop_2h"] = -grouped["gravity_weighted_mean"].diff(12).fillna(0.0)
    return df


def conditioning_features():
    """Topology-neutral feature contract for the CONDITIONING equipment type.

    Carries the two conditioning-only fault signals — diacetyl (VDK) and tank
    pressure — that do not exist anywhere in the fermenter schema.
    """
    return [
        "cond_temp_setpoint_error_c",
        "cond_temp_spread_c",
        "intra_vessel_spread_c",
        "pressure_setpoint_error_bar",
        "pressure_spread_bar",
        "diacetyl_ppb_mean",
        "diacetyl_spread_ppb",
        "diacetyl_drop_2h",
        "phase_progress_pct",
    ]


def add_conditioning_features(df):
    cond_setpoint = {p: v["cond_temp_c"] for p, v in config.CONDITIONING_PRODUCT_PARAMS.items()}
    pressure_setpoint = {
        p: v["pressure_setpoint_bar"] for p, v in config.CONDITIONING_PRODUCT_PARAMS.items()
    }
    df = df.copy().sort_values(["site_id", "batch_id", "elapsed_step"]).reset_index(drop=True)
    df["cond_temp_setpoint_error_c"] = df["cond_temp_mean_c"] - df["product"].map(cond_setpoint)
    df["pressure_setpoint_error_bar"] = df["pressure_mean_bar"] - df["product"].map(pressure_setpoint)
    grouped = df.groupby(["site_id", "batch_id"], sort=False)
    df["diacetyl_drop_2h"] = -grouped["diacetyl_ppb_mean"].diff(12).fillna(0.0)
    return df


def run_cross_equipment_experiment():
    """Demonstrate that ProcessRun spans TWO equipment types where per-asset grain cannot.

    The conditioning (Brite-tank) stage is a different equipment type with a raw
    schema disjoint from the fermenter's. Its faults (DIACETYL_STALL, PRESSURE_LOSS)
    carry only on signals (VDK, pressure) absent from every fermenter tag, so a
    fermenter-scoped asset model has no feature that responds — structurally blind.
    The same volume-weighted, role-based process aggregation yields a run-level unit
    that one global model detects, across seen (B) and unseen (C) conditioning
    topologies, with the same algorithm and holdout discipline.
    """
    cond = add_conditioning_features(pd.read_csv("data/conditioning_process_contract.csv"))
    features = conditioning_features()

    train_ab = cond.loc[
        cond["site_id"].isin(["Topology_A", "Topology_B"]) & training_mask(cond)
    ].copy()
    model = fit_model(train_ab, features)

    site_metrics = {}
    series = {}
    for site_id in topology.SITE_ORDER:
        test = cond.loc[(cond["site_id"] == site_id) & evaluation_mask(cond)].copy().reset_index(drop=True)
        site_metrics[site_id] = evaluate(test, predict(model, test, features))

        prediction = predict(model, test, features)
        series[site_id] = {}
        for scenario in config.CONDITIONING_CLASSES:
            candidates = test[test["anomaly_class"] == scenario]
            if candidates.empty:
                continue
            batch_id = int(candidates["batch_id"].iloc[0])
            positions = np.flatnonzero((test["batch_id"] == batch_id).to_numpy())[::3]
            batch = test.iloc[positions]
            series[site_id][scenario] = {
                "batch_id": batch_id,
                "product": str(batch["product"].iloc[0]),
                "elapsed_hours": [
                    float(value * config.SAMPLE_INTERVAL_MINUTES / 60) for value in batch["elapsed_step"]
                ],
                "cond_temp_mean_c": [float(v) for v in batch["cond_temp_mean_c"]],
                "pressure_mean_bar": [float(v) for v in batch["pressure_mean_bar"]],
                "pressure_spread_bar": [float(v) for v in batch["pressure_spread_bar"]],
                "diacetyl_ppb_mean": [float(v) for v in batch["diacetyl_ppb_mean"]],
                "diacetyl_spread_ppb": [float(v) for v in batch["diacetyl_spread_ppb"]],
                "ground_truth": [int(v) for v in ground_truth(batch)],
                "global_prediction": [int(v) for v in prediction[positions]],
            }

    # Structural blindness: conditioning fault signals do NOT exist in the fermenter schema
    fermenter_columns = set(pd.read_csv("data/topology_asset_raw_features.csv").columns)
    carrying_signals = {
        fault: meta["signal"]
        for fault, meta in config.CONDITIONING_ANOMALIES.items()
        if meta.get("signal")
    }
    signal_tokens = {"diacetyl": "vdk", "pressure": "pressure"}
    fermenter_can_see = {
        fault: any(signal_tokens[signal] in column.lower() for column in fermenter_columns)
        for fault, signal in carrying_signals.items()
    }

    fault_recall = {
        fault: site_metrics["Topology_B"]["by_scenario"].get(fault, {}).get("recall")
        for fault in carrying_signals
    }
    return {
        "analysis_unit": "ProcessRun (Fermenter + ConditioningTank)",
        "second_equipment_type": config.CONDITIONING_ROLE,
        "features": features,
        "conditioning_process_model": {
            "training_topologies": ["Topology_A", "Topology_B"],
            "unseen_topology": "Topology_C",
            "by_site": site_metrics,
        },
        "conditioning_only_fault_recall": fault_recall,
        "fault_carrying_signals": carrying_signals,
        "fermenter_schema_can_detect_fault": fermenter_can_see,
        "fermenter_structurally_blind": not any(fermenter_can_see.values()),
        "series": series,
        "note": (
            "fermenter asset model has no feature responding to VDK or pressure; the "
            "process run unifies both equipment types into one analysis unit"
        ),
    }


def raw_asset_features():
    """Positional raw feature vector in each site's native units (no harmonization)."""
    return [
        "raw_temp",
        "raw_intra_spread",
        "raw_actuator",
        "raw_gravity",
        "raw_cooling_total",
        "phase_progress_pct",
        "raw_temp_rate",
        "raw_gravity_drop_2h",
    ]


def add_raw_features(df):
    df = df.copy().sort_values(["site_id", "batch_id", "elapsed_step"]).reset_index(drop=True)
    grouped = df.groupby(["site_id", "batch_id"], sort=False)
    df["raw_temp_rate"] = (
        grouped["raw_temp"].diff().fillna(0.0) / config.SAMPLE_INTERVAL_MINUTES
    )
    df["raw_gravity_drop_2h"] = -grouped["raw_gravity"].diff(12).fillna(0.0)
    return df


def run_raw_transfer_experiment():
    """Honest asset-centric baseline.

    Train the SAME OneClassSVM on Topology A's raw native schema, then apply it with
    naive column-position alignment to (a) held-out Topology A raw and (b) Topology B
    raw. Only the data layer changes; algorithm, hyperparameters, feature roles and
    seed are identical to the process-centric arm. Because raw B carries °F, 0/1
    solenoid and a volume-scaled absolute cooling signal, its values fall outside the
    training distribution and the shared model collapses.
    """
    raw = add_raw_features(pd.read_csv("data/topology_asset_raw_features.csv"))
    features = raw_asset_features()

    home = raw[raw["site_id"] == "Topology_A"].copy()
    home_train = home.loc[training_mask(home)].copy()
    home_test = home.loc[evaluation_mask(home)].copy().reset_index(drop=True)
    cross = (
        raw.loc[(raw["site_id"] == "Topology_B") & evaluation_mask(raw)]
        .copy()
        .reset_index(drop=True)
    )

    raw_model = fit_model(home_train, features)
    home_pred = predict(raw_model, home_test, features)
    cross_pred = predict(raw_model, cross, features)

    unit_shift = {
        "train_site": "Topology_A",
        "train_temp_unit": home["temperature_unit"].iloc[0],
        "train_temp_mean": float(home_train["raw_temp"].mean()),
        "test_site": "Topology_B",
        "test_temp_unit": cross["temperature_unit"].iloc[0],
        "test_temp_mean": float(cross["raw_temp"].mean()),
        "train_actuator_type": home["actuator_type"].iloc[0],
        "test_actuator_type": cross["actuator_type"].iloc[0],
        "train_cooling_scale": float(home_train["raw_cooling_total"].abs().mean()),
        "test_cooling_scale": float(cross["raw_cooling_total"].abs().mean()),
    }
    return {
        "home_model_site": "Topology_A",
        "features": features,
        "alignment": "naive column-position (no unit/scale harmonization)",
        "distribution_shift": unit_shift,
        "a_on_a_raw": evaluate(home_test, home_pred),
        "a_on_b_raw": evaluate(cross, cross_pred),
    }


def run_topology_experiment():
    """Compare per-topology asset models with one topology-neutral process model."""
    print("\n--- EQUIPMENT TOPOLOGY EXPERIMENT ---")
    process = add_topology_features(pd.read_csv("data/topology_process_contract.csv"))
    asset = add_topology_features(pd.read_csv("data/topology_asset_adapted.csv"))
    with open("data/topology_contract_manifest.json", encoding="utf-8") as file:
        manifest = json.load(file)
    features = topology_features()

    raw_transfer = run_raw_transfer_experiment()

    asset_local_metrics = {}
    asset_local_predictions = {}
    process_tests = {}
    for site_id in topology.SITE_ORDER:
        asset_site = asset[asset["site_id"] == site_id].copy()
        asset_train = asset_site.loc[training_mask(asset_site)].copy()
        asset_test = asset_site.loc[evaluation_mask(asset_site)].copy().reset_index(drop=True)
        asset_model = fit_model(asset_train, features)
        asset_prediction = predict(asset_model, asset_test, features)
        asset_local_metrics[site_id] = evaluate(asset_test, asset_prediction)
        asset_local_predictions[site_id] = (asset_test, asset_prediction)
        process_tests[site_id] = (
            process.loc[(process["site_id"] == site_id) & evaluation_mask(process)]
            .copy()
            .reset_index(drop=True)
        )

    process_train_a = process.loc[
        (process["site_id"] == "Topology_A") & training_mask(process)
    ].copy()
    process_train_ab = process.loc[
        process["site_id"].isin(["Topology_A", "Topology_B"]) & training_mask(process)
    ].copy()
    single_site_model = fit_model(process_train_a, features)
    global_model = fit_model(process_train_ab, features)
    single_site_metrics = {}
    global_metrics = {}
    global_predictions = {}
    for site_id, process_test in process_tests.items():
        single_prediction = predict(single_site_model, process_test, features)
        global_prediction = predict(global_model, process_test, features)
        single_site_metrics[site_id] = evaluate(process_test, single_prediction)
        global_metrics[site_id] = evaluate(process_test, global_prediction)
        global_predictions[site_id] = global_prediction

    series = {}
    for site_id, process_test in process_tests.items():
        series[site_id] = {}
        asset_test, local_prediction = asset_local_predictions[site_id]
        global_prediction = global_predictions[site_id]
        for scenario in config.ANOMALY_CLASSES:
            candidates = process_test[process_test["anomaly_class"] == scenario]
            if candidates.empty:
                continue
            batch_id = int(candidates["batch_id"].iloc[0])
            mask = (process_test["batch_id"] == batch_id).to_numpy()
            positions = np.flatnonzero(mask)[::3]
            batch = process_test.iloc[positions]
            asset_positions = np.flatnonzero((asset_test["batch_id"] == batch_id).to_numpy())[::3]
            series[site_id][scenario] = {
                "batch_id": batch_id,
                "product": str(batch["product"].iloc[0]),
                "elapsed_hours": [
                    float(value * config.SAMPLE_INTERVAL_MINUTES / 60)
                    for value in batch["elapsed_step"]
                ],
                "temp_mean_c": [float(value) for value in batch["process_temp_mean_c"]],
                "temp_spread_c": [float(value) for value in batch["process_temp_spread_c"]],
                "intra_vessel_spread_c": [float(value) for value in batch["intra_vessel_spread_c"]],
                "gravity_mean": [float(value) for value in batch["gravity_weighted_mean"]],
                "cooling_intensity": [
                    float(value) for value in batch["cooling_intensity_c_per_min"]
                ],
                "ground_truth": [int(value) for value in ground_truth(batch)],
                "asset_local_prediction": [
                    int(value) for value in local_prediction[asset_positions]
                ],
                "global_prediction": [int(value) for value in global_prediction[positions]],
            }

    # --- Phase 2/3 enrichments ---
    product_matrix = run_product_matrix(process, global_model, features)
    ablation = run_ablation(add_raw_features(pd.read_csv("data/topology_asset_raw_features.csv")), process)
    calibration = run_calibration(process, features)
    genealogy = run_genealogy(process, global_model, features)
    fault_taxonomy = build_fault_taxonomy(global_metrics)
    robustness = run_robustness_sweep(features)
    cross_equipment = run_cross_equipment_experiment()

    results = {
        "contract": manifest,
        "feature_contract": {
            "analysis_unit": "ProcessRun",
            "spans_equipment_types": config.EQUIPMENT_TYPES,
            "features": features,
            "aggregation": "volume-weighted run state plus cross-equipment and intra-vessel spread",
            "product_policy": "product is a curated attribute (setpoint/OG/FG), not the model key",
            "shared_utility_policy": "compare total run intensity; do not invent vessel allocation",
        },
        "model_contract": {
            "algorithm": PRIMARY_ALGORITHM,
            "parameters": MODEL_PARAMS,
            "training_data": "healthy batches only",
            "holdout": "test-split whole runs",
            "robustness_algorithms": list(config.MODEL_REGISTRY),
        },
        "asset_centric": {
            "raw_transfer": raw_transfer,
            "local_models": asset_local_metrics,
            "lifecycle": {
                "source_mappings": 3,
                "topology_specific_adapters": manifest["asset_specific_adapter_count"],
                "model_artifacts": 3,
                "canonical_outputs_equal_process_contract": all(
                    manifest["canonical_outputs_numerically_equal"].values()
                ),
            },
        },
        "process_centric": {
            "single_topology_a_model": single_site_metrics,
            "global_a_b_model": global_metrics,
            "training_topologies": ["Topology_A", "Topology_B"],
            "unseen_topology": "Topology_C",
            "lifecycle": {
                "source_mappings": 3,
                "generic_process_aggregators": manifest["generic_process_aggregator_count"],
                "model_artifacts": 1,
                "topology_specific_adapters": 0,
            },
        },
        "product_matrix": product_matrix,
        "ablation": ablation,
        "calibration": calibration,
        "genealogy": genealogy,
        "fault_taxonomy": fault_taxonomy,
        "robustness": robustness,
        "cross_equipment": cross_equipment,
        "ownership_cost": manifest["ownership_cost"],
        "series": series,
    }
    print_result("Raw asset A -> A", raw_transfer["a_on_a_raw"])
    print_result("Raw asset A -> B", raw_transfer["a_on_b_raw"])
    for site_id in topology.SITE_ORDER:
        print_result(f"Asset-local {site_id[-1]}", asset_local_metrics[site_id])
    print_result("A-only -> B", single_site_metrics["Topology_B"])
    print_result("Global A+B / B", global_metrics["Topology_B"])
    print_result("Global A+B -> C", global_metrics["Topology_C"])
    print(
        "Ablation (raw A->B): "
        + " | ".join(f"{k}={v['macro_f1']:.2f}" for k, v in ablation["steps"].items())
    )
    print(
        "Calibration C FPR by k: "
        + " ".join(f"k{c['k_healthy_c_batches']}={c['fpr']:.2f}" for c in calibration["curve"])
    )
    print(f"Blend genealogy macro-F1={genealogy['metrics']['macro_f1']:.3f} on {genealogy['blend_lots']} lots")
    cx = cross_equipment["conditioning_process_model"]["by_site"]
    print_result("Conditioning A+B/B", cx["Topology_B"])
    print_result("Conditioning A+B->C", cx["Topology_C"])
    print(
        "Conditioning-only fault recall (B): "
        + " ".join(f"{k}={v:.2f}" for k, v in cross_equipment["conditioning_only_fault_recall"].items() if v is not None)
        + f" | fermenter structurally blind={cross_equipment['fermenter_structurally_blind']}"
    )
    return results


def run_product_matrix(process, global_model, features):
    """Global process model across the topology x product grid (both axes vary)."""
    grid = {}
    for site_id in topology.SITE_ORDER:
        grid[site_id] = {}
        for product_id in config.PRODUCT_IDS:
            sub = (
                process[
                    (process["site_id"] == site_id)
                    & (process["product"] == product_id)
                    & evaluation_mask(process)
                ]
                .reset_index(drop=True)
            )
            metrics = calculate_metrics(ground_truth(sub), predict(global_model, sub, features))
            grid[site_id][product_id] = {
                "macro_f1": metrics["macro_f1"],
                "fpr": metrics["fpr"],
            }
    return {
        "global_process_model": grid,
        "axes": {"topologies": topology.SITE_ORDER, "products": config.PRODUCT_IDS},
        "note": "one model spans equipment topology AND product; product enters as attribute",
    }


def run_ablation(raw_features, process):
    """Add temperature-signal harmonization steps cumulatively and measure raw A -> B transfer.

    Isolated to the temperature pathway (temperature faults + healthy) so each step's
    contribution is visible; actuator/gravity signals are handled by the full contract.
    """
    temp_faults = ["HEALTHY"] + [
        fault for fault, meta in config.ANOMALIES.items() if meta.get("signal") == "temperature"
    ]
    setpoints = {p: v["ideal_temp_c"] for p, v in config.PRODUCTS.items()}
    df = raw_features.sort_values(["site_id", "batch_id", "elapsed_step"]).reset_index(drop=True)
    df["temp_c"] = np.where(
        df["temperature_unit"] == "F", (df["raw_temp"] - 32.0) / 1.8, df["raw_temp"]
    )
    df["setpoint"] = df["product"].map(setpoints)
    df["temp_err"] = df["temp_c"] - df["setpoint"]
    df["temp_c_rate"] = (
        df.groupby(["site_id", "batch_id"], sort=False)["temp_c"].diff().fillna(0.0)
        / config.SAMPLE_INTERVAL_MINUTES
    )
    variants = {
        "native": ["raw_temp", "raw_temp_rate"],
        "+unit_convert": ["temp_c", "temp_c_rate"],
        "+product_setpoint": ["temp_err", "temp_c_rate"],
    }
    train = df[(df["site_id"] == "Topology_A") & training_mask(df)]
    test = df[
        (df["site_id"] == "Topology_B")
        & evaluation_mask(df)
        & df["anomaly_class"].isin(temp_faults)
    ].reset_index(drop=True)
    y_true = ground_truth(test)
    steps = {}
    for name, feats in variants.items():
        prediction = predict(fit_model(train, feats), test, feats)
        metrics = calculate_metrics(y_true, prediction)
        steps[name] = {"macro_f1": metrics["macro_f1"], "fpr": metrics["fpr"]}

    # Peak of cumulative result: full canonical process contract
    p_features = topology_features()
    p_train = process[(process["site_id"] == "Topology_A") & training_mask(process)]
    p_test = process[
        (process["site_id"] == "Topology_B")
        & evaluation_mask(process)
        & process["anomaly_class"].isin(temp_faults)
    ].reset_index(drop=True)
    canon = calculate_metrics(
        ground_truth(p_test), predict(fit_model(p_train, p_features), p_test, p_features)
    )
    steps["+full_canonical"] = {"macro_f1": canon["macro_f1"], "fpr": canon["fpr"]}
    return {
        "transfer": "raw A -> B, temperature signal (train A, test B)",
        "steps": steps,
        "note": "cumulative harmonization of the temperature pathway; peak is the process contract",
    }


def run_calibration(process, features, k_values=(0, 1, 2, 3)):
    """Few-shot local calibration for the unseen topology C."""
    train_ab = process[
        process["site_id"].isin(["Topology_A", "Topology_B"]) & training_mask(process)
    ]
    healthy_c = process[
        (process["site_id"] == "Topology_C")
        & (process["anomaly_class"] == "HEALTHY")
        & (process["split"] == "train")
    ]
    c_runs = list(dict.fromkeys(healthy_c["run_id"]))
    c_test = process[(process["site_id"] == "Topology_C") & evaluation_mask(process)].reset_index(drop=True)
    y_true = ground_truth(c_test)
    curve = []
    for k in k_values:
        extra = healthy_c[healthy_c["run_id"].isin(c_runs[:k])]
        train = pd.concat([train_ab, extra], ignore_index=True)
        prediction = predict(fit_model(train, features), c_test, features)
        metrics = calculate_metrics(y_true, prediction)
        curve.append(
            {
                "k_healthy_c_batches": k,
                "macro_f1": metrics["macro_f1"],
                "fpr": metrics["fpr"],
            }
        )
    return {"unseen_site": "Topology_C", "curve": curve, "note": "how much local calibration unseen C needs"}


def run_genealogy(process, global_model, features):
    """Blend-lot (many-to-one) detection the asset hierarchy cannot express."""
    genealogy = pd.read_csv("data/topology_blend_genealogy.csv")
    site_process = process[process["site_id"] == "Topology_B"]
    run_flag = {}
    for run_id, run_df in site_process.groupby("run_id", sort=False):
        run_df = run_df.reset_index(drop=True)
        prediction = predict(global_model, run_df, features)
        eligible = run_df["elapsed_step"].to_numpy() >= config.ANOMALY_START_STEP
        rate = float(prediction[eligible].mean()) if eligible.any() else float(prediction.mean())
        run_flag[run_id] = int(rate > 0.2)

    blend_true = []
    blend_pred = []
    for _, lot in genealogy.groupby("blend_lot_id", sort=False):
        parents = lot["parent_run_id"].tolist()
        blend_pred.append(max(run_flag.get(parent, 0) for parent in parents))
        blend_true.append(int(lot["blend_truth_anomaly"].max()))
    metrics = calculate_metrics(np.array(blend_true), np.array(blend_pred))
    return {
        "level": "blend_lot",
        "blend_lots": len(blend_true),
        "metrics": {key: metrics[key] for key in ["precision", "recall", "f1", "macro_f1"]},
        "support": metrics["support"],
        "note": "run flagged if >20% of post-injection steps are anomalous; blend flagged if any parent flagged",
    }


def build_fault_taxonomy(global_metrics):
    """Per-fault detection of the global model, tagged with the carrying signal."""
    scenario_metrics = global_metrics["Topology_B"]["by_scenario"]
    taxonomy = {}
    for fault, meta in config.ANOMALIES.items():
        if fault == "HEALTHY":
            continue
        scenario = scenario_metrics.get(fault, {})
        taxonomy[fault] = {
            "carrying_signal": meta.get("signal"),
            "recall": scenario.get("recall"),
            "f1": scenario.get("f1"),
            "description": meta.get("description"),
        }
    return taxonomy


def run_robustness_sweep(features):
    """Multi-seed Monte Carlo across algorithms: headline arms as mean +/- std."""
    algorithms = list(config.MODEL_REGISTRY)
    arms = ["raw_asset_A_to_B", "process_global_to_B", "process_global_to_C"]
    samples = {algo: {arm: {"macro_f1": [], "fpr": []} for arm in arms} for algo in algorithms}

    for seed in config.MONTE_CARLO_SEEDS:
        process_s, raw_s = topology.generate_frames(seed, config.MC_BATCHES_PER_CLASS)
        process_s = add_topology_features(process_s)
        raw_s = add_raw_features(raw_s)
        raw_train = raw_s[(raw_s["site_id"] == "Topology_A") & training_mask(raw_s)]
        raw_test = raw_s[(raw_s["site_id"] == "Topology_B") & evaluation_mask(raw_s)].reset_index(drop=True)
        raw_y = ground_truth(raw_test)
        proc_train = process_s[
            process_s["site_id"].isin(["Topology_A", "Topology_B"]) & training_mask(process_s)
        ]
        proc_b = process_s[(process_s["site_id"] == "Topology_B") & evaluation_mask(process_s)].reset_index(drop=True)
        proc_c = process_s[(process_s["site_id"] == "Topology_C") & evaluation_mask(process_s)].reset_index(drop=True)
        y_b = ground_truth(proc_b)
        y_c = ground_truth(proc_c)
        raw_features_list = raw_asset_features()
        for algo in algorithms:
            raw_metrics = calculate_metrics(
                raw_y, predict(fit_model(raw_train, raw_features_list, algo), raw_test, raw_features_list)
            )
            global_bundle = fit_model(proc_train, features, algo)
            b_metrics = calculate_metrics(y_b, predict(global_bundle, proc_b, features))
            c_metrics = calculate_metrics(y_c, predict(global_bundle, proc_c, features))
            for arm, metrics in zip(arms, [raw_metrics, b_metrics, c_metrics]):
                samples[algo][arm]["macro_f1"].append(metrics["macro_f1"])
                samples[algo][arm]["fpr"].append(metrics["fpr"])

    def summarize(values):
        array = np.asarray(values, dtype=float)
        return {"mean": float(array.mean()), "std": float(array.std()), "n": int(array.size)}

    summary = {
        algo: {
            arm: {metric: summarize(values) for metric, values in metrics.items()}
            for arm, metrics in arms_map.items()
        }
        for algo, arms_map in samples.items()
    }
    data_layer_delta = {
        algo: float(
            np.mean(arms_map["process_global_to_B"]["macro_f1"])
            - np.mean(arms_map["raw_asset_A_to_B"]["macro_f1"])
        )
        for algo, arms_map in samples.items()
    }
    return {
        "seeds": config.MONTE_CARLO_SEEDS,
        "batches_per_class": config.MC_BATCHES_PER_CLASS,
        "algorithms": algorithms,
        "arms": arms,
        "summary": summary,
        "data_layer_delta_macro_f1": data_layer_delta,
        "note": "raw->process gain is positive for every algorithm (data-layer effect); absolute level is algorithm-dependent",
    }


def print_result(label, metrics):
    print(
        f"{label:20} macro-F1={metrics['macro_f1']:.3f}  "
        f"balanced-acc={metrics['balanced_accuracy']:.3f}  FPR={metrics['fpr']:.3f}"
    )


def save_results_for_dashboard(results):
    results = {
        "generated_at": pd.Timestamp.now(tz="UTC").isoformat(),
        **results,
    }
    os.makedirs("data", exist_ok=True)
    with open("data/results.json", "w", encoding="utf-8") as file:
        json.dump(results, file, indent=2)
    with open("data/results.js", "w", encoding="utf-8") as file:
        file.write(f"const resultsData = {json.dumps(results, indent=2)};\n")
    print("\nEvidence written to data/results.json and data/results.js")


def main():
    try:
        results = run_topology_experiment()
    except FileNotFoundError as error:
        raise SystemExit(f"Missing generated data: {error}. Run simulator.py and schemas.py first.") from error
    save_results_for_dashboard(results)


if __name__ == "__main__":
    main()
