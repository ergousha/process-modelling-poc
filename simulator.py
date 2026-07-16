# simulator.py
"""
Brewery PoC - Fiziksel ve Kimyasal Fermantasyon Simülatörü
Bira fermantasyon kinetiğini, tank ısı dengelerini ve kontrol döngülerini simüle eder.
"""

import os
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import config

# Tekrarlanabilirlik için seed ayarlama
np.random.seed(config.SEED)

def simulate_batch(tank_config, product, anomaly_type, batch_id, seed=None):
    """Simulate one fermentation batch for a given product recipe.

    Returns native-unit sensor series including multiple intra-vessel temperature
    points (median as the representative reading, max-min as intra-vessel spread).
    """
    base_seed = config.SEED if seed is None else seed
    rng = np.random.default_rng(base_seed + tank_config["seed_offset"] + batch_id)
    dt = config.SAMPLE_INTERVAL_MINUTES  # dakika cinsinden zaman adımı
    steps = config.TOTAL_STEPS

    original_gravity = product["original_gravity"]
    final_gravity = product["final_gravity"]
    ideal_temp_c = product["ideal_temp_c"]
    attenuation_scale = product["attenuation_scale"]

    batch_original_gravity = original_gravity + rng.normal(
        0, config.ORIGINAL_GRAVITY_BATCH_STD
    )
    attenuation_multiplier = attenuation_scale * max(
        0.8, rng.normal(1.0, config.ATTENUATION_RATE_BATCH_STD_PCT)
    )
    ambient_temp_c = config.AMBIENT_TEMP_C + rng.normal(0, config.AMBIENT_TEMP_BATCH_STD_C)
    temp_sensor_bias = rng.normal(0, config.TEMP_SENSOR_BIAS_STD_C)
    gravity_sensor_bias = rng.normal(0, config.GRAVITY_SENSOR_BIAS_STD)

    # Vessel-içi sıcaklık noktaları için sabit katmanlaşma ofsetleri
    n_points = config.TEMP_SENSOR_POINTS_PER_VESSEL
    point_offsets = rng.normal(0, config.ZONE_OFFSET_STD_C, size=n_points)
    drift_point = int(rng.integers(0, n_points))  # SENSOR_DRIFT hangi noktayı vurur

    # Başlangıç Durumları
    gravity = batch_original_gravity
    last_gravity = gravity
    temp_c = product["pitch_temp_c"] + rng.normal(0, config.INITIAL_TEMP_BATCH_STD_C)
    yeast_health = 1.0
    integral_error = 0.0
    last_error = 0.0
    cooling_on = False  # Solenoid için durum değişkeni

    # Sonuçları saklama dizileri
    timestamps = []
    gravities = []
    repr_temps_c = []       # temsili (median) sıcaklık, °C
    spread_temps_c = []     # vessel-içi max-min, °C
    actuator_vals = []

    start_time = datetime(2026, 7, 1) + timedelta(days=batch_id * 10)

    for step in range(steps):
        current_time = start_time + timedelta(minutes=step * dt)
        timestamps.append(current_time)

        is_anomaly_active = (step >= config.ANOMALY_START_STEP) and (anomaly_type != "HEALTHY")

        # 1. Maya Kinetiği ve Sıcaklık Etkisi
        temp_factor = np.exp(-((temp_c - ideal_temp_c) ** 2) / (2 * (4.0 ** 2)))

        # Yüksek sıcaklık mayayı öldürür
        if temp_c > 32.0:
            death_rate = 0.0002 * (temp_c - 32.0) * dt
            yeast_health = max(0.0, yeast_health - death_rate)

        # STUCK_FERMENTATION: maya aktivitesi durur (sıcaklık normal kalır)
        fermentation_blocked = is_anomaly_active and anomaly_type == "STUCK_FERMENTATION"

        # 2. Şeker/Yoğunluk (Gravity) Azalışı
        if gravity > final_gravity and yeast_health > 0.05 and not fermentation_blocked:
            decay = (
                config.BASE_ATTENUATION_RATE
                * attenuation_multiplier
                * yeast_health
                * temp_factor
                * (gravity - final_gravity)
                * dt
            )
            decay += rng.normal(0, config.GRAVITY_NOISE_STD * 0.1)
            gravity = max(final_gravity, gravity - max(0.0, decay))

        gravities.append(gravity + gravity_sensor_bias + rng.normal(0, config.GRAVITY_NOISE_STD))

        # 3. Termal Denge
        gravity_drop_rate = max(0.0, (last_gravity - gravity) / dt)
        last_gravity = gravity
        q_ferm = 3000.0 * gravity_drop_rate
        q_ambient = tank_config["ambient_heat_transfer"] * (ambient_temp_c - temp_c)

        # Kontrolör ve Aktüatör Modellemesi
        actuator_val = 0.0
        if is_anomaly_active and anomaly_type == "OVERHEATING":
            actuator_val = 0.0
        elif is_anomaly_active and anomaly_type == "COLD_CRASH":
            actuator_val = 100.0 if tank_config["actuator_type"] == "analog" else 1.0
        else:
            if tank_config["actuator_type"] == "analog":
                error = temp_c - ideal_temp_c
                integral_error += error * dt
                derivative_error = (error - last_error) / dt
                last_error = error
                pid_out = (
                    tank_config["pid_kp"] * error
                    + tank_config["pid_ki"] * integral_error
                    + tank_config["pid_kd"] * derivative_error
                )
                actuator_val = np.clip(pid_out, 0.0, 100.0)
            else:
                temp_f = temp_c * 1.8 + 32.0
                ideal_temp_f = ideal_temp_c * 1.8 + 32.0
                if temp_f > (ideal_temp_f + tank_config["hysteresis_band"]):
                    cooling_on = True
                elif temp_f < (ideal_temp_f - tank_config["hysteresis_band"]):
                    cooling_on = False
                actuator_val = 1.0 if cooling_on else 0.0

        norm_cooling_input = (
            (actuator_val / 100.0) if tank_config["actuator_type"] == "analog" else actuator_val
        )
        cooling_headroom = np.clip(
            (temp_c - config.GLYCOL_SUPPLY_TEMP_C) / (ideal_temp_c - config.GLYCOL_SUPPLY_TEMP_C),
            0.0,
            1.0,
        )
        q_cooling = norm_cooling_input * tank_config["cooling_capacity"] * cooling_headroom

        dT_dt = (q_ferm + q_ambient - q_cooling) / (tank_config["thermal_mass"] / 100.0)
        temp_c += dT_dt * dt

        # Vessel-içi çok-noktalı ölçüm
        points = temp_c + point_offsets + temp_sensor_bias
        points = points + rng.normal(0, config.TEMP_NOISE_STD_C, size=n_points)
        if is_anomaly_active and anomaly_type == "SENSOR_DRIFT":
            elapsed_h = (step - config.ANOMALY_START_STEP) * dt / 60.0
            points[drift_point] += config.SENSOR_DRIFT_C_PER_HOUR * elapsed_h

        repr_temps_c.append(float(np.median(points)))       # tek kayan sensöre dayanıklı
        spread_temps_c.append(float(points.max() - points.min()))
        actuator_vals.append(actuator_val)

    df = pd.DataFrame(
        {
            "timestamp": timestamps,
            "batch_id": batch_id,
            "product": product["_id"],
            "anomaly_class": anomaly_type,
        }
    )

    unit = tank_config["temp_unit"]
    if unit == "C":
        df[tank_config["tag_temp"]] = repr_temps_c
        df[tank_config["tag_temp"] + ".spread"] = spread_temps_c
    else:
        df[tank_config["tag_temp"]] = [t * 1.8 + 32.0 for t in repr_temps_c]
        df[tank_config["tag_temp"] + ".spread"] = [s * 1.8 for s in spread_temps_c]

    df[tank_config["tag_actuator"]] = actuator_vals
    df["raw_gravity"] = gravities
    return df

def simulate_conditioning_batch(tank_config, product, anomaly_type, batch_id, seed=None):
    """Simulate one maturation batch in a conditioning (Brite) tank.

    This is a DIFFERENT equipment type than the fermenter. It reports a different
    native signal set — conditioning temperature, tank head pressure (carbonation)
    and a diacetyl/VDK quality variable — none of which exist in the fermenter's raw
    schema. Two conditioning-only faults live here: DIACETYL_STALL (VDK fails to
    reduce; carried only by the VDK signal) and PRESSURE_LOSS (head pressure leaks;
    carried only by pressure). A fermenter-scoped model has no feature that responds
    to either.
    """
    base_seed = config.SEED if seed is None else seed
    rng = np.random.default_rng(base_seed + tank_config["seed_offset"] + batch_id + 900_000)
    dt = config.SAMPLE_INTERVAL_MINUTES
    steps = config.TOTAL_STEPS

    cond_temp_target = product["cond_temp_c"]
    pressure_target = product["pressure_setpoint_bar"]
    vdk_target = product["vdk_target_ppb"]

    vdk = product["vdk_initial_ppb"] + rng.normal(0, 2.0)
    temp_c = product["ideal_temp_c"] + config.CONDITIONING_START_TEMP_MARGIN_C + rng.normal(
        0, config.INITIAL_TEMP_BATCH_STD_C
    )
    pressure_bar = 0.2 + rng.normal(0, 0.02)
    temp_sensor_bias = rng.normal(0, config.TEMP_SENSOR_BIAS_STD_C)

    n_points = config.TEMP_SENSOR_POINTS_PER_VESSEL
    point_offsets = rng.normal(0, config.ZONE_OFFSET_STD_C, size=n_points)

    timestamps = []
    repr_temps_c = []
    spread_temps_c = []
    pressures_bar = []
    vdks = []

    start_time = datetime(2026, 7, 1) + timedelta(days=batch_id * 10)

    for step in range(steps):
        current_time = start_time + timedelta(minutes=step * dt)
        timestamps.append(current_time)
        is_anomaly_active = (step >= config.ANOMALY_START_STEP) and (anomaly_type != "HEALTHY")

        # Sıcaklık: soğuk olgunlaştırma setpoint'ine birinci mertebe yaklaşım
        temp_c += (cond_temp_target - temp_c) * (config.COOLDOWN_RATE_C_PER_MIN * dt)

        # Diacetyl (VDK) azalışı: hedefe birinci mertebe. DIACETYL_STALL tüm koşu
        # boyunca reduction'ı durdurur (rest hiç işlemeyen partiye karşılık gelir);
        # sağlıklı koşu VDK'yı hedefe indirir, stall koşusu başlangıç seviyesinde kalır.
        vdk_reduction_blocked = anomaly_type == "DIACETYL_STALL"
        if not vdk_reduction_blocked:
            vdk += -(vdk - vdk_target) * (config.VDK_REDUCTION_RATE_PER_MIN * dt)
        vdk_meas = vdk + rng.normal(0, config.VDK_NOISE_STD_PPB)

        # Basınç (karbonasyon): setpoint'e yaklaşır. PRESSURE_LOSS sızdırır.
        pressure_bar += (pressure_target - pressure_bar) * (config.PRESSURE_BUILD_RATE_PER_MIN * dt)
        if is_anomaly_active and anomaly_type == "PRESSURE_LOSS":
            pressure_bar -= 0.0009 * dt   # kararlı sızıntı
            pressure_bar = max(0.0, pressure_bar)
        pressure_meas = pressure_bar + rng.normal(0, config.PRESSURE_NOISE_STD_BAR)

        # Vessel-içi çok-noktalı sıcaklık
        points = temp_c + point_offsets + temp_sensor_bias
        points = points + rng.normal(0, config.TEMP_NOISE_STD_C, size=n_points)
        repr_temps_c.append(float(np.median(points)))
        spread_temps_c.append(float(points.max() - points.min()))
        pressures_bar.append(pressure_meas)
        vdks.append(vdk_meas)

    df = pd.DataFrame(
        {
            "timestamp": timestamps,
            "batch_id": batch_id,
            "product": product["_id"],
            "anomaly_class": anomaly_type,
        }
    )

    if tank_config["temp_unit"] == "C":
        df[tank_config["tag_cond_temp"]] = repr_temps_c
        df[tank_config["tag_cond_temp"] + ".spread"] = spread_temps_c
    else:
        df[tank_config["tag_cond_temp"]] = [t * 1.8 + 32.0 for t in repr_temps_c]
        df[tank_config["tag_cond_temp"] + ".spread"] = [s * 1.8 for s in spread_temps_c]

    if tank_config["pressure_unit"] == "psi":
        df[tank_config["tag_pressure"]] = [p * 14.5038 for p in pressures_bar]
    else:
        df[tank_config["tag_pressure"]] = pressures_bar
    df[tank_config["tag_vdk"]] = vdks
    return df


if __name__ == "__main__":
    from topology import generate_topology_dataset

    generate_topology_dataset()
