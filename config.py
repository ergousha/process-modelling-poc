# config.py
"""
Brewery PoC - Yapılandırma ve Fiziksel Parametreler
Bu dosya simülasyonun fiziksel, kimyasal ve operasyonel parametrelerini içerir.
"""

import numpy as np

# Tekrarlanabilirlik için Rastgelelik Tohumu
SEED = 42

# Zaman Parametreleri
SIM_DURATION_DAYS = 7.0
SAMPLE_INTERVAL_MINUTES = 10.0
TOTAL_STEPS = int((SIM_DURATION_DAYS * 24 * 60) / SAMPLE_INTERVAL_MINUTES)

# Kimyasal Fermantasyon Parametreleri (İdeal Şartlar)
ORIGINAL_GRAVITY = 1.050
FINAL_GRAVITY = 1.010
IDEAL_TEMP_C = 20.0
TEMP_TOLERANCE_C = 1.0  # [19.0, 21.0] arası ideal fermantasyon sıcaklığı
BASE_ATTENUATION_RATE = 0.0005  # Şeker tüketim hızı katsayısı
BIOMASS_GROWTH_RATE = 0.001     # Maya büyüme hızı katsayısı

# Tank Parametreleri
TANK_A_CONFIG = {
    "name": "Fabrika A (German Geteil)",
    "seed_offset": 0,
    "capacity_hl": 100.0,
    "thermal_mass": 100.0,       # Küçük termal kütle, sıcaklık hızlı değişir
    "cooling_capacity": 0.15,    # Dakika başına düşürebileceği maks sıcaklık (°C/min)
    "ambient_heat_transfer": 0.002, # Dış ortamdan ısı geçiş katsayısı
    "temp_unit": "C",
    "actuator_type": "analog",   # Oransal vana [%0 - %100]
    "tag_temp": "de.tank101.temp_pv",
    "tag_actuator": "de.tank101.cool_valve_out",
    "pid_kp": 8.0,
    "pid_ki": 0.05,
    "pid_kd": 2.0
}

TANK_B_CONFIG = {
    "name": "Fabrika B (US Retrofit)",
    "seed_offset": 10_000,
    "capacity_hl": 250.0,
    "thermal_mass": 280.0,       # Büyük termal kütle, yavaş tepki verir (atalet yüksek)
    "cooling_capacity": 0.08,    # Tek ceketli olduğu için soğutma gücü daha zayıf
    "ambient_heat_transfer": 0.001,
    "temp_unit": "F",
    "actuator_type": "solenoid", # Aç/Kapa Solenoid vana [0 veya 1]
    "tag_temp": "us.tank_b.temp_f",
    "tag_actuator": "us.tank_b.solenoid_status",
    "hysteresis_band": 0.5       # Aç/kapa için sıcaklık toleransı (Fahrenheit olarak)
}

TANK_C_CONFIG = {
    "name": "Fabrika C (Nordic Compact)",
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

# Üç farklı sahanın fermantasyon koşusu: farklı toplam hacim, farklı ekipman
# topolojisi, farklı birim ve aktüatör. Proses sözleşmesi bu üç sahayı
# hacimden bağımsız (intensive) feature'larla karşılaştırılabilir kılar.
TOPOLOGY_SITE_CONFIGS = {
    "Topology_A": {
        "name": "Tek 200 HL Fermentör",
        "topology": "single_vessel",
        "vessel_count": 1,
        "vessel_capacity_hl": 200.0,   # Toplam 200 HL
        "tank_template": "A",
        "shared_cooling": False,
    },
    "Topology_B": {
        "name": "Paralel 4 x 100 HL Fermentör",
        "topology": "parallel_vessels",
        "vessel_count": 4,
        "vessel_capacity_hl": 100.0,   # Toplam 400 HL
        "tank_template": "B",
        "shared_cooling": False,
    },
    "Topology_C": {
        "name": "2 x 150 HL + Ortak Glikol Utility",
        "topology": "parallel_shared_utility",
        "vessel_count": 2,
        "vessel_capacity_hl": 150.0,   # Toplam 300 HL
        "tank_template": "C",
        "shared_cooling": True,
    },
}

# Sahaların toplam aktif hacimleri kasıtlı olarak farklıdır (200 / 400 / 300 HL).
# Ham asset tag'leri mutlak ölçek ve birim taşıdığı için sahalar arası
# karşılaştırılamaz; proses sözleşmesinin intensive feature'ları ise sabittir.
TOPOLOGY_SITE_VOLUMES_HL = {
    site_id: site["vessel_count"] * site["vessel_capacity_hl"]
    for site_id, site in TOPOLOGY_SITE_CONFIGS.items()
}

# Çevre Koşulları
AMBIENT_TEMP_C = 25.0  # Fabrika içi sıcaklık (fermantasyon tankının soğutulması gerekir)
GLYCOL_SUPPLY_TEMP_C = -2.0  # Soğutma bu yaklaşım sıcaklığının altına ürün taşıyamaz

# Gürültü Katsayıları (Ölçüm Hataları)
TEMP_NOISE_STD_C = 0.1
GRAVITY_NOISE_STD = 0.0002

# Batch-Arası Doğal Varyasyon (tekrarlanabilir Monte Carlo parametreleri)
INITIAL_TEMP_BATCH_STD_C = 0.25
ORIGINAL_GRAVITY_BATCH_STD = 0.0008
ATTENUATION_RATE_BATCH_STD_PCT = 0.06
AMBIENT_TEMP_BATCH_STD_C = 0.5
TEMP_SENSOR_BIAS_STD_C = 0.05
GRAVITY_SENSOR_BIAS_STD = 0.0001
NUM_BATCHES_PER_CLASS = 10

# Anomali Senaryoları Konfigürasyonu
ANOMALY_START_STEP = int(TOTAL_STEPS * 0.3)  # Yaklaşık 2. gün (fermantasyonun en aktif dönemi)

ANOMALIES = {
    "HEALTHY": {"type": "none"},
    "OVERHEATING": {
        "type": "cooling_failure",
        "description": "Soğutma vanası kapalı takılı kaldı, maya aşırı ısındı ve öldü.",
        "signal": "temperature",
    },
    "COLD_CRASH": {
        "type": "cooling_stuck_open",
        "description": "Soğutma vanası %100 açık takılı kaldı, sıcaklık düştü, maya uykuya geçti.",
        "signal": "temperature",
    },
    "STUCK_FERMENTATION": {
        "type": "attenuation_stall",
        "description": "Maya aktivitesi durdu; sıcaklık kontrol altında ama gravity düşmüyor.",
        "signal": "gravity",  # Sadece gravity feature'ları yakalar; sıcaklık normal görünür
    },
    "SENSOR_DRIFT": {
        "type": "sensor_drift",
        "description": "Tek bir sıcaklık ölçüm noktası kayıyor; vessel ortalaması normal, spread bozuluyor.",
        "signal": "intra_vessel_spread",  # Sadece vessel-içi spread yakalar
    },
}

# Sınıflandırma için kanonik anomali sırası (ham vs proses karşılaştırmalarında sabit)
ANOMALY_CLASSES = list(ANOMALIES.keys())

# ---------------------------------------------------------------------------
# ÜRÜN / REÇETE BOYUTU (SKU = anahtar değil, değişebilir öznitelik)
# Aynı proses (fermantasyon) farklı ürün profilleriyle koşabilir. "Normal"
# davranış ürün-koşulludur; sözleşme ürünü bir öznitelik olarak taşır.
# ---------------------------------------------------------------------------
PRODUCTS = {
    "Pilsner": {
        "original_gravity": 1.048,
        "final_gravity": 1.010,
        "ideal_temp_c": 12.0,     # Soğuk lager fermantasyonu
        "pitch_temp_c": 10.0,
        "attenuation_scale": 1.00,
    },
    "Ale": {
        "original_gravity": 1.056,
        "final_gravity": 1.014,
        "ideal_temp_c": 20.0,     # Sıcak ale fermantasyonu
        "pitch_temp_c": 18.0,
        "attenuation_scale": 1.15,
    },
}
PRODUCT_IDS = list(PRODUCTS.keys())

# ---------------------------------------------------------------------------
# VESSEL-İÇİ ÇOK-ZONE GRANÜLARITE
# Gerçek fermantasyon tankı birden çok sıcaklık ölçüm noktası + soğutma bölgesi
# içerir. Vessel-mean tek bir bölge arızasını maskeleyebilir; vessel-içi spread
# yakalar.
# ---------------------------------------------------------------------------
TEMP_SENSOR_POINTS_PER_VESSEL = 3          # üst / orta / alt gibi
ZONE_OFFSET_STD_C = 0.15                    # normal katmanlaşma (stratification) gürültüsü
SENSOR_DRIFT_C_PER_HOUR = 0.9              # SENSOR_DRIFT arızasında tek noktanın kayma hızı

# ---------------------------------------------------------------------------
# İKİNCİ EKİPMAN TİPİ — CONDITIONING (OLGUNLAŞTIRMA) AŞAMASI
# Bir proses koşusu tek ekipman tipiyle sınırlı değildir. Fermantasyondan sonra
# ürün, farklı bir ekipman tipinde (Brite/conditioning tankı) olgunlaştırılır.
# Bu tankın ölçtüğü sinyaller fermentörden yapısal olarak FARKLIDIR: sıcaklık +
# tank basıncı (karbonasyon) + diacetyl (VDK) kalite değişkeni. Fermentörün ham
# şemasında (sıcaklık/vana/gravity) bu sinyaller HİÇ YOKTUR. Dolayısıyla koşuyu
# baştan sona kapsayan tek analitik birim ProcessRun'dır; ekipman-tipi başına
# ayrı asset satırları aynı model uzayına istiflenemez (ölçülemez grain).
# ---------------------------------------------------------------------------
FERMENTER_ROLE = "Fermenter"
CONDITIONING_ROLE = "ConditioningTank"
EQUIPMENT_TYPES = [FERMENTER_ROLE, CONDITIONING_ROLE]

# Conditioning aşaması da farklı ekipman kompozisyonu, birim ve basınç birimiyle
# koşar (arbitrary composition ikinci ekipman tipinde de geçerli).
CONDITIONING_SITE_CONFIGS = {
    "Topology_A": {
        "vessel_count": 1,
        "vessel_capacity_hl": 200.0,   # 200 HL, fermantasyonla aynı ürün hacmi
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

# Conditioning fiziği: soğuk olgunlaştırma sıcaklığı, hedef karbonasyon basıncı
# ve başlangıç diacetyl (VDK) seviyesi ürün-koşulludur.
CONDITIONING_PRODUCT_PARAMS = {
    "Pilsner": {
        "cond_temp_c": 0.5,        # soğuk lager olgunlaştırması
        "pressure_setpoint_bar": 1.3,
        "vdk_initial_ppb": 130.0,
        "vdk_target_ppb": 20.0,
    },
    "Ale": {
        "cond_temp_c": 4.0,        # daha ılık ale koşullandırması
        "pressure_setpoint_bar": 1.1,
        "vdk_initial_ppb": 110.0,
        "vdk_target_ppb": 25.0,
    },
}

CONDITIONING_START_TEMP_MARGIN_C = 2.0   # ürün fermantasyon setpoint'inin biraz üstünden başlar
COOLDOWN_RATE_C_PER_MIN = 0.02           # olgunlaştırma soğutma hızı
PRESSURE_BUILD_RATE_PER_MIN = 0.0015     # bar/dk karbonasyon artışı
VDK_REDUCTION_RATE_PER_MIN = 0.00039     # sağlıklı diacetyl reduction hızı (koşu boyunca hedefe iner)
VDK_REST_TEMP_C = 12.0                   # diacetyl rest'in etkili olduğu sıcaklık ölçeği
PRESSURE_NOISE_STD_BAR = 0.01
VDK_NOISE_STD_PPB = 1.2

CONDITIONING_ANOMALIES = {
    "HEALTHY": {"type": "none", "signal": None},
    "DIACETYL_STALL": {
        "type": "vdk_stall",
        "description": "Diacetyl rest atlandı/erken soğutuldu; VDK yüksek takılı kaldı.",
        "signal": "diacetyl",   # yalnız VDK feature'ı yakalar; fermentör şemasında bu sinyal YOK
    },
    "PRESSURE_LOSS": {
        "type": "pressure_leak",
        "description": "Tank basıncı sızdırıyor; karbonasyon setpoint'e ulaşamıyor.",
        "signal": "pressure",   # yalnız basınç feature'ı yakalar; fermentör şemasında YOK
    },
}
CONDITIONING_CLASSES = list(CONDITIONING_ANOMALIES.keys())

# ---------------------------------------------------------------------------
# MODEL KAYIT DEFTERİ — aynı veri katmanı, farklı algoritma (algoritma-bağımsızlık)
# ---------------------------------------------------------------------------
MODEL_REGISTRY = {
    "OneClassSVM": {"kernel": "rbf", "gamma": "scale", "nu": 0.01},
    "IsolationForest": {"n_estimators": 200, "contamination": 0.05},
}

# ---------------------------------------------------------------------------
# ÇOK-SEED MONTE CARLO — dağılımsal sonuçlar (tek sayı değil, ortalama ± std)
# ---------------------------------------------------------------------------
MONTE_CARLO_SEEDS = [42, 7, 13, 23, 71, 101]
MC_BATCHES_PER_CLASS = 8   # Sweep'te runtime'ı sınırlamak için azaltılmış batch sayısı

# ---------------------------------------------------------------------------
# KÜRATÖRLÜ MÜHENDİSLİK ÖZNİTELİKLERİ
# Ham varlık kaydı yalnız kimlik/topoloji taşır; hacim/birim/termal parametreler
# varlık modelinde YOKTUR ve sözleşme katmanında küratörlükle tanımlanır.
# Bu ayrım aşağıdaki alanların "raw registry" dışında tutulmasıyla temsil edilir.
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
