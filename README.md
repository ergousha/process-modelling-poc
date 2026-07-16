# Brewery PoC: Ekipman Topolojisinden Proses Koşusuna

Bu PoC, bira üretimini **iki eksende heterojen** bir deneyle modeller ve tek bir mimari hipotezi test eder: analitik birim ekipmandan bağımsız bir **proses koşusu** (`ProcessRun`) olduğunda, ekipman değişse bile anomali tespiti tutarlı kalır mı?

İki heterojenlik ekseni:

1. **Aynı ekipman tipi, farklı topoloji.** Fermantasyon üç sahada farklı ekipman sayısı, birim ve ölçekle koşar:
   - **Topology A:** 1 x 200 HL fermentör, analog vana, °C.
   - **Topology B:** paralel 4 x 100 HL fermentör, tank başına aç/kapa solenoid, °F.
   - **Topology C:** 2 x 150 HL fermentör + yalnız toplamda ölçülen ortak glikol utility'si, analog vana, °C.
2. **Farklı ekipman tipleri, tek koşu.** Koşu fermentörde bitmez; ürün **farklı bir ekipman tipinde** (conditioning / Brite tankı) olgunlaşır. Bu tankın ölçüm şeması fermentörünkinden **ayrıktır** (sıcaklık + tank basıncı + diacetyl/VDK) ve iki arıza yalnız bu ekipmanda yaşar. Conditioning aşaması da farklı tank sayısı (1/2/1), birim (°C/°F) ve basınç birimi (bar/psi) ile koşar.

İkinci eksen tayin edicidir: tek ekipman tipinde "asset tarafında da agregasyon yapılır" itirazı en güçlü halindedir. Farklı ekipman tipleri devreye girdiğinde koşuyu baştan sona kapsayan **tek analitik birim** proses sözleşmesidir — çünkü ekipman-tipi başına asset satırları ayrık feature uzaylarına sahiptir ve tek modele istiflenemez.

Veri sentetiktir. Sonuçlar saha etkinliği iddiası değil, mimari hipotezin sabit `SEED=42` ile kontrollü kanıtıdır: algoritma, hiperparametre ve seed sabitken tek değişen **veri katmanıdır** (ham asset vs kanonik proses).

## Yönetici Özeti

### Eksen 1 — Fermantasyon (aynı ekipman tipi, farklı topoloji)

| Deney kolu | Veri katmanı | Değerlendirme | Macro-F1 | Sağlıklı FPR |
|---|---|---|---:|---:|
| **Ham asset modeli (A ile eğitildi)** | Ham °C | A → A (ev sahası) | %85,0 | %2,4 |
| **Ham asset modeli (A ile eğitildi)** | Ham °F | **A → B (saha transferi)** | **%35,9** | **%100,0** |
| Kanonik proses modeli (yalnız A) | Kanonik | A → B | %74,0 | %35,9 |
| **Kanonik global proses (A+B)** | Kanonik | **A+B → B** | **%96,6** | **%2,5** |
| Aynı global model, görülmemiş topoloji | Kanonik | A+B → C | %93,4 | %11,8 |
| Asset-local model (kontrol) | Kanonik | Her topoloji kendi modeli | %85–96 | %3–10 |

**Tek değişken veri katmanıdır**: aynı `OneClassSVM`, aynı hiperparametreler, aynı seed. Ham asset modeli A'nın ham °C şemasında güçlü (%85), fakat B'nin ham °F/solenoid şemasına naif kolon hizasıyla uygulanınca %100 FPR ile çöker. Aynı model kanonik proses sözleşmesinde eğitildiğinde A+B → B'de %96,6'ya çıkar; görülmemiş C'de çalışır ama %11,8 FPR ile yerel kalibrasyon ister.

### Eksen 2 — Conditioning (farklı ekipman tipi, tek koşu)

| Kanıt | Sonuç |
|---|---|
| Conditioning ProcessRun modeli (tek global A+B) | macro-F1 %88,9 / %89,2 / %89,0 (A / B / C) |
| `DIACETYL_STALL` recall (taşıyan sinyal: VDK) | **%100** |
| `PRESSURE_LOSS` recall (taşıyan sinyal: basınç) | **%99** |
| Fermentör ham şeması bu arızaları görebilir mi? | **Hayır — şemalar ayrık (disjoint)** |
| Tanım tekrarı (asset vs proses, çok-tip) | **6 adaptör → 1 agregatör** |

Aynı algoritma ve holdout ile tek global model üç conditioning topolojisinde de çalışır. İki conditioning-özel arıza yalnız fermentör tag'lerinde **hiç bulunmayan** sinyallerde (VDK, basınç) yaşadığı için fermentöre bağlı bir asset modelinin yanıt verecek feature'ı yoktur — yapısal körlük.

## İki eksen neden birlikte gerekli?

**Eksen 1** hipotezin çekirdeğini izole eder (fark algoritmadan değil veri katmanından gelir) ve rakibin en güçlü olduğu zeminde test eder: tek ekipman tipinde asset-side agregasyon en makul görünür. **Eksen 2** ise argümanı derece farkından cins farkına taşır:

- Tek ekipman tipinde per-asset modelleme "3-vessel'lı koşu = 3 satır" istifleme sorunu yaratır; satırlar **aynı** feature uzayındadır, sorun yalnızca birleştirmedir.
- Farklı ekipman tiplerinde fermentör satırı (`temp/valve/gravity`) ile conditioning satırı (`cond_temp/pressure/vdk`) **ölçülemez derecede farklıdır**: ortak ölçüm kolonu yoktur (manifest: `cross_equipment.raw_schemas_disjoint = true`). Bu iki satır türü tek modele istiflenemez. Koşuyu baştan sona kapsayan tek birim `ProcessRun`'dır.

Yani "sadece agregasyon yap" itirazı ikinci ekipman tipiyle kendiliğinden tutunamaz: conditioning arızasını yakalamak için gereken sinyal fermentör asset uzayında **yok**.

## Dönüşüm ≠ Sözleşme

En sık ve en haklı görünen eleştiri şudur:

> "Asset bazlı modellemede de birim dönüşümü, agregasyon veya doğrudan mapping yapılabilir. Öyleyse proses bazlı modelleme gereksiz değil mi?"

Bu eleştiri **dönüşümü** (transformation) **sözleşmeyle** (contract) karıştırır. PoC ikisini kasıtlı ayırır.

**1. Dönüşüm asset tarafında da yapılabilir — PoC bunu ispatlar, aksini iddia etmez.** `°F → °C`, hacim-ağırlıklı ortalama, `solenoid 0/1 → soğutma talebi` ve çok-vessel agregasyonu proses modellemesine özgü değildir. PoC bunu adil kontrol olarak gösterir: her topoloji için ayrı yazılmış üç asset adaptörü, genel proses agregatörüyle **3/3 topolojide `np.allclose` düzeyinde sayısal olarak özdeş** kanonik çıktı üretir (`manifest.canonical_outputs_numerically_equal`). Dönüşüm yeteneği ayrımın konusu **değildir**.

**2. Sözleşme, dönüşümün sonucu değil; onu yöneten karardır.** Dönüşüm bir mekanizmadır ("bu sayıyı nasıl hesaplarım?"). Sözleşme üç karardır:

- **Analitik birim (grain).** "Agregasyon yapabilirim" demek analiz satırının ne olduğunu söylemez. Ampirik kanıt: kanonik feature adları özdeş olmasına rağmen **yalnız A ile eğitilen model B'de %74,0 macro-F1, %35,9 FPR** verir; değer, B'nin normal davranışını **aynı analiz uzayına** koyup çoklu-topoloji eğitimini mümkün kılan ortak birimdedir (A+B → B = %96,6). Eksen 2 bu argümanı en uç noktasına taşır: farklı ekipman tiplerinde grain **tek mümkün** birimdir.
- **Tek yerde sahiplik — N×M patlamasına karşı.** Asset-side mapping'te "proses sıcaklığı"nın tanımı her adaptöre kopyalanır. Fark tekrar sayısıdır: 3 topoloji × 2 ekipman tipi → **6 asset adaptörü** vs **1 genel rol-tabanlı agregatör** (`ownership_cost.multi_type_reuse_ratio = 6`).
- **Provenance ve kalite bayrakları.** Sözleşme değerin ne kadar güvenilir olduğunu da taşır: `measurement_coverage_pct`, `utility_scope`, `allocation_to_equipment_available`. Topology C'nin ortak glikol utility'si tek tek vessel'lara tahsis **edilemez**; sözleşme bunu bayrakla işaretler ve kaynakta olmayan granülariteyi uydurmaz.

**3. Sonuç: asset-side agregasyon bir çürütme değil, bir uygulamadır.** Disiplinli bir asset-side harmonizasyon (ortak kanonik birim + değişmez feature semantiği + rol-tabanlı şema + tek tanımın yeniden kullanımı) hedefliyorsa, o kişi proses modelini farklı bir isimle **zaten inşa etmiştir**. Gerçek ayrım "asset vs proses aracı" değil, **yerel/asset-özel semantik** ile **paylaşımlı/proses semantiği** arasındadır.

**4. Ayrımın daraldığı sınırlar (dürüstçe).**

- **Küçük, statik filo:** bir-iki asset hiç değişmiyorsa yeniden-kullanım argümanı zayıflar.
- **Aşırı agregasyon riski:** hacim-ağırlıklı ortalama tek bir sıcak vessel'ı maskeleyebilir; PoC bu yüzden `spread` feature'larını kasıtlı tutar. Aynı ilke conditioning'de de geçerli — `DIACETYL_STALL` paralel topolojide yalnız `diacetyl_spread_ppb` ile yakalanır.
- **Sözleşme fizik öğrenmez:** ortak birim, yerel normal davranışı öğrenme ihtiyacını silmez — görülmemiş C hâlâ kalibrasyon ister (%11,8 FPR).

## PoC'nin Dayandığı Alan Gerçekliği

**Varlık hiyerarşisi ne kaydeder, ne kaydetmez.** Endüstriyel model tipik olarak katı bir ISA-95 fiziksel ağacıdır (`Site → Area → ProcessCell → WorkUnit → Unit`); ağırlığı en alttaki ölçüm/vana düğümlerindedir. Bu ağaç "hangi ekipman nerede?" sorusunu yanıtlar, ama **Batch/Recipe/SKU/ProcessSegment** tipi bir varlık içermez. Şu soruları yapısal olarak yanıtlayamaz: "X lotu hangi tank ailesinde koştu?", "bu koşu ne zaman başladı, hangi üründü?", "aynı ürünü farklı ekipman kompozisyonunda nasıl karşılaştırırım?". Koşu/ürün grain'i ve soy-zinciri varlık modelinden **türetilemez; ayrı bir eksen olarak eklenir** — bu eksen proses sözleşmesidir.

Ayrıca vessel düğümleri tipik olarak yalnız kimlik/konum taşır; **termal kütle, soğutma/soğuk kapasitesi, hacim, birim gibi mühendislik parametreleri varlık modelinde yoktur** ve küratörlükle tanımlanmalıdır (bkz. `asset_registry_raw.csv` vs `curated_engineering_attributes.csv`). Değer katan mühendislik tam da sözleşme katmanındadır.

**Çok-tipli ve aşama-bağımlı gerçeklik.** Aynı proses adımı köklü biçimde farklı ekipmana eşlenebilir (açık fermantasyon ↔ fermantasyon+olgunlaştırmayı tek gövdede yapan uni-tank). Kimlik aşamalar arasında dönüşür: fermantasyondaki taban ürün, harmanlama/dozajla son ürüne ayrışır; paketlemedeki SKU fermantasyon koşusuyla aynı değildir. Olgunlaştırma tankı **birden çok fermantasyon batch'ini** bir arada tutabilir (çok-bire). Sonuç: modelin anahtarı "SKU" olamaz; anahtar, aşamalar arası bağ taşıyan bir **proses-koşu kimliğidir**; reçete/SKU/material bunun değişebilir öznitelikleridir. Bu PoC, fermantasyon + conditioning aşamasını ve blend genealogy'yi modelleyerek bu gerçekliği **iddia değil, kanıt** düzeyine taşır.

## Deney Tasarımı

### Kontrollü koşu

Her batch yedi gün boyunca 10 dakikalık aralıklarla **1008 gözlem** olarak simüle edilir. Her (ürün, sınıf) için 10 batch vardır (ilk 7 train, 3 test); her vessel çok-noktalı sıcaklık raporlar (median temsili + vessel-içi spread). Ürün bir anahtar değil, sözleşmenin taşıdığı bir özniteliktir (Pilsner 12 °C, Ale 20 °C hedef).

**Fermantasyon arızaları** (yalnız ilk fermentöre enjekte edilir; agregasyon spread'i korumak zorundadır):

| Senaryo | Taşıyan sinyal |
|---|---|
| `HEALTHY` | — |
| `OVERHEATING` / `COLD_CRASH` | Sıcaklık (setpoint hatası) |
| `STUCK_FERMENTATION` | Gravity (yalnız gravity feature'ları yakalar) |
| `SENSOR_DRIFT` | Vessel-içi spread (median değişmez) |

**Conditioning arızaları** (ikinci ekipman tipi; sinyalleri fermentör şemasında yoktur):

| Senaryo | Taşıyan sinyal |
|---|---|
| `HEALTHY` | — |
| `DIACETYL_STALL` | Diacetyl (VDK yüksek takılı kalır) |
| `PRESSURE_LOSS` | Tank basıncı (karbonasyon setpoint'e ulaşamaz) |

### Üç fermantasyon topolojisi

| Boyut | Topology A | Topology B | Topology C |
|---|---|---|---|
| Fermentör bileşimi | 1 x 200 HL | 4 x 100 HL | 2 x 150 HL |
| Toplam aktif hacim | 200 HL | 400 HL | 300 HL |
| Kontrol / birim | Analog · °C | Solenoid · °F | Analog · °C |
| Utility görünürlüğü | Toplam agregat | Toplam agregat | Ortak utility ölçümü |
| Ham feature sayısı | 5 | 17 | 7 |
| Vessel utility tahsisi | Mevcut | Mevcut | **Mevcut değil** |

### Conditioning topolojisi (ikinci ekipman tipi)

| Boyut | Topology A | Topology B | Topology C |
|---|---|---|---|
| Brite tank bileşimi | 1 x 200 HL | 2 x 200 HL | 1 x 300 HL |
| Sıcaklık / basınç birimi | °C / bar | °F / psi | °C / bar |
| Ölçülen sinyaller | cond_temp, pressure, VDK | cond_temp, pressure, VDK | cond_temp, pressure, VDK |

### Topoloji-nötr proses sözleşmesi

Analiz birimi bir tank değil, `ProcessRun`'dır. Aynı hacim-ağırlıklı, rol-tabanlı agregasyon her iki ekipman tipine de uygulanır:

- **Fermentör rolü:** `process_temp_mean_c`, `process_temp_spread_c`, `intra_vessel_spread_c`, `gravity_weighted_mean`, `gravity_spread`, `cooling_intensity_c_per_min`, + `measurement_coverage_pct`, `utility_scope`, `allocation_to_equipment_available` bayrakları.
- **Conditioning rolü:** `cond_temp_mean_c`, `cond_temp_spread_c`, `intra_vessel_spread_c`, `pressure_mean_bar`, `pressure_spread_bar`, `diacetyl_ppb_mean`, `diacetyl_spread_ppb`.

Model, ürün-göreli feature'larla (`temp_setpoint_error_c`, `gravity_attenuation`, `cond_temp_setpoint_error_c`, `pressure_setpoint_error_bar`) ekipman kompozisyonundan bağımsız kalır.

## Adil Kontroller

Deney, process-centric yaklaşımı zayıf bir asset koluyla karşılaştırmaz:

- **Ham asset transfer kontrolü (ana kanıt):** aynı `OneClassSVM`, A'nın ham native şemasında (°C, valve %, mutlak soğutma) eğitilip B'nin ham şemasına (°F, solenoid, hacimle büyüyen mutlak soğutma) naif kolon hizasıyla uygulanır. A → A %85,0; A → B %35,9 / %100 FPR.
- **Asset-specific adaptör kontrolü:** her topoloji için ayrı wide-schema adaptörü, genel agregatörle 3/3 topolojide sayısal özdeş kanonik çıktı üretir. Fark dönüşüm yeteneğinde değil, **6 adaptör → 1 agregatör** sahiplik sınırındadır.
- **Model kontrolleri:** asset-local (her topoloji ayrı model), yalnız-A kanonik, A+B global kanonik, ve görülmemiş C üzerinde leave-one-topology-out.

Tüm kollarda aynı algoritma ailesi, `nu=0.01`, `gamma="scale"`, aynı feature rolleri ve aynı batch holdout kullanılır (sağlıklı batch 0–6 train, 7–9 test; anomalili batch'ler yalnız değerlendirmede).

## Zenginleştirilmiş Deney Matrisi

Aynı disiplinle eklenen kollar tek sonucu bir kanıt matrisine çevirir:

- **Ürün × topoloji.** Global model B'de her iki üründe de yüksek (Pilsner %97, Ale %96); ürün model anahtarı değil, sözleşme özniteliğidir.
- **Harmonizasyon ablasyonu (ham A → B, sıcaklık sinyali).** `native ≈ %32` → `+unit_convert ≈ %83` → `+product_setpoint ≈ %85`. **Birim çevrimi transferi açan adımdır**; sonraki adımlar rafine eder.
- **Çok-tohum × çok-algoritma.** 6 tohum × {OneClassSVM, IsolationForest}. Ham kol her algoritmada çöker; proses kol her algoritmada üstündür (`data_layer_delta_macro_f1 > 0`: OCSVM +0,61, IForest +0,22). Mutlak seviye algoritmaya bağlı; **veri-katmanı etkisi algoritmadan bağımsızdır**.
- **Few-shot kalibrasyon (görülmemiş C).** k ∈ {0,1,2,3} sağlıklı C batch'i eklendikçe C'nin FPR'ı düşer (%12 → %5).
- **Arıza taksonomisi.** Global fermantasyon modeli sıcaklık, gravity ve vessel-içi spread arızalarını ayrı sinyallerle yakalar.
- **Blend genealogy (çok-bire).** Birden çok fermantasyon koşusu tek blend lotunda birleşir; tespit blend-lot düzeyinde yapılır (macro-F1 %100, 26 lot). Varlık hiyerarşisinin yapısal olarak ifade edemediği ilişki run düzeyinde çözülür.
- **Çoklu ekipman tipi (cross-equipment).** Conditioning ProcessRun modeli üç conditioning topolojisinde ~%89; `DIACETYL_STALL` ve `PRESSURE_LOSS` yalnız fermentör şemasında bulunmayan sinyallerde yaşar ve %99–100 recall ile yakalanır. Fermentör asset modeli yapısal olarak kördür.

## Mimari Akış

```mermaid
flowchart LR
    S[Physical simulator] --> FA[Fermenter A: 1 x 200 HL, C]
    S --> FB[Fermenter B: 4 x 100 HL, F]
    S --> FC[Fermenter C: 2 x 150 HL + shared utility]
    S --> CT[Conditioning tanks: A/B/C, bar/psi, VDK]

    FA --> RAW[Raw native schema] --> RM[Raw asset A-model]
    FB -. collapses on raw B .-> RM

    FA --> EQ[Long-form equipment observations]
    FB --> EQ
    FC --> EQ
    CT --> EQ
    EQ --> AG[Generic role-based aggregator]
    AG --> PR[ProcessRun contract: Fermenter + ConditioningTank]
    PR --> GM[One A+B global model per role]
    GM -. unseen topology C .-> FC
    GM -. conditioning-only faults .-> CT
    RM --> E[Evidence, dashboard, figures]
    GM --> E
```

## Dosya Sorumlulukları

| Dosya | Sorumluluk |
|---|---|
| `config.py` | Fizik, seed, üç fermantasyon topolojisi, ikinci ekipman tipi (conditioning) ve fizik parametreleri, 2 ürün, arıza sınıfları, model kaydı, MC tohumları |
| `simulator.py` | Fermantasyon kinetiği + conditioning kinetiği (sıcaklık, basınç, VDK), çok-noktalı ölçüm |
| `topology.py` | Çoklu ekipman kayıtları, genel rol-tabanlı agregatör, üç fermantasyon adaptörü, conditioning frame/agregatör/ham katman, blend genealogy, cross-equipment manifest bulguları |
| `schemas.py` | Sözleşme üretim giriş noktası |
| `analyzer.py` | Ham transfer, kanonik modeller, ürün matrisi, ablation, kalibrasyon, genealogy, arıza taksonomisi, robustness, **cross-equipment deneyi** |
| `dashboard.html` | Yerel, etkileşimli topoloji, batch ve kanıt paneli (+ çoklu ekipman tipi bölümü) |
| `reporter.py` | Statik figürler (Figure 1–3) |
| `test_poc.py` | Fizik, sözleşme, ana iddia, zenginleştirme ve **çoklu ekipman tipi** regresyonları |
| `data/topology_contract_manifest.json` | Şema, adaptör, hacim, granülarite, sahiplik, küratör ve `cross_equipment` kanıtı |
| `data/conditioning_process_contract.csv` | İkinci ekipman tipi run-seviyesi kanonik sözleşme |
| `data/conditioning_asset_raw_features.csv` | Conditioning dürüst ham asset katmanı (fermentörle ayrık şema) |
| `data/results.json` / `results.js` | Makine-okunur metrikler ve kanıt |

## Kurulum ve Çalıştırma

Python 3.10+ önerilir.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

python simulator.py
python schemas.py
python analyzer.py
python reporter.py
python -m unittest -v
open dashboard.html
```

Dashboard doğrudan `file://` üzerinden `data/results.js` okur; sunucu gerekmez.

## Tekrarlanabilirlik ve Regresyonlar

Her batch deterministik RNG akışına sahiptir. Test paketi doğrular:

- Her fermantasyon topolojisinin 200/400/300 HL ve her run'ın 1008 nokta olması.
- Ham şemaların farklı (5/17/7 feature) ve asset/proses kanonik çıktılarının sayısal eşitliği.
- C için utility tahsisinin unavailable kalması ve C'nin A+B eğitiminden dışlanması.
- A+B eğitiminin B transferini A-only modele göre iyileştirmesi.
- Ana iddia: ham asset modelinin çökmesi, proses sözleşmesinin transfer etmesi.
- **Çoklu ekipman tipi:** ProcessRun'ın iki ekipman tipini kapsaması, ham şemaların ayrık olması, conditioning-özel arızaların proses run ile yakalanması, fermentör modelinin yapısal körlüğü ve çok-tip sahiplik oranının (6×) doğrulanması.

## Sınırlamalar

- Veri fiziksel olarak yönlendirilmiş fakat sentetiktir; gerçek tesis dağılımını kanıtlamaz.
- İki ekipman tipi (fermentör, conditioning), sınırlı arıza kümesi ve tek model ailesi vardır; gerçek OEM/historian davranışı daha geniştir.
- Conditioning tespiti conditioning-özel arızalarda güçlüdür fakat sağlıklı alarm yükü fermantasyon koluna göre daha yüksektir (~%17–20 FPR); bu, üretim öncesi eşik kalibrasyonu gereğini gösterir.
- Paralel koşularda arıza yalnız ilk vessel'a enjekte edilir; diğer kombinasyonlar test edilmemiştir.
- Eksik sensör, zaman hizalama, mapping hatası ve drift stres testine dahil değildir.
- Artifact sayısı ölçülür; mühendislik süresi, bakım maliyeti ve TCO ölçülmez.

## Savunulabilir Ana Tez

> Proses merkezli sözleşmenin değeri, asset dönüşümünü mümkün kılan tek yöntem olması değildir. Değeri, **farklı sayıda, düzende ve tipte ekipmanın** yürüttüğü aynı iş sürecini kararlı bir analiz birimi ve açık granülarite semantiği altında birleştirmesidir. Tek ekipman tipinde bu, çoklu-topoloji eğitimini ve daha az sözleşme artifact'ını mümkün kılar; farklı ekipman tipleri devreye girince proses koşusu, ayrık asset şemalarını kapsayabilen **tek mümkün analitik birim** haline gelir. Hiçbiri görülmemiş topolojide kalibrasyon ihtiyacını ortadan kaldırmaz.
