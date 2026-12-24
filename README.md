# E-Ticaret Web Loglarında Kullanıcı Davranış Analizi ve Anomali Tespiti

Retailrocket e-ticaret verisi (2,75 milyon olay, 1,76 milyon oturum) üzerinde iki soruya yanıt arayan staj projesi:

1. **Davranış analizi:** Bir oturum satın almayla sonuçlanacak mı? (Lojistik Regresyon ve GRU)
2. **Anomali tespiti:** Hangi oturumlar bot ya da olağandışı davranış gösteriyor? (Isolation Forest ve autoencoder)

Yaklaşım ayrıca iki farklı veri setinde denendi: Yoochoose (davranış) ve CSIC 2010 (anomali).

**Hazırlayan:** Aleyna Pöge, Sivas Cumhuriyet Üniversitesi, Bilgisayar Mühendisliği

![Pipeline mimarisi](gorseller/08_pipeline_mimarisi.png)

## Sonuçlar

### Satın alma tahmini

| Veri seti | Karar eşiği | Lojistik Regresyon (F1) | GRU (F1) |
|---|---|---|---|
| Retailrocket | Sabit 0.5 | **0.330** | 0.315 ± 0.013 (5 seed) |
| Retailrocket | F1-optimal | 0.347 | **0.363 ± 0.010** (5 seed) |
| Yoochoose | F1-optimal | 0.148 | **0.173** (tek çalıştırma) |

Eşik validation setinden seçildiğinde sıralama değişiyor ve GRU ortalamada öne geçiyor (5 seed üzerinden t-testi, p=0.024). Fark küçük: yalnızca seed 42 ile yapılan bootstrap karşılaştırmasında iki model arasında anlamlı fark yok.

![Model karşılaştırması](gorseller/05_model_karsilastirma.png)

### Anomali tespiti

- **CSIC 2010 (gerçek etiketli, 61.065 HTTP isteği):** ROC-AUC 0.815, Average Precision 0.746 (rastgele beklenti 0.410).
- **Retailrocket (etiketsiz):** Tekrar tekrar yüksek skor alan 10 kullanıcı öne çıktı. Bu kullanıcıların sepete ekleme içeren oturumlarının **%89,7'si** en şüpheli %1'lik dilimde; diğer kullanıcıların benzer oturumlarında bu oran **%22,5**.
- **Kararlılık:** Skor sıralaması seed'den neredeyse etkilenmiyor (Spearman 0.999), ama "ilk 30" listesi etkileniyor (ortalama örtüşme 7,5/30).

![CSIC 2010 ROC ve PR eğrileri](gorseller/06_pr_roc_egrisi_csic2010.png)

### Sınırlamalar

- GRU v8 kategori bilgisini de kullanıyor, Lojistik Regresyon kullanmıyor. Farkın ne kadarının sıralı modellemeden, ne kadarının kategori bilgisinden geldiği ayrıştırılmadı. Aynı durum Yoochoose için de geçerli.
- Retailrocket'te gerçek bot etiketi yok. İşaretlenen kullanıcılar olağandışı davranıyor, ama bot oldukları kesin değil.
- 10 şüpheli kullanıcı yüksek skorları nedeniyle seçildi. Yukarıdaki oranlar bu yüzden bağımsız bir doğrulama sayılmaz.

## Klasör yapısı

```
scripts/            Ana pipeline, numara sırasıyla çalışır
  01-07               veri yükleme, EDA, temizleme, oturumlama, grafikler
  08-16               veri hazırlama, baseline modeller, GRU v1-v5
  17-21               Isolation Forest, nitel inceleme, sentetik bot testi
  22-26               kategori bilgisi, GRU v6, nihai Isolation Forest, sentez
  27-32               GRU v7-v8, hiperparametre araması, doğrulama testleri
  33-39               kategori/stok analizleri, eşik seçimi, autoencoder, ensemble
  40-44               F1-optimal karşılaştırma, seed kararlılığı, sonuç grafikleri
capraz_dogrulama/   Yoochoose ve CSIC 2010 deneyleri
gorseller/          Sonuç grafikleri
```

`veri_seti/`, `capraz_dogrulama/veri/` ve `outputs/` klasörleri repoda yok; aşağıdaki adımlarla oluşur.

## Kurulum

Python 3.10 ve üzeri gerekir.

```bash
pip install -r requirements.txt
```

Veriler Kaggle'dan indirilir (Kaggle API anahtarı gerekir). Retailrocket yaklaşık 1 GB, Yoochoose açılmış haliyle yaklaşık 4 GB yer kaplar.

```bash
kaggle datasets download retailrocket/ecommerce-dataset -p veri_seti --unzip
kaggle datasets download chadgostopp/recsys-challenge-2015 -p capraz_dogrulama/veri/yoochoose --unzip
kaggle datasets download ispangler/csic-2010-web-application-attacks -p capraz_dogrulama/veri/csic2010 --unzip
```

## Çalıştırma

Script'leri proje kök dizininden, numara sırasıyla çalıştırın. Her script, öncekilerin `outputs/` klasörüne yazdığı dosyaları kullanır.

```bash
python scripts/01_veri_yukleme.py
python scripts/02_eda.py
# ...
```

Dikkat edilecek iki nokta:

- **30 ve 40 numaralı script'ler** 5 seed için ayrı ayrı çalıştırılır. Sonuçlar aynı CSV dosyasına eklendiği için, baştan başlarken önce eski `outputs/gru_v8_coklu_seed*.csv` dosyalarını silin.

  ```bash
  for seed in 42 43 44 45 46; do python scripts/30_gru_v8_final.py $seed; done
  ```

- **43 numaralı script** (sonuç grafikleri), `capraz_dogrulama/scripts/` altındaki 01 ve 02 numaralı script'lerin çıktılarına da ihtiyaç duyar.

GRU eğitimleri ve hiperparametre araması CPU'da uzun sürebilir.

## Veri setleri

Ham veriler bu repoda paylaşılmıyor; her biri kendi kaynağının kullanım koşullarına tabidir.

- [Retailrocket](https://www.kaggle.com/datasets/retailrocket/ecommerce-dataset) (CC BY-NC-SA 4.0)
- [Yoochoose / RecSys Challenge 2015](https://www.kaggle.com/datasets/chadgostopp/recsys-challenge-2015)
- [CSIC 2010](https://www.kaggle.com/datasets/ispangler/csic-2010-web-application-attacks)
