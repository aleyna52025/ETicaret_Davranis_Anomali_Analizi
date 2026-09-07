# E-Ticaret Web Loglarında Kullanıcı Davranış Analizi ve Anomali Tespiti

Retailrocket e-ticaret veri seti üzerinde (1) sıralı kullanıcı davranışından
satın alma niyeti tahmini ve (2) anormal/bot oturumların tespiti üzerine
staj projesi.

**Öğrenci:** Aleyna Pöge — Sivas Cumhuriyet Üniversitesi, Bilgisayar Mühendisliği

## İçerik

```
scripts/               Ana pipeline - numaralandırılmış sırayla çalıştırılır
                        (veri yükleme -> önişleme -> davranış modeli (GRU) ->
                        anomali tespiti (Isolation Forest) -> istatistiksel
                        testler -> görselleştirme)

capraz_dogrulama/       Yoochoose ve CSIC 2010 veri setleri üzerinde
  scripts/              bağımsız doğrulama script'leri

gorseller/              Sonuç grafikleri (event dağılımı, oturum uzunluğu,
                        model karşılaştırması, ROC/PR eğrisi, pipeline
                        mimarisi diyagramı)

bildiri/                Bildiri taslağı (Özet, Giriş, İlgili Çalışmalar,
                        Yöntem, Bulgular, Tartışma, Sonuç, Kaynakça)

requirements.txt        Gerekli Python kütüphaneleri
```

## Çalıştırma

```bash
pip install -r requirements.txt
```

Veri seti (Retailrocket, ~1 GB) Kaggle üzerinden indirilir:

```bash
kaggle datasets download retailrocket/ecommerce-dataset -p veri_seti --unzip
```

Script'ler `scripts/` altında numara sırasıyla çalıştırılır.

## Özet Bulgular

- Davranış modeli: 8 GRU varyantı ile Lojistik Regresyon karşılaştırıldı.
  Doğru kalibre edilmiş karar eşiğiyle GRU istatistiksel olarak anlamlı
  şekilde üstün çıktı (p=0.024); bulgu Yoochoose veri setinde bağımsız
  olarak doğrulandı.
- Anomali tespiti: Isolation Forest ve LSTM-autoencoder ile şüpheli
  oturumlar tespit edildi; yöntem gerçek etiketli CSIC 2010 veri setinde
  ROC-AUC=0.815 ile doğrulandı.

Ayrıntılar için `bildiri/bildiri_taslagi.md` dosyasına bakınız.
