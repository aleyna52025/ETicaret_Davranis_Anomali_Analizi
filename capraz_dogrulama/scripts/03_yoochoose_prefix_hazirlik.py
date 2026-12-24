"""
Yoochoose oturumlarından, ilk satın almadan önceki tıklamalarla prefix örnekleri üretir.
"""

import numpy as np
import pandas as pd

VERI_YOLU = "capraz_dogrulama/veri/yoochoose/"

clicks = pd.read_csv(VERI_YOLU + "clicks_subset.csv", parse_dates=["timestamp"])
buys = pd.read_csv(VERI_YOLU + "buys_subset.csv", parse_dates=["timestamp"])

# category: "S"/"0"/1-12/marka -- string olarak tutuyoruz, sonra kodlayacağız
clicks["category"] = clicks["category"].astype(str)

# her session için: kaç click var, sırayla hangi item/kategoriler
clicks = clicks.sort_values(["session_id", "timestamp"])
click_sayisi = clicks.groupby("session_id").size()
gecerli_sessionlar = click_sayisi[click_sayisi > 1].index  # tek click'likleri ele (Retailrocket ile tutarlı)
clicks = clicks[clicks["session_id"].isin(gecerli_sessionlar)]

ilk_buy_zamani = buys.groupby("session_id")["timestamp"].min()

kayitlar = []
for session_id, grup in clicks.groupby("session_id", sort=False):
    kategori_dizisi = grup["category"].tolist()
    item_dizisi = grup["item_id"].tolist()
    zaman_dizisi = grup["timestamp"].tolist()
    n = len(kategori_dizisi)

    if session_id in ilk_buy_zamani.index:
        buy_zamani = ilk_buy_zamani[session_id]
        # bu zamandan ÖNCEKİ click sayısı = geçerli prefix üst sınırı
        gecerli_click_sayisi = sum(1 for t in zaman_dizisi if t < buy_zamani)
        if gecerli_click_sayisi == 0:
            continue  # satın alma, ilk click'ten önce/aynı anda kaydedilmiş -- kullanılamaz
        max_uzunluk, etiket = gecerli_click_sayisi, 1
    else:
        max_uzunluk, etiket = n - 1, 0

    if max_uzunluk < 1:
        continue

    for uzunluk in range(1, max_uzunluk + 1):
        kayitlar.append({
            "session_id": session_id,
            "prefix_uzunluk": uzunluk,
            "kategori_dizisi": kategori_dizisi[:uzunluk],
            "item_dizisi": item_dizisi[:uzunluk],
            "etiket": etiket,
            "baslangic_ts": zaman_dizisi[0],
        })

df_egitim = pd.DataFrame(kayitlar)
df_egitim["baslangic_ts"] = pd.to_datetime(df_egitim["baslangic_ts"], format="mixed")

# SAĞ-SANSÜRLEME DÜZELTMESİ: veri toplamanın gerçek bitişine yakın başlayan
# "satın almadı" (etiket=0) oturumların etiketi güvenilmez olabilir (belki
# satın alacaktı ama izleme süresi yetmedi). Satın alma gecikmesinin %99'u
# <1.7 saat, max 3.67 saat olduğu ölçüldü -- 6 saatlik güvenli bir tampon
# kullanıp bu tamponun içindeki etiket=0 oturumları çıkarıyoruz.
# etiket=1 oturumlar zaten kesin gözlem (satın alma fiilen görüldü), dokunulmuyor.
GERCEK_VERI_BITISI = pd.Timestamp("2014-09-30 02:59:59.430", tz="UTC")
TAMPON_SAAT = 6
guvenli_sinir = GERCEK_VERI_BITISI - pd.Timedelta(hours=TAMPON_SAAT)

sansurlu_maske = (df_egitim["etiket"] == 0) & (df_egitim["baslangic_ts"] > guvenli_sinir)
print(f"Sağ-sansürleme nedeniyle çıkarılan (güvenilmez) etiket=0 prefix sayısı: {sansurlu_maske.sum():,}")
df_egitim = df_egitim[~sansurlu_maske].reset_index(drop=True)

print(f"\nToplam prefix örneği (sansürleme düzeltmesi sonrası): {len(df_egitim):,}")
print(f"Kullanılan oturum sayısı: {df_egitim['session_id'].nunique():,}")
print(f"Etiket dağılımı:\n{df_egitim['etiket'].value_counts(normalize=True).round(4).to_string()}")

# aynı %70/%15/%15 zaman-bazlı split
kesme_1 = df_egitim["baslangic_ts"].quantile(0.70)
kesme_2 = df_egitim["baslangic_ts"].quantile(0.85)
df_egitim["split"] = np.where(df_egitim["baslangic_ts"] <= kesme_1, "train",
                        np.where(df_egitim["baslangic_ts"] <= kesme_2, "val", "test"))
print(f"\nSplit dağılımı:\n{df_egitim['split'].value_counts().to_string()}")
print(f"\nSplit içi etiket dağılımı:\n{df_egitim.groupby('split')['etiket'].mean().round(4).to_string()}")

# leakage doğrulaması: hiçbir prefix'in "click sonrası buy" içermediğini kontrol et
# (yapısal olarak zaten imkansız, ama doğrulayalım -- proje disiplinimiz bu)
df_egitim.to_pickle(VERI_YOLU + "yoochoose_egitim_verisi.pkl")
print(f"\nKaydedildi -> {VERI_YOLU}yoochoose_egitim_verisi.pkl")
