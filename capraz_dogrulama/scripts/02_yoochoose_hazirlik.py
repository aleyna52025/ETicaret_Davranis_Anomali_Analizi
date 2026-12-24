"""
Yoochoose verisinin en güncel 1/64'lük dilimini ayırır (Tan vd., 2016).

Çıktı: capraz_dogrulama/veri/yoochoose/clicks_subset.csv, buys_subset.csv
"""

import pandas as pd

VERI_YOLU = "capraz_dogrulama/veri/yoochoose/"

# 1) Her session_id'nin İLK timestamp'ini bul (sıralama için) -- chunked okuma
print("1. geçiş: session başlangıç zamanları toplanıyor...")
ilk_zaman = {}
for i, parca in enumerate(pd.read_csv(
        VERI_YOLU + "yoochoose-clicks.dat", header=None,
        names=["session_id", "timestamp", "item_id", "category"],
        parse_dates=["timestamp"], chunksize=2_000_000)):
    for sid, ts in zip(parca["session_id"].values, parca["timestamp"].values):
        if sid not in ilk_zaman or ts < ilk_zaman[sid]:
            ilk_zaman[sid] = ts
    if (i + 1) % 5 == 0:
        print(f"  {(i+1)*2_000_000:,} satır işlendi, {len(ilk_zaman):,} benzersiz session")

print(f"Toplam benzersiz session: {len(ilk_zaman):,}")

# 2) En son 1/64'lük dilimi seç (yoochoose1_64 -- literatür standardı)
session_zamanlari = pd.Series(ilk_zaman)
kesme_noktasi = session_zamanlari.quantile(1 - 1/64)
secilen_sessionlar = set(session_zamanlari[session_zamanlari >= kesme_noktasi].index)
print(f"\n1/64 dilim kesme noktası: {kesme_noktasi}")
print(f"Seçilen session sayısı: {len(secilen_sessionlar):,}")

# 3) clicks.dat'ı TEKRAR oku, sadece seçilen session'ları filtrele
print("\n2. geçiş: seçilen session'ların click'leri toplanıyor...")
secilen_click_parcalari = []
for parca in pd.read_csv(
        VERI_YOLU + "yoochoose-clicks.dat", header=None,
        names=["session_id", "timestamp", "item_id", "category"],
        parse_dates=["timestamp"], chunksize=2_000_000):
    secilen_click_parcalari.append(parca[parca["session_id"].isin(secilen_sessionlar)])

clicks_subset = pd.concat(secilen_click_parcalari, ignore_index=True)
print(f"Alt örneklenen click sayısı: {len(clicks_subset):,}")

# 4) buys.dat'ı filtrele (küçük dosya, tek seferde okunabilir)
buys = pd.read_csv(VERI_YOLU + "yoochoose-buys.dat", header=None,
                    names=["session_id", "timestamp", "item_id", "price", "quantity"],
                    parse_dates=["timestamp"])
buys_subset = buys[buys["session_id"].isin(secilen_sessionlar)]
print(f"Alt örneklenen buy sayısı: {len(buys_subset):,}")

# 5) Kaydet
clicks_subset.to_csv(VERI_YOLU + "clicks_subset.csv", index=False)
buys_subset.to_csv(VERI_YOLU + "buys_subset.csv", index=False)
print(f"\nKaydedildi -> {VERI_YOLU}clicks_subset.csv, buys_subset.csv")

# 6) Hızlı karşılaştırma: Retailrocket ile oturum uzunluğu dağılımı
oturum_uzunluklari = clicks_subset.groupby("session_id").size()
print("\nYoochoose (1/64 alt örnek) oturum uzunluğu (click sayısı) dağılımı:")
print(oturum_uzunluklari.describe().round(2).to_string())
tek_click_orani = (oturum_uzunluklari == 1).mean()
print(f"\nTek click'lik oturum oranı: %{tek_click_orani*100:.1f}")
print(f"(Retailrocket'ta tek event'lik oturum oranı: %78.3 idi)")
