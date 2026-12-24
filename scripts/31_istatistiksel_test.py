"""
GRU v8 ile Lojistik Regresyon karşılaştırması (sabit 0.5 eşiği): t-testi ve bootstrap.
"""

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

# 1) GRU v8 çoklu-seed dağılımı
coklu_seed = pd.read_csv("outputs/gru_v8_coklu_seed.csv")
print("GRU v8 - 5 seed sonuçları:")
print(coklu_seed.round(4).to_string(index=False))

f1_degerleri = coklu_seed["f1"].values
ortalama = f1_degerleri.mean()
std = f1_degerleri.std(ddof=1)
n = len(f1_degerleri)
sem = std / np.sqrt(n)  # standart hata
guven_araligi = stats.t.interval(0.95, df=n-1, loc=ortalama, scale=sem)

print(f"\nGRU v8 F1: ortalama={ortalama:.4f}, std={std:.4f}")
print(f"%95 güven aralığı: [{guven_araligi[0]:.4f}, {guven_araligi[1]:.4f}]")

LR_F1 = 0.3301
print(f"\nLojistik Regresyon F1 (tek çalıştırma, deterministik): {LR_F1}")
print(f"LR, GRU v8'in %95 güven aralığının {'İÇİNDE' if guven_araligi[0]<=LR_F1<=guven_araligi[1] else 'DIŞINDA'}")

# 2) Tek örneklemli t-testi: H0: GRU v8'in gerçek ortalaması = LR'nin F1'i
t_istatistik, p_degeri = stats.ttest_1samp(f1_degerleri, LR_F1)
print(f"\nTek örneklemli t-testi (H0: GRU v8 ortalaması = LR F1={LR_F1}):")
print(f"  t = {t_istatistik:.3f}, p = {p_degeri:.4f}")
print(f"  Yorum: p {'< 0.05 -> fark istatistiksel olarak anlamlı' if p_degeri<0.05 else '>= 0.05 -> fark istatistiksel olarak anlamlı DEĞİL (gürültü sınırları içinde olabilir)'}")

# 3) Bootstrap: aynı test seti üzerinde eşleştirilmiş karşılaştırma
print("\n" + "=" * 60)
print("BOOTSTRAP: LR vs GRU v8 (seed=42), aynı test seti üzerinde eşleştirilmiş")
print("=" * 60)

# LR tahminlerini yeniden üret (script 10 ile aynı mantık)
df = pd.read_pickle("outputs/gru_egitim_verisi.pkl")
df["addtocart_sayisi"] = df["event_dizisi"].apply(lambda dizi: sum(1 for kod in dizi if kod == 1))
train_df_lr = df[df["split"] == "train"]
test_df_lr = df[df["split"] == "test"]
lr = LogisticRegression(class_weight="balanced", max_iter=1000)
lr.fit(train_df_lr[["prefix_uzunluk", "addtocart_sayisi"]], train_df_lr["etiket"])
lr_tahmin_tum = lr.predict(test_df_lr[["prefix_uzunluk", "addtocart_sayisi"]])

# GRU v8 (seed=42) kaydedilmiş tahminleri
gru_tahminler = pd.read_csv("outputs/gru_v8_test_tahminleri.csv")

# İKİ TEST SETİ FARKLI OLABİLİR: LR script 08'in orijinal (2'li) split'ini,
# GRU v8 script 08'in GÜNCEL (3'lü, aynı zaman sınırlarına sahip) split'ini
# kullanıyor -- ama ikisi de aynı "test" tanımına (baslangic_ts > %85 çeyreklik)
# denk geldiği için AYNI satırlar olmalı. Uzunlukları karşılaştırarak doğrulayalım:
print(f"LR test seti uzunluğu: {len(lr_tahmin_tum)}, GRU v8 test seti uzunluğu: {len(gru_tahminler)}")

if len(lr_tahmin_tum) == len(gru_tahminler):
    lr_dogru = (lr_tahmin_tum == test_df_lr["etiket"].values).astype(int)
    gru_dogru = (gru_tahminler["gru_v8_tahmin"].values == gru_tahminler["etiket"].values).astype(int)

    RNG = np.random.default_rng(42)
    n_test = len(lr_tahmin_tum)
    farklar = []
    for _ in range(2000):
        idx = RNG.integers(0, n_test, n_test)
        lr_f1_boot = f1_score(test_df_lr["etiket"].values[idx], lr_tahmin_tum[idx], zero_division=0)
        gru_f1_boot = f1_score(gru_tahminler["etiket"].values[idx], gru_tahminler["gru_v8_tahmin"].values[idx], zero_division=0)
        farklar.append(lr_f1_boot - gru_f1_boot)
    farklar = np.array(farklar)
    print(f"\nBootstrap (n=2000) F1 farkı (LR - GRU v8, seed=42):")
    print(f"  Ortalama fark: {farklar.mean():.4f}")
    print(f"  %95 güven aralığı: [{np.percentile(farklar,2.5):.4f}, {np.percentile(farklar,97.5):.4f}]")
    print(f"  LR'nin GRU v8'den daha iyi olduğu bootstrap örneklerinin oranı: %{(farklar>0).mean()*100:.1f}")
else:
    print("Test setleri farklı uzunlukta -- doğrudan eşleştirilmiş bootstrap yapılamıyor, sadece dağılım kıyası geçerli.")
