"""
GRU v8 ile Lojistik Regresyon karşılaştırması (F1-optimal eşik): t-testi ve bootstrap.
"""

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_recall_curve

def f1_optimal_esik(y_true, y_skor):
    precision, recall, esikler = precision_recall_curve(y_true, y_skor)
    f1ler = 2 * precision * recall / (precision + recall + 1e-12)
    en_iyi_idx = np.argmax(f1ler[:-1])
    return esikler[en_iyi_idx]

# 1) GRU v8 (F1-optimal) çoklu-seed dağılımı
coklu_seed = pd.read_csv("outputs/gru_v8_coklu_seed_f1opt.csv")
print("GRU v8 (F1-optimal eşik) - 5 seed sonuçları:")
print(coklu_seed.round(4).to_string(index=False))

f1_degerleri = coklu_seed["f1"].values
ortalama, std, n = f1_degerleri.mean(), f1_degerleri.std(ddof=1), len(f1_degerleri)
sem = std / np.sqrt(n)
guven_araligi = stats.t.interval(0.95, df=n-1, loc=ortalama, scale=sem)
print(f"\nGRU v8 (F1-optimal) F1: ortalama={ortalama:.4f}, std={std:.4f}")
print(f"%95 güven aralığı: [{guven_araligi[0]:.4f}, {guven_araligi[1]:.4f}]")

# 2) LR (F1-optimal eşik) -- yeniden hesapla
df = pd.read_pickle("outputs/gru_egitim_verisi.pkl")
df["addtocart_sayisi"] = df["event_dizisi"].apply(lambda dizi: sum(1 for kod in dizi if kod == 1))
train_df_lr = df[df["split"] == "train"]
val_df_lr = df[df["split"] == "val"]
test_df_lr = df[df["split"] == "test"]

lr = LogisticRegression(class_weight="balanced", max_iter=1000)
lr.fit(train_df_lr[["prefix_uzunluk", "addtocart_sayisi"]], train_df_lr["etiket"])
lr_val_skor = lr.predict_proba(val_df_lr[["prefix_uzunluk", "addtocart_sayisi"]])[:, 1]
lr_esik = f1_optimal_esik(val_df_lr["etiket"], lr_val_skor)
lr_test_skor = lr.predict_proba(test_df_lr[["prefix_uzunluk", "addtocart_sayisi"]])[:, 1]
lr_tahmin_tum = (lr_test_skor >= lr_esik).astype(int)
LR_F1 = f1_score(test_df_lr["etiket"], lr_tahmin_tum, zero_division=0)
print(f"\nLojistik Regresyon (F1-optimal eşik={lr_esik:.4f}) F1: {LR_F1:.4f}")

# 3) Tek örneklemli t-testi
t_istatistik, p_degeri = stats.ttest_1samp(f1_degerleri, LR_F1)
print(f"\nTek örneklemli t-testi (H0: GRU v8 ortalaması = LR F1={LR_F1:.4f}):")
print(f"  t = {t_istatistik:.3f}, p = {p_degeri:.4f}")
if p_degeri < 0.05:
    yon = "GRU v8 ANLAMLI DERECEDE YÜKSEK" if ortalama > LR_F1 else "GRU v8 ANLAMLI DERECEDE DÜŞÜK"
    print(f"  Yorum: p < 0.05 -> fark istatistiksel olarak ANLAMLI. Yön: {yon}")
else:
    print(f"  Yorum: p >= 0.05 -> fark istatistiksel olarak anlamlı DEĞİL")

# 4) Bootstrap (seed=42, eşleştirilmiş)
print("\n" + "=" * 60)
print("BOOTSTRAP: LR vs GRU v8 (seed=42, F1-optimal), eşleştirilmiş")
print("=" * 60)
gru_tahminler = pd.read_csv("outputs/gru_v8_test_tahminleri_f1opt.csv")
print(f"LR test seti: {len(lr_tahmin_tum)}, GRU v8 test seti: {len(gru_tahminler)}")

if len(lr_tahmin_tum) == len(gru_tahminler):
    RNG = np.random.default_rng(42)
    n_test = len(lr_tahmin_tum)
    farklar = []
    lr_etiket_arr = test_df_lr["etiket"].values
    gru_etiket_arr = gru_tahminler["etiket"].values
    gru_tahmin_arr = gru_tahminler["gru_v8_tahmin"].values
    for _ in range(2000):
        idx = RNG.integers(0, n_test, n_test)
        lr_f1_boot = f1_score(lr_etiket_arr[idx], lr_tahmin_tum[idx], zero_division=0)
        gru_f1_boot = f1_score(gru_etiket_arr[idx], gru_tahmin_arr[idx], zero_division=0)
        farklar.append(gru_f1_boot - lr_f1_boot)  # NOT: bu sefer GRU - LR (yön değişti, dikkat)
    farklar = np.array(farklar)
    print(f"\nBootstrap (n=2000) F1 farkı (GRU v8 - LR):")
    print(f"  Ortalama fark: {farklar.mean():.4f}")
    print(f"  %95 güven aralığı: [{np.percentile(farklar,2.5):.4f}, {np.percentile(farklar,97.5):.4f}]")
    print(f"  GRU v8'in LR'den daha iyi olduğu bootstrap örneklerinin oranı: %{(farklar>0).mean()*100:.1f}")
else:
    print("Test setleri farklı uzunlukta -- eşleştirilmiş bootstrap yapılamıyor.")

# 5) Nihai tabloyu güncelle
print("\n" + "=" * 60)
print("NİHAİ (F1-OPTİMAL EŞİKLİ) KARŞILAŞTIRMA")
print("=" * 60)
print(f"{'Lojistik Regresyon':30s}: F1={LR_F1:.4f}")
print(f"{'GRU v8 (5-seed ortalama)':30s}: F1={ortalama:.4f} ± {std:.4f}")
