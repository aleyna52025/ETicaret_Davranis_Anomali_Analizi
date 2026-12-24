"""
EDA ve oturum dağılımı grafiklerini üretir.

Çıktı: gorseller/01-04
"""

import os

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

os.makedirs("gorseller", exist_ok=True)

# --- Renk paleti ---
RENK_SURFACE   = "#fcfcfb"
RENK_PRIMARY   = "#0b0b0b"
RENK_SECONDARY = "#52514e"
RENK_MUTED     = "#898781"
RENK_GRID      = "#e1e0d9"
RENK_AXIS      = "#c3c2b7"
RENK_MAVI      = "#2a78d6"   # sequential / kategorik slot 1
RENK_TURUNCU   = "#eb6834"   # kategorik slot 2
RENK_AQUA      = "#1baf7a"   # kategorik slot 3
RENK_CRITICAL  = "#d03b3b"   # status: şüpheli/anomali

plt.rcParams.update({
    "font.family": "sans-serif",
    "figure.facecolor": RENK_SURFACE,
    "axes.facecolor": RENK_SURFACE,
    "axes.edgecolor": RENK_AXIS,
    "axes.labelcolor": RENK_SECONDARY,
    "text.color": RENK_PRIMARY,
    "xtick.color": RENK_MUTED,
    "ytick.color": RENK_MUTED,
    "axes.grid": True,
    "grid.color": RENK_GRID,
    "grid.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 11,
})

df_events = pd.read_csv("outputs/events_with_sessions.csv")
df_oturum = pd.read_csv("outputs/session_features.csv")

# Grafik 1: Event türü dağılımı (log y-scale)
fig, ax = plt.subplots(figsize=(7, 5))
sayilar = df_events["event"].value_counts().reindex(["view", "addtocart", "transaction"])
renkler = [RENK_MAVI, RENK_TURUNCU, RENK_AQUA]
barlar = ax.bar(sayilar.index, sayilar.values, color=renkler, width=0.55)
ax.set_yscale("log")
ax.set_ylabel("Event sayısı (log ölçek)")
ax.set_title("Event Türü Dağılımı", fontsize=13, fontweight="bold", color=RENK_PRIMARY, loc="left")
toplam = sayilar.sum()
for bar, deger in zip(barlar, sayilar.values):
    yuzde = deger / toplam * 100
    ax.text(bar.get_x() + bar.get_width() / 2, deger * 1.15,
            f"{deger:,}\n(%{yuzde:.2f})", ha="center", va="bottom",
            fontsize=9.5, color=RENK_PRIMARY)
ax.set_ylim(top=sayilar.max() * 3)
fig.tight_layout()
fig.savefig("gorseller/01_event_turu_dagilimi.png", dpi=150)
plt.close(fig)

# Grafik 2: Oturum başına event sayısı dağılımı (binned bar, log y)
def event_sayisi_bin(n):
    if n == 1: return "1"
    if n == 2: return "2"
    if n == 3: return "3"
    if n <= 5: return "4-5"
    if n <= 10: return "6-10"
    if n <= 20: return "11-20"
    return "21+"

sira = ["1", "2", "3", "4-5", "6-10", "11-20", "21+"]
binler = df_oturum["event_sayisi"].apply(event_sayisi_bin).value_counts().reindex(sira)

fig, ax = plt.subplots(figsize=(8, 5))
bars = ax.bar(binler.index, binler.values, color=RENK_MAVI, width=0.6)
ax.set_yscale("log")
ax.set_xlabel("Oturum başına event sayısı")
ax.set_ylabel("Oturum sayısı (log ölçek)")
ax.set_title("Oturum Başına Event Sayısı Dağılımı", fontsize=13, fontweight="bold", color=RENK_PRIMARY, loc="left")
for bar, deger in zip(bars, binler.values):
    ax.text(bar.get_x() + bar.get_width() / 2, deger * 1.15, f"{deger:,}",
            ha="center", va="bottom", fontsize=9, color=RENK_PRIMARY)
ax.set_ylim(top=binler.max() * 3)
fig.tight_layout()
fig.savefig("gorseller/02_oturum_event_sayisi.png", dpi=150)
plt.close(fig)

# Grafik 3: Oturum süresi dağılımı (dakika) -- sadece 2+ event'li oturumlar
cok_eventli = df_oturum[df_oturum["event_sayisi"] > 1].copy()
# 60 dk üstünü "60+" olarak ayrı gösterelim, histogram uzun kuyruktan boğulmasın
sure_kirpilan = cok_eventli["sure_dk"].clip(upper=60)

fig, ax = plt.subplots(figsize=(8, 5))
ax.hist(sure_kirpilan, bins=30, color=RENK_MAVI, edgecolor=RENK_SURFACE, linewidth=0.5)
ax.set_yscale("log")
ax.set_xlabel("Oturum süresi (dakika, 60+ dk 60'ta kırpıldı)")
ax.set_ylabel("Oturum sayısı (log ölçek)")
ax.set_title("Oturum Süresi Dağılımı (2+ Event'li Oturumlar)", fontsize=13,
             fontweight="bold", color=RENK_PRIMARY, loc="left")
fig.tight_layout()
fig.savefig("gorseller/03_oturum_suresi.png", dpi=150)
plt.close(fig)

# Grafik 4: Event sayısı vs süre (hexbin yoğunluk) + uç değerler işaretli
veri = cok_eventli[(cok_eventli["sure_dk"] > 0)].copy()
esik = veri["event_sayisi"].quantile(0.999)  # en üst %0.1'lik dilim -> supheli
supheli = veri[veri["event_sayisi"] >= esik]

fig, ax = plt.subplots(figsize=(8, 6))
hb = ax.hexbin(veri["sure_dk"], veri["event_sayisi"], gridsize=40,
               xscale="log", yscale="log", cmap="Blues", mincnt=1,
               bins="log")
ax.scatter(supheli["sure_dk"], supheli["event_sayisi"], color=RENK_CRITICAL,
           s=18, alpha=0.7, label=f"Şüpheli oturumlar (üst %0.1, n={len(supheli)})")
ax.set_xlabel("Oturum süresi (dakika, log ölçek)")
ax.set_ylabel("Oturum başına event sayısı (log ölçek)")
ax.set_title("Oturum Süresi vs Event Sayısı — Yoğunluk ve Uç Değerler", fontsize=13,
             fontweight="bold", color=RENK_PRIMARY, loc="left")
cb = fig.colorbar(hb, ax=ax)
cb.set_label("Oturum yoğunluğu (log)")
ax.legend(loc="upper left", frameon=False)
fig.tight_layout()
fig.savefig("gorseller/04_sure_vs_event_yogunluk.png", dpi=150)
plt.close(fig)

print("4 grafik kaydedildi -> gorseller/")
print(f"\nŞüpheli oturum eşiği (üst %0.1): event_sayisi >= {esik:.0f}")
print(f"Şüpheli oturum sayısı: {len(supheli):,}")
print(supheli[["session_id", "visitorid", "event_sayisi", "sure_dk", "benzersiz_urun_sayisi"]]
      .sort_values("event_sayisi", ascending=False).head(10).to_string(index=False))
