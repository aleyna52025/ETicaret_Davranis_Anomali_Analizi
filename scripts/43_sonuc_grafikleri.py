"""
Sonuç grafiklerini üretir. Script 25'in ve capraz_dogrulama/ altındaki
01-02 numaralı script'lerin çıktılarına ihtiyaç duyar.

Çıktı: gorseller/05-08
"""

import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from sklearn.metrics import roc_curve, precision_recall_curve, roc_auc_score, average_precision_score

# --- ortak stil ---
MAVI = "#2a78d6"      # GRU / birincil
TURUNCU = "#eb6834"   # LR / ikincil
GRI = "#898781"       # nötr / baseline
MUREKKEP = "#0b0b0b"
IKINCIL_MUREKKEP = "#52514e"
GRID = "#e1e0d9"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 10,
    "text.color": MUREKKEP,
    "axes.edgecolor": GRID,
    "axes.labelcolor": IKINCIL_MUREKKEP,
    "xtick.color": IKINCIL_MUREKKEP,
    "ytick.color": IKINCIL_MUREKKEP,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
})

CIKTI = "gorseller"


# 05 - Model karşılaştırma (davranış modeli)
def fig_model_karsilastirma():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5), gridspec_kw={"width_ratios": [1.3, 1]})

    # --- Panel A: v1-v8 yolculuğu (sabit 0.5 eşik) ---
    modeller = ["Çoğunluk\nsınıfı", "GRU v1", "GRU v2\n(itemid,\noverfit)",
                "GRU v3", "GRU v4\n(hibrit)", "GRU v5\n(zaman)",
                "GRU v6\n(kategori)", "GRU v7\n(anomali-\ntemiz)", "GRU v8\n(HP-tuned)"]
    f1ler = [0.000, 0.298, 0.201, 0.270, 0.288, 0.287, 0.310, 0.303, 0.293]
    lr_f1_sabit = 0.330

    x = np.arange(len(modeller))
    renkler = [GRI] + [MAVI] * 8
    barlar = ax1.bar(x, f1ler, color=renkler, width=0.62, zorder=3)
    ax1.axhline(lr_f1_sabit, color=TURUNCU, linewidth=2, linestyle="--", zorder=2)
    ax1.text(len(modeller) - 0.4, lr_f1_sabit + 0.012, f"Lojistik Regresyon (F1={lr_f1_sabit:.3f})",
              color=TURUNCU, fontsize=9, ha="right", fontweight="bold")

    for xi, f1 in zip(x, f1ler):
        if f1 > 0:
            ax1.text(xi, f1 + 0.008, f"{f1:.3f}", ha="center", fontsize=8, color=MUREKKEP)

    ax1.set_xticks(x)
    ax1.set_xticklabels(modeller, fontsize=7.5)
    ax1.set_ylabel("F1-skoru (test, sabit 0.5 eşik)")
    ax1.set_ylim(0, 0.40)
    ax1.set_title("A) Davranış modeli iterasyonları (v1→v8)\nHiçbir GRU varyantı sabit eşikte LR'yi geçemiyor",
                   fontsize=10, loc="left")
    ax1.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    ax1.set_axisbelow(True)
    for s in ["top", "right"]:
        ax1.spines[s].set_visible(False)

    # --- Panel B: nihai F1-optimal eşik karşılaştırması ---
    etiketler = ["Lojistik\nRegresyon", "GRU v8\n(5-seed ort.)"]
    degerler = [0.347, 0.363]
    hatalar = [0, 0.010]
    renkler2 = [TURUNCU, MAVI]

    xb = np.arange(2)
    barlar2 = ax2.bar(xb, degerler, yerr=hatalar, color=renkler2, width=0.5,
                       capsize=6, zorder=3, error_kw={"elinewidth": 1.5, "ecolor": MUREKKEP})
    for xi, v in zip(xb, degerler):
        ax2.text(xi, v + 0.020, f"{v:.3f}", ha="center", fontsize=11, fontweight="bold", color=MUREKKEP)

    # anlamlılık çubuğu
    y_cubuk = 0.42
    ax2.plot([0, 0, 1, 1], [y_cubuk, y_cubuk + 0.01, y_cubuk + 0.01, y_cubuk], color=MUREKKEP, linewidth=1.2)
    ax2.text(0.5, y_cubuk + 0.015, "5 seed üzerinden t-testi: p = 0.024\nyalnızca seed 42: anlamlı fark yok", ha="center", fontsize=8.5, color=MUREKKEP)

    ax2.set_xticks(xb)
    ax2.set_xticklabels(etiketler, fontsize=9.5)
    ax2.set_ylabel("F1-skoru (F1-optimal eşik)")
    ax2.set_ylim(0, 0.50)
    ax2.set_title("B) Nihai karşılaştırma\n(validation'dan türetilen F1-optimal eşik)", fontsize=10, loc="left")
    ax2.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    ax2.set_axisbelow(True)
    for s in ["top", "right"]:
        ax2.spines[s].set_visible(False)

    fig.suptitle("Davranış Modeli: Lojistik Regresyon vs GRU", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(f"{CIKTI}/05_model_karsilastirma.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("Kaydedildi -> 05_model_karsilastirma.png")


# 06 - PR / ROC eğrisi (CSIC 2010)
def fig_pr_roc_csic2010():
    df = pd.read_csv("capraz_dogrulama/outputs/csic2010_sonuclari.csv", usecols=["classification", "anomali_skoru"])
    y_true = df["classification"].values
    y_skor = df["anomali_skoru"].values

    fpr, tpr, _ = roc_curve(y_true, y_skor)
    prec, rec, _ = precision_recall_curve(y_true, y_skor)
    auc = roc_auc_score(y_true, y_skor)
    ap = average_precision_score(y_true, y_skor)
    prevalans = y_true.mean()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 5))

    ax1.plot(fpr, tpr, color=MAVI, linewidth=2.2, zorder=3)
    ax1.plot([0, 1], [0, 1], color=GRI, linewidth=1.3, linestyle="--", zorder=2)
    ax1.fill_between(fpr, tpr, color=MAVI, alpha=0.08)
    ax1.text(0.97, 0.06, f"AUC = {auc:.3f}", ha="right", fontsize=12, fontweight="bold", color=MAVI)
    ax1.set_xlabel("Yanlış Pozitif Oranı (1 - Özgüllük)")
    ax1.set_ylabel("Doğru Pozitif Oranı (Recall)")
    ax1.set_title("A) ROC Eğrisi", fontsize=10.5, loc="left")
    ax1.set_xlim(0, 1); ax1.set_ylim(0, 1.02)
    ax1.grid(color=GRID, linewidth=0.8, zorder=0); ax1.set_axisbelow(True)
    for s in ["top", "right"]:
        ax1.spines[s].set_visible(False)

    ax2.plot(rec, prec, color=MAVI, linewidth=2.2, zorder=3)
    ax2.axhline(prevalans, color=GRI, linewidth=1.3, linestyle="--", zorder=2)
    ax2.text(0.97, prevalans + 0.03, f"rastgele beklenti = {prevalans:.3f}", ha="right", fontsize=8.5, color=GRI)
    ax2.fill_between(rec, prec, color=MAVI, alpha=0.08)
    ax2.text(0.97, 0.06, f"AP = {ap:.3f}", ha="right", fontsize=12, fontweight="bold", color=MAVI)
    ax2.set_xlabel("Recall")
    ax2.set_ylabel("Precision")
    ax2.set_title("B) Precision-Recall Eğrisi", fontsize=10.5, loc="left")
    ax2.set_xlim(0, 1); ax2.set_ylim(0, 1.02)
    ax2.grid(color=GRID, linewidth=0.8, zorder=0); ax2.set_axisbelow(True)
    for s in ["top", "right"]:
        ax2.spines[s].set_visible(False)

    fig.suptitle("Anomali Tespiti Doğrulaması — CSIC 2010 (gerçek etiketli, 61,065 istek)",
                  fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(f"{CIKTI}/06_pr_roc_egrisi_csic2010.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Kaydedildi -> 06_pr_roc_egrisi_csic2010.png (AUC={auc:.3f}, AP={ap:.3f})")


# 07 - Oturum uzunluğu karşılaştırması
def fig_oturum_uzunlugu():
    rr = pd.read_csv("outputs/session_features.csv", usecols=["event_sayisi"])["event_sayisi"]
    yc = pd.read_csv("capraz_dogrulama/veri/yoochoose/clicks_subset.csv", usecols=["session_id"])
    yc_uzunluk = yc.groupby("session_id").size()

    def kova_dagilimi(seri):
        kovalar = pd.cut(seri, bins=[0, 1, 2, 3, 4, 5, np.inf],
                          labels=["1", "2", "3", "4", "5", "6+"])
        return kovalar.value_counts(normalize=True).sort_index() * 100

    rr_dagilim = kova_dagilimi(rr)
    yc_dagilim = kova_dagilimi(yc_uzunluk)

    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    x = np.arange(len(rr_dagilim))
    genislik = 0.36

    b1 = ax.bar(x - genislik / 2, rr_dagilim.values, genislik, color=MAVI, label="Retailrocket", zorder=3)
    b2 = ax.bar(x + genislik / 2, yc_dagilim.values, genislik, color=TURUNCU, label="Yoochoose", zorder=3)

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.8, f"{h:.0f}%", ha="center", fontsize=8, color=MUREKKEP)

    ax.set_xticks(x)
    ax.set_xticklabels(rr_dagilim.index)
    ax.set_xlabel("Oturumdaki event sayısı")
    ax.set_ylabel("Oturumların yüzdesi (%)")
    ax.set_title("Oturum Uzunluğu Dağılımı: Retailrocket vs Yoochoose\n"
                  f"Medyan={int(rr.median())} vs {int(yc_uzunluk.median())} — "
                  "Yoochoose oturumları belirgin şekilde daha uzun",
                  fontsize=10.5)
    ax.legend(frameon=False, fontsize=10)
    ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)

    fig.tight_layout()
    fig.savefig(f"{CIKTI}/07_oturum_uzunlugu_karsilastirma.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("Kaydedildi -> 07_oturum_uzunlugu_karsilastirma.png")


# 08 - Pipeline mimarisi diyagramı
def kutu(ax, xy, w, h, metin, renk="white", kenar=MUREKKEP, fs=9.5, fw="normal", tint=None):
    x, y = xy
    box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.04",
                          linewidth=1.4, edgecolor=kenar, facecolor=tint or renk, zorder=3)
    ax.add_patch(box)
    ax.text(x + w / 2, y + h / 2, metin, ha="center", va="center", fontsize=fs,
            fontweight=fw, color=MUREKKEP, zorder=4, linespacing=1.35)
    return (x + w / 2, y), (x + w / 2, y + h), (x, y + h / 2), (x + w, y + h / 2)


def ok(ax, p1, p2, renk=MUREKKEP):
    arrow = FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=14,
                             linewidth=1.4, color=renk, zorder=2, shrinkA=2, shrinkB=2)
    ax.add_patch(arrow)


def fig_pipeline():
    fig, ax = plt.subplots(figsize=(10, 8.2))
    ax.set_xlim(0, 10); ax.set_ylim(0, 12.2)
    ax.axis("off")

    # 1) Ham veri
    _, ust1, _, _ = kutu(ax, (3, 11), 4, 1.0, "Ham loglar\n(events.csv, item_properties, category_tree)",
                          tint="#f0efec", fs=9)
    # 2) Önişleme
    alt2, ust2, _, _ = kutu(ax, (2.4, 9.3), 5.2, 1.0, "Önişleme\ntemizleme → oturumlama (30 dk kuralı) → kategori eşleme",
                             tint="#f0efec", fs=9)
    ok(ax, (5, 11), (5, 10.3))
    ok(ax, (5, 9.3), (5, 8.5))

    # 3) Ortak oturum temsili
    alt3, ust3, sol3, sag3 = kutu(ax, (2.5, 7.5), 5, 1.0, "ORTAK OTURUM TEMSİLİ\n(1,761,675 oturum × özellik/olay dizisi)",
                                   tint="#cde2fb", fs=10, fw="bold")

    # dallanma okları
    ok(ax, (3.2, 7.5), (2.2, 6.6))
    ok(ax, (6.8, 7.5), (7.8, 6.6))

    # 4a) Davranış modeli dalı
    kutu(ax, (0.3, 5.5), 3.8, 1.0, "Leakage-free prefix üretimi\n(939,293 örnek, zaman-bazlı split)", tint="white", fs=8.5)
    ok(ax, (2.2, 5.5), (2.2, 4.8))
    kutu(ax, (0.3, 3.8), 3.8, 1.0, "Lojistik Regresyon  vs  GRU (v1-v8)\n+ hiperparametre araması, çoklu-seed", tint="white", fs=8.5)
    ok(ax, (2.2, 3.8), (2.2, 3.1))
    kutu(ax, (0.3, 2.1), 3.8, 1.0, "Satın alma niyeti tahmini\n(F1-optimal eşik, istatistiksel test)", tint="#e8f1fc", fs=8.5, fw="bold")

    # 4b) Anomali tespiti dalı
    kutu(ax, (5.9, 5.5), 3.8, 1.0, "Özellik mühendisliği\n(event hızı, ürün çeşitliliği, kategori çeşitliliği)", tint="white", fs=8.5)
    ok(ax, (7.8, 5.5), (7.8, 4.8))
    kutu(ax, (5.9, 3.8), 3.8, 1.0, "Isolation Forest  +  GRU Autoencoder\n(sentetik bot testi, seed kararlılığı)", tint="white", fs=8.5)
    ok(ax, (7.8, 3.8), (7.8, 3.1))
    kutu(ax, (5.9, 2.1), 3.8, 1.0, "Anormal/bot oturum tespiti\n(sürekli anomali skoru)", tint="#e8f1fc", fs=8.5, fw="bold")

    # 5) Bütünleşik sentez + çapraz doğrulama
    ok(ax, (2.2, 2.1), (4.3, 1.2))
    ok(ax, (7.8, 2.1), (5.7, 1.2))
    kutu(ax, (1.9, 0.2), 6.2, 1.0,
         "Bütünleşik sentez  +  çapraz veri seti doğrulaması\n(Yoochoose: davranış bulgusu, CSIC 2010: anomali AUC=0.815)",
         tint="#fde8db", fs=8.7, fw="bold")

    fig.suptitle("Hibrit Pipeline Mimarisi", fontsize=13.5, fontweight="bold", y=0.9)
    fig.savefig(f"{CIKTI}/08_pipeline_mimarisi.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("Kaydedildi -> 08_pipeline_mimarisi.png")


if __name__ == "__main__":
    os.makedirs(CIKTI, exist_ok=True)
    fig_model_karsilastirma()
    fig_pr_roc_csic2010()
    fig_oturum_uzunlugu()
    fig_pipeline()
    print("\nTüm görseller gorseller/ altına kaydedildi.")
