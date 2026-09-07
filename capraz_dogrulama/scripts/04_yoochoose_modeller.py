import copy
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score,
                              confusion_matrix, precision_recall_curve)

def f1_optimal_esik(y_val_true, y_val_skor):
    """Validation setinden F1-maksimize eden olasılık eşiğini türetir (sabit 0.5 yerine)."""
    precision, recall, esikler = precision_recall_curve(y_val_true, y_val_skor)
    f1ler = 2 * precision * recall / (precision + recall + 1e-12)
    en_iyi_idx = np.argmax(f1ler[:-1])
    return esikler[en_iyi_idx]

torch.manual_seed(42)
VERI_YOLU = "capraz_dogrulama/veri/yoochoose/"

df = pd.read_pickle(VERI_YOLU + "yoochoose_egitim_verisi.pkl")
df["benzersiz_urun_sayisi"] = df["item_dizisi"].apply(lambda d: len(set(d)))
df["tekrar_sayisi"] = df["prefix_uzunluk"] - df["benzersiz_urun_sayisi"]

train_df = df[df["split"] == "train"].reset_index(drop=True)
val_df = df[df["split"] == "val"].reset_index(drop=True)
test_df = df[df["split"] == "test"].reset_index(drop=True)

sonuclar = {}
def degerlendir_ve_kaydet(isim, y_true, y_pred):
    sonuclar[isim] = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }

# 1) Çoğunluk sınıfı baseline
degerlendir_ve_kaydet("Çoğunluk sınıfı", test_df["etiket"], np.zeros(len(test_df)))

# 2) Lojistik Regresyon (F1-optimal eşik, validation'dan türetilir)
lr = LogisticRegression(class_weight="balanced", max_iter=1000)
lr.fit(train_df[["prefix_uzunluk", "tekrar_sayisi"]], train_df["etiket"])
lr_val_skor = lr.predict_proba(val_df[["prefix_uzunluk", "tekrar_sayisi"]])[:, 1]
lr_esik = f1_optimal_esik(val_df["etiket"], lr_val_skor)
print(f"LR için validation'dan türetilen F1-optimal eşik: {lr_esik:.4f} (varsayılan 0.5 yerine)")

lr_test_skor = lr.predict_proba(test_df[["prefix_uzunluk", "tekrar_sayisi"]])[:, 1]
lr_tahmin = (lr_test_skor >= lr_esik).astype(int)
degerlendir_ve_kaydet("Lojistik Regresyon", test_df["etiket"], lr_tahmin)
print(f"LR katsayıları: prefix_uzunluk={lr.coef_[0][0]:.4f}, tekrar_sayisi={lr.coef_[0][1]:.4f}")

# 3) GRU (sadece kategori embedding -- event-tipi yok)
tum_kategoriler = train_df["kategori_dizisi"].explode()
kategori_sayaci = tum_kategoriler.value_counts()
sik_kategoriler = kategori_sayaci[kategori_sayaci >= 3].index.tolist()
kategori_to_idx = {kat: idx + 2 for idx, kat in enumerate(sik_kategoriler)}  # 0=pad, 1=UNK
KATEGORI_VOCAB = len(sik_kategoriler) + 2
print(f"Kategori vocab boyutu: {KATEGORI_VOCAB}")

def kategori_kodla(dizi):
    return [kategori_to_idx.get(k, 1) for k in dizi]

class OturumDataset(Dataset):
    def __init__(self, dataframe):
        self.kategori_diziler = dataframe["kategori_dizisi"].tolist()
        self.etiketler = dataframe["etiket"].tolist()
    def __len__(self): return len(self.kategori_diziler)
    def __getitem__(self, idx):
        return torch.tensor(kategori_kodla(self.kategori_diziler[idx]), dtype=torch.long), self.etiketler[idx]

def collate_fn(batch):
    diziler, etiketler = zip(*batch)
    uzunluklar = torch.tensor([len(d) for d in diziler], dtype=torch.long)
    return pad_sequence(diziler, batch_first=True, padding_value=0), uzunluklar, torch.tensor(etiketler, dtype=torch.float32)

BATCH_SIZE = 256
train_loader = DataLoader(OturumDataset(train_df), batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)
val_loader = DataLoader(OturumDataset(val_df), batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)
test_loader = DataLoader(OturumDataset(test_df), batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)

class KategoriGRU(nn.Module):
    def __init__(self, kategori_vocab=KATEGORI_VOCAB, kategori_embed=32, gizli_boyutu=64, dropout_orani=0.3):
        super().__init__()
        self.kategori_embedding = nn.Embedding(kategori_vocab, kategori_embed, padding_idx=0)
        self.gru = nn.GRU(kategori_embed, gizli_boyutu, batch_first=True)
        self.dropout = nn.Dropout(dropout_orani)
        self.fc = nn.Linear(gizli_boyutu, 1)
    def forward(self, kategori_dizi, uzunluklar):
        k = self.kategori_embedding(kategori_dizi)
        paketli = pack_padded_sequence(k, uzunluklar.cpu(), batch_first=True, enforce_sorted=False)
        _, gizli = self.gru(paketli)
        return self.fc(self.dropout(gizli.squeeze(0))).squeeze(-1)

model = KategoriGRU()
print(f"GRU parametre sayısı: {sum(p.numel() for p in model.parameters()):,}")

pos_oran = train_df["etiket"].mean()
pos_weight = torch.tensor((1 - pos_oran) / pos_oran, dtype=torch.float32)
kayip_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

def skor_hesapla(loader):
    """0.5 sabit eşiği yerine ham olasılık skorlarını döndürür -- eşik ayrıca türetilecek."""
    model.eval()
    skorlar, etiketler_list = [], []
    with torch.no_grad():
        for kategori_dizi, uzunluklar, etiket in loader:
            logit = model(kategori_dizi, uzunluklar)
            skorlar.extend(torch.sigmoid(logit).tolist())
            etiketler_list.extend(etiket.tolist())
    return np.array(skorlar), np.array(etiketler_list)

def degerlendir_model(loader):
    """Checkpoint seçimi için hızlı val_F1 (0.5 sabit eşikle, sadece epoch karşılaştırması için)."""
    skorlar, etiketler_list = skor_hesapla(loader)
    tahminler = (skorlar >= 0.5).astype(int)
    return f1_score(etiketler_list, tahminler, zero_division=0), tahminler, etiketler_list

EPOCH_SAYISI = 5
en_iyi_val_f1, en_iyi_agirliklar, en_iyi_epoch = -1, None, None
for epoch in range(1, EPOCH_SAYISI + 1):
    model.train()
    baslangic = time.time()
    for kategori_dizi, uzunluklar, etiket in train_loader:
        optimizer.zero_grad()
        kayip = kayip_fn(model(kategori_dizi, uzunluklar), etiket)
        kayip.backward()
        optimizer.step()
    val_f1, _, _ = degerlendir_model(val_loader)
    print(f"Epoch {epoch}/{EPOCH_SAYISI} - val_F1: {val_f1:.4f} - süre: {time.time()-baslangic:.1f}sn")
    if val_f1 > en_iyi_val_f1:
        en_iyi_val_f1, en_iyi_agirliklar, en_iyi_epoch = val_f1, copy.deepcopy(model.state_dict()), epoch

print(f"\nEn iyi epoch: {en_iyi_epoch} (val_F1={en_iyi_val_f1:.4f})")
model.load_state_dict(en_iyi_agirliklar)

# F1-optimal eşik, YİNE validation'dan türetilir (LR ile birebir aynı prensip)
gru_val_skor, gru_val_etiket = skor_hesapla(val_loader)
gru_esik = f1_optimal_esik(gru_val_etiket, gru_val_skor)
print(f"GRU için validation'dan türetilen F1-optimal eşik: {gru_esik:.4f} (varsayılan 0.5 yerine)")

gru_test_skor, gru_etiket = skor_hesapla(test_loader)
gru_tahmin = (gru_test_skor >= gru_esik).astype(int)
degerlendir_ve_kaydet("GRU (sadece kategori)", gru_etiket, gru_tahmin)

# Sonuç tablosu
tablo = pd.DataFrame(sonuclar).T[["accuracy", "precision", "recall", "f1"]].round(4)
print("\n" + "=" * 60)
print("YOOCHOOSE SONUÇ TABLOSU")
print("=" * 60)
print(tablo.to_string())
print(f"\n[KARŞILAŞTIRMA İÇİN] Retailrocket'ta: LR F1=0.330, en iyi GRU F1=0.310 (LR kazandı)")
print(f"Yoochoose'ta (daha uzun oturumlar, medyan=2 vs Retailrocket medyan=1):")
if tablo.loc["GRU (sadece kategori)", "f1"] > tablo.loc["Lojistik Regresyon", "f1"]:
    print("  -> GRU, LR'yi GEÇTİ. Oturum uzunluğu hipotezi DESTEKLENİYOR.")
else:
    print("  -> GRU yine LR'yi geçemedi. Bu, session-length hipotezini zayıflatıyor veya")
    print("     başka faktörlerin (örn. tek sinyal olarak kategori embedding'in zayıflığı) devrede olduğunu gösteriyor.")

tablo.to_csv(VERI_YOLU + "yoochoose_model_karsilastirma.csv")
print(f"\nKaydedildi -> {VERI_YOLU}yoochoose_model_karsilastirma.csv")
