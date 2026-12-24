"""
GRU v6: ürün kimliği yerine kategori embedding'i kullanır.
"""

import copy
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix

torch.manual_seed(42)

# 1) item -> kategori eşlemesi + prefix üretimi
kategori_eslesme = pd.read_csv("outputs/item_kategori_eslemesi.csv")
itemid_to_kategori = dict(zip(kategori_eslesme["itemid"], kategori_eslesme["categoryid"]))
print(f"Kategori eşlemesi: {len(itemid_to_kategori):,} item")

df_events = pd.read_csv("outputs/events_with_sessions.csv")
df_oturum = pd.read_csv("outputs/session_features.csv")

gecerli_session_id = df_oturum[df_oturum["event_sayisi"] > 1]["session_id"]
df_events = df_events[df_events["session_id"].isin(gecerli_session_id)].copy()
df_events = df_events.sort_values(["session_id", "timestamp", "orijinal_sira"])

EVENT_KODU = {"view": 0, "addtocart": 1, "transaction": 2}
df_events["event_kod"] = df_events["event"].map(EVENT_KODU)

kayitlar = []
for session_id, grup in df_events.groupby("session_id", sort=False):
    event_kodlari = grup["event_kod"].tolist()
    item_idler = grup["itemid"].tolist()
    n = len(event_kodlari)

    t = None
    for idx, kod in enumerate(event_kodlari):
        if kod == 2:
            t = idx
            break
    if t is not None:
        max_uzunluk, etiket = t, 1
    else:
        max_uzunluk, etiket = n - 1, 0

    for uzunluk in range(1, max_uzunluk + 1):
        kayitlar.append({
            "session_id": session_id,
            "prefix_uzunluk": uzunluk,
            "event_dizisi": event_kodlari[:uzunluk],
            "item_dizisi": item_idler[:uzunluk],
            "etiket": etiket,
        })

df_egitim = pd.DataFrame(kayitlar)
df_egitim = df_egitim.merge(df_oturum[["session_id", "baslangic_ts"]], on="session_id", how="left")
kesme_1 = df_egitim["baslangic_ts"].quantile(0.70)
kesme_2 = df_egitim["baslangic_ts"].quantile(0.85)
df_egitim["split"] = np.where(df_egitim["baslangic_ts"] <= kesme_1, "train",
                        np.where(df_egitim["baslangic_ts"] <= kesme_2, "val", "test"))

train_df = df_egitim[df_egitim["split"] == "train"].reset_index(drop=True)
val_df = df_egitim[df_egitim["split"] == "val"].reset_index(drop=True)
test_df = df_egitim[df_egitim["split"] == "test"].reset_index(drop=True)
print(f"Train: {len(train_df):,} | Val: {len(val_df):,} | Test: {len(test_df):,}")

# 2) Kategori vocab (0=pad, 1=UNK -- eşlemesi olmayan %9.3 dahil)
tum_kategoriler = sorted(set(itemid_to_kategori.values()))
kategori_to_idx = {kat: idx + 2 for idx, kat in enumerate(tum_kategoriler)}
KATEGORI_VOCAB_BOYUTU = len(tum_kategoriler) + 2
print(f"Kategori vocab boyutu: {KATEGORI_VOCAB_BOYUTU:,}")

def item_dizisini_kategoriye_kodla(dizi):
    return [kategori_to_idx.get(itemid_to_kategori.get(itemid, -1), 1) for itemid in dizi]

# 3) Dataset / DataLoader
class OturumDataset(Dataset):
    def __init__(self, dataframe):
        self.event_diziler = dataframe["event_dizisi"].tolist()
        self.item_diziler = dataframe["item_dizisi"].tolist()
        self.etiketler = dataframe["etiket"].tolist()

    def __len__(self):
        return len(self.event_diziler)

    def __getitem__(self, idx):
        event_dizi = [kod + 1 for kod in self.event_diziler[idx]]
        kategori_dizi = item_dizisini_kategoriye_kodla(self.item_diziler[idx])
        return (torch.tensor(event_dizi, dtype=torch.long),
                torch.tensor(kategori_dizi, dtype=torch.long),
                self.etiketler[idx])

def collate_fn(batch):
    event_diziler, kategori_diziler, etiketler = zip(*batch)
    uzunluklar = torch.tensor([len(d) for d in event_diziler], dtype=torch.long)
    event_dolgulu = pad_sequence(event_diziler, batch_first=True, padding_value=0)
    kategori_dolgulu = pad_sequence(kategori_diziler, batch_first=True, padding_value=0)
    etiketler = torch.tensor(etiketler, dtype=torch.float32)
    return event_dolgulu, kategori_dolgulu, uzunluklar, etiketler

BATCH_SIZE = 512
train_loader = DataLoader(OturumDataset(train_df), batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)
val_loader = DataLoader(OturumDataset(val_df), batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)
test_loader = DataLoader(OturumDataset(test_df), batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)

# 4) Model
class SatinAlmaGRU_v6(nn.Module):
    def __init__(self, event_vocab=3, kategori_vocab=KATEGORI_VOCAB_BOYUTU,
                 event_embed=16, kategori_embed=16, gizli_boyutu=64, dropout_orani=0.3):
        super().__init__()
        self.event_embedding = nn.Embedding(event_vocab, event_embed, padding_idx=0)
        self.kategori_embedding = nn.Embedding(kategori_vocab, kategori_embed, padding_idx=0)
        self.gru = nn.GRU(event_embed + kategori_embed, gizli_boyutu, batch_first=True)
        self.dropout = nn.Dropout(dropout_orani)
        self.fc = nn.Linear(gizli_boyutu, 1)

    def forward(self, event_dizi, kategori_dizi, uzunluklar):
        e = self.event_embedding(event_dizi)
        k = self.kategori_embedding(kategori_dizi)
        birlesik = torch.cat([e, k], dim=-1)
        paketli = pack_padded_sequence(birlesik, uzunluklar.cpu(), batch_first=True, enforce_sorted=False)
        _, son_gizli = self.gru(paketli)
        son_gizli = son_gizli.squeeze(0)
        son_gizli = self.dropout(son_gizli)
        logit = self.fc(son_gizli).squeeze(-1)
        return logit

model = SatinAlmaGRU_v6()
print(f"Model parametre sayısı: {sum(p.numel() for p in model.parameters()):,}")

pos_oran = train_df["etiket"].mean()
pos_weight = torch.tensor((1 - pos_oran) / pos_oran, dtype=torch.float32)
kayip_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

def degerlendir(loader):
    model.eval()
    tahminler, etiketler_list, kayiplar = [], [], []
    with torch.no_grad():
        for event_dizi, kategori_dizi, uzunluklar, etiket in loader:
            logit = model(event_dizi, kategori_dizi, uzunluklar)
            kayiplar.append(kayip_fn(logit, etiket).item() * len(etiket))
            tahmin = (torch.sigmoid(logit) >= 0.5).float()
            tahminler.extend(tahmin.tolist())
            etiketler_list.extend(etiket.tolist())
    return sum(kayiplar) / len(etiketler_list), f1_score(etiketler_list, tahminler, zero_division=0), tahminler, etiketler_list

# 5) Eğitim (en iyi checkpoint validation ile)
EPOCH_SAYISI = 3
en_iyi_val_f1, en_iyi_agirliklar, en_iyi_epoch = -1, None, None

for epoch in range(1, EPOCH_SAYISI + 1):
    model.train()
    baslangic = time.time()
    toplam_kayip = 0.0
    for event_dizi, kategori_dizi, uzunluklar, etiket in train_loader:
        optimizer.zero_grad()
        logit = model(event_dizi, kategori_dizi, uzunluklar)
        kayip = kayip_fn(logit, etiket)
        kayip.backward()
        optimizer.step()
        toplam_kayip += kayip.item() * len(etiket)
    train_kayip = toplam_kayip / len(train_df)

    val_kayip, val_f1, _, _ = degerlendir(val_loader)
    sure = time.time() - baslangic
    print(f"Epoch {epoch}/{EPOCH_SAYISI} - train_kayip: {train_kayip:.4f} - "
          f"val_kayip: {val_kayip:.4f} - val_F1: {val_f1:.4f} - süre: {sure:.1f}sn")

    if val_f1 > en_iyi_val_f1:
        en_iyi_val_f1 = val_f1
        en_iyi_agirliklar = copy.deepcopy(model.state_dict())
        en_iyi_epoch = epoch

print(f"\nEn iyi epoch: {en_iyi_epoch} (val_F1={en_iyi_val_f1:.4f})")
model.load_state_dict(en_iyi_agirliklar)

_, _, test_tahmin, test_etiket = degerlendir(test_loader)

print("\n" + "=" * 60)
print(f"TEST SETİ SONUÇLARI (GRU v6 - kategori embedding, epoch {en_iyi_epoch})")
print("=" * 60)
print(f"Accuracy : {accuracy_score(test_etiket, test_tahmin):.4f}")
print(f"Precision: {precision_score(test_etiket, test_tahmin, zero_division=0):.4f}")
print(f"Recall   : {recall_score(test_etiket, test_tahmin, zero_division=0):.4f}")
print(f"F1-score : {f1_score(test_etiket, test_tahmin, zero_division=0):.4f}")
print("\nKarmaşıklık matrisi:")
print(confusion_matrix(test_etiket, test_tahmin))

karsilastirma = pd.read_csv("outputs/model_karsilastirma.csv", index_col=0)
karsilastirma.loc["GRU v6 (kategori embedding)"] = [
    accuracy_score(test_etiket, test_tahmin),
    precision_score(test_etiket, test_tahmin, zero_division=0),
    recall_score(test_etiket, test_tahmin, zero_division=0),
    f1_score(test_etiket, test_tahmin, zero_division=0),
]
karsilastirma.to_csv("outputs/model_karsilastirma.csv")
print("\nGüncellenmiş karşılaştırma tablosu:")
print(karsilastirma.round(4).to_string())

torch.save(en_iyi_agirliklar, "outputs/gru_v6_model.pt")
print("\nModel kaydedildi -> outputs/gru_v6_model.pt")
