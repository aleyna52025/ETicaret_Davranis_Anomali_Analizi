"""
GRU v5: her adıma, bir önceki event'ten bu yana geçen süreyi ekler.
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

# 1) Prefix üretimi (script 08 ile aynı leakage kuralı) + zaman farkı dizisi
print("Prefix veri seti (zaman farkı dahil) üretiliyor...")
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
    zaman_damgalari = grup["timestamp"].tolist()

    # zaman farkı (saniye): ilk event=0, sonrakiler bir öncekine göre
    zaman_farklari = [0.0]
    for k in range(1, len(zaman_damgalari)):
        fark_sn = (zaman_damgalari[k] - zaman_damgalari[k - 1]) / 1000.0
        zaman_farklari.append(fark_sn)

    n = len(event_kodlari)
    t = None
    for idx, kod in enumerate(event_kodlari):
        if kod == 2:
            t = idx
            break

    if t is not None:
        max_uzunluk = t
        etiket = 1
    else:
        max_uzunluk = n - 1
        etiket = 0

    for uzunluk in range(1, max_uzunluk + 1):
        kayitlar.append({
            "session_id": session_id,
            "prefix_uzunluk": uzunluk,
            "event_dizisi": event_kodlari[:uzunluk],
            "item_dizisi": item_idler[:uzunluk],
            "zaman_farki_dizisi": zaman_farklari[:uzunluk],
            "etiket": etiket,
        })

df_egitim = pd.DataFrame(kayitlar)
df_egitim = df_egitim.merge(df_oturum[["session_id", "baslangic_ts"]], on="session_id", how="left")

# aynı split sınırları (Hafta 3'te kararlaştırılan %70/%15/%15, zaman bazlı)
kesme_1 = df_egitim["baslangic_ts"].quantile(0.70)
kesme_2 = df_egitim["baslangic_ts"].quantile(0.85)
df_egitim["split"] = np.where(df_egitim["baslangic_ts"] <= kesme_1, "train",
                        np.where(df_egitim["baslangic_ts"] <= kesme_2, "val", "test"))

print(f"Toplam prefix örneği: {len(df_egitim):,}")
print(df_egitim["split"].value_counts())

train_df = df_egitim[df_egitim["split"] == "train"].reset_index(drop=True)
val_df = df_egitim[df_egitim["split"] == "val"].reset_index(drop=True)
test_df = df_egitim[df_egitim["split"] == "test"].reset_index(drop=True)

# zaman farkı: log1p + standardizasyon (SADECE train'den istatistik)
def log1p_donustur(dizi):
    return [np.log1p(max(v, 0.0)) for v in dizi]

tum_train_farklari = [v for dizi in train_df["zaman_farki_dizisi"] for v in log1p_donustur(dizi)]
zaman_mean = float(np.mean(tum_train_farklari))
zaman_std = float(np.std(tum_train_farklari)) + 1e-6
print(f"zaman farkı (log1p) -> mean={zaman_mean:.3f}, std={zaman_std:.3f}")

# 2) item vocab (v3 ile aynı eşik)
MIN_GECME_SAYISI = 50
frekans = {}
for dizi in train_df["item_dizisi"]:
    for itemid in dizi:
        frekans[itemid] = frekans.get(itemid, 0) + 1
sik_gorulen_urunler = [itemid for itemid, sayi in frekans.items() if sayi >= MIN_GECME_SAYISI]
itemid_to_idx = {itemid: idx + 2 for idx, itemid in enumerate(sik_gorulen_urunler)}
ITEM_VOCAB_BOYUTU = len(sik_gorulen_urunler) + 2
print(f"item vocab boyutu: {ITEM_VOCAB_BOYUTU:,}")

def item_dizisini_kodla(dizi):
    return [itemid_to_idx.get(itemid, 1) for itemid in dizi]

# 3) Dataset / DataLoader
class OturumDataset(Dataset):
    def __init__(self, dataframe):
        self.event_diziler = dataframe["event_dizisi"].tolist()
        self.item_diziler = dataframe["item_dizisi"].tolist()
        self.zaman_diziler = dataframe["zaman_farki_dizisi"].tolist()
        self.etiketler = dataframe["etiket"].tolist()

    def __len__(self):
        return len(self.event_diziler)

    def __getitem__(self, idx):
        event_dizi = [kod + 1 for kod in self.event_diziler[idx]]
        item_dizi = item_dizisini_kodla(self.item_diziler[idx])
        zaman_dizi = [(v - zaman_mean) / zaman_std for v in log1p_donustur(self.zaman_diziler[idx])]
        return (torch.tensor(event_dizi, dtype=torch.long),
                torch.tensor(item_dizi, dtype=torch.long),
                torch.tensor(zaman_dizi, dtype=torch.float32),
                self.etiketler[idx])

def collate_fn(batch):
    event_diziler, item_diziler, zaman_diziler, etiketler = zip(*batch)
    uzunluklar = torch.tensor([len(d) for d in event_diziler], dtype=torch.long)
    event_dolgulu = pad_sequence(event_diziler, batch_first=True, padding_value=0)
    item_dolgulu = pad_sequence(item_diziler, batch_first=True, padding_value=0)
    zaman_dolgulu = pad_sequence(zaman_diziler, batch_first=True, padding_value=0.0)
    etiketler = torch.tensor(etiketler, dtype=torch.float32)
    return event_dolgulu, item_dolgulu, zaman_dolgulu, uzunluklar, etiketler

BATCH_SIZE = 512
train_loader = DataLoader(OturumDataset(train_df), batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)
val_loader = DataLoader(OturumDataset(val_df), batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)
test_loader = DataLoader(OturumDataset(test_df), batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)

# 4) Model: her adımda [event_embed ; item_embed ; zaman_farki] -> GRU
class SatinAlmaGRU_v5(nn.Module):
    def __init__(self, event_vocab=3, item_vocab=ITEM_VOCAB_BOYUTU,
                 event_embed=16, item_embed=32, gizli_boyutu=64, dropout_orani=0.3):
        super().__init__()
        self.event_embedding = nn.Embedding(event_vocab, event_embed, padding_idx=0)
        self.item_embedding = nn.Embedding(item_vocab, item_embed, padding_idx=0)
        self.gru = nn.GRU(event_embed + item_embed + 1, gizli_boyutu, batch_first=True)  # +1: zaman farkı
        self.dropout = nn.Dropout(dropout_orani)
        self.fc = nn.Linear(gizli_boyutu, 1)

    def forward(self, event_dizi, item_dizi, zaman_dizi, uzunluklar):
        e = self.event_embedding(event_dizi)
        i = self.item_embedding(item_dizi)
        z = zaman_dizi.unsqueeze(-1)  # [batch, max_len] -> [batch, max_len, 1]
        birlesik = torch.cat([e, i, z], dim=-1)
        paketli = pack_padded_sequence(birlesik, uzunluklar.cpu(), batch_first=True, enforce_sorted=False)
        _, son_gizli = self.gru(paketli)
        son_gizli = son_gizli.squeeze(0)
        son_gizli = self.dropout(son_gizli)
        logit = self.fc(son_gizli).squeeze(-1)
        return logit

model = SatinAlmaGRU_v5()
print(f"Model parametre sayısı: {sum(p.numel() for p in model.parameters()):,}")

pos_oran = train_df["etiket"].mean()
pos_weight = torch.tensor((1 - pos_oran) / pos_oran, dtype=torch.float32)
kayip_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

def degerlendir(loader):
    model.eval()
    tahminler, etiketler_list, kayiplar = [], [], []
    with torch.no_grad():
        for event_dizi, item_dizi, zaman_dizi, uzunluklar, etiket in loader:
            logit = model(event_dizi, item_dizi, zaman_dizi, uzunluklar)
            kayiplar.append(kayip_fn(logit, etiket).item() * len(etiket))
            tahmin = (torch.sigmoid(logit) >= 0.5).float()
            tahminler.extend(tahmin.tolist())
            etiketler_list.extend(etiket.tolist())
    return sum(kayiplar) / len(etiketler_list), f1_score(etiketler_list, tahminler, zero_division=0), tahminler, etiketler_list

# 5) Eğitim (en iyi checkpoint validation ile seçilir)
EPOCH_SAYISI = 3
en_iyi_val_f1 = -1
en_iyi_agirliklar = None
en_iyi_epoch = None

for epoch in range(1, EPOCH_SAYISI + 1):
    model.train()
    baslangic = time.time()
    toplam_kayip = 0.0
    for event_dizi, item_dizi, zaman_dizi, uzunluklar, etiket in train_loader:
        optimizer.zero_grad()
        logit = model(event_dizi, item_dizi, zaman_dizi, uzunluklar)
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

# 6) TEST -- sadece burada, bir kez
_, _, test_tahmin, test_etiket = degerlendir(test_loader)

print("\n" + "=" * 60)
print(f"TEST SETİ SONUÇLARI (GRU v5 - zaman farkı özellikli, epoch {en_iyi_epoch})")
print("=" * 60)
print(f"Accuracy : {accuracy_score(test_etiket, test_tahmin):.4f}")
print(f"Precision: {precision_score(test_etiket, test_tahmin, zero_division=0):.4f}")
print(f"Recall   : {recall_score(test_etiket, test_tahmin, zero_division=0):.4f}")
print(f"F1-score : {f1_score(test_etiket, test_tahmin, zero_division=0):.4f}")
print("\nKarmaşıklık matrisi:")
print(confusion_matrix(test_etiket, test_tahmin))

karsilastirma = pd.read_csv("outputs/model_karsilastirma.csv", index_col=0)
karsilastirma.loc["GRU v5 (zaman farki ozellikli)"] = [
    accuracy_score(test_etiket, test_tahmin),
    precision_score(test_etiket, test_tahmin, zero_division=0),
    recall_score(test_etiket, test_tahmin, zero_division=0),
    f1_score(test_etiket, test_tahmin, zero_division=0),
]
karsilastirma.to_csv("outputs/model_karsilastirma.csv")
print("\nGüncellenmiş karşılaştırma tablosu:")
print(karsilastirma.round(4).to_string())

torch.save(en_iyi_agirliklar, "outputs/gru_v5_model.pt")
print("\nModel kaydedildi -> outputs/gru_v5_model.pt")
