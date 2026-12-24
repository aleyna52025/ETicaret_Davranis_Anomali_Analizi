"""
GRU v4: GRU'nun son gizli durumunu, Lojistik Regresyon'un iki özelliğiyle birleştirir.
Standardizasyon istatistikleri yalnızca train'den hesaplanır.
"""

import copy
import time
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix

torch.manual_seed(42)

# 1) Veri + elle özellik (addtocart_sayisi) + vocab (v3 ile aynı)
df = pd.read_pickle("outputs/gru_egitim_verisi.pkl")
df["addtocart_sayisi"] = df["event_dizisi"].apply(lambda dizi: sum(1 for kod in dizi if kod == 1))

train_df = df[df["split"] == "train"].reset_index(drop=True)
val_df = df[df["split"] == "val"].reset_index(drop=True)
test_df = df[df["split"] == "test"].reset_index(drop=True)

# standardizasyon istatistikleri -- SADECE train'den
uzunluk_mean, uzunluk_std = train_df["prefix_uzunluk"].mean(), train_df["prefix_uzunluk"].std()
addtocart_mean, addtocart_std = train_df["addtocart_sayisi"].mean(), train_df["addtocart_sayisi"].std()
print(f"prefix_uzunluk   -> mean={uzunluk_mean:.3f}, std={uzunluk_std:.3f}")
print(f"addtocart_sayisi -> mean={addtocart_mean:.3f}, std={addtocart_std:.3f}")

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

# 2) Dataset / DataLoader
class OturumDataset(Dataset):
    def __init__(self, dataframe):
        self.event_diziler = dataframe["event_dizisi"].tolist()
        self.item_diziler = dataframe["item_dizisi"].tolist()
        self.prefix_uzunluk = dataframe["prefix_uzunluk"].tolist()
        self.addtocart_sayisi = dataframe["addtocart_sayisi"].tolist()
        self.etiketler = dataframe["etiket"].tolist()

    def __len__(self):
        return len(self.event_diziler)

    def __getitem__(self, idx):
        event_dizi = [kod + 1 for kod in self.event_diziler[idx]]
        item_dizi = item_dizisini_kodla(self.item_diziler[idx])
        u_std = (self.prefix_uzunluk[idx] - uzunluk_mean) / uzunluk_std
        a_std = (self.addtocart_sayisi[idx] - addtocart_mean) / addtocart_std
        ozellikler = torch.tensor([u_std, a_std], dtype=torch.float32)
        return (torch.tensor(event_dizi, dtype=torch.long),
                torch.tensor(item_dizi, dtype=torch.long),
                ozellikler,
                self.etiketler[idx])

def collate_fn(batch):
    event_diziler, item_diziler, ozellikler, etiketler = zip(*batch)
    uzunluklar = torch.tensor([len(d) for d in event_diziler], dtype=torch.long)
    event_dolgulu = pad_sequence(event_diziler, batch_first=True, padding_value=0)
    item_dolgulu = pad_sequence(item_diziler, batch_first=True, padding_value=0)
    ozellikler = torch.stack(ozellikler)
    etiketler = torch.tensor(etiketler, dtype=torch.float32)
    return event_dolgulu, item_dolgulu, uzunluklar, ozellikler, etiketler

BATCH_SIZE = 512
train_loader = DataLoader(OturumDataset(train_df), batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)
val_loader = DataLoader(OturumDataset(val_df), batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)
test_loader = DataLoader(OturumDataset(test_df), batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)

# 3) Model: GRU + elle özellikler birleşimi
class SatinAlmaGRU_v4_Hibrit(nn.Module):
    def __init__(self, event_vocab=3, item_vocab=ITEM_VOCAB_BOYUTU,
                 event_embed=16, item_embed=32, gizli_boyutu=64,
                 ekstra_ozellik_sayisi=2, dropout_orani=0.3):
        super().__init__()
        self.event_embedding = nn.Embedding(event_vocab, event_embed, padding_idx=0)
        self.item_embedding = nn.Embedding(item_vocab, item_embed, padding_idx=0)
        self.gru = nn.GRU(event_embed + item_embed, gizli_boyutu, batch_first=True)
        self.dropout = nn.Dropout(dropout_orani)
        # FC girdisi artik gizli_boyutu + ekstra ozellik sayisi kadar genis
        self.fc = nn.Linear(gizli_boyutu + ekstra_ozellik_sayisi, 1)

    def forward(self, event_dizi, item_dizi, uzunluklar, ozellikler):
        e = self.event_embedding(event_dizi)
        i = self.item_embedding(item_dizi)
        birlesik = torch.cat([e, i], dim=-1)
        paketli = pack_padded_sequence(birlesik, uzunluklar.cpu(), batch_first=True, enforce_sorted=False)
        _, son_gizli = self.gru(paketli)
        son_gizli = son_gizli.squeeze(0)
        son_gizli = self.dropout(son_gizli)
        # ---- HİBRİT BİRLEŞİM: GRU çıktısı + elle özellikler ----
        hibrit_vektor = torch.cat([son_gizli, ozellikler], dim=-1)
        logit = self.fc(hibrit_vektor).squeeze(-1)
        return logit

model = SatinAlmaGRU_v4_Hibrit()
print(f"Model parametre sayısı: {sum(p.numel() for p in model.parameters()):,}")

pos_oran = train_df["etiket"].mean()
pos_weight = torch.tensor((1 - pos_oran) / pos_oran, dtype=torch.float32)
kayip_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

def degerlendir(loader):
    model.eval()
    tahminler, etiketler_list, kayiplar = [], [], []
    with torch.no_grad():
        for event_dizi, item_dizi, uzunluklar, ozellikler, etiket in loader:
            logit = model(event_dizi, item_dizi, uzunluklar, ozellikler)
            kayiplar.append(kayip_fn(logit, etiket).item() * len(etiket))
            tahmin = (torch.sigmoid(logit) >= 0.5).float()
            tahminler.extend(tahmin.tolist())
            etiketler_list.extend(etiket.tolist())
    return sum(kayiplar) / len(etiketler_list), f1_score(etiketler_list, tahminler, zero_division=0), tahminler, etiketler_list

# 4) Eğitim: en iyi checkpoint validation ile seçilir
EPOCH_SAYISI = 3
en_iyi_val_f1 = -1
en_iyi_agirliklar = None
en_iyi_epoch = None

for epoch in range(1, EPOCH_SAYISI + 1):
    model.train()
    baslangic = time.time()
    toplam_kayip = 0.0
    for event_dizi, item_dizi, uzunluklar, ozellikler, etiket in train_loader:
        optimizer.zero_grad()
        logit = model(event_dizi, item_dizi, uzunluklar, ozellikler)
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

# 5) TEST -- sadece burada, bir kez
_, _, test_tahmin, test_etiket = degerlendir(test_loader)

print("\n" + "=" * 60)
print(f"TEST SETİ SONUÇLARI (GRU v4 - hibrit, epoch {en_iyi_epoch})")
print("=" * 60)
print(f"Accuracy : {accuracy_score(test_etiket, test_tahmin):.4f}")
print(f"Precision: {precision_score(test_etiket, test_tahmin, zero_division=0):.4f}")
print(f"Recall   : {recall_score(test_etiket, test_tahmin, zero_division=0):.4f}")
print(f"F1-score : {f1_score(test_etiket, test_tahmin, zero_division=0):.4f}")
print("\nKarmaşıklık matrisi:")
print(confusion_matrix(test_etiket, test_tahmin))

karsilastirma = pd.read_csv("outputs/model_karsilastirma.csv", index_col=0)
karsilastirma.loc["GRU v4 (hibrit: GRU + elle ozellikler)"] = [
    accuracy_score(test_etiket, test_tahmin),
    precision_score(test_etiket, test_tahmin, zero_division=0),
    recall_score(test_etiket, test_tahmin, zero_division=0),
    f1_score(test_etiket, test_tahmin, zero_division=0),
]
karsilastirma.to_csv("outputs/model_karsilastirma.csv")
print("\nGüncellenmiş karşılaştırma tablosu:")
print(karsilastirma.round(4).to_string())

torch.save(en_iyi_agirliklar, "outputs/gru_v4_model.pt")
print("\nModel kaydedildi -> outputs/gru_v4_model.pt")
