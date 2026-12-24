"""
Lojistik Regresyon ve GRU v8 olasılıklarının ortalamasını dener.
"""

import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score,
                              precision_recall_curve)

def f1_optimal_esik(y_true, y_skor):
    precision, recall, esikler = precision_recall_curve(y_true, y_skor)
    f1ler = 2 * precision * recall / (precision + recall + 1e-12)
    en_iyi_idx = np.argmax(f1ler[:-1])
    return esikler[en_iyi_idx]

# 1) LR olasılıkları (train/val/test)
df = pd.read_pickle("outputs/gru_egitim_verisi.pkl")
df["addtocart_sayisi"] = df["event_dizisi"].apply(lambda dizi: sum(1 for kod in dizi if kod == 1))
train_df = df[df["split"] == "train"].reset_index(drop=True)
val_df = df[df["split"] == "val"].reset_index(drop=True)
test_df = df[df["split"] == "test"].reset_index(drop=True)

lr = LogisticRegression(class_weight="balanced", max_iter=1000)
lr.fit(train_df[["prefix_uzunluk", "addtocart_sayisi"]], train_df["etiket"])
lr_val_skor = lr.predict_proba(val_df[["prefix_uzunluk", "addtocart_sayisi"]])[:, 1]
lr_test_skor = lr.predict_proba(test_df[["prefix_uzunluk", "addtocart_sayisi"]])[:, 1]

# 2) GRU v8 olasılıkları (kayıtlı ağırlıklarla inference -- yeniden eğitim YOK)
SUPHELI_10 = [1150086, 861299, 757355, 350566, 684514, 152963, 530559, 890980, 76757, 994820]
with open("outputs/en_iyi_hiperparametreler.json") as f:
    KONFIG = json.load(f)

kategori_eslesme = pd.read_csv("outputs/item_kategori_eslemesi.csv")
itemid_to_kategori = dict(zip(kategori_eslesme["itemid"], kategori_eslesme["categoryid"]))

# vocab'ı GRU v8 script'indeki (30) AYNI mantıkla train split'ten kur
# (GRU v8 eğitiminde train'den şüpheli 10 kullanıcı çıkarılmıştı -- vocab da o veriden kuruldu)
train_df_vocab_kaynagi = train_df[~train_df["visitorid"].isin(SUPHELI_10)]
tum_kategoriler = sorted(set(itemid_to_kategori.values()))
kategori_to_idx = {kat: idx + 2 for idx, kat in enumerate(tum_kategoriler)}
KATEGORI_VOCAB_BOYUTU = len(tum_kategoriler) + 2

def item_dizisini_kategoriye_kodla(dizi):
    return [kategori_to_idx.get(itemid_to_kategori.get(itemid, -1), 1) for itemid in dizi]

class OturumDataset(Dataset):
    def __init__(self, dataframe):
        self.event_diziler = dataframe["event_dizisi"].tolist()
        self.item_diziler = dataframe["item_dizisi"].tolist()
        self.etiketler = dataframe["etiket"].tolist()
    def __len__(self): return len(self.event_diziler)
    def __getitem__(self, idx):
        event_dizi = [kod + 1 for kod in self.event_diziler[idx]]
        kategori_dizi = item_dizisini_kategoriye_kodla(self.item_diziler[idx])
        return torch.tensor(event_dizi, dtype=torch.long), torch.tensor(kategori_dizi, dtype=torch.long), self.etiketler[idx]

def collate_fn(batch):
    event_diziler, kategori_diziler, etiketler = zip(*batch)
    uzunluklar = torch.tensor([len(d) for d in event_diziler], dtype=torch.long)
    return (pad_sequence(event_diziler, batch_first=True, padding_value=0),
            pad_sequence(kategori_diziler, batch_first=True, padding_value=0),
            uzunluklar, torch.tensor(etiketler, dtype=torch.float32))

class SatinAlmaGRU_v8(nn.Module):
    def __init__(self, event_vocab=3, kategori_vocab=KATEGORI_VOCAB_BOYUTU,
                 event_embed=16, kategori_embed=32, gizli_boyutu=128, dropout_orani=0.1):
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
        return self.fc(self.dropout(son_gizli.squeeze(0))).squeeze(-1)

model = SatinAlmaGRU_v8(event_embed=int(KONFIG["event_embed"]), kategori_embed=int(KONFIG["kategori_embed"]),
                         gizli_boyutu=int(KONFIG["gizli_boyutu"]), dropout_orani=float(KONFIG["dropout_orani"]))
model.load_state_dict(torch.load("outputs/gru_v8_model.pt"))
model.eval()

def gru_skor_hesapla(dataframe):
    loader = DataLoader(OturumDataset(dataframe), batch_size=512, shuffle=False, collate_fn=collate_fn)
    skorlar = []
    with torch.no_grad():
        for event_dizi, kategori_dizi, uzunluklar, _ in loader:
            logit = model(event_dizi, kategori_dizi, uzunluklar)
            skorlar.extend(torch.sigmoid(logit).tolist())
    return np.array(skorlar)

gru_val_skor = gru_skor_hesapla(val_df)
gru_test_skor = gru_skor_hesapla(test_df)

# 3) Ensemble: basit olasılık ortalaması
ensemble_val_skor = (lr_val_skor + gru_val_skor) / 2
ensemble_test_skor = (lr_test_skor + gru_test_skor) / 2

ensemble_esik = f1_optimal_esik(val_df["etiket"], ensemble_val_skor)
ensemble_tahmin = (ensemble_test_skor >= ensemble_esik).astype(int)

# karşılaştırma için LR ve GRU'yu da AYNI (F1-optimal) eşik prensibiyle değerlendirelim
lr_esik = f1_optimal_esik(val_df["etiket"], lr_val_skor)
gru_esik = f1_optimal_esik(val_df["etiket"], gru_val_skor)
lr_tahmin = (lr_test_skor >= lr_esik).astype(int)
gru_tahmin = (gru_test_skor >= gru_esik).astype(int)

print("=" * 60)
print("ENSEMBLE SONUÇLARI (hepsi validation-türetilmiş F1-optimal eşikle)")
print("=" * 60)
for isim, tahmin in [("Lojistik Regresyon", lr_tahmin), ("GRU v8", gru_tahmin), ("Ensemble (LR+GRU ort.)", ensemble_tahmin)]:
    print(f"{isim:25s}: Accuracy={accuracy_score(test_df['etiket'], tahmin):.4f}  "
          f"Precision={precision_score(test_df['etiket'], tahmin, zero_division=0):.4f}  "
          f"Recall={recall_score(test_df['etiket'], tahmin, zero_division=0):.4f}  "
          f"F1={f1_score(test_df['etiket'], tahmin, zero_division=0):.4f}")
