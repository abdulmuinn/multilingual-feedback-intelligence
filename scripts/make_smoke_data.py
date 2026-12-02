"""SYNTHETIC data only for deployment smoke testing; never use in paper metrics."""
from pathlib import Path
import pandas as pd
DATA = Path(__file__).resolve().parents[1] / 'data_smoke'
examples={
 'ind':{'negative':['Pelayanan sangat buruk','Pengiriman lama sekali','Kualitas produk mengecewakan'], 'neutral':['Barang sudah sampai','Pesanan diproses hari ini','Toko buka pukul sembilan'],'positive':['Produk sangat bagus','Pelayanan sangat ramah','Pengiriman cepat sekali']},
 'eng':{'negative':['Very poor service','Delivery was delayed','Product quality is awful'],'neutral':['My order has arrived','The store opens today','Payment was received'],'positive':['Excellent product quality','Very friendly support','Fast and reliable delivery']},
 'jav':{'negative':['Pelayanane elek tenan','Barang tekan telat','Aku kecewa karo produke'],'neutral':['Barang wis teka','Toko buka dina iki','Pesanan lagi diproses'],'positive':['Pelayanane apik tenan','Barang iki pancen apik','Pangiriman cepet banget']}}
for lang, categories in examples.items():
    for i, split in enumerate(['train', 'validation', 'test']):
        rows = []

        for label, sentences in categories.items():
            rows.append({
                'id': f'{i}_{label}',
                'text': sentences[i],
                'label': label
            })

        dest = DATA / lang / f'{split}.csv'
        dest.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(dest, index=False)

print('Data sintetis dibuat di data_smoke/. BUKAN untuk evaluasi resmi.')