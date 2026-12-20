# Eksperimen SML - Telco Customer Churn

Repositori eksperimen data, eksplorasi (EDA), dan otomatisasi *data preprocessing* pada dataset **IBM Telco Customer Churn** oleh **Afiq Dzakwan Anasti**.

## Informasi Dataset
- **Nama Dataset:** IBM Telco Customer Churn (`telco_churn_raw/Telco-Customer-Churn.csv`)
- **Sumber:** `https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv`
- **Jumlah Data Awal:** 7.043 baris, 21 kolom
- **Target:** `Churn` (`0` = Tidak Churn, `1` = Churn)

## Struktur Direktori
```text
Eksperimen_SML_AfiqDzakwanAnasti/
├── .github/workflows/preprocessing.yml
├── telco_churn_raw/
│   └── Telco-Customer-Churn.csv
├── preprocessing/
│   ├── Eksperimen_AfiqDzakwanAnasti.ipynb
│   ├── automate_AfiqDzakwanAnasti.py
│   └── telco_churn_preprocessing/
│       ├── train_processed.csv
│       ├── test_processed.csv
│       ├── preprocessor.joblib
│       └── feature_columns.csv
├── requirements.txt
└── README.md
```

## Menjalankan Preprocessing Secara Lokal
```bash
pip install -r requirements.txt
python preprocessing/automate_AfiqDzakwanAnasti.py
```

Selain dijalankan secara lokal, repositori ini dilengkapi workflow GitHub Actions (`.github/workflows/preprocessing.yml`) untuk menjalankan ulang skrip `automate_AfiqDzakwanAnasti.py` secara otomatis ketika ada pembaruan pada data mentah atau skrip preprocessing.
