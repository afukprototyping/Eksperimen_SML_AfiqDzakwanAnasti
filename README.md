# Eksperimen_SML_AfiqDzakwanAnasti

Repositori **Kriteria 1 (Advance)** untuk submission akhir kelas *Membangun Sistem Machine Learning* (Dicoding).

## Dataset
- **IBM Telco Customer Churn** (`telco_churn_raw/Telco-Customer-Churn.csv`)
- Sumber publik: `https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv`
- Target: `Churn` (binary classification: `0` = No, `1` = Yes)

## Struktur Folder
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

## Cara Menjalankan Preprocessing Otomatis
```bash
pip install -r requirements.txt
python preprocessing/automate_AfiqDzakwanAnasti.py
```

Workflow GitHub Actions (`.github/workflows/preprocessing.yml`) akan otomatis menjalankan preprocessing setiap ada perubahan pada data mentah/skrip atau saat dipicu manual melalui `workflow_dispatch`, mengunggah artefak dataset hasil preprocessing, dan melakukan commit pembaruan ke repositori ini.
