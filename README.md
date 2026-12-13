# Deteksi Penyakit Daun Tomat Menggunakan Algoritma YOLO Berbasis Deep Learning

Proyek UAS Deep Learning. Model: YOLOv8n (pretrained `yolov8n.pt`), dilatih 100 epoch.

## Dataset
- Sumber: Roboflow, workspace `tomato-leaf-diseases-0n4pp`, project `tomato-n9beu`, version 4 (format VOC).
- Anotasi XML dikonversi ke format YOLO TXT.
- Split 70/20/10 per kelompok foto asli (tanpa data leakage): train=701, val=200, test=100 gambar.
- Jumlah kelas: 10
- Kelas: bacterial_spot, early_blight, healthy, late_blight, leaf_mold, mosaic_virus, septoria_spot, spotted_spider_mites, target_spot, yellow_leaf_curl

## Hasil Evaluasi (best.pt)
| Split | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| val | 0.9654 | 0.9774 | 0.9824 | 0.8535 |
| test | 0.9598 | 0.9421 | 0.9878 | 0.8724 |

Metrik per kelas ada di `evaluation/`, grafik di `results/grafik/`, confusion matrix di `results/`.

## Struktur Folder
    dataset/      dataset format YOLO + data.yaml
    models/       best.pt, last.pt
    notebooks/    training_tomato.ipynb
    results/      hasil training, grafik, confusion matrix, contoh deteksi
    evaluation/   metrik val/test, laporan preprocessing, prediksi testing
    app.py        aplikasi Streamlit (memakai models/best.pt)

## Menjalankan Aplikasi

    pip install -r requirements.txt
    streamlit run app.py

## Fitur Web (Streamlit)
- Beranda: ringkasan proyek dan metrik hasil uji
- Eksplorasi Dataset: distribusi kelas, split, statistik gambar/bbox, contoh anotasi
- Deteksi Penyakit: upload/kamera, atur confidence & IoU, tabel deteksi, info penyakit, unduh hasil
- Performa Model: kurva training, metrik per kelas, confusion matrix, contoh deteksi
- Tentang: metodologi, teknologi, keterbatasan

## Catatan
- Training dijalankan di Google Colab (GPU) dengan seed 42.
- Semua angka di atas berasal dari evaluasi nyata model best.pt pada split val dan test.
