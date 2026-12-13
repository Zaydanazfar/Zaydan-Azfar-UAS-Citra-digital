import io
import json
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

# ====================== KONFIGURASI ======================
NAMA = "Nama Mahasiswa"
NIM = "NIM"
KAMPUS = "Nama Kampus"
MATKUL = "Deep Learning (UAS)"

BASE = Path(__file__).resolve().parent
MODEL_PATH = BASE / "models" / "best.pt"
RES, EVAL = BASE / "results", BASE / "evaluation"
GRAFIK = RES / "grafik"

st.set_page_config(page_title="TomatoScan AI", page_icon="🍅", layout="wide")

# ====================== STYLE ======================
st.markdown("""
<style>
.block-container {padding-top: 1.6rem; max-width: 1250px;}
.hero {background: linear-gradient(135deg,#b91c1c 0%,#ea580c 45%,#16a34a 100%);
  border-radius: 24px; padding: 46px 40px; color: white; margin-bottom: 22px;
  box-shadow: 0 12px 30px rgba(185,28,28,.25);}
.hero h1 {font-size: 2.6rem; margin: 0 0 8px 0; color: white;}
.hero p {font-size: 1.1rem; opacity: .95; margin: 0; max-width: 780px;}
.badge {display:inline-block; background: rgba(255,255,255,.2); border-radius: 999px;
  padding: 4px 14px; margin: 14px 8px 0 0; font-size: .85rem; backdrop-filter: blur(4px);}
.card {border: 1px solid rgba(128,128,128,.25); border-radius: 18px; padding: 20px 22px;
  background: rgba(128,128,128,.07); height: 100%;}
.card h4 {margin: 0 0 6px 0;}
.kpi {border-radius: 18px; padding: 18px 20px; color: white; text-align: center;
  box-shadow: 0 6px 16px rgba(0,0,0,.15);}
.kpi .v {font-size: 2rem; font-weight: 800; line-height: 1.1;}
.kpi .l {font-size: .85rem; opacity: .92; letter-spacing: .5px;}
.k1{background:linear-gradient(135deg,#dc2626,#f97316);} .k2{background:linear-gradient(135deg,#16a34a,#65a30d);}
.k3{background:linear-gradient(135deg,#2563eb,#06b6d4);} .k4{background:linear-gradient(135deg,#7c3aed,#db2777);}
.step {border-left: 4px solid #ea580c; padding: 8px 14px; margin: 8px 0;
  background: rgba(234,88,12,.08); border-radius: 0 12px 12px 0;}
.section-title {font-size: 1.5rem; font-weight: 700; margin: 8px 0 14px 0;}
[data-testid="stSidebar"] {border-right: 1px solid rgba(128,128,128,.2);}
footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)


# ====================== HELPER ======================
def show_img(x, caption=None):
    try:
        st.image(x, caption=caption, width="stretch")
    except TypeError:
        st.image(x, caption=caption, use_container_width=True)


def kpi(col, value, label, cls):
    col.markdown(f'<div class="kpi {cls}"><div class="v">{value}</div><div class="l">{label}</div></div>',
                 unsafe_allow_html=True)


@st.cache_data
def read_csv(path):
    p = Path(path)
    if not p.exists():
        return None
    df = pd.read_csv(p)
    df.columns = [c.strip() for c in df.columns]
    return df


@st.cache_data
def read_json(path):
    p = Path(path)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


@st.cache_resource
def load_model(path):
    from ultralytics import YOLO
    return YOLO(path)


def need(path, label):
    if not Path(path).exists():
        st.warning(f"{label} belum tersedia ({Path(path).relative_to(BASE)}). Jalankan cell terkait di notebook.")
        return False
    return True


# Informasi umum (bukan diagnosis pasti); dicocokkan dari kata kunci nama kelas
INFO = {
    "early blight": ("Disebabkan jamur *Alternaria solani*. Muncul bercak cokelat bercincin konsentris, biasanya mulai dari daun tua.",
                     "Buang daun terinfeksi, jaga jarak tanam, hindari menyiram daun, rotasi tanaman, pertimbangkan fungisida sesuai anjuran."),
    "late blight": ("Disebabkan *Phytophthora infestans*. Bercak basah kehijauan-kecokelatan yang cepat meluas, terutama saat lembap.",
                    "Isolasi/musnahkan tanaman terinfeksi, kurangi kelembapan, pakai varietas tahan, konsultasikan fungisida ke penyuluh."),
    "leaf mold": ("Disebabkan jamur *Passalora fulva*. Bercak kuning di permukaan atas dan lapisan beludru di bawah daun.",
                  "Perbaiki sirkulasi udara dan ventilasi, turunkan kelembapan, buang daun sakit."),
    "septoria": ("Disebabkan *Septoria lycopersici*. Bercak kecil bulat berpusat abu-abu dengan tepi gelap.",
                 "Buang daun bawah yang sakit, mulsa tanah, hindari percikan air, rotasi tanaman."),
    "bacterial spot": ("Disebabkan bakteri *Xanthomonas*. Bercak kecil gelap berair yang bisa disertai halo kuning.",
                       "Gunakan benih sehat, hindari bekerja saat daun basah, jaga sanitasi alat."),
    "target spot": ("Disebabkan *Corynespora cassiicola*. Bercak cokelat dengan cincin seperti target.",
                    "Tingkatkan sirkulasi udara, kurangi kelembapan daun, buang sisa tanaman sakit."),
    "yellow leaf curl": ("Virus yang ditularkan kutu kebul. Daun menggulung ke atas, menguning, dan tanaman kerdil.",
                         "Kendalikan kutu kebul, gunakan mulsa reflektif/perangkap kuning, cabut tanaman sakit."),
    "mosaic": ("Infeksi virus mosaik. Daun berpola belang hijau muda-tua dan bentuk daun tidak normal.",
               "Cabut tanaman terinfeksi, sterilkan alat, cuci tangan sebelum menyentuh tanaman sehat."),
    "spider mite": ("Serangan tungau laba-laba. Daun bercak kuning kecil, tampak berdebu, dan bisa ada jaring halus.",
                    "Semprot air bertekanan, jaga kelembapan, gunakan akarisida/predator alami bila perlu."),
    "healthy": ("Daun tampak sehat, tidak ada tanda penyakit yang dikenali model.",
                "Lanjutkan perawatan rutin dan pemantauan berkala."),
}


def info_for(name):
    n = name.lower().replace("_", " ").replace("-", " ")
    for k, v in INFO.items():
        if k in n:
            return v
    return None


# ====================== HALAMAN ======================
def page_beranda():
    st.markdown(f"""
    <div class="hero">
      <h1>🍅 TomatoScan AI</h1>
      <p>Sistem deteksi penyakit daun tomat berbasis <b>YOLOv8</b>. Unggah foto daun, dan model akan
      menandai area penyakit lengkap dengan nama penyakit dan tingkat keyakinannya.</p>
      <span class="badge">YOLOv8n</span><span class="badge">100 Epoch</span>
      <span class="badge">Object Detection</span><span class="badge">Roboflow Dataset</span>
    </div>""", unsafe_allow_html=True)

    ms = read_json(EVAL / "metrics_summary.json")
    rep = read_json(EVAL / "preprocessing_report.json")
    c = st.columns(4)
    if ms:
        t = ms["test"]
        kpi(c[0], f"{t['mAP50']*100:.1f}%", "mAP50 (TEST)", "k1")
        kpi(c[1], f"{t['mAP50_95']*100:.1f}%", "mAP50-95 (TEST)", "k2")
        kpi(c[2], f"{t['precision']*100:.1f}%", "PRECISION (TEST)", "k3")
        kpi(c[3], f"{t['recall']*100:.1f}%", "RECALL (TEST)", "k4")
    else:
        st.info("Metrik evaluasi belum ditemukan (evaluation/metrics_summary.json).")

    st.write("")
    a, b = st.columns([1.1, 1])
    with a:
        st.markdown('<div class="section-title">Cara Kerja Singkat</div>', unsafe_allow_html=True)
        for i, s in enumerate(["Dataset Roboflow (VOC) dikonversi ke format YOLO",
                               "Split 70/20/10 per foto asli, tanpa data leakage",
                               "Fine-tuning YOLOv8n pretrained selama 100 epoch",
                               "Evaluasi di data validation dan testing",
                               "Deployment lewat aplikasi Streamlit ini"], 1):
            st.markdown(f'<div class="step"><b>{i}.</b> {s}</div>', unsafe_allow_html=True)
    with b:
        st.markdown('<div class="section-title">Ringkasan</div>', unsafe_allow_html=True)
        if rep:
            st.markdown(f"""<div class="card">
            <h4>📦 Dataset</h4>
            {rep['total_pasangan_valid']} gambar valid · {len(rep['kelas'])} kelas<br><br>
            <h4>🧠 Model</h4>
            YOLOv8n (pretrained) · input 640 px<br><br>
            <h4>🚀 Mulai</h4>
            Buka halaman <b>Deteksi Penyakit</b> di menu samping.</div>""", unsafe_allow_html=True)

    if rep:
        st.markdown('<div class="section-title">Penyakit yang Dikenali</div>', unsafe_allow_html=True)
        cols = st.columns(3)
        for i, k in enumerate(rep["kelas"]):
            with cols[i % 3]:
                st.markdown(f'<div class="card"><h4>🌿 {k}</h4></div>', unsafe_allow_html=True)
                st.write("")


def page_dataset():
    st.markdown('<div class="section-title">📊 Eksplorasi Dataset</div>', unsafe_allow_html=True)
    rep = read_json(EVAL / "preprocessing_report.json")
    if not rep:
        st.warning("preprocessing_report.json tidak ditemukan.")
        return
    sp = rep["jumlah_gambar_per_split"]
    c = st.columns(4)
    kpi(c[0], rep["total_pasangan_valid"], "TOTAL GAMBAR", "k1")
    kpi(c[1], sp.get("train", 0), "TRAIN (70%)", "k2")
    kpi(c[2], sp.get("val", 0), "VALIDATION (20%)", "k3")
    kpi(c[3], sp.get("test", 0), "TEST (10%)", "k4")
    st.write("")

    t1, t2, t3, t4 = st.tabs(["Distribusi Kelas", "Statistik Gambar & BBox", "Contoh Anotasi", "Tabel"])
    dist = pd.DataFrame(rep["jumlah_bbox_per_kelas_per_split"]).fillna(0).astype(int)
    with t1:
        l, r = st.columns([1.5, 1])
        with l:
            st.caption("Jumlah bounding box per kelas pada tiap split")
            st.bar_chart(dist)
        with r:
            tot = dist.sum(axis=1).sort_values(ascending=False)
            st.caption("Total bbox per kelas")
            st.bar_chart(tot)
            if len(tot) > 1 and tot.min() > 0:
                st.info(f"Rasio kelas terbanyak : tersedikit = **{tot.max()/tot.min():.1f} : 1**")
        st.caption("Dataset tidak seimbang berpotensi menurunkan performa kelas minoritas; cek metrik per kelas di halaman Performa.")
    with t2:
        s = read_json(EVAL / "dataset_stats.json")
        if not s:
            st.warning("dataset_stats.json belum ada (jalankan Cell 12).")
        else:
            c = st.columns(3)
            kpi(c[0], f"{s['lebar_rata2']:.0f}×{s['tinggi_rata2']:.0f}", "UKURAN RATA-RATA (px)", "k3")
            kpi(c[1], f"{s['bbox_per_gambar_rata2']:.2f}", "BBOX / GAMBAR (RATA-RATA)", "k2")
            kpi(c[2], f"{s['luas_bbox_rata2_persen']:.1f}%", "LUAS BBOX (% GAMBAR)", "k1")
            st.write("")
            l, r = st.columns(2)
            with l:
                st.caption("Sebaran ukuran objek (luas bbox terhadap gambar)")
                st.bar_chart(pd.Series(s["histogram_luas_bbox"]))
            with r:
                st.caption("Jumlah bbox per gambar (10 = 10 atau lebih)")
                st.bar_chart(pd.Series(s["histogram_bbox_per_gambar"]))
            st.caption("Ukuran gambar terbanyak")
            st.dataframe(pd.DataFrame(s["ukuran_terbanyak"]), hide_index=True)
    with t3:
        if need(RES / "contoh_dataset_anotasi.png", "Contoh anotasi"):
            show_img(str(RES / "contoh_dataset_anotasi.png"), "Contoh gambar dengan bounding box hasil konversi VOC → YOLO")
    with t4:
        st.dataframe(dist.assign(Total=dist.sum(axis=1)))
        if rep.get("masalah"):
            st.warning(f"{len(rep['masalah'])} berkas bermasalah dilewati saat preprocessing.")
            st.dataframe(pd.DataFrame(rep["masalah"]))
        else:
            st.success("Tidak ada berkas bermasalah saat preprocessing.")


def page_deteksi():
    st.markdown('<div class="section-title">🔍 Deteksi Penyakit Daun Tomat</div>', unsafe_allow_html=True)
    if not MODEL_PATH.exists():
        st.error(f"Model tidak ditemukan: {MODEL_PATH}")
        return
    model = load_model(str(MODEL_PATH))

    with st.sidebar:
        st.markdown("---")
        st.markdown("**⚙️ Pengaturan Deteksi**")
        conf = st.slider("Confidence threshold", 0.05, 0.95, 0.25, 0.05)
        iou = st.slider("IoU (NMS)", 0.10, 0.95, 0.70, 0.05)

    sample_dir = EVAL / "prediksi_testing"
    samples = sorted(sample_dir.glob("*.jpg")) if sample_dir.exists() else []
    tabs = st.tabs(["📁 Upload", "📷 Kamera", "🖼️ Gambar Contoh"])
    image, fname = None, None
    with tabs[0]:
        up = st.file_uploader("Upload gambar daun tomat", type=["jpg", "jpeg", "png"])
        if up is not None:
            try:
                image, fname = Image.open(up).convert("RGB"), up.name
            except Exception as e:
                st.error(f"Gambar tidak dapat dibaca: {e}")
    with tabs[1]:
        cam = st.camera_input("Ambil foto daun")
        if cam is not None:
            image, fname = Image.open(cam).convert("RGB"), "kamera.png"
    with tabs[2]:
        if samples:
            st.caption("Gambar hasil prediksi dari data testing (sudah berisi kotak deteksi). Untuk mencoba ulang, unduh lalu upload di tab Upload.")
            cols = st.columns(4)
            for i, p in enumerate(samples[:8]):
                with cols[i % 4]:
                    show_img(str(p))
        else:
            st.info("Belum ada gambar contoh.")

    if image is None:
        st.info("Pilih sumber gambar di atas untuk memulai.")
        return

    left, right = st.columns(2)
    with left:
        st.subheader("Gambar Asli")
        show_img(image)
    if st.button("🔍 Deteksi Sekarang", type="primary"):
        with st.spinner("Model sedang menganalisis..."):
            r = model.predict(image, conf=conf, iou=iou, imgsz=640, verbose=False)[0]
        annotated = r.plot()[:, :, ::-1]
        with right:
            st.subheader("Hasil Deteksi")
            show_img(annotated)

        rows = []
        for i, b in enumerate(r.boxes, 1):
            x1, y1, x2, y2 = [float(v) for v in b.xyxy[0]]
            rows.append({"No": i, "Penyakit": model.names[int(b.cls[0])],
                         "Confidence": round(float(b.conf[0]), 4),
                         "Bounding Box (x1,y1,x2,y2)": f"{x1:.0f}, {y1:.0f}, {x2:.0f}, {y2:.0f}"})
        df = pd.DataFrame(rows)

        st.write("")
        c = st.columns(3)
        kpi(c[0], len(df), "OBJEK TERDETEKSI", "k1")
        if len(df):
            kpi(c[1], df["Penyakit"].mode()[0], "KELAS DOMINAN", "k2")
            kpi(c[2], f"{df['Confidence'].mean()*100:.1f}%", "RATA-RATA CONFIDENCE", "k3")
        else:
            kpi(c[1], "-", "KELAS DOMINAN", "k2")
            kpi(c[2], "-", "RATA-RATA CONFIDENCE", "k3")

        if len(df) == 0:
            st.info("Tidak ada objek terdeteksi. Coba turunkan confidence threshold atau gunakan foto yang lebih jelas.")
        else:
            st.write("")
            l, rr = st.columns([1.4, 1])
            with l:
                st.subheader("Detail Deteksi")
                st.dataframe(df, hide_index=True)
            with rr:
                st.subheader("Jumlah per Penyakit")
                st.bar_chart(df.groupby("Penyakit").size())

            st.subheader("💡 Informasi Penyakit")
            for name in df["Penyakit"].unique():
                info = info_for(name)
                with st.expander(f"🌿 {name}", expanded=True):
                    if info:
                        st.markdown(f"**Gambaran:** {info[0]}")
                        st.markdown(f"**Saran umum:** {info[1]}")
                    else:
                        st.write("Belum ada informasi tambahan untuk kelas ini.")
            st.caption("Informasi bersifat umum dan bukan diagnosis pasti. Konsultasikan dengan penyuluh pertanian untuk penanganan.")

            buf = io.BytesIO()
            Image.fromarray(annotated).save(buf, "PNG")
            c1, c2 = st.columns(2)
            c1.download_button("⬇️ Unduh Gambar Hasil", buf.getvalue(), "hasil_deteksi.png", "image/png")
            c2.download_button("⬇️ Unduh Tabel (CSV)", df.to_csv(index=False).encode(), "hasil_deteksi.csv", "text/csv")

        hist = st.session_state.setdefault("riwayat", [])
        hist.append({"Waktu": datetime.now().strftime("%H:%M:%S"), "File": fname,
                     "Objek": len(df), "Kelas": ", ".join(sorted(df["Penyakit"].unique())) if len(df) else "-"})

    if st.session_state.get("riwayat"):
        with st.expander("🕘 Riwayat deteksi sesi ini"):
            st.dataframe(pd.DataFrame(st.session_state["riwayat"][::-1]), hide_index=True)


def page_performa():
    st.markdown('<div class="section-title">📈 Performa Model</div>', unsafe_allow_html=True)
    summ = read_csv(EVAL / "ringkasan_metrik.csv")
    res = read_csv(RES / "results.csv")
    if summ is None or res is None:
        st.warning("Hasil evaluasi/training belum lengkap (ringkasan_metrik.csv / results.csv).")
        return
    summ = summ.set_index("split")

    pilih = st.radio("Split evaluasi", [s for s in ("test", "val") if s in summ.index], horizontal=True)
    m = summ.loc[pilih]
    c = st.columns(4)
    kpi(c[0], f"{m['precision']:.4f}", "PRECISION", "k1")
    kpi(c[1], f"{m['recall']:.4f}", "RECALL", "k2")
    kpi(c[2], f"{m['mAP50']:.4f}", "mAP50", "k3")
    kpi(c[3], f"{m['mAP50_95']:.4f}", "mAP50-95", "k4")
    st.write("")

    t1, t2, t3, t4 = st.tabs(["Kurva Training", "Metrik per Kelas", "Confusion Matrix", "Hasil Deteksi"])
    with t1:
        e = res.set_index("epoch")
        col = "metrics/mAP50-95(B)"
        if col in e.columns:
            be = int(e[col].idxmax())
            st.success(f"Jumlah epoch tercatat: **{len(e)}** · epoch terbaik (mAP50-95): **{be}** dengan nilai **{e[col].max():.4f}**")
        a, b = st.columns(2)
        tl = [c for c in ("train/box_loss", "train/cls_loss", "train/dfl_loss") if c in e.columns]
        vl = [c for c in ("val/box_loss", "val/cls_loss", "val/dfl_loss") if c in e.columns]
        with a:
            st.caption("Training Loss"); st.line_chart(e[tl])
        with b:
            st.caption("Validation Loss"); st.line_chart(e[vl])
        a, b = st.columns(2)
        with a:
            st.caption("Precision & Recall")
            st.line_chart(e[[c for c in ("metrics/precision(B)", "metrics/recall(B)") if c in e.columns]])
        with b:
            st.caption("mAP50 & mAP50-95")
            st.line_chart(e[[c for c in ("metrics/mAP50(B)", "metrics/mAP50-95(B)") if c in e.columns]])
    with t2:
        pc = read_csv(EVAL / f"metrik_per_kelas_{pilih}.csv")
        if pc is not None:
            st.dataframe(pc.round(4), hide_index=True)
            st.caption("mAP50-95 per kelas")
            st.bar_chart(pc.set_index("kelas")["mAP50_95"])
        else:
            st.info("Metrik per kelas belum tersedia.")
    with t3:
        l, r = st.columns(2)
        for col, kind, title in ((l, "confusion_matrix_normalized", "Ternormalisasi"), (r, "confusion_matrix", "Jumlah")):
            p = RES / f"{kind}_{pilih}.png"
            with col:
                if p.exists():
                    show_img(str(p), f"Confusion Matrix {title} ({pilih})")
                else:
                    st.info(f"{p.name} tidak ditemukan.")
    with t4:
        for fn in ("contoh_hasil_deteksi.png",):
            if (RES / fn).exists():
                show_img(str(RES / fn), "Contoh hasil deteksi pada data testing")
        if (GRAFIK / "00_results_ultralytics.png").exists():
            show_img(str(GRAFIK / "00_results_ultralytics.png"), "Ringkasan training (Ultralytics)")


def page_tentang():
    st.markdown('<div class="section-title">ℹ️ Tentang Proyek</div>', unsafe_allow_html=True)
    st.markdown(f"""<div class="hero" style="padding:30px 36px">
      <h1 style="font-size:1.9rem">Deteksi Penyakit Daun Tomat Menggunakan Algoritma YOLO Berbasis Deep Learning</h1>
      <p>Proyek {MATKUL}</p>
      <span class="badge">👤 {NAMA}</span><span class="badge">🆔 {NIM}</span><span class="badge">🏫 {KAMPUS}</span>
    </div>""", unsafe_allow_html=True)

    a, b = st.columns(2)
    with a:
        st.markdown("""<div class="card"><h4>🧠 Teknologi</h4>
        • YOLOv8n (Ultralytics), pretrained <code>yolov8n.pt</code><br>
        • PyTorch + GPU Google Colab<br>
        • Streamlit untuk antarmuka web<br>
        • Pandas, NumPy, Pillow, Matplotlib<br>
        • Roboflow (sumber dataset)</div>""", unsafe_allow_html=True)
    with b:
        st.markdown("""<div class="card"><h4>🔬 Metodologi</h4>
        1. Unduh dataset Roboflow format VOC<br>
        2. Konversi XML → YOLO TXT, validasi bbox<br>
        3. Split 70/20/10 anti data leakage<br>
        4. Training 100 epoch (fine-tuning)<br>
        5. Evaluasi val dan test, confusion matrix<br>
        6. Deployment Streamlit</div>""", unsafe_allow_html=True)
    st.write("")
    st.markdown("""<div class="card"><h4>⚠️ Catatan & Keterbatasan</h4>
    • Model hanya mengenali kelas penyakit yang ada pada dataset pelatihan.<br>
    • Akurasi dipengaruhi pencahayaan, sudut, dan kualitas foto; hasil bisa berbeda di kondisi lapangan nyata.<br>
    • Hasil deteksi adalah alat bantu dan <b>bukan diagnosis pasti</b>; konsultasikan dengan ahli pertanian.</div>""",
                unsafe_allow_html=True)
    st.caption("Sumber dataset: Roboflow · workspace tomato-leaf-diseases-0n4pp · project tomato-n9beu · version 4")


# ====================== NAVIGASI ======================
PAGES = {
    "🏠 Beranda": page_beranda,
    "📊 Eksplorasi Dataset": page_dataset,
    "🔍 Deteksi Penyakit": page_deteksi,
    "📈 Performa Model": page_performa,
    "ℹ️ Tentang": page_tentang,
}
with st.sidebar:
    st.markdown("## 🍅 TomatoScan AI")
    st.caption("Deteksi penyakit daun tomat dengan YOLOv8")
    pilihan = st.radio("Menu", list(PAGES), label_visibility="collapsed")
PAGES[pilihan]()
with st.sidebar:
    st.markdown("---")
    st.caption(f"© {datetime.now().year} {NAMA}")
