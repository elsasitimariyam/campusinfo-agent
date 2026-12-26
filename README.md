# CampusInfo Agent

**Coba langsung:** https://campusinfo-agent.streamlit.app

AI agent berbasis NLP untuk mencari dan meringkas informasi kampus UIN Sunan Gunung Djati Bandung sesuai profil mahasiswa. Proyek UAS mata kuliah NLP (CPMK0503), Teknik Informatika.

> Proyek tugas kuliah, **bukan layanan resmi kampus**. Isi `data_kampus.json` disarikan dari hasil pencarian web pada Desember 2026. Selalu cek ulang ke sumber resmi.

## Kemampuan
- Memahami pertanyaan bahasa Indonesia sehari-hari, termasuk salah ketik.
- Memeriksa syarat semester dan masa berlaku sesuai profil.
- Bertanya balik jika pertanyaan terlalu luas, dan mengaku tidak tahu jika di luar data.
- Meringkas dengan kalimat asli beserta sumbernya.

## Berkas
| Berkas | Isi |
|---|---|
| `app.py` | Aplikasi Streamlit |
| `gaya.css`, `.streamlit/config.toml` | Tampilan: gaya, warna, dan huruf |
| `agent.py` | Program agent |
| `data_kampus.json` | Basis data 31 informasi kampus |
| `requirements.txt` | Daftar paket |

## Menjalankan di komputer sendiri
```
pip install -r requirements.txt
streamlit run app.py
```

Model: [multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small) dalam [format ONNX](https://huggingface.co/Xenova/multilingual-e5-small), diunduh otomatis saat pertama dijalankan (sekitar 250 MB).
