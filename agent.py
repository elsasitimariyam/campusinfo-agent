"""CampusInfo Agent: pencarian dan peringkasan informasi kampus yang dipersonalisasi."""
import json
import re
import warnings
from dataclasses import dataclass, field
from datetime import date

import numpy as np
from rapidfuzz import fuzz, process
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

warnings.filterwarnings("ignore", message=".*'C' was deprecated.*")  # scikit-learn >= 1.10

MODEL_E5 = "intfloat/multilingual-e5-small"

# ---------- 1. Data latih intent ----------
LATIH_INTENT = {
    "beasiswa": ["apa saja syarat mendaftar beasiswa", "beasiswa apa yang tersedia", "kapan pendaftaran kip kuliah",
                 "dokumen untuk daftar beasiswa", "ada bantuan biaya pendidikan dari pemerintah daerah",
                 "kapan penerima beasiswa diumumkan", "saya butuh beasiswa", "cara login portal beasiswa"],
    "akademik": ["bagaimana cara mengajukan cuti kuliah", "berapa sks yang boleh diambil", "syarat sidang skripsi",
                 "kapan boleh magang", "berapa lama masa studi", "cara menghitung ip semester",
                 "syarat seminar proposal", "apa saja jenis kkn", "ketentuan bimbingan tugas akhir"],
    "keuangan": ["kapan bayar ukt", "bank untuk membayar uang kuliah", "cara minta keringanan uang kuliah",
                 "apakah ukt bisa turun", "batas akhir pembayaran semester", "biaya kuliah saat cuti",
                 "potongan ukt semester akhir", "uang kuliah terlalu mahal"],
    "layanan": ["cara membuat surat keterangan aktif", "jam buka perpustakaan", "cara daftar wisuda",
                "mengurus bebas pustaka", "akreditasi jurusan apa", "download surat mahasiswa",
                "di mana mengurus surat", "kontak perpustakaan"],
    "lomba": ["ada lomba apa untuk mahasiswa", "kompetisi pemrograman nasional", "cara ikut gemastik",
              "info lomba poster dan puisi", "organisasi mahasiswa informatika", "kegiatan himpunan",
              "lomba esports kampus", "mau ikut kompetisi teknologi"],
}

# ---------- 2. Normalisasi kata tidak baku ----------
KAMUS = {
    "gk": "tidak", "ga": "tidak", "gak": "tidak", "nggak": "tidak", "ngga": "tidak", "tdk": "tidak", "yg": "yang",
    "dgn": "dengan", "utk": "untuk", "bgt": "banget", "aja": "saja", "gmn": "bagaimana", "gimana": "bagaimana",
    "gmna": "bagaimana", "brp": "berapa", "kpn": "kapan", "dmn": "di mana", "bs": "bisa", "blm": "belum",
    "sy": "saya", "gue": "saya", "gw": "saya", "aku": "saya", "mhs": "mahasiswa", "smt": "semester",
    "sem": "semester", "matkul": "mata kuliah", "kp": "kerja praktik", "pkl": "kerja praktik",
    "ta": "tugas akhir", "sempro": "seminar proposal", "perpus": "perpustakaan", "dospem": "dosen pembimbing",
    "munaqasyah": "munaqosah", "munaqasah": "munaqosah", "sidang": "sidang munaqosah", "duit": "uang",
}
STOPWORD = set("""yang dan di ke dari untuk apa apakah bagaimana berapa kapan siapa mana saya kamu adalah itu ini
dengan pada atau bisa boleh tidak ada kalau jika sudah belum mau ingin cara info informasi tentang dong ya sih
saja banget tolong kak min lagi biar agar jadi harus""".split())
SAPAAN = re.compile(r"^(hai|halo|hallo|hello|hi|pagi|siang|sore|malam|selamat \w+|assalamu\W?alaikum.*)\W*$")
TERIMA_KASIH = re.compile(r"\b(terima ?kasih|makasih|thanks)\b")
REKOMENDASI = re.compile(r"\b(info|informasi|pengumuman|rekomendasi)\b.*\b(untuk|buat|bagi) saya\b|^rekomendasi$")
DETAIL = re.compile(r"^(detail|selengkapnya|lebih lengkap|jelaskan lagi|jelaskan lebih \w+|teks lengkap)(nya)?\W*$")


def kata(teks):
    return re.findall(r"[a-z0-9]+", teks.lower())


def pecah_kalimat(teks):
    return [k.strip() for k in re.split(r"(?<=[.!?])\s+", teks) if k.strip()]


class EmbedderE5:
    """Model kalimat multibahasa; memakai awalan 'query:' dan 'passage:' sesuai ketentuan E5."""

    def __init__(self, nama=MODEL_E5):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(nama, device="cpu")

    def __call__(self, teks, jenis="passage"):
        return self.model.encode([f"{jenis}: {t}" for t in teks], normalize_embeddings=True)


class EmbedderRingan:
    """Model E5 yang sama dalam format ONNX: tanpa PyTorch, untuk hosting gratis dengan memori kecil."""
    REPO = "Xenova/multilingual-e5-small"
    REVISI = "761b726dd34fb83930e26aab4e9ac3899aa1fa78"
    BERKAS = "onnx/model_fp16.onnx"

    def __init__(self, model=None, tokenizer=None):
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        from sentencepiece import SentencePieceProcessor
        model = model or hf_hub_download(self.REPO, self.BERKAS, revision=self.REVISI)
        self.sp = SentencePieceProcessor(model_file=tokenizer or hf_hub_download(
            self.REPO, "sentencepiece.bpe.model", revision=self.REVISI))
        opsi = ort.SessionOptions()
        opsi.intra_op_num_threads = 2
        opsi.enable_cpu_mem_arena = False      # memori dikembalikan setelah setiap pertanyaan
        self.sesi = ort.InferenceSession(model, opsi, providers=["CPUExecutionProvider"])
        self.masukan = {i.name for i in self.sesi.get_inputs()}

    def token(self, teks):
        """Nomor token model = nomor SentencePiece + 1, diapit <s> (0) dan </s> (2); 3 = tidak dikenal."""
        return [0] + [i + 1 if i else 3 for i in self.sp.encode(teks)][:510] + [2]

    def __call__(self, teks, jenis="passage"):
        vektor = []
        for t in teks:
            ids = np.array([self.token(f"{jenis}: {t}")], dtype=np.int64)
            isi = {"input_ids": ids, "attention_mask": np.ones_like(ids), "token_type_ids": np.zeros_like(ids)}
            token = self.sesi.run(None, {k: v for k, v in isi.items() if k in self.masukan})[0][0]
            v = token.astype(np.float32).mean(0)
            vektor.append(v / np.linalg.norm(v))
        return np.stack(vektor)


def pilih_embedder():
    """PyTorch jika terpasang (Colab), selain itu versi ringan (hosting daring)."""
    from importlib.util import find_spec
    return EmbedderE5() if find_spec("sentence_transformers") else EmbedderRingan()


@dataclass
class Profil:
    nama: str = "Mahasiswa"
    prodi: str = "informatika"
    semester: int = 5
    ipk: float = 3.0
    minat: list = field(default_factory=list)


@dataclass
class Jawaban:
    aksi: str
    teks: str
    hasil: list = field(default_factory=list)
    pilihan: list = field(default_factory=list)
    jejak: list = field(default_factory=list)


class CampusAgent:
    # Ditentukan dari data pengembangan (dev), bukan dari data uji.
    AMBANG = 0.86
    # Di antara kedua ambang, agent meminta konfirmasi alih-alih menjawab atau menolak.
    AMBANG_RAGU = 0.832
    BOBOT_TFIDF = 0.15
    # Intent dan personalisasi hanya mengurutkan ulang dokumen yang skornya berdekatan.
    RENTANG = 0.02

    def __init__(self, path_data="data_kampus.json", embedder=None):
        with open(path_data, encoding="utf-8") as f:
            self.docs = json.load(f)
        self.per_id = {d["id"]: d for d in self.docs}
        self.embed = embedder or pilih_embedder()
        isi = [f"{d['judul']}. {d['teks']}" for d in self.docs]
        self.emb_dok = self.embed(isi)
        self.tfidf = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words=sorted(STOPWORD))
        self.tfidf_dok = self.tfidf.fit_transform([t.lower() for t in isi])
        x, y = zip(*[(q, k) for k, daftar in LATIH_INTENT.items() for q in daftar])
        self.klasifikasi = LogisticRegression(max_iter=3000, C=10).fit(self.embed(list(x), "query"), y)
        self.kosakata = {w for t in list(isi) + list(x) for w in kata(t)} | set(KAMUS.values()) | STOPWORD
        self.calon_ejaan = [w for w in self.kosakata if len(w) >= 5 and w.isalpha()]

    # ---------- Alat 1: memperbaiki pertanyaan ----------
    def normalisasi(self, teks):
        hasil = []
        for w in kata(teks):
            w = KAMUS.get(w, w)
            if len(w) >= 5 and w.isalpha() and w not in self.kosakata:
                cocok = process.extractOne(w, self.calon_ejaan, scorer=fuzz.ratio, score_cutoff=84)
                w = cocok[0] if cocok else w
            hasil.append(w)
        return " ".join(hasil)

    # ---------- Alat 2: mengenali intent ----------
    def peluang_intent(self, q):
        p = self.klasifikasi.predict_proba(self.embed([q], "query"))[0]
        return {str(k): float(v) for k, v in zip(self.klasifikasi.classes_, p)}

    def intent(self, q):
        return max(self.peluang_intent(q).items(), key=lambda x: x[1])

    # ---------- Alat 3: mencari ----------
    def skor(self, q, mode="hybrid"):
        semantik = self.emb_dok @ self.embed([q], "query")[0]
        leksikal = (self.tfidf.transform([q]) @ self.tfidf_dok.T).toarray()[0]
        if mode == "semantik":
            return semantik
        if mode == "tfidf":
            return leksikal
        return semantik + self.BOBOT_TFIDF * leksikal

    def cocok_profil(self, d, profil):
        """Nilai kecocokan dokumen dengan profil (0 sampai 1)."""
        nilai = 0.4 * (d["prodi"] == profil.prodi) + 0.2 * (d["prodi"] == "semua")
        nilai += 0.3 * (not self.kendala(d, profil))
        nilai += 0.3 * (d["kategori"] in profil.minat)
        return nilai

    def cari(self, q, profil=None, mode="hybrid", k=3):
        s = self.skor(q, mode)
        urut = [int(i) for i in np.argsort(-s)]
        if profil is not None:
            peluang = self.peluang_intent(q)
            batas = s[urut[0]] - self.RENTANG
            dekat = [i for i in urut if s[i] >= batas]
            dekat.sort(key=lambda i: -(s[i] + self.RENTANG * (self.cocok_profil(self.docs[i], profil)
                                                              + peluang[self.docs[i]["kategori"]])))
            urut = dekat + urut[len(dekat):]
        return [(self.docs[i], float(s[i])) for i in urut[:k]]

    # ---------- Alat 4: memeriksa kelayakan dan masa berlaku ----------
    @staticmethod
    def kendala(d, profil):
        daftar = []
        if d["prodi"] not in ("semua", profil.prodi):
            daftar.append(f"khusus prodi {d['prodi'].title()}")
        if d["sem_min"] and profil.semester < d["sem_min"]:
            daftar.append(f"minimal semester {d['sem_min']}, Anda semester {profil.semester}")
        if d["sem_max"] and profil.semester > d["sem_max"]:
            daftar.append(f"maksimal semester {d['sem_max']}, Anda semester {profil.semester}")
        if d["ipk_min"] and profil.ipk < d["ipk_min"]:
            daftar.append(f"IPK minimal {d['ipk_min']:.2f}, IPK Anda {profil.ipk:.2f}".replace(".", ","))
        return daftar

    @staticmethod
    def status(d, hari_ini):
        if d["selesai"] and hari_ini > date.fromisoformat(d["selesai"]):
            return "tutup"
        if d["mulai"] and hari_ini < date.fromisoformat(d["mulai"]):
            return "akan datang"
        return "berlangsung" if d["selesai"] else "tetap"

    def catatan(self, d, profil, hari_ini):
        ctt = []
        kendala = self.kendala(d, profil)
        if kendala:
            ctt.append("⚠️ Belum sesuai profil Anda: " + "; ".join(kendala) + ".")
        elif d["sem_min"] or d["sem_max"] or d["ipk_min"]:
            dicek = ["semester"] * bool(d["sem_min"] or d["sem_max"]) + ["IPK"] * bool(d["ipk_min"])
            ctt.append(f"✅ Syarat {' dan '.join(dicek)} terpenuhi. Periksa juga syarat lainnya.")
        st = self.status(d, hari_ini)
        if st == "tutup":
            ctt.append("⏰ Periode ini sudah berakhir. Pantau pengumuman berikutnya.")
        elif st == "akan datang":
            ctt.append(f"📅 Dimulai {(date.fromisoformat(d['mulai']) - hari_ini).days} hari lagi.")
        elif st == "berlangsung":
            ctt.append(f"📅 Tersisa {(date.fromisoformat(d['selesai']) - hari_ini).days} hari.")
        return ctt

    # ---------- Alat 5: meringkas (ekstraktif, terarah pada pertanyaan) ----------
    def ringkas(self, d, q=None, k=2):
        kal = pecah_kalimat(d["teks"])
        if len(kal) <= k:
            return " ".join(kal)
        acuan = self.embed([q], "query")[0] if q else self.embed([d["teks"]])[0]
        s = self.embed([f"{d['judul']}. {x}" for x in kal]) @ acuan
        if q:
            s = s + self.BOBOT_TFIDF * (self.tfidf.transform([q]) @ self.tfidf.transform(kal).T).toarray()[0]
        # Kalimat pembuka memuat konteks utama, jadi selalu disertakan bersama kalimat paling relevan.
        pilih = {0} | set([int(i) for i in np.argsort(-s) if i != 0][:k - 1])
        return " ".join(kal[i] for i in sorted(pilih))

    def _butir(self, d, profil, hari_ini, q=None, k=2):
        return {"id": d["id"], "judul": d["judul"], "ringkasan": self.ringkas(d, q, k), "isi": d["teks"], "sumber": d["sumber"],
                "dokumen": d["dokumen"], "tahun": d["tahun"], "catatan": self.catatan(d, profil, hari_ini)}

    # ---------- Pengendali: memilih tindakan ----------
    def jawab(self, pertanyaan, profil, hari_ini=None, konteks=None):
        """konteks = id dokumen yang terakhir dijawab, untuk permintaan lanjutan seperti 'detail'."""
        hari_ini = hari_ini or date.today()
        q = self.normalisasi(pertanyaan)
        jejak = [f"Normalisasi: {q}"]
        rendah = pertanyaan.lower().strip()

        if not q or SAPAAN.match(rendah):
            return Jawaban("SAPA", f"Halo, {profil.nama}! Silakan tanya soal akademik, UKT, beasiswa, layanan, "
                                   "atau lomba di kampus.", jejak=jejak + ["Aksi: SAPA"])
        if DETAIL.match(rendah) and konteks in self.per_id:
            d = self.per_id[konteks]
            return Jawaban("DETAIL", "Berikut isi lengkapnya:",
                           [self._butir(d, profil, hari_ini, k=99)], jejak=jejak + [f"Aksi: DETAIL {konteks}"])
        if TERIMA_KASIH.search(rendah) and len(kata(rendah)) <= 4:
            return Jawaban("SAPA", "Sama-sama! Semoga kuliahnya lancar.", jejak=jejak + ["Aksi: SAPA"])
        if REKOMENDASI.search(q):
            layak = [d for d in self.docs if not self.kendala(d, profil) and self.status(d, hari_ini) != "tutup"]
            segera = {"berlangsung": 1.0, "akan datang": 1.0, "tetap": 0.0}
            layak.sort(key=lambda d: -(self.cocok_profil(d, profil) + segera[self.status(d, hari_ini)]))
            return Jawaban("REKOMENDASI", "Informasi yang paling relevan dengan profil Anda:",
                           [self._butir(d, profil, hari_ini) for d in layak[:4]],
                           jejak=jejak + ["Aksi: REKOMENDASI berdasarkan profil"])

        intent, yakin = self.intent(q)
        hasil = self.cari(q, profil, k=5)
        teratas = max(s for _, s in hasil)
        jejak += [f"Intent: {intent} ({yakin:.2f})",
                  "Kandidat: " + ", ".join(f"{d['id']} {s:.3f}" for d, s in hasil),
                  f"Skor tertinggi {teratas:.3f}, ambang {self.AMBANG:.3f}"]

        isi = [w for w in kata(q) if w not in STOPWORD]
        topik = [d for d, s in hasil if s >= teratas - 2 * self.RENTANG]
        if len(isi) == 1 and isi[0] in self.kosakata and len(topik) >= 2:
            return Jawaban("TANYA_BALIK", f"Topik “{isi[0]}” cukup luas. Mana yang Anda maksud?",
                           pilihan=[d["judul"] for d in topik[:4]], jejak=jejak + ["Aksi: TANYA_BALIK"])
        if self.AMBANG_RAGU <= teratas < self.AMBANG:
            return Jawaban("KONFIRMASI", "Saya kurang yakin. Mungkin yang Anda maksud salah satu dari ini?",
                           pilihan=[d["judul"] for d, _ in hasil[:3]], jejak=jejak + ["Aksi: KONFIRMASI"])
        if teratas < self.AMBANG_RAGU:
            return Jawaban("TIDAK_DITEMUKAN", "Maaf, saya tidak menemukan informasi itu di data kampus yang saya "
                           "miliki. Silakan hubungi jurusan atau cek https://if.uinsgd.ac.id/.",
                           jejak=jejak + ["Aksi: TIDAK_DITEMUKAN"])
        utama = hasil[0][0]
        terkait = [d["judul"] for d, s in hasil[1:4] if s >= self.AMBANG and s >= teratas - 2 * self.RENTANG]
        return Jawaban("CARI_RINGKAS", "Berikut ringkasannya:", [self._butir(utama, profil, hari_ini, q)],
                       pilihan=terkait, jejak=jejak + [f"Aksi: CARI_RINGKAS {utama['id']}"])
