from datetime import datetime, timedelta, timezone
from html import escape
from pathlib import Path

import streamlit as st

from agent import CampusAgent, Profil

IKON = {"akademik": "📚", "beasiswa": "🎁", "keuangan": "💸", "layanan": "📄", "lomba": "🏆"}
PRODI = {"informatika": "Informatika", "lainnya": "Prodi lain"}
# Tombol cepat di halaman depan: kunci warna, ikon, pertanyaan
UBIN = [("keuangan", "💸", "Kapan bayar UKT semester genap?"),
        ("akademik", "🧳", "Aku udah bisa ambil KP belum?"),
        ("beasiswa", "🎁", "Lagi ada beasiswa apa?"),
        ("lomba", "🏆", "Apa itu GEMASTIK?"),
        ("layanan", "📄", "Cara bikin surat keterangan aktif kuliah"),
        ("kamu", "✨", "Info penting buat aku")]
# Warna catatan mengikuti simbol di awal teksnya
CATATAN = {"✅": "oke", "⚠": "belum", "⏰": "lewat"}

st.set_page_config(page_title="CampusInfo Agent", page_icon="🎓")
st.html(Path(__file__).with_name("gaya.css"))


@st.cache_resource(show_spinner="Sebentar, asistennya lagi siap-siap...")
def muat_agent():
    return CampusAgent()


agent = muat_agent()

with st.sidebar:
    kartu = st.container()
    nama = st.text_input("Nama panggilan", placeholder="Siapa namamu?", max_chars=20).strip()
    semester = st.number_input("Semester", 1, 14, 5)
    prodi = st.segmented_control("Program studi", PRODI, default="informatika", required=True, format_func=PRODI.get)
    minat = st.pills("Lagi tertarik sama apa?", IKON, selection_mode="multi",
                     format_func=lambda k: f"{IKON[k]} {k.title()}")
    lihat_jejak = st.toggle("Intip cara kerjanya")
    if st.button("Mulai obrolan baru", icon="🔄"):
        for k in ("riwayat", "konteks", "kirim"):
            st.session_state.pop(k, None)
        st.rerun()
    with st.expander("Opsi lain"):
        hari_ini = st.date_input("Anggap hari ini tanggal", datetime.now(timezone(timedelta(hours=7))).date())  # WIB
    st.caption("Profil dan obrolanmu tidak disimpan. Semuanya hilang saat halaman ditutup atau dimuat ulang.")
    stiker = f'<div class="minat">{" ".join(IKON[m] for m in minat)}</div>' if minat else ""
    kartu.html(f"""<div class="kartu-profil"><div class="nama">{escape(nama) or "Halo, kamu!"}</div>
        <div class="info">{PRODI[prodi]}, semester {semester}</div>{stiker}</div>""")

profil = Profil(nama or "kamu", prodi, int(semester), minat)
riwayat = st.session_state.setdefault("riwayat", [])
KETIK = {"placeholder": "Ketik pertanyaanmu di sini", "max_chars": 300}
PENAFIAN = "Proyek tugas kuliah, bukan layanan resmi kampus. Selalu cek ulang ke sumber resminya, ya."


def tampilkan(jwb, nomor):
    st.write(jwb.teks)
    for i, b in enumerate(jwb.hasil):
        with st.container(key=f"kartu-{nomor}-{i}"):
            st.html(f"""<span class="stiker" style="background:var(--{b['kategori']})">{IKON[b['kategori']]}
                {b['kategori'].title()}</span><div class="judul-kartu">{escape(b['judul'])}</div>""")
            st.write(b["ringkasan"])
            for k, c in enumerate(b["catatan"]):
                with st.container(key=f"catatan-{CATATAN.get(c[0], 'jadwal')}-{nomor}-{i}-{k}"):
                    st.write(c)
            if b["isi"] != b["ringkasan"]:
                with st.expander("Baca lengkapnya"):
                    st.write(b["isi"])
            st.caption(f"Sumber: [{b['dokumen']}]({b['sumber']}) · tahun {b['tahun']}")
    if jwb.pilihan:
        if jwb.hasil:
            st.caption("Mungkin kamu juga butuh:")
        with st.container(horizontal=True):
            for i, p in enumerate(jwb.pilihan):
                if st.button(p, key=f"pilih-{nomor}-{i}"):
                    st.session_state.kirim = p
    if lihat_jejak:
        with st.expander("Cara kerjanya", expanded=True):
            for j in jwb.jejak:
                st.text(j)


if riwayat:
    st.html(f'<div class="merek">CampusInfo Agent 🎓</div><p class="penafian">{PENAFIAN}</p>')
else:
    st.html(f"""<h1 class="judul-besar">Capek scroll grup angkatan? <mark>Tanya aja di sini.</mark></h1>
        <p class="pengantar">Info kampus UIN Bandung, diringkas dan dicocokkan sama semestermu.</p>""")
    ketikan = st.container().chat_input(key="ketik-awal", **KETIK)  # di dalam wadah agar tidak menempel di bawah
    with st.container(key="ubin"):
        for kunci, ikon, tanya in UBIN:
            if st.button(tanya, key=f"ubin-{kunci}", icon=ikon):
                st.session_state.kirim = tanya
    st.html(f'<p class="penafian">{PENAFIAN}</p>')

for n, (peran, isi) in enumerate(riwayat):
    if peran == "user":
        with st.container(key=f"tanya-{n}"):
            st.write(isi)
    else:
        with st.chat_message("assistant", avatar="🎓"):
            tampilkan(isi, n)

if riwayat:
    ketikan = st.chat_input(key="ketik", **KETIK)
pertanyaan = ketikan or st.session_state.pop("kirim", None)
if pertanyaan:
    jwb = agent.jawab(pertanyaan, profil, hari_ini, st.session_state.get("konteks"))
    if jwb.hasil:
        st.session_state.konteks = jwb.hasil[0]["id"]
    riwayat += [("user", pertanyaan), ("assistant", jwb)]
    st.rerun()
