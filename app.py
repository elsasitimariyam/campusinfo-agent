from datetime import datetime, timedelta, timezone

import streamlit as st

from agent import CampusAgent, Profil

st.set_page_config(page_title="CampusInfo Agent", page_icon="🎓")


@st.cache_resource(show_spinner="Memuat model bahasa...")
def muat_agent():
    return CampusAgent()


agent = muat_agent()

with st.sidebar:
    st.header("Profil mahasiswa")
    nama = st.text_input("Nama", "Mahasiswa", max_chars=40)
    prodi = st.selectbox("Program studi", ["informatika", "lainnya"], format_func=str.title)
    semester = st.number_input("Semester", 1, 14, 5)
    ipk = st.number_input("IPK", 0.0, 4.0, 3.0, 0.05)
    minat = st.multiselect("Minat", ["akademik", "beasiswa", "keuangan", "layanan", "lomba"], format_func=str.title,
                           placeholder="Pilih minat")
    hari_ini = st.date_input("Tanggal acuan", datetime.now(timezone(timedelta(hours=7))).date())  # WIB
    lihat_jejak = st.toggle("Tampilkan proses agent")
    if st.button("Hapus percakapan"):
        st.session_state.clear()
        st.rerun()
    st.caption("Profil dan percakapan tidak disimpan. Semuanya hilang saat halaman ditutup atau dimuat ulang.")

profil = Profil(nama, prodi, int(semester), float(ipk), minat)
riwayat = st.session_state.setdefault("riwayat", [])

st.title("🎓 CampusInfo Agent")
st.caption("Pencarian dan peringkasan informasi kampus UIN Sunan Gunung Djati Bandung. "
           "Proyek tugas kuliah, bukan layanan resmi kampus. Selalu cek ulang ke sumber resmi.")


def tampilkan(jwb, nomor):
    st.write(jwb.teks)
    for b in jwb.hasil:
        with st.container(border=True):
            st.markdown(f"**{b['judul']}**")
            st.write(b["ringkasan"])
            for c in b["catatan"]:
                st.write(c)
            if b["isi"] != b["ringkasan"]:
                with st.expander("Isi lengkap"):
                    st.write(b["isi"])
            st.caption(f"Sumber: [{b['dokumen']}]({b['sumber']}) · tahun {b['tahun']}")
    if jwb.pilihan:
        if jwb.hasil:
            st.caption("Informasi terkait:")
        for i, p in enumerate(jwb.pilihan):
            if st.button(p, key=f"pilih-{nomor}-{i}"):
                st.session_state.kirim = p
    if lihat_jejak:
        with st.expander("Proses agent", expanded=True):
            for j in jwb.jejak:
                st.text(j)


for n, (peran, isi) in enumerate(riwayat):
    with st.chat_message(peran):
        if peran == "user":
            st.write(isi)
        else:
            tampilkan(isi, n)

if not riwayat:
    st.write("Atur profil Anda di panel kiri (di ponsel, ketuk **»** di kiri atas), lalu coba salah satu contoh ini:")
    for i, c in enumerate(["Kapan bayar UKT semester genap?", "Apakah saya sudah bisa ambil KP?",
                           "Info penting untuk saya"]):
        if st.button(c, key=f"contoh-{i}"):
            st.session_state.kirim = c

ketikan = st.chat_input("Tulis pertanyaan Anda", max_chars=300)
pertanyaan = ketikan or st.session_state.pop("kirim", None)
if pertanyaan:
    jwb = agent.jawab(pertanyaan, profil, hari_ini, st.session_state.get("konteks"))
    if jwb.hasil:
        st.session_state.konteks = jwb.hasil[0]["id"]
    riwayat += [("user", pertanyaan), ("assistant", jwb)]
    st.rerun()
