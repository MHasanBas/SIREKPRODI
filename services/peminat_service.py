"""
Analisis peminat, pendaftar, mahasiswa diterima, dan mahasiswa aktif per asal sekolah.

Sumber data (CSV hasil cleaning, default di uploads/new-dataset, bisa diganti lewat
env PEMINAT_DATA_DIR):
  - clean_pendaftar.csv       : 1 baris = 1 pilihan prodi seorang pendaftar jalur Mandiri
  - clean_mahasiswa_baru.csv  : 1 baris = 1 calon mahasiswa yang diterima (semua jalur)
  - clean_mahasiswa.csv       : 1 baris = 1 mahasiswa (snapshot status terkini)

Definisi metrik (dipakai konsisten di halaman & export):
  - Peminat     : jumlah PILIHAN ke prodi Polinema (satu pendaftar bisa menyumbang >1).
  - Pendaftar   : jumlah ORANG unik yang memilih minimal satu prodi Polinema (jalur Mandiri).
  - Diterima    : jumlah calon mahasiswa diterima lewat jalur lulusan SMA/SMK/MA
                  (SNBP, SNBT, Mandiri, dst). Jalur NON_SMA (S2, alih jenjang,
                  pindahan) dikeluarkan karena bukan lulusan sekolah menengah baru.
  - Daftar ulang: diterima yang menyelesaikan daftar ulang.
  - Aktif       : mahasiswa berstatus aktif pada snapshot data mahasiswa, per angkatan.

Catatan data:
  - File pendaftar tidak punya ID. ID pendaftar direkonstruksi dari urutan baris
    (pilihan ke-1 menandai pendaftar baru); 99,7% kelompok hasil rekonstruksi
    konsisten berasal dari satu sekolah.
  - flag_duplikat_persis TIDAK dipakai untuk membuang baris: baris identik
    terbukti berasal dari orang berbeda (tidak ada kolom ID/nama).
  - flag_data_uji = 1 dibuang.
"""
import os
import re
from threading import RLock

import pandas as pd

DATA_DIR = os.getenv("PEMINAT_DATA_DIR", os.path.join("uploads", "new-dataset"))
FILES = {
    "pendaftar": "clean_pendaftar.csv",
    "mhs_baru": "clean_mahasiswa_baru.csv",
    "mahasiswa": "clean_mahasiswa.csv",
}

# Nama prodi di file pendaftar yang berbeda dengan nama resmi di data mahasiswa.
# "D3 TEKNOLOGI PERTAMBANGAN" ditandai is_prodi_kampus=0 saat cleaning padahal
# merupakan prodi Polinema (diterima & aktif tercatat sebagai D3 TEKNIK PERTAMBANGAN).
PRODI_KEY_ALIASES = {
    "D3 TEKNOLOGI PERTAMBANGAN": "D3 TEKNIK PERTAMBANGAN",
}

JENIS_SEKOLAH_UTAMA = ["SMA", "SMK", "MA"]

_USECOLS = {
    "pendaftar": [
        "pilihan_ke", "tahun_periode", "prodi_key", "subjalur_mandiri", "is_prodi_kampus",
        "sekolah_key", "namaSekolah", "jenis_sekolah", "status_sekolah", "kota_sekolah",
        "flag_data_uji",
    ],
    "mhs_baru": [
        "tahun_angkatan", "prodi_key", "jalur_group", "is_jalur_sma", "is_daftar_ulang", "jenis_kelamin",
        "sekolah_key", "namaSekolah", "jenis_sekolah", "status_sekolah", "kota_sekolah",
        "flag_data_uji",
    ],
    "mahasiswa": [
        "tahun_angkatan", "prodi_key", "status_group", "is_aktif", "jenis_kelamin",
        "sekolah_key", "namaSekolah", "jenis_sekolah", "status_sekolah", "kota_sekolah",
        "flag_data_uji",
    ],
}

_CACHE_LOCK = RLock()
_CACHE = {}  # {"mtimes": tuple, "data": dict}


class PeminatDataError(Exception):
    """Dataset peminat tidak ditemukan / tidak valid."""


# ─────────────────────────────── Loading ────────────────────────────────

def _file_paths():
    return {name: os.path.join(DATA_DIR, fname) for name, fname in FILES.items()}


def dataset_status():
    """Info ketersediaan file untuk ditampilkan di halaman."""
    status = []
    for name, path in _file_paths().items():
        status.append({"nama": FILES[name], "path": path, "ada": os.path.exists(path)})
    return status


def _read_csv(path, name):
    try:
        return pd.read_csv(path, usecols=_USECOLS[name], low_memory=False)
    except ValueError as exc:  # kolom wajib tidak ada
        raise PeminatDataError(f"Kolom {FILES[name]} tidak sesuai format: {exc}") from exc


def _prepare_pendaftar(df):
    # ID pendaftar harus dibangun dari urutan baris ASLI, sebelum ada filter apa pun.
    df["pendaftar_id"] = (df["pilihan_ke"] == 1).cumsum()
    df = df[df["flag_data_uji"] != 1].copy()
    alias_mask = df["prodi_key"].isin(PRODI_KEY_ALIASES)
    df.loc[alias_mask, "is_prodi_kampus"] = 1
    df["prodi_key"] = df["prodi_key"].replace(PRODI_KEY_ALIASES)
    df = df.rename(columns={"tahun_periode": "tahun"})
    return df


def _prepare_mhs_baru(df):
    df = df[df["is_jalur_sma"] == 1]
    return _prepare_common(df)


def _prepare_common(df):
    df = df[df["flag_data_uji"] != 1].copy()
    return df.rename(columns={"tahun_angkatan": "tahun"})


def _build_school_index(P, B, M):
    """Satu baris per sekolah_key: label, jenis, status, kota + total metrik."""
    frames = [d[["sekolah_key", "namaSekolah", "jenis_sekolah", "status_sekolah", "kota_sekolah"]]
              for d in (P, B, M)]
    allrows = pd.concat(frames, ignore_index=True).dropna(subset=["sekolah_key"])

    def _mode(s):
        s = s.dropna()
        return s.mode().iloc[0] if not s.empty else None

    info = allrows.groupby("sekolah_key").agg(
        label=("namaSekolah", _mode),
        jenis_sekolah=("jenis_sekolah", _mode),
        status_sekolah=("status_sekolah", _mode),
        kota_sekolah=("kota_sekolah", _mode),
    )
    Pk = P[P["is_prodi_kampus"] == 1]
    info["pendaftar"] = Pk.groupby("sekolah_key")["pendaftar_id"].nunique()
    info["peminat"] = Pk.groupby("sekolah_key").size()
    info["diterima"] = B.groupby("sekolah_key").size()
    info["daftar_ulang"] = B[B["is_daftar_ulang"] == 1].groupby("sekolah_key").size()
    info["aktif"] = M[M["is_aktif"] == 1].groupby("sekolah_key").size()
    for col in ["pendaftar", "peminat", "diterima", "daftar_ulang", "aktif"]:
        info[col] = info[col].fillna(0).astype(int)
    info["label"] = info["label"].fillna(info.index.to_series())
    return info.reset_index()


def load_peminat_data():
    """Muat ketiga CSV (dicache, otomatis reload jika file berubah)."""
    paths = _file_paths()
    missing = [FILES[n] for n, p in paths.items() if not os.path.exists(p)]
    if missing:
        raise PeminatDataError(
            f"File dataset tidak ditemukan di '{DATA_DIR}': {', '.join(missing)}"
        )
    mtimes = tuple(os.path.getmtime(p) for p in paths.values())

    with _CACHE_LOCK:
        if _CACHE.get("mtimes") == mtimes:
            return _CACHE["data"]

    P = _prepare_pendaftar(_read_csv(paths["pendaftar"], "pendaftar"))
    B = _prepare_mhs_baru(_read_csv(paths["mhs_baru"], "mhs_baru"))
    M = _prepare_common(_read_csv(paths["mahasiswa"], "mahasiswa"))
    data = {"P": P, "B": B, "M": M, "sekolah": _build_school_index(P, B, M)}

    with _CACHE_LOCK:
        _CACHE["mtimes"] = mtimes
        _CACHE["data"] = data
    return data


# ─────────────────────────────── Helpers ────────────────────────────────

def _pct(num, den):
    return round(num / den * 100, 1) if den else None


def _year_range(data):
    years = set(data["P"]["tahun"].dropna()) | set(data["B"]["tahun"].dropna()) | set(data["M"]["tahun"].dropna())
    return sorted(int(y) for y in years)


def cari_sekolah(query, limit=30):
    """
    Cari sekolah dari teks bebas. Semua kata harus muncul di label/sekolah_key dan
    dicocokkan dari awal kata: "SMA" cocok dengan "SMAN", tetapi "MALANG" tidak cocok
    dengan "PEMALANG". Angka dicocokkan utuh ("3" tidak cocok dengan "13").
    """
    data = load_peminat_data()
    idx = data["sekolah"]
    query = (query or "").strip()
    if not query:
        return []
    exact = idx[idx["sekolah_key"] == query]
    if len(exact) == 1:
        return exact.to_dict(orient="records")

    # Samakan penulisan panjang dengan singkatan yang dipakai di dataset.
    norm = query.upper()
    norm = re.sub(r"\bMADRASAH\s+ALIYAH\s+NEGERI\b", "MAN", norm)
    norm = re.sub(r"\bMADRASAH\s+ALIYAH\b", "MA", norm)
    norm = re.sub(r"\b(SMA|SMK)\s+NEGERI\b", r"\1N", norm)

    haystack = (idx["label"].fillna("") + " " + idx["sekolah_key"].fillna("")).str.upper()
    mask = pd.Series(True, index=idx.index)
    for term in re.split(r"\s+", norm):
        if not term:
            continue
        pattern = rf"(?<![A-Z0-9]){re.escape(term)}"
        if term.isdigit():
            pattern += r"(?!\d)"
        mask &= haystack.str.contains(pattern, regex=True, na=False)
    hasil = idx[mask].sort_values(["pendaftar", "diterima"], ascending=False)
    return hasil.head(limit).to_dict(orient="records")


def daftar_sekolah_options(limit=3000):
    """Opsi datalist (sekolah dengan aktivitas terbanyak dulu)."""
    idx = load_peminat_data()["sekolah"]
    idx = idx.assign(total=idx["pendaftar"] + idx["diterima"] + idx["aktif"])
    idx = idx.sort_values("total", ascending=False).head(limit)
    return idx[["sekolah_key", "label", "kota_sekolah"]].to_dict(orient="records")


# ─────────────────────────── Analisis 1 sekolah ─────────────────────────

def analisis_sekolah(sekolah_key):
    data = load_peminat_data()
    idx = data["sekolah"]
    row = idx[idx["sekolah_key"] == sekolah_key]
    if row.empty:
        return None
    info = row.iloc[0].to_dict()

    P = data["P"]
    Pk = P[P["is_prodi_kampus"] == 1]
    B, M = data["B"], data["M"]
    p = Pk[Pk["sekolah_key"] == sekolah_key]
    b = B[B["sekolah_key"] == sekolah_key]
    m = M[M["sekolah_key"] == sekolah_key]
    b_mandiri = b[b["jalur_group"] == "MANDIRI"]
    m_aktif = m[m["is_aktif"] == 1]

    # ── Per tahun ────────────────────────────────────────────────
    years = _year_range(data)
    total_pendaftar_tahun = Pk.groupby("tahun")["pendaftar_id"].nunique()
    per_tahun = pd.DataFrame(index=years)
    per_tahun["pendaftar"] = p.groupby("tahun")["pendaftar_id"].nunique()
    per_tahun["peminat"] = p.groupby("tahun").size()
    per_tahun["pilihan_1"] = p[p["pilihan_ke"] == 1].groupby("tahun").size()
    per_tahun["diterima"] = b.groupby("tahun").size()
    per_tahun["diterima_mandiri"] = b_mandiri.groupby("tahun").size()
    per_tahun["daftar_ulang"] = b[b["is_daftar_ulang"] == 1].groupby("tahun").size()
    per_tahun["aktif"] = m_aktif.groupby("tahun").size()
    per_tahun = per_tahun.fillna(0).astype(int)
    per_tahun["pangsa_pendaftar_pct"] = [
        _pct(per_tahun.at[y, "pendaftar"], total_pendaftar_tahun.get(y, 0)) for y in years
    ]
    # Tahun tanpa data mahasiswa baru sama sekali (mis. 2016) -> konversi tidak bisa dihitung.
    tahun_ada_penerimaan = set(B["tahun"].dropna().astype(int))
    per_tahun["konversi_mandiri_pct"] = [
        _pct(per_tahun.at[y, "diterima_mandiri"], per_tahun.at[y, "pendaftar"])
        if y in tahun_ada_penerimaan else None
        for y in years
    ]
    per_tahun.index.name = "tahun"
    per_tahun_records = [
        {k: (None if isinstance(v, float) and pd.isna(v) else v) for k, v in rec.items()}
        for rec in per_tahun.reset_index().to_dict(orient="records")
    ]

    # ── Per prodi ────────────────────────────────────────────────
    per_prodi = pd.DataFrame({
        "peminat": p.groupby("prodi_key").size(),
        "pilihan_1": p[p["pilihan_ke"] == 1].groupby("prodi_key").size(),
        "diterima": b.groupby("prodi_key").size(),
        "daftar_ulang": b[b["is_daftar_ulang"] == 1].groupby("prodi_key").size(),
        "aktif": m_aktif.groupby("prodi_key").size(),
    }).fillna(0).astype(int)
    per_prodi = per_prodi.sort_values(["peminat", "diterima", "aktif"], ascending=False)
    per_prodi.index.name = "prodi"
    per_prodi_records = per_prodi.reset_index().to_dict(orient="records")

    # ── Jalur masuk (diterima) & jalur pendaftaran mandiri ───────
    jalur_diterima = b["jalur_group"].value_counts().to_dict()
    subjalur_pendaftar = (
        p[p["pilihan_ke"] == 1]["subjalur_mandiri"].value_counts().to_dict()
    )
    gender_diterima = b["jenis_kelamin"].map({"L": "Laki-laki", "P": "Perempuan"}).value_counts().to_dict()

    # ── Peringkat dibanding sekolah lain ────────────────────────
    # Hanya sekolah yang punya pendaftar; peringkat = 1 + jumlah sekolah dgn pendaftar lebih banyak.
    ada_pendaftar = idx[idx["pendaftar"] > 0]
    sekota = ada_pendaftar[ada_pendaftar["kota_sekolah"] == info.get("kota_sekolah")]
    peringkat_nasional = peringkat_kota = None
    if info["pendaftar"] > 0:
        peringkat_nasional = int((ada_pendaftar["pendaftar"] > info["pendaftar"]).sum()) + 1
        if info.get("kota_sekolah"):
            peringkat_kota = int((sekota["pendaftar"] > info["pendaftar"]).sum()) + 1

    totals = {
        "pendaftar": int(p["pendaftar_id"].nunique()),
        "peminat": int(len(p)),
        "diterima": int(len(b)),
        "diterima_mandiri": int(len(b_mandiri)),
        "daftar_ulang": int((b["is_daftar_ulang"] == 1).sum()),
        "aktif": int(len(m_aktif)),
    }
    totals["rata_pilihan_per_pendaftar"] = (
        round(totals["peminat"] / totals["pendaftar"], 2) if totals["pendaftar"] else None
    )
    totals["konversi_mandiri_pct"] = _pct(totals["diterima_mandiri"], totals["pendaftar"])
    totals["daftar_ulang_pct"] = _pct(totals["daftar_ulang"], totals["diterima"])

    return {
        "info": info,
        "totals": totals,
        "per_tahun": per_tahun_records,
        "per_prodi": per_prodi_records,
        "jalur_diterima": jalur_diterima,
        "subjalur_pendaftar": subjalur_pendaftar,
        "gender_diterima": gender_diterima,
        "peringkat_nasional": peringkat_nasional,
        "jumlah_sekolah": int(len(ada_pendaftar)),
        "peringkat_kota": peringkat_kota,
        "jumlah_sekolah_kota": int(len(sekota)),
        "insights": _insights(per_tahun, per_prodi, totals),
    }


def _insights(per_tahun, per_prodi, totals):
    """Kalimat ringkas otomatis untuk membantu membaca data."""
    out = []
    pt = per_tahun[per_tahun["pendaftar"] > 0]
    if not pt.empty:
        puncak = int(pt["pendaftar"].idxmax())
        out.append(f"Pendaftar Mandiri terbanyak terjadi pada {puncak} "
                   f"({int(pt.loc[puncak, 'pendaftar'])} orang).")
        tahun = sorted(pt.index)
        if len(tahun) >= 6:
            akhir = per_tahun.loc[tahun[-3:], "pendaftar"].mean()
            awal = per_tahun.loc[tahun[-6:-3], "pendaftar"].mean()
            if awal:
                delta = (akhir - awal) / awal * 100
                arah = "naik" if delta > 0 else "turun"
                out.append(f"Rata-rata pendaftar 3 tahun terakhir ({tahun[-3]}–{tahun[-1]}) {arah} "
                           f"{abs(delta):.0f}% dibanding 3 tahun sebelumnya.")
    if not per_prodi.empty and per_prodi["peminat"].sum() > 0:
        top = per_prodi["peminat"].idxmax()
        out.append(f"Prodi paling diminati: {top} ({int(per_prodi.loc[top, 'peminat'])} pilihan).")
        if per_prodi["diterima"].sum() > 0:
            top_d = per_prodi["diterima"].idxmax()
            out.append(f"Prodi dengan penerimaan terbanyak (semua jalur): {top_d} "
                       f"({int(per_prodi.loc[top_d, 'diterima'])} orang).")
    if totals.get("konversi_mandiri_pct") is not None:
        out.append(f"Dari {totals['pendaftar']} pendaftar Mandiri, {totals['diterima_mandiri']} diterima "
                   f"lewat jalur Mandiri ({totals['konversi_mandiri_pct']}%).")
    if totals.get("rata_pilihan_per_pendaftar"):
        out.append(f"Rata-rata tiap pendaftar memilih {totals['rata_pilihan_per_pendaftar']} prodi Polinema.")
    return out


# ───────────────────────────── Ringkasan umum ───────────────────────────

def ringkasan_umum(tahun=None, jenis=None, kota=None, limit=50):
    """Ranking sekolah + ringkasan per jenis sekolah, dengan filter opsional."""
    data = load_peminat_data()
    P = data["P"][data["P"]["is_prodi_kampus"] == 1]
    B, M = data["B"], data["M"]
    idx = data["sekolah"].set_index("sekolah_key")

    def _filter(df):
        if tahun:
            df = df[df["tahun"] == tahun]
        if jenis:
            df = df[df["jenis_sekolah"] == jenis]
        if kota:
            df = df[df["kota_sekolah"] == kota]
        return df

    p, b, m = _filter(P), _filter(B), _filter(M)
    m_aktif = m[m["is_aktif"] == 1]

    sekolah = pd.DataFrame({
        "pendaftar": p.groupby("sekolah_key")["pendaftar_id"].nunique(),
        "peminat": p.groupby("sekolah_key").size(),
        "diterima": b.groupby("sekolah_key").size(),
        "daftar_ulang": b[b["is_daftar_ulang"] == 1].groupby("sekolah_key").size(),
        "aktif": m_aktif.groupby("sekolah_key").size(),
    }).fillna(0).astype(int)
    sekolah = sekolah.join(idx[["label", "jenis_sekolah", "kota_sekolah"]], how="left")
    sekolah = sekolah.sort_values(["pendaftar", "diterima", "aktif"], ascending=False)
    sekolah.index.name = "sekolah_key"
    top = sekolah.head(limit).reset_index().to_dict(orient="records")

    jenis_list = JENIS_SEKOLAH_UTAMA + ["LAINNYA"]

    def _jenis_group(s):
        return s.where(s.isin(JENIS_SEKOLAH_UTAMA), "LAINNYA")

    per_jenis = pd.DataFrame({
        "pendaftar": p.groupby(_jenis_group(p["jenis_sekolah"]))["pendaftar_id"].nunique(),
        "peminat": p.groupby(_jenis_group(p["jenis_sekolah"])).size(),
        "diterima": b.groupby(_jenis_group(b["jenis_sekolah"])).size(),
        "aktif": m_aktif.groupby(_jenis_group(m_aktif["jenis_sekolah"])).size(),
    }).reindex(jenis_list).fillna(0).astype(int)
    per_jenis.index.name = "jenis"

    # Tren pendaftar per tahun per jenis (abaikan filter tahun agar trennya utuh).
    p_tren = data["P"][data["P"]["is_prodi_kampus"] == 1]
    if jenis:
        p_tren = p_tren[p_tren["jenis_sekolah"] == jenis]
    if kota:
        p_tren = p_tren[p_tren["kota_sekolah"] == kota]
    tren = (
        p_tren.assign(jenis=_jenis_group(p_tren["jenis_sekolah"]))
        .groupby(["tahun", "jenis"])["pendaftar_id"].nunique()
        .unstack(fill_value=0)
        .reindex(columns=jenis_list, fill_value=0)
    )

    return {
        "top_sekolah": top,
        "jumlah_sekolah": int((sekolah[["pendaftar", "diterima", "aktif"]].sum(axis=1) > 0).sum()),
        "per_jenis": per_jenis.reset_index().to_dict(orient="records"),
        "totals": {
            "pendaftar": int(p["pendaftar_id"].nunique()),
            "peminat": int(len(p)),
            "diterima": int(len(b)),
            "daftar_ulang": int((b["is_daftar_ulang"] == 1).sum()),
            "aktif": int(len(m_aktif)),
        },
        "tren": {
            "tahun": [int(t) for t in tren.index],
            "series": {j: [int(v) for v in tren[j].tolist()] for j in jenis_list},
        },
    }


def filter_options():
    data = load_peminat_data()
    idx = data["sekolah"]
    kota = (
        idx[idx["pendaftar"] > 0]["kota_sekolah"].dropna().value_counts().index.tolist()
    )
    return {
        "tahun": _year_range(data),
        "jenis": JENIS_SEKOLAH_UTAMA,
        "kota": kota,
    }


# ─────────────────────────────── Export ─────────────────────────────────

def export_sekolah_excel(sekolah_key, path):
    hasil = analisis_sekolah(sekolah_key)
    if hasil is None:
        return None
    info, totals = hasil["info"], hasil["totals"]
    ringkasan = pd.DataFrame([
        ("Sekolah", info["label"]),
        ("Kunci sekolah", info["sekolah_key"]),
        ("Jenis / status", f"{info.get('jenis_sekolah') or '-'} / {info.get('status_sekolah') or '-'}"),
        ("Kota", info.get("kota_sekolah") or "-"),
        ("Pendaftar Mandiri (orang)", totals["pendaftar"]),
        ("Peminat (total pilihan prodi)", totals["peminat"]),
        ("Diterima (semua jalur)", totals["diterima"]),
        ("Diterima jalur Mandiri", totals["diterima_mandiri"]),
        ("Daftar ulang", totals["daftar_ulang"]),
        ("Mahasiswa aktif (snapshot)", totals["aktif"]),
        ("Peringkat pendaftar (semua sekolah)",
         f"{hasil['peringkat_nasional']} dari {hasil['jumlah_sekolah']}" if hasil["peringkat_nasional"] else "-"),
        ("Peringkat pendaftar (sekota)",
         f"{hasil['peringkat_kota']} dari {hasil['jumlah_sekolah_kota']}" if hasil["peringkat_kota"] else "-"),
    ], columns=["Keterangan", "Nilai"])
    insight = pd.DataFrame({"Insight": hasil["insights"]})
    definisi = pd.DataFrame([
        ("Peminat", "Jumlah pilihan ke prodi Polinema dari pendaftar jalur Mandiri (1 orang bisa >1 pilihan)."),
        ("Pendaftar", "Jumlah orang unik jalur Mandiri yang memilih minimal satu prodi Polinema."),
        ("Diterima", "Calon mahasiswa diterima lewat jalur lulusan SMA/SMK/MA (SNBP, SNBT, Mandiri, dll); jalur S2/alih jenjang/pindahan tidak dihitung."),
        ("Daftar ulang", "Diterima yang menyelesaikan daftar ulang."),
        ("Aktif", "Mahasiswa berstatus aktif pada snapshot data mahasiswa (per angkatan)."),
        ("Konversi Mandiri", "Diterima jalur Mandiri ÷ pendaftar Mandiri pada tahun yang sama."),
    ], columns=["Istilah", "Definisi"])

    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        ringkasan.to_excel(writer, sheet_name="Ringkasan", index=False)
        insight.to_excel(writer, sheet_name="Ringkasan", index=False, startrow=len(ringkasan) + 2)
        pd.DataFrame(hasil["per_tahun"]).to_excel(writer, sheet_name="Per Tahun", index=False)
        pd.DataFrame(hasil["per_prodi"]).to_excel(writer, sheet_name="Per Prodi", index=False)
        pd.DataFrame(list(hasil["jalur_diterima"].items()), columns=["Jalur", "Diterima"]).to_excel(
            writer, sheet_name="Jalur Masuk", index=False)
        definisi.to_excel(writer, sheet_name="Definisi", index=False)
        for ws in writer.sheets.values():
            for col in ws.columns:
                width = max(len(str(c.value)) if c.value is not None else 0 for c in col)
                ws.column_dimensions[col[0].column_letter].width = min(max(12, width + 2), 70)
    return path
