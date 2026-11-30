# Proyek Akhir Metode Inversi – Kelompok 9
**Universitas Gadjah Mada | Praktikum Metode Inversi**

---

## Deskripsi
Proyek ini melakukan **inversi 1D data VES (Vertical Electrical Sounding) konfigurasi Schlumberger** untuk mendapatkan model resistivitas bawah permukaan beserta estimasi ketidakpastiannya.

---

## Anggota Kelompok 9
*(Sesuaikan dengan nama anggota kelompok)*

---

## Data Lapangan
File: [`ves_kelompok_09.csv`](ves_kelompok_09.csv)

| Parameter | Nilai |
|-----------|-------|
| Jumlah titik | 24 |
| AB/2 | 1.0 – 300.0 m |
| ρa min | ~43.7 Ω·m |
| ρa maks | ~200.0 Ω·m |

---

## Model Awal (Initial Model)

**Dasar penentuan:**
- Inspeksi kurva ρa log-log → tipe kurva **KH** (4 lapisan)
- AB/2 = 1–10 m: ρa menurun → lapisan konduktif di atas
- AB/2 = 10–50 m: ρa naik → lapisan resistif menengah
- AB/2 > 50 m: ρa terus naik → half-space resistif
- Kedalaman awal menggunakan aturan praktis: **z ≈ AB/2 / 2**

| Layer | ρ awal (Ω·m) | h awal (m) |
|-------|-------------|-----------|
| 1     | 85          | 3         |
| 2     | 40          | 8         |
| 3     | 100         | 30        |
| 4     | 180         | ∞ (half-space) |

---

## Metode Inversi

**Algoritma:** Levenberg-Marquardt (LM)

**Formulasi:**

Meminimasi fungsi objektif:

```
Φ(m) = || log(ρa_obs) - log(ρa_cal(m)) ||²
```

**Forward model:** Rekursi Pekeris untuk konfigurasi Schlumberger  
**Jacobian:** Finite difference (central differences, δm = 1×10⁻³)  
**Parameter:** log(ρ) dan log(h) → menjaga nilai tetap positif  
**Update rule:**

```
Δm = (JᵀJ + λI)⁻¹ Jᵀ r
```

**Adaptasi λ:**  
- Jika RMS turun → λ ×= 0.5 (lebih ke arah Gauss-Newton)  
- Jika RMS naik → λ ×= 2.0 (lebih ke arah gradient descent)

---

## Hasil Inversi

Lihat [`laporan_inversi.txt`](laporan_inversi.txt) untuk laporan lengkap.  
Lihat [`hasil_inversi.png`](hasil_inversi.png) untuk visualisasi.

**Output figure:**
1. **Kurva fitting** – data lapangan vs model inversi vs model awal (log-log)
2. **Model lapisan 1D** – penampang resistivitas vs kedalaman + error bars
3. **Kurva konvergensi** – RMS error per iterasi

---

## Cara Menjalankan

**Prasyarat:** Python 3.x dengan numpy, scipy, matplotlib

```bash
# Install dependensi
pip install numpy scipy matplotlib

# Jalankan inversi
python ves_inversion.py
```

**Output yang dihasilkan:**
- `hasil_inversi.png` – plot kurva fitting dan model
- `laporan_inversi.txt` – laporan teks lengkap

---

## Struktur Repository

```
.
├── ves_kelompok_09.csv      # Data lapangan VES
├── ves_inversion.py         # Script inversi utama
├── hasil_inversi.png        # Hasil plot (generated)
├── laporan_inversi.txt      # Laporan teks (generated)
└── README.md                # Dokumentasi ini
```

---

## Referensi
- Ghosh, D.P. (1971). The application of linear filter theory to the direct interpretation of geoelectrical resistivity measurements. *Geophysical Prospecting*, 19(2), 192-217.
- Levenberg, K. (1944). A method for the solution of certain problems in least squares. *Quarterly of Applied Mathematics*, 2(2), 164-168.
- Marquardt, D.W. (1963). An algorithm for least-squares estimation of nonlinear parameters. *SIAM Journal on Applied Mathematics*, 11(2), 431-441.
- Telford, W.M., Geldart, L.P., & Sheriff, R.E. (1990). *Applied Geophysics* (2nd ed.). Cambridge University Press.

---

*Deadline: 2 Desember 2026 | Presentasi: P10 (3 Desember 2026)*
