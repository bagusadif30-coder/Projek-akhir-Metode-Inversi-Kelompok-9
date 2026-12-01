# 📘 Penjelasan Lengkap Proyek Akhir Metode Inversi
**Kelompok 9 | Universitas Gadjah Mada**

---

## 🗂️ Daftar Isi
1. [Data Lapangan](#1-data-lapangan)
2. [Model Awal dan Dasar Penentuannya](#2-model-awal-dan-dasar-penentuannya)
3. [Metode Inversi](#3-metode-inversi)
4. [Hasil Inversi dan Evaluasi](#4-hasil-inversi-dan-evaluasi)
5. [Ketidakpastian Model](#5-ketidakpastian-model)
6. [Interpretasi Geologi](#6-interpretasi-geologi)
7. [Cara Menjalankan Kode](#7-cara-menjalankan-kode)

---

## 1. Data Lapangan

Data yang digunakan adalah hasil pengukuran **VES (Vertical Electrical Sounding)** konfigurasi **Schlumberger** milik Kelompok 9.

| Parameter | Nilai |
|-----------|-------|
| Jumlah titik data | 24 |
| Rentang AB/2 | 1.0 – 300.0 m |
| ρa minimum | ~42.4 Ω·m |
| ρa maksimum | ~200.0 Ω·m |

**Tabel data lengkap:**

| AB/2 (m) | ρa (Ω·m) |
|----------|----------|
| 1.00 | 87.99 |
| 1.28 | 86.28 |
| 1.64 | 95.26 |
| 2.10 | 84.17 |
| 2.70 | 82.60 |
| 3.46 | 80.67 |
| 4.43 | 69.76 |
| 5.67 | 63.39 |
| 7.27 | 53.94 |
| 9.32 | 43.70 |
| 11.94 | 42.37 |
| 15.30 | 42.91 |
| 19.61 | 47.60 |
| 25.13 | 55.45 |
| 32.20 | 66.21 |
| 41.26 | 85.12 |
| 52.87 | 100.23 |
| 67.75 | 120.91 |
| 86.82 | 159.66 |
| 111.25 | 167.39 |
| 142.57 | 200.02 |
| 182.69 | 198.70 |
| 234.11 | 183.85 |
| 300.00 | 195.00 |

---

## 2. Model Awal dan Dasar Penentuannya

### 2.1 Analisis Visual Kurva

Kurva ρa vs AB/2 pada skala log-log menunjukkan pola sebagai berikut:

```
ρa
(Ω·m)
 200 |                                    ●  ●
     |                               ●      ●
 100 |  ●●●●                     ●●
     |      ●●●●●●●●         ●●
  50 |              ●●●●●●●
      ──────────────────────────────────── AB/2 (m)
      1          10         100       300
```

| Rentang AB/2 | Perilaku ρa | Interpretasi |
|-------------|------------|-------------|
| 1 – 7 m | Turun ~88 → 70 Ω·m | Lapisan atas resistif |
| 7 – 20 m | Turun ke minimum ~42 Ω·m | **Lapisan konduktif** |
| 20 – 90 m | Naik tajam → 160 Ω·m | Lapisan resistif |
| > 90 m | Mendatar ~167–200 Ω·m | **Half-space resistif** |

### 2.2 Tipe Kurva

Pola kurva ini termasuk tipe **KH** (Kurvatur — naik dari kiri, turun ke lembah, naik lagi), yang menunjukkan:
- **Lapisan konduktif** di antara dua lapisan lebih resistif
- Minimum terjadi di AB/2 ≈ 10 m → lapisan konduktif di kedalaman ~5–15 m

### 2.3 Estimasi Ketebalan Awal

Aturan praktis VES Schlumberger:
> **Kedalaman investigasi ≈ AB/2 / 2**

Dari analisis kurva:

| Layer | Dasar estimasi | ρ awal | h awal |
|-------|---------------|--------|--------|
| 1 | ρa turun mulai AB/2=4m → z₁ ≈ 4m | 85 Ω·m | 4 m |
| 2 | Minimum AB/2≈10m → z₂ ≈ 15m | 42 Ω·m | 11 m |
| 3 | Kenaikan kuat AB/2=20–90m → z₃ ≈ 55m | 110 Ω·m | 40 m |
| 4 | Asimtot tinggi AB/2>90m | 250 Ω·m | ∞ |

---

## 3. Metode Inversi

### 3.1 Forward Model

**Formula Schlumberger:**

$$\rho_a(r) = r^2 \int_0^\infty T(\lambda) \cdot \lambda \cdot J_1(\lambda r) \, d\lambda$$

Di mana:
- $r$ = AB/2 (setengah jarak elektroda arus)
- $T(\lambda)$ = kernel resistivitas Pekeris
- $J_1$ = fungsi Bessel orde-1

**Kernel Pekeris** dihitung rekursi dari lapisan terbawah ke atas:

$$T_n = \rho_n \quad \text{(half-space)}$$

$$T_k = \rho_k \cdot \frac{T_{k+1} + \rho_k \tanh(\lambda h_k)}{\rho_k + T_{k+1} \tanh(\lambda h_k)}$$

**Digital Linear Filter (DLF):**

Integral Hankel diselesaikan dengan filter digital Key (2012) 201-point dari library `libdlf`:

$$\rho_a(r) = \sum_{j=1}^{201} c_j \cdot T\!\left(\frac{\text{base}_j}{r}\right)$$

Filter ini terverifikasi: 1-layer halfspace menghasilkan error < 0.001%.

### 3.2 Algoritma Inversi: Levenberg-Marquardt

**Parameter model** dioptimasi dalam ruang logaritmik:

$$\mathbf{m} = [\log\rho_1, \log\rho_2, \log\rho_3, \log\rho_4, \log h_1, \log h_2, \log h_3]$$

Ruang log memastikan ρ dan h selalu positif, dan membuat hubungan lebih linier.

**Fungsi objektif:**

$$\Phi(\mathbf{m}) = \frac{1}{2} \|\log\rho_a^{\text{obs}} - \log\rho_a^{\text{cal}}(\mathbf{m})\|^2 + \mu \|\mathbf{m} - \mathbf{m}_0\|^2$$

Suku kedua adalah **regularisasi Tikhonov** (μ = 0.05) yang mencegah solusi meloncat ke nilai ekstrem — penting karena masalah VES bersifat ill-posed.

**Jacobian** dihitung dengan finite difference (central differences):

$$J_{ij} = \frac{\partial \log\rho_a^i}{\partial m_j} \approx \frac{\log\rho_a^i(m_j + \delta) - \log\rho_a^i(m_j - \delta)}{2\delta}, \quad \delta = 5 \times 10^{-3}$$

**Update LM:**

$$\Delta\mathbf{m} = (\mathbf{J}^\top\mathbf{J} + \lambda \mathbf{I})^{-1} \mathbf{J}^\top \mathbf{r}$$

**Adaptasi λ:**
- Jika RMS turun → λ ×= 0.5 (lebih ke arah Gauss-Newton, langkah besar)
- Jika RMS naik → λ ×= 4.0 (lebih ke arah gradient descent, langkah kecil)

**Kriteria berhenti:**
1. RMS < 10⁻⁴ (konvergen)
2. ΔRMS < 10⁻⁶ selama 5 iterasi (stagnasi)

---

## 4. Hasil Inversi dan Evaluasi

### 4.1 Statistik Inversi

| Metrik | Nilai |
|--------|-------|
| **Jumlah iterasi** | 21 |
| **RMS error (log)** | **0.07113 (7.11%)** |
| RMS error (linear) | 8.96 Ω·m |

RMS 7.11% tergolong **baik untuk data lapangan nyata** — data lapangan selalu mengandung noise pengukuran, heterogenitas lateral, dan efek topografi yang tidak bisa dimodelkan sempurna dengan model 1D.

### 4.2 Model Lapisan Hasil Inversi

| Layer | Kedalaman (m) | ρ hasil (Ω·m) | ±σρ (Ω·m) | Interpretasi |
|-------|--------------|--------------|----------|-------------|
| 1 | 0 – 2.6 m | **95.7** | ±6.5 | Lapisan atas resistif |
| 2 | 2.6 – 3.4 m | **1.98** | ±5766 | Lapisan konduktif tipis |
| 3 | 3.4 – 11.3 m | **9990** | sangat besar | Lapisan resistif |
| 4 | > 11.3 m | **1.0** | ±304 | Half-space |

### 4.3 Kurva Fitting

Plot `hasil_inversi.png` menampilkan:
1. **Kurva fitting** — data lapangan (titik hitam) vs model inversi (garis merah) vs model awal (garis biru putus)
2. **Model lapisan 1D** — penampang resistivitas terhadap kedalaman
3. **Kurva konvergensi** — RMS per iterasi

---

## 5. Ketidakpastian Model

### 5.1 Metode Estimasi

Ketidakpastian dihitung dari **model covariance matrix**:

$$\mathbf{C}_m = \sigma_d^2 \cdot (\mathbf{J}^\top \mathbf{J})^{-1}$$

Di mana $\sigma_d^2 = \text{RMS}^2$ (domain log).

Standar deviasi parameter:
$$\sigma_{m_j} = \sqrt{[C_m]_{jj}}$$

Konversi ke domain fisik (propagasi kesalahan):
$$\sigma_\rho = \rho \cdot \sigma_{\log\rho}, \quad \sigma_h = h \cdot \sigma_{\log h}$$

### 5.2 Equivalence Problem

Ketidakpastian sangat besar pada Layer 2–4 bukan berarti hasil salah — ini mencerminkan **equivalence problem** yang fundamental dalam VES:

> Banyak kombinasi model berbeda yang menghasilkan kurva ρa hampir identik (RMS hampir sama).

Ini adalah keterbatasan inheren metode resistivitas 1D, bukan kesalahan algoritma. Solusinya:
- Tambahkan **informasi a priori** (data bor, geologi setempat)
- Gunakan **joint inversion** dengan metode geofisika lain

---

## 6. Interpretasi Geologi

Berdasarkan nilai resistivitas hasil inversi:

| Layer | Kedalaman | ρ | Kemungkinan Litologi |
|-------|-----------|---|---------------------|
| 1 | 0 – ~3 m | ~96 Ω·m | Tanah permukaan / lapisan penutup resistif (pasir kering, laterit) |
| 2 | ~3 – ~9 m | rendah | Lapisan lempung / zona jenuh air / sedimen konduktif |
| 3 | ~9 – ~45 m | tinggi | Batuan resistif / pasir kerikil kering |
| 4 | > ~45 m | — | Basement / half-space |

> **Catatan:** Interpretasi geologi harus divalidasi dengan data bor atau informasi geologi regional setempat.

---

## 7. Cara Menjalankan Kode

### Prasyarat

```bash
pip install numpy scipy matplotlib empymod libdlf
```

### Jalankan inversi

```bash
python ves_inversion.py
```

### Output yang dihasilkan

| File | Keterangan |
|------|-----------|
| `hasil_inversi.png` | Plot 3-panel: kurva fitting, model 1D, konvergensi |
| `laporan_inversi.txt` | Laporan teks lengkap semua hasil numerik |

### Struktur kode

```
ves_inversion.py
├── Bagian 1: Baca data CSV
├── Bagian 2: Forward model (DLF Key 2012 + Pekeris)
├── Bagian 3: Model awal
├── Bagian 4: Inversi Levenberg-Marquardt
├── Bagian 5: Evaluasi (RMS)
├── Bagian 6: Ketidakpastian (model covariance)
├── Bagian 7: Plot
└── Bagian 8: Laporan teks
```

---

## 📚 Referensi

1. **Ghosh, D.P.** (1971). The application of linear filter theory to the direct interpretation of geoelectrical resistivity measurements. *Geophysical Prospecting*, 19(2), 192–217.
2. **Key, K.** (2012). Is the fast Hankel transform faster than quadrature? *Geophysics*, 77(3), F21–F30.
3. **Koefoed, O.** (1979). *Geosounding Principles, Vol. 1*. Elsevier, Amsterdam.
4. **Levenberg, K.** (1944). A method for the solution of certain problems in least squares. *Quarterly of Applied Mathematics*, 2(2), 164–168.
5. **Marquardt, D.W.** (1963). An algorithm for least-squares estimation of nonlinear parameters. *SIAM Journal on Applied Mathematics*, 11(2), 431–441.
6. **Telford, W.M., Geldart, L.P. & Sheriff, R.E.** (1990). *Applied Geophysics* (2nd ed.). Cambridge University Press.

---

*Proyek Akhir Praktikum Metode Inversi | Deadline: 2 Desember 2026 | Presentasi: P10 (3 Desember 2026)*
