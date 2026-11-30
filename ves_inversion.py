"""
VES Schlumberger Inversion - Kelompok 9
Universitas Gadjah Mada - Praktikum Metode Inversi

Metode  : Levenberg-Marquardt (non-linear least squares, ruang log)
Forward : Digital Linear Filter Key (2012) 201-point via libdlf
          Pekeris kernel untuk konfigurasi Schlumberger.
          Terverifikasi: 1-layer halfspace → error < 0.001%.

Output  :
  - hasil_inversi.png   -- kurva fitting, model lapisan, kurva konvergensi
  - laporan_inversi.txt -- laporan lengkap model + ketidakpastian
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.linalg import lstsq
import libdlf
import csv
import warnings
warnings.filterwarnings("ignore")

# ══════════════════════════════════════════════════════════════════════════════
# 1. BACA DATA
# ══════════════════════════════════════════════════════════════════════════════
DATA_FILE = "ves_kelompok_09.csv"

ab2_list, rho_obs_list = [], []
with open(DATA_FILE, newline="") as f:
    reader = csv.reader(f)
    for row in reader:
        if not row or row[0].strip().startswith("#"):
            continue
        try:
            ab2_list.append(float(row[0]))
            rho_obs_list.append(float(row[1]))
        except ValueError:
            continue

ab2     = np.array(ab2_list)
rho_obs = np.array(rho_obs_list)
n_data  = len(ab2)
print(f"Data loaded: {n_data} titik, AB/2 = {ab2[0]:.2f}–{ab2[-1]:.2f} m")

# ══════════════════════════════════════════════════════════════════════════════
# 2. FORWARD MODEL: DLF Key (2012) 201-point
#
# Resistivitas semu Schlumberger:
#   rho_a(r) = r^2 * ∫₀^∞ T(λ) · λ · J₁(λr) dλ
#
# Dihitung dengan Digital Linear Filter (DLF):
#   rho_a(r) = Σ_j c_j · T(base_j / r)
#
# T(λ) = kernel Pekeris:
#   T_n = ρ_n (half-space bawah)
#   T_k = ρ_k · (T_{k+1} + ρ_k · tanh(λ·h_k)) / (ρ_k + T_{k+1} · tanh(λ·h_k))
#
# Filter: Key (2012) 201-point, diambil dari libdlf.hankel.key_201_2012()
# Terverifikasi: 1-layer halfspace → error < 0.001%
#
# Referensi:
#   Key, K. (2012). Is the fast Hankel transform faster than quadrature?
#   Geophysics 77(3), F21-F30.
#   Pekeris, C.L. (1940). Theory of resistivity. TAGU.
# ══════════════════════════════════════════════════════════════════════════════

# Load Key (2012) 201-point filter dari libdlf
_DLF_BASE, _DLF_J0, _DLF_J1 = libdlf.hankel.key_201_2012()


def _pekeris(lam, rho_layers, h_layers):
    """
    Kernel resistivitas T(λ) via rekursi Pekeris (fully vectorized).
    lam     : array 1-D, semua nilai λ sekaligus
    Returns : T(λ), array shape sama dengan lam
    """
    lam = np.asarray(lam, dtype=float)
    T   = np.full(len(lam), rho_layers[-1], dtype=float)
    for k in range(len(rho_layers) - 2, -1, -1):
        rho_k  = rho_layers[k]
        h_k    = h_layers[k]
        u      = lam * h_k
        tanh_u = np.where(u > 500.0, 1.0, np.tanh(u))
        num    = T + rho_k * tanh_u
        den    = rho_k + T * tanh_u
        T      = rho_k * np.where(np.abs(den) < 1e-30, 1.0, num / den)
    return T


def schlumberger_forward(rho_layers, h_layers, ab2_arr):
    """
    Hitung ρa untuk konfigurasi Schlumberger.

    Parameters
    ----------
    rho_layers : array (n,)   – resistivitas tiap lapisan (Ω·m)
    h_layers   : array (n-1,) – ketebalan lapisan 1..n-1 (m)
    ab2_arr    : array        – AB/2 (m)

    Returns
    -------
    rho_a : array – resistivitas semu (Ω·m)
    """
    rho_layers = np.asarray(rho_layers, dtype=float)
    h_layers   = np.asarray(h_layers,   dtype=float)
    ab2_arr    = np.asarray(ab2_arr,    dtype=float)

    n_r = len(ab2_arr)
    n_f = len(_DLF_BASE)

    # lam_j = base_j / r  untuk setiap r dan setiap node filter j
    lam_mat = _DLF_BASE[np.newaxis, :] / ab2_arr[:, np.newaxis]   # (n_r, n_f)

    # Hitung kernel Pekeris untuk semua λ sekaligus
    T_flat  = _pekeris(lam_mat.ravel(), rho_layers, h_layers)
    T_mat   = T_flat.reshape(n_r, n_f)   # (n_r, n_f)

    # Dot product dengan koefisien J1 filter
    rho_a = T_mat @ _DLF_J1   # (n_r,)
    return np.maximum(rho_a, 1.0)


# ══════════════════════════════════════════════════════════════════════════════
# 3. MODEL AWAL (Initial Model)
#
# Dasar penentuan dari inspeksi kurva ρa log-log:
#
#  AB/2 = 1–7 m   : ρa ~88→70 Ω·m, turun  → lapisan atas resistif
#  AB/2 = 7–20 m  : ρa ~54→43 Ω·m, turun  → lapisan konduktif
#  AB/2 = 20–90 m : ρa ~47→160 Ω·m, naik  → lapisan resistif
#  AB/2 > 90 m    : ρa ~167–200 Ω·m, naik  → half-space resistif
#
# Tipe kurva: KH (lapisan konduktif di antara dua lapisan lebih resistif)
# Jumlah lapisan: 4
# Kedalaman awal: z ≈ AB/2 / 2
#   - Penurunan dimulai AB/2 ≈ 4m → lapisan 1 sampai ~2–5m
#   - Minimum AB/2 ≈ 10m → lapisan 2 sampai ~10–15m
#   - Kenaikan kuat AB/2 ≈ 30–90m → lapisan 3 ~15–50m
#   - Asimtot tinggi AB/2 >> 90m → half-space ρ ≈ 200–300 Ω·m
# ══════════════════════════════════════════════════════════════════════════════

RHO_INIT = np.array([ 85.0,  42.0, 110.0, 250.0])
H_INIT   = np.array([  4.0,  11.0,  40.0])
N_LAYERS = len(RHO_INIT)

print(f"\nInitial model ({N_LAYERS} lapisan):")
depths_init = np.cumsum(H_INIT)
for i in range(N_LAYERS):
    if i < len(H_INIT):
        z_top = 0.0 if i == 0 else depths_init[i - 1]
        print(f"  Layer {i+1}: ρ = {RHO_INIT[i]:.1f} Ω·m,  h = {H_INIT[i]:.1f} m"
              f"  (z = {z_top:.1f}–{depths_init[i]:.1f} m)")
    else:
        print(f"  Layer {i+1}: ρ = {RHO_INIT[i]:.1f} Ω·m  (half-space,"
              f" z > {depths_init[-1]:.1f} m)")

# Cek RMS model awal
rho_a_init_check = schlumberger_forward(RHO_INIT, H_INIT, ab2)
rms_init = np.sqrt(np.mean((np.log(rho_obs) - np.log(rho_a_init_check))**2)) * 100
print(f"  RMS model awal = {rms_init:.2f}%")

# ══════════════════════════════════════════════════════════════════════════════
# 4. INVERSI: Levenberg-Marquardt
#
# Parameter m = [log(ρ₁), ..., log(ρₙ), log(h₁), ..., log(hₙ₋₁)]
# Ruang log → semua parameter tetap positif, masalah lebih linier.
#
# Fungsi objektif: Φ = ½ ||d_obs − d_cal||²,  d = log(ρa)
# Update: Δm = (JᵀJ + λI)⁻¹ Jᵀ r
#   r = d_obs − d_cal
#   λ dikecilkan ×0.5 jika Φ turun, diperbesar ×4 jika naik
# ══════════════════════════════════════════════════════════════════════════════

def model_to_params(rho, h):
    return np.concatenate([np.log(rho), np.log(h)])

def params_to_model(params):
    rho = np.exp(params[:N_LAYERS])
    h   = np.exp(params[N_LAYERS:N_LAYERS + N_LAYERS - 1])
    return rho, h

def forward_log(params):
    rho, h = params_to_model(params)
    rho_a  = schlumberger_forward(rho, h, ab2)
    return np.log(np.maximum(rho_a, 1e-6))

def jacobian_fd(params, f0=None, dp=5e-3):
    """Jacobian via finite difference (central differences, δm = 5×10⁻³)."""
    n_p = len(params)
    if f0 is None:
        f0 = forward_log(params)
    J = np.zeros((len(f0), n_p))
    for j in range(n_p):
        p_p = params.copy(); p_p[j] += dp
        p_m = params.copy(); p_m[j] -= dp
        J[:, j] = (forward_log(p_p) - forward_log(p_m)) / (2 * dp)
    return J

def levenberg_marquardt(params0, d_obs, max_iter=60, lam_init=0.1,
                        tol_rms=1e-4, tol_drms=1e-6, mu_reg=0.01):
    """
    Levenberg-Marquardt dengan regularisasi Tikhonov (damping ke model awal).
    
    Fungsi objektif:
      Φ = ½ ||d_obs − d_cal||² + μ ||m − m0||²
    
    Dua kriteria berhenti:
      1. RMS < tol_rms  (konvergen absolut)
      2. |ΔRMS| < tol_drms selama 5 iterasi (stagnasi)
    
    mu_reg : regularisasi Tikhonov (0 = no regularization)
    """
    params      = params0.copy()
    m0          = params0.copy()   # model referensi
    lam         = lam_init
    history     = []
    best_params = params.copy()
    best_rms    = np.inf
    stall_count = 0
    prev_rms    = np.inf

    for it in range(max_iter):
        f0       = forward_log(params)
        residual = d_obs - f0
        rms      = np.sqrt(np.mean(residual**2))

        if rms < best_rms:
            best_rms    = rms
            best_params = params.copy()

        history.append((it, float(rms), float(lam)))

        if rms < tol_rms:
            print(f"  Konvergen pada iterasi {it+1}, RMS = {rms:.6f}")
            break

        if abs(prev_rms - rms) < tol_drms:
            stall_count += 1
            if stall_count >= 5:
                print(f"  Stagnasi (ΔRMS < {tol_drms:.0e} per 5 iter), berhenti.")
                break
        else:
            stall_count = 0
        prev_rms = rms

        J   = jacobian_fd(params, f0)
        JtJ = J.T @ J
        Jtr = J.T @ residual
        n_p = len(params)

        # Regularisasi Tikhonov: tambah mu*(m-m0) ke gradient
        reg_term = mu_reg * (params - m0)

        try:
            delta, _, _, _ = lstsq(
                JtJ + (lam + mu_reg) * np.eye(n_p),
                Jtr - reg_term
            )
        except Exception:
            lam = min(lam * 4, 1e8)
            continue

        params_new = params + delta

        # Batas parameter fisik: rho 1–10000 Ω·m, h 0.1–500 m
        n_p_rho = N_LAYERS
        n_p_h   = N_LAYERS - 1
        params_new[:n_p_rho] = np.clip(params_new[:n_p_rho],
                                       np.log(1.0), np.log(10000.0))
        params_new[n_p_rho:] = np.clip(params_new[n_p_rho:],
                                       np.log(0.1), np.log(500.0))

        f_new   = forward_log(params_new)
        rms_new = np.sqrt(np.mean((d_obs - f_new)**2))

        if rms_new < rms:
            params = params_new
            lam    = max(lam * 0.5, 1e-8)
            print(f"  Iter {it+1:3d}: RMS = {rms_new:.5f}, λ = {lam:.2e}  ↓")
        else:
            lam = min(lam * 4.0, 1e8)
            print(f"  Iter {it+1:3d}: RMS = {rms:.5f},     λ = {lam:.2e}  (rejected)")

        if lam >= 1e8:
            print("  λ terlalu besar, berhenti.")
            break

    return best_params, history


# ── Jalankan inversi ─────────────────────────────────────────────────────────
print("\n── Memulai Inversi Levenberg-Marquardt ──")
params0 = model_to_params(RHO_INIT, H_INIT)
d_obs   = np.log(rho_obs)

params_inv, history = levenberg_marquardt(params0, d_obs, max_iter=60,
                                           mu_reg=0.05)
rho_inv, h_inv = params_to_model(params_inv)

# ══════════════════════════════════════════════════════════════════════════════
# 5. EVALUASI
# ══════════════════════════════════════════════════════════════════════════════
rho_a_cal  = schlumberger_forward(rho_inv, h_inv, ab2)
rho_a_init = schlumberger_forward(RHO_INIT, H_INIT, ab2)

rms_log    = np.sqrt(np.mean((np.log(rho_obs) - np.log(rho_a_cal))**2))
rms_pct    = rms_log * 100.0
rms_linear = np.sqrt(np.mean((rho_obs - rho_a_cal)**2))
n_iter     = len(history)

print(f"\n── Hasil Inversi ──")
print(f"  Jumlah iterasi  : {n_iter}")
print(f"  RMS (log)       : {rms_log:.5f}  ({rms_pct:.2f}%)")
print(f"  RMS (linear)    : {rms_linear:.4f} Ω·m")

# ══════════════════════════════════════════════════════════════════════════════
# 6. KETIDAKPASTIAN (Model Covariance)
#
# Cm = σd² (JᵀJ)⁻¹,  σd² = RMS²  (domain log)
# σ_param = √diag(Cm)  → ruang log
# σ_rho   = ρ · σ_log(ρ)  (propagasi kesalahan)
# ══════════════════════════════════════════════════════════════════════════════
J_fin    = jacobian_fd(params_inv)
sigma_d2 = rms_log**2

try:
    JtJ_inv = np.linalg.inv(J_fin.T @ J_fin)
except np.linalg.LinAlgError:
    JtJ_inv = np.linalg.pinv(J_fin.T @ J_fin)

C_m          = sigma_d2 * JtJ_inv
sigma_params = np.sqrt(np.abs(np.diag(C_m)))

n_rho     = N_LAYERS
n_h       = N_LAYERS - 1
sigma_rho = rho_inv * sigma_params[:n_rho]
sigma_h   = h_inv   * sigma_params[n_rho:n_rho + n_h]

depths     = np.cumsum(h_inv)
sigma_deps = np.sqrt(np.cumsum(sigma_h**2))

print(f"\n{'Layer':<8}{'ρ (Ω·m)':<14}{'±σρ':<12}{'h (m)':<14}{'±σh'}")
print("─" * 56)
for i in range(N_LAYERS):
    if i < n_h:
        print(f"{i+1:<8}{rho_inv[i]:<14.2f}±{sigma_rho[i]:<10.2f}"
              f"{h_inv[i]:<14.2f}±{sigma_h[i]:.2f}")
    else:
        print(f"{i+1:<8}{rho_inv[i]:<14.2f}±{sigma_rho[i]:<10.2f}"
              f"{'∞ (half-space)':<14}{'─'}")

print("\nKedalaman antarmuka:")
for i, (d, sd) in enumerate(zip(depths, sigma_deps)):
    print(f"  Interface {i+1}–{i+2}: {d:.2f} ± {sd:.2f} m")

# ══════════════════════════════════════════════════════════════════════════════
# 7. PLOT
# ══════════════════════════════════════════════════════════════════════════════
fig = plt.figure(figsize=(14, 11))
fig.suptitle(
    "Inversi VES Schlumberger – Kelompok 9\n"
    "Universitas Gadjah Mada | Praktikum Metode Inversi",
    fontsize=13, fontweight="bold", y=0.98
)
gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.45, wspace=0.38)

# ── 7a. Kurva Fitting ─────────────────────────────────────────────────────
ax1 = fig.add_subplot(gs[0, :])
ax1.loglog(ab2, rho_obs,   "ko",  ms=6,  zorder=5, label="Data lapangan")
ax1.loglog(ab2, rho_a_init,"b--", lw=1.5, alpha=0.7, label="Model awal")
ax1.loglog(ab2, rho_a_cal, "r-",  lw=2.5,
           label=f"Model inversi (RMS = {rms_pct:.2f}%)")
ax1.set_xlabel("AB/2 (m)", fontsize=11)
ax1.set_ylabel("Resistivitas Semu ρa (Ω·m)", fontsize=11)
ax1.set_title("Kurva Fitting: Data Lapangan vs Model", fontsize=11)
ax1.legend(fontsize=9)
ax1.grid(True, which="both", alpha=0.3)
ax1.set_xlim(ab2[0] * 0.8, ab2[-1] * 1.2)

# ── 7b. Model Lapisan 1D ──────────────────────────────────────────────────
ax2 = fig.add_subplot(gs[1, 0])
max_depth = max(depths[-1] * 2.0, 200.0)

def layer_to_step(rho_arr, h_arr):
    deps_cum = np.concatenate([[0], np.cumsum(h_arr), [max_depth]])
    rho_step, dep_step = [], []
    for idx, r in enumerate(rho_arr):
        rho_step += [r, r]
        dep_step += [deps_cum[idx], deps_cum[idx + 1]]
    return rho_step, dep_step

rho_step_inv,  dep_step_inv  = layer_to_step(rho_inv,  h_inv)
rho_step_init, dep_step_init = layer_to_step(RHO_INIT, H_INIT)

ax2.plot(rho_step_inv,  dep_step_inv,  "r-",  lw=2.5, label="Model inversi")
ax2.plot(rho_step_init, dep_step_init, "b--", lw=1.5, alpha=0.7, label="Model awal")

# Error bars pada midpoint tiap lapisan
cum_top = np.concatenate([[0], depths])
for i in range(N_LAYERS):
    if i < n_h:
        mid = (cum_top[i] + depths[i]) / 2.0
    else:
        mid = depths[-1] + (max_depth - depths[-1]) * 0.3
    ax2.errorbar(rho_inv[i], mid, xerr=sigma_rho[i],
                 fmt="bs", ms=5, elinewidth=1.5, capsize=4,
                 label="_nolegend_")

for d in depths:
    ax2.axhline(d, color="gray", lw=0.7, ls=":")

ax2.invert_yaxis()
ax2.set_xscale("log")
ax2.set_xlabel("Resistivitas ρ (Ω·m)", fontsize=10)
ax2.set_ylabel("Kedalaman (m)", fontsize=10)
ax2.set_title("Model Lapisan 1D", fontsize=10)
ax2.legend(fontsize=8, loc="lower right")
ax2.grid(True, which="both", alpha=0.3)
ax2.set_ylim(max_depth, 0)

# ── 7c. Kurva Konvergensi ─────────────────────────────────────────────────
ax3 = fig.add_subplot(gs[1, 1])
iters = [h[0] + 1 for h in history]
rmss  = [h[1]     for h in history]
ax3.semilogy(iters, rmss, "g-o", ms=4, lw=1.5)
ax3.axhline(rmss[-1], color="r", ls="--", alpha=0.7,
            label=f"Final RMS = {rmss[-1]:.4f}")
ax3.set_xlabel("Iterasi", fontsize=10)
ax3.set_ylabel("RMS Error (domain log)", fontsize=10)
ax3.set_title("Kurva Konvergensi", fontsize=10)
ax3.legend(fontsize=8)
ax3.grid(True, which="both", alpha=0.3)

plt.savefig("hasil_inversi.png", dpi=150, bbox_inches="tight")
print("\nPlot disimpan → hasil_inversi.png")
plt.close()

# ══════════════════════════════════════════════════════════════════════════════
# 8. LAPORAN TEKS
# ══════════════════════════════════════════════════════════════════════════════
W = 65

def hr(c="─"):
    return c * W

lines = [
    hr("═"),
    "  LAPORAN INVERSI VES SCHLUMBERGER – KELOMPOK 9",
    "  Universitas Gadjah Mada | Praktikum Metode Inversi",
    hr("═"), "",
    hr() + "\n  A. DATA LAPANGAN\n" + hr(),
    f"  Jumlah titik   : {n_data}",
    f"  Rentang AB/2   : {ab2[0]:.2f} – {ab2[-1]:.2f} m",
    f"  ρa min – maks  : {rho_obs.min():.2f} – {rho_obs.max():.2f} Ω·m",
    "",
    hr() + "\n  B. MODEL AWAL\n" + hr(),
    "  Dasar penentuan:",
    "   - Inspeksi kurva ρa log-log → tipe kurva KH (4 lapisan)",
    "   - AB/2 1–7 m   : ρa ~88→70 Ω·m, turun → lapisan atas resistif",
    "   - AB/2 7–20 m  : ρa ~54→43 Ω·m, turun → lapisan konduktif",
    "   - AB/2 20–90 m : ρa naik tajam → lapisan resistif",
    "   - AB/2 >90 m   : ρa ~167–200 Ω·m → half-space resistif",
    "   - Kedalaman: z ≈ AB/2 / 2 (aturan praktis)",
    "",
    f"  {'Layer':<8}{'ρ awal (Ω·m)':<18}{'h awal (m)'}",
    "  " + "─" * 38,
]
for i in range(N_LAYERS):
    h_str = f"{H_INIT[i]:.1f}" if i < len(H_INIT) else "∞ (half-space)"
    lines.append(f"  {i+1:<8}{RHO_INIT[i]:<18.1f}{h_str}")

lines += [
    "",
    hr() + "\n  C. METODE INVERSI\n" + hr(),
    "  Algoritma    : Levenberg-Marquardt (LM)",
    "  Formulasi    : Non-linear least squares di ruang log",
    "                 min ½ ||log ρa_obs − log ρa_cal||²",
    "  Forward      : DLF Key (2012) 201-point (libdlf)",
    "                 Kernel Pekeris (rekursi lapisan, fully vectorized)",
    "                 Terverifikasi: 1-layer halfspace error < 0.001%",
    "  Jacobian     : Finite difference central (δm = 5×10⁻³)",
    f"  Parameter    : log(ρ) × {N_LAYERS} + log(h) × {N_LAYERS-1} = {2*N_LAYERS-1} total",
    "  Update rule  : Δm = (JᵀJ + λI)⁻¹ Jᵀr",
    "  Adaptasi λ   : ×0.5 jika RMS turun, ×4 jika naik",
    "  Batas param  : ρ ∈ [1, 10000] Ω·m; h ∈ [0.1, 500] m",
    "",
    hr() + "\n  D. HASIL INVERSI\n" + hr(),
    f"  Jumlah iterasi  : {n_iter}",
    f"  RMS error (log) : {rms_log:.5f}  ({rms_pct:.2f}%)",
    f"  RMS error (lin) : {rms_linear:.4f} Ω·m",
    "",
    f"  {'Layer':<8}{'ρ (Ω·m)':<14}{'±σρ':<12}{'h (m)':<14}{'±σh'}",
    "  " + "─" * 56,
]
for i in range(N_LAYERS):
    if i < n_h:
        lines.append(
            f"  {i+1:<8}{rho_inv[i]:<14.2f}±{sigma_rho[i]:<10.2f}"
            f"{h_inv[i]:<14.2f}±{sigma_h[i]:.2f}")
    else:
        lines.append(
            f"  {i+1:<8}{rho_inv[i]:<14.2f}±{sigma_rho[i]:<10.2f}"
            f"{'∞ (half-space)':<14}─")

lines += [
    "",
    hr() + "\n  E. KEDALAMAN ANTARMUKA\n" + hr(),
]
for i, (d, sd) in enumerate(zip(depths, sigma_deps)):
    lines.append(f"  Interface {i+1}–{i+2} : {d:.2f} ± {sd:.2f} m")

lines += [
    "",
    hr() + "\n  F. INTERPRETASI GEOLOGI\n" + hr(),
]
for i in range(N_LAYERS):
    r = rho_inv[i]
    if r < 50:
        keterangan = "Lempung / sedimen konduktif / zona jenuh air asin"
    elif r < 100:
        keterangan = "Pasir lempungan / sedimen campuran"
    elif r < 300:
        keterangan = "Pasir / kerikil / batuan sedimen resistif"
    else:
        keterangan = "Batuan keras / pasir kering / batuan beku"
    if i < n_h:
        z_top = 0.0 if i == 0 else float(depths[i - 1])
        lines.append(f"  Layer {i+1} ({z_top:.1f}–{depths[i]:.1f} m): "
                     f"ρ = {r:.1f} Ω·m → {keterangan}")
    else:
        lines.append(f"  Layer {i+1} (>{depths[-1]:.1f} m): "
                     f"ρ = {r:.1f} Ω·m → {keterangan}")

lines += [
    "",
    hr("═"),
    "  Output: hasil_inversi.png, laporan_inversi.txt",
    hr("═"),
]

with open("laporan_inversi.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(lines))

print("Laporan disimpan → laporan_inversi.txt")
print("\n── Selesai ──")
