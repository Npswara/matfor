import matplotlib.pyplot as plt
import numpy as np

# 1. Data Studi Kasus (4 titik data)
x_data = np.array([1, 2, 3, 4], dtype=float)
b = np.array([1, 2, 2, 5], dtype=float)

# 2. Membentuk Design Matrix A (kolom x dan kolom konstanta 1 untuk intercept)
A = np.column_stack((x_data, np.ones_like(x_data)))

# 3. Menyelesaikan Persamaan Normal: A^T A x_hat = A^T b
ATA = A.T @ A
ATA_inv = np.linalg.inv(ATA)
x_hat = ATA_inv @ A.T @ b
m_hat, c_hat = x_hat

# 4. Matriks Proyeksi (Hat Matrix) P dan Vektor Prediksi b_hat
P = A @ ATA_inv @ A.T
b_hat = P @ b

# 5. Vektor Galat (Residual) e dan Jumlah Kuadrat Galat (||e||^2 / SSE)
e = b - b_hat
SSE = np.sum(e**2)

# 6. Total Variasi (SST) dan Koefisien Determinasi (R^2)
y_mean = np.mean(b)
SST = np.sum((b - y_mean) ** 2)
R2 = 1 - (SSE / SST)

print(f"Parameter (m, c)   : {x_hat}")
print(f"Prediksi (b_hat)   : {b_hat}")
print(f"Galat (e)          : {e}")
print(f"Kuadrat Galat      : {SSE:.4f}")
print(f"Koefisien R^2      : {R2:.4f}")

# 7. Visualisasi Grafik Proyeksi dan Galat
plt.figure(figsize=(8, 5))
plt.scatter(x_data, b, color="#1f77b4", s=80, zorder=5, label="Data Aktual (b)")

x_line = np.linspace(0.5, 4.5, 100)
y_line = m_hat * x_line + c_hat
plt.plot(
    x_line,
    y_line,
    color="#d62728",
    linewidth=2,
    label=f"Garis Regresi: y = {m_hat:.1f}x {c_hat:+.1f}",
)
plt.scatter(
    x_data,
    b_hat,
    color="#ff7f0e",
    marker="x",
    s=80,
    zorder=6,
    label="Proyeksi (b_hat)",
)

for xi, yi, y_hat_i in zip(x_data, b, b_hat):
  plt.plot(
      [xi, xi], [yi, y_hat_i], color="gray", linestyle="--", linewidth=1.2
  )
  plt.annotate(
      f"e={yi-y_hat_i:.1f}",
      (xi + 0.08, (yi + y_hat_i) / 2),
      fontsize=9,
      color="#333333",
  )

plt.title(
    f"Proyeksi & Regresi Linear Sederhana (R² = {R2:.2f})",
    fontsize=12,
    fontweight="bold",
)
plt.xlabel("Variabel Bebas (x)", fontsize=10)
plt.ylabel("Variabel Terikat (y)", fontsize=10)
plt.grid(True, linestyle=":", alpha=0.6)
plt.legend()
plt.tight_layout()
plt.show()
