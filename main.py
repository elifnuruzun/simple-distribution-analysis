import numpy as np
from scipy.stats import poisson, expon, norm
import matplotlib.pyplot as plt

# 1. Seed and parameters
np.random.seed(42)
lambda_pois = 5
lambda_exp = 10
mu_norm = 0
sigma_norm = 1
n = 10000

# 2. RV objects
rv_pois = poisson(mu=lambda_pois)
rv_exp  = expon(scale=1/lambda_exp)
rv_norm = norm(loc=mu_norm, scale=sigma_norm)

# 3. Generate samples
X = rv_pois.rvs(size=n)
Y = rv_exp.rvs(size=n)
Z = rv_norm.rvs(size=n)

# 4. Theoretical mean/variance (formulas)
theoretical = {
    "Poisson":     {"mean": lambda_pois,        "variance": lambda_pois},
    "Exponential": {"mean": 1/lambda_exp,       "variance": 1/(lambda_exp**2)},
    "Normal":      {"mean": mu_norm,            "variance": sigma_norm**2},
}
print("Theoretical:", theoretical)

# 5. Empirical mean/variance from samples
empirical = {
    "Poisson":     {"mean": np.mean(X), "variance": np.var(X, ddof=1)},
    "Exponential": {"mean": np.mean(Y), "variance": np.var(Y, ddof=1)},
    "Normal":      {"mean": np.mean(Z), "variance": np.var(Z, ddof=1)},
}
print("Empirical:", empirical)

# 6. Plots with theoretical overlays
plt.figure(figsize=(12, 10))

# Poisson
plt.subplot(3, 1, 1)
plt.hist(X, bins=range(0, max(X)+2), density=True, align='left')
k_vals = np.arange(0, max(X)+1)
plt.plot(k_vals, rv_pois.pmf(k_vals))
plt.title("Poisson(λ = 5) – Histogram + PMF")
plt.xlabel("k")
plt.ylabel("Probability / Density")

# Exponential
plt.subplot(3, 1, 2)
plt.hist(Y, bins=30, density=True)
y_vals = np.linspace(0, Y.max(), 200)
plt.plot(y_vals, rv_exp.pdf(y_vals))
plt.title("Exponential(λ = 10) – Histogram + PDF")
plt.xlabel("y")
plt.ylabel("Probability density")

# Normal
plt.subplot(3, 1, 3)
plt.hist(Z, bins=30, density=True)
z_vals = np.linspace(Z.min(), Z.max(), 200)
plt.plot(z_vals, rv_norm.pdf(z_vals))
plt.title("Normal(0, 1) – Histogram + PDF")
plt.xlabel("z")
plt.ylabel("Probability density")

plt.tight_layout()
plt.show()
