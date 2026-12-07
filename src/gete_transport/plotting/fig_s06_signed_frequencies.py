"""Full signed-frequency distributions of the fitted GeTe bases."""

import matplotlib

from gete_transport.paths import ROOT
from gete_transport.plotting.style import apply_style, output_path, save_figure

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

apply_style()
fig, axes = plt.subplots(1, 3, sharey=True, figsize=(7.1, 2.35), layout="constrained")
frequencies = {}
for t in (550, 585, 650):
    source = ROOT / f"simulations/gpumd/gkma/{t}K/eigenvector.in"
    values = np.fromfile(source, dtype="<f4", count=2058)
    frequencies[t] = np.sign(values) * np.sqrt(np.abs(values)) / (2 * np.pi)
bins = np.arange(-1.8, 5.8, 0.1)
for label, ax, (t, nu), expected in zip("abc", axes, frequencies.items(), (6, 158, 170)):
    assert nu.size == 2058 and np.count_nonzero(nu < 0) == expected
    assert np.histogram(nu, bins)[0].sum() == nu.size
    ax.hist([nu[nu < 0], nu[nu >= 0]], bins=bins, stacked=True, color=["#AD628F", "#637EB5"])
    ax.axvline(0, color="#87446B", ls=":", lw=0.8)
    ax.set(title=f"({label}) {t} K", xlabel="Signed frequency (THz)")
axes[0].set_ylabel("Eigenvectors per 0.1 THz")
save_figure(fig, output_path("fig_s06_signed_frequencies").with_suffix(".png"), dpi=600)
