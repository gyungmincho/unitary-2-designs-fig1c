"""
Exact relative unitary 2-design error on a 4 x 4 torus.

The multiplicative error calculation follows
Belkin, Allen, and Clark, arXiv:2510.23726v2,
Eq. (59) and Appendix A.9.

No Monte Carlo sampling is used.
"""

import csv
from fractions import Fraction
from pathlib import Path
from time import perf_counter

start = perf_counter()

import numpy as np

# ============================================================
# 1. Simulation parameters
# ============================================================
root = Path(__file__).resolve().parent
depth = range(1, 21)

# ============================================================
# 2. Four perfect matchings
#
# M[0] = H0
# M[1] = H1
# M[2] = V0
# M[3] = V1
#
# Periodic boundary conditions
# ============================================================
M = [
    [
        (4*r + c, 4*r + (c+1) % 4)
        for r in range(4)
        for c in (b, b+2)
    ]
    for b in (0, 1)
]

M += [
    [
        (4*r + c, 4*((r+1) % 4) + c)
        for c in range(4)
        for r in (b, b+2)
    ]
    for b in (0, 1)
]


# ============================================================
# 3. Exact integer matrix multiplication
# ============================================================
def product(A, B):

    out = np.empty(
        (len(A), B.shape[1]),
        dtype=object
    )

    for i, row in enumerate(A):

        j = np.flatnonzero(row)

        out[i] = row[j] @ B[j]

    return out


# ============================================================
# 4. Compute the design error in each global swap sector
#
# parity = 0   global symmetric sector
# parity = 1   global antisymmetric sector
# ============================================================
def extrema(parity):

    # --------------------------------------------------------
    # Local swap configurations
    #
    # 0 = symmetric
    # 1 = antisymmetric
    # --------------------------------------------------------

    x = np.array([
        t for t in range(2**16)
        if t.bit_count() % 2 == parity
    ])

    # Dimension of each local swap eigenspace

    w = np.array([
        3**(16 - int(t).bit_count())
        for t in x
    ])

    # Dimension of the global swap sector

    sector = int(w.sum())

    # --------------------------------------------------------
    # Group configurations according to the eight
    # pairwise swap parities
    # --------------------------------------------------------

    labels = [
        t for t in range(256)
        if t.bit_count() % 2 == parity
    ]

    k = len(labels)

    # k = 128

    lookup = np.full(256, -1)

    lookup[labels] = np.arange(k)

    c = np.array([
        lookup[
            sum(
                (((x >> i) ^ (x >> j)) & 1) << u
                for u, (i, j) in enumerate(m)
            )
        ]
        for m in M
    ])

    assert c.min() >= 0

    # --------------------------------------------------------
    # Symmetric pair dimension     = 10
    # Antisymmetric pair dimension = 6
    # --------------------------------------------------------

    dim = [
        10**(8 - t.bit_count()) * 6**t.bit_count()
        for t in labels
    ]

    block = [
        slice(i*k, (i+1)*k)
        for i in range(4)
    ]

    # --------------------------------------------------------
    # Overlap matrix between different matching sectors
    # --------------------------------------------------------

    W = np.zeros(
        (4*k, 4*k),
        dtype=np.int64
    )

    for a in range(4):

        for b in range(4):

            np.add.at(
                W[block[a], block[b]],
                (c[a], c[b]),
                w
            )

        assert np.array_equal(
            W[block[a], block[a]],
            np.diag(dim)
        )

    # --------------------------------------------------------
    # Clear denominators
    #
    # Arbitrary-precision integer arithmetic
    # --------------------------------------------------------

    L = 30**8

    factors = np.array(
        [L // v for v in dim],
        dtype=object
    )

    step = (
        np.tile(factors, 4)[:, None]
        * W.astype(object)
    )

    # --------------------------------------------------------
    # Initial matrices
    #
    # Fixed cycle          128 x 128
    # Independent sampling 512 x 512
    # --------------------------------------------------------

    fixed = np.diag(factors)

    iid = np.diag(
        np.tile(factors, 4)
    )

    loc = c + k*np.arange(4)[:, None]

    result = []

    # --------------------------------------------------------
    # Depth evolution
    # --------------------------------------------------------

    for d in depth:

        if d > 1:

            # Fixed cycle
            # H0 -> H1 -> V0 -> V1 -> ...

            a = (d-1) % 4
            b = (d-2) % 4

            fixed = product(
                step[block[a], block[b]],
                fixed
            )

            # Independent uniform sampling

            iid = product(step, iid)

        # Exact denominators

        df = L**d
        di = (4*L)**d

        # ----------------------------------------------------
        # Fixed cycle
        #
        # Maximize over all input/output sector labels
        # ----------------------------------------------------

        ef = max(
            abs(int(v)*sector - df)
            for v in (fixed.min(), fixed.max())
        )

        # ----------------------------------------------------
        # Independent sampling
        #
        # The averaged moment operator is PSD.
        # The maximum occurs on the diagonal.
        # ----------------------------------------------------

        diag = sum(
            iid[loc[a], loc[b]]
            for a in range(4)
            for b in range(4)
        )

        ei = int(diag.max())*sector - di

        # Store exact rational numbers

        result.append((
            Fraction(ef, df),
            Fraction(ei, di)
        ))

    return result


# ============================================================
# 5. Combine the two global swap sectors
# ============================================================
even = extrema(0)
odd = extrema(1)

fixed, iid = [
    [
        max(e[j], o[j])
        for e, o in zip(even, odd)
    ]
    for j in (0, 1)
]

# Analytical verification at depth one
assert fixed[0] == iid[0] == Fraction(8382175, 6561)

# ============================================================
# 6. Save exact numerical data
# ============================================================
with (root / "fig1c_exact.csv").open(
    "w", newline=""
) as f:

    writer = csv.writer(f)

    writer.writerow([
        "depth",
        "CP_fixed_fraction",
        "CP_iid_fraction"
    ])

    writer.writerows(
        zip(depth, fixed, iid)
    )

print(f"Calculation: {perf_counter()-start:.2f} s")

# ============================================================
# 7. Plot Figure 1(c)
# ============================================================
plot_start = perf_counter()

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt

from matplotlib.ticker import NullLocator

mpl.rcParams.update({
    "font.family": "STIXGeneral",
    "mathtext.fontset": "stix",
    "font.size": 11.5,
    "axes.linewidth": 0.8,
    "svg.hashsalt": "torus-design-depth-20"
})

fig, ax = plt.subplots(
    figsize=(6.15, 3.96),
    layout="constrained"
)

# Independent sampling
ax.plot(
    depth,
    list(map(float, iid)),
    "o-",
    color="#DB5429",
    ms=5.2,
    lw=1.65,
    label="Independent choices",
    gid="CP_iid"
)

# Fixed cycle
ax.plot(
    depth,
    list(map(float, fixed)),
    "s-",
    color="#086E8E",
    ms=3.9,
    lw=1.65,
    label="Fixed cycle",
    gid="CP_fixed"
)

# Axes
ax.set_yscale("log")

ax.set_xlim(0, 20.55)
ax.set_ylim(2.35e-7, 4.6e3)

ax.set_xticks([0, 4, 8, 12, 16, 20])

powers = [-6, -3, 0, 3]

ax.set_yticks(
    [10.**k for k in powers],
    [rf"$10^{{{k}}}$" for k in powers]
)

ax.yaxis.set_minor_locator(NullLocator())
ax.xaxis.set_minor_locator(NullLocator())

# Labels
ax.set_xlabel(
    "Depth (layers)",
    fontsize=12
)

ax.set_ylabel(
    r"Relative design error $\varepsilon_{\mathrm{des}}$",
    fontsize=12
)

ax.tick_params(
    axis="both",
    pad=4,
    length=3.6
)

# Grid
ax.set_axisbelow(True)

ax.grid(
    axis="y",
    lw=0.55,
    color="#CFD9E3"
)

# Legend
ax.legend(
    loc="upper right",
    frameon=True,
    facecolor="white",
    edgecolor="none",
    framealpha=1,
    fancybox=False,
    handlelength=2.15,
    handletextpad=0.65,
    borderaxespad=0.6,
    fontsize=10.8
)

# Titles
ax.set_title(
    r"$4\times4$ torus",
    loc="left",
    weight="bold",
    fontsize=12.5
)

ax.set_title(
    "Unitary 2-design, relative CP order",
    loc="right",
    fontsize=11
)

# ============================================================
# 8. Export figures
# ============================================================
for kind, suffix in [
    ("path", ""),
    ("none", "_text")
]:

    with mpl.rc_context({"svg.fonttype": kind}):

        fig.savefig(
            root / f"fig1c{suffix}.svg",
            metadata={
                "Date": None,
                "Title":
                "Relative unitary 2-design error on a 4 × 4 torus"
            }
        )

fig.savefig(
    root / "fig1c.png",
    dpi=225
)

plt.close(fig)

print(f"Plot: {perf_counter()-plot_start:.2f} s")