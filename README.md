# unitary-2-designs-fig1c
Code and figures for the 4 x 4 torus relative unitary 2-design calculation.


The script computes the relative unitary 2-design error on a 4 x 4 torus for independent choices and a fixed cycle at depths 1-20. The multiplicative error calculation follows Belkin, Allen, and Clark, arXiv:2510.23726v2, Eq. (59) and Appendix A.9. No Monte Carlo sampling is used.

Files: fig1c_torus_design.py is the calculation and plotting script; fig1c.png, fig1c.svg, and fig1c_text.svg are the figure outputs.

## Reproduce

Tested with Python 3.14.11, NumPy 2.5.5, and Matplotlib 3.11.2. Install NumPy and Matplotlib in a Python environment, then run:

`python fig1c_torus_design.py`

The script writes the three figure files and fig1c_exact.csv next to itself, overwriting files with those names. The CSV is not included in this repository.
