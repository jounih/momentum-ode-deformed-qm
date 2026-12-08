# Momentum-Space Differential Operators for Hyperbolic-Kinetic Quantum Mechanics: Parity-Factored Wronskians, Zero-Tunneling Eigenfunctions, Toda Spectral Bijections, and Higher-Fold Degeneracies

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24972209.svg)](https://doi.org/10.5281/zenodo.24972209)

Standalone 11-page preprint, 4 vector figures, 152-check non-circular verification suite (`verify_paper.py`), and zero-Mathlib Lean 4.36.0 finite-algebra certificate (`MomentumODEWronskian.lean`, 20 theorems, zero `sorry`, standard core axioms only).

- **Preprint PDF:** [`main.pdf`](main.pdf)
- **Zenodo Archive (v1.0.0):** [10.5281/zenodo.24972209](https://zenodo.org/records/24972209) (Concept DOI: `10.5281/zenodo.24972208`)

## Reproducibility

Run the standalone verification checks:

```bash
python3 -B -W error verify_paper.py
lean -DwarningAsError=true MomentumODEWronskian.lean
```

To rebuild the PDF from LaTeX source:

```bash
pdflatex main && bibtex main && pdflatex main && pdflatex main
```

## License

Code and scripts are released under the [MIT License](LICENSE). The manuscript (`main.tex`, `main.pdf`) and figures are distributed under CC-BY-4.0 (matching the Zenodo record).
