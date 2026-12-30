# The Auslander Conjecture in All Dimensions via Semisimple Projection Dimension Bounds

Qian Peng and Peiwei Wu · December 30, 2026 · v1.1.0  
Correspondence to [Qian Peng](mailto:qianpeng@student.unimelb.edu.au)

The paper proves a strict classifying-space dimension bound for discrete
semisimple projections of proper actions. Applied to the reduced compact
quotient, the bound implies virtual polycyclicity of every affine
crystallographic group.

## Manuscript

`main.tex` contains the paper and bibliography. The introduction previews
the dimension bounds. Sections 1.5–1.6 give the allocation and selection
step. Sections 13.5–13.6 prove the dimension theorem and deduce Auslander.

This source release replaces the comparison, complex orthogonal and moving
junction estimates and unifies the weight relation argument. On a TeX
build host, run `SOURCE_DATE_EPOCH=0 tectonic --only-cached -Z deterministic-mode main.tex`
to produce the PDF. Check `shasum -a 256 -c SHA256SUMS.txt` against the
five public distribution files (`CITATION.cff`, `README.md`, `main.pdf`,
`main.tex`, `verify.py`); `.zenodo.json` holds Zenodo deposit metadata only.

## Lean 4 companion

The Stage-1 companion archive `Auslander-lean4-stage1-v110.tar.gz` contains
121 Lean 4 theorems across 14 subject modules covering finite permutations
and block-boundary descent, tensor allocation, Clifford and Hessian identities,
and selected finite weight and orbit calculations. The main Auslander conjecture,
the strict classifying-space dimension theorem, the logarithm lemma, the
weight condition, and the analytic, differential-geometric and topological
reductions in Chapters 1–3, 6–11 and 13–14 remain outside this formalization.

Extract `Auslander-lean4-stage1-v110.tar.gz` beside this directory (or into
a subdirectory and pass `--upstream ..`) and run `python3 -I -B -W error validate.py --upstream .`
to check the archive manifest, proof export, and manuscript correspondence.

## Verification

Run `python3 -IB -W error verify.py` with Python 3.9 or later. The script uses
only the standard library. It checks algebraic identities, inequalities
and finite models. The geometric proof requires independent mathematical
review. Historical test numbers and note labels are independent of the
paper's equation numbers.

## Author contributions and disclosure

Qian Peng and Peiwei Wu conceived the research program, shaped the mathematical
framework and proof strategy, reviewed and revised the manuscript and the Lean 4
formalization scope, and take responsibility for the content of the paper. AI
assistants (Antigravity and Codex) contributed to proof exploration, verification
scripting, Lean 4 formalization, and manuscript drafting.

[Citation metadata](CITATION.cff) · [Concept DOI](https://doi.org/10.5281/zenodo.25774565) · [Repository](https://github.com/zxcipo753/auslander-conjecture-all-dimensions) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
