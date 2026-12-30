# The Auslander Conjecture in All Dimensions via Semisimple Projection Dimension Bounds

Qian Peng and Peiwei Wu · December 30, 2026  
Correspondence to [Qian Peng](mailto:qianpeng@student.unimelb.edu.au)

The paper proves that every affine crystallographic group is virtually
polycyclic. The proof uses a strict bound on the dimensions of classifying
spaces for discrete semisimple projections of proper actions. Sections
1.5–1.6 give the allocation and selection argument. Sections 13.5–13.6
prove the dimension theorem and apply it to compact quotients.
For an $L$-normalized algebraic subgroup $B\le B'\le U$ on whose
quotient $U/B'$ the derived Levi group acts trivially, the same
classifying spaces have total dimension at most $\dim(B'/B)-1$.

## Scope of this edition

The [published edition](https://doi.org/10.5281/zenodo.25781130) gave
the factorial bound from dimension 71 and two-sided bounds for the
unrestricted index. The [current source](main.tex) sharpens the projection bound on the fibers of homogeneous quotients,
supplies a real finite lift, determines the sharp normal index in every dimension from 22 on
and finds the unrestricted extremum for all sufficiently large dimensions.
It also spells out the uniform choices in the tracking argument. The
PDF of the published edition predates these additions.

## Quantitative Bieberbach–Auslander bounds

Chapter 15 starts from virtual polycyclicity. Let $\Pi$ act faithfully,
properly discontinuously and cocompactly by affine transformations on
$\mathbb R^n$. Point stabilizers may be nontrivial. For each prime $p$ put
$r_p=\lfloor n/(p-1)\rfloor$ and define Minkowski’s integer by

$$
M(n)=\prod_{p\le n+1,\ p\ \mathrm{prime}}p^{r_p+v_p(r_p!)}.
$$

- The characteristic solvable radical $R$ is polycyclic and $[\Pi:R]$
  divides $M(n)$. The largest possible least **normal** polycyclic index
  is $(n+1)!$ for $n=22,23$ and $n\ge25$. Equality holds exactly when
  $\Pi/R\cong\mathfrak S_{n+1}$. In dimension 24 the maximum is
  $6\cdot348364800^3>25!$, attained using three copies of the $E_8$ lattice.
- For each chosen prime $p$ a polycyclic subgroup has index dividing
  the prime-to-$p$ part of $M(n)$. Taking $p=2$ gives odd index.
  Normality can fail.
- A poly-$\mathbb Z$ subgroup $S\le R$ has index in $\Pi$ dividing $M(n)$.
  A normal poly-$\mathbb Z$ subgroup has index dividing
  $|\mathrm{GL}_n(\mathbb F_3)|$.
- In each dimension $n\ge1$, the indices realizable in **every** such group
  by a torsion-free subgroup are exactly the positive multiples of $M(n)$.
  The same holds for poly-$\mathbb Z$ subgroups without requiring normality.
  In dimension zero only index one occurs. Allowing arbitrary finite action
  kernels removes the dimension-only bounds.

Write $f(n)$ for the largest possible least polycyclic index without
normality. For all sufficiently large $n$ it equals the least index
of a solvable subgroup of $\mathfrak S_{n+1}$. With $s(b)$ the largest
order of a solvable subgroup of $\mathfrak S_b$, this gives

$$
f(n)=\frac{(n+1)!}{s(n+1)},\qquad
\log f(n)=\log((n+1)!)-\frac{n}{3}\log 24+O(\log n).
$$

In this range the extremal quotients by the radical are the symmetric
and alternating groups on $n+1$ letters. Both groups on $n$ letters are
also extremal exactly when $n!/s(n)=(n+1)!/s(n+1)$. Excluding both
quotients on $n+1$ letters gives the sharp bound $n!/s(n)$.

The proof gives a recurrence for $s(b)$ and leaves the least starting
dimension for this equality undetermined. The index bounds extend to
virtually polycyclic groups of Hirsch length $n$ without nontrivial
finite normal subgroups.

The finite group estimates use Collins’s
[Jordan theorem](https://doi.org/10.1515/JGT.2007.032) and
[primitive bounds](https://doi.org/10.1016/j.jalgebra.2005.11.042).
The unrestricted extremum also uses
[Green’s large primitive group theorem](https://doi.org/10.1215/00127094-2019-0074).
The proof of divisibility by $M(n)$ is independent of these estimates.

## Lean 4 companion

The archived Stage-1 Lean 4 companion `Auslander-lean4-stage1-v110.tar.gz`
covers part of the finite algebraic argument in the earlier text. Its 121 theorems across
14 subject modules concern finite permutations and block-boundary descent,
tensor allocation, Clifford and Hessian identities, and selected finite
weight and orbit calculations. **It does not formalize the new quantitative
index results in Chapter 15.** The main Auslander theorem, the strict
dimension theorem, the logarithm lemma, the weight condition, and the
analytic, geometric and topological reductions also remain outside its scope.

For the archive’s manuscript correspondence check, run
`python3 -I -B -W error validate.py --upstream ../upstream` from the
extracted companion directory, with the original
[companion sources](https://doi.org/10.5281/zenodo.25777095) in the sibling
folder. The archive recognizes both the [statement reference](https://doi.org/10.5281/zenodo.25774978)
and that companion revision by their respective digests. Neither digest
identifies the present manuscript.

## Verification

From the directory containing `verify.py`, use Python 3.9 or later with
its standard library and assertions enabled.

```sh
OMP_NUM_THREADS=1 python3 -IB -W error verify.py
```

The script retains the earlier checks of identities, inequalities and
finite models. The additional tests cover the Minkowski exponents, finite
matrix groups, congruence kernels, character orbits, transfer, finite lifts
and lower-bound examples. They compare the least common multiple of the
witness orders with $M(n)$ through dimension 128.
The script exhausts the recurrence (15.16) through degree 70, including
the separate comparison in degree 24. This finite comparison is used
in the proof. Tests of the permutation recurrence (15.19) through degree
128 are illustrative. The geometric theorems and the eventual equality
for $f(n)$ have proofs independent of these computations. Historical test names
and numbers are independent of the paper’s equation numbers.

## Author contributions and disclosure

Qian Peng and Peiwei Wu conceived the research program, shaped the mathematical
framework and proof strategy, reviewed and revised the manuscript and the Lean 4
formalization scope, and take responsibility for the content of the paper. AI
assistants (Antigravity and Codex) contributed to proof exploration, verification
scripting, Lean 4 formalization, and manuscript drafting.

[Citation metadata](CITATION.cff) · [Concept DOI](https://doi.org/10.5281/zenodo.25774565) · [Repository](https://github.com/zxcipo753/auslander-conjecture-all-dimensions) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
