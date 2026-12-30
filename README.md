# The Auslander Conjecture in All Dimensions via Semisimple Projection Dimension Bounds

Qian Peng and Peiwei Wu · December 30, 2026 · v1.2.0  
Correspondence to [Qian Peng](mailto:qianpeng@student.unimelb.edu.au)

The paper proves that every affine crystallographic group is virtually
polycyclic. The proof uses a strict bound on the dimensions of classifying
spaces for discrete semisimple projections of proper actions. Sections
1.5–1.6 give the allocation and selection argument. Sections 13.5–13.6
prove the dimension theorem and apply it to compact quotients.

## Quantitative Bieberbach–Auslander bounds

Chapter 15 starts from virtual polycyclicity. Let $\Pi$ act faithfully,
properly discontinuously and cocompactly by affine transformations on
$\mathbb R^n$. Point stabilizers may be nontrivial. For each prime $p$ put
$r_p=\lfloor n/(p-1)\rfloor$ and define Minkowski’s integer by

$$
M(n)=\prod_{p\le n+1,\ p\ \mathrm{prime}}p^{r_p+v_p(r_p!)}.
$$

- The characteristic solvable radical $R$ is polycyclic and $[\Pi:R]$
  divides $M(n)$. In every dimension $n\ge71$ the optimal uniform upper
  bound for the least **normal** polycyclic index is $(n+1)!$.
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

If $f(n)$ denotes the worst minimum polycyclic index without normality,
Chapter 15 gives bounds and leaves its exact value undetermined.

$$
\frac{(n+1)!}{4^n}\le\frac{(n+1)!}{24^{n/3}}\le f(n)
\le M(n)_{2'}\le 64^n n!.
$$

The factorial bound uses [Collins’s published Jordan theorem](https://doi.org/10.1515/JGT.2007.032)
for finite complex linear groups. The proof of divisibility by $M(n)$ is
independent of that theorem. The manuscript and bibliography are in
[`main.tex`](main.tex).

## Lean 4 companion

The archived Stage-1 Lean 4 companion `Auslander-lean4-stage1-v110.tar.gz`
covers the earlier v1.1.0 finite algebraic core. Its 121 theorems across
14 subject modules concern finite permutations and block-boundary descent,
tensor allocation, Clifford and Hessian identities, and selected finite
weight and orbit calculations. **It does not formalize the new quantitative
index results in Chapter 15.** The main Auslander theorem, the strict
dimension theorem, the logarithm lemma, the weight condition, and the
analytic, geometric and topological reductions also remain outside its scope.

For the archive’s manuscript correspondence check, run
`python3 -I -B -W error validate.py --upstream /path/to/v1.1.0` from the
extracted companion directory, pointing to the original
[v1.1.0 sources](https://doi.org/10.5281/zenodo.25777095).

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
witness orders with $M(n)$ through dimension 128. Finite checks do not
establish the general geometric or index theorems. Historical test names
and numbers are independent of the paper’s equation numbers.

## Author contributions and disclosure

Qian Peng and Peiwei Wu conceived the research program, shaped the mathematical
framework and proof strategy, reviewed and revised the manuscript and the Lean 4
formalization scope, and take responsibility for the content of the paper. AI
assistants (Antigravity and Codex) contributed to proof exploration, verification
scripting, Lean 4 formalization, and manuscript drafting.

[Citation metadata](CITATION.cff) · [Concept DOI](https://doi.org/10.5281/zenodo.25774565) · [Repository](https://github.com/zxcipo753/auslander-conjecture-all-dimensions) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
