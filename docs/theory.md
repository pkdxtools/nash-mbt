# LP formulation and solver internals

The Nash solver rests on the **minimax theorem** (von Neumann 1928) and the
**zero-sum LP equivalence** (Dantzig 1951). Implementation uses a **tableau
simplex** with Harris' ratio test and Bland's rule under degeneracy (Harris
1973, Bland 1977), with periodic re-inversion of the basis.

## Zero-sum two-player game and LP

Let `A ∈ ℝ^{m×n}` be the row player's payoff matrix. By the minimax theorem
the mixed-strategy Nash equilibrium is the solution of the LP pair below.

### Primal LP (row player)

```
max v
s.t. Σᵢ p_i · A[i, j] ≥ v   (∀j)
     Σᵢ p_i = 1,  p_i ≥ 0
```

### Dual LP (column player)

```
min u
s.t. Σⱼ q_j · A[i, j] ≤ u   (∀i)
     Σⱼ q_j = 1,  q_j ≥ 0
```

LP duality gives `max v = min u = v*` (the game value).

## Normalise-and-invert

Applying the simplex directly to raw payoffs makes its tolerances depend on the
scale of the game: at payoffs of order 1e-10, every game looks like a pure
saddle to absolute tolerances. Instead:

1. Map the payoffs affinely onto `[1, 2]` by their own range. With
   `span = max(A) − min(A)`, form `S = (A − min(A)) / span + 1`. Now `S > 0`,
   and its entries are of order one at any scale. The inverse map is
   `A = (S − 1) · span + min(A)`.
2. Solve the column LP:
   ```
   max Σⱼ xⱼ
   s.t. S x ≤ 1,  x ≥ 0
   ```
   Recover `qⱼ = xⱼ / Σⱼ xⱼ`.
3. Solve the row LP for the row strategy `p`:
   ```
   min Σᵢ yᵢ
   s.t. Sᵀ y ≥ 1,  y ≥ 0
   ```
   `pᵢ = yᵢ / Σy`. The value is `v = (1/Σy − 1) · span + min(A)`. In exact
   arithmetic `Σy` and `Σx` give the same value.

**Implementation**: `solver.mbt::solve_zero_sum`. Both LPs are solved
internally; the value is taken from the row LP.

### Pure-saddle fast path

Before invoking the LP we check `max_i min_j A[i,j] == min_j max_i A[i,j]`
(within `SADDLE_TOL = 1e-10`, multiplied by the payoff range when that range is
below 1, so that rescaling a game does not change the branch taken). If equal, the
game has a pure equilibrium;
returning it directly avoids simplex pivots on highly degenerate inputs that
can drift into negative-component strategies.

## Simplex core (`simplex.mbt`)

Standard form `max cᵀx s.t. Ax ≤ b, x ≥ 0`, solved on a dense tableau:

- **Two phases, only when needed**: rows with `b ≥ 0` start from their slack.
  Phase 1 (artificial variables `z`, minimising `Σz`) runs only if some `b` is
  negative. Phase 2 optimises the original objective.
- **Power-of-two scaling**: rows, columns and the objective are scaled by powers
  of two, which is exact in binary floating point. The tolerances below therefore
  act on entries of order one at any input scale.
- **Pivot floors**: a pivot must exceed `PIVOT_ABS_EPS = 1e-9` and
  `PIVOT_REL_EPS = 1e-9` times the largest entry of its column. Elements at the
  level of rounding noise are never pivoted on.
- **Harris ratio test** (Harris 1973): pass 1 bounds the step with the
  feasibility tolerance `FEAS_EPS = 1e-9`; pass 2 takes the largest admissible
  pivot among the rows within that bound. Basic values that dip below zero by at
  most `FEAS_EPS` are reset to zero.
- **Entering rule**: Dantzig's most negative reduced cost. After
  `BLAND_AFTER = 20` consecutive degenerate pivots the rule switches to Bland's
  smallest-index rule (and the leaving row to the smallest basis index among
  ties) until a non-degenerate pivot occurs (Bland 1977). This rules out cycling.
- **Re-inversion**: every `REFACTOR_EVERY = 40` pivots the tableau is rebuilt
  from the original data by Gauss-Jordan elimination on the basis, and once more
  before the solution is read off, so rounding errors do not accumulate.
- **Iteration cap**: `MAX_ITERS = 5000` pivots per phase. Exceeding it raises
  `IterationLimit`.

### Degenerate cases

- **Infeasible**: the Phase-1 residual (sum of the basic artificials) exceeds
  `OPT_EPS`.
- **Unbounded**: no row has an entry in the entering column above the pivot floor.

Both are surfaced through `SimplexStatus::{Infeasible, Unbounded}`.

## Iterative learners (`fictitious.mbt`)

For large matrices where the exact LP is unnecessary.

### Fictitious play (Brown 1951 / Robinson 1951)

Each round, both players best-respond to the opponent's empirical frequency.
For zero-sum games Robinson (*Ann. Math.* 54) proves that the best-response
payoffs against the empirical (time-averaged) strategies converge to the game
value, so their exploitability tends to 0.

- **Profile**: simple, low memory, but slow, with no fast rate guaranteed.
  Karlin (1959) conjectured `O(1/√T)`; Daskalakis & Pan (FOCS 2014) disproved
  this for adversarial tie-breaking (as slow as `Ω(T^(-1/n))` on the `n×n`
  identity game), and a 2025 preprint (Wang) reports `Ω(T^(-1/3))` on a 10×10
  game whose only ties are in the first round.
- **Use case**: debugging, independent cross-check of the simplex path,
  fallback for ill-conditioned inputs.

### Multiplicative weights update (Freund & Schapire 1999)

Weights updated multiplicatively by exponentiated payoffs. Regret is
`O(√(T log n))`; payoff is rescaled internally to `[0, 1]`.

- **Recommended η**: `√(log(max(m, n)) / T)` (theory-optimal).
- **Early stopping**: possible once exploitability falls below a threshold,
  but not yet implemented.

## Numerical tolerances

| Site                                    | Threshold            | Reason                                                |
| --------------------------------------- | -------------------- | ----------------------------------------------------- |
| `solve_zero_sum` saddle detection       | 1e-10 × min(1, span) | Avoids LP on near-pure games; scale-free below span 1 |
| `MixedStrategy::new` sum check          | 1e-9                 | Probability simplex tolerance                         |
| `sanitize_strategy` negative tol        | 1e-9                 | Clamp simplex floating-point noise                    |
| `simplex` PIVOT_ABS_EPS / PIVOT_REL_EPS | 1e-9 / 1e-9          | Pivot floor: absolute, and relative to the column     |
| `simplex` FEAS_EPS                      | 1e-9                 | Harris ratio test: basic values may dip below zero    |
| `simplex` OPT_EPS                       | 1e-9                 | Reduced-cost optimality; Phase-1 infeasibility        |
| Exploitability ≈ 0 (caller-side)        | 1e-6                 | Convention for "this is Nash" verdict                 |

The simplex tolerances apply to the power-of-two scaled problem, so they are
relative to entries of order one.

## References

- Harris (1973) "Pivot selection methods of the Devex LP code",
  *Mathematical Programming* 5
- Bland (1977) "New finite pivoting rules", DOI:10.1287/moor.2.2.103
- Bertsimas & Tsitsiklis, *Introduction to Linear Optimization* §3.3–3.5
- Chvátal, *Linear Programming*, Ch. 2, 3
- Dantzig (1951), Cowles Monograph 13, Ch. XX
- Robinson (1951), *Annals of Mathematics* 54
- Karlin (1959), *Mathematical Methods and Theory in Games, Programming, and
  Economics*
- Daskalakis & Pan (2014) "A Counter-Example to Karlin's Strong Conjecture
  for Fictitious Play", FOCS 2014, arXiv:1412.4840
- Wang (2025) "Tie-breaking Agnostic Lower Bound for Fictitious Play",
  arXiv:2507.09902
- Freund & Schapire (1999), *Games Econ. Behav.* 29,
  DOI:10.1006/game.1999.0738
- Lanctot et al. (2017) "A Unified Game-Theoretic Approach to Multiagent RL",
  arXiv:1711.00832
- Ferguson, *Game Theory* Part II §4
