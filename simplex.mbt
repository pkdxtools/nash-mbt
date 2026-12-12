///|
/// Tableau simplex method for linear programming.
///
/// Solves standard form LPs:
///
/// ```
/// maximize cᵀx
/// subject to Ax ≤ b
///            x ≥ 0
/// ```
///
/// `b` may contain negative entries; Phase 1 with artificial variables finds an
/// initial basic feasible solution. Rows with `b ≥ 0` start from their slack, so an
/// LP with a non-negative `b` (for example the column LP of a matrix game) needs no
/// Phase 1.
///
/// Numerical safeguards (see the constants below):
/// - Rows, columns and the objective are scaled by powers of two. The scaling is
///   exact in binary floating point, so the tolerances act on entries of order one
///   whatever the scale of the input.
/// - A pivot must be large in absolute terms (`PIVOT_ABS_EPS`) and relative to its
///   column (`PIVOT_REL_EPS`). Elements at the level of rounding noise are never
///   pivoted on.
/// - The leaving row is chosen by Harris' two-pass ratio test, which takes the
///   largest pivot among the rows whose ratios lie within the feasibility tolerance.
/// - The entering column has the most negative reduced cost (Dantzig's rule). After
///   `BLAND_AFTER` consecutive degenerate pivots the rule switches to Bland's
///   smallest-index rule until a non-degenerate pivot occurs, which rules out cycling.
/// - The tableau is rebuilt from the original data every `REFACTOR_EVERY` pivots, so
///   rounding errors do not accumulate.
///
/// References:
/// - Chvátal, *Linear Programming* (1983), Ch. 2, 3
/// - Bertsimas & Tsitsiklis, *Introduction to Linear Optimization* §3.3–3.5
/// - Bland (1977) "New finite pivoting rules", DOI:10.1287/moor.2.2.103
/// - Harris (1973) "Pivot selection methods of the Devex LP code", Mathematical Programming 5

///|
pub(all) struct LpProblem {
  c : Array[Double]
  a : Array[Array[Double]]
  b : Array[Double]
} derive(Show, Eq)

///|
pub(all) enum SimplexStatus {
  Optimal(value~ : Double, x~ : Array[Double])
  Infeasible
  Unbounded
} derive(Show, Eq)

///|
/// Maximum pivot iterations per phase before raising `IterationLimit`.
const MAX_ITERS : Int = 5000

///|
/// Absolute pivot floor on the scaled tableau. Smaller entries are rounding noise.
const PIVOT_ABS_EPS : Double = 1.0e-9

///|
/// Relative pivot floor: a pivot must also reach this fraction of the largest
/// magnitude in its column.
const PIVOT_REL_EPS : Double = 1.0e-9

///|
/// Feasibility tolerance of the Harris ratio test. A basic value may dip below zero
/// by this much after a pivot; such values are reset to zero.
const FEAS_EPS : Double = 1.0e-9

///|
/// Optimality tolerance on reduced costs, and the Phase 1 infeasibility threshold.
const OPT_EPS : Double = 1.0e-9

///|
/// A pivot whose step length is at most this is degenerate.
const DEGENERATE_STEP : Double = 1.0e-12

///|
/// Consecutive degenerate pivots after which Bland's rule takes over.
const BLAND_AFTER : Int = 20

///|
/// Pivots between two rebuilds of the tableau from the original data.
const REFACTOR_EVERY : Int = 40

///|
/// A Gauss-Jordan pivot below this magnitude (on the scaled basis) means the basis
/// is numerically singular.
const SINGULAR_EPS : Double = 1.0e-11

///|
/// Tie window, in ratio units, for Bland's leaving rule.
const TIE_EPS : Double = 1.0e-12

///|
/// Dense tableau of the scaled problem. Columns: structural `0..<n`, slacks
/// `n..<n+m`, then one artificial per row with a negative right-hand side
/// (`art_start..<ncol`). Column `ncol` holds the basic solution `B⁻¹ b`.
priv struct Tableau {
  m : Int // number of constraints (rows)
  ncol : Int // number of variable columns; the right-hand side sits at index `ncol`
  art_start : Int // first artificial column; artificials never enter
  a : Array[Array[Double]] // scaled, sign-normalised constraint matrix (m × ncol); never updated
  b : Array[Double] // scaled, non-negative right-hand side
  cost : Array[Double] // objective of the current phase, maximised (length ncol)
  t : Array[Array[Double]] // B⁻¹ [A | b] (m × (ncol + 1))
  z : Array[Double] // reduced costs c_B t − c; z[ncol] is the objective value (length ncol + 1)
  basis : Array[Int] // basis[i] = column basic in row i
  mut since_refactor : Int // pivots performed since the tableau was last rebuilt
}

///|
/// Power of two `s` with `v · s` in `[1/√2, √2]`, for finite `v`. Multiplying by `s`
/// is exact in binary floating point. Values outside `(1e-300, 1e300)` are left alone.
fn pow2_scale(v : Double) -> Double {
  if !(v > 1.0e-300 && v < 1.0e300) {
    return 1.0
  }
  let mut q = v
  let mut s = 1.0
  while q > 1.4142135623730951 {
    q = q * 0.5
    s = s * 0.5
  }
  while q < 0.7071067811865476 {
    q = q * 2.0
    s = s * 2.0
  }
  s
}

///|
/// Rebuild `t` and `z` from the original data for the current basis: `t = B⁻¹ [A | b]`
/// where `B` holds the basic columns, computed by Gauss-Jordan elimination with
/// partial pivoting. Returns false when the basis is numerically singular.
fn Tableau::refactor(self : Tableau) -> Bool {
  let m = self.m
  let w = 2 * m
  let aug : Array[Array[Double]] = []
  for i in 0..<m {
    let row = Array::make(w, 0.0)
    for k in 0..<m {
      row[k] = self.a[i][self.basis[k]]
    }
    row[m + i] = 1.0
    aug.push(row)
  }
  for c in 0..<m {
    let mut piv = c
    for r in (c + 1)..<m {
      if aug[r][c].abs() > aug[piv][c].abs() {
        piv = r
      }
    }
    if aug[piv][c].abs() < SINGULAR_EPS {
      return false
    }
    if piv != c {
      let tmp = aug[c]
      aug[c] = aug[piv]
      aug[piv] = tmp
    }
    let p = aug[c][c]
    for k in 0..<w {
      aug[c][k] = aug[c][k] / p
    }
    for r in 0..<m {
      if r != c {
        let f = aug[r][c]
        if f != 0.0 {
          for k in 0..<w {
            aug[r][k] = aug[r][k] - f * aug[c][k]
          }
        }
      }
    }
  }
  // Row k of B⁻¹ is aug[k][m..<2m] and belongs to the basic column basis[k].
  let width = self.ncol + 1
  for k in 0..<m {
    let trow = self.t[k]
    for j in 0..<width {
      trow[j] = 0.0
    }
    for i in 0..<m {
      let f = aug[k][m + i]
      if f != 0.0 {
        let arow = self.a[i]
        for j in 0..<self.ncol {
          trow[j] = trow[j] + f * arow[j]
        }
        trow[self.ncol] = trow[self.ncol] + f * self.b[i]
      }
    }
  }
  for j in 0..<width {
    let mut acc = 0.0
    for k in 0..<m {
      acc = acc + self.cost[self.basis[k]] * self.t[k][j]
    }
    self.z[j] = if j < self.ncol { acc - self.cost[j] } else { acc }
  }
  self.since_refactor = 0
  true
}

///|
/// Gauss-Jordan pivot on `(r, e)`: column `e` becomes basic in row `r`. Basic values
/// that dip below zero by at most `FEAS_EPS` are reset to zero.
fn Tableau::pivot(self : Tableau, r : Int, e : Int) -> Unit {
  let rc = self.ncol
  let prow = self.t[r]
  let piv = prow[e]
  for c in 0..<(rc + 1) {
    prow[c] = prow[c] / piv
  }
  for i in 0..<self.m {
    if i != r {
      let row = self.t[i]
      let f = row[e]
      if f != 0.0 {
        for c in 0..<(rc + 1) {
          row[c] = row[c] - f * prow[c]
        }
      }
    }
  }
  let fz = self.z[e]
  if fz != 0.0 {
    for c in 0..<(rc + 1) {
      self.z[c] = self.z[c] - fz * prow[c]
    }
  }
  self.basis[r] = e
  self.since_refactor = self.since_refactor + 1
  for i in 0..<self.m {
    let v = self.t[i][rc]
    if v < 0.0 && v >= -FEAS_EPS {
      self.t[i][rc] = 0.0
    }
  }
}

///|
/// Entering column among the structural and slack columns. Dantzig's rule takes the
/// most negative reduced cost; Bland's rule takes the smallest index. Returns -1 at
/// optimality.
fn Tableau::entering(self : Tableau, bland : Bool) -> Int {
  let mut best = -1
  let mut best_z = -OPT_EPS
  for j in 0..<self.art_start {
    if self.z[j] < best_z {
      best = j
      best_z = self.z[j]
      if bland {
        break
      }
    }
  }
  best
}

///|
/// Leaving row for entering column `e`. A row is admissible when its entry exceeds
/// the pivot floor `max(PIVOT_ABS_EPS, PIVOT_REL_EPS · max_i |t_ie|)`. Dantzig mode
/// uses Harris' two-pass test; Bland mode uses the exact minimum ratio, with ties
/// broken by the smallest basis index. Returns -1 when no row is admissible.
fn Tableau::leaving(self : Tableau, e : Int, bland : Bool) -> Int {
  let rc = self.ncol
  let mut colmax = 0.0
  for i in 0..<self.m {
    let v = self.t[i][e].abs()
    if v > colmax {
      colmax = v
    }
  }
  let rel = PIVOT_REL_EPS * colmax
  let pivot_floor = if rel > PIVOT_ABS_EPS { rel } else { PIVOT_ABS_EPS }
  if bland {
    let mut r = -1
    let mut best = 0.0
    for i in 0..<self.m {
      let a = self.t[i][e]
      if a > pivot_floor {
        let rhs = self.t[i][rc]
        let ratio = (if rhs > 0.0 { rhs } else { 0.0 }) / a
        if r == -1 || ratio < best - TIE_EPS {
          r = i
          best = ratio
        } else if ratio <= best + TIE_EPS && self.basis[i] < self.basis[r] {
          r = i
        }
      }
    }
    return r
  }
  // Harris pass 1: the smallest step that keeps every basic value above -FEAS_EPS.
  let mut bound = 0.0
  let mut r1 = -1
  for i in 0..<self.m {
    let a = self.t[i][e]
    if a > pivot_floor {
      let step = (self.t[i][rc] + FEAS_EPS) / a
      if r1 == -1 || step < bound {
        bound = step
        r1 = i
      }
    }
  }
  if r1 == -1 {
    return -1
  }
  // Harris pass 2: among the rows whose ratio fits under `bound`, the largest pivot
  // (ties go to the smallest basis index). `r1` is the starting candidate.
  let mut r = r1
  let mut best_a = self.t[r1][e]
  for i in 0..<self.m {
    let a = self.t[i][e]
    if a > pivot_floor {
      let rhs = self.t[i][rc]
      let ratio = (if rhs > 0.0 { rhs } else { 0.0 }) / a
      if ratio <= bound && (a > best_a || (a == best_a && self.basis[i] < self.basis[r])) {
        r = i
        best_a = a
      }
    }
  }
  r
}

///|
/// Pivot until optimality (returns true), unboundedness (returns false), or the
/// iteration cap (raises `IterationLimit`).
fn Tableau::run(self : Tableau) -> Bool raise SimplexError {
  let mut bland = false
  let mut degenerate = 0
  for _iter in 0..<MAX_ITERS {
    if self.since_refactor >= REFACTOR_EVERY {
      if !self.refactor() {
        raise IterationLimit
      }
    }
    let e = self.entering(bland)
    if e == -1 {
      return true
    }
    let r = self.leaving(e, bland)
    if r == -1 {
      return false
    }
    let rhs = self.t[r][self.ncol]
    let step = if rhs > 0.0 { rhs / self.t[r][e] } else { 0.0 }
    if step <= DEGENERATE_STEP {
      degenerate = degenerate + 1
    } else {
      degenerate = 0
    }
    bland = degenerate >= BLAND_AFTER
    self.pivot(r, e)
  }
  raise IterationLimit
}

///|
pub suberror SimplexError {
  IterationLimit
  InvalidInput(String)
} derive(Show)

///|
/// Solve a standard-form LP by a two-phase tableau simplex (see the module notes).
pub fn solve_lp(problem : LpProblem) -> SimplexStatus raise SimplexError {
  let m = problem.a.length()
  if m == 0 {
    raise InvalidInput("no constraints")
  }
  let n = problem.c.length()
  if n == 0 {
    raise InvalidInput("empty objective")
  }
  if problem.b.length() != m {
    raise InvalidInput("b dimension mismatch")
  }
  for r in 0..<m {
    if problem.a[r].length() != n {
      raise InvalidInput("A row dimension mismatch")
    }
  }

  // Scale the rows, then the columns, then the objective. Every factor is a power of two.
  let row_scale = Array::make(m, 1.0)
  for r in 0..<m {
    let mut mx = 0.0
    for c in 0..<n {
      let v = problem.a[r][c].abs()
      if v > mx {
        mx = v
      }
    }
    if mx > 0.0 {
      row_scale[r] = pow2_scale(mx)
    }
  }
  let col_scale = Array::make(n, 1.0)
  for c in 0..<n {
    let mut mx = 0.0
    for r in 0..<m {
      let v = (row_scale[r] * problem.a[r][c]).abs()
      if v > mx {
        mx = v
      }
    }
    if mx > 0.0 {
      col_scale[c] = pow2_scale(mx)
    }
  }
  let mut obj_max = 0.0
  for c in 0..<n {
    let v = (problem.c[c] * col_scale[c]).abs()
    if v > obj_max {
      obj_max = v
    }
  }
  let obj_scale = if obj_max > 0.0 { pow2_scale(obj_max) } else { 1.0 }

  // A row with a negative right-hand side is negated. Its slack then has coefficient
  // -1, and an artificial variable (+1) starts in the basis instead.
  let flipped = Array::make(m, false)
  let mut n_art = 0
  for r in 0..<m {
    if problem.b[r] < 0.0 {
      flipped[r] = true
      n_art = n_art + 1
    }
  }
  let art_start = n + m
  let ncol = art_start + n_art
  let a : Array[Array[Double]] = []
  let b : Array[Double] = []
  let basis : Array[Int] = []
  let mut next_art = art_start
  for r in 0..<m {
    let sign = if flipped[r] { -1.0 } else { 1.0 }
    let row = Array::make(ncol, 0.0)
    for c in 0..<n {
      row[c] = sign * (row_scale[r] * problem.a[r][c] * col_scale[c])
    }
    row[n + r] = sign
    if flipped[r] {
      row[next_art] = 1.0
      basis.push(next_art)
      next_art = next_art + 1
    } else {
      basis.push(n + r)
    }
    b.push(sign * (row_scale[r] * problem.b[r]))
    a.push(row)
  }
  let t : Array[Array[Double]] = []
  for _r in 0..<m {
    t.push(Array::make(ncol + 1, 0.0))
  }
  let tab = Tableau::{
    m,
    ncol,
    art_start,
    a,
    b,
    cost: Array::make(ncol, 0.0),
    t,
    z: Array::make(ncol + 1, 0.0),
    basis,
    since_refactor: 0,
  }

  // Phase 1 (only when some right-hand side is negative): maximise -Σ artificials.
  if n_art > 0 {
    for j in art_start..<ncol {
      tab.cost[j] = -1.0
    }
    if !tab.refactor() {
      raise IterationLimit
    }
    // The objective is bounded above by zero, so `false` (no admissible row) only
    // means the search stalled on noise; the residual check below decides.
    ignore(tab.run())
    if !tab.refactor() {
      raise IterationLimit
    }
    let mut infeasibility = 0.0
    for r in 0..<m {
      if tab.basis[r] >= art_start && tab.t[r][ncol] > 0.0 {
        infeasibility = infeasibility + tab.t[r][ncol]
      }
    }
    if infeasibility > OPT_EPS {
      return Infeasible
    }
    // Drive the basic artificials (at zero) out of the basis where a usable pivot
    // exists. A row without one is redundant, and its artificial stays at zero.
    for r in 0..<m {
      if tab.basis[r] >= art_start {
        let mut best_j = -1
        let mut best_v = PIVOT_ABS_EPS
        for j in 0..<art_start {
          let v = tab.t[r][j].abs()
          if v > best_v {
            best_v = v
            best_j = j
          }
        }
        if best_j >= 0 {
          tab.pivot(r, best_j)
        }
      }
    }
  }

  // Phase 2: maximise the scaled objective. Artificial columns stay out of play.
  for j in 0..<ncol {
    tab.cost[j] = 0.0
  }
  for j in 0..<n {
    tab.cost[j] = obj_scale * (problem.c[j] * col_scale[j])
  }
  if !tab.refactor() {
    raise IterationLimit
  }
  if !tab.run() {
    return Unbounded
  }
  if !tab.refactor() {
    raise IterationLimit
  }
  let x = Array::make(n, 0.0)
  for r in 0..<m {
    let j = tab.basis[r]
    if j < n {
      x[j] = tab.t[r][ncol] * col_scale[j]
    }
  }
  let mut value = 0.0
  for j in 0..<n {
    value = value + problem.c[j] * x[j]
  }
  Optimal(value~, x~)
}

///|
fn[T] ignore(_v : T) -> Unit {
  ()
}
