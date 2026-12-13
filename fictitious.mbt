///|
/// Iterative learning solvers for two-player zero-sum games.
///
/// - `fictitious_play`: Brown (1951) / Robinson (1951). Each player best-responds
///   to the opponent's empirical frequency; the empirical frequencies converge
///   to Nash in zero-sum games.
/// - `mwu`: Multiplicative Weights Update (Freund & Schapire 1999). Regret is
///   bounded by O(sqrt(T log n)); time-averaged strategies converge to Nash.
///
/// References:
/// - Robinson (1951) "An iterative method of solving a game", Annals of Math 54.
/// - Freund & Schapire (1999), *Games Econ. Behav.* 29, DOI:10.1006/game.1999.0738.

///|
fn argmax_row_response(matrix : FiniteMatrix, q : Array[Double]) -> Int {
  let (idx, _) = best_response(matrix, Row, fn(j) { q[j] })
  idx
}

///|
fn argmin_col_response(matrix : FiniteMatrix, p : Array[Double]) -> Int {
  let (idx, _) = best_response(matrix, Col, fn(i) { p[i] })
  idx
}

///|
fn normalize(counts : Array[Int]) -> Array[Double] {
  let mut total = 0
  for v in counts {
    total += v
  }
  let denom = total.to_double()
  let out = Array::make(counts.length(), 0.0)
  if denom > 0.0 {
    for i in 0..<counts.length() {
      out[i] = counts[i].to_double() / denom
    }
  }
  out
}

///|
/// Fictitious play for a zero-sum matrix game.
///
/// Returns time-averaged row and column mixed strategies after `iterations`
/// rounds. The first round uses deterministic index-0 actions for tie-breaking.
///
/// With `iterations <= 1` only that first round is counted, so both strategies
/// are pure on index 0. The uniform fallback for a strategy rejected by
/// `MixedStrategy::new` is not reached in practice: normalized positive action
/// counts always pass validation.
pub fn fictitious_play(
  matrix : FiniteMatrix,
  iterations : Int,
) -> (MixedStrategy, MixedStrategy) {
  let rows = matrix.rows()
  let cols = matrix.cols()
  let p_count = Array::make(rows, 0)
  let q_count = Array::make(cols, 0)
  // Seed round 1 with action 0 for both.
  p_count[0] = 1
  q_count[0] = 1
  for _t in 1..<iterations {
    let q_emp = normalize(q_count)
    let p_emp = normalize(p_count)
    let best_row = argmax_row_response(matrix, q_emp)
    let best_col = argmin_col_response(matrix, p_emp)
    p_count[best_row] = p_count[best_row] + 1
    q_count[best_col] = q_count[best_col] + 1
  }
  let p = match MixedStrategy::new(normalize(p_count)) {
    Ok(s) => s
    Err(_) => MixedStrategy::uniform(rows)
  }
  let q = match MixedStrategy::new(normalize(q_count)) {
    Ok(s) => s
    Err(_) => MixedStrategy::uniform(cols)
  }
  (p, q)
}

///|
fn shift_max_to_zero(log_weights : Array[Double]) -> Unit {
  let mut top = log_weights[0]
  for v in log_weights {
    if v > top {
      top = v
    }
  }
  for i in 0..<log_weights.length() {
    log_weights[i] = log_weights[i] - top
  }
}

///|
fn softmax(log_weights : Array[Double]) -> Array[Double] {
  let out = log_weights.map(fn(v) { @math.exp(v) })
  let mut total = 0.0
  for v in out {
    total += v
  }
  for i in 0..<out.length() {
    out[i] = out[i] / total
  }
  out
}

///|
fn time_average(sums : Array[Double]) -> MixedStrategy {
  let mut total = 0.0
  for v in sums {
    total += v
  }
  match MixedStrategy::new(sums.map(fn(v) { v / total })) {
    Ok(s) => s
    Err(_) => MixedStrategy::uniform(sums.length())
  }
}

///|
/// Multiplicative Weights Update solver for a zero-sum matrix game.
///
/// `eta` is the learning rate; `sqrt(log(max(rows,cols)) / iterations)` is a
/// standard choice. Returns time-averaged strategies.
///
/// Weights are kept in log space and shifted so the largest is 0 every round,
/// so they cannot overflow or underflow to all zeros however many rounds run.
/// Returns uniform strategies when `iterations <= 0` (no round is played) or
/// `eta` is NaN or infinite.
pub fn mwu(
  matrix : FiniteMatrix,
  iterations : Int,
  eta : Double,
) -> (MixedStrategy, MixedStrategy) {
  let rows = matrix.rows()
  let cols = matrix.cols()
  if iterations <= 0 || eta.is_nan() || eta.is_inf() {
    return (MixedStrategy::uniform(rows), MixedStrategy::uniform(cols))
  }
  let log_w_row = Array::make(rows, 0.0)
  let log_w_col = Array::make(cols, 0.0)
  // Scale payoffs to [0, 1] for stable exp updates.
  let mut min_e = matrix.at(0, 0)
  let mut max_e = matrix.at(0, 0)
  for r in 0..<rows {
    for c in 0..<cols {
      let v = matrix.at(r, c)
      if v < min_e {
        min_e = v
      }
      if v > max_e {
        max_e = v
      }
    }
  }
  let span = if max_e > min_e { max_e - min_e } else { 1.0 }
  let p_sum = Array::make(rows, 0.0)
  let q_sum = Array::make(cols, 0.0)
  for _t in 0..<iterations {
    let p = softmax(log_w_row)
    let q = softmax(log_w_col)
    for i in 0..<rows {
      p_sum[i] = p_sum[i] + p[i]
    }
    for j in 0..<cols {
      q_sum[j] = q_sum[j] + q[j]
    }
    // Row player: reward r[i] = Σ_j (A[i,j] − min_e) / span · q[j] ∈ [0, 1].
    for i in 0..<rows {
      let mut gain = 0.0
      for j in 0..<cols {
        gain += (matrix.at(i, j) - min_e) / span * q[j]
      }
      log_w_row[i] = log_w_row[i] + eta * gain
    }
    // Col player: loss l[j] = Σ_i (A[i,j] − min_e) / span · p[i] ∈ [0, 1].
    for j in 0..<cols {
      let mut loss = 0.0
      for i in 0..<rows {
        loss += (matrix.at(i, j) - min_e) / span * p[i]
      }
      log_w_col[j] = log_w_col[j] - eta * loss
    }
    shift_max_to_zero(log_w_row)
    shift_max_to_zero(log_w_col)
  }
  (time_average(p_sum), time_average(q_sum))
}
