//! Backend-agnostic No-U-Turn Sampler (NUTS) core.

use crate::core::spawn_progress_bars;
use crate::euclidean::EuclideanVector;
use crate::generic_hmc::HamiltonianTarget;
use crate::stats::{ChainStats, ChainTracker, RunStats, split_rhat_mean_ess};
use ndarray::{Array2, Array3, ArrayView1, ArrayView2, ArrayView3, Axis, s};
use num_traits::{Float, FromPrimitive, One, ToPrimitive, Zero};
use rand::distr::Distribution as RandDistribution;
// rand_distr provides the distributions, but we rely on rand's Distribution trait for compatibility.
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};
use rand_distr::{Exp1, StandardNormal, StandardUniform};
use rayon::iter::{IntoParallelRefMutIterator, ParallelIterator};
use std::error::Error;
use std::fmt;
use std::sync::Arc;
use std::sync::mpsc;
use std::sync::mpsc::{Receiver, Sender};
use std::thread;
use std::time::{Duration, Instant};

/// Backend-agnostic No-U-Turn Sampler (NUTS) spanning multiple chains.
pub struct GenericNUTS<V, Target>
where
    V: EuclideanVector,
    Target: HamiltonianTarget<V>,
{
    chains: Vec<GenericNUTSChain<V, Target>>,
}

type RunResult<T> = Result<(Array3<T>, RunStats), Box<dyn Error>>;

/// Shortest open-warmup window. Split R-hat and ESS halve every chain, and each
/// half needs two draws before a within-half variance exists.
const MIN_WARMUP_WINDOW: usize = 4;

/// When the chains of [`GenericNUTS::run_adaptive`] count as mixing: in one
/// warmup window, every coordinate's split R-hat is below `max_rhat` and its
/// ESS is above `min_ess`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MixingTargets {
    pub max_rhat: f64,
    pub min_ess: f64,
}

/// What an open-ended warmup spent before the sampler collected draws.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AdaptiveWarmup {
    /// Warmup transitions per chain.
    pub transitions: usize,
    /// Doubling windows run.
    pub windows: usize,
}

/// Why [`GenericNUTS::run_adaptive`] refused to collect draws.
#[derive(Clone, Debug, PartialEq)]
pub enum AdaptiveWarmupError {
    /// No chains, no requested draws, or targets that no window can meet.
    InvalidRequest(String),
    /// A window's split R-hat or ESS was not a number, so no test on it decides
    /// anything.
    NonFiniteDiagnostics { windows: usize, transitions: usize },
    /// Step size and metric had stabilized and the window met the ESS target,
    /// yet split R-hat stayed at or above its target in two consecutive windows:
    /// the chains sample different regions, and a longer warmup cannot join them.
    ChainsDisagree {
        windows: usize,
        transitions: usize,
        max_rhat: f64,
    },
    /// The chains agreed and met the ESS target, yet one coordinate's posterior
    /// variance moved beyond its sampling error in the same direction in two
    /// consecutive windows: the variance does not settle as the window grows.
    VarianceDoesNotSettle {
        windows: usize,
        transitions: usize,
        coordinate: usize,
    },
    /// Doubling the window again would overflow `usize`.
    WindowOverflow { windows: usize, transitions: usize },
}

impl fmt::Display for AdaptiveWarmupError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidRequest(reason) => write!(f, "invalid open warmup request: {reason}"),
            Self::NonFiniteDiagnostics {
                windows,
                transitions,
            } => write!(
                f,
                "warmup window {windows} (after {transitions} transitions per chain) produced a split R-hat or ESS that is not a number"
            ),
            Self::ChainsDisagree {
                windows,
                transitions,
                max_rhat,
            } => write!(
                f,
                "chains disagree after {transitions} warmup transitions per chain ({windows} windows): split R-hat {max_rhat} stayed at or above its target in two consecutive windows whose step size and metric had stabilized"
            ),
            Self::VarianceDoesNotSettle {
                windows,
                transitions,
                coordinate,
            } => write!(
                f,
                "the posterior variance of coordinate {coordinate} kept moving the same way in two consecutive warmup windows while the chains agreed, after {transitions} transitions per chain ({windows} windows)"
            ),
            Self::WindowOverflow {
                windows,
                transitions,
            } => write!(
                f,
                "warmup window {windows} cannot double again after {transitions} transitions per chain"
            ),
        }
    }
}

impl Error for AdaptiveWarmupError {}

/// Mass-matrix adaptation strategy for warmup.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MassMatrixAdaptation {
    None,
    Diagonal,
    Dense,
}

/// Controls warmup-time mass-matrix adaptation for NUTS.
#[derive(Clone, Debug)]
pub struct NUTSMassMatrixConfig {
    pub adaptation: MassMatrixAdaptation,
    pub start_buffer: usize,
    pub end_buffer: usize,
    pub initial_window: usize,
    /// Fixed weight of the shrinkage toward the identity in the fixed-schedule
    /// warmup of [`GenericNUTS::run`]. The open warmup of
    /// [`GenericNUTS::run_adaptive`] estimates its shrinkage from each window's
    /// draws and never reads this field, like the three schedule fields above.
    pub regularize: f64,
    pub jitter: f64,
    pub dense_max_dim: usize,
}

impl NUTSMassMatrixConfig {
    pub fn disabled() -> Self {
        Self {
            adaptation: MassMatrixAdaptation::None,
            start_buffer: 0,
            end_buffer: 0,
            initial_window: 0,
            regularize: 0.0,
            jitter: 0.0,
            dense_max_dim: 0,
        }
    }
}

impl Default for NUTSMassMatrixConfig {
    fn default() -> Self {
        Self {
            adaptation: MassMatrixAdaptation::Diagonal,
            start_buffer: 75,
            end_buffer: 50,
            initial_window: 25,
            regularize: 0.05,
            jitter: 1e-6,
            dense_max_dim: 75,
        }
    }
}

struct RunningCov<S: Float> {
    dim: usize,
    n: usize,
    mean: Vec<S>,
    m2_diag: Vec<S>,
    m2_dense: Option<Vec<S>>,
}

impl<S: Float + FromPrimitive> RunningCov<S> {
    fn new(dim: usize, dense: bool) -> Self {
        Self {
            dim,
            n: 0,
            mean: vec![S::zero(); dim],
            m2_diag: vec![S::zero(); dim],
            m2_dense: dense.then(|| vec![S::zero(); dim * dim]),
        }
    }

    fn reset(&mut self) {
        self.n = 0;
        self.mean.fill(S::zero());
        self.m2_diag.fill(S::zero());
        if let Some(m2) = self.m2_dense.as_mut() {
            m2.fill(S::zero());
        }
    }

    fn update(&mut self, x: &[S]) {
        self.n += 1;
        let n_s = S::from_usize(self.n).unwrap();
        let mut delta = vec![S::zero(); self.dim];
        for i in 0..self.dim {
            delta[i] = x[i] - self.mean[i];
            self.mean[i] = self.mean[i] + delta[i] / n_s;
            let delta2 = x[i] - self.mean[i];
            self.m2_diag[i] = self.m2_diag[i] + delta[i] * delta2;
        }
        if let Some(m2) = self.m2_dense.as_mut() {
            let mut delta2 = vec![S::zero(); self.dim];
            for i in 0..self.dim {
                delta2[i] = x[i] - self.mean[i];
            }
            for i in 0..self.dim {
                for j in i..self.dim {
                    let idx = i * self.dim + j;
                    m2[idx] = m2[idx] + delta[i] * delta2[j];
                }
            }
        }
    }
}

struct MassMatrixWarmup<S: Float> {
    config: NUTSMassMatrixConfig,
    next_window_end: usize,
    window_len: usize,
    running: RunningCov<S>,
}

impl<S: Float + FromPrimitive> MassMatrixWarmup<S> {
    fn new(dim: usize, config: NUTSMassMatrixConfig, dense: bool) -> Self {
        let mut warmup = Self {
            config,
            next_window_end: 0,
            window_len: 0,
            running: RunningCov::new(dim, dense),
        };
        warmup.restart();
        warmup
    }

    /// Returns to the first window, as every new warmup starts.
    fn restart(&mut self) {
        self.window_len = self.config.initial_window.max(10);
        self.next_window_end = self.config.start_buffer.max(1) + self.window_len;
        self.running.reset();
    }

    fn should_collect(&self, m: usize, n_warmup: usize) -> bool {
        if m == 0 || m > n_warmup {
            return false;
        }
        if m <= self.config.start_buffer {
            return false;
        }
        m < n_warmup.saturating_sub(self.config.end_buffer)
    }

    /// Whether transition `m` ends a window. Each window is twice as long as the
    /// one before. A window that the next one would not fit behind runs to the end
    /// of collection instead, so the metric that sampling keeps rests on the
    /// longest window and never on a short remainder.
    fn note_if_window_end(&mut self, m: usize, n_warmup: usize) -> bool {
        if !self.should_collect(m, n_warmup) {
            return false;
        }
        let last = n_warmup - self.config.end_buffer - 1;
        if m == last {
            return true;
        }
        if m < self.next_window_end {
            return false;
        }
        let next_len = self.window_len.saturating_mul(2);
        if last - m < next_len {
            self.next_window_end = last;
            return false;
        }
        self.window_len = next_len;
        self.next_window_end = m + next_len;
        true
    }
}

/// The Euclidean metric `M` of the kinetic energy `p^T M^-1 p / 2`. `inv` is the
/// inverse mass `M^-1`, the target covariance as the warmup estimates it, so the
/// velocity `M^-1 p` moves every coordinate in units of its own spread; `sqrt` and
/// `chol` are square roots of `M` itself, which draw the momenta `p ~ N(0, M)`.
#[derive(Clone)]
enum MassMatrix<S: Float> {
    Identity {
        dim: usize,
    },
    Diagonal {
        inv: Vec<S>,
        sqrt: Vec<S>,
    },
    Dense {
        dim: usize,
        inv: Vec<S>,
        chol: Vec<S>,
    },
}

impl<S: Float + FromPrimitive> MassMatrix<S> {
    fn identity(dim: usize) -> Self {
        Self::Identity { dim }
    }

    /// The diagonal metric whose inverse mass is `var`, the target variance
    /// estimate floored at `jitter`. The mass is its reciprocal, so a momentum
    /// coordinate has standard deviation `1/sqrt(var)`.
    fn diagonal_from_var(mut var: Vec<S>, jitter: S) -> Self {
        let mut inv = vec![S::zero(); var.len()];
        let mut sqrt = vec![S::zero(); var.len()];
        for i in 0..var.len() {
            let v = var[i].max(jitter);
            var[i] = v;
            inv[i] = v;
            sqrt[i] = S::one() / v.sqrt();
        }
        Self::Diagonal { inv, sqrt }
    }

    /// The dense metric whose inverse mass is `cov` plus the smallest tried
    /// jitter that factors. Momenta are drawn with the Cholesky factor of the mass
    /// `cov^-1`.
    fn dense_from_cov(cov: Vec<S>, dim: usize, jitter: S) -> Option<Self> {
        let max_tries = 8usize;
        let mut j = jitter.max(S::from_f64(1e-10).unwrap());
        for _ in 0..max_tries {
            let mut cov_try = cov.clone();
            for d in 0..dim {
                cov_try[d * dim + d] = cov_try[d * dim + d] + j;
            }
            if let Some(cov_chol) = cholesky_spd(&cov_try, dim)
                && let Some(mass) = invert_spd_from_cholesky(&cov_chol, dim)
                && let Some(chol) = cholesky_spd(&mass, dim)
            {
                return Some(Self::Dense {
                    dim,
                    inv: cov_try,
                    chol,
                });
            }
            j = j * S::from_f64(10.0).unwrap();
        }
        None
    }

    fn kinetic(&self, momentum: &[S]) -> S {
        let half = S::from_f64(0.5).unwrap();
        match self {
            Self::Identity { .. } => {
                let mut q = S::zero();
                for v in momentum {
                    q = q + *v * *v;
                }
                half * q
            }
            Self::Diagonal { inv, .. } => {
                let mut q = S::zero();
                for i in 0..momentum.len() {
                    q = q + momentum[i] * momentum[i] * inv[i];
                }
                half * q
            }
            Self::Dense { inv, dim, .. } => {
                let mut q = S::zero();
                for i in 0..*dim {
                    let mut row_dot = S::zero();
                    for j in 0..*dim {
                        row_dot = row_dot + inv[i * *dim + j] * momentum[j];
                    }
                    q = q + momentum[i] * row_dot;
                }
                half * q
            }
        }
    }

    fn inv_mul(&self, input: &[S], out: &mut [S]) {
        match self {
            Self::Identity { .. } => out.copy_from_slice(input),
            Self::Diagonal { inv, .. } => {
                for i in 0..input.len() {
                    out[i] = inv[i] * input[i];
                }
            }
            Self::Dense { inv, dim, .. } => {
                for i in 0..*dim {
                    let mut acc = S::zero();
                    for j in 0..*dim {
                        acc = acc + inv[i * *dim + j] * input[j];
                    }
                    out[i] = acc;
                }
            }
        }
    }

    fn sample_momentum(&self, rng: &mut SmallRng, out: &mut [S])
    where
        StandardNormal: RandDistribution<S>,
    {
        for v in out.iter_mut() {
            *v = rng.sample(StandardNormal);
        }
        match self {
            Self::Identity { .. } => {}
            Self::Diagonal { sqrt, .. } => {
                for i in 0..out.len() {
                    out[i] = out[i] * sqrt[i];
                }
            }
            Self::Dense { chol, dim, .. } => {
                let z = out.to_vec();
                for i in 0..*dim {
                    let mut acc = S::zero();
                    for j in 0..=i {
                        acc = acc + chol[i * *dim + j] * z[j];
                    }
                    out[i] = acc;
                }
            }
        }
    }
}

fn cholesky_spd<S: Float + FromPrimitive>(a: &[S], dim: usize) -> Option<Vec<S>> {
    let mut l = vec![S::zero(); dim * dim];
    for i in 0..dim {
        for j in 0..=i {
            let mut sum = a[i * dim + j];
            for k in 0..j {
                sum = sum - l[i * dim + k] * l[j * dim + k];
            }
            if i == j {
                if sum <= S::zero() || !sum.is_finite() {
                    return None;
                }
                l[i * dim + j] = sum.sqrt();
            } else {
                let d = l[j * dim + j];
                if d <= S::zero() || !d.is_finite() {
                    return None;
                }
                l[i * dim + j] = sum / d;
            }
        }
    }
    Some(l)
}

fn invert_spd_from_cholesky<S: Float + FromPrimitive>(l: &[S], dim: usize) -> Option<Vec<S>> {
    let mut inv_l = vec![S::zero(); dim * dim];
    for i in 0..dim {
        let d = l[i * dim + i];
        if d <= S::zero() || !d.is_finite() {
            return None;
        }
        inv_l[i * dim + i] = S::one() / d;
        for j in (i + 1)..dim {
            let mut sum = S::zero();
            for k in i..j {
                sum = sum + l[j * dim + k] * inv_l[k * dim + i];
            }
            inv_l[j * dim + i] = -sum / l[j * dim + j];
        }
    }
    let mut inv = vec![S::zero(); dim * dim];
    for i in 0..dim {
        for j in 0..=i {
            let mut sum = S::zero();
            for k in i.max(j)..dim {
                sum = sum + inv_l[k * dim + i] * inv_l[k * dim + j];
            }
            inv[i * dim + j] = sum;
            inv[j * dim + i] = sum;
        }
    }
    Some(inv)
}

impl<V, Target> GenericNUTS<V, Target>
where
    V: EuclideanVector + Send,
    V::Scalar: Float + FromPrimitive + ToPrimitive + Send,
    Target: HamiltonianTarget<V> + Sync + Send,
    StandardNormal: RandDistribution<V::Scalar>,
    StandardUniform: RandDistribution<V::Scalar>,
    Exp1: RandDistribution<V::Scalar>,
{
    pub fn new(target: Target, initial_positions: Vec<V>, target_accept_p: V::Scalar) -> Self {
        Self::new_with_mass_matrix(
            target,
            initial_positions,
            target_accept_p,
            NUTSMassMatrixConfig::disabled(),
        )
    }

    pub fn new_with_mass_matrix(
        target: Target,
        initial_positions: Vec<V>,
        target_accept_p: V::Scalar,
        mass_config: NUTSMassMatrixConfig,
    ) -> Self {
        let target = Arc::new(target);
        let chains = initial_positions
            .into_iter()
            .map(|pos| {
                GenericNUTSChain::new_shared(
                    Arc::clone(&target),
                    pos,
                    target_accept_p,
                    mass_config.clone(),
                )
            })
            .collect();
        Self { chains }
    }

    /// Runs every chain in parallel and returns `n_collect` draws from each, after
    /// `n_discard` transitions that adapt the step size and the metric. The state a
    /// chain starts from counts as its first draw when `n_discard` is 0.
    pub fn run(&mut self, n_collect: usize, n_discard: usize) -> Array3<V::Scalar> {
        let chain_samples: Vec<Array2<V::Scalar>> = self
            .chains
            .par_iter_mut()
            .map(|chain| chain.run(n_collect, n_discard))
            .collect();
        let views: Vec<ArrayView2<V::Scalar>> = chain_samples.iter().map(|s| s.view()).collect();
        ndarray::stack(Axis(0), &views).expect("expected stacking chain samples to succeed")
    }

    pub fn run_progress(&mut self, n_collect: usize, n_discard: usize) -> RunResult<V::Scalar> {
        let chains = &mut self.chains;

        let mut rxs: Vec<Receiver<ChainStats>> = vec![];
        let mut txs: Vec<Sender<ChainStats>> = vec![];
        (0..chains.len()).for_each(|_| {
            let (tx, rx) = mpsc::channel();
            rxs.push(rx);
            txs.push(tx);
        });

        let progress_handle = spawn_progress_bars(rxs, (n_collect + n_discard) as u64);

        let chain_sample: Vec<Array2<V::Scalar>> = thread::scope(|s| {
            let handles: Vec<thread::ScopedJoinHandle<Array2<V::Scalar>>> = chains
                .iter_mut()
                .zip(txs)
                .map(|(chain, tx)| {
                    s.spawn(|| {
                        chain
                            .run_progress(n_collect, n_discard, tx)
                            .expect("expected running chain to succeed.")
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| {
                    h.join()
                        .expect("expected thread to succeed in generating observation.")
                })
                .collect()
        });
        let views: Vec<ArrayView2<V::Scalar>> = chain_sample.iter().map(|s| s.view()).collect();
        let sample = ndarray::stack(Axis(0), &views).expect("expected stacking sample to succeed");

        if let Err(e) = progress_handle.join() {
            eprintln!("Progress bar thread emitted error message: {:?}", e);
        }

        let run_stats = RunStats::from(sample.view());
        Ok((sample, run_stats))
    }

    /// Warms up every chain until its adaptation has stabilized and the chains
    /// agree, then collects `n_collect` draws per chain with the adapted step size
    /// and metric.
    ///
    /// Warmup runs in windows that double from four transitions. Within a window
    /// the metric is fixed and dual averaging adapts the step size. The warmup
    /// ends at the first window where all of these hold:
    /// - the step size has stabilized: the window's mean acceptance statistic is
    ///   within the stationarity boundary of the mean that dual averaging, settled
    ///   at its averaged step, produces over the window, in standard errors of
    ///   that mean (see `GenericNUTSChain::settled_acceptance_deficit`);
    /// - the metric has stabilized: every coordinate's log posterior variance
    ///   differs from the previous window's by at most the boundary for `dim`
    ///   simultaneous statistics, in units of its sampling error in each window
    ///   (`WindowMoments::log_variance_error`);
    /// - the chains mix: split R-hat and ESS meet `targets` in every coordinate.
    ///
    /// The boundary for `k` statistics after `n` transitions is
    /// `sqrt(2 ln k + 2 ln ln n)`. Under stationarity the chance that a window
    /// crosses it falls like `1/ln n`, so the expected number of windows is
    /// finite, while a departure that grows with the window still crosses it.
    /// A window whose metric had not stabilized replaces the metric with the
    /// pooled within-chain covariance of its draws, shrunk toward the identity
    /// by that window's own James-Stein intensity, and restarts step-size
    /// adaptation.
    ///
    /// Instead of doubling forever, the warmup refuses when two consecutive
    /// windows have stabilized but their chains disagree, or have agreeing
    /// chains but one coordinate's variance keeps moving the same way.
    pub fn run_adaptive(
        &mut self,
        n_collect: usize,
        targets: MixingTargets,
    ) -> Result<(Array3<V::Scalar>, RunStats, AdaptiveWarmup), AdaptiveWarmupError> {
        let n_chains = self.chains.len();
        if n_chains == 0 || n_collect == 0 {
            return Err(AdaptiveWarmupError::InvalidRequest(format!(
                "open warmup needs at least one chain and one requested draw, got {n_chains} chains and {n_collect} draws"
            )));
        }
        if !(targets.max_rhat.is_finite()
            && targets.max_rhat > 1.0
            && targets.min_ess.is_finite()
            && targets.min_ess >= 0.0)
        {
            return Err(AdaptiveWarmupError::InvalidRequest(format!(
                "mixing targets need a finite max_rhat above 1 and a finite non-negative min_ess, got {targets:?}"
            )));
        }
        self.chains
            .par_iter_mut()
            .for_each(|chain| chain.begin_open_warmup());
        let target_accept = self.chains[0]
            .target_accept_p
            .to_f64()
            .expect("target acceptance is representable as f64");
        let dim = self.chains[0].position.len();
        let mass_config = self.chains[0].mass_config.clone();
        let mut window_len = MIN_WARMUP_WINDOW;
        let mut transitions = 0usize;
        let mut windows = 0usize;
        let mut previous: Option<WindowMoments> = None;
        let mut disagreeing_windows = 0usize;
        let mut drifting: Option<(usize, bool, usize)> = None;
        loop {
            let starts: Vec<usize> = self.chains.iter().map(|chain| chain.m).collect();
            let outputs: Vec<(Array2<V::Scalar>, Vec<V::Scalar>)> = self
                .chains
                .par_iter_mut()
                .map(|chain| chain.warmup_window(window_len))
                .collect();
            transitions += window_len;
            windows += 1;
            let views: Vec<ArrayView2<V::Scalar>> =
                outputs.iter().map(|(draws, _)| draws.view()).collect();
            let sample = ndarray::stack(Axis(0), &views)
                .expect("expected stacking warmup windows to succeed");
            let moments = WindowMoments::from_sample(sample.view()).ok_or(
                AdaptiveWarmupError::NonFiniteDiagnostics {
                    windows,
                    transitions,
                },
            )?;
            let total_transitions = n_chains * transitions;
            let settled_deficit: f64 = self
                .chains
                .iter()
                .zip(&starts)
                .map(|(chain, &start)| chain.settled_acceptance_deficit(start))
                .sum();
            let step_stable = acceptance_z(
                outputs.iter().map(|(_, accept)| accept.as_slice()),
                target_accept,
                settled_deficit,
            ) <= stationarity_boundary(1, total_transitions);
            let change = previous
                .as_ref()
                .map(|earlier| moments.largest_variance_change(earlier));
            let variance_bound = stationarity_boundary(dim, total_transitions);
            let metric_stable = change.is_some_and(|change| change.z <= variance_bound);
            let ess_met = moments.min_ess > targets.min_ess;
            let chains_agree = moments.max_rhat < targets.max_rhat;
            if step_stable && metric_stable && ess_met && chains_agree {
                break;
            }
            if step_stable && metric_stable && moments.min_within_ess > targets.min_ess {
                disagreeing_windows += 1;
                if disagreeing_windows == 2 {
                    return Err(AdaptiveWarmupError::ChainsDisagree {
                        windows,
                        transitions,
                        max_rhat: moments.max_rhat,
                    });
                }
            } else {
                disagreeing_windows = 0;
            }
            drifting = match change {
                Some(change) if ess_met && chains_agree && change.z > variance_bound => {
                    let in_a_row = match drifting {
                        Some((coordinate, grew, count))
                            if coordinate == change.coordinate && grew == change.grew =>
                        {
                            count + 1
                        }
                        _ => 1,
                    };
                    if in_a_row == 2 {
                        return Err(AdaptiveWarmupError::VarianceDoesNotSettle {
                            windows,
                            transitions,
                            coordinate: change.coordinate,
                        });
                    }
                    Some((change.coordinate, change.grew, in_a_row))
                }
                _ => None,
            };
            if !metric_stable {
                let draws: Vec<&Array2<V::Scalar>> =
                    outputs.iter().map(|(draws, _)| draws).collect();
                if let Some(metric) =
                    pooled_metric(&draws, &mass_config, moments.identity_shrinkage())
                {
                    for chain in self.chains.iter_mut() {
                        chain.mass_matrix = metric.clone();
                        chain.restart_step_size_adaptation();
                    }
                }
            }
            previous = Some(moments);
            window_len = window_len
                .checked_mul(2)
                .ok_or(AdaptiveWarmupError::WindowOverflow {
                    windows,
                    transitions,
                })?;
        }
        self.chains
            .par_iter_mut()
            .for_each(|chain| chain.end_warmup());
        let collected: Vec<Array2<V::Scalar>> = self
            .chains
            .par_iter_mut()
            .map(|chain| chain.collect(n_collect))
            .collect();
        let views: Vec<ArrayView2<V::Scalar>> =
            collected.iter().map(|draws| draws.view()).collect();
        let sample =
            ndarray::stack(Axis(0), &views).expect("expected stacking chain samples to succeed");
        let run_stats = RunStats::from(sample.view());
        Ok((
            sample,
            run_stats,
            AdaptiveWarmup {
                transitions,
                windows,
            },
        ))
    }

    pub fn set_seed(mut self, seed: u64) -> Self {
        for (i, chain) in self.chains.iter_mut().enumerate() {
            chain.rng = SmallRng::seed_from_u64(seed.wrapping_add(i as u64 + 1));
        }
        self
    }
}

/// Single-chain state and adaptation for NUTS.
pub struct GenericNUTSChain<V, Target>
where
    V: EuclideanVector,
    Target: HamiltonianTarget<V>,
{
    target: Arc<Target>,
    position: V,
    target_accept_p: V::Scalar,
    /// Step size of the next transition, `None` until one has been found.
    epsilon: Option<V::Scalar>,
    /// Transitions since the current run began, compared with `n_discard`.
    transition: usize,
    /// Transitions since dual averaging last restarted.
    m: usize,
    n_discard: usize,
    gamma: V::Scalar,
    t_0: usize,
    kappa: V::Scalar,
    mu: V::Scalar,
    epsilon_bar: V::Scalar,
    h_bar: V::Scalar,
    mass_matrix: MassMatrix<V::Scalar>,
    mass_warmup: Option<MassMatrixWarmup<V::Scalar>>,
    /// The mass-matrix configuration with the dense-to-diagonal fallback already
    /// resolved, kept for open-ended warmup.
    mass_config: NUTSMassMatrixConfig,
    rng: SmallRng,
}

impl<V, Target> GenericNUTSChain<V, Target>
where
    V: EuclideanVector,
    V::Scalar: Float + FromPrimitive + ToPrimitive,
    Target: HamiltonianTarget<V> + Sync + Send,
    StandardNormal: RandDistribution<V::Scalar>,
    StandardUniform: RandDistribution<V::Scalar>,
    Exp1: RandDistribution<V::Scalar>,
{
    pub fn new(target: Target, initial_position: V, target_accept_p: V::Scalar) -> Self {
        let target = Arc::new(target);
        Self::new_shared(
            target,
            initial_position,
            target_accept_p,
            NUTSMassMatrixConfig::disabled(),
        )
    }

    pub(crate) fn new_shared(
        target: Arc<Target>,
        initial_position: V,
        target_accept_p: V::Scalar,
        mass_config: NUTSMassMatrixConfig,
    ) -> Self {
        let mut thread_rng = rand::rng();
        let rng = SmallRng::from_rng(&mut thread_rng);
        let dim = initial_position.len();
        let adaptation = if mass_config.adaptation == MassMatrixAdaptation::Dense
            && dim > mass_config.dense_max_dim
        {
            MassMatrixAdaptation::Diagonal
        } else {
            mass_config.adaptation
        };
        let mass_matrix = MassMatrix::identity(dim);
        let mass_warmup = match adaptation {
            MassMatrixAdaptation::None => None,
            MassMatrixAdaptation::Diagonal => {
                Some(MassMatrixWarmup::new(dim, mass_config.clone(), false))
            }
            MassMatrixAdaptation::Dense => {
                Some(MassMatrixWarmup::new(dim, mass_config.clone(), true))
            }
        };
        let mass_config = NUTSMassMatrixConfig {
            adaptation,
            ..mass_config
        };

        Self {
            target,
            position: initial_position,
            target_accept_p,
            epsilon: None,
            transition: 0,
            m: 0,
            n_discard: 0,
            gamma: V::Scalar::from_f64(0.05).unwrap(),
            t_0: 10,
            kappa: V::Scalar::from_f64(0.75).unwrap(),
            mu: V::Scalar::zero(),
            epsilon_bar: V::Scalar::one(),
            h_bar: V::Scalar::zero(),
            mass_matrix,
            mass_warmup,
            mass_config,
            rng,
        }
    }

    pub fn set_seed(mut self, seed: u64) -> Self {
        self.rng = SmallRng::seed_from_u64(seed);
        self
    }

    pub fn position(&self) -> &V {
        &self.position
    }

    /// [`GenericNUTS::run`] for this chain alone.
    pub fn run(&mut self, n_collect: usize, n_discard: usize) -> Array2<V::Scalar> {
        self.begin_run(n_discard);
        let dim = self.position.len();
        let mut sample = Array2::<V::Scalar>::zeros((n_collect, dim));
        let mut scratch = vec![V::Scalar::zero(); dim];
        for _ in 0..n_discard {
            self.step();
        }
        for i in 0..n_collect {
            if i > 0 {
                self.step();
            }
            self.position.write_to_slice(&mut scratch);
            sample
                .slice_mut(s![i, ..])
                .assign(&ArrayView1::from(&scratch));
        }
        sample
    }

    fn run_progress(
        &mut self,
        n_collect: usize,
        n_discard: usize,
        tx: Sender<ChainStats>,
    ) -> Result<Array2<V::Scalar>, Box<dyn Error>> {
        self.begin_run(n_discard);
        let dim = self.position.len();
        let mut sample = Array2::<V::Scalar>::zeros((n_collect, dim));
        let mut scratch = vec![V::Scalar::zero(); dim];
        self.position.write_to_slice(&mut scratch);

        let mut tracker = ChainTracker::new(dim, &scratch);
        let mut last = Instant::now();
        let freq = Duration::from_secs(1);
        let total = n_discard + n_collect;

        for i in 0..total {
            self.step();
            self.position.write_to_slice(&mut scratch);
            tracker.step(&scratch).map_err(|e| {
                let msg = format!(
                    "Chain statistics tracker caused error: {}.\nAborting generation of further observations.",
                    e
                );
                println!("{}", msg);
                msg
            })?;

            let now = Instant::now();
            if (now >= last + freq) | (i == total - 1) {
                if let Err(e) = tx.send(tracker.stats()) {
                    eprintln!("Sending chain statistics failed: {e}");
                }
                last = now;
            }

            if i >= n_discard {
                let view = ArrayView1::from(&scratch);
                sample.slice_mut(s![i - n_discard, ..]).assign(&view);
            }
        }

        Ok(sample)
    }

    /// Starts a run whose first `n_discard` transitions adapt. A run without
    /// warmup keeps the step size and metric of the run before it.
    fn begin_run(&mut self, n_discard: usize) {
        self.n_discard = n_discard;
        self.transition = 0;
        if let Some(warmup) = self.mass_warmup.as_mut() {
            warmup.restart();
        }
        if n_discard > 0 {
            self.restart_step_size_adaptation();
        }
    }

    pub fn step(&mut self) {
        self.step_accept();
    }

    /// The sum of `target - alpha_i` over this chain's transitions `start + 1..=m`
    /// that dual averaging itself produces once its step has settled at the
    /// averaged step `epsilon_bar`.
    ///
    /// Derivation. With `eta_i = 1/(i + t0)`, the update
    /// `h_i = (1 - eta_i) h_{i-1} + eta_i (target - alpha_i)` from `h_0 = 0` makes
    /// `H_m = (m + t0) h_m` the running sum `sum_{i<=m} (target - alpha_i)`
    /// exactly, and the step it sets, `ln eps_m = mu - sqrt(m) h_m / gamma`, gives
    /// `H_m = gamma (mu - ln eps_m) (m + t0) / sqrt(m)`. A step that has settled
    /// at `ln epsilon_bar` therefore still leaves the window
    /// `H_m - H_start = gamma (mu - ln epsilon_bar) [(m + t0)/sqrt(m) - (start + t0)/sqrt(start)]`
    /// short of the target (the start term is `0` at a restart, where `H_0 = 0`).
    /// That is dual averaging's shrinkage toward `mu`. It shrinks like `1/sqrt(m)`
    /// per transition, the same rate as the window mean's standard error, so a
    /// window mean compared with the target alone stays that many standard errors
    /// off for good, and without end once the acceptance statistic is
    /// concentrated (a target near 1).
    fn settled_acceptance_deficit(&self, start: usize) -> f64 {
        let t0 = self.t_0 as f64;
        let settled_sum = |m: usize| {
            if m == 0 {
                0.0
            } else {
                (m as f64 + t0) / (m as f64).sqrt()
            }
        };
        let pull = (self.mu - self.epsilon_bar.ln())
            .to_f64()
            .expect("the step size is representable as f64")
            * self
                .gamma
                .to_f64()
                .expect("the dual-averaging gain is representable as f64");
        pull * (settled_sum(self.m) - settled_sum(start))
    }

    /// Starts an open-ended warmup: `run`'s windowed schedule is switched off, a
    /// step size is found for the current metric, and dual averaging runs until
    /// `end_warmup`.
    fn begin_open_warmup(&mut self) {
        self.mass_warmup = None;
        self.transition = 0;
        self.n_discard = usize::MAX;
        self.restart_step_size_adaptation();
    }

    /// Finds a step size for the current metric and restarts dual averaging from it.
    fn restart_step_size_adaptation(&mut self) {
        let dim = self.position.len();
        let mut probe = self.position.zeros_like();
        let mut probe_buf = vec![V::Scalar::zero(); dim];
        self.mass_matrix
            .sample_momentum(&mut self.rng, &mut probe_buf);
        probe.read_from_slice(&probe_buf);
        let epsilon = find_reasonable_epsilon_with_mass(
            &self.position,
            &probe,
            self.target.as_ref(),
            &self.mass_matrix,
        );
        self.epsilon = Some(epsilon);
        self.mu = (V::Scalar::from_f64(10.0).unwrap() * epsilon).ln();
        self.epsilon_bar = epsilon;
        self.h_bar = V::Scalar::zero();
        self.m = 0;
    }

    /// Runs `len` adapting transitions and returns the positions they visited, one
    /// row per transition, with their acceptance statistics.
    fn warmup_window(&mut self, len: usize) -> (Array2<V::Scalar>, Vec<V::Scalar>) {
        let dim = self.position.len();
        let mut draws = Array2::<V::Scalar>::zeros((len, dim));
        let mut accept = Vec::with_capacity(len);
        let mut scratch = vec![V::Scalar::zero(); dim];
        for t in 0..len {
            accept.push(self.step_accept());
            self.position.write_to_slice(&mut scratch);
            draws
                .slice_mut(s![t, ..])
                .assign(&ArrayView1::from(&scratch));
        }
        (draws, accept)
    }

    /// Freezes the dual-averaged step size for every later transition.
    fn end_warmup(&mut self) {
        self.n_discard = self.transition;
        self.epsilon = Some(self.epsilon_bar);
    }

    /// Runs `n` transitions with adaptation frozen and returns the positions they
    /// visited.
    fn collect(&mut self, n: usize) -> Array2<V::Scalar> {
        let dim = self.position.len();
        let mut draws = Array2::<V::Scalar>::zeros((n, dim));
        let mut scratch = vec![V::Scalar::zero(); dim];
        for t in 0..n {
            self.step_accept();
            self.position.write_to_slice(&mut scratch);
            draws
                .slice_mut(s![t, ..])
                .assign(&ArrayView1::from(&scratch));
        }
        draws
    }

    /// One NUTS transition. Returns its acceptance statistic `alpha / n_alpha`, the
    /// quantity dual averaging steers toward `target_accept_p`.
    fn step_accept(&mut self) -> V::Scalar {
        let epsilon = match self.epsilon {
            Some(epsilon) => epsilon,
            None => {
                self.restart_step_size_adaptation();
                self.epsilon_bar
            }
        };
        self.transition += 1;

        let dim = self.position.len();
        let mut mom_0 = self.position.zeros_like();
        let mut mom_buf = vec![V::Scalar::zero(); dim];
        self.mass_matrix
            .sample_momentum(&mut self.rng, &mut mom_buf);
        mom_0.read_from_slice(&mom_buf);

        let mut grad = self.position.zeros_like();
        let logp = self.target.logp_and_grad(&self.position, &mut grad);
        let joint = logp - kinetic_energy(&self.mass_matrix, &mom_0);
        let exp1_obs: V::Scalar = self.rng.sample(Exp1);
        let logu = joint - exp1_obs;

        let mut position_minus = self.position.clone();
        let mut position_plus = self.position.clone();
        let mut mom_minus = mom_0.clone();
        let mut mom_plus = mom_0.clone();
        let mut grad_minus = grad.clone();
        let mut grad_plus = grad.clone();
        let mut j = 0;
        let mut n = 1;
        let mut s = true;
        let mut alpha: V::Scalar = V::Scalar::zero();
        let mut n_alpha: usize = 0;

        while s {
            let u_run_1: V::Scalar = self.rng.random();
            let v = (2 * (u_run_1 < V::Scalar::from_f64(0.5).unwrap()) as i8) - 1;

            let (position_prime, n_prime, s_prime) = if v == -1 {
                let (
                    position_minus_2,
                    mom_minus_2,
                    grad_minus_2,
                    _,
                    _,
                    _,
                    position_prime_2,
                    _,
                    _,
                    n_prime_2,
                    s_prime_2,
                    alpha_2,
                    n_alpha_2,
                ) = build_tree_with_mass(
                    position_minus.clone(),
                    mom_minus.clone(),
                    grad_minus.clone(),
                    logu,
                    v,
                    j,
                    epsilon,
                    self.target.as_ref(),
                    &self.mass_matrix,
                    joint,
                    &mut self.rng,
                );

                position_minus = position_minus_2;
                mom_minus = mom_minus_2;
                grad_minus = grad_minus_2;

                alpha = alpha_2;
                n_alpha = n_alpha_2;
                (position_prime_2, n_prime_2, s_prime_2)
            } else {
                let (
                    _,
                    _,
                    _,
                    position_plus_2,
                    mom_plus_2,
                    grad_plus_2,
                    position_prime_2,
                    _,
                    _,
                    n_prime_2,
                    s_prime_2,
                    alpha_2,
                    n_alpha_2,
                ) = build_tree_with_mass(
                    position_plus.clone(),
                    mom_plus.clone(),
                    grad_plus.clone(),
                    logu,
                    v,
                    j,
                    epsilon,
                    self.target.as_ref(),
                    &self.mass_matrix,
                    joint,
                    &mut self.rng,
                );

                position_plus = position_plus_2;
                mom_plus = mom_plus_2;
                grad_plus = grad_plus_2;

                alpha = alpha_2;
                n_alpha = n_alpha_2;
                (position_prime_2, n_prime_2, s_prime_2)
            };

            let tmp = V::Scalar::one().min(
                V::Scalar::from_usize(n_prime)
                    .expect("successful conversion of n_prime from usize")
                    / V::Scalar::from_usize(n).expect("successful conversion of n from usize"),
            );
            let u_run_2: V::Scalar = self.rng.random();
            if s_prime && (u_run_2 < tmp) {
                self.position = position_prime;
            }
            n += n_prime;

            s = s_prime
                && no_u_turn(
                    &position_minus,
                    &position_plus,
                    &mom_minus,
                    &mom_plus,
                );
            j += 1
        }

        let accept =
            alpha / V::Scalar::from_usize(n_alpha).expect("successful conversion of n_alpha");
        if self.transition <= self.n_discard {
            self.adapt(accept);
        }
        accept
    }

    /// Updates the step size by dual averaging after a warmup transition, and the
    /// metric at the end of a window. Warmup's last transition freezes the averaged
    /// step size.
    fn adapt(&mut self, accept: V::Scalar) {
        self.m += 1;
        let one = V::Scalar::one();
        let m = V::Scalar::from_usize(self.m).expect("successful conversion of m");
        let eta = one
            / V::Scalar::from_usize(self.m + self.t_0).expect("successful conversion of m + t_0");
        self.h_bar = (one - eta) * self.h_bar + eta * (self.target_accept_p - accept);
        let log_epsilon = self.mu - m.sqrt() / self.gamma * self.h_bar;
        let eta = m.powf(-self.kappa);
        self.epsilon = Some(log_epsilon.exp());
        self.epsilon_bar = ((one - eta) * self.epsilon_bar.ln() + eta * log_epsilon).exp();

        if let Some(warmup) = self.mass_warmup.as_mut()
            && warmup.should_collect(self.transition, self.n_discard)
        {
            let mut q = vec![V::Scalar::zero(); self.position.len()];
            self.position.write_to_slice(&mut q);
            warmup.running.update(&q);
            if warmup.note_if_window_end(self.transition, self.n_discard)
                && let Some(updated) = maybe_update_mass_matrix(&self.mass_matrix, warmup)
            {
                warmup.running.reset();
                self.mass_matrix = updated;
                self.restart_step_size_adaptation();
            }
        }
        if self.transition == self.n_discard {
            self.epsilon = Some(self.epsilon_bar);
        }
    }
}

/// Pooled within-chain moments and split diagnostics of one warmup window.
struct WindowMoments {
    /// Natural log of each coordinate's pooled within-chain variance, `-inf` for
    /// a coordinate that no chain moved in.
    log_variance: Vec<f64>,
    /// Smallest over coordinates of the ESS summed over chains, each chain split
    /// on its own. Unlike the multi-chain ESS it stays large when chains sample
    /// separate regions well.
    min_within_ess: f64,
    /// Sampling variance of each coordinate's `log_variance`; see
    /// `log_variance_error`.
    log_variance_error: Vec<f64>,
    max_rhat: f64,
    /// Multi-chain split ESS, smallest over coordinates.
    min_ess: f64,
}

/// The coordinate whose log variance moved most between two windows, in units of
/// its sampling error.
#[derive(Clone, Copy)]
struct VarianceChange {
    z: f64,
    coordinate: usize,
    grew: bool,
}

impl WindowMoments {
    /// `None` when split R-hat, or the ESS of the draws or of their squared
    /// deviations, is not a number in some coordinate.
    fn from_sample<S: ToPrimitive + Clone>(sample: ArrayView3<S>) -> Option<Self> {
        let (rhat, ess) = split_rhat_mean_ess(sample.view());
        if rhat.iter().chain(ess.iter()).any(|value| value.is_nan()) {
            return None;
        }
        let (n_chains, len, dim) = sample.dim();
        let mut within_ess = vec![0.0; dim];
        for c in 0..n_chains {
            let (_, chain_ess) = split_rhat_mean_ess(sample.slice(s![c..c + 1, .., ..]));
            if chain_ess.iter().any(|value| value.is_nan()) {
                return None;
            }
            for (total, value) in within_ess.iter_mut().zip(chain_ess.iter()) {
                *total += value;
            }
        }
        let min_within_ess = within_ess.iter().copied().fold(f64::INFINITY, f64::min);
        let dof = (n_chains * (len - 1)) as f64;
        // Each draw's squared deviation from its own chain's mean, the series whose
        // pooled mean is the window's variance.
        let mut squared = Array3::<f64>::zeros((n_chains, len, dim));
        for c in 0..n_chains {
            for d in 0..dim {
                let values: Vec<f64> = sample
                    .slice(s![c, .., d])
                    .iter()
                    .map(|x| x.to_f64().expect("draw is representable as f64"))
                    .collect();
                let mean = values.iter().sum::<f64>() / len as f64;
                for (t, x) in values.iter().enumerate() {
                    squared[[c, t, d]] = (x - mean) * (x - mean);
                }
            }
        }
        let mut squared_ess = vec![0.0; dim];
        for c in 0..n_chains {
            let (_, chain_ess) = split_rhat_mean_ess(squared.slice(s![c..c + 1, .., ..]));
            for (total, value) in squared_ess.iter_mut().zip(chain_ess.iter()) {
                *total += value;
            }
        }
        let mut log_variance = Vec::with_capacity(dim);
        let mut log_variance_error = Vec::with_capacity(dim);
        for (d, &ess_of_squares) in squared_ess.iter().enumerate() {
            let mut sum_sq = 0.0;
            let mut spread_of_squares = 0.0;
            for c in 0..n_chains {
                let column = squared.slice(s![c, .., d]);
                let chain_sum = column.sum();
                sum_sq += chain_sum;
                let chain_mean = chain_sum / len as f64;
                spread_of_squares += column
                    .iter()
                    .map(|w| (w - chain_mean) * (w - chain_mean))
                    .sum::<f64>();
            }
            let variance = sum_sq / dof;
            let variance_of_squares = spread_of_squares / dof;
            log_variance.push(variance.ln());
            log_variance_error.push(if variance_of_squares == 0.0 {
                // Squared deviations that never vary determine the variance exactly.
                0.0
            } else if ess_of_squares.is_nan() {
                return None;
            } else {
                variance_of_squares / (ess_of_squares * variance * variance)
            });
        }
        let max_rhat = rhat.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let min_ess = ess.iter().copied().fold(f64::INFINITY, f64::min);
        Some(Self {
            log_variance,
            min_within_ess,
            log_variance_error,
            max_rhat,
            min_ess,
        })
    }

    /// Sampling variance of coordinate `d`'s log pooled within-chain variance
    /// `ln s_d`. The variance is the pooled mean of the squared deviations
    /// `w_t = (x_t - chain mean)^2`, so its error is their Monte Carlo standard
    /// error: `Var(w) / ESS(w)`, over `s_d^2` for the log. `Var(w)` is the pooled
    /// within-chain variance of `w` (the fourth moment; `2 s_d^2` for Gaussian
    /// draws) and `ESS(w)` its ESS summed over chains, each split on its own.
    /// It is the ESS of the squares, not of the draws: NUTS draws are often
    /// antithetic, so their own ESS exceeds the squares' and priced the variance
    /// as more precise than it is (at 100 coordinates the stability test then
    /// never passed, gam#3263). The metric-stability test and the shrinkage
    /// intensity both price a window's variance with this one error.
    fn log_variance_error(&self, d: usize) -> f64 {
        self.log_variance_error[d]
    }

    /// The James-Stein intensity toward the identity of the metric this window
    /// supports: with `x_d = ln s_d` the log pooled within-chain variances and
    /// `v_d = log_variance_error(d)`,
    /// `lambda = min(1, sum_d v_d / sum_d x_d^2)`.
    ///
    /// Derivation (James and Stein 1961, in the Ledoit-Wolf plug-in form). The
    /// window estimates `theta_d = ln sigma_d^2` by `x_d`, with sampling variance
    /// `v_d`; the identity metric is `theta = 0`. The common shrinkage
    /// `(1 - lambda) x_d` has expected summed squared error
    /// `(1 - lambda)^2 sum_d (theta_d^2 + v_d) - 2 (1 - lambda) sum_d theta_d^2 + sum_d theta_d^2`,
    /// least at `lambda = sum_d v_d / sum_d E x_d^2`, which lies in `[0, 1]`
    /// because `E x_d^2 = theta_d^2 + v_d`. `lambda` is its plug-in. The plug-in
    /// ratio exceeds 1 only where the window cannot tell its variances from the
    /// identity's within their sampling error, and 1 is then the minimiser's own
    /// bound. The shrinkage is in log variance, the scale of both the stability
    /// test's error and the metric's effect on the sampler (the condition number
    /// of the metric-scaled posterior), so a coordinate of small variance is never
    /// widened by the noise of a large one. A short or noisy window keeps a metric
    /// near the identity, the target of a whitened posterior, and the intensity
    /// vanishes like `1/ESS` once the windows resolve a departure from it.
    fn identity_shrinkage(&self) -> f64 {
        let mut risk = 0.0;
        let mut spread = 0.0;
        for d in 0..self.log_variance.len() {
            risk += self.log_variance_error(d);
            spread += self.log_variance[d] * self.log_variance[d];
        }
        if risk >= spread { 1.0 } else { risk / spread }
    }

    fn largest_variance_change(&self, earlier: &Self) -> VarianceChange {
        let mut largest = VarianceChange {
            z: 0.0,
            coordinate: 0,
            grew: false,
        };
        for d in 0..self.log_variance.len() {
            let delta = self.log_variance[d] - earlier.log_variance[d];
            let error = (self.log_variance_error(d) + earlier.log_variance_error(d)).sqrt();
            let z = if delta.is_nan() {
                f64::INFINITY
            } else {
                delta.abs() / error
            };
            if !(z <= largest.z) {
                largest = VarianceChange {
                    z,
                    coordinate: d,
                    grew: delta > 0.0,
                };
            }
        }
        largest
    }
}

/// Distance of a window's mean acceptance statistic from the mean a settled
/// dual averaging produces over it, `target - settled_deficit / n` for `n`
/// transitions, in standard errors of that mean.
fn acceptance_z<'a, S: ToPrimitive + 'a>(
    windows: impl Iterator<Item = &'a [S]>,
    target: f64,
    settled_deficit: f64,
) -> f64 {
    let values: Vec<f64> = windows
        .flat_map(|window| {
            window
                .iter()
                .map(|accept| accept.to_f64().expect("acceptance is representable as f64"))
        })
        .collect();
    let n = values.len() as f64;
    let mean = values.iter().sum::<f64>() / n;
    let variance = values.iter().map(|a| (a - mean) * (a - mean)).sum::<f64>() / (n - 1.0);
    let error = (variance / n).sqrt();
    let gap = (mean - (target - settled_deficit / n)).abs();
    if error > 0.0 {
        gap / error
    } else if gap == 0.0 {
        0.0
    } else {
        f64::INFINITY
    }
}

/// Boundary for the largest of `d = simultaneous` standardized statistics after
/// `n = transitions` warmup transitions: `b = sqrt(2 ln d + 2 ln ln n)`.
///
/// Derivation. Under stationarity each statistic is approximately `N(0, 1)`,
/// with Gaussian tail `P(|Z| > b) <= sqrt(2/pi) exp(-b^2/2) / b`. The union bound
/// over the `d` statistics, together with `exp(-b^2/2) = 1 / (d ln n)` at this
/// `b`, gives
///
/// `P(max_i |Z_i| > b) <= sqrt(2/pi) / (b ln n)`.
///
/// So a stationary window fails with probability of order `1 / (b ln n)`. That
/// probability shrinks as the windows double. The chance of still warming up at
/// window `k` is a product of shrinking factors, which falls faster than the
/// window length `2^k` grows, so the expected warmup is finite.
///
/// A real departure `delta` enters its statistic as `delta * sqrt(ESS)`. That
/// grows like `sqrt(n)` while `b` grows only like `sqrt(ln ln n)`, so a
/// persistent departure still crosses the boundary.
///
/// No term is tuned: `d` is how many statistics the window tests and `n` is the
/// warmup already spent. Every window has at least four transitions, so
/// `ln ln n > 0`.
fn stationarity_boundary(simultaneous: usize, transitions: usize) -> f64 {
    (2.0 * (simultaneous as f64).ln() + 2.0 * (transitions as f64).ln().ln()).sqrt()
}

/// The metric one warmup window's draws support: the pooled within-chain
/// covariance shrunk toward the identity with intensity `shrinkage`, floored at
/// the configured jitter. Each variance `s_d` becomes `s_d^(1 - shrinkage)`, the
/// shrinkage of `ln s_d` toward `ln 1 = 0`; a dense metric keeps a
/// `1 - shrinkage` share of each correlation between those variances. `None`
/// keeps the current metric, when adaptation is off or a dense factorization
/// fails.
fn pooled_metric<S: Float + FromPrimitive>(
    windows: &[&Array2<S>],
    config: &NUTSMassMatrixConfig,
    shrinkage: f64,
) -> Option<MassMatrix<S>> {
    let dim = windows.first()?.ncols();
    let dense = match config.adaptation {
        MassMatrixAdaptation::None => return None,
        MassMatrixAdaptation::Diagonal => false,
        MassMatrixAdaptation::Dense => true,
    };
    let dof: usize = windows
        .iter()
        .map(|draws| draws.nrows().saturating_sub(1))
        .sum();
    if dof == 0 {
        return None;
    }
    let n_denom = S::from_usize(dof)?;
    let kept = S::from_f64(1.0 - shrinkage)?;
    let jitter = metric_jitter::<S>(config)?;
    let mut sums = vec![S::zero(); if dense { dim * dim } else { dim }];
    let mut centered = vec![S::zero(); dim];
    for draws in windows {
        let len = S::from_usize(draws.nrows())?;
        let means: Vec<S> = (0..dim)
            .map(|d| draws.column(d).iter().fold(S::zero(), |acc, &x| acc + x) / len)
            .collect();
        for row in draws.rows() {
            for d in 0..dim {
                centered[d] = row[d] - means[d];
            }
            if dense {
                for i in 0..dim {
                    for j in i..dim {
                        sums[i * dim + j] = sums[i * dim + j] + centered[i] * centered[j];
                    }
                }
            } else {
                for d in 0..dim {
                    sums[d] = sums[d] + centered[d] * centered[d];
                }
            }
        }
    }
    // `s^(1 - shrinkage)`, read as `s^0 = 1` at full shrinkage whatever `s` is.
    let shrunk = |raw: S| {
        if kept == S::zero() {
            S::one()
        } else {
            (kept * raw.ln()).exp()
        }
    };
    if dense {
        let raw_variance: Vec<S> = (0..dim).map(|d| sums[d * dim + d] / n_denom).collect();
        let variance: Vec<S> = raw_variance.iter().map(|&raw| shrunk(raw)).collect();
        for i in 0..dim {
            for j in i..dim {
                let raw = sums[i * dim + j] / n_denom;
                let v = if i == j {
                    variance[i].max(jitter)
                } else if raw == S::zero() {
                    // A coordinate no chain moved in covaries with nothing.
                    S::zero()
                } else {
                    let correlation = raw / (raw_variance[i] * raw_variance[j]).sqrt();
                    kept * correlation * (variance[i] * variance[j]).sqrt()
                };
                sums[i * dim + j] = v;
                sums[j * dim + i] = v;
            }
        }
        MassMatrix::dense_from_cov(sums, dim, jitter)
    } else {
        let var = sums
            .into_iter()
            .map(|sum| shrunk(sum / n_denom).max(jitter))
            .collect();
        Some(MassMatrix::diagonal_from_var(var, jitter))
    }
}

/// The configured jitter, floored where a metric inverse stays representable.
fn metric_jitter<S: FromPrimitive>(config: &NUTSMassMatrixConfig) -> Option<S> {
    S::from_f64(config.jitter.max(1e-10))
}

fn kinetic_energy<V: EuclideanVector>(mass: &MassMatrix<V::Scalar>, mom: &V) -> V::Scalar
where
    V::Scalar: Float + FromPrimitive,
{
    let mut p = vec![V::Scalar::zero(); mom.len()];
    mom.write_to_slice(&mut p);
    mass.kinetic(&p)
}

fn apply_inv_mass<V: EuclideanVector>(mass: &MassMatrix<V::Scalar>, input: &V, out: &mut V)
where
    V::Scalar: Float + FromPrimitive,
{
    let mut p = vec![V::Scalar::zero(); input.len()];
    let mut v = vec![V::Scalar::zero(); input.len()];
    input.write_to_slice(&mut p);
    mass.inv_mul(&p, &mut v);
    out.read_from_slice(&v);
}

fn maybe_update_mass_matrix<S: Float + FromPrimitive>(
    current: &MassMatrix<S>,
    warmup: &MassMatrixWarmup<S>,
) -> Option<MassMatrix<S>> {
    let n = warmup.running.n;
    if n < 5 {
        return None;
    }
    let n_denom = S::from_usize(n - 1).unwrap();
    let reg = S::from_f64(warmup.config.regularize).unwrap();
    let one_minus_reg = S::one() - reg;
    let jitter = metric_jitter::<S>(&warmup.config).unwrap();
    match warmup.config.adaptation {
        MassMatrixAdaptation::None => None,
        MassMatrixAdaptation::Diagonal => {
            let mut var = vec![S::zero(); warmup.running.dim];
            for (i, vi) in var.iter_mut().enumerate().take(warmup.running.dim) {
                let raw = warmup.running.m2_diag[i] / n_denom;
                *vi = (one_minus_reg * raw + reg).max(jitter);
            }
            Some(MassMatrix::diagonal_from_var(var, jitter))
        }
        MassMatrixAdaptation::Dense => {
            let dim = warmup.running.dim;
            let Some(m2_dense) = warmup.running.m2_dense.as_ref() else {
                return None;
            };
            let mut cov = vec![S::zero(); dim * dim];
            for i in 0..dim {
                for j in i..dim {
                    let idx = i * dim + j;
                    let raw = m2_dense[idx] / n_denom;
                    let v = if i == j {
                        (one_minus_reg * raw + reg).max(jitter)
                    } else {
                        one_minus_reg * raw
                    };
                    cov[idx] = v;
                    cov[j * dim + i] = v;
                }
            }
            MassMatrix::dense_from_cov(cov, dim, jitter).or_else(|| match current {
                MassMatrix::Diagonal { .. } | MassMatrix::Dense { .. } => None,
                MassMatrix::Identity { dim } => {
                    Some(MassMatrix::diagonal_from_var(vec![S::one(); *dim], jitter))
                }
            })
        }
    }
}

fn all_real_vec<V: EuclideanVector>(v: &V) -> bool
where
    V::Scalar: Float,
{
    let mut scratch = vec![V::Scalar::zero(); v.len()];
    v.write_to_slice(&mut scratch);
    scratch.iter().all(|x: &V::Scalar| x.is_finite())
}

#[cfg(test)]
pub(crate) fn find_reasonable_epsilon<V, Target>(
    position: &V,
    mom: &V,
    gradient_target: &Target,
) -> V::Scalar
where
    V: EuclideanVector,
    V::Scalar: Float + FromPrimitive,
    Target: HamiltonianTarget<V> + Sync,
    StandardNormal: RandDistribution<V::Scalar>,
    StandardUniform: RandDistribution<V::Scalar>,
{
    let mass_matrix = MassMatrix::identity(position.len());
    find_reasonable_epsilon_with_mass(position, mom, gradient_target, &mass_matrix)
}

fn find_reasonable_epsilon_with_mass<V, Target>(
    position: &V,
    mom: &V,
    gradient_target: &Target,
    mass_matrix: &MassMatrix<V::Scalar>,
) -> V::Scalar
where
    V: EuclideanVector,
    V::Scalar: Float + FromPrimitive,
    Target: HamiltonianTarget<V> + Sync,
    StandardNormal: RandDistribution<V::Scalar>,
    StandardUniform: RandDistribution<V::Scalar>,
{
    let mut epsilon = V::Scalar::one();
    let half = V::Scalar::from_f64(0.5).unwrap();

    let mut grad = position.zeros_like();
    let ulogp = gradient_target.logp_and_grad(position, &mut grad);

    let mut position_prime = position.clone();
    let mut mom_prime = mom.clone();
    let mut grad_prime = grad.clone();
    let mut ulogp_prime = leapfrog_with_mass(
        &mut position_prime,
        &mut mom_prime,
        &mut grad_prime,
        epsilon,
        gradient_target,
        mass_matrix,
    );
    let mut k = V::Scalar::one();

    while !ulogp_prime.is_finite() || !all_real_vec(&grad_prime) {
        k = k * half;
        assert!(
            k > V::Scalar::zero(),
            "no leapfrog step from the current position reaches a finite log density and gradient"
        );
        position_prime.assign(position);
        mom_prime.assign(mom);
        grad_prime.assign(&grad);
        ulogp_prime = leapfrog_with_mass(
            &mut position_prime,
            &mut mom_prime,
            &mut grad_prime,
            epsilon * k,
            gradient_target,
            mass_matrix,
        );
    }

    epsilon = half * k * epsilon;
    let log_accept_prob = ulogp_prime
        - ulogp
        - (kinetic_energy(mass_matrix, &mom_prime) - kinetic_energy(mass_matrix, mom));
    let mut log_accept_prob = log_accept_prob;

    let a = if log_accept_prob > half.ln() {
        V::Scalar::one()
    } else {
        -V::Scalar::one()
    };

    while a * log_accept_prob > -a * V::Scalar::from_f64(2.0).unwrap().ln() {
        epsilon = epsilon * V::Scalar::from_f64(2.0).unwrap().powf(a);
        position_prime.assign(position);
        mom_prime.assign(mom);
        grad_prime.assign(&grad);
        ulogp_prime = leapfrog_with_mass(
            &mut position_prime,
            &mut mom_prime,
            &mut grad_prime,
            epsilon,
            gradient_target,
            mass_matrix,
        );
        log_accept_prob = ulogp_prime
            - ulogp
            - (kinetic_energy(mass_matrix, &mom_prime) - kinetic_energy(mass_matrix, mom));
    }

    epsilon
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn build_tree_with_mass<V, Target>(
    position: V,
    mom: V,
    grad: V,
    logu: V::Scalar,
    v: i8,
    j: usize,
    epsilon: V::Scalar,
    gradient_target: &Target,
    mass_matrix: &MassMatrix<V::Scalar>,
    joint_0: V::Scalar,
    rng: &mut SmallRng,
) -> (
    V,
    V,
    V,
    V,
    V,
    V,
    V,
    V,
    V::Scalar,
    usize,
    bool,
    V::Scalar,
    usize,
)
where
    V: EuclideanVector,
    V::Scalar: Float + FromPrimitive,
    Target: HamiltonianTarget<V> + Sync,
{
    if j == 0 {
        let mut position_prime = position.clone();
        let mut mom_prime = mom.clone();
        let mut grad_prime = grad.clone();
        let logp_prime = leapfrog_with_mass(
            &mut position_prime,
            &mut mom_prime,
            &mut grad_prime,
            V::Scalar::from_i64(v as i64).unwrap() * epsilon,
            gradient_target,
            mass_matrix,
        );
        let joint = logp_prime - kinetic_energy(mass_matrix, &mom_prime);
        let n_prime = (logu < joint) as usize;
        let s_prime = (logu - V::Scalar::from_f64(1000.0).unwrap()) < joint;
        let position_minus = position_prime.clone();
        let position_plus = position_prime.clone();
        let mom_minus = mom_prime.clone();
        let mom_plus = mom_prime.clone();
        let grad_minus = grad_prime.clone();
        let grad_plus = grad_prime.clone();
        let ratio = (joint - joint_0).exp();
        // `min` would turn a NaN density into certain acceptance, and dual averaging
        // would lengthen the step that left the target's support.
        let alpha_prime = if ratio.is_nan() {
            V::Scalar::zero()
        } else {
            ratio.min(V::Scalar::one())
        };
        let n_alpha_prime = 1_usize;
        (
            position_minus,
            mom_minus,
            grad_minus,
            position_plus,
            mom_plus,
            grad_plus,
            position_prime,
            grad_prime,
            logp_prime,
            n_prime,
            s_prime,
            alpha_prime,
            n_alpha_prime,
        )
    } else {
        let (
            mut position_minus,
            mut mom_minus,
            mut grad_minus,
            mut position_plus,
            mut mom_plus,
            mut grad_plus,
            mut position_prime,
            mut grad_prime,
            mut logp_prime,
            mut n_prime,
            mut s_prime,
            mut alpha_prime,
            mut n_alpha_prime,
        ) = build_tree_with_mass(
            position,
            mom,
            grad,
            logu,
            v,
            j - 1,
            epsilon,
            gradient_target,
            mass_matrix,
            joint_0,
            rng,
        );
        if s_prime {
            let (
                position_minus_2,
                mom_minus_2,
                grad_minus_2,
                position_plus_2,
                mom_plus_2,
                grad_plus_2,
                position_prime_2,
                grad_prime_2,
                logp_prime_2,
                n_prime_2,
                s_prime_2,
                alpha_prime_2,
                n_alpha_prime_2,
            ) = if v == -1 {
                build_tree_with_mass(
                    position_minus.clone(),
                    mom_minus.clone(),
                    grad_minus.clone(),
                    logu,
                    v,
                    j - 1,
                    epsilon,
                    gradient_target,
                    mass_matrix,
                    joint_0,
                    rng,
                )
            } else {
                build_tree_with_mass(
                    position_plus.clone(),
                    mom_plus.clone(),
                    grad_plus.clone(),
                    logu,
                    v,
                    j - 1,
                    epsilon,
                    gradient_target,
                    mass_matrix,
                    joint_0,
                    rng,
                )
            };
            if v == -1 {
                position_minus = position_minus_2;
                mom_minus = mom_minus_2;
                grad_minus = grad_minus_2;
            } else {
                position_plus = position_plus_2;
                mom_plus = mom_plus_2;
                grad_plus = grad_plus_2;
            }

            let u_build_tree: f64 = rng.random();
            if u_build_tree < (n_prime_2 as f64 / (n_prime + n_prime_2).max(1) as f64) {
                position_prime = position_prime_2;
                grad_prime = grad_prime_2;
                logp_prime = logp_prime_2;
            }

            n_prime += n_prime_2;

            s_prime = s_prime
                && s_prime_2
                && no_u_turn(
                    &position_minus,
                    &position_plus,
                    &mom_minus,
                    &mom_plus,
                );
            alpha_prime = alpha_prime + alpha_prime_2;
            n_alpha_prime += n_alpha_prime_2;
        }
        (
            position_minus,
            mom_minus,
            grad_minus,
            position_plus,
            mom_plus,
            grad_plus,
            position_prime,
            grad_prime,
            logp_prime,
            n_prime,
            s_prime,
            alpha_prime,
            n_alpha_prime,
        )
    }
}

/// Whether the trajectory between two endpoints still moves apart at both ends,
/// `(q+ - q-) . p >= 0` for either end's momentum.
///
/// This is the change of the squared distance in the metric `M`, since the velocity
/// is `M^-1 p`, so it does not depend on the units of the coordinates. Every
/// subtree must face the same test as the whole tree: the draws keep the target
/// distribution only if a trajectory grown from any of its states would have
/// stopped at the same subtrees.
fn no_u_turn<V>(position_minus: &V, position_plus: &V, mom_minus: &V, mom_plus: &V) -> bool
where
    V: EuclideanVector,
    V::Scalar: Float,
{
    let mut diff = position_plus.clone();
    diff.sub_assign(position_minus);
    diff.dot(mom_minus) >= V::Scalar::zero() && diff.dot(mom_plus) >= V::Scalar::zero()
}

fn leapfrog_with_mass<V, Target>(
    position: &mut V,
    momentum: &mut V,
    grad: &mut V,
    epsilon: V::Scalar,
    gradient_target: &Target,
    mass_matrix: &MassMatrix<V::Scalar>,
) -> V::Scalar
where
    V: EuclideanVector,
    V::Scalar: Float + FromPrimitive,
    Target: HamiltonianTarget<V>,
{
    // Match original operation order: grad * epsilon * 0.5 (not grad * (0.5 * epsilon))
    let half = V::Scalar::from_f64(0.5).unwrap();
    momentum.add_scaled_assign(grad, epsilon * half);
    let mut velocity = momentum.zeros_like();
    apply_inv_mass(mass_matrix, momentum, &mut velocity);
    position.add_scaled_assign(&velocity, epsilon);
    let logp = gradient_target.logp_and_grad(position, grad);
    momentum.add_scaled_assign(grad, epsilon * half);
    logp
}

#[cfg(test)]
mod tests {
    use super::{
        AdaptiveWarmupError, GenericNUTS, GenericNUTSChain, MassMatrix, MassMatrixAdaptation,
        MassMatrixWarmup, MixingTargets, NUTSMassMatrixConfig, WindowMoments, maybe_update_mass_matrix,
        pooled_metric, stationarity_boundary,
    };
    use crate::generic_hmc::HamiltonianTarget;
    use crate::stats::split_rhat_mean_ess;
    use ndarray::{Array1, Array2, Array3};
    use rand::rngs::SmallRng;
    use rand::{Rng, SeedableRng};
    use rand_distr::StandardNormal;

    struct UnitGaussian;

    impl HamiltonianTarget<Array1<f64>> for UnitGaussian {
        fn logp_and_grad(&self, position: &Array1<f64>, grad: &mut Array1<f64>) -> f64 {
            grad.assign(&position.mapv(|x| -x));
            -0.5 * position.dot(position)
        }
    }

    /// Independent centred Gaussians with standard deviations `sd`.
    #[derive(Clone)]
    struct Scaled {
        sd: Vec<f64>,
    }

    impl HamiltonianTarget<Array1<f64>> for Scaled {
        fn logp_and_grad(&self, position: &Array1<f64>, grad: &mut Array1<f64>) -> f64 {
            let mut logp = 0.0;
            for (i, sd) in self.sd.iter().enumerate() {
                let z = position[i] / sd;
                grad[i] = -z / sd;
                logp -= 0.5 * z * z;
            }
            logp
        }
    }

    /// The density `(1 - x^2)^3` on (-1, 1). Its logarithm is NaN outside.
    struct Bounded;

    impl HamiltonianTarget<Array1<f64>> for Bounded {
        fn logp_and_grad(&self, position: &Array1<f64>, grad: &mut Array1<f64>) -> f64 {
            let inside = 1.0 - position[0] * position[0];
            grad[0] = -6.0 * position[0] / inside;
            3.0 * inside.ln()
        }
    }

    /// Equal mixture of N(-center, 1) and N(center, 1) on the line.
    struct TwoModes {
        center: f64,
    }

    impl HamiltonianTarget<Array1<f64>> for TwoModes {
        fn logp_and_grad(&self, position: &Array1<f64>, grad: &mut Array1<f64>) -> f64 {
            let x = position[0];
            let y = self.center * x;
            let log_cosh = y.abs() + (-2.0 * y.abs()).exp().ln_1p() - std::f64::consts::LN_2;
            grad[0] = -x + self.center * y.tanh();
            -0.5 * (x * x + self.center * self.center) + log_cosh
        }
    }

    #[test]
    fn open_warmup_ends_on_a_unit_gaussian_and_samples_it() {
        let initial = vec![Array1::from_elem(4, 2.0), Array1::from_elem(4, -2.0)];
        let mut sampler = GenericNUTS::new_with_mass_matrix(
            UnitGaussian,
            initial,
            0.9,
            NUTSMassMatrixConfig::default(),
        )
        .set_seed(7);
        let (sample, _, warmup) = sampler
            .run_adaptive(
                400,
                MixingTargets {
                    max_rhat: 1.1,
                    min_ess: 100.0,
                },
            )
            .expect("a unit Gaussian warms up");
        assert_eq!(sample.dim(), (2, 400, 4));
        // The metric test compares a window with its predecessor.
        assert!(warmup.windows >= 2, "{warmup:?}");
        let draws = sample
            .into_shape_with_order((800, 4))
            .expect("chains flatten into one draw matrix");
        for d in 0..4 {
            let column = draws.column(d);
            let mean = column.mean().expect("non-empty column");
            let var = column.var(1.0);
            assert!(mean.abs() < 0.3, "coordinate {d} mean {mean}");
            assert!((var - 1.0).abs() < 0.35, "coordinate {d} variance {var}");
        }
    }

    /// The deficit the step test allows for is dual averaging's own identity:
    /// after every window, `(m + t0) h_m` equals the running sum of
    /// `target - alpha_i` and `gamma (mu - ln eps_m) (m + t0) / sqrt(m)`, to the
    /// recursion's rounding (recursive summation's `(m + t0) eps sum |term|`, twice
    /// for the two roundings of each update).
    #[test]
    fn settled_acceptance_deficit_rests_on_the_dual_averaging_identity() {
        let target = 0.99;
        let mut sampler = GenericNUTS::new_with_mass_matrix(
            UnitGaussian,
            vec![Array1::from_elem(4, 0.5)],
            target,
            NUTSMassMatrixConfig::default(),
        )
        .set_seed(3263);
        let chain = &mut sampler.chains[0];
        chain.begin_open_warmup();
        let (mut sum, mut magnitude) = (0.0_f64, 0.0_f64);
        let mut len = 4;
        for _ in 0..8 {
            let (_, accept) = chain.warmup_window(len);
            for alpha in accept {
                sum += target - alpha;
                magnitude += (target - alpha).abs();
            }
            let m = chain.m as f64;
            let t0 = chain.t_0 as f64;
            let running = (m + t0) * chain.h_bar;
            let epsilon = chain.epsilon.expect("a warming chain has a step size");
            let from_step = chain.gamma * (chain.mu - epsilon.ln()) * (m + t0) / m.sqrt();
            let bar = 4.0 * (m + t0) * f64::EPSILON * magnitude.max(1.0);
            assert!(
                (running - sum).abs() <= bar,
                "m={m}: (m + t0) h = {running}, sum {sum}"
            );
            assert!(
                (from_step - running).abs() <= bar,
                "m={m}: step form {from_step}, running sum {running}"
            );
            len *= 2;
        }
    }

    /// Targets near 1 concentrate the acceptance statistic, so a window mean
    /// compared with the target alone never came within its standard error and
    /// the open warmup doubled its windows without end (gam#3263: 0.98 and 0.99
    /// ran past 60M gradients on a 4-D unit Gaussian). Allowing for dual
    /// averaging's own deficit, both end, and the draws recover the target's
    /// mean and variance within 5 Monte Carlo standard errors per coordinate
    /// (a false alarm below 1e-6 each), with the error of the variance taken
    /// from the effective sample size of the squared draws.
    #[test]
    fn open_warmup_ends_at_high_target_acceptance_and_samples_the_target() {
        for (target, seed) in [(0.98, 31), (0.99, 32)] {
            let initial = vec![Array1::from_elem(4, 1.0), Array1::from_elem(4, -1.0)];
            let mut sampler = GenericNUTS::new_with_mass_matrix(
                UnitGaussian,
                initial,
                target,
                NUTSMassMatrixConfig::default(),
            )
            .set_seed(seed);
            let (sample, _, warmup) = sampler
                .run_adaptive(
                    400,
                    MixingTargets {
                        max_rhat: 1.1,
                        min_ess: 100.0,
                    },
                )
                .expect("a unit Gaussian warms up at a high target");
            let squared = sample.mapv(|x| x * x);
            let (_, ess) = split_rhat_mean_ess(sample.view());
            let (_, ess_squared) = split_rhat_mean_ess(squared.view());
            let n = (sample.dim().0 * sample.dim().1) as f64;
            for d in 0..4 {
                let mean = sample.slice(ndarray::s![.., .., d]).sum() / n;
                let second = squared.slice(ndarray::s![.., .., d]).sum() / n;
                assert!(
                    mean.abs() <= 5.0 / ess[d].sqrt(),
                    "target {target}, {warmup:?}: coordinate {d} mean {mean}, ESS {}",
                    ess[d]
                );
                assert!(
                    (second - 1.0).abs() <= 5.0 * (2.0 / ess_squared[d]).sqrt(),
                    "target {target}, {warmup:?}: coordinate {d} second moment {second}, ESS {}",
                    ess_squared[d]
                );
            }
        }
    }

    #[test]
    fn open_warmup_refuses_chains_held_in_separate_modes() {
        // The refusal needs both chains to stay in their own mode through warmup.
        // They cross by a leapfrog jump, not over the barrier: an early
        // dual-averaging step near 2 sqrt(c) mode widths carries typical states of
        // one mode onto the other in a single step, so the chance falls only
        // polynomially in the separation c. Summed over the steps that 5000
        // warmups visited, that one-step chance predicts crossings on 7.9% of seeds
        // at c = 8 (29 of 500 crossed), 0.6% at 32 and 1.7e-7 at 2048. 2048 is the
        // smallest doubling of 8 below the 1e-6 false-alarm level of the other
        // tests here, and none of 500 seeds crossed at it.
        let center = 2048.0;
        let initial = vec![Array1::from_elem(1, -center), Array1::from_elem(1, center)];
        let mut sampler = GenericNUTS::new_with_mass_matrix(
            TwoModes { center },
            initial,
            0.9,
            NUTSMassMatrixConfig::default(),
        )
        .set_seed(11);
        match sampler.run_adaptive(
            100,
            MixingTargets {
                max_rhat: 1.1,
                min_ess: 100.0,
            },
        ) {
            Err(AdaptiveWarmupError::ChainsDisagree { .. }) => {}
            other => panic!("expected the separated chains to be refused, got {other:?}"),
        }
    }

    #[test]
    fn pooled_metric_centres_each_chain_on_its_own_mean() {
        let low =
            Array2::from_shape_vec((4, 1), vec![-11.0_f64, -9.0, -11.0, -9.0]).expect("4x1 draws");
        let high =
            Array2::from_shape_vec((4, 1), vec![9.0_f64, 11.0, 9.0, 11.0]).expect("4x1 draws");
        match pooled_metric(&[&low, &high], &NUTSMassMatrixConfig::default(), 0.0) {
            // Each chain deviates by 1 from its own mean: 8 squares over 6 degrees
            // of freedom, whatever the distance between the chains.
            Some(MassMatrix::Diagonal { inv, .. }) => {
                assert!((inv[0] - 8.0 / 6.0).abs() < 1e-12);
            }
            _ => panic!("expected a diagonal metric"),
        }
    }

    /// The intensity is the plug-in James-Stein ratio wherever that ratio is
    /// below one, and vanishes like `1/ESS` as the window resolves variances
    /// away from the identity's: no hand-set weight survives a resolved window.
    #[test]
    fn identity_shrinkage_is_the_james_stein_ratio_and_vanishes_as_the_window_resolves() {
        let log_variance = vec![4.0_f64.ln(), 0.25_f64.ln()];
        let spread: f64 = log_variance.iter().map(|x| x * x).sum();
        let mut previous = f64::INFINITY;
        for ess in [1e1, 1e2, 1e4, 1e6] {
            let moments = WindowMoments {
                log_variance: log_variance.clone(),
                min_within_ess: ess,
                log_variance_error: vec![2.0 / ess; 2],
                max_rhat: 1.0,
                min_ess: ess,
            };
            let lambda = moments.identity_shrinkage();
            let expected = (2.0 * 2.0 / ess / spread).min(1.0);
            assert!(
                (lambda - expected).abs() <= 4.0 * f64::EPSILON * expected,
                "ESS {ess}: intensity {lambda}, James-Stein ratio {expected}"
            );
            assert!(
                lambda < previous,
                "ESS {ess}: intensity {lambda} did not fall"
            );
            previous = lambda;
        }
    }

    /// A window whose variances sit within their sampling error of the
    /// identity's keeps the identity metric exactly.
    #[test]
    fn identity_shrinkage_keeps_the_identity_when_the_window_cannot_resolve_a_departure() {
        let moments = WindowMoments {
            log_variance: vec![1.1_f64.ln(), 0.9_f64.ln()],
            min_within_ess: 8.0,
            log_variance_error: vec![2.0 / 8.0; 2],
            max_rhat: 1.0,
            min_ess: 8.0,
        };
        assert_eq!(moments.identity_shrinkage(), 1.0);
        let low = Array2::from_shape_vec((4, 2), vec![0.5, -1.0, 1.5, 0.0, 0.5, -2.0, 1.5, 1.0])
            .expect("4x2 draws");
        match pooled_metric(&[&low], &NUTSMassMatrixConfig::default(), 1.0) {
            Some(MassMatrix::Diagonal { sqrt, .. }) => assert_eq!(sqrt, vec![1.0, 1.0]),
            _ => panic!("expected a diagonal metric"),
        }
    }

    /// Independent draws from N(0, diag(100, 0.01)), 2 chains of 5000: the
    /// window's metric recovers both variances to within 5 of its own log
    /// sampling errors (`sqrt(2/ESS)` for Gaussian draws; a false alarm below
    /// 1e-6 per coordinate) plus the shrinkage's own pull `lambda |ln s_d|`. A
    /// fixed weight `r` toward the identity would hold the 0.01 coordinate at
    /// `r + (1 - r) 0.01`, which for the fixed weights gam#3263 replaces
    /// (0.10-0.18) is 11-19 times too wide, a log error of 2.4-2.9.
    #[test]
    fn window_metric_recovers_variances_far_from_the_identity() {
        let (chains, len) = (2, 5000);
        let variance = [100.0_f64, 0.01];
        let mut rng = SmallRng::seed_from_u64(3263);
        let sample = Array3::from_shape_fn((chains, len, 2), |(_, _, d)| {
            let z: f64 = rng.sample(StandardNormal);
            z * variance[d].sqrt()
        });
        let moments = WindowMoments::from_sample(sample.view()).expect("finite diagnostics");
        let lambda = moments.identity_shrinkage();
        let windows: Vec<Array2<f64>> = (0..chains)
            .map(|c| sample.index_axis(ndarray::Axis(0), c).to_owned())
            .collect();
        let views: Vec<&Array2<f64>> = windows.iter().collect();
        match pooled_metric(&views, &NUTSMassMatrixConfig::default(), lambda) {
            Some(MassMatrix::Diagonal { inv, .. }) => {
                for d in 0..2 {
                    let error = (inv[d] / variance[d]).ln().abs();
                    let bar = 5.0 * moments.log_variance_error(d).sqrt()
                        + lambda * moments.log_variance[d].abs();
                    assert!(
                        error <= bar,
                        "coordinate {d}: metric {} for variance {}, log error {error} over {bar}",
                        inv[d],
                        variance[d]
                    );
                }
            }
            _ => panic!("expected a diagonal metric"),
        }
    }

    #[test]
    fn stationarity_boundary_grows_with_statistics_and_transitions() {
        assert!(stationarity_boundary(1, 4) > 0.0);
        assert!(stationarity_boundary(10, 1000) > stationarity_boundary(1, 1000));
        assert!(stationarity_boundary(1, 1_000_000) > stationarity_boundary(1, 1000));
    }

    #[test]
    fn diagonal_mass_matrix_kinetic_and_inv_mul_are_consistent() {
        let mass = MassMatrix::diagonal_from_var(vec![4.0_f64, 9.0_f64], 1e-12);
        let p = [2.0_f64, 3.0_f64];
        let ke = mass.kinetic(&p);
        // The inverse mass is the variance: 0.5 * (4 * 2^2 + 9 * 3^2) = 48.5.
        assert!((ke - 48.5).abs() < 1e-12);

        let mut out = [0.0_f64; 2];
        mass.inv_mul(&p, &mut out);
        assert!((out[0] - 8.0).abs() < 1e-12);
        assert!((out[1] - 27.0).abs() < 1e-12);
    }

    /// Hamiltonian dynamics whiten a Gaussian when the inverse mass is its
    /// covariance: on N(0, diag(sd^2)) with the metric its variances give, one
    /// leapfrog step from `x = sd z`, `p = p_z / sd` is the unit Gaussian step
    /// from `(z, p_z)` under the identity metric, coordinate by coordinate. With
    /// the variance as the mass instead (this module before gam#3263) the step
    /// moves a coordinate of spread `sd` at frequency `1/sd^2`, squaring the
    /// anisotropy the metric exists to remove.
    #[test]
    fn adapted_metric_whitens_the_leapfrog() {
        struct Scaled(Vec<f64>);
        impl HamiltonianTarget<Array1<f64>> for Scaled {
            fn logp_and_grad(&self, position: &Array1<f64>, grad: &mut Array1<f64>) -> f64 {
                let mut logp = 0.0;
                for d in 0..self.0.len() {
                    let z = position[d] / self.0[d];
                    grad[d] = -z / self.0[d];
                    logp -= 0.5 * z * z;
                }
                logp
            }
        }
        let sd = vec![4.0_f64, 0.25];
        let variance: Vec<f64> = sd.iter().map(|s| s * s).collect();
        let metric = MassMatrix::diagonal_from_var(variance, 0.0);
        let (z, p_z, epsilon) = ([0.7_f64, -1.3], [0.4_f64, 1.1], 0.9);
        let mut x = Array1::from_iter((0..2).map(|d| sd[d] * z[d]));
        let mut p = Array1::from_iter((0..2).map(|d| p_z[d] / sd[d]));
        let mut grad = Array1::zeros(2);
        Scaled(sd.clone()).logp_and_grad(&x, &mut grad);
        super::leapfrog_with_mass(
            &mut x,
            &mut p,
            &mut grad,
            epsilon,
            &Scaled(sd.clone()),
            &metric,
        );
        let mut zw = Array1::from_vec(z.to_vec());
        let mut pw = Array1::from_vec(p_z.to_vec());
        let mut gw = zw.mapv(|v: f64| -v);
        super::leapfrog_with_mass(
            &mut zw,
            &mut pw,
            &mut gw,
            epsilon,
            &UnitGaussian,
            &MassMatrix::identity(2),
        );
        for d in 0..2 {
            let bar = 8.0 * f64::EPSILON * (1.0 + zw[d].abs() + pw[d].abs());
            assert!(
                (x[d] / sd[d] - zw[d]).abs() <= bar,
                "coordinate {d}: position {} against {}",
                x[d] / sd[d],
                zw[d]
            );
            assert!(
                (p[d] * sd[d] - pw[d]).abs() <= bar,
                "coordinate {d}: momentum {} against {}",
                p[d] * sd[d],
                pw[d]
            );
        }
    }

    #[test]
    fn dense_mass_matrix_inverse_matches_identity_action() {
        let cov = vec![
            2.0_f64, 0.3_f64, //
            0.3_f64, 1.0_f64,
        ];
        let mass = MassMatrix::dense_from_cov(cov, 2, 1e-12).expect("dense mass matrix");
        let p = [0.7_f64, -1.1_f64];
        let mut out = [0.0_f64; 2];
        mass.inv_mul(&p, &mut out);

        // For SPD matrix, p' M^{-1} p must be positive.
        let quad = p[0] * out[0] + p[1] * out[1];
        assert!(quad > 0.0);
    }

    #[test]
    fn warmup_diagonal_update_produces_positive_variances() {
        let cfg = NUTSMassMatrixConfig {
            adaptation: MassMatrixAdaptation::Diagonal,
            start_buffer: 1,
            end_buffer: 1,
            initial_window: 4,
            regularize: 0.05,
            jitter: 1e-6,
            dense_max_dim: 75,
        };
        let mut warmup = MassMatrixWarmup::new(2, cfg, false);
        let current = MassMatrix::identity(2);
        for x in [
            [-2.0_f64, 1.0_f64],
            [-1.0, 0.0],
            [0.0, 1.0],
            [2.0, -1.0],
            [1.0, 0.5],
        ] {
            warmup.running.update(&x);
        }
        let updated = maybe_update_mass_matrix(&current, &warmup).expect("updated mass");
        match updated {
            MassMatrix::Diagonal { inv, sqrt } => {
                for i in 0..2 {
                    assert!(inv[i].is_finite() && inv[i] > 0.0);
                    assert!(sqrt[i].is_finite() && sqrt[i] > 0.0);
                }
            }
            _ => panic!("expected diagonal mass matrix"),
        }
    }

    /// With the target's variances as inverse mass, a trajectory is the unit
    /// Gaussian's trajectory scaled by the standard deviations, which are powers of
    /// two here so that the scaling is exact. The draws match only if no U-turn
    /// test, inside a subtree or of the whole tree, depends on the scale.
    #[test]
    fn a_metric_equal_to_the_target_covariance_reproduces_the_unit_gaussian() {
        let sd = vec![4.0, 0.25, 1.0];
        let mut unit = GenericNUTSChain::new(UnitGaussian, Array1::from_elem(3, 0.5), 0.8);
        let start = Array1::from_iter(sd.iter().map(|sd| 0.5 * sd));
        let mut scaled = GenericNUTSChain::new(Scaled { sd: sd.clone() }, start, 0.8);
        scaled.mass_matrix =
            MassMatrix::diagonal_from_var(sd.iter().map(|sd| sd * sd).collect(), 1e-12);
        unit.epsilon = Some(0.25);
        scaled.epsilon = Some(0.25);
        let expected = unit.set_seed(3).run(500, 0) * &Array1::from_vec(sd);
        assert_eq!(scaled.set_seed(3).run(500, 0), expected);
    }

    #[test]
    fn a_metric_that_is_not_the_covariance_keeps_the_target_variances() {
        let sd = [1.0, 10.0];
        let target = Scaled { sd: sd.to_vec() };
        let mut chain = GenericNUTSChain::new(target, Array1::zeros(2), 0.8).set_seed(11);
        chain.mass_matrix = MassMatrix::diagonal_from_var(vec![2.0, 60.0], 1e-12);
        chain.epsilon = Some(0.5);
        let sample = chain.run(40_000, 0);
        for (d, sd) in sd.iter().enumerate() {
            let ratio = sample.column(d).var(1.0) / (sd * sd);
            assert!((ratio - 1.0).abs() < 0.1, "coordinate {d}: {ratio}");
        }
    }

    #[test]
    fn windows_double_and_the_last_one_reaches_the_end_buffer() {
        let ends = |n_warmup: usize| -> Vec<usize> {
            let mut warmup =
                MassMatrixWarmup::<f64>::new(1, NUTSMassMatrixConfig::default(), false);
            (1..=n_warmup)
                .filter(|&m| warmup.note_if_window_end(m, n_warmup))
                .collect()
        };
        assert_eq!(ends(1000), [100, 150, 250, 450, 949]);
        // A second window of 50 would not fit, so the first one takes the rest.
        assert_eq!(ends(180), [129]);
        assert!(ends(125).is_empty());
    }

    #[test]
    fn warmup_on_a_schedule_tunes_the_step_to_the_final_metric() {
        let target = Scaled {
            sd: vec![10.0, 0.1],
        };
        for seed in 0..4 {
            let start = Array1::zeros(2);
            let mut chain = GenericNUTSChain::new_shared(
                std::sync::Arc::new(target.clone()),
                start,
                0.8,
                NUTSMassMatrixConfig::default(),
            )
            .set_seed(seed);
            chain.run(0, 1000);
            assert_eq!(chain.epsilon, Some(chain.epsilon_bar));
            let accept = (0..1000).map(|_| chain.step_accept()).sum::<f64>() / 1000.0;
            // The average over the last 50 transitions ends near 0.93. A step tuned
            // to the identity metric is a quarter as long and is accepted at 0.99.
            assert!((0.7..0.97).contains(&accept), "seed {seed}: {accept}");
        }
    }

    #[test]
    fn steps_that_leave_the_support_count_as_refused() {
        let mut chain = GenericNUTSChain::new(Bounded, Array1::zeros(1), 0.8).set_seed(5);
        let sample = chain.run(2000, 500);
        assert!(sample.iter().all(|x| x.abs() < 1.0));
        // The variance of (1 - x^2)^3 is 1/9.
        assert!((sample.var(1.0) - 1.0 / 9.0).abs() < 0.02);
        let accept = (0..1000).map(|_| chain.step_accept()).sum::<f64>() / 1000.0;
        assert!(accept > 0.65, "acceptance {accept}");
    }

    #[test]
    fn a_run_without_warmup_uses_the_step_it_was_given_or_finds_one() {
        let target = Scaled { sd: vec![0.01; 10] };
        let mut chain = GenericNUTSChain::new(target, Array1::from_elem(10, 0.01), 0.8).set_seed(1);
        chain.run(2, 0);
        let found = chain.epsilon.expect("the first transition finds a step size");
        assert!((0.001..0.05).contains(&found), "{found}");
        chain.run(100, 0);
        assert_eq!(chain.epsilon, Some(found));
        chain.run(0, 200);
        let adapted = chain.epsilon;
        chain.run(10, 0);
        assert_eq!(chain.epsilon, adapted);
    }

    #[test]
    fn a_run_may_collect_nothing_and_any_seed_is_valid() {
        let mut sampler =
            GenericNUTS::new(UnitGaussian, vec![Array1::zeros(2); 3], 0.8).set_seed(u64::MAX);
        assert_eq!(sampler.run(0, 20).dim(), (3, 0, 2));
        assert_eq!(sampler.run(0, 0).dim(), (3, 0, 2));
    }

    #[test]
    #[should_panic(expected = "no leapfrog step")]
    fn a_target_without_finite_neighbours_is_reported() {
        struct Undefined;
        impl HamiltonianTarget<Array1<f64>> for Undefined {
            fn logp_and_grad(&self, _: &Array1<f64>, grad: &mut Array1<f64>) -> f64 {
                grad.fill(f64::NAN);
                f64::NAN
            }
        }
        GenericNUTSChain::new(Undefined, Array1::zeros(1), 0.8).step();
    }
}
