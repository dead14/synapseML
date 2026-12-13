use serde::{Deserialize, Serialize};
use std::fs;
use std::io::Write;
use std::path::Path;
use std::time::Instant;

use synapse_autodiff::Tape;
use synapse_core::{Result, Rng, SynapseError, ValidationMetrics};
use synapse_equations::{
    BoundaryCondition, FieldContext, InitialCondition, Problem, SamplingStrategy,
};
use synapse_nn::MLP;
use synapse_optim::{Adam, Optimizer, LBFGS};

/// Weights `λ` for the composite PINN loss:
/// `L_total = λ_d * L_data + λ_p * L_physics + λ_b * L_BC + λ_i * L_IC`.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct LossWeights {
    pub data: f64,
    pub physics: f64,
    pub bc: f64,
    pub ic: f64,
}

impl Default for LossWeights {
    fn default() -> Self {
        Self {
            data: 1.0,
            physics: 1.0,
            bc: 10.0,
            ic: 10.0,
        }
    }
}

impl LossWeights {
    pub fn new(data: f64, physics: f64, bc: f64, ic: f64) -> Self {
        Self {
            data,
            physics,
            bc,
            ic,
        }
    }
}

/// Snapshot of loss components at a training epoch.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EpochRecord {
    pub epoch: usize,
    pub total_loss: f64,
    pub data_loss: f64,
    pub physics_loss: f64,
    pub bc_loss: f64,
    pub ic_loss: f64,
    pub inverse_params: Vec<f64>,
}

/// Complete history and diagnostics of a PINN training run.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainingHistory {
    pub records: Vec<EpochRecord>,
    pub elapsed_secs: f64,
    pub lbfgs_iterations: usize,
    pub final_loss: f64,
}

/// Trained PINN solution containing the neural network, discovered inverse parameters,
/// and training diagnostics.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Solution {
    pub model: MLP,
    pub inverse_param_names: Vec<String>,
    pub inverse_params: Vec<f64>,
    pub history: TrainingHistory,
}

impl Solution {
    /// Evaluate `u_θ(coords)`.
    pub fn predict(&self, coords: &[f64]) -> f64 {
        self.model.eval_scalar(coords)
    }

    /// Evaluate `u_θ` over a batch of points.
    pub fn predict_batch(&self, points: &[Vec<f64>]) -> Vec<f64> {
        points.iter().map(|p| self.model.eval_scalar(p)).collect()
    }

    /// Retrieve an identified inverse physics parameter by name.
    pub fn inverse_param(&self, name: &str) -> Option<f64> {
        self.inverse_param_names
            .iter()
            .position(|n| n == name)
            .map(|idx| self.inverse_params[idx])
    }

    /// Validate trained solution against an analytical reference function.
    pub fn validate<F>(&self, test_points: &[Vec<f64>], analytical: F) -> Result<ValidationMetrics>
    where
        F: Fn(&[f64]) -> f64,
    {
        let preds = self.predict_batch(test_points);
        let refs: Vec<f64> = test_points.iter().map(|p| analytical(p)).collect();
        ValidationMetrics::compute(&preds, &refs)
    }

    /// Save the trained solution (model + inverse params + history) to a `.syn` file.
    pub fn save<P: AsRef<Path>>(&self, path: P) -> Result<()> {
        let json = serde_json::to_string_pretty(self)
            .map_err(|e| SynapseError::IoError(e.to_string()))?;
        fs::write(path, json)?;
        Ok(())
    }

    /// Load a previously saved `.syn` solution file.
    pub fn load<P: AsRef<Path>>(path: P) -> Result<Self> {
        let content = fs::read_to_string(path)?;
        let sol: Self = serde_json::from_str(&content)
            .map_err(|e| SynapseError::IoError(e.to_string()))?;
        Ok(sol)
    }

    /// Export predictions (and optional analytical reference) on a list of coordinates to CSV.
    pub fn export_csv<P: AsRef<Path>>(
        &self,
        path: P,
        points: &[Vec<f64>],
        analytical: Option<&dyn Fn(&[f64]) -> f64>,
    ) -> Result<()> {
        let mut file = fs::File::create(path)?;
        let dim = points.first().map(|p| p.len()).unwrap_or(1);

        // Header
        for d in 0..dim {
            if d > 0 {
                write!(file, ",")?;
            }
            write!(file, "x{d}")?;
        }
        if analytical.is_some() {
            writeln!(file, ",u_pred,u_exact,abs_error")?;
        } else {
            writeln!(file, ",u_pred")?;
        }

        for p in points {
            for (d, &val) in p.iter().enumerate() {
                if d > 0 {
                    write!(file, ",")?;
                }
                write!(file, "{val:.8}")?;
            }
            let pred = self.predict(p);
            if let Some(exact_fn) = analytical {
                let exact = exact_fn(p);
                writeln!(file, ",{pred:.8},{exact:.8},{:.8e}", (pred - exact).abs())?;
            } else {
                writeln!(file, ",{pred:.8}")?;
            }
        }
        Ok(())
    }
}

/// Configuration for Residual-based Adaptive Refinement (RAR).
#[derive(Debug, Clone, Copy)]
pub struct AdaptiveRefinement {
    pub interval_epochs: usize,
    pub candidate_pool: usize,
    pub top_k_add: usize,
}

/// Builder for [`PINNSolver`].
pub struct PINNSolverBuilder {
    model: Option<MLP>,
    problem: Option<Problem>,
    collocation_points: usize,
    boundary_points: usize,
    initial_points: usize,
    sampling: SamplingStrategy,
    optimizer: Adam,
    epochs: usize,
    lbfgs_iters: usize,
    lbfgs_history: usize,
    loss_weights: LossWeights,
    adaptive_refinement: Option<AdaptiveRefinement>,
    seed: u64,
    log_interval: Option<usize>,
}

impl Default for PINNSolverBuilder {
    fn default() -> Self {
        Self {
            model: None,
            problem: None,
            collocation_points: 200,
            boundary_points: 40,
            initial_points: 40,
            sampling: SamplingStrategy::LatinHypercube,
            optimizer: Adam::new(1e-3),
            epochs: 2000,
            lbfgs_iters: 150,
            lbfgs_history: 20,
            loss_weights: LossWeights::default(),
            adaptive_refinement: None,
            seed: 42,
            log_interval: None,
        }
    }
}

impl PINNSolverBuilder {
    pub fn model(mut self, model: MLP) -> Self {
        self.model = Some(model);
        self
    }

    pub fn problem(mut self, problem: Problem) -> Self {
        self.problem = Some(problem);
        self
    }

    pub fn collocation_points(mut self, n: usize) -> Self {
        self.collocation_points = n;
        self
    }

    pub fn boundary_points(mut self, n: usize) -> Self {
        self.boundary_points = n;
        self
    }

    pub fn initial_points(mut self, n: usize) -> Self {
        self.initial_points = n;
        self
    }

    pub fn sampling(mut self, strategy: SamplingStrategy) -> Self {
        self.sampling = strategy;
        self
    }

    pub fn optimizer(mut self, optimizer: Adam) -> Self {
        self.optimizer = optimizer;
        self
    }

    pub fn epochs(mut self, epochs: usize) -> Self {
        self.epochs = epochs;
        self
    }

    pub fn lbfgs_iters(mut self, iters: usize) -> Self {
        self.lbfgs_iters = iters;
        self
    }

    pub fn loss_weights(mut self, weights: LossWeights) -> Self {
        self.loss_weights = weights;
        self
    }

    pub fn adaptive_refinement(
        mut self,
        interval_epochs: usize,
        candidate_pool: usize,
        top_k_add: usize,
    ) -> Self {
        self.adaptive_refinement = Some(AdaptiveRefinement {
            interval_epochs,
            candidate_pool,
            top_k_add,
        });
        self
    }

    pub fn seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    pub fn log_interval(mut self, interval: usize) -> Self {
        self.log_interval = if interval == 0 { None } else { Some(interval) };
        self
    }

    pub fn build(self) -> Result<PINNSolver> {
        let model = self
            .model
            .ok_or_else(|| SynapseError::InvalidConfig("PINNSolver requires a model".into()))?;
        let problem = self
            .problem
            .ok_or_else(|| SynapseError::InvalidConfig("PINNSolver requires a problem".into()))?;

        if model.input_dim() != problem.domain.dim() {
            return Err(SynapseError::DimensionMismatch {
                expected: format!("model input_dim == domain dim ({})", problem.domain.dim()),
                actual: model.input_dim().to_string(),
            });
        }

        Ok(PINNSolver {
            model,
            problem,
            collocation_points: self.collocation_points,
            boundary_points: self.boundary_points,
            initial_points: self.initial_points,
            sampling: self.sampling,
            optimizer: self.optimizer,
            epochs: self.epochs,
            lbfgs_iters: self.lbfgs_iters,
            lbfgs_history: self.lbfgs_history,
            loss_weights: self.loss_weights,
            adaptive_refinement: self.adaptive_refinement,
            seed: self.seed,
            log_interval: self.log_interval,
        })
    }
}

struct SampledDatasets {
    collocation: Vec<Vec<f64>>,
    boundaries: Vec<(Vec<Vec<f64>>, usize, f64, BoundaryCondition)>,
    initials: Vec<(Vec<Vec<f64>>, InitialCondition)>,
}

struct LossBreakdown {
    total: f64,
    data: f64,
    physics: f64,
    bc: f64,
    ic: f64,
}

/// Physics-Informed Neural Network solver supporting forward ODE/PDEs,
/// inverse parameter discovery, and two-stage Adam + L-BFGS optimization.
pub struct PINNSolver {
    model: MLP,
    problem: Problem,
    collocation_points: usize,
    boundary_points: usize,
    initial_points: usize,
    sampling: SamplingStrategy,
    optimizer: Adam,
    epochs: usize,
    lbfgs_iters: usize,
    lbfgs_history: usize,
    loss_weights: LossWeights,
    adaptive_refinement: Option<AdaptiveRefinement>,
    seed: u64,
    log_interval: Option<usize>,
}

impl PINNSolver {
    pub fn builder() -> PINNSolverBuilder {
        PINNSolverBuilder::default()
    }

    fn evaluate_loss_and_grads(
        tape: &mut Tape,
        model: &MLP,
        problem: &Problem,
        datasets: &SampledDatasets,
        weights: LossWeights,
        joint_params: &[f64],
    ) -> (LossBreakdown, Vec<f64>) {
        tape.clear();
        let n_model = model.num_params();
        let all_vars = tape.vars(joint_params);
        let model_vars = &all_vars[..n_model];
        let inv_vars = &all_vars[n_model..];

        let mut total_var = tape.constant(0.0);

        // 1. Physics residual loss: mean(r_i^2)
        let phys_var = if !datasets.collocation.is_empty() && weights.physics > 0.0 {
            let mut residuals = Vec::with_capacity(datasets.collocation.len());
            for pt in &datasets.collocation {
                let mut ctx = FieldContext::new(
                    tape,
                    model,
                    model_vars,
                    inv_vars,
                    &problem.domain,
                    pt,
                );
                let r = problem.equation.eval_residual(&mut ctx);
                residuals.push(r);
            }
            tape.mean_square(&residuals)
        } else {
            tape.constant(0.0)
        };
        let phys_loss = tape.val(phys_var);
        if weights.physics > 0.0 {
            let term = tape.scale(phys_var, weights.physics);
            total_var = tape.add(total_var, term);
        }

        // 2. Boundary condition loss
        let bc_var = if !datasets.boundaries.is_empty() && weights.bc > 0.0 {
            let mut bc_terms = Vec::new();
            for (pts, axis, normal_sign, cond) in &datasets.boundaries {
                if pts.is_empty() {
                    continue;
                }
                let mut res_list = Vec::with_capacity(pts.len());
                for pt in pts {
                    match cond {
                        BoundaryCondition::Dirichlet(g) => {
                            let pred = model.forward_var(tape, model_vars, pt)[0];
                            let diff = tape.sub_const(pred, g(pt));
                            res_list.push(diff);
                        }
                        BoundaryCondition::Neumann(g) => {
                            let jet = model.forward_diff_jet2(tape, model_vars, pt, *axis)[0];
                            let normal_deriv = tape.scale(jet.d1, *normal_sign);
                            let diff = tape.sub_const(normal_deriv, g(pt));
                            res_list.push(diff);
                        }
                    }
                }
                bc_terms.push(tape.mean_square(&res_list));
            }
            tape.sum(&bc_terms)
        } else {
            tape.constant(0.0)
        };
        let bc_loss = tape.val(bc_var);
        if weights.bc > 0.0 {
            let term = tape.scale(bc_var, weights.bc);
            total_var = tape.add(total_var, term);
        }

        // 3. Initial condition loss
        let ic_var = if !datasets.initials.is_empty() && weights.ic > 0.0 {
            let t_axis = problem.domain.time_axis();
            let mut ic_terms = Vec::new();
            for (pts, cond) in &datasets.initials {
                if pts.is_empty() {
                    continue;
                }
                let mut res_list = Vec::with_capacity(pts.len());
                for pt in pts {
                    match cond {
                        InitialCondition::Value(f) => {
                            let pred = model.forward_var(tape, model_vars, pt)[0];
                            let diff = tape.sub_const(pred, f(pt));
                            res_list.push(diff);
                        }
                        InitialCondition::Derivative(f) => {
                            let jet = model.forward_diff_jet2(tape, model_vars, pt, t_axis)[0];
                            let diff = tape.sub_const(jet.d1, f(pt));
                            res_list.push(diff);
                        }
                    }
                }
                ic_terms.push(tape.mean_square(&res_list));
            }
            tape.sum(&ic_terms)
        } else {
            tape.constant(0.0)
        };
        let ic_loss = tape.val(ic_var);
        if weights.ic > 0.0 {
            let term = tape.scale(ic_var, weights.ic);
            total_var = tape.add(total_var, term);
        }

        // 4. Supervised observation data loss
        let data_var = if !problem.observations.is_empty() && weights.data > 0.0 {
            let mut weighted_sq = Vec::with_capacity(problem.observations.len());
            let mut weight_sum = 0.0;
            for obs in &problem.observations {
                let pred = model.forward_var(tape, model_vars, &obs.coords)[0];
                let diff = tape.sub_const(pred, obs.value);
                let sq = tape.square(diff);
                let wsq = tape.scale(sq, obs.weight);
                weighted_sq.push(wsq);
                weight_sum += obs.weight;
            }
            let sum = tape.sum(&weighted_sq);
            tape.scale(sum, 1.0 / weight_sum.max(1e-12))
        } else {
            tape.constant(0.0)
        };
        let data_loss = tape.val(data_var);
        if weights.data > 0.0 {
            let term = tape.scale(data_var, weights.data);
            total_var = tape.add(total_var, term);
        }

        let total_loss = tape.val(total_var);
        let grads = tape.backward(total_var).wrt_slice(&all_vars);

        (
            LossBreakdown {
                total: total_loss,
                data: data_loss,
                physics: phys_loss,
                bc: bc_loss,
                ic: ic_loss,
            },
            grads,
        )
    }

    /// Execute PINN training (Adam warm-up + optional RAR + optional L-BFGS polishing).
    pub fn train(mut self) -> Result<Solution> {
        let start = Instant::now();
        let mut rng = Rng::from_seed(self.seed);

        let collocation =
            self.problem
                .domain
                .sample_interior(self.collocation_points, self.sampling, &mut rng);

        let boundaries = self
            .problem
            .boundary_conditions
            .iter()
            .map(|(b, cond)| {
                let (pts, axis, sign) =
                    self.problem
                        .domain
                        .sample_boundary(*b, self.boundary_points, &mut rng);
                (pts, axis, sign, cond.clone())
            })
            .collect();

        let initials = self
            .problem
            .initial_conditions
            .iter()
            .map(|cond| {
                let pts = self
                    .problem
                    .domain
                    .sample_initial(self.initial_points, &mut rng);
                (pts, cond.clone())
            })
            .collect();

        let mut datasets = SampledDatasets {
            collocation,
            boundaries,
            initials,
        };

        let n_model = self.model.num_params();
        let inv_names: Vec<String> = self
            .problem
            .inverse_param_inits
            .iter()
            .map(|(name, _)| name.clone())
            .collect();

        let mut joint_params = self.model.params().to_vec();
        for (_, init_val) in &self.problem.inverse_param_inits {
            joint_params.push(*init_val);
        }

        let mut tape = Tape::with_capacity(16_384);
        let mut records = Vec::new();
        let mut last_loss = f64::INFINITY;

        // Stage 1: Adam training loop
        for epoch in 1..=self.epochs {
            let (breakdown, grads) = Self::evaluate_loss_and_grads(
                &mut tape,
                &self.model,
                &self.problem,
                &datasets,
                self.loss_weights,
                &joint_params,
            );

            if !breakdown.total.is_finite() {
                return Err(SynapseError::NumericalError(format!(
                    "Non-finite loss encountered at epoch {epoch}"
                )));
            }

            self.optimizer.step(&mut joint_params, &grads);
            last_loss = breakdown.total;

            let should_record = epoch == 1
                || epoch == self.epochs
                || self.log_interval.map_or(epoch % 100 == 0, |iv| epoch % iv == 0);

            if should_record {
                let inv_slice = joint_params[n_model..].to_vec();
                if let Some(iv) = self.log_interval {
                    if epoch == 1 || epoch % iv == 0 || epoch == self.epochs {
                        println!(
                            "[Epoch {:5}/{}] total={:.4e} | phys={:.4e} | bc={:.4e} | ic={:.4e} | data={:.4e}",
                            epoch,
                            self.epochs,
                            breakdown.total,
                            breakdown.physics,
                            breakdown.bc,
                            breakdown.ic,
                            breakdown.data
                        );
                    }
                }
                records.push(EpochRecord {
                    epoch,
                    total_loss: breakdown.total,
                    data_loss: breakdown.data,
                    physics_loss: breakdown.physics,
                    bc_loss: breakdown.bc,
                    ic_loss: breakdown.ic,
                    inverse_params: inv_slice,
                });
            }

            // Optional Residual-based Adaptive Refinement (RAR)
            if let Some(rar) = self.adaptive_refinement {
                if rar.interval_epochs > 0 && epoch % rar.interval_epochs == 0 && epoch < self.epochs {
                    let candidates = self.problem.domain.sample_interior(
                        rar.candidate_pool,
                        SamplingStrategy::Random,
                        &mut rng,
                    );
                    let mut scored: Vec<(f64, Vec<f64>)> = Vec::with_capacity(candidates.len());
                    for pt in candidates {
                        tape.clear();
                        let all_vars = tape.vars(&joint_params);
                        let mut ctx = FieldContext::new(
                            &mut tape,
                            &self.model,
                            &all_vars[..n_model],
                            &all_vars[n_model..],
                            &self.problem.domain,
                            &pt,
                        );
                        let r = self.problem.equation.eval_residual(&mut ctx);
                        let score = tape.val(r).abs();
                        scored.push((score, pt));
                    }
                    scored.sort_by(|a, b| b.0.total_cmp(&a.0));
                    for (_, pt) in scored.into_iter().take(rar.top_k_add) {
                        datasets.collocation.push(pt);
                    }
                }
            }
        }

        // Stage 2: Optional L-BFGS quasi-Newton polishing
        let mut lbfgs_iters_done = 0;
        if self.lbfgs_iters > 0 {
            let lbfgs = LBFGS::new(self.lbfgs_history);
            let model_ref = &self.model;
            let problem_ref = &self.problem;
            let datasets_ref = &datasets;
            let weights = self.loss_weights;

            let res = lbfgs.minimize(&mut joint_params, self.lbfgs_iters, 1e-10, |p| {
                let (bd, g) = Self::evaluate_loss_and_grads(
                    &mut tape,
                    model_ref,
                    problem_ref,
                    datasets_ref,
                    weights,
                    p,
                );
                (bd.total, g)
            });
            lbfgs_iters_done = res.iterations;
            last_loss = res.final_loss;

            if self.log_interval.is_some() {
                println!(
                    "[L-BFGS Polish] iters={} | final_loss={:.4e} | grad_norm={:.4e}",
                    res.iterations, res.final_loss, res.grad_norm
                );
            }
        }

        // Commit final parameters back into the MLP and inverse parameter vector
        self.model.set_params(&joint_params[..n_model])?;
        let final_inv = joint_params[n_model..].to_vec();

        let history = TrainingHistory {
            records,
            elapsed_secs: start.elapsed().as_secs_f64(),
            lbfgs_iterations: lbfgs_iters_done,
            final_loss: last_loss,
        };

        Ok(Solution {
            model: self.model,
            inverse_param_names: inv_names,
            inverse_params: final_inv,
            history,
        })
    }
}
