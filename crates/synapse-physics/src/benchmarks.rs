use std::f64::consts::PI;
use std::fmt;

use synapse_core::{Result, Rng, ValidationMetrics};
use synapse_corrosion::{
    ConstantRateModel, CorrosionConfig, HybridCorrosionModel, InspectionMeasurement,
    OperatingConditions,
};
use synapse_equations::{
    Axis, Boundary, Dirichlet, Interval, Observation, Problem, SamplingStrategy, SpaceTime, ODE,
    PDE,
};
use synapse_nn::{Activation, MLP};
use synapse_optim::Adam;
use synapse_pinn::{LossWeights, PINNSolver};

/// Standardized scientific benchmark report for reproducible validation.
#[derive(Debug, Clone)]
pub struct BenchmarkReport {
    pub name: String,
    pub equation: String,
    pub metrics: ValidationMetrics,
    pub final_loss: f64,
    pub elapsed_secs: f64,
    pub extra_note: Option<String>,
}

impl fmt::Display for BenchmarkReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "=== Benchmark: {} ===", self.name)?;
        writeln!(f, "  Equation          : {}", self.equation)?;
        writeln!(f, "  Final Loss        : {:.4e}", self.final_loss)?;
        writeln!(f, "  Elapsed Time      : {:.3} s", self.elapsed_secs)?;
        writeln!(
            f,
            "  Relative L2 Error : {:.6e}",
            self.metrics.relative_l2_error
        )?;
        writeln!(f, "  RMSE              : {:.6e}", self.metrics.rmse)?;
        writeln!(f, "  Max Abs Error     : {:.6e}", self.metrics.max_abs_error)?;
        writeln!(f, "  R^2               : {:.6}", self.metrics.r_squared)?;
        if let Some(note) = &self.extra_note {
            writeln!(f, "  Notes             : {note}")?;
        }
        Ok(())
    }
}

/// Benchmark 1: 1D Exponential Decay ODE `du/dt + k*u = 0, u(0) = 1` on `[0, 2]`.
pub fn run_exponential_decay(verbose: bool) -> Result<BenchmarkReport> {
    let k = 1.5;
    let domain = Interval::new(0.0, 2.0);

    let model = MLP::builder()
        .input_dim(1)
        .hidden_layers(&[20, 20])
        .output_dim(1)
        .activation(Activation::Tanh)
        .seed(42)
        .build()?;

    let eq = ODE::new(move |ctx| {
        let u = ctx.u();
        let u_t = ctx.grad(Axis::Time);
        let ku = ctx.scale(u, k);
        ctx.add(u_t, ku)
    });

    let problem = Problem::new(domain, eq).initial_value(1.0);

    let solver = PINNSolver::builder()
        .model(model)
        .problem(problem)
        .collocation_points(60)
        .sampling(SamplingStrategy::Uniform)
        .optimizer(Adam::new(5e-3))
        .epochs(600)
        .lbfgs_iters(120)
        .loss_weights(LossWeights::new(1.0, 1.0, 1.0, 10.0))
        .log_interval(if verbose { 200 } else { 0 })
        .build()?;

    let sol = solver.train()?;

    let test_pts: Vec<Vec<f64>> = (0..=100).map(|i| vec![2.0 * i as f64 / 100.0]).collect();
    let metrics = sol.validate(&test_pts, |p| (-k * p[0]).exp())?;

    Ok(BenchmarkReport {
        name: "Exponential Decay ODE".into(),
        equation: format!("du/dt + {k}*u = 0, u(0) = 1"),
        metrics,
        final_loss: sol.history.final_loss,
        elapsed_secs: sol.history.elapsed_secs,
        extra_note: None,
    })
}

/// Benchmark 2: Harmonic Oscillator 2nd-order ODE `d²u/dt² + ω²*u = 0, u(0) = 1, u'(0) = 0`.
pub fn run_harmonic_oscillator(verbose: bool) -> Result<BenchmarkReport> {
    let omega = 2.0;
    let omega_sq = omega * omega;
    let domain = Interval::new(0.0, PI);

    let model = MLP::builder()
        .input_dim(1)
        .hidden_layers(&[24, 24])
        .output_dim(1)
        .activation(Activation::Tanh)
        .seed(11)
        .build()?;

    let eq = ODE::new(move |ctx| {
        let u = ctx.u();
        let u_tt = ctx.grad2(Axis::Time);
        let w2u = ctx.scale(u, omega_sq);
        ctx.add(u_tt, w2u)
    });

    let problem = Problem::new(domain, eq)
        .initial_value(1.0)
        .initial_derivative(|_| 0.0);

    let solver = PINNSolver::builder()
        .model(model)
        .problem(problem)
        .collocation_points(80)
        .sampling(SamplingStrategy::Uniform)
        .optimizer(Adam::new(5e-3))
        .epochs(900)
        .lbfgs_iters(180)
        .loss_weights(LossWeights::new(1.0, 1.0, 1.0, 20.0))
        .log_interval(if verbose { 300 } else { 0 })
        .build()?;

    let sol = solver.train()?;

    let test_pts: Vec<Vec<f64>> = (0..=100).map(|i| vec![PI * i as f64 / 100.0]).collect();
    let metrics = sol.validate(&test_pts, |p| (omega * p[0]).cos())?;

    Ok(BenchmarkReport {
        name: "Harmonic Oscillator ODE".into(),
        equation: format!("d²u/dt² + {omega_sq}*u = 0, u(0)=1, u'(0)=0"),
        metrics,
        final_loss: sol.history.final_loss,
        elapsed_secs: sol.history.elapsed_secs,
        extra_note: None,
    })
}

/// Benchmark 3: 1D Poisson Equation `-d²u/dx² = π² sin(π x), u(0)=0, u(1)=0`.
pub fn run_poisson_1d(verbose: bool) -> Result<BenchmarkReport> {
    let domain = Interval::new(0.0, 1.0);

    let model = MLP::builder()
        .input_dim(1)
        .hidden_layers(&[20, 20])
        .output_dim(1)
        .activation(Activation::Tanh)
        .seed(7)
        .build()?;

    let eq = PDE::new(move |ctx| {
        let x = ctx.coord(Axis::X);
        let u_xx = ctx.grad2(Axis::X);
        let rhs = PI * PI * (PI * x).sin();
        // Residual: -u_xx - rhs = 0  <=>  u_xx + rhs = 0
        ctx.add_const(u_xx, rhs)
    });

    let problem = Problem::new(domain, eq)
        .boundary_condition(Boundary::Left, Dirichlet::constant(0.0))
        .boundary_condition(Boundary::Right, Dirichlet::constant(0.0));

    let solver = PINNSolver::builder()
        .model(model)
        .problem(problem)
        .collocation_points(60)
        .sampling(SamplingStrategy::Uniform)
        .optimizer(Adam::new(5e-3))
        .epochs(700)
        .lbfgs_iters(150)
        .loss_weights(LossWeights::new(1.0, 1.0, 20.0, 1.0))
        .log_interval(if verbose { 250 } else { 0 })
        .build()?;

    let sol = solver.train()?;

    let test_pts: Vec<Vec<f64>> = (0..=100).map(|i| vec![i as f64 / 100.0]).collect();
    let metrics = sol.validate(&test_pts, |p| (PI * p[0]).sin())?;

    Ok(BenchmarkReport {
        name: "1D Poisson Equation".into(),
        equation: "-d²u/dx² = π² sin(πx), u(0)=u(1)=0".into(),
        metrics,
        final_loss: sol.history.final_loss,
        elapsed_secs: sol.history.elapsed_secs,
        extra_note: None,
    })
}

/// Benchmark 4: 1D Heat Equation `∂u/∂t = α ∂²u/∂x²`, `u(x,0) = sin(πx)`, `u(0,t)=u(1,t)=0`.
/// Analytical ground truth: `u(x, t) = sin(π x) * exp(-α π² t)`.
pub fn run_heat_equation_1d(verbose: bool) -> Result<BenchmarkReport> {
    let alpha = 0.1;
    let domain = SpaceTime::new(Interval::new(0.0, 1.0), Interval::new(0.0, 1.0));

    let model = MLP::builder()
        .input_dim(2)
        .hidden_layers(&[24, 24])
        .output_dim(1)
        .activation(Activation::Tanh)
        .seed(42)
        .build()?;

    let eq = PDE::new(move |ctx| {
        let u_t = ctx.grad(Axis::Time);
        let u_xx = ctx.grad2(Axis::X);
        let diff = ctx.scale(u_xx, alpha);
        ctx.sub(u_t, diff)
    });

    let problem = Problem::new(domain, eq)
        .boundary_condition(Boundary::Left, Dirichlet::constant(0.0))
        .boundary_condition(Boundary::Right, Dirichlet::constant(0.0))
        .initial_condition(|x| (PI * x).sin());

    let solver = PINNSolver::builder()
        .model(model)
        .problem(problem)
        .collocation_points(180)
        .boundary_points(30)
        .initial_points(30)
        .sampling(SamplingStrategy::LatinHypercube)
        .optimizer(Adam::new(5e-3))
        .epochs(800)
        .lbfgs_iters(150)
        .loss_weights(LossWeights::new(1.0, 1.0, 15.0, 15.0))
        .adaptive_refinement(400, 300, 20)
        .log_interval(if verbose { 200 } else { 0 })
        .build()?;

    let sol = solver.train()?;

    let mut test_pts = Vec::with_capacity(21 * 21);
    for ix in 0..=20 {
        for it in 0..=20 {
            test_pts.push(vec![ix as f64 / 20.0, it as f64 / 20.0]);
        }
    }
    let metrics = sol.validate(&test_pts, |p| (PI * p[0]).sin() * (-alpha * PI * PI * p[1]).exp())?;

    Ok(BenchmarkReport {
        name: "1D Heat Equation PDE".into(),
        equation: format!("∂u/∂t - {alpha} ∂²u/∂x² = 0 on [0,1]x[0,1]"),
        metrics,
        final_loss: sol.history.final_loss,
        elapsed_secs: sol.history.elapsed_secs,
        extra_note: Some("Verified against u(x,t) = sin(πx) exp(-α π² t) with RAR + L-BFGS".into()),
    })
}

/// PRD VAL-02 Forward PDE Benchmark: `u_t - ν u_xx = 0` with `ν = 0.4` on `[0,1]×[0,1]`,
/// evaluated on an independent 41×41 holdout grid with separate relative L2 & max BC error.
pub fn run_prd_val02_heat(verbose: bool) -> Result<BenchmarkReport> {
    let nu = 0.4;
    let domain = SpaceTime::new(Interval::new(0.0, 1.0), Interval::new(0.0, 1.0));

    let model = MLP::builder()
        .input_dim(2)
        .hidden_layers(&[24, 24])
        .output_dim(1)
        .activation(Activation::Tanh)
        .seed(41)
        .build()?;

    let eq = PDE::new(move |ctx| {
        let u_t = ctx.grad(Axis::Time);
        let u_xx = ctx.grad2(Axis::X);
        let diff = ctx.scale(u_xx, nu);
        ctx.sub(u_t, diff)
    });

    let problem = Problem::new(domain, eq)
        .boundary_condition(Boundary::Left, Dirichlet::constant(0.0))
        .boundary_condition(Boundary::Right, Dirichlet::constant(0.0))
        .initial_condition(|x| (PI * x).sin());

    let solver = PINNSolver::builder()
        .model(model)
        .problem(problem)
        .collocation_points(200)
        .boundary_points(40)
        .initial_points(40)
        .sampling(SamplingStrategy::LatinHypercube)
        .optimizer(Adam::new(5e-3))
        .epochs(900)
        .lbfgs_iters(180)
        .loss_weights(LossWeights::new(1.0, 1.0, 20.0, 20.0))
        .log_interval(if verbose { 300 } else { 0 })
        .build()?;

    let sol = solver.train()?;

    // Independent evaluation grid
    let mut test_pts = Vec::with_capacity(41 * 41);
    let mut max_bc_err = 0.0_f64;
    for ix in 0..=40 {
        let x = ix as f64 / 40.0;
        for it in 0..=40 {
            let t = it as f64 / 40.0;
            test_pts.push(vec![x, t]);
            if ix == 0 || ix == 40 {
                max_bc_err = max_bc_err.max(sol.predict(&[x, t]).abs());
            }
        }
    }
    let metrics = sol.validate(&test_pts, |p| (PI * p[0]).sin() * (-nu * PI * PI * p[1]).exp())?;

    Ok(BenchmarkReport {
        name: "PRD VAL-02 Heat Equation (ν=0.4)".into(),
        equation: "∂u/∂t - 0.4 ∂²u/∂x² = 0, u(x,0)=sin(πx), u(0,t)=u(1,t)=0".into(),
        metrics,
        final_loss: sol.history.final_loss,
        elapsed_secs: sol.history.elapsed_secs,
        extra_note: Some(format!("Max boundary error = {max_bc_err:.4e} (independent 41x41 grid)")),
    })
}

/// Benchmark 5: Inverse Heat Equation — discover unknown thermal diffusivity `α`
/// from sparse noisy temperature observations starting from initial guess `α_0 = 0.35`.
pub fn run_inverse_heat_equation(verbose: bool) -> Result<BenchmarkReport> {
    let alpha_true = 0.1;
    let alpha_init = 0.35;
    let domain = SpaceTime::new(Interval::new(0.0, 1.0), Interval::new(0.0, 1.0));

    let mut rng = Rng::from_seed(777);
    let mut observations = Vec::new();
    for ix in 1..=7 {
        for it in 1..=5 {
            let x = ix as f64 / 8.0;
            let t = it as f64 / 6.0;
            let exact = (PI * x).sin() * (-alpha_true * PI * PI * t).exp();
            let noisy = exact + rng.normal_dist(0.0, 0.002);
            observations.push(Observation::new(vec![x, t], noisy));
        }
    }

    let model = MLP::builder()
        .input_dim(2)
        .hidden_layers(&[20, 20])
        .output_dim(1)
        .activation(Activation::Tanh)
        .seed(21)
        .build()?;

    let eq = PDE::new(|ctx| {
        let u_t = ctx.grad(Axis::Time);
        let u_xx = ctx.grad2(Axis::X);
        let alpha_var = ctx.param(0);
        let diff = ctx.mul(alpha_var, u_xx);
        ctx.sub(u_t, diff)
    });

    let problem = Problem::new(domain, eq)
        .boundary_condition(Boundary::Left, Dirichlet::constant(0.0))
        .boundary_condition(Boundary::Right, Dirichlet::constant(0.0))
        .initial_condition(|x| (PI * x).sin())
        .observations(observations)
        .inverse_param("alpha", alpha_init);

    let solver = PINNSolver::builder()
        .model(model)
        .problem(problem)
        .collocation_points(150)
        .boundary_points(25)
        .initial_points(25)
        .sampling(SamplingStrategy::LatinHypercube)
        .optimizer(Adam::new(5e-3))
        .epochs(800)
        .lbfgs_iters(150)
        .loss_weights(LossWeights::new(25.0, 1.0, 10.0, 10.0))
        .log_interval(if verbose { 200 } else { 0 })
        .build()?;

    let sol = solver.train()?;
    let alpha_est = sol.inverse_param("alpha").unwrap_or(f64::NAN);
    let rel_param_err = ((alpha_est - alpha_true) / alpha_true).abs() * 100.0;

    let mut test_pts = Vec::with_capacity(21 * 21);
    for ix in 0..=20 {
        for it in 0..=20 {
            test_pts.push(vec![ix as f64 / 20.0, it as f64 / 20.0]);
        }
    }
    let metrics =
        sol.validate(&test_pts, |p| (PI * p[0]).sin() * (-alpha_true * PI * PI * p[1]).exp())?;

    Ok(BenchmarkReport {
        name: "Inverse Heat Equation".into(),
        equation: "Identify unknown α in ∂u/∂t = α ∂²u/∂x² from noisy sensors".into(),
        metrics,
        final_loss: sol.history.final_loss,
        elapsed_secs: sol.history.elapsed_secs,
        extra_note: Some(format!(
            "α_true={alpha_true:.4}, α_init={alpha_init:.4}, α_identified={alpha_est:.5} (error {rel_param_err:.2}%)"
        )),
    })
}

/// Benchmark 6: Hybrid Physics-ML Pipeline Corrosion Growth & Remaining Life.
pub fn run_corrosion_benchmark() -> Result<BenchmarkReport> {
    let start = std::time::Instant::now();
    let h0 = 12.7;
    let h_min = 6.0;
    let prior_rate = 0.25;
    let true_rate = 0.35;
    let cond = OperatingConditions::default();
    let mech = ConstantRateModel::new(prior_rate);

    let inspections = vec![
        InspectionMeasurement::ili(2.0, h0 - true_rate * 2.0, 0.12, cond),
        InspectionMeasurement::ut(4.0, h0 - true_rate * 4.0, 0.06, cond),
        InspectionMeasurement::ili(6.0, h0 - true_rate * 6.0, 0.12, cond),
        InspectionMeasurement::ut(8.0, h0 - true_rate * 8.0, 0.06, cond),
        InspectionMeasurement::ut(10.0, h0 - true_rate * 10.0, 0.06, cond),
    ];

    let cfg = CorrosionConfig {
        initial_thickness_mm: h0,
        min_allowable_thickness_mm: h_min,
        horizon_years: 25.0,
        collocation_points: 50,
        epochs: 800,
        lbfgs_iters: 100,
        ..Default::default()
    };

    let (model, report) = HybridCorrosionModel::fit(&mech, cond, &inspections, cfg)?;

    let times: Vec<f64> = (0..=50).map(|i| 20.0 * i as f64 / 50.0).collect();
    let preds: Vec<f64> = times.iter().map(|&t| model.predict_thickness_mm(t)).collect();
    let refs: Vec<f64> = times.iter().map(|&t| (h0 - true_rate * t).max(0.0)).collect();
    let metrics = ValidationMetrics::compute(&preds, &refs)?;

    Ok(BenchmarkReport {
        name: "Hybrid Corrosion Growth".into(),
        equation: "dh/dt = -CR_phys * exp(g_θ(x)) calibrated with ILI + UT data".into(),
        metrics,
        final_loss: report.final_loss,
        elapsed_secs: start.elapsed().as_secs_f64(),
        extra_note: Some(format!(
            "prior CR={prior_rate:.2} -> calibrated CR={:.4} mm/yr (true {true_rate:.2}) | Life={:.2} yr [lower {:.2}, upper {:.2}]",
            report.calibrated_rate_mm_per_year,
            report.nominal_life_years,
            report.lower_life_years,
            report.upper_life_years
        )),
    })
}
