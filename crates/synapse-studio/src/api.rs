use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::env;
use std::f64::consts::PI;
use std::thread;

use synapse_core::numdiff;
use synapse_physics::prelude::*;

#[derive(Serialize)]
pub struct DoctorResponse {
    pub framework_version: String,
    pub os: String,
    pub arch: String,
    pub logical_cpus: usize,
    pub python_required: bool,
    pub backend_name: String,
    pub recommended_profile: String,
    pub capabilities: Vec<CapabilityEntry>,
    pub crates: Vec<CrateSummary>,
}

#[derive(Serialize)]
pub struct CrateSummary {
    pub name: String,
    pub layer: String,
    pub role: String,
    pub status: String,
}

pub fn handle_doctor() -> DoctorResponse {
    let backend = CpuBackend::reference();
    let manifest = backend.capability_manifest();
    let cpus = thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);

    let crates = vec![
        CrateSummary {
            name: "synapse-contracts".into(),
            layer: "Domain".into(),
            role: "Checked shapes, IR, witness schemas, ports (zero internal deps)".into(),
            status: "verified".into(),
        },
        CrateSummary {
            name: "synapse-tensor".into(),
            layer: "Core".into(),
            role: "N-D tensors, zero-copy views, StorageId dedup, matmul".into(),
            status: "verified".into(),
        },
        CrateSummary {
            name: "synapse-verify".into(),
            layer: "Verifier".into(),
            role: "Independent witness checker (10 adversarial mutations blocked)".into(),
            status: "verified".into(),
        },
        CrateSummary {
            name: "synapse-cpu".into(),
            layer: "Backend".into(),
            role: "BudgetedAllocator, reference & tiled Conv2D, MaxPool, CE".into(),
            status: "verified".into(),
        },
        CrateSummary {
            name: "synapse-runtime".into(),
            layer: "Runtime".into(),
            role: "Joint Tile+Checkpoint Planner, Dijkstra/Bellman-Ford, 32-layer MLP".into(),
            status: "verified".into(),
        },
        CrateSummary {
            name: "synapse-autodiff".into(),
            layer: "Differentiation".into(),
            role: "Dual, Jet2, Tape, mixed-mode DiffJet2, VAL-03 oracle".into(),
            status: "verified".into(),
        },
        CrateSummary {
            name: "synapse-pinn".into(),
            layer: "Scientific ML".into(),
            role: "ODE/PDE PINN solver, Adam + RAR + L-BFGS, inverse modeling".into(),
            status: "verified".into(),
        },
        CrateSummary {
            name: "synapse-corrosion".into(),
            layer: "Engineering".into(),
            role: "Hybrid CR_phys*exp(g), ILI/UT fusion, Remaining Life & PoF".into(),
            status: "verified".into(),
        },
    ];

    DoctorResponse {
        framework_version: env!("CARGO_PKG_VERSION").into(),
        os: env::consts::OS.into(),
        arch: env::consts::ARCH.into(),
        logical_cpus: cpus,
        python_required: false,
        backend_name: manifest.backend_name,
        recommended_profile: "CPU-8G (host <= 2 GiB, workspace 64-128 MiB)".into(),
        capabilities: manifest.entries,
        crates,
    }
}

#[derive(Serialize)]
pub struct AdCheckRow {
    pub name: String,
    pub ad_value: String,
    pub reference_value: String,
    pub error: f64,
    pub passed: bool,
    pub detail: String,
}

#[derive(Serialize)]
pub struct VerifyAdResponse {
    pub all_passed: bool,
    pub checks: Vec<AdCheckRow>,
    pub identifiability_ok: String,
    pub identifiability_negative: String,
}

pub fn handle_verify_ad() -> VerifyAdResponse {
    let x0 = 1.25;
    let (_, d1) = forward_derivative(|x| x.sin() * x.exp() + x.tanh(), x0);
    let num_d1 = numdiff::central_diff(|x| x.sin() * x.exp() + x.tanh(), x0, 1e-6);
    let err1 = (d1 - num_d1).abs();

    let (_, _, d2) = forward_second_derivative(|x| (x * 2.0).tanh() + x.cos(), x0);
    let num_d2 = numdiff::central_diff2(|x| (x * 2.0).tanh() + x.cos(), x0, 1e-4);
    let err2 = (d2 - num_d2).abs();

    let mlp = MLP::builder()
        .input_dim(2)
        .hidden_layers(&[8, 8])
        .output_dim(1)
        .activation(Activation::Tanh)
        .seed(42)
        .build()
        .unwrap();
    let pt = [0.35, 0.62];
    let mut tape = Tape::new();
    let p_vars = tape.vars(mlp.params());
    let jet_x = mlp.forward_diff_jet2(&mut tape, &p_vars, &pt, 0)[0];
    let jet_t = mlp.forward_diff_jet2(&mut tape, &p_vars, &pt, 1)[0];
    let a_uxx = tape.scale(jet_x.d2, 0.1);
    let res = tape.sub(jet_t.d1, a_uxx);
    let loss = tape.square(res);
    let ad_grads = tape.backward(loss).wrt_slice(&p_vars);

    let eval_num = |params: &[f64]| {
        let mut m = mlp.clone();
        m.set_params(params).unwrap();
        let u_xx = m.eval_jet2(&pt, 0)[0].d2;
        let u_t = m.eval_jet2(&pt, 1)[0].d1;
        (u_t - 0.1 * u_xx).powi(2)
    };
    let num_grads = numdiff::numerical_gradient(eval_num, mlp.params(), 1e-6);
    let max_grad_err = ad_grads
        .iter()
        .zip(num_grads.as_slice().iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);

    let val03_pts = vec![(0.2, 0.3), (0.5, 0.7), (0.8, 0.4), (0.35, 0.9)];
    let val03 = run_val03_mixed_derivative_witness([1.2, 2.1, 0.3, 0.7, 0.1], 0.4, &val03_pts);

    let id_ok = analyze_heat_identifiability(0.4, &val03_pts, Some(0.01));
    let id_bad =
        analyze_heat_identifiability(0.4, &[(0.0, 0.5), (1.0, 0.5), (0.5, 0.0)], Some(0.01));

    let checks = vec![
        AdCheckRow {
            name: "Forward Dual 1st derivative".into(),
            ad_value: format!("{d1:.10}"),
            reference_value: format!("{num_d1:.10}"),
            error: err1,
            passed: err1 < 1e-7,
            detail: "sin(x)*exp(x) + tanh(x) at x=1.25".into(),
        },
        AdCheckRow {
            name: "Forward Jet2 2nd derivative".into(),
            ad_value: format!("{d2:.10}"),
            reference_value: format!("{num_d2:.10}"),
            error: err2,
            passed: err2 < 1e-5,
            detail: "tanh(2x) + cos(x) at x=1.25".into(),
        },
        AdCheckRow {
            name: "Mixed-mode MLP PDE gradient".into(),
            ad_value: format!("{} params", mlp.num_params()),
            reference_value: "Central FD".into(),
            error: max_grad_err,
            passed: max_grad_err < 1e-6,
            detail: "Exact ∂/∂θ (∂u/∂t - 0.1 ∂²u/∂x²)² via DiffJet2 + Tape".into(),
        },
        AdCheckRow {
            name: "PRD VAL-03 analytic witness".into(),
            ad_value: format!("{:.10}", val03.ad_grad_b),
            reference_value: format!("{:.10}", val03.analytic_grad_b),
            error: val03.abs_error,
            passed: val03.abs_error < 1e-11 && val03.mean_sq_residual > 0.1,
            detail: format!(
                "Non-zero residual (mean r²={:.4}) exact ∂L/∂b check",
                val03.mean_sq_residual
            ),
        },
    ];

    let all_passed = checks.iter().all(|c| c.passed)
        && id_ok.locally_identifiable
        && !id_bad.locally_identifiable;

    VerifyAdResponse {
        all_passed,
        checks,
        identifiability_ok: id_ok.diagnostic,
        identifiability_negative: id_bad.diagnostic,
    }
}

#[derive(Deserialize)]
pub struct PinnRunRequest {
    #[serde(default = "default_problem")]
    pub problem: String,
    #[serde(default = "default_alpha")]
    pub alpha: f64,
    #[serde(default = "default_collocation")]
    pub collocation_points: usize,
    #[serde(default = "default_epochs")]
    pub epochs: usize,
    #[serde(default = "default_lbfgs")]
    pub lbfgs_iters: usize,
    #[serde(default)]
    pub use_rar: bool,
}

fn default_problem() -> String {
    "heat".into()
}
fn default_alpha() -> f64 {
    0.1
}
fn default_collocation() -> usize {
    120
}
fn default_epochs() -> usize {
    500
}
fn default_lbfgs() -> usize {
    100
}

#[derive(Serialize)]
pub struct CurvePoint {
    pub x: f64,
    pub predicted: f64,
    pub exact: f64,
    pub abs_error: f64,
}

#[derive(Serialize)]
pub struct LossPoint {
    pub epoch: usize,
    pub total: f64,
    pub physics: f64,
    pub bc_ic: f64,
}

#[derive(Serialize)]
pub struct PinnRunResponse {
    pub problem_label: String,
    pub equation: String,
    pub metrics: ValidationMetrics,
    pub final_loss: f64,
    pub elapsed_secs: f64,
    pub alpha_identified: Option<f64>,
    pub alpha_error_pct: Option<f64>,
    pub loss_curve: Vec<LossPoint>,
    pub slice_label: String,
    pub solution_curve: Vec<CurvePoint>,
}

pub fn handle_pinn_run(req: PinnRunRequest) -> std::result::Result<PinnRunResponse, String> {
    let col = req.collocation_points.clamp(30, 400);
    let epochs = req.epochs.clamp(100, 1500);
    let lbfgs = req.lbfgs_iters.clamp(0, 250);
    let alpha = req.alpha.clamp(0.02, 1.0);

    match req.problem.as_str() {
        "decay" => {
            let k = 1.5;
            let domain = Interval::new(0.0, 2.0);
            let model = MLP::builder()
                .input_dim(1)
                .hidden_layers(&[20, 20])
                .output_dim(1)
                .activation(Activation::Tanh)
                .seed(42)
                .build()
                .map_err(|e| e.to_string())?;
            let eq = ODE::new(move |ctx| {
                let u = ctx.u();
                let u_t = ctx.grad(Axis::Time);
                let ku = ctx.scale(u, k);
                ctx.add(u_t, ku)
            });
            let problem = Problem::new(domain, eq).initial_value(1.0);
            let sol = PINNSolver::builder()
                .model(model)
                .problem(problem)
                .collocation_points(col.min(100))
                .sampling(SamplingStrategy::Uniform)
                .optimizer(Adam::new(5e-3))
                .epochs(epochs)
                .lbfgs_iters(lbfgs)
                .loss_weights(LossWeights::new(1.0, 1.0, 1.0, 10.0))
                .build()
                .map_err(|e| e.to_string())?
                .train()
                .map_err(|e| e.to_string())?;

            let pts: Vec<Vec<f64>> = (0..=50).map(|i| vec![2.0 * i as f64 / 50.0]).collect();
            let exact_fn = |p: &[f64]| (-k * p[0]).exp();
            let metrics = sol.validate(&pts, exact_fn).map_err(|e| e.to_string())?;
            let curve = pts
                .iter()
                .map(|p| {
                    let pred = sol.predict(p);
                    let ex = exact_fn(p);
                    CurvePoint {
                        x: p[0],
                        predicted: pred,
                        exact: ex,
                        abs_error: (pred - ex).abs(),
                    }
                })
                .collect();
            Ok(build_pinn_resp(
                "Exponential decay ODE",
                "du/dt + 1.5 u = 0, u(0) = 1",
                metrics,
                &sol,
                None,
                None,
                "Time t in [0, 2]",
                curve,
            ))
        }
        "harmonic" => {
            let omega = 2.0;
            let domain = Interval::new(0.0, PI);
            let model = MLP::builder()
                .input_dim(1)
                .hidden_layers(&[24, 24])
                .output_dim(1)
                .activation(Activation::Tanh)
                .seed(11)
                .build()
                .map_err(|e| e.to_string())?;
            let eq = ODE::new(move |ctx| {
                let u = ctx.u();
                let u_tt = ctx.grad2(Axis::Time);
                let w2u = ctx.scale(u, omega * omega);
                ctx.add(u_tt, w2u)
            });
            let problem = Problem::new(domain, eq)
                .initial_value(1.0)
                .initial_derivative(|_| 0.0);
            let sol = PINNSolver::builder()
                .model(model)
                .problem(problem)
                .collocation_points(col.min(100))
                .sampling(SamplingStrategy::Uniform)
                .optimizer(Adam::new(5e-3))
                .epochs(epochs)
                .lbfgs_iters(lbfgs)
                .loss_weights(LossWeights::new(1.0, 1.0, 1.0, 20.0))
                .build()
                .map_err(|e| e.to_string())?
                .train()
                .map_err(|e| e.to_string())?;

            let pts: Vec<Vec<f64>> = (0..=50).map(|i| vec![PI * i as f64 / 50.0]).collect();
            let exact_fn = |p: &[f64]| (omega * p[0]).cos();
            let metrics = sol.validate(&pts, exact_fn).map_err(|e| e.to_string())?;
            let curve = pts
                .iter()
                .map(|p| {
                    let pred = sol.predict(p);
                    let ex = exact_fn(p);
                    CurvePoint {
                        x: p[0],
                        predicted: pred,
                        exact: ex,
                        abs_error: (pred - ex).abs(),
                    }
                })
                .collect();
            Ok(build_pinn_resp(
                "Harmonic oscillator ODE",
                "d²u/dt² + 4 u = 0, u(0)=1, u'(0)=0",
                metrics,
                &sol,
                None,
                None,
                "Time t in [0, pi]",
                curve,
            ))
        }
        "poisson" => {
            let domain = Interval::new(0.0, 1.0);
            let model = MLP::builder()
                .input_dim(1)
                .hidden_layers(&[20, 20])
                .output_dim(1)
                .activation(Activation::Tanh)
                .seed(7)
                .build()
                .map_err(|e| e.to_string())?;
            let eq = PDE::new(move |ctx| {
                let x = ctx.coord(Axis::X);
                let u_xx = ctx.grad2(Axis::X);
                ctx.add_const(u_xx, PI * PI * (PI * x).sin())
            });
            let problem = Problem::new(domain, eq)
                .boundary_condition(Boundary::Left, Dirichlet::constant(0.0))
                .boundary_condition(Boundary::Right, Dirichlet::constant(0.0));
            let sol = PINNSolver::builder()
                .model(model)
                .problem(problem)
                .collocation_points(col.min(100))
                .sampling(SamplingStrategy::Uniform)
                .optimizer(Adam::new(5e-3))
                .epochs(epochs)
                .lbfgs_iters(lbfgs)
                .loss_weights(LossWeights::new(1.0, 1.0, 20.0, 1.0))
                .build()
                .map_err(|e| e.to_string())?
                .train()
                .map_err(|e| e.to_string())?;

            let pts: Vec<Vec<f64>> = (0..=50).map(|i| vec![i as f64 / 50.0]).collect();
            let exact_fn = |p: &[f64]| (PI * p[0]).sin();
            let metrics = sol.validate(&pts, exact_fn).map_err(|e| e.to_string())?;
            let curve = pts
                .iter()
                .map(|p| {
                    let pred = sol.predict(p);
                    let ex = exact_fn(p);
                    CurvePoint {
                        x: p[0],
                        predicted: pred,
                        exact: ex,
                        abs_error: (pred - ex).abs(),
                    }
                })
                .collect();
            Ok(build_pinn_resp(
                "1D Poisson equation",
                "-d²u/dx² = pi² sin(pi x), u(0)=u(1)=0",
                metrics,
                &sol,
                None,
                None,
                "Position x in [0, 1]",
                curve,
            ))
        }
        "inverse_heat" => {
            let alpha_true = alpha;
            let alpha_init = (alpha_true * 3.0).min(0.8);
            let domain = SpaceTime::new(Interval::new(0.0, 1.0), Interval::new(0.0, 1.0));
            let mut rng = Rng::from_seed(777);
            let mut obs = Vec::new();
            for ix in 1..=7 {
                for it in 1..=5 {
                    let x = ix as f64 / 8.0;
                    let t = it as f64 / 6.0;
                    let exact = (PI * x).sin() * (-alpha_true * PI * PI * t).exp();
                    obs.push(Observation::new(vec![x, t], exact + rng.normal_dist(0.0, 0.002)));
                }
            }
            let model = MLP::builder()
                .input_dim(2)
                .hidden_layers(&[20, 20])
                .output_dim(1)
                .activation(Activation::Tanh)
                .seed(21)
                .build()
                .map_err(|e| e.to_string())?;
            let eq = PDE::new(|ctx| {
                let u_t = ctx.grad(Axis::Time);
                let u_xx = ctx.grad2(Axis::X);
                let a = ctx.param(0);
                let diff = ctx.mul(a, u_xx);
                ctx.sub(u_t, diff)
            });
            let problem = Problem::new(domain, eq)
                .boundary_condition(Boundary::Left, Dirichlet::constant(0.0))
                .boundary_condition(Boundary::Right, Dirichlet::constant(0.0))
                .initial_condition(|x| (PI * x).sin())
                .observations(obs)
                .inverse_param("alpha", alpha_init);

            let sol = PINNSolver::builder()
                .model(model)
                .problem(problem)
                .collocation_points(col)
                .boundary_points(24)
                .initial_points(24)
                .sampling(SamplingStrategy::LatinHypercube)
                .optimizer(Adam::new(5e-3))
                .epochs(epochs)
                .lbfgs_iters(lbfgs)
                .loss_weights(LossWeights::new(25.0, 1.0, 10.0, 10.0))
                .build()
                .map_err(|e| e.to_string())?
                .train()
                .map_err(|e| e.to_string())?;

            let alpha_est = sol.inverse_param("alpha").unwrap_or(f64::NAN);
            let alpha_err = ((alpha_est - alpha_true) / alpha_true).abs() * 100.0;
            let exact_fn = |p: &[f64]| (PI * p[0]).sin() * (-alpha_true * PI * PI * p[1]).exp();
            let mut grid = Vec::new();
            for ix in 0..=20 {
                for it in 0..=20 {
                    grid.push(vec![ix as f64 / 20.0, it as f64 / 20.0]);
                }
            }
            let metrics = sol.validate(&grid, exact_fn).map_err(|e| e.to_string())?;
            let curve = (0..=40)
                .map(|i| {
                    let x = i as f64 / 40.0;
                    let p = [x, 0.5];
                    let pred = sol.predict(&p);
                    let ex = exact_fn(&p);
                    CurvePoint {
                        x,
                        predicted: pred,
                        exact: ex,
                        abs_error: (pred - ex).abs(),
                    }
                })
                .collect();
            Ok(build_pinn_resp(
                "Inverse heat equation",
                &format!(
                    "Identify alpha (true={alpha_true:.3}, init={alpha_init:.3}) from noisy sensors"
                ),
                metrics,
                &sol,
                Some(alpha_est),
                Some(alpha_err),
                "Spatial profile u(x, t=0.5)",
                curve,
            ))
        }
        _ => {
            let nu = if req.problem == "val02_heat" {
                0.4
            } else {
                alpha
            };
            let domain = SpaceTime::new(Interval::new(0.0, 1.0), Interval::new(0.0, 1.0));
            let model = MLP::builder()
                .input_dim(2)
                .hidden_layers(&[20, 20])
                .output_dim(1)
                .activation(Activation::Tanh)
                .seed(41)
                .build()
                .map_err(|e| e.to_string())?;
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

            let mut builder = PINNSolver::builder()
                .model(model)
                .problem(problem)
                .collocation_points(col)
                .boundary_points(28)
                .initial_points(28)
                .sampling(SamplingStrategy::LatinHypercube)
                .optimizer(Adam::new(5e-3))
                .epochs(epochs)
                .lbfgs_iters(lbfgs)
                .loss_weights(LossWeights::new(1.0, 1.0, 18.0, 18.0));

            if req.use_rar {
                builder = builder.adaptive_refinement((epochs / 2).max(100), 200, 16);
            }
            let sol = builder
                .build()
                .map_err(|e| e.to_string())?
                .train()
                .map_err(|e| e.to_string())?;

            let exact_fn = |p: &[f64]| (PI * p[0]).sin() * (-nu * PI * PI * p[1]).exp();
            let mut grid = Vec::new();
            for ix in 0..=20 {
                for it in 0..=20 {
                    grid.push(vec![ix as f64 / 20.0, it as f64 / 20.0]);
                }
            }
            let metrics = sol.validate(&grid, exact_fn).map_err(|e| e.to_string())?;
            let curve = (0..=40)
                .map(|i| {
                    let x = i as f64 / 40.0;
                    let p = [x, 0.5];
                    let pred = sol.predict(&p);
                    let ex = exact_fn(&p);
                    CurvePoint {
                        x,
                        predicted: pred,
                        exact: ex,
                        abs_error: (pred - ex).abs(),
                    }
                })
                .collect();
            let label = if req.problem == "val02_heat" {
                "PRD VAL-02 heat equation (nu=0.4)"
            } else {
                "1D heat equation PDE"
            };
            Ok(build_pinn_resp(
                label,
                &format!("∂u/∂t - {nu:.3} ∂²u/∂x² = 0 on [0,1]x[0,1]"),
                metrics,
                &sol,
                None,
                None,
                "Spatial profile u(x, t=0.5)",
                curve,
            ))
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn build_pinn_resp(
    label: &str,
    equation: &str,
    metrics: ValidationMetrics,
    sol: &Solution,
    alpha_identified: Option<f64>,
    alpha_error_pct: Option<f64>,
    slice_label: &str,
    solution_curve: Vec<CurvePoint>,
) -> PinnRunResponse {
    let loss_curve = sol
        .history
        .records
        .iter()
        .map(|r| LossPoint {
            epoch: r.epoch,
            total: r.total_loss,
            physics: r.physics_loss,
            bc_ic: r.bc_loss + r.ic_loss,
        })
        .collect();

    PinnRunResponse {
        problem_label: label.into(),
        equation: equation.into(),
        metrics,
        final_loss: sol.history.final_loss,
        elapsed_secs: sol.history.elapsed_secs,
        alpha_identified,
        alpha_error_pct,
        loss_curve,
        slice_label: slice_label.into(),
        solution_curve,
    }
}

#[derive(Deserialize)]
pub struct PlannerRunRequest {
    #[serde(default = "default_budget_units")]
    pub budget_units: usize,
}
fn default_budget_units() -> usize {
    20
}

#[derive(Serialize)]
pub struct PolicyPlanSummary {
    pub policy: String,
    pub status: String,
    pub feasible: bool,
    pub verified_cost: Option<u64>,
    pub bellman_ford_cost: Option<u64>,
    pub verified_peak: Option<usize>,
    pub recompute_count: usize,
    pub actions: Vec<String>,
    pub reason: Option<String>,
}

#[derive(Serialize)]
pub struct PlannerRunResponse {
    pub budget_units: usize,
    pub graph_hash: String,
    pub joint: PolicyPlanSummary,
    pub fastest_first: PolicyPlanSummary,
}

pub fn handle_planner_run(req: PlannerRunRequest) -> PlannerRunResponse {
    let (graph, reg, _) = build_synthetic_joint_counterexample();
    let budget = MemoryBudget::host_bytes_exact(req.budget_units.clamp(8, 40));
    let dreq = DerivativeRequest::primal(vec![NodeId(4)]);

    let run_policy = |policy: PlannerPolicy, label: &str| -> PolicyPlanSummary {
        let out = JointPlanner::plan_exact(
            &graph,
            &reg,
            budget,
            dreq.clone(),
            BTreeMap::new(),
            policy,
        );
        let bf = JointPlanner::bellman_ford_min_cost(
            &graph,
            &reg,
            budget,
            DerivativeOrder::Primal,
            policy,
        );
        match out {
            PlanOutcome::VerifiedPlan {
                witness,
                verified_peak_bytes,
                verified_total_cost,
                recompute_count,
            } => {
                let actions = witness
                    .actions
                    .iter()
                    .map(|a| match a {
                        ScheduleAction::Compute {
                            node, kernel_id, ..
                        } => {
                            let name = graph
                                .node(*node)
                                .map(|n| n.name.as_str())
                                .unwrap_or("?");
                            format!("Compute {name} via {}", kernel_id.0)
                        }
                        ScheduleAction::Free { node, .. } => {
                            let name = graph
                                .node(*node)
                                .map(|n| n.name.as_str())
                                .unwrap_or("?");
                            format!("Free {name}")
                        }
                        ScheduleAction::Fence { fence_id } => format!("Fence #{fence_id}"),
                    })
                    .collect();
                PolicyPlanSummary {
                    policy: label.into(),
                    status: "VerifiedPlan".into(),
                    feasible: true,
                    verified_cost: Some(verified_total_cost),
                    bellman_ford_cost: bf,
                    verified_peak: Some(verified_peak_bytes),
                    recompute_count,
                    actions,
                    reason: None,
                }
            }
            PlanOutcome::ProvenInfeasibleWithinModel { reason, .. } => PolicyPlanSummary {
                policy: label.into(),
                status: "ProvenInfeasible".into(),
                feasible: false,
                verified_cost: None,
                bellman_ford_cost: bf,
                verified_peak: None,
                recompute_count: 0,
                actions: vec![],
                reason: Some(reason),
            },
            PlanOutcome::NoPlanFound { reason, .. } => PolicyPlanSummary {
                policy: label.into(),
                status: "NoPlanFound".into(),
                feasible: false,
                verified_cost: None,
                bellman_ford_cost: bf,
                verified_peak: None,
                recompute_count: 0,
                actions: vec![],
                reason: Some(reason),
            },
        }
    };

    PlannerRunResponse {
        budget_units: budget.host_bytes,
        graph_hash: format!("{:#018x}", graph.structural_hash()),
        joint: run_policy(PlannerPolicy::JointTileAndCheckpoint, "Joint tile + checkpoint"),
        fastest_first: run_policy(PlannerPolicy::FastestKernelOnly, "Fastest kernel first"),
    }
}

#[derive(Serialize)]
pub struct CnnSweepItem {
    pub label: String,
    pub tile_rows: usize,
    pub workspace_mib: f64,
    pub tensor_payload_mib: f64,
    pub elapsed_ms: f64,
    pub max_abs_error: f32,
}

#[derive(Serialize)]
pub struct CnnSweepResponse {
    pub workspace_reduction_factor: f64,
    pub rows: Vec<CnnSweepItem>,
}

pub fn handle_cnn_sweep() -> std::result::Result<CnnSweepResponse, String> {
    let rows = run_tiled_cnn_sweep(42).map_err(|e| e.to_string())?;
    let full_ws = rows.first().map(|r| r.workspace_mib).unwrap_or(1.0);
    let tile4_ws = rows
        .iter()
        .find(|r| r.tile_rows == 4)
        .map(|r| r.workspace_mib)
        .unwrap_or(1.0);
    Ok(CnnSweepResponse {
        workspace_reduction_factor: full_ws / tile4_ws.max(1e-9),
        rows: rows
            .into_iter()
            .map(|r| CnnSweepItem {
                label: r.label,
                tile_rows: r.tile_rows,
                workspace_mib: r.workspace_mib,
                tensor_payload_mib: r.tensor_payload_mib,
                elapsed_ms: r.elapsed_ms,
                max_abs_error: r.max_abs_error,
            })
            .collect(),
    })
}

#[derive(Serialize)]
pub struct CkptMlpRow {
    pub label: String,
    pub interval: usize,
    pub activation_mib: f64,
    pub payload_mib: f64,
    pub forward_evals: usize,
    pub elapsed_ms: f64,
    pub max_grad_err: f64,
}

#[derive(Serialize)]
pub struct CkptMlpResponse {
    pub activation_reduction_factor: f64,
    pub rows: Vec<CkptMlpRow>,
}

pub fn handle_checkpoint_mlp() -> CkptMlpResponse {
    let mlp = DeepCheckpointedMlp::new(32, 64, 42);
    let x = vec![0.25_f64; 32 * 64];
    let y = vec![0.10_f64; 32 * 64];
    let base = mlp.forward_backward(&x, &y, 32, 1);

    let mut rows = Vec::new();
    let mut act_k6 = base.activation_bytes as f64;
    for &k in &[1usize, 2, 4, 6, 8, 16] {
        let res = mlp.forward_backward(&x, &y, 32, k);
        let max_err = res
            .grad_weights
            .iter()
            .zip(base.grad_weights.iter())
            .flat_map(|(a, b)| a.iter().zip(b.iter()).map(|(u, v)| (u - v).abs()))
            .fold(0.0_f64, f64::max);
        if k == 6 {
            act_k6 = res.activation_bytes as f64;
        }
        rows.push(CkptMlpRow {
            label: if k == 1 {
                "save_all".into()
            } else {
                format!("checkpoint_{k}")
            },
            interval: k,
            activation_mib: res.activation_bytes as f64 / (1024.0 * 1024.0),
            payload_mib: res.total_payload_bytes as f64 / (1024.0 * 1024.0),
            forward_evals: res.forward_layer_evals,
            elapsed_ms: res.elapsed_ms,
            max_grad_err: max_err,
        });
    }

    CkptMlpResponse {
        activation_reduction_factor: (base.activation_bytes as f64) / act_k6.max(1.0),
        rows,
    }
}

#[derive(Deserialize)]
pub struct CnnTrainRequest {
    #[serde(default = "default_eff_batch")]
    pub effective_batch: usize,
    #[serde(default = "default_mb")]
    pub microbatch: usize,
    #[serde(default = "default_tile")]
    pub tile_rows: usize,
    #[serde(default = "default_steps")]
    pub steps: usize,
    #[serde(default = "default_ws_mib")]
    pub workspace_budget_mib: usize,
}
fn default_eff_batch() -> usize {
    16
}
fn default_mb() -> usize {
    4
}
fn default_tile() -> usize {
    4
}
fn default_steps() -> usize {
    10
}
fn default_ws_mib() -> usize {
    16
}

#[derive(Serialize)]
pub struct CnnStepMetric {
    pub step: usize,
    pub loss: f32,
    pub accuracy: f64,
}

#[derive(Serialize)]
pub struct CnnTrainResponse {
    pub num_params: usize,
    pub effective_batch: usize,
    pub microbatch: usize,
    pub tile_rows: usize,
    pub peak_workspace_mib: f64,
    pub final_loss: f32,
    pub final_accuracy: f64,
    pub history: Vec<CnnStepMetric>,
    pub manifest: RunManifest,
}

pub fn handle_cnn_train(req: CnnTrainRequest) -> std::result::Result<CnnTrainResponse, String> {
    let eff = req.effective_batch.clamp(4, 32);
    let mb = req.microbatch.clamp(1, eff);
    let tile = req.tile_rows.clamp(1, 28);
    let steps = req.steps.clamp(2, 20);
    let ws_mib = req.workspace_budget_mib.clamp(1, 128);

    let mut model = CnnF1::new(41);
    let mut optim = CnnAdamState::new(1e-3);
    let budget = MemoryBudget::host_mib(128).with_workspace_mib(ws_mib);
    let alloc = BudgetedAllocator::new(budget);

    let mut rng = Rng::from_seed(2026);
    let mut images = vec![0.0_f32; eff * 28 * 28];
    let mut labels = vec![0usize; eff];
    for b in 0..eff {
        let cls = b % 10;
        labels[b] = cls;
        let band = (cls * 2 + 3).min(24);
        for r in 0..28 {
            for c in 0..28 {
                let sig = if r >= band && r < band + 3 && c >= 4 && c < 24 {
                    0.85
                } else {
                    0.05
                };
                images[b * 28 * 28 + r * 28 + c] =
                    (sig + rng.uniform_range(-0.05, 0.05)) as f32;
            }
        }
    }

    let mut history = Vec::with_capacity(steps);
    let mut final_loss = 0.0_f32;
    let mut final_acc = 0.0_f64;

    for step in 1..=steps {
        let (loss, grads) = model
            .forward_backward_microbatch(&images, &labels, mb, tile, Some(&alloc))
            .map_err(|e| e.to_string())?;
        optim.step(&mut model, &grads);
        let acc = model
            .accuracy(&images, &labels, tile)
            .map_err(|e| e.to_string())?;
        final_loss = loss;
        final_acc = acc;
        history.push(CnnStepMetric {
            step,
            loss,
            accuracy: acc,
        });
    }

    let mem = alloc.report(MemoryDomain::HostRam);
    let session = Session::builder()
        .memory(budget)
        .dtype(DType::F32)
        .seed(41)
        .build()
        .map_err(|e| e.to_string())?;
    let mut metrics = BTreeMap::new();
    metrics.insert("final_loss".into(), final_loss as f64);
    metrics.insert("final_accuracy".into(), final_acc);
    metrics.insert("num_params".into(), model.num_params() as f64);
    let manifest = session.create_manifest(
        "cnn_f1_studio_run",
        0xC001_F100,
        mem,
        metrics,
        vec![format!("effective_batch={eff}, microbatch={mb}, tile_rows={tile}")],
    );

    Ok(CnnTrainResponse {
        num_params: model.num_params(),
        effective_batch: eff,
        microbatch: mb,
        tile_rows: tile,
        peak_workspace_mib: mem.peak_reserved_bytes as f64 / (1024.0 * 1024.0),
        final_loss,
        final_accuracy: final_acc,
        history,
        manifest,
    })
}

#[derive(Deserialize)]
pub struct CorrosionRunRequest {
    #[serde(default = "default_h0")]
    pub initial_thickness_mm: f64,
    #[serde(default = "default_hmin")]
    pub min_allowable_thickness_mm: f64,
    #[serde(default = "default_mech")]
    pub mechanistic_model: String,
    #[serde(default = "default_prior_cr")]
    pub prior_rate: f64,
    #[serde(default = "default_obs_cr")]
    pub observed_rate: f64,
    #[serde(default = "default_horizon")]
    pub horizon_years: f64,
    #[serde(default = "default_temp")]
    pub temperature_c: f64,
    #[serde(default = "default_ph")]
    pub ph: f64,
    #[serde(default = "default_pco2")]
    pub pco2_bar: f64,
    #[serde(default = "default_wc")]
    pub water_cut: f64,
}
fn default_h0() -> f64 {
    12.7
}
fn default_hmin() -> f64 {
    6.0
}
fn default_mech() -> String {
    "constant".into()
}
fn default_prior_cr() -> f64 {
    0.25
}
fn default_obs_cr() -> f64 {
    0.35
}
fn default_horizon() -> f64 {
    25.0
}
fn default_temp() -> f64 {
    60.0
}
fn default_ph() -> f64 {
    5.0
}
fn default_pco2() -> f64 {
    1.2
}
fn default_wc() -> f64 {
    0.4
}

pub fn handle_corrosion_run(
    req: CorrosionRunRequest,
) -> std::result::Result<RemainingLifeReport, String> {
    let h0 = req.initial_thickness_mm.clamp(5.0, 40.0);
    let h_min = req.min_allowable_thickness_mm.clamp(1.0, h0 - 0.5);
    let obs_cr = req.observed_rate.clamp(0.05, 2.0);
    let cond = OperatingConditions {
        temperature_c: req.temperature_c,
        ph: req.ph,
        pco2_bar: req.pco2_bar,
        water_cut: req.water_cut,
        ..Default::default()
    };

    let inspections = vec![
        InspectionMeasurement::ili(2.0, (h0 - obs_cr * 2.0).max(0.5), 0.12, cond),
        InspectionMeasurement::ut(4.0, (h0 - obs_cr * 4.0).max(0.5), 0.06, cond),
        InspectionMeasurement::ili(6.0, (h0 - obs_cr * 6.0).max(0.5), 0.12, cond),
        InspectionMeasurement::ut(8.0, (h0 - obs_cr * 8.0).max(0.5), 0.06, cond),
        InspectionMeasurement::ut(10.0, (h0 - obs_cr * 10.0).max(0.5), 0.06, cond),
    ];

    let cfg = CorrosionConfig {
        initial_thickness_mm: h0,
        min_allowable_thickness_mm: h_min,
        horizon_years: req.horizon_years.clamp(10.0, 50.0),
        collocation_points: 45,
        epochs: 650,
        lbfgs_iters: 80,
        ..Default::default()
    };

    let report = if req.mechanistic_model == "de_waard_milliams" {
        let mech = DeWaardMilliamsModel {
            inhibitor_efficiency: 0.90,
        };
        HybridCorrosionModel::fit(&mech, cond, &inspections, cfg)
            .map_err(|e| e.to_string())?
            .1
    } else {
        let mech = ConstantRateModel::new(req.prior_rate.clamp(0.05, 2.0));
        HybridCorrosionModel::fit(&mech, cond, &inspections, cfg)
            .map_err(|e| e.to_string())?
            .1
    };

    Ok(report)
}
