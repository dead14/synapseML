use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

use synapse_physics::prelude::*;

use crate::api::LossPoint;
use crate::expr::Expr;

struct StoredPredictor {
    mode: String,
    solution: Solution,
}

static STORE: OnceLock<Mutex<HashMap<String, StoredPredictor>>> = OnceLock::new();
static NEXT_MODEL_ID: AtomicUsize = AtomicUsize::new(1);

fn store() -> &'static Mutex<HashMap<String, StoredPredictor>> {
    STORE.get_or_init(|| Mutex::new(HashMap::new()))
}

#[derive(Deserialize)]
pub struct CustomTrainRequest {
    #[serde(default = "def_mode")]
    pub mode: String, // "ode_1d" | "pde_2d"
    #[serde(default)]
    pub x_min: f64,
    #[serde(default = "def_one")]
    pub x_max: f64,
    #[serde(default)]
    pub t_min: f64,
    #[serde(default = "def_one")]
    pub t_max: f64,
    pub equation: String,
    #[serde(default)]
    pub ic_expr: String,
    #[serde(default)]
    pub ic_deriv_expr: String,
    #[serde(default)]
    pub bc_left_expr: String,
    #[serde(default)]
    pub bc_right_expr: String,
    #[serde(default)]
    pub use_inverse_param: bool,
    #[serde(default = "def_inv")]
    pub inverse_init: f64,
    #[serde(default)]
    pub csv_observations: String,
    #[serde(default = "def_width")]
    pub hidden_width: usize,
    #[serde(default = "def_col")]
    pub collocation_points: usize,
    #[serde(default = "def_epochs")]
    pub epochs: usize,
    #[serde(default = "def_lbfgs")]
    pub lbfgs_iters: usize,
}

fn def_mode() -> String {
    "pde_2d".into()
}
fn def_one() -> f64 {
    1.0
}
fn def_inv() -> f64 {
    0.35
}
fn def_width() -> usize {
    24
}
fn def_col() -> usize {
    120
}
fn def_epochs() -> usize {
    500
}
fn def_lbfgs() -> usize {
    100
}

#[derive(Serialize)]
pub struct CustomPreviewPoint {
    pub coord: f64,
    pub predicted: f64,
}

#[derive(Serialize)]
pub struct CustomTrainResponse {
    pub model_id: String,
    pub mode: String,
    pub equation: String,
    pub num_params: usize,
    pub num_observations: usize,
    pub final_loss: f64,
    pub final_physics_loss: f64,
    pub elapsed_secs: f64,
    pub inverse_param_estimated: Option<f64>,
    pub loss_curve: Vec<LossPoint>,
    pub slice_label: String,
    pub preview_curve: Vec<CustomPreviewPoint>,
}

#[derive(Deserialize)]
pub struct CustomPredictRequest {
    pub model_id: String,
    #[serde(default)]
    pub x: f64,
    #[serde(default)]
    pub t: f64,
}

#[derive(Serialize)]
pub struct CustomPredictResponse {
    pub model_id: String,
    pub coords: Vec<f64>,
    pub value: f64,
    pub du_dx: Option<f64>,
    pub du_dt: f64,
    pub d2u_dx2: Option<f64>,
    pub d2u_dt2: f64,
}

fn parse_csv_observations(csv: &str, expected_dim: usize) -> std::result::Result<Vec<Observation>, String> {
    let mut obs = Vec::new();
    for (line_no, raw) in csv.lines().enumerate() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let cols: Vec<&str> = line
            .split(|c| c == ',' || c == ';' || c == '\t')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect();
        // Skip header row if first token is non-numeric
        if line_no == 0 && cols.first().and_then(|s| s.parse::<f64>().ok()).is_none() {
            continue;
        }
        if cols.len() < expected_dim + 1 {
            return Err(format!(
                "CSV line {} needs {} numeric columns ({}), got {}",
                line_no + 1,
                expected_dim + 1,
                if expected_dim == 1 { "t, u" } else { "x, t, u" },
                cols.len()
            ));
        }
        let mut coords = Vec::with_capacity(expected_dim);
        for c in cols.iter().take(expected_dim) {
            let v: f64 = c
                .parse()
                .map_err(|_| format!("Invalid number '{c}' on CSV line {}", line_no + 1))?;
            coords.push(v);
        }
        let target: f64 = cols[expected_dim].parse().map_err(|_| {
            format!(
                "Invalid target value '{}' on CSV line {}",
                cols[expected_dim],
                line_no + 1
            )
        })?;
        obs.push(Observation::new(coords, target));
    }
    Ok(obs)
}

pub fn handle_custom_train(req: CustomTrainRequest) -> std::result::Result<CustomTrainResponse, String> {
    let is_2d = req.mode != "ode_1d";
    let eq_ast = Expr::parse(&req.equation)?;
    let use_inv = req.use_inverse_param || eq_ast.uses_inverse_param();
    eq_ast.validate_residual(use_inv)?;

    if req.t_max <= req.t_min {
        return Err("t_max must be greater than t_min".into());
    }
    if is_2d && req.x_max <= req.x_min {
        return Err("x_max must be greater than x_min".into());
    }

    let dim = if is_2d { 2 } else { 1 };
    let observations = parse_csv_observations(&req.csv_observations, dim)?;
    let num_obs = observations.len();

    let domain: Domain = if is_2d {
        SpaceTime::new(
            Interval::new(req.x_min, req.x_max),
            Interval::new(req.t_min, req.t_max),
        )
        .into()
    } else {
        Interval::new(req.t_min, req.t_max).into()
    };

    let width = req.hidden_width.clamp(8, 48);
    let model = MLP::builder()
        .input_dim(dim)
        .hidden_layers(&[width, width])
        .output_dim(1)
        .activation(Activation::Tanh)
        .seed(42)
        .build()
        .map_err(|e| e.to_string())?;
    let num_params = model.num_params();

    let eq_clone = eq_ast.clone();
    let equation = PDE::new(move |ctx| eq_clone.eval_residual(ctx));
    let mut problem = Problem::new(domain, equation);

    // Optional Initial Condition u(x, t_min) = ic_expr
    if !req.ic_expr.trim().is_empty() {
        let ic_ast = Expr::parse(&req.ic_expr)?;
        let t_min = req.t_min;
        // Smoke-check evaluation before training
        ic_ast.eval_scalar(req.x_min, t_min)?;
        problem = problem.initial_condition(move |x| ic_ast.eval_scalar(x, t_min).unwrap_or(0.0));
    }

    // Optional Initial Derivative u_t(x, t_min) = ic_deriv_expr
    if !req.ic_deriv_expr.trim().is_empty() {
        let icd_ast = Expr::parse(&req.ic_deriv_expr)?;
        let t_min = req.t_min;
        icd_ast.eval_scalar(req.x_min, t_min)?;
        problem =
            problem.initial_derivative(move |x| icd_ast.eval_scalar(x, t_min).unwrap_or(0.0));
    }

    // Optional Boundary Conditions (for 2D PDE or 1D spatial BVP)
    if !req.bc_left_expr.trim().is_empty() {
        let bcl_ast = Expr::parse(&req.bc_left_expr)?;
        bcl_ast.eval_scalar(req.x_min, req.t_min)?;
        problem = problem.boundary_condition(
            Boundary::Left,
            Dirichlet::func(move |coords| {
                let x = coords[0];
                let t = coords.get(1).copied().unwrap_or(0.0);
                bcl_ast.eval_scalar(x, t).unwrap_or(0.0)
            }),
        );
    }
    if !req.bc_right_expr.trim().is_empty() {
        let bcr_ast = Expr::parse(&req.bc_right_expr)?;
        bcr_ast.eval_scalar(req.x_max, req.t_min)?;
        problem = problem.boundary_condition(
            Boundary::Right,
            Dirichlet::func(move |coords| {
                let x = coords[0];
                let t = coords.get(1).copied().unwrap_or(0.0);
                bcr_ast.eval_scalar(x, t).unwrap_or(0.0)
            }),
        );
    }

    if !observations.is_empty() {
        problem = problem.observations(observations);
    }
    if use_inv {
        problem = problem.inverse_param("p0", req.inverse_init);
    }

    let data_weight = if num_obs > 0 { 25.0 } else { 1.0 };
    let sol = PINNSolver::builder()
        .model(model)
        .problem(problem)
        .collocation_points(req.collocation_points.clamp(30, 300))
        .boundary_points(28)
        .initial_points(28)
        .sampling(if is_2d {
            SamplingStrategy::LatinHypercube
        } else {
            SamplingStrategy::Uniform
        })
        .optimizer(Adam::new(5e-3))
        .epochs(req.epochs.clamp(100, 1500))
        .lbfgs_iters(req.lbfgs_iters.clamp(0, 200))
        .loss_weights(LossWeights::new(data_weight, 1.0, 15.0, 15.0))
        .build()
        .map_err(|e| e.to_string())?
        .train()
        .map_err(|e| e.to_string())?;

    let loss_curve: Vec<LossPoint> = sol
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
    let final_physics_loss = sol
        .history
        .records
        .last()
        .map(|r| r.physics_loss)
        .unwrap_or(sol.history.final_loss);
    let inv_est = sol.inverse_param("p0");

    let (slice_label, preview_curve) = if is_2d {
        let t_mid = 0.5 * (req.t_min + req.t_max);
        let pts = (0..=40)
            .map(|i| {
                let x = req.x_min + (req.x_max - req.x_min) * (i as f64 / 40.0);
                CustomPreviewPoint {
                    coord: x,
                    predicted: sol.predict(&[x, t_mid]),
                }
            })
            .collect();
        (format!("Predicted profile u(x, t={t_mid:.2})"), pts)
    } else {
        let pts = (0..=40)
            .map(|i| {
                let t = req.t_min + (req.t_max - req.t_min) * (i as f64 / 40.0);
                CustomPreviewPoint {
                    coord: t,
                    predicted: sol.predict(&[t]),
                }
            })
            .collect();
        (
            format!("Predicted trajectory u(t) on [{:.2}, {:.2}]", req.t_min, req.t_max),
            pts,
        )
    };

    let final_loss = sol.history.final_loss;
    let elapsed_secs = sol.history.elapsed_secs;

    let id_num = NEXT_MODEL_ID.fetch_add(1, Ordering::Relaxed);
    let model_id = format!("pred-{id_num}");
    store().lock().unwrap().insert(
        model_id.clone(),
        StoredPredictor {
            mode: req.mode.clone(),
            solution: sol,
        },
    );

    Ok(CustomTrainResponse {
        model_id,
        mode: req.mode,
        equation: req.equation,
        num_params,
        num_observations: num_obs,
        final_loss,
        final_physics_loss,
        elapsed_secs,
        inverse_param_estimated: inv_est,
        loss_curve,
        slice_label,
        preview_curve,
    })
}

pub fn handle_custom_predict(req: CustomPredictRequest) -> std::result::Result<CustomPredictResponse, String> {
    let guard = store().lock().unwrap();
    let stored = guard.get(&req.model_id).ok_or_else(|| {
        format!("Predictor '{}' not found; train a model in Step 4 first", req.model_id)
    })?;

    if stored.mode == "ode_1d" {
        let coords = vec![req.t];
        let jet_t = stored.solution.model.eval_jet2(&coords, 0)[0];
        Ok(CustomPredictResponse {
            model_id: req.model_id,
            coords,
            value: jet_t.val,
            du_dx: None,
            du_dt: jet_t.d1,
            d2u_dx2: None,
            d2u_dt2: jet_t.d2,
        })
    } else {
        let coords = vec![req.x, req.t];
        let jet_x = stored.solution.model.eval_jet2(&coords, 0)[0];
        let jet_t = stored.solution.model.eval_jet2(&coords, 1)[0];
        Ok(CustomPredictResponse {
            model_id: req.model_id,
            coords,
            value: jet_x.val,
            du_dx: Some(jet_x.d1),
            du_dt: jet_t.d1,
            d2u_dx2: Some(jet_x.d2),
            d2u_dt2: jet_t.d2,
        })
    }
}
