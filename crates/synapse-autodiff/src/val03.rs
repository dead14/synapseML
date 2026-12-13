use crate::diff_jet::DiffJet2;
use crate::tape::Tape;

/// Result of the PRD VAL-03 mixed-derivative witness check:
/// `u_θ(x, t) = a * exp(-d*t) * sin(b*x + c) + e * x^2 * t`, `r = u_t - ν * u_xx`.
#[derive(Debug, Clone)]
pub struct Val03WitnessReport {
    pub ad_grad_b: f64,
    pub analytic_grad_b: f64,
    pub abs_error: f64,
    pub rel_error: f64,
    pub mean_sq_residual: f64,
}

/// Evaluate the PRD Section 7.5.1 VAL-03 non-zero-residual mixed derivative oracle
/// verifying exact `∂/∂b ( (1/N) ∑ (u_t - ν u_xx)² )` through mixed-mode `DiffJet2 + Tape`.
///
/// Intentionally avoids `r = 0` so a broken/detached derivative graph cannot pass silently.
pub fn run_val03_mixed_derivative_witness(
    theta: [f64; 5], // (a, b, c, d, e)
    nu: f64,
    points: &[(f64, f64)],
) -> Val03WitnessReport {
    let [a_val, b_val, c_val, d_val, e_val] = theta;
    let n = points.len() as f64;

    // 1. Mixed-mode AD via DiffJet2 over reverse-mode Tape
    let mut tape = Tape::with_capacity(points.len() * 64);
    let pa = tape.var(a_val);
    let pb = tape.var(b_val);
    let pc = tape.var(c_val);
    let pd = tape.var(d_val);
    let pe = tape.var(e_val);

    let mut residuals = Vec::with_capacity(points.len());

    for &(x, t) in points {
        // Compute u_xx along x axis (t constant w.r.t. x)
        let x_jet = DiffJet2::variable(&mut tape, x);
        let t_const_for_x = DiffJet2::constant(&mut tape, t);
        let u_along_x = eval_u_jet(&mut tape, pa, pb, pc, pd, pe, x_jet, t_const_for_x);

        // Compute u_t along t axis (x constant w.r.t. t)
        let x_const_for_t = DiffJet2::constant(&mut tape, x);
        let t_jet = DiffJet2::variable(&mut tape, t);
        let u_along_t = eval_u_jet(&mut tape, pa, pb, pc, pd, pe, x_const_for_t, t_jet);

        let nu_uxx = tape.scale(u_along_x.d2, nu);
        let r = tape.sub(u_along_t.d1, nu_uxx);
        residuals.push(r);
    }

    let loss = tape.mean_square(&residuals);
    let mean_sq_residual = tape.val(loss);
    let grads = tape.backward(loss);
    let ad_grad_b = grads.wrt(pb);

    // 2. Closed-form analytic witness from PRD Section 7.5.1:
    //    r     = a * exp(-d*t) * (ν*b² - d) * sin(b*x + c) + e * (x² - 2*ν*t)
    //    ∂r/∂b = a * exp(-d*t) * [2*ν*b*sin(b*x + c) + (ν*b² - d)*x*cos(b*x + c)]
    //    ∂L/∂b = (2/N) * ∑ r * (∂r/∂b)
    let mut sum_r_drdb = 0.0;
    for &(x, t) in points {
        let edt = (-d_val * t).exp();
        let arg = b_val * x + c_val;
        let s = arg.sin();
        let cs = arg.cos();
        let r_exact = a_val * edt * (nu * b_val * b_val - d_val) * s + e_val * (x * x - 2.0 * nu * t);
        let dr_db = a_val * edt * (2.0 * nu * b_val * s + (nu * b_val * b_val - d_val) * x * cs);
        sum_r_drdb += r_exact * dr_db;
    }
    let analytic_grad_b = (2.0 / n) * sum_r_drdb;
    let abs_error = (ad_grad_b - analytic_grad_b).abs();
    let rel_error = abs_error / analytic_grad_b.abs().max(1e-15);

    Val03WitnessReport {
        ad_grad_b,
        analytic_grad_b,
        abs_error,
        rel_error,
        mean_sq_residual,
    }
}

/// Evaluate `u_θ(x, t) = a * exp(-d*t) * sin(b*x + c) + e * x^2 * t` in DiffJet2 algebra.
#[allow(clippy::too_many_arguments)]
fn eval_u_jet(
    tape: &mut Tape,
    pa: crate::tape::Var,
    pb: crate::tape::Var,
    pc: crate::tape::Var,
    pd: crate::tape::Var,
    pe: crate::tape::Var,
    x: DiffJet2,
    t: DiffJet2,
) -> DiffJet2 {
    let neg_d = tape.neg(pd);
    let neg_dt = DiffJet2::mul_param(tape, neg_d, t);
    let exp_neg_dt = DiffJet2::exp(tape, neg_dt);

    let bx = DiffJet2::mul_param(tape, pb, x);
    let bx_c = DiffJet2::add_param(tape, bx, pc);
    let sin_bxc = DiffJet2::sin(tape, bx_c);

    let prod1 = DiffJet2::mul(tape, exp_neg_dt, sin_bxc);
    let term1 = DiffJet2::mul_param(tape, pa, prod1);

    let x2 = DiffJet2::square(tape, x);
    let x2t = DiffJet2::mul(tape, x2, t);
    let term2 = DiffJet2::mul_param(tape, pe, x2t);

    DiffJet2::add(tape, term1, term2)
}
