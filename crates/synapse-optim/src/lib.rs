use std::collections::VecDeque;

/// Common interface for first-order iterative optimizers.
pub trait Optimizer {
    fn step(&mut self, params: &mut [f64], grads: &[f64]);
    fn learning_rate(&self) -> f64;
    fn set_learning_rate(&mut self, lr: f64);
    fn reset(&mut self);
}

/// Stochastic Gradient Descent with optional classical momentum.
#[derive(Debug, Clone)]
pub struct SGD {
    lr: f64,
    momentum: f64,
    velocity: Vec<f64>,
}

impl SGD {
    pub fn new(lr: f64) -> Self {
        Self {
            lr,
            momentum: 0.0,
            velocity: Vec::new(),
        }
    }

    pub fn with_momentum(mut self, momentum: f64) -> Self {
        self.momentum = momentum;
        self
    }
}

impl Optimizer for SGD {
    fn step(&mut self, params: &mut [f64], grads: &[f64]) {
        assert_eq!(params.len(), grads.len());
        if self.velocity.len() != params.len() {
            self.velocity = vec![0.0; params.len()];
        }
        for i in 0..params.len() {
            self.velocity[i] = self.momentum * self.velocity[i] + grads[i];
            params[i] -= self.lr * self.velocity[i];
        }
    }

    fn learning_rate(&self) -> f64 {
        self.lr
    }

    fn set_learning_rate(&mut self, lr: f64) {
        self.lr = lr;
    }

    fn reset(&mut self) {
        self.velocity.clear();
    }
}

/// Adaptive Moment Estimation (Adam) optimizer with bias correction,
/// optional L2 weight decay, and optional global gradient norm clipping.
#[derive(Debug, Clone)]
pub struct Adam {
    lr: f64,
    beta1: f64,
    beta2: f64,
    eps: f64,
    weight_decay: f64,
    max_grad_norm: Option<f64>,
    t: usize,
    m: Vec<f64>,
    v: Vec<f64>,
}

impl Adam {
    pub fn new(lr: f64) -> Self {
        Self {
            lr,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.0,
            max_grad_norm: None,
            t: 0,
            m: Vec::new(),
            v: Vec::new(),
        }
    }

    pub fn with_betas(mut self, beta1: f64, beta2: f64) -> Self {
        self.beta1 = beta1;
        self.beta2 = beta2;
        self
    }

    pub fn with_eps(mut self, eps: f64) -> Self {
        self.eps = eps;
        self
    }

    pub fn with_weight_decay(mut self, weight_decay: f64) -> Self {
        self.weight_decay = weight_decay;
        self
    }

    pub fn with_grad_clip(mut self, max_grad_norm: f64) -> Self {
        self.max_grad_norm = Some(max_grad_norm);
        self
    }
}

impl Optimizer for Adam {
    fn step(&mut self, params: &mut [f64], grads: &[f64]) {
        assert_eq!(params.len(), grads.len());
        if self.m.len() != params.len() {
            self.m = vec![0.0; params.len()];
            self.v = vec![0.0; params.len()];
        }

        let clip_scale = if let Some(max_norm) = self.max_grad_norm {
            let norm = grads.iter().map(|g| g * g).sum::<f64>().sqrt();
            if norm > max_norm && norm > 0.0 {
                max_norm / norm
            } else {
                1.0
            }
        } else {
            1.0
        };

        self.t += 1;
        let b1_pow = self.beta1.powi(self.t as i32);
        let b2_pow = self.beta2.powi(self.t as i32);
        let bias_corr1 = 1.0 - b1_pow;
        let bias_corr2 = 1.0 - b2_pow;

        for i in 0..params.len() {
            let g = grads[i] * clip_scale + self.weight_decay * params[i];
            self.m[i] = self.beta1 * self.m[i] + (1.0 - self.beta1) * g;
            self.v[i] = self.beta2 * self.v[i] + (1.0 - self.beta2) * g * g;

            let m_hat = self.m[i] / bias_corr1;
            let v_hat = self.v[i] / bias_corr2;
            params[i] -= self.lr * m_hat / (v_hat.sqrt() + self.eps);
        }
    }

    fn learning_rate(&self) -> f64 {
        self.lr
    }

    fn set_learning_rate(&mut self, lr: f64) {
        self.lr = lr;
    }

    fn reset(&mut self) {
        self.t = 0;
        self.m.clear();
        self.v.clear();
    }
}

/// Result summary from an [`LBFGS`] optimization run.
#[derive(Debug, Clone)]
pub struct LBFGSResult {
    pub iterations: usize,
    pub final_loss: f64,
    pub grad_norm: f64,
    pub loss_history: Vec<f64>,
}

/// Limited-memory BFGS quasi-Newton optimizer with two-loop recursion and Armijo backtracking line search.
///
/// Widely used as a second-stage polisher after Adam warm-up in PINN solvers to drive
/// PDE residual and L2 error down by 1-3 orders of magnitude.
#[derive(Debug, Clone)]
pub struct LBFGS {
    history_size: usize,
    c1: f64,
    max_line_search: usize,
}

impl Default for LBFGS {
    fn default() -> Self {
        Self::new(20)
    }
}

impl LBFGS {
    pub fn new(history_size: usize) -> Self {
        Self {
            history_size: history_size.max(1),
            c1: 1e-4,
            max_line_search: 25,
        }
    }

    /// Minimize objective `eval_fn(params) -> (loss, grad)` starting from `params` in place.
    pub fn minimize<F>(
        &self,
        params: &mut [f64],
        max_iters: usize,
        grad_tol: f64,
        mut eval_fn: F,
    ) -> LBFGSResult
    where
        F: FnMut(&[f64]) -> (f64, Vec<f64>),
    {
        let n = params.len();
        let mut s_hist: VecDeque<Vec<f64>> = VecDeque::with_capacity(self.history_size);
        let mut y_hist: VecDeque<Vec<f64>> = VecDeque::with_capacity(self.history_size);
        let mut rho_hist: VecDeque<f64> = VecDeque::with_capacity(self.history_size);

        let (mut loss, mut grad) = eval_fn(params);
        let mut loss_history = Vec::with_capacity(max_iters);
        let mut iterations = 0;

        for iter in 0..max_iters {
            let g_norm = l2_norm(&grad);
            if !loss.is_finite() || g_norm < grad_tol {
                break;
            }
            iterations = iter + 1;

            // Two-loop recursion to compute search direction d = -H_k * g_k
            let mut q = grad.clone();
            let m = s_hist.len();
            let mut alphas = vec![0.0; m];

            for i in (0..m).rev() {
                let a = rho_hist[i] * dot(&s_hist[i], &q);
                alphas[i] = a;
                for j in 0..n {
                    q[j] -= a * y_hist[i][j];
                }
            }

            // Initial Hessian scaling gamma = (s^T y) / (y^T y)
            let gamma = if m > 0 {
                let sy = dot(&s_hist[m - 1], &y_hist[m - 1]);
                let yy = dot(&y_hist[m - 1], &y_hist[m - 1]);
                if yy > 1e-20 {
                    sy / yy
                } else {
                    1.0
                }
            } else {
                1.0 / g_norm.max(1.0)
            };

            let mut r: Vec<f64> = q.iter().map(|&v| gamma * v).collect();

            for i in 0..m {
                let beta = rho_hist[i] * dot(&y_hist[i], &r);
                let diff = alphas[i] - beta;
                for j in 0..n {
                    r[j] += s_hist[i][j] * diff;
                }
            }

            let mut dir: Vec<f64> = r.iter().map(|&v| -v).collect();
            let mut dir_deriv = dot(&grad, &dir);

            // Fallback to steepest descent if direction is not a descent direction
            if dir_deriv >= 0.0 || !dir_deriv.is_finite() {
                s_hist.clear();
                y_hist.clear();
                rho_hist.clear();
                dir = grad.iter().map(|&g| -g).collect();
                dir_deriv = dot(&grad, &dir);
            }

            // Armijo backtracking line search
            let mut step = 1.0;
            let mut accepted = false;
            let mut next_params = vec![0.0; n];
            let mut next_loss = loss;
            let mut next_grad = Vec::new();

            for _ in 0..self.max_line_search {
                for j in 0..n {
                    next_params[j] = params[j] + step * dir[j];
                }
                let (cand_loss, cand_grad) = eval_fn(&next_params);
                if cand_loss.is_finite() && cand_loss <= loss + self.c1 * step * dir_deriv {
                    next_loss = cand_loss;
                    next_grad = cand_grad;
                    accepted = true;
                    break;
                }
                step *= 0.5;
            }

            if !accepted {
                // Reset history once if line search stalled with curvature memory
                if !s_hist.is_empty() {
                    s_hist.clear();
                    y_hist.clear();
                    rho_hist.clear();
                    continue;
                }
                break;
            }

            let s: Vec<f64> = next_params
                .iter()
                .zip(params.iter())
                .map(|(a, b)| a - b)
                .collect();
            let y: Vec<f64> = next_grad
                .iter()
                .zip(grad.iter())
                .map(|(a, b)| a - b)
                .collect();
            let sy = dot(&s, &y);

            if sy > 1e-14 {
                if s_hist.len() == self.history_size {
                    s_hist.pop_front();
                    y_hist.pop_front();
                    rho_hist.pop_front();
                }
                s_hist.push_back(s);
                y_hist.push_back(y);
                rho_hist.push_back(1.0 / sy);
            }

            params.copy_from_slice(&next_params);
            loss = next_loss;
            grad = next_grad;
            loss_history.push(loss);
        }

        LBFGSResult {
            iterations,
            final_loss: loss,
            grad_norm: l2_norm(&grad),
            loss_history,
        }
    }
}

#[inline]
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

#[inline]
fn l2_norm(v: &[f64]) -> f64 {
    v.iter().map(|x| x * x).sum::<f64>().sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adam_minimizes_quadratic() {
        let mut opt = Adam::new(0.1);
        let mut x = vec![4.0, -3.0];
        for _ in 0..300 {
            let g = vec![2.0 * (x[0] - 1.0), 2.0 * (x[1] + 2.0)];
            opt.step(&mut x, &g);
        }
        assert!((x[0] - 1.0).abs() < 1e-3);
        assert!((x[1] + 2.0).abs() < 1e-3);
    }

    #[test]
    fn lbfgs_minimizes_rosenbrock() {
        let lbfgs = LBFGS::new(10);
        let mut x = vec![-1.2, 1.0];
        let res = lbfgs.minimize(&mut x, 200, 1e-9, |p| {
            let a = 1.0 - p[0];
            let b = p[1] - p[0] * p[0];
            let f = a * a + 100.0 * b * b;
            let gx = -2.0 * a - 400.0 * p[0] * b;
            let gy = 200.0 * b;
            (f, vec![gx, gy])
        });
        assert!(res.final_loss < 1e-10, "final_loss={}", res.final_loss);
        assert!((x[0] - 1.0).abs() < 1e-5);
        assert!((x[1] - 1.0).abs() < 1e-5);
    }
}
