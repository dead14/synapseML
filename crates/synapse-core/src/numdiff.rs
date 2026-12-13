use crate::linalg::{Matrix, Vector};

/// Central finite difference first derivative for a scalar function `f(x)`.
pub fn central_diff<F: Fn(f64) -> f64>(f: F, x: f64, h: f64) -> f64 {
    (f(x + h) - f(x - h)) / (2.0 * h)
}

/// Central finite difference second derivative for a scalar function `f(x)`.
pub fn central_diff2<F: Fn(f64) -> f64>(f: F, x: f64, h: f64) -> f64 {
    (f(x + h) - 2.0 * f(x) + f(x - h)) / (h * h)
}

/// Numerical gradient of scalar field `f: R^n -> R` via central differences.
pub fn numerical_gradient<F: Fn(&[f64]) -> f64>(f: F, x: &[f64], h: f64) -> Vector {
    let n = x.len();
    let mut grad = vec![0.0; n];
    let mut xp = x.to_vec();
    let mut xm = x.to_vec();
    for i in 0..n {
        xp[i] = x[i] + h;
        xm[i] = x[i] - h;
        grad[i] = (f(&xp) - f(&xm)) / (2.0 * h);
        xp[i] = x[i];
        xm[i] = x[i];
    }
    Vector::new(grad)
}

/// Numerical Jacobian of vector function `f: R^n -> R^m` (`m x n` matrix).
pub fn numerical_jacobian<F: Fn(&[f64]) -> Vec<f64>>(f: F, x: &[f64], h: f64) -> Matrix {
    let f0 = f(x);
    let m = f0.len();
    let n = x.len();
    let mut jac = Matrix::zeros(m, n);
    let mut xp = x.to_vec();
    let mut xm = x.to_vec();
    for j in 0..n {
        xp[j] = x[j] + h;
        xm[j] = x[j] - h;
        let fp = f(&xp);
        let fm = f(&xm);
        for i in 0..m {
            jac[(i, j)] = (fp[i] - fm[i]) / (2.0 * h);
        }
        xp[j] = x[j];
        xm[j] = x[j];
    }
    jac
}

/// Numerical Hessian of scalar field `f: R^n -> R` (`n x n` matrix).
pub fn numerical_hessian<F: Fn(&[f64]) -> f64>(f: F, x: &[f64], h: f64) -> Matrix {
    let n = x.len();
    let mut hess = Matrix::zeros(n, n);
    let fx = f(x);
    let mut p = x.to_vec();

    for i in 0..n {
        // Diagonal entries
        p[i] = x[i] + h;
        let f_plus = f(&p);
        p[i] = x[i] - h;
        let f_minus = f(&p);
        p[i] = x[i];
        hess[(i, i)] = (f_plus - 2.0 * fx + f_minus) / (h * h);

        // Off-diagonal symmetric entries
        for j in (i + 1)..n {
            p[i] = x[i] + h;
            p[j] = x[j] + h;
            let f_pp = f(&p);

            p[i] = x[i] + h;
            p[j] = x[j] - h;
            let f_pm = f(&p);

            p[i] = x[i] - h;
            p[j] = x[j] + h;
            let f_mp = f(&p);

            p[i] = x[i] - h;
            p[j] = x[j] - h;
            let f_mm = f(&p);

            p[i] = x[i];
            p[j] = x[j];

            let d2 = (f_pp - f_pm - f_mp + f_mm) / (4.0 * h * h);
            hess[(i, j)] = d2;
            hess[(j, i)] = d2;
        }
    }
    hess
}

/// Numerical Laplacian (trace of the Hessian) of scalar field `f: R^n -> R`.
pub fn numerical_laplacian<F: Fn(&[f64]) -> f64>(f: F, x: &[f64], h: f64) -> f64 {
    let fx = f(x);
    let mut p = x.to_vec();
    let mut lap = 0.0;
    for i in 0..x.len() {
        p[i] = x[i] + h;
        let fp = f(&p);
        p[i] = x[i] - h;
        let fm = f(&p);
        p[i] = x[i];
        lap += (fp - 2.0 * fx + fm) / (h * h);
    }
    lap
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn derivatives_polynomial() {
        let f = |x: f64| x.powi(3) - 2.0 * x.powi(2) + 5.0 * x - 1.0;
        let d1 = central_diff(f, 2.0, 1e-6);
        let d2 = central_diff2(f, 2.0, 1e-4);
        // f'(2) = 3*4 - 4*2 + 5 = 9; f''(2) = 6*2 - 4 = 8
        assert!((d1 - 9.0).abs() < 1e-7, "d1={d1}");
        assert!((d2 - 8.0).abs() < 1e-5, "d2={d2}");
    }

    #[test]
    fn gradient_hessian_laplacian() {
        let f = |v: &[f64]| v[0] * v[0] * v[1] + v[1].powi(3);
        let x = [2.0, 3.0];
        let g = numerical_gradient(f, &x, 1e-6);
        // df/dx = 2xy = 12, df/dy = x^2 + 3y^2 = 31
        assert!((g[0] - 12.0).abs() < 1e-6);
        assert!((g[1] - 31.0).abs() < 1e-6);

        let h = numerical_hessian(f, &x, 1e-4);
        // d2f/dx2 = 2y = 6, d2f/dxdy = 2x = 4, d2f/dy2 = 6y = 18
        assert!((h[(0, 0)] - 6.0).abs() < 1e-4);
        assert!((h[(0, 1)] - 4.0).abs() < 1e-4);
        assert!((h[(1, 1)] - 18.0).abs() < 1e-4);

        let lap = numerical_laplacian(f, &x, 1e-4);
        assert!((lap - 24.0).abs() < 1e-4);
    }
}
