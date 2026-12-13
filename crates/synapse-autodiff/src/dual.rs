use std::ops::{Add, Div, Mul, Neg, Sub};
use synapse_core::{Matrix, Vector};

/// First-order Dual number `z = value + derivative * ε` with `ε² = 0`
/// for exact forward-mode automatic differentiation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Dual {
    pub value: f64,
    pub derivative: f64,
}

impl Dual {
    #[inline]
    pub const fn new(value: f64, derivative: f64) -> Self {
        Self { value, derivative }
    }

    /// Create a differentiated independent variable `(x, 1.0)`.
    #[inline]
    pub const fn variable(value: f64) -> Self {
        Self {
            value,
            derivative: 1.0,
        }
    }

    /// Create a constant `(c, 0.0)`.
    #[inline]
    pub const fn constant(value: f64) -> Self {
        Self {
            value,
            derivative: 0.0,
        }
    }

    #[inline]
    pub fn square(self) -> Self {
        Self {
            value: self.value * self.value,
            derivative: 2.0 * self.value * self.derivative,
        }
    }

    #[inline]
    pub fn sqrt(self) -> Self {
        let s = self.value.sqrt();
        Self {
            value: s,
            derivative: self.derivative / (2.0 * s),
        }
    }

    #[inline]
    pub fn powi(self, n: i32) -> Self {
        if n == 0 {
            return Self::constant(1.0);
        }
        Self {
            value: self.value.powi(n),
            derivative: (n as f64) * self.value.powi(n - 1) * self.derivative,
        }
    }

    #[inline]
    pub fn powf(self, p: f64) -> Self {
        Self {
            value: self.value.powf(p),
            derivative: p * self.value.powf(p - 1.0) * self.derivative,
        }
    }

    #[inline]
    pub fn exp(self) -> Self {
        let e = self.value.exp();
        Self {
            value: e,
            derivative: e * self.derivative,
        }
    }

    #[inline]
    pub fn ln(self) -> Self {
        Self {
            value: self.value.ln(),
            derivative: self.derivative / self.value,
        }
    }

    #[inline]
    pub fn sin(self) -> Self {
        Self {
            value: self.value.sin(),
            derivative: self.value.cos() * self.derivative,
        }
    }

    #[inline]
    pub fn cos(self) -> Self {
        Self {
            value: self.value.cos(),
            derivative: -self.value.sin() * self.derivative,
        }
    }

    #[inline]
    pub fn tanh(self) -> Self {
        let t = self.value.tanh();
        Self {
            value: t,
            derivative: (1.0 - t * t) * self.derivative,
        }
    }

    #[inline]
    pub fn sigmoid(self) -> Self {
        let s = 1.0 / (1.0 + (-self.value).exp());
        Self {
            value: s,
            derivative: s * (1.0 - s) * self.derivative,
        }
    }

    #[inline]
    pub fn silu(self) -> Self {
        self * self.sigmoid()
    }

    #[inline]
    pub fn softplus(self) -> Self {
        let val = if self.value > 30.0 {
            self.value
        } else {
            (1.0 + self.value.exp()).ln()
        };
        let s = 1.0 / (1.0 + (-self.value).exp());
        Self {
            value: val,
            derivative: s * self.derivative,
        }
    }

    #[inline]
    pub fn relu(self) -> Self {
        if self.value > 0.0 {
            self
        } else {
            Self::constant(0.0)
        }
    }

    #[inline]
    pub fn abs(self) -> Self {
        Self {
            value: self.value.abs(),
            derivative: self.value.signum() * self.derivative,
        }
    }
}

impl Add for Dual {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self {
            value: self.value + rhs.value,
            derivative: self.derivative + rhs.derivative,
        }
    }
}

impl Add<f64> for Dual {
    type Output = Self;
    #[inline]
    fn add(self, rhs: f64) -> Self {
        Self {
            value: self.value + rhs,
            derivative: self.derivative,
        }
    }
}

impl Add<Dual> for f64 {
    type Output = Dual;
    #[inline]
    fn add(self, rhs: Dual) -> Dual {
        Dual {
            value: self + rhs.value,
            derivative: rhs.derivative,
        }
    }
}

impl Sub for Dual {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self {
            value: self.value - rhs.value,
            derivative: self.derivative - rhs.derivative,
        }
    }
}

impl Sub<f64> for Dual {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: f64) -> Self {
        Self {
            value: self.value - rhs,
            derivative: self.derivative,
        }
    }
}

impl Sub<Dual> for f64 {
    type Output = Dual;
    #[inline]
    fn sub(self, rhs: Dual) -> Dual {
        Dual {
            value: self - rhs.value,
            derivative: -rhs.derivative,
        }
    }
}

impl Mul for Dual {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        Self {
            value: self.value * rhs.value,
            derivative: self.derivative * rhs.value + self.value * rhs.derivative,
        }
    }
}

impl Mul<f64> for Dual {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: f64) -> Self {
        Self {
            value: self.value * rhs,
            derivative: self.derivative * rhs,
        }
    }
}

impl Mul<Dual> for f64 {
    type Output = Dual;
    #[inline]
    fn mul(self, rhs: Dual) -> Dual {
        Dual {
            value: self * rhs.value,
            derivative: self * rhs.derivative,
        }
    }
}

impl Div for Dual {
    type Output = Self;
    #[inline]
    fn div(self, rhs: Self) -> Self {
        Self {
            value: self.value / rhs.value,
            derivative: (self.derivative * rhs.value - self.value * rhs.derivative)
                / (rhs.value * rhs.value),
        }
    }
}

impl Div<f64> for Dual {
    type Output = Self;
    #[inline]
    fn div(self, rhs: f64) -> Self {
        Self {
            value: self.value / rhs,
            derivative: self.derivative / rhs,
        }
    }
}

impl Neg for Dual {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self {
            value: -self.value,
            derivative: -self.derivative,
        }
    }
}

/// Compute `(f(x), f'(x))` via forward-mode AD.
pub fn forward_derivative<F: Fn(Dual) -> Dual>(f: F, x: f64) -> (f64, f64) {
    let out = f(Dual::variable(x));
    (out.value, out.derivative)
}

/// Compute gradient of `f: R^n -> R` via `n` forward-mode sweeps.
pub fn forward_gradient<F: Fn(&[Dual]) -> Dual>(f: F, x: &[f64]) -> Vector {
    let n = x.len();
    let mut grad = vec![0.0; n];
    let mut duals: Vec<Dual> = x.iter().map(|&v| Dual::constant(v)).collect();
    for i in 0..n {
        duals[i].derivative = 1.0;
        grad[i] = f(&duals).derivative;
        duals[i].derivative = 0.0;
    }
    Vector::new(grad)
}

/// Compute `m x n` Jacobian of `f: R^n -> R^m` via `n` forward-mode sweeps.
pub fn forward_jacobian<F: Fn(&[Dual]) -> Vec<Dual>>(f: F, x: &[f64]) -> Matrix {
    let n = x.len();
    let mut duals: Vec<Dual> = x.iter().map(|&v| Dual::constant(v)).collect();
    let probe = f(&duals);
    let m = probe.len();
    let mut jac = Matrix::zeros(m, n);
    for j in 0..n {
        duals[j].derivative = 1.0;
        let out = f(&duals);
        for i in 0..m {
            jac[(i, j)] = out[i].derivative;
        }
        duals[j].derivative = 0.0;
    }
    jac
}

#[cfg(test)]
mod tests {
    use super::*;
    use synapse_core::numdiff;

    #[test]
    fn dual_basic_polynomial() {
        let x = Dual::variable(2.0);
        let y = x * x;
        assert_eq!(y.value, 4.0);
        assert_eq!(y.derivative, 4.0);
    }

    #[test]
    fn dual_matches_numerical_diff() {
        let x0 = 1.3;
        let (val, d1) = forward_derivative(|x| (x.sin() * x.exp() + x.tanh()) / (x + 2.0), x0);
        let f_num = |x: f64| (x.sin() * x.exp() + x.tanh()) / (x + 2.0);
        assert!((val - f_num(x0)).abs() < 1e-12);
        let d_num = numdiff::central_diff(f_num, x0, 1e-6);
        assert!((d1 - d_num).abs() < 1e-8, "ad={d1}, num={d_num}");
    }

    #[test]
    fn dual_gradient_and_jacobian() {
        let x = [1.5, -0.7];
        let g = forward_gradient(|v| v[0] * v[0] * v[1].sin() + v[1].exp(), &x);
        let g_num = numdiff::numerical_gradient(
            |v| v[0] * v[0] * v[1].sin() + v[1].exp(),
            &x,
            1e-6,
        );
        assert!((g[0] - g_num[0]).abs() < 1e-7);
        assert!((g[1] - g_num[1]).abs() < 1e-7);

        let j = forward_jacobian(|v| vec![v[0] * v[1], v[0].cos() + v[1].square()], &x);
        let j_num = numdiff::numerical_jacobian(
            |v| vec![v[0] * v[1], v[0].cos() + v[1] * v[1]],
            &x,
            1e-6,
        );
        for r in 0..2 {
            for c in 0..2 {
                assert!((j[(r, c)] - j_num[(r, c)]).abs() < 1e-7);
            }
        }
    }
}
