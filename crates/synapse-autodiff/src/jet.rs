use std::ops::{Add, Div, Mul, Neg, Sub};
use synapse_core::Matrix;

/// Second-order univariate Taylor Jet storing `(value, d1, d2) = (f, f', f'')`
/// for exact first- and second-order forward-mode automatic differentiation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Jet2 {
    pub val: f64,
    pub d1: f64,
    pub d2: f64,
}

impl Jet2 {
    #[inline]
    pub const fn new(val: f64, d1: f64, d2: f64) -> Self {
        Self { val, d1, d2 }
    }

    #[inline]
    pub const fn variable(val: f64) -> Self {
        Self {
            val,
            d1: 1.0,
            d2: 0.0,
        }
    }

    #[inline]
    pub const fn constant(val: f64) -> Self {
        Self {
            val,
            d1: 0.0,
            d2: 0.0,
        }
    }

    /// Compose scalar function `g` given `(g(u), g'(u), g''(u))`.
    #[inline]
    pub fn compose(self, g: f64, gp: f64, gpp: f64) -> Self {
        Self {
            val: g,
            d1: gp * self.d1,
            d2: gpp * self.d1 * self.d1 + gp * self.d2,
        }
    }

    #[inline]
    pub fn square(self) -> Self {
        self.compose(self.val * self.val, 2.0 * self.val, 2.0)
    }

    #[inline]
    pub fn powi(self, n: i32) -> Self {
        match n {
            0 => Self::constant(1.0),
            1 => self,
            2 => self.square(),
            _ => {
                let nf = n as f64;
                self.compose(
                    self.val.powi(n),
                    nf * self.val.powi(n - 1),
                    nf * (nf - 1.0) * self.val.powi(n - 2),
                )
            }
        }
    }

    #[inline]
    pub fn exp(self) -> Self {
        let e = self.val.exp();
        self.compose(e, e, e)
    }

    #[inline]
    pub fn ln(self) -> Self {
        let inv = 1.0 / self.val;
        self.compose(self.val.ln(), inv, -inv * inv)
    }

    #[inline]
    pub fn sin(self) -> Self {
        let s = self.val.sin();
        let c = self.val.cos();
        self.compose(s, c, -s)
    }

    #[inline]
    pub fn cos(self) -> Self {
        let c = self.val.cos();
        let s = self.val.sin();
        self.compose(c, -s, -c)
    }

    #[inline]
    pub fn tanh(self) -> Self {
        let t = self.val.tanh();
        let sech2 = 1.0 - t * t;
        self.compose(t, sech2, -2.0 * t * sech2)
    }

    #[inline]
    pub fn sigmoid(self) -> Self {
        let s = 1.0 / (1.0 + (-self.val).exp());
        let sp = s * (1.0 - s);
        let spp = sp * (1.0 - 2.0 * s);
        self.compose(s, sp, spp)
    }

    #[inline]
    pub fn silu(self) -> Self {
        self * self.sigmoid()
    }

    #[inline]
    pub fn softplus(self) -> Self {
        let val = if self.val > 30.0 {
            self.val
        } else {
            (1.0 + self.val.exp()).ln()
        };
        let s = 1.0 / (1.0 + (-self.val).exp());
        self.compose(val, s, s * (1.0 - s))
    }

    #[inline]
    pub fn relu(self) -> Self {
        if self.val > 0.0 {
            self
        } else {
            Self::constant(0.0)
        }
    }
}

impl Add for Jet2 {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self {
            val: self.val + rhs.val,
            d1: self.d1 + rhs.d1,
            d2: self.d2 + rhs.d2,
        }
    }
}

impl Add<f64> for Jet2 {
    type Output = Self;
    #[inline]
    fn add(self, rhs: f64) -> Self {
        Self {
            val: self.val + rhs,
            d1: self.d1,
            d2: self.d2,
        }
    }
}

impl Sub for Jet2 {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self {
            val: self.val - rhs.val,
            d1: self.d1 - rhs.d1,
            d2: self.d2 - rhs.d2,
        }
    }
}

impl Mul for Jet2 {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        Self {
            val: self.val * rhs.val,
            d1: self.d1 * rhs.val + self.val * rhs.d1,
            d2: self.d2 * rhs.val + 2.0 * self.d1 * rhs.d1 + self.val * rhs.d2,
        }
    }
}

impl Mul<f64> for Jet2 {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: f64) -> Self {
        Self {
            val: self.val * rhs,
            d1: self.d1 * rhs,
            d2: self.d2 * rhs,
        }
    }
}

impl Mul<Jet2> for f64 {
    type Output = Jet2;
    #[inline]
    fn mul(self, rhs: Jet2) -> Jet2 {
        Jet2 {
            val: self * rhs.val,
            d1: self * rhs.d1,
            d2: self * rhs.d2,
        }
    }
}

impl Div for Jet2 {
    type Output = Self;
    #[inline]
    fn div(self, rhs: Self) -> Self {
        let q = self.val / rhs.val;
        let q1 = (self.d1 - q * rhs.d1) / rhs.val;
        let q2 = (self.d2 - 2.0 * q1 * rhs.d1 - q * rhs.d2) / rhs.val;
        Self {
            val: q,
            d1: q1,
            d2: q2,
        }
    }
}

impl Neg for Jet2 {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self {
            val: -self.val,
            d1: -self.d1,
            d2: -self.d2,
        }
    }
}

/// Compute exact `(f(x), f'(x), f''(x))` using second-order forward AD.
pub fn forward_second_derivative<F: Fn(Jet2) -> Jet2>(f: F, x: f64) -> (f64, f64, f64) {
    let out = f(Jet2::variable(x));
    (out.val, out.d1, out.d2)
}

/// Compute exact Laplacian `sum_i d²f/dx_i²` of `f: R^n -> R`.
pub fn forward_laplacian<F: Fn(&[Jet2]) -> Jet2>(f: F, x: &[f64]) -> f64 {
    let mut jets: Vec<Jet2> = x.iter().map(|&v| Jet2::constant(v)).collect();
    let mut lap = 0.0;
    for i in 0..x.len() {
        jets[i].d1 = 1.0;
        lap += f(&jets).d2;
        jets[i].d1 = 0.0;
    }
    lap
}

/// Compute exact full `n x n` Hessian of `f: R^n -> R` using directional second derivatives:
/// `H_{ij} = (D_{e_i + e_j}^2 f - D_{e_i}^2 f - D_{e_j}^2 f) / 2`.
pub fn forward_hessian<F: Fn(&[Jet2]) -> Jet2>(f: F, x: &[f64]) -> Matrix {
    let n = x.len();
    let mut hess = Matrix::zeros(n, n);
    let mut jets: Vec<Jet2> = x.iter().map(|&v| Jet2::constant(v)).collect();

    // Diagonal terms D_{e_i}^2 f
    for i in 0..n {
        jets[i].d1 = 1.0;
        hess[(i, i)] = f(&jets).d2;
        jets[i].d1 = 0.0;
    }

    // Off-diagonal terms via polarization identity
    for i in 0..n {
        for j in (i + 1)..n {
            jets[i].d1 = 1.0;
            jets[j].d1 = 1.0;
            let d2_ij = f(&jets).d2;
            jets[i].d1 = 0.0;
            jets[j].d1 = 0.0;
            let mixed = 0.5 * (d2_ij - hess[(i, i)] - hess[(j, j)]);
            hess[(i, j)] = mixed;
            hess[(j, i)] = mixed;
        }
    }
    hess
}

#[cfg(test)]
mod tests {
    use super::*;
    use synapse_core::numdiff;

    #[test]
    fn jet2_second_derivatives_exact() {
        let x0 = 0.75;
        let (v, d1, d2) =
            forward_second_derivative(|x| (x * 2.0).tanh() + x.sin() * x.exp(), x0);
        let f = |x: f64| (x * 2.0).tanh() + x.sin() * x.exp();
        assert!((v - f(x0)).abs() < 1e-12);
        assert!((d1 - numdiff::central_diff(f, x0, 1e-6)).abs() < 1e-7);
        assert!((d2 - numdiff::central_diff2(f, x0, 1e-5)).abs() < 1e-5);
    }

    #[test]
    fn jet2_hessian_and_laplacian() {
        let x = [1.2, -0.5, 0.8];
        let f_jet = |v: &[Jet2]| {
            v[0].square() * v[1].sin() + v[1] * v[2].exp() + (v[0] * v[2]).tanh()
        };
        let f_num = |v: &[f64]| v[0] * v[0] * v[1].sin() + v[1] * v[2].exp() + (v[0] * v[2]).tanh();

        let h_ad = forward_hessian(f_jet, &x);
        let h_num = numdiff::numerical_hessian(f_num, &x, 1e-4);
        for r in 0..3 {
            for c in 0..3 {
                assert!(
                    (h_ad[(r, c)] - h_num[(r, c)]).abs() < 1e-4,
                    "Mismatch at ({r},{c}): ad={}, num={}",
                    h_ad[(r, c)],
                    h_num[(r, c)]
                );
            }
        }

        let lap_ad = forward_laplacian(f_jet, &x);
        let lap_num = numdiff::numerical_laplacian(f_num, &x, 1e-4);
        assert!((lap_ad - lap_num).abs() < 1e-4);
    }
}
