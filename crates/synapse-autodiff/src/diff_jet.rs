use crate::tape::{Tape, Var};

/// Second-order Taylor Jet lifted over reverse-mode [`Var`] nodes on a [`Tape`].
///
/// This implements **mixed-mode higher-order automatic differentiation** (Forward-over-Reverse):
/// - Forward propagation computes exact primal value `u`, first spatial/temporal derivative `∂u/∂s`,
///   and second derivative `∂²u/∂s²` along a chosen coordinate direction `s`.
/// - Every intermediate arithmetic and activation step is recorded onto the reverse-mode [`Tape`].
/// - Calling `tape.backward(loss)` then computes **exact** parameter gradients of PDE residuals,
///   including `∂/∂θ (∂²u_θ / ∂x²)`, to machine precision in a single reverse sweep.
#[derive(Debug, Clone, Copy)]
pub struct DiffJet2 {
    pub val: Var,
    pub d1: Var,
    pub d2: Var,
}

impl DiffJet2 {
    #[inline]
    pub const fn new(val: Var, d1: Var, d2: Var) -> Self {
        Self { val, d1, d2 }
    }

    /// Independent coordinate variable `(x, 1, 0)` along the differentiated axis.
    #[inline]
    pub fn variable(tape: &mut Tape, x: f64) -> Self {
        let val = tape.constant(x);
        let d1 = tape.constant(1.0);
        let d2 = tape.constant(0.0);
        Self { val, d1, d2 }
    }

    /// Differentiated variable from an existing tape `Var`: `(v, 1, 0)`.
    #[inline]
    pub fn from_var_seeded(tape: &mut Tape, v: Var) -> Self {
        let d1 = tape.constant(1.0);
        let d2 = tape.constant(0.0);
        Self { val: v, d1, d2 }
    }

    /// Constant with respect to the spatial/temporal coordinate, but still differentiable
    /// with respect to network parameters (e.g., weights, biases, or non-differentiated coordinates).
    #[inline]
    pub fn from_var_constant(tape: &mut Tape, v: Var) -> Self {
        let zero = tape.constant(0.0);
        Self {
            val: v,
            d1: zero,
            d2: zero,
        }
    }

    /// Pure scalar constant `(c, 0, 0)`.
    #[inline]
    pub fn constant(tape: &mut Tape, c: f64) -> Self {
        let val = tape.constant(c);
        let zero = tape.constant(0.0);
        Self {
            val,
            d1: zero,
            d2: zero,
        }
    }

    #[inline]
    pub fn add(tape: &mut Tape, a: Self, b: Self) -> Self {
        Self {
            val: tape.add(a.val, b.val),
            d1: tape.add(a.d1, b.d1),
            d2: tape.add(a.d2, b.d2),
        }
    }

    #[inline]
    pub fn sub(tape: &mut Tape, a: Self, b: Self) -> Self {
        Self {
            val: tape.sub(a.val, b.val),
            d1: tape.sub(a.d1, b.d1),
            d2: tape.sub(a.d2, b.d2),
        }
    }

    #[inline]
    pub fn neg(tape: &mut Tape, a: Self) -> Self {
        Self {
            val: tape.neg(a.val),
            d1: tape.neg(a.d1),
            d2: tape.neg(a.d2),
        }
    }

    /// Multiply by a parameter `w` (which is constant w.r.t. the coordinate `s`, so `w' = w'' = 0`).
    /// This fast path avoids redundant zero multiplications in neural network linear layers.
    #[inline]
    pub fn mul_param(tape: &mut Tape, w: Var, x: Self) -> Self {
        Self {
            val: tape.mul(w, x.val),
            d1: tape.mul(w, x.d1),
            d2: tape.mul(w, x.d2),
        }
    }

    /// Add a parameter bias `b` (constant w.r.t. coordinate `s`).
    #[inline]
    pub fn add_param(tape: &mut Tape, x: Self, b: Var) -> Self {
        Self {
            val: tape.add(x.val, b),
            d1: x.d1,
            d2: x.d2,
        }
    }

    /// Full product rule for two jets `(a * b)`.
    #[inline]
    pub fn mul(tape: &mut Tape, a: Self, b: Self) -> Self {
        let val = tape.mul(a.val, b.val);

        let t1 = tape.mul(a.d1, b.val);
        let t2 = tape.mul(a.val, b.d1);
        let d1 = tape.add(t1, t2);

        let u1 = tape.mul(a.d2, b.val);
        let cross = tape.mul(a.d1, b.d1);
        let u2 = tape.scale(cross, 2.0);
        let u3 = tape.mul(a.val, b.d2);
        let u12 = tape.add(u1, u2);
        let d2 = tape.add(u12, u3);

        Self { val, d1, d2 }
    }

    #[inline]
    pub fn scale(tape: &mut Tape, a: Self, c: f64) -> Self {
        Self {
            val: tape.scale(a.val, c),
            d1: tape.scale(a.d1, c),
            d2: tape.scale(a.d2, c),
        }
    }

    /// Chain rule composition for univariate activation `g(u)` given tape variables `(g, g', g'')`.
    #[inline]
    pub fn compose(tape: &mut Tape, u: Self, g: Var, gp: Var, gpp: Var) -> Self {
        let d1 = tape.mul(gp, u.d1);
        let u1_sq = tape.square(u.d1);
        let term1 = tape.mul(gpp, u1_sq);
        let term2 = tape.mul(gp, u.d2);
        let d2 = tape.add(term1, term2);
        Self { val: g, d1, d2 }
    }

    /// `tanh(u)` with exact differentiable 1st and 2nd derivatives.
    #[inline]
    pub fn tanh(tape: &mut Tape, u: Self) -> Self {
        let t = tape.tanh(u.val);
        let t2 = tape.square(t);
        let sech2 = tape.const_sub(1.0, t2); // 1 - t^2
        let t_sech2 = tape.mul(t, sech2);
        let gpp = tape.scale(t_sech2, -2.0); // -2 t (1 - t^2)
        Self::compose(tape, u, t, sech2, gpp)
    }

    /// `sin(u)` with exact differentiable 1st and 2nd derivatives.
    #[inline]
    pub fn sin(tape: &mut Tape, u: Self) -> Self {
        let s = tape.sin(u.val);
        let c = tape.cos(u.val);
        let neg_s = tape.neg(s);
        Self::compose(tape, u, s, c, neg_s)
    }

    /// `cos(u)` with exact differentiable 1st and 2nd derivatives.
    #[inline]
    pub fn cos(tape: &mut Tape, u: Self) -> Self {
        let c = tape.cos(u.val);
        let s = tape.sin(u.val);
        let neg_s = tape.neg(s);
        let neg_c = tape.neg(c);
        Self::compose(tape, u, c, neg_s, neg_c)
    }

    /// `exp(u)` with exact differentiable 1st and 2nd derivatives.
    #[inline]
    pub fn exp(tape: &mut Tape, u: Self) -> Self {
        let e = tape.exp(u.val);
        Self::compose(tape, u, e, e, e)
    }

    /// `sigmoid(u)` with exact differentiable 1st and 2nd derivatives.
    #[inline]
    pub fn sigmoid(tape: &mut Tape, u: Self) -> Self {
        let s = tape.sigmoid(u.val);
        let one_minus_s = tape.const_sub(1.0, s);
        let sp = tape.mul(s, one_minus_s); // s(1-s)
        let two_s = tape.scale(s, 2.0);
        let one_minus_2s = tape.const_sub(1.0, two_s);
        let spp = tape.mul(sp, one_minus_2s); // s(1-s)(1-2s)
        Self::compose(tape, u, s, sp, spp)
    }

    /// `silu(u) = u * sigmoid(u)` with exact differentiable 1st and 2nd derivatives.
    #[inline]
    pub fn silu(tape: &mut Tape, u: Self) -> Self {
        let sig = Self::sigmoid(tape, u);
        Self::mul(tape, u, sig)
    }

    /// `softplus(u) = ln(1 + exp(u))` with exact differentiable 1st and 2nd derivatives.
    #[inline]
    pub fn softplus(tape: &mut Tape, u: Self) -> Self {
        let g = tape.softplus(u.val);
        let s = tape.sigmoid(u.val);
        let one_minus_s = tape.const_sub(1.0, s);
        let spp = tape.mul(s, one_minus_s);
        Self::compose(tape, u, g, s, spp)
    }

    /// `square(u) = u^2`
    #[inline]
    pub fn square(tape: &mut Tape, u: Self) -> Self {
        let g = tape.square(u.val);
        let gp = tape.scale(u.val, 2.0);
        let gpp = tape.constant(2.0);
        Self::compose(tape, u, g, gp, gpp)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jet::Jet2;
    use synapse_core::numdiff;

    /// Critical PINN verification test:
    /// Verify `∂/∂θ ( ∂²u_θ(x)/∂x² )` computed via DiffJet2 + Tape matches
    /// finite-difference differentiation of the exact 2nd spatial derivative.
    #[test]
    fn differentiable_second_derivative_wrt_parameters() {
        // u_θ(x) = w2 * tanh(w1 * x + b1) + b2
        let theta = [1.4, -0.35, 0.85, 0.2];
        let x0 = 0.65;

        // 1) Mixed-mode AD via DiffJet2 over Tape
        let mut tape = Tape::new();
        let p = tape.vars(&theta);
        let x_jet = DiffJet2::variable(&mut tape, x0);
        let w1x = DiffJet2::mul_param(&mut tape, p[0], x_jet);
        let z1 = DiffJet2::add_param(&mut tape, w1x, p[1]);
        let h1 = DiffJet2::tanh(&mut tape, z1);
        let w2h1 = DiffJet2::mul_param(&mut tape, p[2], h1);
        let u = DiffJet2::add_param(&mut tape, w2h1, p[3]);

        // Loss = (u_xx)^2 + (u_x)^2 + u^2
        let l_val = tape.square(u.val);
        let l_d1 = tape.square(u.d1);
        let l_d2 = tape.square(u.d2);
        let s1 = tape.add(l_val, l_d1);
        let loss = tape.add(s1, l_d2);
        let grads = tape.backward(loss);

        // 2) Reference numerical gradient w.r.t. theta using Jet2 for exact spatial derivatives
        let eval_loss = |th: &[f64]| {
            let x = Jet2::variable(x0);
            let h = (x * th[0] + th[1]).tanh();
            let out = h * th[2] + th[3];
            out.val.powi(2) + out.d1.powi(2) + out.d2.powi(2)
        };
        let num_grad = numdiff::numerical_gradient(eval_loss, &theta, 1e-6);

        assert!((tape.val(loss) - eval_loss(&theta)).abs() < 1e-12);
        for i in 0..theta.len() {
            let ad_g = grads.wrt(p[i]);
            assert!(
                (ad_g - num_grad[i]).abs() < 1e-6,
                "param {i}: ad={ad_g}, num={}",
                num_grad[i]
            );
        }
    }
}
