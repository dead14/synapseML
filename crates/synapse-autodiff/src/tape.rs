/// Compact handle referencing a node in a reverse-mode AD [`Tape`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Var {
    pub(crate) id: usize,
}

#[derive(Debug, Clone, Copy)]
struct Node {
    val: f64,
    parents: [usize; 2],
    weights: [f64; 2],
    arity: u8,
}

/// Adjoint gradients returned by [`Tape::backward`].
#[derive(Debug, Clone)]
pub struct Gradients {
    adjoints: Vec<f64>,
}

impl Gradients {
    /// Retrieve `∂output / ∂var`.
    #[inline]
    pub fn wrt(&self, var: Var) -> f64 {
        self.adjoints[var.id]
    }

    /// Retrieve gradients for a slice of variables.
    pub fn wrt_slice(&self, vars: &[Var]) -> Vec<f64> {
        vars.iter().map(|&v| self.adjoints[v.id]).collect()
    }
}

/// High-performance arena-based Wengert tape for reverse-mode automatic differentiation.
///
/// Stores a flat `Vec<Node>` with zero per-node heap allocations and supports buffer reuse
/// via [`Tape::clear`] across training epochs.
#[derive(Debug, Clone, Default)]
pub struct Tape {
    nodes: Vec<Node>,
}

impl Tape {
    pub fn new() -> Self {
        Self { nodes: Vec::new() }
    }

    pub fn with_capacity(cap: usize) -> Self {
        Self {
            nodes: Vec::with_capacity(cap),
        }
    }

    /// Clear recorded operations while retaining allocated memory capacity.
    #[inline]
    pub fn clear(&mut self) {
        self.nodes.clear();
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    #[inline]
    fn push_leaf(&mut self, val: f64) -> Var {
        let id = self.nodes.len();
        self.nodes.push(Node {
            val,
            parents: [0, 0],
            weights: [0.0, 0.0],
            arity: 0,
        });
        Var { id }
    }

    #[inline]
    fn push_unary(&mut self, val: f64, p0: Var, w0: f64) -> Var {
        let id = self.nodes.len();
        self.nodes.push(Node {
            val,
            parents: [p0.id, 0],
            weights: [w0, 0.0],
            arity: 1,
        });
        Var { id }
    }

    #[inline]
    fn push_binary(&mut self, val: f64, p0: Var, w0: f64, p1: Var, w1: f64) -> Var {
        let id = self.nodes.len();
        self.nodes.push(Node {
            val,
            parents: [p0.id, p1.id],
            weights: [w0, w1],
            arity: 2,
        });
        Var { id }
    }

    /// Create a differentiable input or parameter leaf node.
    #[inline]
    pub fn var(&mut self, val: f64) -> Var {
        self.push_leaf(val)
    }

    /// Create a constant leaf node.
    #[inline]
    pub fn constant(&mut self, val: f64) -> Var {
        self.push_leaf(val)
    }

    /// Register a slice of scalar parameters onto the tape.
    pub fn vars(&mut self, values: &[f64]) -> Vec<Var> {
        values.iter().map(|&v| self.var(v)).collect()
    }

    /// Read the primal `f64` value of a node.
    #[inline]
    pub fn val(&self, v: Var) -> f64 {
        self.nodes[v.id].val
    }

    #[inline]
    pub fn add(&mut self, a: Var, b: Var) -> Var {
        let val = self.val(a) + self.val(b);
        self.push_binary(val, a, 1.0, b, 1.0)
    }

    #[inline]
    pub fn add_const(&mut self, a: Var, c: f64) -> Var {
        let val = self.val(a) + c;
        self.push_unary(val, a, 1.0)
    }

    #[inline]
    pub fn sub(&mut self, a: Var, b: Var) -> Var {
        let val = self.val(a) - self.val(b);
        self.push_binary(val, a, 1.0, b, -1.0)
    }

    #[inline]
    pub fn sub_const(&mut self, a: Var, c: f64) -> Var {
        let val = self.val(a) - c;
        self.push_unary(val, a, 1.0)
    }

    #[inline]
    pub fn const_sub(&mut self, c: f64, a: Var) -> Var {
        let val = c - self.val(a);
        self.push_unary(val, a, -1.0)
    }

    #[inline]
    pub fn neg(&mut self, a: Var) -> Var {
        let val = -self.val(a);
        self.push_unary(val, a, -1.0)
    }

    #[inline]
    pub fn mul(&mut self, a: Var, b: Var) -> Var {
        let va = self.val(a);
        let vb = self.val(b);
        self.push_binary(va * vb, a, vb, b, va)
    }

    #[inline]
    pub fn scale(&mut self, a: Var, c: f64) -> Var {
        let val = self.val(a) * c;
        self.push_unary(val, a, c)
    }

    #[inline]
    pub fn div(&mut self, a: Var, b: Var) -> Var {
        let va = self.val(a);
        let vb = self.val(b);
        let inv_b = 1.0 / vb;
        self.push_binary(va * inv_b, a, inv_b, b, -va * inv_b * inv_b)
    }

    #[inline]
    pub fn square(&mut self, a: Var) -> Var {
        let va = self.val(a);
        self.push_unary(va * va, a, 2.0 * va)
    }

    #[inline]
    pub fn sqrt(&mut self, a: Var) -> Var {
        let s = self.val(a).sqrt();
        self.push_unary(s, a, 0.5 / s)
    }

    #[inline]
    pub fn powi(&mut self, a: Var, n: i32) -> Var {
        match n {
            0 => self.constant(1.0),
            1 => a,
            2 => self.square(a),
            _ => {
                let va = self.val(a);
                self.push_unary(va.powi(n), a, (n as f64) * va.powi(n - 1))
            }
        }
    }

    #[inline]
    pub fn powf(&mut self, a: Var, p: f64) -> Var {
        let va = self.val(a);
        self.push_unary(va.powf(p), a, p * va.powf(p - 1.0))
    }

    #[inline]
    pub fn exp(&mut self, a: Var) -> Var {
        let e = self.val(a).exp();
        self.push_unary(e, a, e)
    }

    #[inline]
    pub fn ln(&mut self, a: Var) -> Var {
        let va = self.val(a);
        self.push_unary(va.ln(), a, 1.0 / va)
    }

    #[inline]
    pub fn sin(&mut self, a: Var) -> Var {
        let va = self.val(a);
        self.push_unary(va.sin(), a, va.cos())
    }

    #[inline]
    pub fn cos(&mut self, a: Var) -> Var {
        let va = self.val(a);
        self.push_unary(va.cos(), a, -va.sin())
    }

    #[inline]
    pub fn tanh(&mut self, a: Var) -> Var {
        let t = self.val(a).tanh();
        self.push_unary(t, a, 1.0 - t * t)
    }

    #[inline]
    pub fn sigmoid(&mut self, a: Var) -> Var {
        let s = 1.0 / (1.0 + (-self.val(a)).exp());
        self.push_unary(s, a, s * (1.0 - s))
    }

    #[inline]
    pub fn silu(&mut self, a: Var) -> Var {
        let s = self.sigmoid(a);
        self.mul(a, s)
    }

    #[inline]
    pub fn softplus(&mut self, a: Var) -> Var {
        let va = self.val(a);
        let val = if va > 30.0 { va } else { (1.0 + va.exp()).ln() };
        let s = 1.0 / (1.0 + (-va).exp());
        self.push_unary(val, a, s)
    }

    #[inline]
    pub fn relu(&mut self, a: Var) -> Var {
        let va = self.val(a);
        if va > 0.0 {
            self.push_unary(va, a, 1.0)
        } else {
            self.push_unary(0.0, a, 0.0)
        }
    }

    #[inline]
    pub fn abs(&mut self, a: Var) -> Var {
        let va = self.val(a);
        self.push_unary(va.abs(), a, va.signum())
    }

    /// Fused sum of variables; returns constant `0.0` if empty.
    pub fn sum(&mut self, vars: &[Var]) -> Var {
        if vars.is_empty() {
            return self.constant(0.0);
        }
        let mut acc = vars[0];
        for &v in &vars[1..] {
            acc = self.add(acc, v);
        }
        acc
    }

    /// Mean squared error over slices of predictions and target scalars.
    pub fn mse_targets(&mut self, preds: &[Var], targets: &[f64]) -> Var {
        assert_eq!(preds.len(), targets.len());
        if preds.is_empty() {
            return self.constant(0.0);
        }
        let mut acc = self.constant(0.0);
        for (&p, &t) in preds.iter().zip(targets.iter()) {
            let diff = self.sub_const(p, t);
            let sq = self.square(diff);
            acc = self.add(acc, sq);
        }
        self.scale(acc, 1.0 / preds.len() as f64)
    }

    /// Mean of squared values (used for PDE/ODE physics residual loss).
    pub fn mean_square(&mut self, residuals: &[Var]) -> Var {
        if residuals.is_empty() {
            return self.constant(0.0);
        }
        let mut acc = self.constant(0.0);
        for &r in residuals {
            let sq = self.square(r);
            acc = self.add(acc, sq);
        }
        self.scale(acc, 1.0 / residuals.len() as f64)
    }

    /// Reverse-mode sweep computing `∂output / ∂v` for all nodes `v` on the tape.
    pub fn backward(&self, output: Var) -> Gradients {
        let n = self.nodes.len();
        let mut adjoints = vec![0.0; n];
        adjoints[output.id] = 1.0;

        for idx in (0..=output.id).rev() {
            let adj = adjoints[idx];
            if adj == 0.0 {
                continue;
            }
            let node = self.nodes[idx];
            match node.arity {
                1 => {
                    adjoints[node.parents[0]] += adj * node.weights[0];
                }
                2 => {
                    adjoints[node.parents[0]] += adj * node.weights[0];
                    adjoints[node.parents[1]] += adj * node.weights[1];
                }
                _ => {}
            }
        }

        Gradients { adjoints }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use synapse_core::numdiff;

    #[test]
    fn reverse_ad_matches_numerical_gradient() {
        let f_num = |v: &[f64]| (v[0] * v[1]).sin() + (v[0] + v[2]).tanh() * v[1].exp() / (v[2] + 3.0);
        let x = [0.6, -0.4, 1.2];

        let mut tape = Tape::new();
        let vx = tape.var(x[0]);
        let vy = tape.var(x[1]);
        let vz = tape.var(x[2]);

        let xy = tape.mul(vx, vy);
        let t1 = tape.sin(xy);
        let xz = tape.add(vx, vz);
        let t2 = tape.tanh(xz);
        let ey = tape.exp(vy);
        let num = tape.mul(t2, ey);
        let den = tape.add_const(vz, 3.0);
        let frac = tape.div(num, den);
        let out = tape.add(t1, frac);

        assert!((tape.val(out) - f_num(&x)).abs() < 1e-12);
        let grads = tape.backward(out);
        let num_g = numdiff::numerical_gradient(f_num, &x, 1e-6);

        for (i, &v) in [vx, vy, vz].iter().enumerate() {
            assert!(
                (grads.wrt(v) - num_g[i]).abs() < 1e-7,
                "idx={i}, ad={}, num={}",
                grads.wrt(v),
                num_g[i]
            );
        }
    }
}
