use serde::{Deserialize, Serialize};
use synapse_autodiff::{DiffJet2, Dual, Jet2, Tape, Var};

/// Smooth activation functions suitable for higher-order PDE differentiation in PINNs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Activation {
    /// Hyperbolic tangent (default for PINNs due to smooth infinite differentiability).
    Tanh,
    /// Logistic sigmoid `1 / (1 + e^-x)`.
    Sigmoid,
    /// Sigmoid Linear Unit / Swish `x * sigmoid(x)`.
    SiLU,
    /// Sinusoidal activation (SIREN), effective for oscillatory & wave PDEs.
    Sin,
    /// Smooth approximation to ReLU: `ln(1 + e^x)`.
    Softplus,
    /// Linear identity `f(x) = x`.
    Identity,
}

impl Activation {
    #[inline]
    pub fn apply_f64(self, x: f64) -> f64 {
        match self {
            Activation::Tanh => x.tanh(),
            Activation::Sigmoid => 1.0 / (1.0 + (-x).exp()),
            Activation::SiLU => x / (1.0 + (-x).exp()),
            Activation::Sin => x.sin(),
            Activation::Softplus => {
                if x > 30.0 {
                    x
                } else {
                    (1.0 + x.exp()).ln()
                }
            }
            Activation::Identity => x,
        }
    }

    #[inline]
    pub fn apply_dual(self, x: Dual) -> Dual {
        match self {
            Activation::Tanh => x.tanh(),
            Activation::Sigmoid => x.sigmoid(),
            Activation::SiLU => x.silu(),
            Activation::Sin => x.sin(),
            Activation::Softplus => x.softplus(),
            Activation::Identity => x,
        }
    }

    #[inline]
    pub fn apply_jet2(self, x: Jet2) -> Jet2 {
        match self {
            Activation::Tanh => x.tanh(),
            Activation::Sigmoid => x.sigmoid(),
            Activation::SiLU => x.silu(),
            Activation::Sin => x.sin(),
            Activation::Softplus => x.softplus(),
            Activation::Identity => x,
        }
    }

    #[inline]
    pub fn apply_var(self, tape: &mut Tape, x: Var) -> Var {
        match self {
            Activation::Tanh => tape.tanh(x),
            Activation::Sigmoid => tape.sigmoid(x),
            Activation::SiLU => tape.silu(x),
            Activation::Sin => tape.sin(x),
            Activation::Softplus => tape.softplus(x),
            Activation::Identity => x,
        }
    }

    #[inline]
    pub fn apply_diff_jet2(self, tape: &mut Tape, x: DiffJet2) -> DiffJet2 {
        match self {
            Activation::Tanh => DiffJet2::tanh(tape, x),
            Activation::Sigmoid => DiffJet2::sigmoid(tape, x),
            Activation::SiLU => DiffJet2::silu(tape, x),
            Activation::Sin => DiffJet2::sin(tape, x),
            Activation::Softplus => DiffJet2::softplus(tape, x),
            Activation::Identity => x,
        }
    }
}
