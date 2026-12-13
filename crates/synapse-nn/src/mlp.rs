use serde::{Deserialize, Serialize};
use std::fs;
use std::path::Path;

use synapse_autodiff::{DiffJet2, Dual, Jet2, Tape, Var};
use synapse_core::{Result, Rng, SynapseError};

use crate::activation::Activation;

/// Flat-parameter Multi-Layer Perceptron designed for Physics-Informed Neural Networks.
///
/// Supports:
/// - Fast `f64` inference (`eval`, `eval_scalar`)
/// - Exact 1st & 2nd spatial derivatives via `Jet2` (`eval_jet2`)
/// - Reverse-mode parameter differentiation (`forward_var`)
/// - Mixed-mode differentiable 1st & 2nd spatial derivatives (`forward_diff_jet2`), enabling
///   exact `∂/∂θ (∂²u_θ / ∂x²)` through a single reverse pass.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MLP {
    layer_dims: Vec<usize>,
    activation: Activation,
    output_activation: Activation,
    params: Vec<f64>,
}

/// Fluent builder for [`MLP`].
#[derive(Debug, Clone)]
pub struct MLPBuilder {
    input_dim: Option<usize>,
    hidden_layers: Vec<usize>,
    output_dim: Option<usize>,
    activation: Activation,
    output_activation: Activation,
    seed: u64,
}

impl Default for MLPBuilder {
    fn default() -> Self {
        Self {
            input_dim: None,
            hidden_layers: vec![32, 32],
            output_dim: None,
            activation: Activation::Tanh,
            output_activation: Activation::Identity,
            seed: 42,
        }
    }
}

impl MLPBuilder {
    pub fn input_dim(mut self, dim: usize) -> Self {
        self.input_dim = Some(dim);
        self
    }

    pub fn hidden_layers(mut self, dims: &[usize]) -> Self {
        self.hidden_layers = dims.to_vec();
        self
    }

    pub fn output_dim(mut self, dim: usize) -> Self {
        self.output_dim = Some(dim);
        self
    }

    pub fn activation(mut self, activation: Activation) -> Self {
        self.activation = activation;
        self
    }

    pub fn output_activation(mut self, activation: Activation) -> Self {
        self.output_activation = activation;
        self
    }

    pub fn seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    pub fn build(self) -> Result<MLP> {
        let in_dim = self
            .input_dim
            .ok_or_else(|| SynapseError::InvalidConfig("MLP input_dim must be specified".into()))?;
        let out_dim = self.output_dim.ok_or_else(|| {
            SynapseError::InvalidConfig("MLP output_dim must be specified".into())
        })?;
        if in_dim == 0 || out_dim == 0 {
            return Err(SynapseError::InvalidConfig(
                "MLP input_dim and output_dim must be > 0".into(),
            ));
        }
        for &h in &self.hidden_layers {
            if h == 0 {
                return Err(SynapseError::InvalidConfig(
                    "Hidden layer width must be > 0".into(),
                ));
            }
        }

        let mut layer_dims = Vec::with_capacity(self.hidden_layers.len() + 2);
        layer_dims.push(in_dim);
        layer_dims.extend_from_slice(&self.hidden_layers);
        layer_dims.push(out_dim);

        let mut rng = Rng::from_seed(self.seed);
        let mut params = Vec::new();

        for l in 0..(layer_dims.len() - 1) {
            let fan_in = layer_dims[l];
            let fan_out = layer_dims[l + 1];

            // Xavier / Glorot normal initialization (or SIREN uniform for Sin)
            if self.activation == Activation::Sin && l < layer_dims.len() - 2 {
                let bound = if l == 0 {
                    1.0 / (fan_in as f64)
                } else {
                    (6.0 / fan_in as f64).sqrt()
                };
                for _ in 0..(fan_out * fan_in) {
                    params.push(rng.uniform_range(-bound, bound));
                }
            } else {
                let std_dev = (2.0 / (fan_in + fan_out) as f64).sqrt();
                for _ in 0..(fan_out * fan_in) {
                    params.push(rng.normal_dist(0.0, std_dev));
                }
            }
            // Zero biases
            for _ in 0..fan_out {
                params.push(0.0);
            }
        }

        Ok(MLP {
            layer_dims,
            activation: self.activation,
            output_activation: self.output_activation,
            params,
        })
    }
}

impl MLP {
    pub fn builder() -> MLPBuilder {
        MLPBuilder::default()
    }

    pub fn input_dim(&self) -> usize {
        self.layer_dims[0]
    }

    pub fn output_dim(&self) -> usize {
        *self.layer_dims.last().unwrap()
    }

    pub fn layer_dims(&self) -> &[usize] {
        &self.layer_dims
    }

    pub fn num_layers(&self) -> usize {
        self.layer_dims.len() - 1
    }

    pub fn num_params(&self) -> usize {
        self.params.len()
    }

    pub fn params(&self) -> &[f64] {
        &self.params
    }

    pub fn params_mut(&mut self) -> &mut [f64] {
        &mut self.params
    }

    pub fn set_params(&mut self, new_params: &[f64]) -> Result<()> {
        if new_params.len() != self.params.len() {
            return Err(SynapseError::DimensionMismatch {
                expected: self.params.len().to_string(),
                actual: new_params.len().to_string(),
            });
        }
        self.params.copy_from_slice(new_params);
        Ok(())
    }

    pub fn activation(&self) -> Activation {
        self.activation
    }

    /// Pure `f64` forward pass for fast inference.
    pub fn eval(&self, input: &[f64]) -> Vec<f64> {
        debug_assert_eq!(input.len(), self.input_dim());
        let mut h = input.to_vec();
        let num_layers = self.num_layers();
        let mut offset = 0;

        for l in 0..num_layers {
            let fan_in = self.layer_dims[l];
            let fan_out = self.layer_dims[l + 1];
            let w_len = fan_out * fan_in;
            let weights = &self.params[offset..offset + w_len];
            let biases = &self.params[offset + w_len..offset + w_len + fan_out];
            offset += w_len + fan_out;

            let act = if l == num_layers - 1 {
                self.output_activation
            } else {
                self.activation
            };

            let mut next = vec![0.0; fan_out];
            for o in 0..fan_out {
                let row_start = o * fan_in;
                let mut sum = biases[o];
                for i in 0..fan_in {
                    sum += weights[row_start + i] * h[i];
                }
                next[o] = act.apply_f64(sum);
            }
            h = next;
        }
        h
    }

    /// Convenience scalar inference when `output_dim() == 1`.
    pub fn eval_scalar(&self, input: &[f64]) -> f64 {
        self.eval(input)[0]
    }

    /// Forward-mode Dual pass computing value & first derivative w.r.t. coordinate `axis`.
    pub fn eval_dual(&self, input: &[f64], axis: usize) -> Vec<Dual> {
        debug_assert_eq!(input.len(), self.input_dim());
        let mut h: Vec<Dual> = input
            .iter()
            .enumerate()
            .map(|(i, &v)| {
                if i == axis {
                    Dual::variable(v)
                } else {
                    Dual::constant(v)
                }
            })
            .collect();

        let num_layers = self.num_layers();
        let mut offset = 0;
        for l in 0..num_layers {
            let fan_in = self.layer_dims[l];
            let fan_out = self.layer_dims[l + 1];
            let w_len = fan_out * fan_in;
            let weights = &self.params[offset..offset + w_len];
            let biases = &self.params[offset + w_len..offset + w_len + fan_out];
            offset += w_len + fan_out;

            let act = if l == num_layers - 1 {
                self.output_activation
            } else {
                self.activation
            };

            let mut next = Vec::with_capacity(fan_out);
            for o in 0..fan_out {
                let row_start = o * fan_in;
                let mut sum = Dual::constant(biases[o]);
                for i in 0..fan_in {
                    sum = sum + weights[row_start + i] * h[i];
                }
                next.push(act.apply_dual(sum));
            }
            h = next;
        }
        h
    }

    /// Forward-mode Jet2 pass computing `(u, ∂u/∂axis, ∂²u/∂axis²)` without tape overhead.
    pub fn eval_jet2(&self, input: &[f64], axis: usize) -> Vec<Jet2> {
        debug_assert_eq!(input.len(), self.input_dim());
        let mut h: Vec<Jet2> = input
            .iter()
            .enumerate()
            .map(|(i, &v)| {
                if i == axis {
                    Jet2::variable(v)
                } else {
                    Jet2::constant(v)
                }
            })
            .collect();

        let num_layers = self.num_layers();
        let mut offset = 0;
        for l in 0..num_layers {
            let fan_in = self.layer_dims[l];
            let fan_out = self.layer_dims[l + 1];
            let w_len = fan_out * fan_in;
            let weights = &self.params[offset..offset + w_len];
            let biases = &self.params[offset + w_len..offset + w_len + fan_out];
            offset += w_len + fan_out;

            let act = if l == num_layers - 1 {
                self.output_activation
            } else {
                self.activation
            };

            let mut next = Vec::with_capacity(fan_out);
            for o in 0..fan_out {
                let row_start = o * fan_in;
                let mut sum = Jet2::constant(biases[o]);
                for i in 0..fan_in {
                    sum = sum + weights[row_start + i] * h[i];
                }
                next.push(act.apply_jet2(sum));
            }
            h = next;
        }
        h
    }

    /// Reverse-mode AD forward pass for data, initial-condition, and boundary-condition losses.
    pub fn forward_var(&self, tape: &mut Tape, param_vars: &[Var], input: &[f64]) -> Vec<Var> {
        debug_assert_eq!(input.len(), self.input_dim());
        debug_assert_eq!(param_vars.len(), self.params.len());

        let input_vars: Vec<Var> = input.iter().map(|&v| tape.constant(v)).collect();
        self.forward_var_from_vars(tape, param_vars, &input_vars)
    }

    /// Reverse-mode AD forward pass accepting tape variables as inputs.
    pub fn forward_var_from_vars(
        &self,
        tape: &mut Tape,
        param_vars: &[Var],
        input: &[Var],
    ) -> Vec<Var> {
        debug_assert_eq!(input.len(), self.input_dim());
        let mut h = input.to_vec();
        let num_layers = self.num_layers();
        let mut offset = 0;

        for l in 0..num_layers {
            let fan_in = self.layer_dims[l];
            let fan_out = self.layer_dims[l + 1];
            let w_len = fan_out * fan_in;
            let weights = &param_vars[offset..offset + w_len];
            let biases = &param_vars[offset + w_len..offset + w_len + fan_out];
            offset += w_len + fan_out;

            let act = if l == num_layers - 1 {
                self.output_activation
            } else {
                self.activation
            };

            let mut next = Vec::with_capacity(fan_out);
            for o in 0..fan_out {
                let row_start = o * fan_in;
                let mut sum = biases[o];
                for i in 0..fan_in {
                    let prod = tape.mul(weights[row_start + i], h[i]);
                    sum = tape.add(sum, prod);
                }
                next.push(act.apply_var(tape, sum));
            }
            h = next;
        }
        h
    }

    /// Mixed-mode higher-order AD forward pass computing `(u, ∂u/∂axis, ∂²u/∂axis²)`
    /// as tape [`Var`] nodes fully differentiable with respect to all network parameters `θ`.
    pub fn forward_diff_jet2(
        &self,
        tape: &mut Tape,
        param_vars: &[Var],
        input: &[f64],
        axis: usize,
    ) -> Vec<DiffJet2> {
        debug_assert_eq!(input.len(), self.input_dim());
        debug_assert_eq!(param_vars.len(), self.params.len());
        debug_assert!(axis < self.input_dim());

        let mut h: Vec<DiffJet2> = input
            .iter()
            .enumerate()
            .map(|(i, &v)| {
                if i == axis {
                    DiffJet2::variable(tape, v)
                } else {
                    DiffJet2::constant(tape, v)
                }
            })
            .collect();

        let num_layers = self.num_layers();
        let mut offset = 0;

        for l in 0..num_layers {
            let fan_in = self.layer_dims[l];
            let fan_out = self.layer_dims[l + 1];
            let w_len = fan_out * fan_in;
            let weights = &param_vars[offset..offset + w_len];
            let biases = &param_vars[offset + w_len..offset + w_len + fan_out];
            offset += w_len + fan_out;

            let act = if l == num_layers - 1 {
                self.output_activation
            } else {
                self.activation
            };

            let mut next = Vec::with_capacity(fan_out);
            for o in 0..fan_out {
                let row_start = o * fan_in;
                let mut sum = DiffJet2::from_var_constant(tape, biases[o]);
                for i in 0..fan_in {
                    let term = DiffJet2::mul_param(tape, weights[row_start + i], h[i]);
                    sum = DiffJet2::add(tape, sum, term);
                }
                next.push(act.apply_diff_jet2(tape, sum));
            }
            h = next;
        }
        h
    }

    /// Save model architecture and parameters to a `.syn` JSON file.
    pub fn save<P: AsRef<Path>>(&self, path: P) -> Result<()> {
        let json = serde_json::to_string_pretty(self)
            .map_err(|e| SynapseError::IoError(e.to_string()))?;
        fs::write(path, json)?;
        Ok(())
    }

    /// Load model architecture and parameters from a `.syn` JSON file.
    pub fn load<P: AsRef<Path>>(path: P) -> Result<Self> {
        let content = fs::read_to_string(path)?;
        let model: Self = serde_json::from_str(&content)
            .map_err(|e| SynapseError::IoError(e.to_string()))?;
        Ok(model)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use synapse_core::numdiff;

    #[test]
    fn mlp_diff_jet2_gradient_check() {
        let model = MLP::builder()
            .input_dim(2)
            .hidden_layers(&[6, 6])
            .output_dim(1)
            .activation(Activation::Tanh)
            .seed(7)
            .build()
            .unwrap();

        let pt = [0.4, 0.7];
        // Compute PDE-like loss: (u_t - 0.1 * u_xx)^2
        let mut tape = Tape::new();
        let p_vars = tape.vars(model.params());
        let jet_x = model.forward_diff_jet2(&mut tape, &p_vars, &pt, 0);
        let jet_t = model.forward_diff_jet2(&mut tape, &p_vars, &pt, 1);
        let alpha_uxx = tape.scale(jet_x[0].d2, 0.1);
        let res = tape.sub(jet_t[0].d1, alpha_uxx);
        let loss = tape.square(res);
        let grads = tape.backward(loss);

        // Verify against finite difference over parameters
        let eval_pde_loss = |params: &[f64]| {
            let mut m = model.clone();
            m.set_params(params).unwrap();
            let u_xx = m.eval_jet2(&pt, 0)[0].d2;
            let u_t = m.eval_jet2(&pt, 1)[0].d1;
            let r = u_t - 0.1 * u_xx;
            r * r
        };
        let num_g = numdiff::numerical_gradient(eval_pde_loss, model.params(), 1e-6);

        assert!((tape.val(loss) - eval_pde_loss(model.params())).abs() < 1e-12);
        for i in 0..model.num_params() {
            let ad_g = grads.wrt(p_vars[i]);
            assert!(
                (ad_g - num_g[i]).abs() < 1e-6,
                "MLP PDE grad mismatch at param {i}: ad={ad_g}, num={}",
                num_g[i]
            );
        }
    }
}
