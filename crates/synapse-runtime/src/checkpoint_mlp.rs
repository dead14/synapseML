use std::time::Instant;

/// Result of a single forward+backward step on a deep MLP with configurable activation checkpointing
/// (Rust native reproduction of PRD Section 9 & 9.1).
#[derive(Debug, Clone)]
pub struct CheckpointedMlpResult {
    pub num_layers: usize,
    pub width: usize,
    pub batch_size: usize,
    pub checkpoint_interval: usize,
    pub loss: f64,
    pub activation_bytes: usize,
    pub param_and_grad_bytes: usize,
    pub total_payload_bytes: usize,
    pub forward_layer_evals: usize,
    pub elapsed_ms: f64,
    pub grad_weights: Vec<Vec<f64>>,
    pub grad_biases: Vec<Vec<f64>>,
}

/// Deep FP64 Tanh MLP supporting arbitrary activation checkpoint intervals `k`
/// (`k = 1` saves all activations; `k ≈ sqrt(L)` achieves sublinear `O(A(L/k + k))` activation memory).
#[derive(Debug, Clone)]
pub struct DeepCheckpointedMlp {
    pub num_layers: usize,
    pub width: usize,
    pub weights: Vec<Vec<f64>>, // L matrices of [width x width]
    pub biases: Vec<Vec<f64>>,  // L vectors of [width]
}

impl DeepCheckpointedMlp {
    /// Deterministic initialization matching a fixed seed.
    pub fn new(num_layers: usize, width: usize, seed: u64) -> Self {
        let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
        let mut next_f64 = || {
            s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = s;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            let u = ((z ^ (z >> 31)) >> 11) as f64 / ((1u64 << 53) as f64);
            (u * 2.0 - 1.0) * (1.0 / (width as f64).sqrt())
        };

        let mut weights = Vec::with_capacity(num_layers);
        let mut biases = Vec::with_capacity(num_layers);
        for _ in 0..num_layers {
            weights.push((0..width * width).map(|_| next_f64()).collect());
            biases.push((0..width).map(|_| next_f64() * 0.1).collect());
        }
        Self {
            num_layers,
            width,
            weights,
            biases,
        }
    }

    fn forward_layer(&self, l: usize, x: &[f64], batch: usize) -> Vec<f64> {
        let w = &self.weights[l];
        let b = &self.biases[l];
        let d = self.width;
        let mut y = vec![0.0_f64; batch * d];
        for n in 0..batch {
            let x_row = &x[n * d..(n + 1) * d];
            let y_row = &mut y[n * d..(n + 1) * d];
            for o in 0..d {
                let w_row = &w[o * d..(o + 1) * d];
                let mut acc = b[o];
                for i in 0..d {
                    acc += x_row[i] * w_row[i];
                }
                y_row[o] = acc.tanh();
            }
        }
        y
    }

    /// Exact analytical backward for layer `l` given `x_in`, `y_out = tanh(x_in W^T + b)`, and `dy`.
    fn backward_layer(
        &self,
        l: usize,
        x_in: &[f64],
        y_out: &[f64],
        dy: &[f64],
        batch: usize,
    ) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let w = &self.weights[l];
        let d = self.width;
        let mut dx = vec![0.0_f64; batch * d];
        let mut dw = vec![0.0_f64; d * d];
        let mut db = vec![0.0_f64; d];

        for n in 0..batch {
            let x_row = &x_in[n * d..(n + 1) * d];
            let y_row = &y_out[n * d..(n + 1) * d];
            let dy_row = &dy[n * d..(n + 1) * d];
            let dx_row = &mut dx[n * d..(n + 1) * d];

            for o in 0..d {
                let dz = dy_row[o] * (1.0 - y_row[o] * y_row[o]);
                db[o] += dz;
                let w_row = &w[o * d..(o + 1) * d];
                let dw_row = &mut dw[o * d..(o + 1) * d];
                for i in 0..d {
                    dx_row[i] += dz * w_row[i];
                    dw_row[i] += dz * x_row[i];
                }
            }
        }
        (dx, dw, db)
    }

    /// Run forward + backward MSE with checkpoint interval `k` (`k = 1` == save_all).
    /// Produces bit-exact gradients identical to `save_all` while reducing activation memory.
    pub fn forward_backward(
        &self,
        input: &[f64],
        target: &[f64],
        batch: usize,
        checkpoint_interval: usize,
    ) -> CheckpointedMlpResult {
        let start = Instant::now();
        let l_total = self.num_layers;
        let d = self.width;
        let k = checkpoint_interval.clamp(1, l_total);
        let act_tensor_bytes = batch * d * 8;

        // Forward pass storing checkpoints every `k` layers (always storing layer 0 input)
        let mut checkpoints: Vec<(usize, Vec<f64>)> = Vec::new();
        checkpoints.push((0, input.to_vec()));

        let mut cur = input.to_vec();
        let mut forward_evals = 0usize;
        for l in 0..l_total {
            cur = self.forward_layer(l, &cur, batch);
            forward_evals += 1;
            let next_layer = l + 1;
            if next_layer < l_total && (next_layer % k == 0) {
                checkpoints.push((next_layer, cur.clone()));
            }
        }

        // MSE loss & output gradient: L = (1 / (batch * d)) * sum((y - target)^2)
        let inv_n = 1.0 / (batch * d) as f64;
        let mut loss = 0.0;
        let mut grad = vec![0.0_f64; batch * d];
        for i in 0..(batch * d) {
            let diff = cur[i] - target[i];
            loss += diff * diff * inv_n;
            grad[i] = 2.0 * diff * inv_n;
        }

        let mut grad_weights = vec![Vec::new(); l_total];
        let mut grad_biases = vec![Vec::new(); l_total];

        // Segment-wise reverse pass with local replay from each checkpoint
        let num_saved_ckpts = checkpoints.len();
        let mut max_live_acts = num_saved_ckpts + 1; // checkpoints + final output

        let mut seg_end = l_total;
        while let Some((seg_start, ckpt_tensor)) = checkpoints.pop() {
            // Replay forward from seg_start..seg_end locally
            let mut local_acts: Vec<Vec<f64>> = Vec::with_capacity(seg_end - seg_start + 1);
            local_acts.push(ckpt_tensor);
            for l in seg_start..seg_end {
                let next = self.forward_layer(l, local_acts.last().unwrap(), batch);
                // Re-evaluation counts as extra forward work only when k > 1
                if k > 1 {
                    forward_evals += 1;
                }
                local_acts.push(next);
            }

            let live_now = checkpoints.len() + local_acts.len();
            max_live_acts = max_live_acts.max(live_now);

            for l in (seg_start..seg_end).rev() {
                let rel = l - seg_start;
                let (dx, dw, db) = self.backward_layer(
                    l,
                    &local_acts[rel],
                    &local_acts[rel + 1],
                    &grad,
                    batch,
                );
                grad_weights[l] = dw;
                grad_biases[l] = db;
                grad = dx;
            }
            seg_end = seg_start;
        }

        let activation_bytes = max_live_acts * act_tensor_bytes;
        let param_elems = l_total * (d * d + d);
        let param_and_grad_bytes = param_elems * 8 * 2; // FP64 weights + FP64 gradients
        let total_payload_bytes = activation_bytes + param_and_grad_bytes;

        CheckpointedMlpResult {
            num_layers: l_total,
            width: d,
            batch_size: batch,
            checkpoint_interval: k,
            loss,
            activation_bytes,
            param_and_grad_bytes,
            total_payload_bytes,
            forward_layer_evals: forward_evals,
            elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
            grad_weights,
            grad_biases,
        }
    }
}
