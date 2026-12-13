use synapse_contracts::{ContractError, ContractResult};

use crate::allocator::BudgetedAllocator;

/// Conv2D operator geometry (NHWC input layout `[N, H, W, C_in]`, weights `[C_out, K_h, K_w, C_in]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Conv2dConfig {
    pub in_channels: usize,
    pub out_channels: usize,
    pub kernel_h: usize,
    pub kernel_w: usize,
    pub stride: usize,
    pub padding: usize,
}

impl Conv2dConfig {
    pub fn output_hw(&self, in_h: usize, in_w: usize) -> ContractResult<(usize, usize)> {
        if self.stride == 0 || self.kernel_h == 0 || self.kernel_w == 0 {
            return Err(ContractError::InvalidShape {
                expected: "non-zero kernel and stride".into(),
                actual: format!(
                    "kh={}, kw={}, stride={}",
                    self.kernel_h, self.kernel_w, self.stride
                ),
            });
        }
        let padded_h = in_h + 2 * self.padding;
        let padded_w = in_w + 2 * self.padding;
        if padded_h < self.kernel_h || padded_w < self.kernel_w {
            return Err(ContractError::InvalidShape {
                expected: format!("padded input >= kernel ({}x{})", self.kernel_h, self.kernel_w),
                actual: format!("{padded_h}x{padded_w}"),
            });
        }
        let out_h = (padded_h - self.kernel_h) / self.stride + 1;
        let out_w = (padded_w - self.kernel_w) / self.stride + 1;
        Ok((out_h, out_w))
    }

    /// Exact full-im2col workspace bytes for FP32: `4 * N * H_out * W_out * K_h * K_w * C_in`.
    pub fn full_im2col_workspace_bytes(
        &self,
        n: usize,
        in_h: usize,
        in_w: usize,
    ) -> ContractResult<usize> {
        let (out_h, out_w) = self.output_hw(in_h, in_w)?;
        let patch_dim = self.kernel_h * self.kernel_w * self.in_channels;
        n.checked_mul(out_h)
            .and_then(|v| v.checked_mul(out_w))
            .and_then(|v| v.checked_mul(patch_dim))
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| ContractError::SizeOverflow {
                context: "full im2col workspace bytes overflow".into(),
            })
    }

    /// Exact tiled-im2col workspace bytes for processing `tile_rows` output rows at a time.
    pub fn tiled_workspace_bytes(
        &self,
        in_h: usize,
        in_w: usize,
        tile_rows: usize,
    ) -> ContractResult<usize> {
        let (out_h, out_w) = self.output_hw(in_h, in_w)?;
        let rows = tile_rows.clamp(1, out_h);
        let patch_dim = self.kernel_h * self.kernel_w * self.in_channels;
        rows.checked_mul(out_w)
            .and_then(|v| v.checked_mul(patch_dim))
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| ContractError::SizeOverflow {
                context: "tiled im2col workspace bytes overflow".into(),
            })
    }
}

/// Reference direct-loop FP64 Conv2D oracle (zero im2col workspace) for numeric parity verification.
pub fn conv2d_reference_f64(
    input: &[f64],
    in_dims: [usize; 4], // [N, H, W, C_in]
    weight: &[f64],      // [C_out, K_h, K_w, C_in]
    bias: &[f64],        // [C_out]
    cfg: Conv2dConfig,
) -> ContractResult<(Vec<f64>, [usize; 4])> {
    let [n, in_h, in_w, c_in] = in_dims;
    if c_in != cfg.in_channels {
        return Err(ContractError::InvalidShape {
            expected: format!("C_in={}", cfg.in_channels),
            actual: format!("C_in={c_in}"),
        });
    }
    let (out_h, out_w) = cfg.output_hw(in_h, in_w)?;
    let mut out = vec![0.0_f64; n * out_h * out_w * cfg.out_channels];

    for b in 0..n {
        for oh in 0..out_h {
            for ow in 0..out_w {
                let out_base = ((b * out_h + oh) * out_w + ow) * cfg.out_channels;
                for oc in 0..cfg.out_channels {
                    let mut acc = bias[oc];
                    for kh in 0..cfg.kernel_h {
                        let ih = (oh * cfg.stride + kh) as isize - cfg.padding as isize;
                        if ih < 0 || ih >= in_h as isize {
                            continue;
                        }
                        for kw in 0..cfg.kernel_w {
                            let iw = (ow * cfg.stride + kw) as isize - cfg.padding as isize;
                            if iw < 0 || iw >= in_w as isize {
                                continue;
                            }
                            let in_base = ((b * in_h + ih as usize) * in_w + iw as usize) * c_in;
                            let w_base =
                                ((oc * cfg.kernel_h + kh) * cfg.kernel_w + kw) * cfg.in_channels;
                            for ic in 0..c_in {
                                acc += input[in_base + ic] * weight[w_base + ic];
                            }
                        }
                    }
                    out[out_base + oc] = acc;
                }
            }
        }
    }

    Ok((out, [n, out_h, out_w, cfg.out_channels]))
}

/// Reference direct-loop FP32 Conv2D (zero im2col workspace).
pub fn conv2d_reference_f32(
    input: &[f32],
    in_dims: [usize; 4],
    weight: &[f32],
    bias: &[f32],
    cfg: Conv2dConfig,
) -> ContractResult<(Vec<f32>, [usize; 4])> {
    let [n, in_h, in_w, c_in] = in_dims;
    if c_in != cfg.in_channels {
        return Err(ContractError::InvalidShape {
            expected: format!("C_in={}", cfg.in_channels),
            actual: format!("C_in={c_in}"),
        });
    }
    let (out_h, out_w) = cfg.output_hw(in_h, in_w)?;
    let mut out = vec![0.0_f32; n * out_h * out_w * cfg.out_channels];

    for b in 0..n {
        for oh in 0..out_h {
            for ow in 0..out_w {
                let out_base = ((b * out_h + oh) * out_w + ow) * cfg.out_channels;
                for oc in 0..cfg.out_channels {
                    let mut acc = bias[oc];
                    for kh in 0..cfg.kernel_h {
                        let ih = (oh * cfg.stride + kh) as isize - cfg.padding as isize;
                        if ih < 0 || ih >= in_h as isize {
                            continue;
                        }
                        for kw in 0..cfg.kernel_w {
                            let iw = (ow * cfg.stride + kw) as isize - cfg.padding as isize;
                            if iw < 0 || iw >= in_w as isize {
                                continue;
                            }
                            let in_base = ((b * in_h + ih as usize) * in_w + iw as usize) * c_in;
                            let w_base =
                                ((oc * cfg.kernel_h + kh) * cfg.kernel_w + kw) * cfg.in_channels;
                            for ic in 0..c_in {
                                acc += input[in_base + ic] * weight[w_base + ic];
                            }
                        }
                    }
                    out[out_base + oc] = acc;
                }
            }
        }
    }

    Ok((out, [n, out_h, out_w, cfg.out_channels]))
}

/// Budget-guarded tiled im2col + GEMM FP32 Conv2D (PRD Section 4.2 & 8).
///
/// Processes `tile_rows` output rows per pass using a bounded workspace reserved via
/// `allocator.reserve_workspace()`. Setting `tile_rows >= out_h` matches full-im2col.
pub fn conv2d_tiled_f32(
    input: &[f32],
    in_dims: [usize; 4],
    weight: &[f32], // [C_out, K_h, K_w, C_in] == [C_out, patch_dim]
    bias: &[f32],
    cfg: Conv2dConfig,
    tile_rows: usize,
    allocator: Option<&BudgetedAllocator>,
) -> ContractResult<(Vec<f32>, [usize; 4], usize)> {
    let [n, in_h, in_w, c_in] = in_dims;
    if c_in != cfg.in_channels {
        return Err(ContractError::InvalidShape {
            expected: format!("C_in={}", cfg.in_channels),
            actual: format!("C_in={c_in}"),
        });
    }
    let (out_h, out_w) = cfg.output_hw(in_h, in_w)?;
    let eff_tile_rows = tile_rows.clamp(1, out_h);
    let patch_dim = cfg.kernel_h * cfg.kernel_w * c_in;
    let ws_elems = eff_tile_rows * out_w * patch_dim;
    let ws_bytes = ws_elems * 4;

    // Reserve workspace BEFORE allocating (PRD Rule 5)
    let _ws_guard = match allocator {
        Some(alloc) => Some(alloc.reserve_workspace(ws_bytes)?),
        None => None,
    };

    let mut col_buf = vec![0.0_f32; ws_elems];
    let mut out = vec![0.0_f32; n * out_h * out_w * cfg.out_channels];

    for b in 0..n {
        let mut row_start = 0;
        while row_start < out_h {
            let row_end = (row_start + eff_tile_rows).min(out_h);
            let rows_in_tile = row_end - row_start;
            let num_positions = rows_in_tile * out_w;

            // Pack im2col tile [num_positions, patch_dim]
            for tr in 0..rows_in_tile {
                let oh = row_start + tr;
                for ow in 0..out_w {
                    let pos = tr * out_w + ow;
                    let col_row = &mut col_buf[pos * patch_dim..(pos + 1) * patch_dim];
                    let mut p = 0;
                    for kh in 0..cfg.kernel_h {
                        let ih = (oh * cfg.stride + kh) as isize - cfg.padding as isize;
                        for kw in 0..cfg.kernel_w {
                            let iw = (ow * cfg.stride + kw) as isize - cfg.padding as isize;
                            if ih >= 0 && ih < in_h as isize && iw >= 0 && iw < in_w as isize {
                                let in_base =
                                    ((b * in_h + ih as usize) * in_w + iw as usize) * c_in;
                                col_row[p..p + c_in]
                                    .copy_from_slice(&input[in_base..in_base + c_in]);
                            } else {
                                col_row[p..p + c_in].fill(0.0);
                            }
                            p += c_in;
                        }
                    }
                }
            }

            // GEMM: [num_positions, patch_dim] x [C_out, patch_dim]^T + bias
            for pos in 0..num_positions {
                let oh = row_start + pos / out_w;
                let ow = pos % out_w;
                let col_row = &col_buf[pos * patch_dim..(pos + 1) * patch_dim];
                let out_base = ((b * out_h + oh) * out_w + ow) * cfg.out_channels;

                for oc in 0..cfg.out_channels {
                    let w_row = &weight[oc * patch_dim..(oc + 1) * patch_dim];
                    let mut acc = bias[oc];
                    for k in 0..patch_dim {
                        acc += col_row[k] * w_row[k];
                    }
                    out[out_base + oc] = acc;
                }
            }

            row_start = row_end;
        }
    }

    Ok((out, [n, out_h, out_w, cfg.out_channels], ws_bytes))
}

/// Exact analytical backward pass for Conv2D returning `(grad_input, grad_weight, grad_bias)`.
pub fn conv2d_backward_f32(
    input: &[f32],
    in_dims: [usize; 4],
    weight: &[f32],
    grad_out: &[f32],
    out_dims: [usize; 4],
    cfg: Conv2dConfig,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let [n, in_h, in_w, c_in] = in_dims;
    let [_n2, out_h, out_w, c_out] = out_dims;

    let mut grad_input = vec![0.0_f32; input.len()];
    let mut grad_weight = vec![0.0_f32; weight.len()];
    let mut grad_bias = vec![0.0_f32; c_out];

    for b in 0..n {
        for oh in 0..out_h {
            for ow in 0..out_w {
                let out_base = ((b * out_h + oh) * out_w + ow) * c_out;
                for oc in 0..c_out {
                    let go = grad_out[out_base + oc];
                    grad_bias[oc] += go;
                    for kh in 0..cfg.kernel_h {
                        let ih = (oh * cfg.stride + kh) as isize - cfg.padding as isize;
                        if ih < 0 || ih >= in_h as isize {
                            continue;
                        }
                        for kw in 0..cfg.kernel_w {
                            let iw = (ow * cfg.stride + kw) as isize - cfg.padding as isize;
                            if iw < 0 || iw >= in_w as isize {
                                continue;
                            }
                            let in_base = ((b * in_h + ih as usize) * in_w + iw as usize) * c_in;
                            let w_base = ((oc * cfg.kernel_h + kh) * cfg.kernel_w + kw) * c_in;
                            for ic in 0..c_in {
                                grad_input[in_base + ic] += go * weight[w_base + ic];
                                grad_weight[w_base + ic] += go * input[in_base + ic];
                            }
                        }
                    }
                }
            }
        }
    }

    (grad_input, grad_weight, grad_bias)
}

/// ReLU forward & backward.
pub fn relu_forward_f32(x: &[f32]) -> Vec<f32> {
    x.iter().map(|&v| if v > 0.0 { v } else { 0.0 }).collect()
}

pub fn relu_backward_f32(pre_act: &[f32], grad_out: &[f32]) -> Vec<f32> {
    pre_act
        .iter()
        .zip(grad_out.iter())
        .map(|(&x, &g)| if x > 0.0 { g } else { 0.0 })
        .collect()
}

/// 2x2 stride-2 MaxPool2D forward (NHWC) returning `(output, out_dims, argmax_flat_indices)`.
pub fn maxpool2d_forward_f32(
    input: &[f32],
    in_dims: [usize; 4],
    pool: usize,
) -> (Vec<f32>, [usize; 4], Vec<usize>) {
    let [n, h, w, c] = in_dims;
    let out_h = h / pool;
    let out_w = w / pool;
    let total = n * out_h * out_w * c;
    let mut out = vec![0.0_f32; total];
    let mut indices = vec![0usize; total];

    for b in 0..n {
        for oh in 0..out_h {
            for ow in 0..out_w {
                for ch in 0..c {
                    let mut best_val = f32::NEG_INFINITY;
                    let mut best_idx = 0usize;
                    for ph in 0..pool {
                        for pw in 0..pool {
                            let ih = oh * pool + ph;
                            let iw = ow * pool + pw;
                            let idx = ((b * h + ih) * w + iw) * c + ch;
                            let v = input[idx];
                            if v > best_val {
                                best_val = v;
                                best_idx = idx;
                            }
                        }
                    }
                    let o_idx = ((b * out_h + oh) * out_w + ow) * c + ch;
                    out[o_idx] = best_val;
                    indices[o_idx] = best_idx;
                }
            }
        }
    }
    (out, [n, out_h, out_w, c], indices)
}

pub fn maxpool2d_backward_f32(in_len: usize, argmax_indices: &[usize], grad_out: &[f32]) -> Vec<f32> {
    let mut grad_in = vec![0.0_f32; in_len];
    for (&idx, &g) in argmax_indices.iter().zip(grad_out.iter()) {
        grad_in[idx] += g;
    }
    grad_in
}

/// Linear layer forward: `Y = X W^T + b` with `X: [N, in_dim]`, `W: [out_dim, in_dim]`, `b: [out_dim]`.
pub fn linear_forward_f32(
    input: &[f32],
    n: usize,
    in_dim: usize,
    weight: &[f32],
    bias: &[f32],
    out_dim: usize,
) -> Vec<f32> {
    let mut out = vec![0.0_f32; n * out_dim];
    for b in 0..n {
        let x_row = &input[b * in_dim..(b + 1) * in_dim];
        let y_row = &mut out[b * out_dim..(b + 1) * out_dim];
        for o in 0..out_dim {
            let w_row = &weight[o * in_dim..(o + 1) * in_dim];
            let mut acc = bias[o];
            for i in 0..in_dim {
                acc += x_row[i] * w_row[i];
            }
            y_row[o] = acc;
        }
    }
    out
}

/// Linear layer backward returning `(grad_input, grad_weight, grad_bias)`.
pub fn linear_backward_f32(
    input: &[f32],
    n: usize,
    in_dim: usize,
    weight: &[f32],
    grad_out: &[f32],
    out_dim: usize,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let mut grad_in = vec![0.0_f32; n * in_dim];
    let mut grad_w = vec![0.0_f32; out_dim * in_dim];
    let mut grad_b = vec![0.0_f32; out_dim];

    for b in 0..n {
        let x_row = &input[b * in_dim..(b + 1) * in_dim];
        let go_row = &grad_out[b * out_dim..(b + 1) * out_dim];
        let gi_row = &mut grad_in[b * in_dim..(b + 1) * in_dim];
        for o in 0..out_dim {
            let g = go_row[o];
            grad_b[o] += g;
            let w_row = &weight[o * in_dim..(o + 1) * in_dim];
            let gw_row = &mut grad_w[o * in_dim..(o + 1) * in_dim];
            for i in 0..in_dim {
                gi_row[i] += g * w_row[i];
                gw_row[i] += g * x_row[i];
            }
        }
    }

    (grad_in, grad_w, grad_b)
}

/// Fused numerically-stable log-softmax + cross-entropy loss (PRD Section 3.1).
/// Returns `(mean_loss, grad_logits)`.
pub fn fused_cross_entropy_f32(
    logits: &[f32],
    targets: &[usize],
    num_classes: usize,
) -> ContractResult<(f32, Vec<f32>)> {
    let n = targets.len();
    if n == 0 || logits.len() != n * num_classes {
        return Err(ContractError::InvalidShape {
            expected: format!("logits len {}*{}", n, num_classes),
            actual: logits.len().to_string(),
        });
    }
    let mut loss_sum = 0.0_f64;
    let mut grad = vec![0.0_f32; logits.len()];
    let inv_n = 1.0_f32 / (n as f32);

    for b in 0..n {
        let row = &logits[b * num_classes..(b + 1) * num_classes];
        let target = targets[b];
        if target >= num_classes {
            return Err(ContractError::InvalidShape {
                expected: format!("target < {num_classes}"),
                actual: target.to_string(),
            });
        }
        let max_logit = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum_exp = 0.0_f64;
        for &v in row {
            sum_exp += ((v - max_logit) as f64).exp();
        }
        let log_sum_exp = max_logit as f64 + sum_exp.ln();
        loss_sum += log_sum_exp - row[target] as f64;

        let g_row = &mut grad[b * num_classes..(b + 1) * num_classes];
        for c in 0..num_classes {
            let prob = ((row[c] as f64 - log_sum_exp).exp()) as f32;
            let indicator = if c == target { 1.0 } else { 0.0 };
            g_row[c] = (prob - indicator) * inv_n;
        }
    }

    let mean_loss = (loss_sum / n as f64) as f32;
    if !mean_loss.is_finite() {
        return Err(ContractError::NonFiniteDetected {
            op: "fused_cross_entropy_f32".into(),
        });
    }
    Ok((mean_loss, grad))
}
