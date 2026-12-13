use serde::{Deserialize, Serialize};
use std::fs;
use std::path::Path;
use std::time::Instant;

use synapse_contracts::{
    ContractError, ContractResult, MemoryBudget, MemoryDomain, StorageAllocator,
    CHECKPOINT_SCHEMA_VERSION,
};
use synapse_core::Rng;
use synapse_cpu::{
    conv2d_backward_f32, conv2d_reference_f32, conv2d_tiled_f32, fused_cross_entropy_f32,
    linear_backward_f32, linear_forward_f32, maxpool2d_backward_f32, maxpool2d_forward_f32,
    relu_backward_f32, relu_forward_f32, BudgetedAllocator, Conv2dConfig,
};

/// Exact PRD Section 3.1 `CNN-F1` classifier architecture (**52,138 trainable FP32 parameters**):
///
/// - Conv2D 1→8 (3×3, pad=1, stride=1) + bias  [80 params]
/// - ReLU + MaxPool 2×2 (28×28 → 14×14)
/// - Conv2D 8→16 (3×3, pad=1, stride=1) + bias [1,168 params]
/// - ReLU + MaxPool 2×2 (14×14 → 7×7)
/// - Flatten 784
/// - Linear 784→64 + bias                      [50,240 params]
/// - ReLU
/// - Linear 64→10 + bias                       [650 params]
/// - Fused stable cross-entropy on logits
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CnnF1 {
    pub conv1_w: Vec<f32>, // [8, 3, 3, 1]
    pub conv1_b: Vec<f32>, // [8]
    pub conv2_w: Vec<f32>, // [16, 3, 3, 8]
    pub conv2_b: Vec<f32>, // [16]
    pub fc1_w: Vec<f32>,   // [64, 784]
    pub fc1_b: Vec<f32>,   // [64]
    pub fc2_w: Vec<f32>,   // [10, 64]
    pub fc2_b: Vec<f32>,   // [10]
}

/// Complete trainable gradients for [`CnnF1`].
#[derive(Debug, Clone)]
pub struct CnnF1Grads {
    pub conv1_w: Vec<f32>,
    pub conv1_b: Vec<f32>,
    pub conv2_w: Vec<f32>,
    pub conv2_b: Vec<f32>,
    pub fc1_w: Vec<f32>,
    pub fc1_b: Vec<f32>,
    pub fc2_w: Vec<f32>,
    pub fc2_b: Vec<f32>,
}

impl CnnF1Grads {
    pub fn zeros() -> Self {
        Self {
            conv1_w: vec![0.0; 8 * 3 * 3],
            conv1_b: vec![0.0; 8],
            conv2_w: vec![0.0; 16 * 3 * 3 * 8],
            conv2_b: vec![0.0; 16],
            fc1_w: vec![0.0; 64 * 784],
            fc1_b: vec![0.0; 64],
            fc2_w: vec![0.0; 10 * 64],
            fc2_b: vec![0.0; 10],
        }
    }

    pub fn add_scaled(&mut self, other: &Self, scale: f32) {
        let axpy = |dst: &mut [f32], src: &[f32]| {
            for (d, &s) in dst.iter_mut().zip(src.iter()) {
                *d += scale * s;
            }
        };
        axpy(&mut self.conv1_w, &other.conv1_w);
        axpy(&mut self.conv1_b, &other.conv1_b);
        axpy(&mut self.conv2_w, &other.conv2_w);
        axpy(&mut self.conv2_b, &other.conv2_b);
        axpy(&mut self.fc1_w, &other.fc1_w);
        axpy(&mut self.fc1_b, &other.fc1_b);
        axpy(&mut self.fc2_w, &other.fc2_w);
        axpy(&mut self.fc2_b, &other.fc2_b);
    }

    pub fn to_flat(&self) -> Vec<f32> {
        let mut out = Vec::with_capacity(CnnF1::EXPECTED_NUM_PARAMS);
        out.extend_from_slice(&self.conv1_w);
        out.extend_from_slice(&self.conv1_b);
        out.extend_from_slice(&self.conv2_w);
        out.extend_from_slice(&self.conv2_b);
        out.extend_from_slice(&self.fc1_w);
        out.extend_from_slice(&self.fc1_b);
        out.extend_from_slice(&self.fc2_w);
        out.extend_from_slice(&self.fc2_b);
        out
    }
}

/// Adam optimizer state persisted inside versioned checkpoints for exact resume equivalence.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CnnAdamState {
    pub lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub t: u64,
    pub m: Vec<f32>,
    pub v: Vec<f32>,
}

impl CnnAdamState {
    pub fn new(lr: f32) -> Self {
        Self {
            lr,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            t: 0,
            m: vec![0.0; CnnF1::EXPECTED_NUM_PARAMS],
            v: vec![0.0; CnnF1::EXPECTED_NUM_PARAMS],
        }
    }

    pub fn step(&mut self, model: &mut CnnF1, grads: &CnnF1Grads) {
        let mut params = model.to_flat();
        let g = grads.to_flat();
        self.t += 1;
        let bc1 = 1.0 - self.beta1.powi(self.t as i32);
        let bc2 = 1.0 - self.beta2.powi(self.t as i32);

        for i in 0..params.len() {
            self.m[i] = self.beta1 * self.m[i] + (1.0 - self.beta1) * g[i];
            self.v[i] = self.beta2 * self.v[i] + (1.0 - self.beta2) * g[i] * g[i];
            let m_hat = self.m[i] / bc1;
            let v_hat = self.v[i] / bc2;
            params[i] -= self.lr * m_hat / (v_hat.sqrt() + self.eps);
        }
        model.load_flat(&params);
    }
}

/// Versioned, checksum-verified checkpoint format (PRD Section 7.9 & 8.4).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CnnCheckpoint {
    pub schema_version: u32,
    pub step: usize,
    pub checksum_fnv1a: u64,
    pub model: CnnF1,
    pub optimizer: CnnAdamState,
}

impl CnnCheckpoint {
    fn compute_checksum(step: usize, model: &CnnF1, optimizer: &CnnAdamState) -> u64 {
        let mut h: u64 = 0xcbf29ce484222325;
        let mix = |h: &mut u64, bytes: &[u8]| {
            for &b in bytes {
                *h ^= b as u64;
                *h = h.wrapping_mul(0x100000001b3);
            }
        };
        mix(&mut h, &step.to_le_bytes());
        mix(&mut h, &optimizer.t.to_le_bytes());
        for &p in &model.to_flat() {
            mix(&mut h, &p.to_bits().to_le_bytes());
        }
        for &m in &optimizer.m {
            mix(&mut h, &m.to_bits().to_le_bytes());
        }
        h
    }

    /// Atomic save via temporary file + rename (PRD Section 8.4).
    pub fn save_atomic<P: AsRef<Path>>(
        step: usize,
        model: &CnnF1,
        optimizer: &CnnAdamState,
        path: P,
    ) -> ContractResult<()> {
        let ckpt = Self {
            schema_version: CHECKPOINT_SCHEMA_VERSION,
            step,
            checksum_fnv1a: Self::compute_checksum(step, model, optimizer),
            model: model.clone(),
            optimizer: optimizer.clone(),
        };
        let json =
            serde_json::to_string_pretty(&ckpt).map_err(|e| ContractError::Io(e.to_string()))?;
        let dest = path.as_ref();
        let tmp = dest.with_extension("ckpt.tmp");
        fs::write(&tmp, &json).map_err(|e| ContractError::Io(e.to_string()))?;
        fs::rename(&tmp, dest)
            .or_else(|_| {
                let _ = fs::remove_file(dest);
                fs::rename(&tmp, dest)
            })
            .map_err(|e| ContractError::Io(e.to_string()))?;
        Ok(())
    }

    /// Load and validate schema version + checksum integrity.
    pub fn load_verified<P: AsRef<Path>>(path: P) -> ContractResult<Self> {
        let content = fs::read_to_string(path).map_err(|e| ContractError::Io(e.to_string()))?;
        let ckpt: Self = serde_json::from_str(&content).map_err(|e| {
            ContractError::CheckpointIncompatible {
                expected_schema: CHECKPOINT_SCHEMA_VERSION,
                actual_schema: 0,
                reason: format!("Corrupt or invalid JSON checkpoint: {e}"),
            }
        })?;
        if ckpt.schema_version != CHECKPOINT_SCHEMA_VERSION {
            return Err(ContractError::CheckpointIncompatible {
                expected_schema: CHECKPOINT_SCHEMA_VERSION,
                actual_schema: ckpt.schema_version,
                reason: "Schema version mismatch".into(),
            });
        }
        let expected_hash = Self::compute_checksum(ckpt.step, &ckpt.model, &ckpt.optimizer);
        if ckpt.checksum_fnv1a != expected_hash {
            return Err(ContractError::CheckpointIncompatible {
                expected_schema: CHECKPOINT_SCHEMA_VERSION,
                actual_schema: ckpt.schema_version,
                reason: format!(
                    "Integrity checksum mismatch: file={:#x}, computed={:#x}",
                    ckpt.checksum_fnv1a, expected_hash
                ),
            });
        }
        Ok(ckpt)
    }
}

impl CnnF1 {
    pub const EXPECTED_NUM_PARAMS: usize = 52_138;

    const CONV1_CFG: Conv2dConfig = Conv2dConfig {
        in_channels: 1,
        out_channels: 8,
        kernel_h: 3,
        kernel_w: 3,
        stride: 1,
        padding: 1,
    };

    const CONV2_CFG: Conv2dConfig = Conv2dConfig {
        in_channels: 8,
        out_channels: 16,
        kernel_h: 3,
        kernel_w: 3,
        stride: 1,
        padding: 1,
    };

    pub fn new(seed: u64) -> Self {
        let mut rng = Rng::from_seed(seed);
        let mut init = |len: usize, fan_in: usize| -> Vec<f32> {
            let std = (2.0 / fan_in as f64).sqrt();
            (0..len).map(|_| rng.normal_dist(0.0, std) as f32).collect()
        };

        Self {
            conv1_w: init(8 * 3 * 3, 9),
            conv1_b: vec![0.0; 8],
            conv2_w: init(16 * 3 * 3 * 8, 72),
            conv2_b: vec![0.0; 16],
            fc1_w: init(64 * 784, 784),
            fc1_b: vec![0.0; 64],
            fc2_w: init(10 * 64, 64),
            fc2_b: vec![0.0; 10],
        }
    }

    pub fn num_params(&self) -> usize {
        self.conv1_w.len()
            + self.conv1_b.len()
            + self.conv2_w.len()
            + self.conv2_b.len()
            + self.fc1_w.len()
            + self.fc1_b.len()
            + self.fc2_w.len()
            + self.fc2_b.len()
    }

    pub fn to_flat(&self) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.num_params());
        out.extend_from_slice(&self.conv1_w);
        out.extend_from_slice(&self.conv1_b);
        out.extend_from_slice(&self.conv2_w);
        out.extend_from_slice(&self.conv2_b);
        out.extend_from_slice(&self.fc1_w);
        out.extend_from_slice(&self.fc1_b);
        out.extend_from_slice(&self.fc2_w);
        out.extend_from_slice(&self.fc2_b);
        out
    }

    pub fn load_flat(&mut self, flat: &[f32]) {
        assert_eq!(flat.len(), self.num_params());
        let mut o = 0;
        let mut take = |dst: &mut [f32]| {
            dst.copy_from_slice(&flat[o..o + dst.len()]);
            o += dst.len();
        };
        take(&mut self.conv1_w);
        take(&mut self.conv1_b);
        take(&mut self.conv2_w);
        take(&mut self.conv2_b);
        take(&mut self.fc1_w);
        take(&mut self.fc1_b);
        take(&mut self.fc2_w);
        take(&mut self.fc2_b);
    }

    /// Inference-only forward pass (`[N, 28, 28, 1]` -> logits `[N, 10]`) using tiled workspace guard.
    pub fn forward_logits(
        &self,
        images: &[f32],
        batch: usize,
        tile_rows: usize,
        allocator: Option<&BudgetedAllocator>,
    ) -> ContractResult<Vec<f32>> {
        let (c1, c1_dims, _) = conv2d_tiled_f32(
            images,
            [batch, 28, 28, 1],
            &self.conv1_w,
            &self.conv1_b,
            Self::CONV1_CFG,
            tile_rows,
            allocator,
        )?;
        let r1 = relu_forward_f32(&c1);
        let (p1, p1_dims, _) = maxpool2d_forward_f32(&r1, c1_dims, 2);

        let (c2, c2_dims, _) = conv2d_tiled_f32(
            &p1,
            p1_dims,
            &self.conv2_w,
            &self.conv2_b,
            Self::CONV2_CFG,
            tile_rows,
            allocator,
        )?;
        let r2 = relu_forward_f32(&c2);
        let (p2, _p2_dims, _) = maxpool2d_forward_f32(&r2, c2_dims, 2);

        let f1 = linear_forward_f32(&p2, batch, 784, &self.fc1_w, &self.fc1_b, 64);
        let r3 = relu_forward_f32(&f1);
        Ok(linear_forward_f32(&r3, batch, 64, &self.fc2_w, &self.fc2_b, 10))
    }

    /// Compute exact `(loss, gradients)` for a single batch `[N, 28, 28, 1]`.
    pub fn forward_backward_batch(
        &self,
        images: &[f32],
        labels: &[usize],
        tile_rows: usize,
        allocator: Option<&BudgetedAllocator>,
    ) -> ContractResult<(f32, CnnF1Grads)> {
        let batch = labels.len();
        let (c1, c1_dims, _) = conv2d_tiled_f32(
            images,
            [batch, 28, 28, 1],
            &self.conv1_w,
            &self.conv1_b,
            Self::CONV1_CFG,
            tile_rows,
            allocator,
        )?;
        let r1 = relu_forward_f32(&c1);
        let (p1, p1_dims, p1_idx) = maxpool2d_forward_f32(&r1, c1_dims, 2);

        let (c2, c2_dims, _) = conv2d_tiled_f32(
            &p1,
            p1_dims,
            &self.conv2_w,
            &self.conv2_b,
            Self::CONV2_CFG,
            tile_rows,
            allocator,
        )?;
        let r2 = relu_forward_f32(&c2);
        let (p2, _p2_dims, p2_idx) = maxpool2d_forward_f32(&r2, c2_dims, 2);

        let f1 = linear_forward_f32(&p2, batch, 784, &self.fc1_w, &self.fc1_b, 64);
        let r3 = relu_forward_f32(&f1);
        let logits = linear_forward_f32(&r3, batch, 64, &self.fc2_w, &self.fc2_b, 10);

        let (loss, d_logits) = fused_cross_entropy_f32(&logits, labels, 10)?;

        // Reverse pass
        let (d_r3, g_fc2_w, g_fc2_b) =
            linear_backward_f32(&r3, batch, 64, &self.fc2_w, &d_logits, 10);
        let d_f1 = relu_backward_f32(&f1, &d_r3);
        let (d_p2, g_fc1_w, g_fc1_b) =
            linear_backward_f32(&p2, batch, 784, &self.fc1_w, &d_f1, 64);

        let d_r2 = maxpool2d_backward_f32(r2.len(), &p2_idx, &d_p2);
        let d_c2 = relu_backward_f32(&c2, &d_r2);
        let (d_p1, g_conv2_w, g_conv2_b) =
            conv2d_backward_f32(&p1, p1_dims, &self.conv2_w, &d_c2, c2_dims, Self::CONV2_CFG);

        let d_r1 = maxpool2d_backward_f32(r1.len(), &p1_idx, &d_p1);
        let d_c1 = relu_backward_f32(&c1, &d_r1);
        let (_d_in, g_conv1_w, g_conv1_b) = conv2d_backward_f32(
            images,
            [batch, 28, 28, 1],
            &self.conv1_w,
            &d_c1,
            c1_dims,
            Self::CONV1_CFG,
        );

        Ok((
            loss,
            CnnF1Grads {
                conv1_w: g_conv1_w,
                conv1_b: g_conv1_b,
                conv2_w: g_conv2_w,
                conv2_b: g_conv2_b,
                fc1_w: g_fc1_w,
                fc1_b: g_fc1_b,
                fc2_w: g_fc2_w,
                fc2_b: g_fc2_b,
            },
        ))
    }

    /// Exact microbatch gradient accumulation (PRD Section 2.4 & 3.1):
    /// Splits `effective_batch` into chunks of size `microbatch` (handling smaller tail chunks
    /// with exact weight `n_j / N`) to match full-batch gradients identically.
    pub fn forward_backward_microbatch(
        &self,
        images: &[f32],
        labels: &[usize],
        microbatch: usize,
        tile_rows: usize,
        allocator: Option<&BudgetedAllocator>,
    ) -> ContractResult<(f32, CnnF1Grads)> {
        let total_n = labels.len();
        let mb = microbatch.clamp(1, total_n);
        let img_stride = 28 * 28;
        let mut total_loss = 0.0_f32;
        let mut accum = CnnF1Grads::zeros();

        let mut offset = 0;
        while offset < total_n {
            let end = (offset + mb).min(total_n);
            let sub_n = end - offset;
            let weight = sub_n as f32 / total_n as f32;
            let sub_imgs = &images[offset * img_stride..end * img_stride];
            let sub_labels = &labels[offset..end];

            let (sub_loss, sub_grads) =
                self.forward_backward_batch(sub_imgs, sub_labels, tile_rows, allocator)?;
            total_loss += weight * sub_loss;
            accum.add_scaled(&sub_grads, weight);
            offset = end;
        }
        Ok((total_loss, accum))
    }

    /// Evaluate top-1 accuracy on `[N, 28, 28, 1]`.
    pub fn accuracy(&self, images: &[f32], labels: &[usize], tile_rows: usize) -> ContractResult<f64> {
        let logits = self.forward_logits(images, labels.len(), tile_rows, None)?;
        let mut correct = 0usize;
        for (i, &target) in labels.iter().enumerate() {
            let row = &logits[i * 10..(i + 1) * 10];
            let pred = row
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(idx, _)| idx)
                .unwrap_or(0);
            if pred == target {
                correct += 1;
            }
        }
        Ok(correct as f64 / labels.len().max(1) as f64)
    }
}

/// Single candidate row from the Rust native reproduction of the PRD Section 8 2-layer CNN sweep.
#[derive(Debug, Clone)]
pub struct TiledCnnSweepRow {
    pub label: String,
    pub tile_rows: usize,
    pub workspace_mib: f64,
    pub tensor_payload_mib: f64,
    pub elapsed_ms: f64,
    pub max_abs_error: f32,
}

/// Reproduce the PRD Section 8 & 9.1 2-layer FP32 CNN experiment natively in Rust:
/// Input `[1, 160, 160, 16]` -> Conv3×3 valid 16→32 + ReLU -> Conv3×3 valid 32→16 + ReLU.
///
/// Compares `full_im2col` against `tiled_1`, `tiled_4`, `tiled_16`, `tiled_64` rows with
/// budget-enforced workspace accounting and exact numerical parity verification.
pub fn run_tiled_cnn_sweep(seed: u64) -> ContractResult<Vec<TiledCnnSweepRow>> {
    let mut rng = Rng::from_seed(seed);
    let in_dims = [1, 160, 160, 16];
    let c1_cfg = Conv2dConfig {
        in_channels: 16,
        out_channels: 32,
        kernel_h: 3,
        kernel_w: 3,
        stride: 1,
        padding: 0,
    };
    let c2_cfg = Conv2dConfig {
        in_channels: 32,
        out_channels: 16,
        kernel_h: 3,
        kernel_w: 3,
        stride: 1,
        padding: 0,
    };

    let input: Vec<f32> = (0..160 * 160 * 16)
        .map(|_| rng.uniform_range(-0.5, 0.5) as f32)
        .collect();
    let w1: Vec<f32> = (0..32 * 3 * 3 * 16)
        .map(|_| rng.uniform_range(-0.2, 0.2) as f32)
        .collect();
    let b1 = vec![0.01_f32; 32];
    let w2: Vec<f32> = (0..16 * 3 * 3 * 32)
        .map(|_| rng.uniform_range(-0.2, 0.2) as f32)
        .collect();
    let b2 = vec![-0.01_f32; 16];

    // Reference output (direct loop, zero im2col workspace)
    let (ref1, ref1_dims) = conv2d_reference_f32(&input, in_dims, &w1, &b1, c1_cfg)?;
    let ref1_relu = relu_forward_f32(&ref1);
    let (ref2, _ref2_dims) = conv2d_reference_f32(&ref1_relu, ref1_dims, &w2, &b2, c2_cfg)?;
    let ref_out = relu_forward_f32(&ref2);

    let candidates = [
        ("full_im2col", 158usize),
        ("tiled_64_rows", 64),
        ("tiled_16_rows", 16),
        ("tiled_4_rows", 4),
        ("tiled_1_rows", 1),
    ];

    let persistent_bytes = (input.len() + w1.len() + b1.len() + w2.len() + b2.len()) * 4;
    let mut rows = Vec::with_capacity(candidates.len());

    for (label, tile_rows) in candidates {
        let alloc = BudgetedAllocator::new(MemoryBudget::host_mib(128));
        alloc.reserve(MemoryDomain::HostRam, persistent_bytes)?;

        let t0 = Instant::now();
        let (y1, y1_dims, ws1) =
            conv2d_tiled_f32(&input, in_dims, &w1, &b1, c1_cfg, tile_rows, Some(&alloc))?;
        alloc.reserve(MemoryDomain::HostRam, y1.len() * 4)?;
        let y1_relu = relu_forward_f32(&y1);

        let (y2, _y2_dims, ws2) =
            conv2d_tiled_f32(&y1_relu, y1_dims, &w2, &b2, c2_cfg, tile_rows, Some(&alloc))?;
        alloc.reserve(MemoryDomain::HostRam, y2.len() * 4)?;
        let out = relu_forward_f32(&y2);
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let max_err = out
            .iter()
            .zip(ref_out.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);

        let report = alloc.report(MemoryDomain::HostRam);
        let peak_ws = ws1.max(ws2);

        rows.push(TiledCnnSweepRow {
            label: label.into(),
            tile_rows,
            workspace_mib: peak_ws as f64 / (1024.0 * 1024.0),
            tensor_payload_mib: report.peak_live_bytes as f64 / (1024.0 * 1024.0),
            elapsed_ms,
            max_abs_error: max_err,
        });
    }

    Ok(rows)
}
