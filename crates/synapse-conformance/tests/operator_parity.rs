use std::env;

use synapse_contracts::{ContractError, MemoryBudget, MemoryDomain, Shape, StorageAllocator};
use synapse_core::Rng;
use synapse_cpu::{
    conv2d_backward_f32, conv2d_reference_f32, conv2d_reference_f64, conv2d_tiled_f32,
    fused_cross_entropy_f32, linear_backward_f32, linear_forward_f32, BudgetedAllocator,
    Conv2dConfig,
};
use synapse_physics::cnn::{run_tiled_cnn_sweep, CnnAdamState, CnnCheckpoint, CnnF1};
use synapse_tensor::{unique_storage_bytes, Tensor};

#[test]
fn gate00_tensor_shape_overflow_view_and_alias_dedup() {
    assert!(matches!(
        Shape::new(vec![usize::MAX, 4]),
        Err(ContractError::SizeOverflow { .. })
    ));

    let mut t = Tensor::from_f64(vec![2, 4], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]).unwrap();
    let v = t.view(vec![4, 2]).unwrap();
    let tr = v.transpose(0, 1).unwrap();

    assert_eq!(t.storage_id(), v.storage_id());
    assert_eq!(t.storage_id(), tr.storage_id());
    assert_eq!(
        unique_storage_bytes(&[&t, &v, &tr]),
        t.storage_capacity_bytes()
    );
    assert_eq!(tr.get_f64(&[1, 2]).unwrap(), 6.0);

    // Explicit FP64 -> FP32 conversion parity
    let t32 = t.to_f32().unwrap();
    assert_eq!(t32.as_slice_f32().unwrap().len(), 8);
    assert!(t.try_as_mut_slice_f32().is_err());
}

#[test]
fn gate01_conv2d_fp64_reference_vs_fp32_tiled_parity_and_backward_gradcheck() {
    let mut rng = Rng::from_seed(1337);
    let in_dims = [2, 6, 7, 3]; // odd spatial width, multi-batch, padding=1, stride=1
    let cfg = Conv2dConfig {
        in_channels: 3,
        out_channels: 4,
        kernel_h: 3,
        kernel_w: 3,
        stride: 1,
        padding: 1,
    };
    let input_f64: Vec<f64> = (0..2 * 6 * 7 * 3)
        .map(|_| rng.uniform_range(-1.0, 1.0))
        .collect();
    let weight_f64: Vec<f64> = (0..4 * 3 * 3 * 3)
        .map(|_| rng.uniform_range(-0.5, 0.5))
        .collect();
    let bias_f64: Vec<f64> = (0..4).map(|_| rng.uniform_range(-0.2, 0.2)).collect();

    let input_f32: Vec<f32> = input_f64.iter().map(|&v| v as f32).collect();
    let weight_f32: Vec<f32> = weight_f64.iter().map(|&v| v as f32).collect();
    let bias_f32: Vec<f32> = bias_f64.iter().map(|&v| v as f32).collect();

    let (ref64, dims64) =
        conv2d_reference_f64(&input_f64, in_dims, &weight_f64, &bias_f64, cfg).unwrap();
    let (ref32, dims32) =
        conv2d_reference_f32(&input_f32, in_dims, &weight_f32, &bias_f32, cfg).unwrap();
    assert_eq!(dims64, dims32);

    // Every tile size (1, 2, 4, full) must match FP32 reference and stay within FP32 tol of FP64 oracle
    for tile_rows in [1usize, 2, 4, 6] {
        let (tiled, t_dims, _) =
            conv2d_tiled_f32(&input_f32, in_dims, &weight_f32, &bias_f32, cfg, tile_rows, None)
                .unwrap();
        assert_eq!(t_dims, dims32);
        for (&a, (&b, &c)) in tiled.iter().zip(ref32.iter().zip(ref64.iter())) {
            assert!((a - b).abs() < 1e-5, "tiled vs ref32 mismatch: {a} vs {b}");
            assert!(
                (a as f64 - c).abs() < 1e-4,
                "tiled vs ref64 mismatch: {a} vs {c}"
            );
        }
    }

    // Finite-difference gradient check for Conv2D input, weight, and bias gradients
    let grad_out: Vec<f32> = (0..ref32.len())
        .map(|_| rng.uniform_range(-0.5, 0.5) as f32)
        .collect();
    let (gi, gw, gb) =
        conv2d_backward_f32(&input_f32, in_dims, &weight_f32, &grad_out, dims32, cfg);

    let loss_fn = |inp: &[f64], w: &[f64], b: &[f64]| -> f64 {
        let (y, _) = conv2d_reference_f64(inp, in_dims, w, b, cfg).unwrap();
        y.iter()
            .zip(grad_out.iter())
            .map(|(&yv, &gv)| yv * gv as f64)
            .sum()
    };

    let h = 1e-5;
    for idx in [0usize, 13, 47, input_f64.len() - 1] {
        let mut p = input_f64.clone();
        p[idx] += h;
        let lp = loss_fn(&p, &weight_f64, &bias_f64);
        p[idx] -= 2.0 * h;
        let lm = loss_fn(&p, &weight_f64, &bias_f64);
        let num = (lp - lm) / (2.0 * h);
        assert!(
            (gi[idx] as f64 - num).abs() < 1e-4,
            "Conv2D grad_input[{idx}] mismatch: ad={}, num={num}",
            gi[idx]
        );
    }
    for idx in [0usize, 17, 53, weight_f64.len() - 1] {
        let mut w = weight_f64.clone();
        w[idx] += h;
        let lp = loss_fn(&input_f64, &w, &bias_f64);
        w[idx] -= 2.0 * h;
        let lm = loss_fn(&input_f64, &w, &bias_f64);
        let num = (lp - lm) / (2.0 * h);
        assert!(
            (gw[idx] as f64 - num).abs() < 1e-4,
            "Conv2D grad_weight[{idx}] mismatch: ad={}, num={num}",
            gw[idx]
        );
    }
    for idx in 0..bias_f64.len() {
        let mut b = bias_f64.clone();
        b[idx] += h;
        let lp = loss_fn(&input_f64, &weight_f64, &b);
        b[idx] -= 2.0 * h;
        let lm = loss_fn(&input_f64, &weight_f64, &b);
        let num = (lp - lm) / (2.0 * h);
        assert!(
            (gb[idx] as f64 - num).abs() < 1e-4,
            "Conv2D grad_bias[{idx}] mismatch: ad={}, num={num}",
            gb[idx]
        );
    }
}

#[test]
fn gate01_linear_and_fused_cross_entropy_gradcheck() {
    let x = vec![0.3_f32, -0.7, 1.2, -0.4, 0.8, 0.5]; // [2, 3]
    let w = vec![0.2_f32, -0.5, 0.4, -0.1, 0.6, -0.3, 0.7, 0.1, -0.2]; // [3, 3]
    let b = vec![0.1_f32, -0.2, 0.05];
    let targets = vec![2usize, 0];

    let logits = linear_forward_f32(&x, 2, 3, &w, &b, 3);
    let (_loss, d_logits) = fused_cross_entropy_f32(&logits, &targets, 3).unwrap();
    let (_dx, dw, db) = linear_backward_f32(&x, 2, 3, &w, &d_logits, 3);

    let h = 1e-3_f32;
    for i in 0..w.len() {
        let mut wp = w.clone();
        wp[i] += h;
        let lp = fused_cross_entropy_f32(&linear_forward_f32(&x, 2, 3, &wp, &b, 3), &targets, 3)
            .unwrap()
            .0;
        wp[i] -= 2.0 * h;
        let lm = fused_cross_entropy_f32(&linear_forward_f32(&x, 2, 3, &wp, &b, 3), &targets, 3)
            .unwrap()
            .0;
        let num = (lp - lm) / (2.0 * h);
        assert!((dw[i] - num).abs() < 5e-4, "Linear+CE dw[{i}]: ad={}, num={num}", dw[i]);
    }
    for i in 0..b.len() {
        let mut bp = b.clone();
        bp[i] += h;
        let lp = fused_cross_entropy_f32(&linear_forward_f32(&x, 2, 3, &w, &bp, 3), &targets, 3)
            .unwrap()
            .0;
        bp[i] -= 2.0 * h;
        let lm = fused_cross_entropy_f32(&linear_forward_f32(&x, 2, 3, &w, &bp, 3), &targets, 3)
            .unwrap()
            .0;
        let num = (lp - lm) / (2.0 * h);
        assert!((db[i] - num).abs() < 5e-4, "Linear+CE db[{i}]: ad={}, num={num}", db[i]);
    }
}

#[test]
fn gate01_cnnf1_param_count_microbatch_parity_and_resume_equivalence() {
    let model = CnnF1::new(41);
    // Exact parameter count derived in PRD Section 3.1
    assert_eq!(model.num_params(), 52_138);

    // Uneven batch size 7 split into microbatch 3 (chunks: 3, 3, 1) must match full batch 7
    let mut rng = Rng::from_seed(99);
    let images: Vec<f32> = (0..7 * 28 * 28)
        .map(|_| rng.uniform_range(0.0, 1.0) as f32)
        .collect();
    let labels = vec![0, 3, 7, 1, 9, 4, 2];

    let (loss_full, grads_full) = model.forward_backward_batch(&images, &labels, 4, None).unwrap();
    let (loss_mb, grads_mb) = model
        .forward_backward_microbatch(&images, &labels, 3, 4, None)
        .unwrap();

    assert!(
        (loss_full - loss_mb).abs() < 1e-5,
        "Microbatch loss mismatch: full={loss_full}, mb={loss_mb}"
    );
    let gf = grads_full.to_flat();
    let gm = grads_mb.to_flat();
    let max_diff = gf
        .iter()
        .zip(gm.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_diff < 2e-5,
        "Microbatch gradient accumulation mismatch: max_diff={max_diff:.3e}"
    );

    // Resume-equivalence check: uninterrupted 4 steps vs 2 steps -> save -> load -> 2 steps
    let mut m_full = model.clone();
    let mut opt_full = CnnAdamState::new(1e-3);
    for _ in 0..4 {
        let (_, g) = m_full
            .forward_backward_microbatch(&images, &labels, 3, 4, None)
            .unwrap();
        opt_full.step(&mut m_full, &g);
    }

    let mut m_res = model.clone();
    let mut opt_res = CnnAdamState::new(1e-3);
    for _ in 0..2 {
        let (_, g) = m_res
            .forward_backward_microbatch(&images, &labels, 3, 4, None)
            .unwrap();
        opt_res.step(&mut m_res, &g);
    }

    let ckpt_path = env::temp_dir().join("synapse_conformance_cnnf1.ckpt.json");
    CnnCheckpoint::save_atomic(2, &m_res, &opt_res, &ckpt_path).unwrap();
    let loaded = CnnCheckpoint::load_verified(&ckpt_path).unwrap();
    let _ = std::fs::remove_file(&ckpt_path);

    let mut m_cont = loaded.model;
    let mut opt_cont = loaded.optimizer;
    for _ in 0..2 {
        let (_, g) = m_cont
            .forward_backward_microbatch(&images, &labels, 3, 4, None)
            .unwrap();
        opt_cont.step(&mut m_cont, &g);
    }

    assert_eq!(
        m_full.to_flat(),
        m_cont.to_flat(),
        "Checkpoint resume did not produce bit-identical weights on deterministic CPU!"
    );
}

#[test]
fn gate01_tiled_cnn_workspace_reduction_and_budget_enforcement() {
    let rows = run_tiled_cnn_sweep(42).unwrap();
    let full = rows.iter().find(|r| r.label == "full_im2col").unwrap();
    let tile4 = rows.iter().find(|r| r.label == "tiled_4_rows").unwrap();

    // Workspace must drop by ~39x while preserving numerical parity
    let ws_ratio = full.workspace_mib / tile4.workspace_mib;
    assert!(
        ws_ratio > 35.0,
        "Expected >35x workspace drop for tile_4, got {ws_ratio:.2}x"
    );
    assert!(
        tile4.max_abs_error < 1e-4,
        "Tiled CNN output parity failed: {}",
        tile4.max_abs_error
    );

    // Budget enforcement: 2 MiB workspace cap must reject full_im2col (~26.7 MiB) BEFORE allocation
    // while permitting tile_4 (~0.68 MiB)
    let strict_alloc = BudgetedAllocator::new(MemoryBudget::host_mib(32).with_workspace_mib(2));
    let cfg = Conv2dConfig {
        in_channels: 16,
        out_channels: 32,
        kernel_h: 3,
        kernel_w: 3,
        stride: 1,
        padding: 0,
    };
    let input = vec![0.1_f32; 160 * 160 * 16];
    let w = vec![0.05_f32; 32 * 3 * 3 * 16];
    let b = vec![0.0_f32; 32];

    let full_res = conv2d_tiled_f32(&input, [1, 160, 160, 16], &w, &b, cfg, 158, Some(&strict_alloc));
    assert!(matches!(full_res, Err(ContractError::BudgetInfeasible { .. })));

    let tile4_res = conv2d_tiled_f32(&input, [1, 160, 160, 16], &w, &b, cfg, 4, Some(&strict_alloc));
    assert!(tile4_res.is_ok());
    assert_eq!(strict_alloc.report(MemoryDomain::HostRam).budget_violations, 1);
}
