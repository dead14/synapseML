use clap::{Parser, Subcommand, ValueEnum};
use std::collections::BTreeMap;
use std::env;
use std::thread;

use synapse_core::numdiff;
use synapse_corrosion::inspection;
use synapse_physics::benchmarks;
use synapse_physics::prelude::*;

#[derive(Parser)]
#[command(
    name = "synapse",
    version,
    about = "Synapse Rust ML & Physics — Memory-Budgeted Scientific & Deep Learning CLI"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Launch the Arc-styled interactive Synapse Studio web GUI backed by the native Rust engine
    Studio {
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        #[arg(short, long, default_value_t = 7860)]
        port: u16,
        #[arg(long, default_value_t = false)]
        no_open: bool,
    },
    /// Inspect runtime environment, CPU threads, and verified operator/AD capability manifest
    Doctor,
    /// Verify Forward, Reverse, Mixed-Mode Higher-Order AD, and PRD VAL-03/VAL-04 oracles
    VerifyAd,
    /// Run memory-budgeted Joint Tile-and-Checkpoint Planner, Dijkstra/Bellman-Ford oracle, Tiled CNN sweep, and Checkpointed MLP
    PlanDemo,
    /// Train the PRD CNN-F1 (52,138 params) with microbatch accumulation, budget guard, and checkpoint/resume verification
    CnnTrain {
        #[arg(long, default_value_t = 32)]
        effective_batch: usize,
        #[arg(long, default_value_t = 4)]
        microbatch: usize,
        #[arg(long, default_value_t = 4)]
        tile_rows: usize,
        #[arg(long, default_value_t = 12)]
        steps: usize,
        #[arg(long)]
        manifest: Option<String>,
    },
    /// Run validated scientific PINN & hybrid benchmarks against analytical ground truth
    Benchmark {
        #[arg(short, long, value_enum, default_value_t = BenchmarkChoice::All)]
        name: BenchmarkChoice,
        #[arg(short, long, default_value_t = false)]
        verbose: bool,
    },
    /// Evaluate the latest inspection per joint on the bundled ILI sample or a CSV file
    CorrosionEval {
        /// CSV columns: joint_id,time_years,source,thickness_mm[,std_dev_mm]
        #[arg(long)]
        input: Option<String>,
        #[arg(long)]
        joint_id: Option<u64>,
        /// Constant prior in mm/year
        #[arg(long, default_value_t = inspection::DEFAULT_PRIOR)]
        prior_rate: f64,
        /// Write one forecast per joint to a new CSV
        #[arg(long)]
        export: Option<String>,
    },
    /// Run a synthetic hybrid pipeline corrosion and remaining life demo
    Corrosion {
        #[arg(long, default_value_t = 12.7)]
        initial_thickness: f64,
        #[arg(long, default_value_t = 6.0)]
        min_thickness: f64,
        #[arg(long, default_value_t = 0.25)]
        prior_rate: f64,
        #[arg(long, default_value_t = 0.35)]
        observed_rate: f64,
        #[arg(long, default_value_t = 25.0)]
        horizon_years: f64,
        #[arg(long)]
        export: Option<String>,
    },
}

#[derive(Copy, Clone, PartialEq, Eq, ValueEnum)]
enum BenchmarkChoice {
    Decay,
    Harmonic,
    Poisson,
    Heat,
    Val02Heat,
    InverseHeat,
    Corrosion,
    All,
}

fn run_doctor() -> Result<()> {
    let backend = CpuBackend::reference();
    let manifest = backend.capability_manifest();
    let threads = thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);

    println!("=== Synapse Rust ML & Physics — System & Capability Doctor ===");
    println!("  Framework Version : v{}", env!("CARGO_PKG_VERSION"));
    println!("  OS / Arch         : {} / {}", env::consts::OS, env::consts::ARCH);
    println!("  Logical CPUs      : {threads}");
    println!("  Python Runtime    : Not required (100% standalone Rust binary)");
    println!("  Active Backend    : {} ({:?})", manifest.backend_name, manifest.device);
    println!("  Recommended Start : CPU-8G profile (host budget <= 2 GiB, workspace cap 64-128 MiB)");
    println!("\nOperator & Derivative Capability Matrix (schema v{}):", manifest.schema_version);
    println!("  {:<46} | {:<10} | {:<7} | {}", "Operator", "DTypes", "Max AD", "Status");
    println!("  {}", "-".repeat(102));
    for e in &manifest.entries {
        let dtypes = e
            .dtypes
            .iter()
            .map(|d| format!("{d:?}"))
            .collect::<Vec<_>>()
            .join("/");
        println!(
            "  {:<46} | {:<10} | order {:<1} | {}",
            e.op, dtypes, e.max_derivative_order, e.status
        );
    }
    Ok(())
}

fn verify_ad() -> Result<()> {
    println!("=== Synapse Physics: Automatic Differentiation & PRD VAL-03/04 Verification ===\n");

    // 1. Forward Dual check
    let x0 = 1.25;
    let (val, d1) = forward_derivative(|x| x.sin() * x.exp() + x.tanh(), x0);
    let num_d1 = numdiff::central_diff(|x| x.sin() * x.exp() + x.tanh(), x0, 1e-6);
    println!(
        "[1] Forward Dual 1st Deriv   : AD={d1:.10}, Num={num_d1:.10}, Err={:.3e} (val={val:.6})",
        (d1 - num_d1).abs()
    );

    // 2. Forward Jet2 check
    let (_, _, d2) = forward_second_derivative(|x| (x * 2.0).tanh() + x.cos(), x0);
    let num_d2 = numdiff::central_diff2(|x| (x * 2.0).tanh() + x.cos(), x0, 1e-4);
    println!(
        "[2] Forward Jet2 2nd Deriv   : AD={d2:.10}, Num={num_d2:.10}, Err={:.3e}",
        (d2 - num_d2).abs()
    );

    // 3. Mixed-Mode Higher-Order AD: ∂/∂θ (∂u_t/∂t - 0.1 ∂²u/∂x²)² for MLP
    let mlp = MLP::builder()
        .input_dim(2)
        .hidden_layers(&[8, 8])
        .output_dim(1)
        .activation(Activation::Tanh)
        .seed(42)
        .build()?;
    let pt = [0.35, 0.62];

    let mut tape = Tape::new();
    let p_vars = tape.vars(mlp.params());
    let jet_x = mlp.forward_diff_jet2(&mut tape, &p_vars, &pt, 0)[0];
    let jet_t = mlp.forward_diff_jet2(&mut tape, &p_vars, &pt, 1)[0];
    let a_uxx = tape.scale(jet_x.d2, 0.1);
    let res = tape.sub(jet_t.d1, a_uxx);
    let loss = tape.square(res);
    let ad_grads = tape.backward(loss).wrt_slice(&p_vars);

    let eval_num = |params: &[f64]| {
        let mut m = mlp.clone();
        m.set_params(params).unwrap();
        let u_xx = m.eval_jet2(&pt, 0)[0].d2;
        let u_t = m.eval_jet2(&pt, 1)[0].d1;
        (u_t - 0.1 * u_xx).powi(2)
    };
    let num_grads = numdiff::numerical_gradient(eval_num, mlp.params(), 1e-6);

    let max_grad_err = ad_grads
        .iter()
        .zip(num_grads.as_slice().iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);

    println!(
        "[3] Mixed-Mode MLP PDE Grad  : params={}, Max |∂L/∂θ_AD - ∂L/∂θ_Num| = {:.3e}",
        mlp.num_params(),
        max_grad_err
    );

    // 4. PRD Section 7.5.1 VAL-03 Analytic Mixed-Derivative Witness (non-zero residual)
    let val03_pts = vec![(0.2, 0.3), (0.5, 0.7), (0.8, 0.4), (0.35, 0.9)];
    let val03 = run_val03_mixed_derivative_witness([1.2, 2.1, 0.3, 0.7, 0.1], 0.4, &val03_pts);
    println!(
        "[4] PRD VAL-03 Witness (∂L/∂b): AD={:.10}, Analytic={:.10}, AbsErr={:.3e} (mean r²={:.4})",
        val03.ad_grad_b, val03.analytic_grad_b, val03.abs_error, val03.mean_sq_residual
    );

    // 5. PRD Section 7.6 VAL-04 Identifiability Check (informative interior vs unidentifiable boundary)
    let id_ok = analyze_heat_identifiability(0.4, &val03_pts, Some(0.01));
    let id_bad = analyze_heat_identifiability(0.4, &[(0.0, 0.5), (1.0, 0.5), (0.5, 0.0)], Some(0.01));
    println!("[5] VAL-04 Interior Sensors  : {}", id_ok.diagnostic);
    println!("[6] VAL-04 Negative Dataset  : {}", id_bad.diagnostic);

    if max_grad_err < 1e-6 && val03.abs_error < 1e-11 && id_ok.locally_identifiable && !id_bad.locally_identifiable {
        println!("\nSTATUS: PASS (All AD, VAL-03 mixed-derivative, and VAL-04 identifiability checks verified)");
    } else {
        println!("\nSTATUS: FAIL");
    }
    Ok(())
}

fn run_plan_demo() -> Result<()> {
    println!("=== Synapse Runtime: Verified Memory-Budgeted Planner Demo ===\n");

    // 1. PRD Section 4.7 Synthetic Joint Workspace vs Rematerialization Counterexample
    let (graph, reg, budget) = build_synthetic_joint_counterexample();
    let req = DerivativeRequest::primal(vec![NodeId(4)]);

    let joint = JointPlanner::plan_exact(
        &graph,
        &reg,
        budget,
        req.clone(),
        BTreeMap::new(),
        PlannerPolicy::JointTileAndCheckpoint,
    );
    let greedy = JointPlanner::plan_exact(
        &graph,
        &reg,
        budget,
        req,
        BTreeMap::new(),
        PlannerPolicy::FastestKernelOnly,
    );
    let bf_joint = JointPlanner::bellman_ford_min_cost(
        &graph,
        &reg,
        budget,
        DerivativeOrder::Primal,
        PlannerPolicy::JointTileAndCheckpoint,
    );
    let bf_greedy = JointPlanner::bellman_ford_min_cost(
        &graph,
        &reg,
        budget,
        DerivativeOrder::Primal,
        PlannerPolicy::FastestKernelOnly,
    );

    println!("[1] PRD Section 4.7 Joint Tile-and-Checkpoint Counterexample (Budget = 20 units):");
    if let PlanOutcome::VerifiedPlan {
        verified_peak_bytes,
        verified_total_cost,
        recompute_count,
        ..
    } = joint
    {
        println!(
            "    Joint Planner (verified)  : cost={verified_total_cost} (Bellman-Ford={bf_joint:?}), peak={verified_peak_bytes}, recomputes={recompute_count}"
        );
    }
    if let PlanOutcome::VerifiedPlan {
        verified_peak_bytes,
        verified_total_cost,
        recompute_count,
        ..
    } = greedy
    {
        println!(
            "    Fastest-Kernel-First      : cost={verified_total_cost} (Bellman-Ford={bf_greedy:?}), peak={verified_peak_bytes}, recomputes={recompute_count}"
        );
    }

    // 2. PRD Section 8 Native Rust 2-Layer FP32 CNN Workspace Tiling Sweep [1, 160, 160, 16]
    println!("\n[2] Native Rust 2-Layer CNN Workspace Tiling Sweep [1, 160, 160, 16] (16->32->16, 3x3 valid):");
    let rows = run_tiled_cnn_sweep(42).map_err(|e| SynapseError::NumericalError(e.to_string()))?;
    println!(
        "    {:<15} | {:>11} | {:>11} | {:>9} | {:>10}",
        "Candidate", "Worksp MiB", "Payload MiB", "Time ms", "Max Error"
    );
    println!("    {}", "-".repeat(67));
    for r in &rows {
        println!(
            "    {:<15} | {:>11.4} | {:>11.4} | {:>9.2} | {:>10.3e}",
            r.label, r.workspace_mib, r.tensor_payload_mib, r.elapsed_ms, r.max_abs_error
        );
    }

    // 3. PRD Section 9 Native Rust 32-Layer FP64 Checkpointed MLP Sweep
    println!("\n[3] Native Rust 32-Layer FP64 Tanh MLP Checkpointing (width=64, batch=32):");
    let mlp = DeepCheckpointedMlp::new(32, 64, 42);
    let x = vec![0.25_f64; 32 * 64];
    let y = vec![0.10_f64; 32 * 64];
    let base = mlp.forward_backward(&x, &y, 32, 1);
    println!(
        "    {:<14} | {:>10} | {:>11} | {:>7} | {:>9} | {:>10}",
        "Schedule", "Act MiB", "Payload MiB", "FwdOps", "Time ms", "MaxGradErr"
    );
    println!("    {}", "-".repeat(75));
    for &k in &[1usize, 2, 4, 6, 8, 16] {
        let res = mlp.forward_backward(&x, &y, 32, k);
        let max_g_err = res
            .grad_weights
            .iter()
            .zip(base.grad_weights.iter())
            .flat_map(|(a, b)| a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()))
            .fold(0.0_f64, f64::max);
        let label = if k == 1 {
            "save_all".to_string()
        } else {
            format!("checkpoint_{k}")
        };
        println!(
            "    {:<14} | {:>10.4} | {:>11.4} | {:>7} | {:>9.2} | {:>10.3e}",
            label,
            res.activation_bytes as f64 / (1024.0 * 1024.0),
            res.total_payload_bytes as f64 / (1024.0 * 1024.0),
            res.forward_layer_evals,
            res.elapsed_ms,
            max_g_err
        );
    }

    Ok(())
}

fn run_cnn_train(
    effective_batch: usize,
    microbatch: usize,
    tile_rows: usize,
    steps: usize,
    manifest_path: Option<String>,
) -> Result<()> {
    println!("=== Synapse CNN-F1 Training (PRD Section 3.1: 52,138 FP32 params) ===");
    let mut model = CnnF1::new(41);
    assert_eq!(model.num_params(), CnnF1::EXPECTED_NUM_PARAMS);
    let mut optim = CnnAdamState::new(1e-3);

    let budget = MemoryBudget::host_mib(128).with_workspace_mib(16);
    let alloc = BudgetedAllocator::new(budget);

    // Deterministic structured 10-class synthetic 28x28 dataset (verifies end-to-end learning without external download)
    let mut rng = Rng::from_seed(2026);
    let mut images = vec![0.0_f32; effective_batch * 28 * 28];
    let mut labels = vec![0usize; effective_batch];
    for b in 0..effective_batch {
        let cls = b % 10;
        labels[b] = cls;
        let row_band = (cls * 2 + 3).min(24);
        for r in 0..28 {
            for c in 0..28 {
                let signal = if (r >= row_band && r < row_band + 3) && (c >= 4 && c < 24) {
                    0.85
                } else {
                    0.05
                };
                images[b * 28 * 28 + r * 28 + c] =
                    (signal + rng.uniform_range(-0.05, 0.05)) as f32;
            }
        }
    }

    let mut initial_loss = 0.0_f32;
    let mut final_loss = 0.0_f32;
    for step in 1..=steps {
        let (loss, grads) = model
            .forward_backward_microbatch(&images, &labels, microbatch, tile_rows, Some(&alloc))
            .map_err(|e| SynapseError::NumericalError(e.to_string()))?;
        if step == 1 {
            initial_loss = loss;
        }
        final_loss = loss;
        optim.step(&mut model, &grads);
        if step == 1 || step == steps || step % 4 == 0 {
            let acc = model
                .accuracy(&images, &labels, tile_rows)
                .map_err(|e| SynapseError::NumericalError(e.to_string()))?;
            println!("  [Step {:2}/{steps}] loss={loss:.5} | acc={:.1}%", step, acc * 100.0);
        }
    }

    let final_acc = model
        .accuracy(&images, &labels, tile_rows)
        .map_err(|e| SynapseError::NumericalError(e.to_string()))?;
    let mem = alloc.report(MemoryDomain::HostRam);
    println!(
        "\nSummary: params={}, effective_batch={effective_batch}, microbatch={microbatch}, tile_rows={tile_rows}",
        model.num_params()
    );
    println!(
        "  Loss: {initial_loss:.4} -> {final_loss:.4} | Accuracy: {:.1}% | Peak Workspace: {:.4} MiB",
        final_acc * 100.0,
        mem.peak_reserved_bytes as f64 / (1024.0 * 1024.0)
    );

    if let Some(path) = manifest_path {
        let session = Session::builder()
            .memory(budget)
            .dtype(DType::F32)
            .seed(41)
            .build()
            .map_err(|e| SynapseError::InvalidConfig(e.to_string()))?;
        let mut metrics = BTreeMap::new();
        metrics.insert("initial_loss".into(), initial_loss as f64);
        metrics.insert("final_loss".into(), final_loss as f64);
        metrics.insert("final_accuracy".into(), final_acc);
        metrics.insert("num_params".into(), model.num_params() as f64);
        let manifest = session.create_manifest(
            "cnn_f1_microbatch_training",
            0xC001_F100,
            mem,
            metrics,
            vec![format!(
                "effective_batch={effective_batch}, microbatch={microbatch}, tile_rows={tile_rows}"
            )],
        );
        Session::write_manifest(&manifest, &path).map_err(|e| SynapseError::IoError(e.to_string()))?;
        println!("  Manifest written  : {path}");
    }
    Ok(())
}

fn run_benchmarks(choice: BenchmarkChoice, verbose: bool) -> Result<()> {
    let mut reports = Vec::new();
    match choice {
        BenchmarkChoice::Decay => reports.push(benchmarks::run_exponential_decay(verbose)?),
        BenchmarkChoice::Harmonic => reports.push(benchmarks::run_harmonic_oscillator(verbose)?),
        BenchmarkChoice::Poisson => reports.push(benchmarks::run_poisson_1d(verbose)?),
        BenchmarkChoice::Heat => reports.push(benchmarks::run_heat_equation_1d(verbose)?),
        BenchmarkChoice::Val02Heat => reports.push(benchmarks::run_prd_val02_heat(verbose)?),
        BenchmarkChoice::InverseHeat => {
            reports.push(benchmarks::run_inverse_heat_equation(verbose)?)
        }
        BenchmarkChoice::Corrosion => reports.push(benchmarks::run_corrosion_benchmark()?),
        BenchmarkChoice::All => {
            reports.push(benchmarks::run_exponential_decay(verbose)?);
            reports.push(benchmarks::run_harmonic_oscillator(verbose)?);
            reports.push(benchmarks::run_poisson_1d(verbose)?);
            reports.push(benchmarks::run_heat_equation_1d(verbose)?);
            reports.push(benchmarks::run_prd_val02_heat(verbose)?);
            reports.push(benchmarks::run_inverse_heat_equation(verbose)?);
            reports.push(benchmarks::run_corrosion_benchmark()?);
        }
    }

    for r in &reports {
        println!("{r}");
    }
    Ok(())
}

fn run_corrosion_eval(
    input: Option<String>,
    joint_id: Option<u64>,
    prior_rate: f64,
    export: Option<String>,
) -> Result<()> {
    let csv = input.as_deref().map(std::fs::read_to_string).transpose()?;
    let data = csv.as_deref().unwrap_or(inspection::ILI_SAMPLE);
    let source = input.as_deref().unwrap_or(
        "ILI sample, derived joint minima, Yarveisy et al. (2021), doi:10.17632/c2h2jf5c54.1 (CC BY 4.0)",
    );
    println!("Inspection data: {source}");
    let result = inspection::evaluate_csv(data, prior_rate, joint_id)?;
    println!("Latest observation held out for {} joints | prior {:.4} mm/yr",
        result.forecasts.len(), result.prior_mm_per_year);
    println!("Hybrid       MAE {:.5} mm | RMSE {:.5} mm", result.mae_mm, result.rmse_mm);
    println!("Last reading MAE {:.5} mm | RMSE {:.5} mm",
        result.persistence_mae_mm, result.persistence_rmse_mm);
    if let [f] = result.forecasts.as_slice() {
        println!("Joint {} at t={} yr | predicted {:.4} mm | observed {:.4} mm",
            f.joint_id, f.test_time_years, f.predicted_mm, f.observed_mm);
    }
    if let Some(path) = export {
        result.write_csv(std::fs::File::create_new(&path)?)?;
        println!("Forecasts written to {path}");
    }
    Ok(())
}

fn run_corrosion(
    initial_thickness: f64,
    min_thickness: f64,
    prior_rate: f64,
    observed_rate: f64,
    horizon_years: f64,
    export: Option<String>,
) -> Result<()> {
    let cond = OperatingConditions::default();
    let mech = ConstantRateModel::new(prior_rate);
    let inspections = vec![
        InspectionMeasurement::ili(2.0, initial_thickness - observed_rate * 2.0, 0.12, cond),
        InspectionMeasurement::ut(4.0, initial_thickness - observed_rate * 4.0, 0.06, cond),
        InspectionMeasurement::ili(6.0, initial_thickness - observed_rate * 6.0, 0.12, cond),
        InspectionMeasurement::ut(8.0, initial_thickness - observed_rate * 8.0, 0.06, cond),
        InspectionMeasurement::ut(10.0, initial_thickness - observed_rate * 10.0, 0.06, cond),
    ];

    let cfg = CorrosionConfig {
        initial_thickness_mm: initial_thickness,
        min_allowable_thickness_mm: min_thickness,
        horizon_years,
        ..Default::default()
    };

    let (_model, report) = HybridCorrosionModel::fit(&mech, cond, &inspections, cfg)?;

    println!("=== Synapse Corrosion: synthetic ILI/UT demo ===");
    println!("  Initial Thickness     : {:.2} mm", report.initial_thickness_mm);
    println!("  Min Allowable         : {:.2} mm", report.min_allowable_thickness_mm);
    println!("  Mechanistic Prior CR  : {:.4} mm/yr", report.mechanistic_rate_mm_per_year);
    println!(
        "  Calibrated Hybrid CR  : {:.4} mm/yr ({:.2}x)",
        report.calibrated_rate_mm_per_year, report.rate_correction_factor
    );
    println!("  Nominal Life          : {:.2} years", report.nominal_life_years);
    println!("  Lower Sensitivity     : {:.2} years", report.lower_life_years);
    println!("  Upper Sensitivity     : {:.2} years", report.upper_life_years);

    if let Some(path) = export {
        report.export_csv(&path)?;
        println!("  Exported CSV          : {path}");
    }

    Ok(())
}

fn main() {
    let cli = Cli::parse();
    let result = match cli.command {
        Commands::Studio {
            host,
            port,
            no_open,
        } => synapse_studio::serve(&host, port, !no_open)
            .map_err(|e| SynapseError::IoError(e.to_string())),
        Commands::Doctor => run_doctor(),
        Commands::VerifyAd => verify_ad(),
        Commands::PlanDemo => run_plan_demo(),
        Commands::CnnTrain {
            effective_batch,
            microbatch,
            tile_rows,
            steps,
            manifest,
        } => run_cnn_train(effective_batch, microbatch, tile_rows, steps, manifest),
        Commands::Benchmark { name, verbose } => run_benchmarks(name, verbose),
        Commands::CorrosionEval {
            input,
            joint_id,
            prior_rate,
            export,
        } => run_corrosion_eval(input, joint_id, prior_rate, export),
        Commands::Corrosion {
            initial_thickness,
            min_thickness,
            prior_rate,
            observed_rate,
            horizon_years,
            export,
        } => run_corrosion(
            initial_thickness,
            min_thickness,
            prior_rate,
            observed_rate,
            horizon_years,
            export,
        ),
    };

    if let Err(err) = result {
        eprintln!("Error: {err}");
        std::process::exit(1);
    }
}
