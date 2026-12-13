use clap::{Parser, Subcommand, ValueEnum};
use synapse_core::numdiff;
use synapse_physics::benchmarks;
use synapse_physics::prelude::*;

#[derive(Parser)]
#[command(
    name = "synapse",
    version,
    about = "Synapse Physics — Physics-Informed Machine Learning CLI in Rust"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Verify Forward, Reverse, and Mixed-Mode Higher-Order AD against numerical finite differences
    VerifyAd,
    /// Run validated scientific PINN benchmarks against analytical ground truth
    Benchmark {
        #[arg(short, long, value_enum, default_value_t = BenchmarkChoice::All)]
        name: BenchmarkChoice,
        #[arg(short, long, default_value_t = false)]
        verbose: bool,
    },
    /// Run Hybrid Physics-ML pipeline corrosion growth and remaining life assessment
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
    InverseHeat,
    Corrosion,
    All,
}

fn verify_ad() -> Result<()> {
    println!("=== Synapse Physics: Automatic Differentiation Verification ===\n");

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
    let num_d2 = numdiff::central_diff2(|x| (x * 2.0).tanh() + x.cos(), x0, 1e-5);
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

    if max_grad_err < 1e-6 {
        println!("\nSTATUS: PASS (Exact higher-order parameter gradients verified)");
    } else {
        println!("\nSTATUS: FAIL (Gradient discrepancy exceeds 1e-6)");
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
        BenchmarkChoice::InverseHeat => {
            reports.push(benchmarks::run_inverse_heat_equation(verbose)?)
        }
        BenchmarkChoice::Corrosion => reports.push(benchmarks::run_corrosion_benchmark()?),
        BenchmarkChoice::All => {
            reports.push(benchmarks::run_exponential_decay(verbose)?);
            reports.push(benchmarks::run_harmonic_oscillator(verbose)?);
            reports.push(benchmarks::run_poisson_1d(verbose)?);
            reports.push(benchmarks::run_heat_equation_1d(verbose)?);
            reports.push(benchmarks::run_inverse_heat_equation(verbose)?);
            reports.push(benchmarks::run_corrosion_benchmark()?);
        }
    }

    for r in &reports {
        println!("{r}");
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

    println!("=== Synapse Corrosion: Hybrid Physics-ML Integrity Assessment ===");
    println!("  Initial Thickness     : {:.2} mm", report.initial_thickness_mm);
    println!("  Min Allowable         : {:.2} mm", report.min_allowable_thickness_mm);
    println!("  Mechanistic Prior CR  : {:.4} mm/yr", report.mechanistic_rate_mm_per_year);
    println!("  Calibrated Hybrid CR  : {:.4} mm/yr ({:.2}x)", report.calibrated_rate_mm_per_year, report.rate_correction_factor);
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
        Commands::VerifyAd => verify_ad(),
        Commands::Benchmark { name, verbose } => run_benchmarks(name, verbose),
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
