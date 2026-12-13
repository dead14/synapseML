# Synapse Physics

*An extensible, pure-Rust framework for Physics-Informed Machine Learning (PIML), higher-order automatic differentiation, and engineering asset integrity.*

## Architecture

Synapse Physics is organized as a modular Cargo workspace:

| Crate | Responsibility |
| --- | --- |
| `synapse-core` | Pure-Rust `f64` `Vector`/`Matrix`, deterministic Xoshiro256++ `Rng`, numerical differentiation, physical units, and scientific validation metrics (`Relative L2`, `RMSE`, `MaxAE`, `R²`) |
| `synapse-autodiff` | Forward-mode `Dual`, 2nd-order `Jet2` (Hessian & Laplacian), arena-based reverse-mode `Tape`, and mixed-mode `DiffJet2` computing exact `∂/∂θ (∂²u_θ / ∂x²)` in one reverse sweep |
| `synapse-nn` | Flat-parameter `MLP` with `Tanh`, `Sigmoid`, `SiLU`, `Sin` (SIREN), `Softplus`, Xavier/Glorot initialization, and `.syn` JSON serialization |
| `synapse-optim` | `SGD` (with momentum), `Adam` (bias correction, weight decay, gradient clipping), and quasi-Newton `LBFGS` with two-loop recursion & Armijo line search |
| `synapse-equations` | `Interval`, `SpaceTime`, `DomainBox`, Latin Hypercube & Uniform sampling, `Dirichlet`/`Neumann` BCs, `InitialCondition` (value & derivative), `ODE`/`PDE` residual contexts, and inverse parameters |
| `synapse-pinn` | `PINNSolver` with composite loss (`Data + Physics + BC + IC`), Adam + L-BFGS two-stage training, Residual-based Adaptive Refinement (RAR), `.syn` persistence, and CSV export |
| `synapse-corrosion` | Hybrid Physics-ML pipeline corrosion growth (`dh/dt = -CR_phys * exp(g_θ(x))`), De Waard–Milliams CO₂ & constant baselines, ILI/UT data fusion, monotonicity constraints, remaining life & Monte Carlo PoF |
| `synapse-physics` | Top-level facade exposing `synapse_physics::prelude::*` and standardized scientific benchmarks |
| `synapse-cli` | `synapse` CLI for AD gradient checks, benchmark suites, and corrosion assessments |

## Quick Start

```rust
use std::f64::consts::PI;
use synapse_physics::prelude::*;

fn main() -> Result<()> {
    let alpha = 0.1;
    let domain = SpaceTime::new(Interval::new(0.0, 1.0), Interval::new(0.0, 1.0));

    let model = MLP::builder()
        .input_dim(2)
        .hidden_layers(&[24, 24])
        .output_dim(1)
        .activation(Activation::Tanh)
        .build()?;

    let equation = PDE::new(move |ctx| {
        let u_t = ctx.grad(Axis::Time);
        let u_xx = ctx.grad2(Axis::X);
        let diff = ctx.scale(u_xx, alpha);
        ctx.sub(u_t, diff)
    });

    let problem = Problem::new(domain, equation)
        .boundary_condition(Boundary::Left, Dirichlet::constant(0.0))
        .boundary_condition(Boundary::Right, Dirichlet::constant(0.0))
        .initial_condition(|x| (PI * x).sin());

    let solver = PINNSolver::builder()
        .model(model)
        .problem(problem)
        .collocation_points(180)
        .optimizer(Adam::new(0.005))
        .epochs(800)
        .lbfgs_iters(150)
        .build()?;

    let solution = solver.train()?;
    println!("u(0.5, 0.5) = {:.5}", solution.predict(&[0.5, 0.5]));
    Ok(())
}
```

## CLI & Verification

```powershell
# Run all unit tests and gradient checks
cargo test --workspace

# Verify Forward, Reverse, and Mixed-Mode Higher-Order AD against finite differences
cargo run --release -p synapse-cli -- verify-ad

# Run all scientific benchmarks (Decay, Harmonic, Poisson, Heat, Inverse Heat, Corrosion)
cargo run --release -p synapse-cli -- benchmark --name all

# Run hybrid pipeline corrosion remaining-life assessment and export CSV
cargo run --release -p synapse-cli -- corrosion --initial-thickness 12.7 --min-thickness 6.0 --export corrosion_forecast.csv

# Run examples
cargo run --release --example heat_equation
cargo run --release --example corrosion_growth
```
