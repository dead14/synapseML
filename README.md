# Synapse Rust ML & Physics (`synapseML`)

*An extensible, memory-budgeted Rust framework uniting Deep Learning (CNN/MLP), verified execution planning, higher-order Automatic Differentiation, Physics-Informed Machine Learning (PINN/PIML), and industrial Corrosion / Asset Integrity modeling.*

> **Design Principles:** Numerical correctness before speed · Explicit memory budgets as execution contracts · Independently verified schedule witnesses (`synapse-verify`) · Zero Python runtime dependency for standalone Rust training & inference.

## Clean Architecture & Workspace Crates

Dependency direction flows strictly downward toward `synapse-contracts` (zero circular or upward dependencies):

```text
synapse-physics (public facade & prelude) + synapse-cli
  ├── synapse-runtime   ──► synapse-autodiff, synapse-verify, synapse-contracts
  ├── synapse-cpu       ──► synapse-contracts
  ├── synapse-tensor    ──► synapse-contracts
  ├── synapse-pinn      ──► synapse-equations, synapse-nn, synapse-optim, synapse-autodiff
  ├── synapse-corrosion ──► synapse-nn, synapse-optim, synapse-autodiff, synapse-core
  └── synapse-conformance (independent test/oracle suite; never imported by production crates)
```

| Crate | Responsibility |
| --- | --- |
| `synapse-contracts` | Core domain types (`DType`, checked `Shape`, `MemoryBudget`, generational IDs), DAG `IrGraph`, `DerivativeRequest`, `AllocationWitness`, `CapabilityManifest`, `RunManifest`, and port traits (zero internal Synapse deps) |
| `synapse-tensor` | Dynamic N-D `Tensor` (`FP32`/`FP64`/`I64`), checked dimensions, zero-copy views/transposes/slices with `StorageId` deduplication, broadcasting, matmul, and alias-safe mutation guards |
| `synapse-verify` | **Trusted independent witness verifier** (depends *only* on `synapse-contracts`): recomputes peak memory & cost from trusted kernel contracts, enforces derivative closure, parameter versions, and rejects forged/unsafe plans |
| `synapse-cpu` | CPU reference & tiled kernels (`Conv2D` direct FP64/FP32, tiled im2col FP32, `Conv2D` backward, `MaxPool2D`, `ReLU`, `Linear`, fused stable `CrossEntropy`), `BudgetedAllocator`, and `CapabilityManifest` |
| `synapse-runtime` | Backend-agnostic `StorageRegistry` (fence-aware reuse), **Joint Tile-and-Checkpoint Planner** (exact Dijkstra oracle + independent Bellman–Ford cross-checker), 32-layer `DeepCheckpointedMlp`, and atomic `Session` manifests |
| `synapse-autodiff` | Forward `Dual`, 2nd-order `Jet2` (Hessian/Laplacian), reverse-mode arena `Tape`, mixed-mode `DiffJet2` computing exact `∂/∂θ (∂²u_θ/∂x²)`, and PRD **VAL-03** non-zero-residual analytic witness |
| `synapse-core` | Pure-Rust `Vector`/`Matrix`, deterministic Xoshiro256++ `Rng`, numerical differentiation, physical units, and scientific metrics (`Relative L2`, `RMSE`, `MaxAE`, `R²`) |
| `synapse-nn` & `synapse-optim` | Smooth `MLP` (`Tanh`/`Sigmoid`/`SiLU`/`Sin`/`Softplus`), `SGD`, `Adam`, and quasi-Newton `LBFGS` with two-loop recursion & Armijo line search |
| `synapse-equations` & `synapse-pinn` | `Interval`, `SpaceTime`, `DomainBox`, LHS sampling, `Dirichlet`/`Neumann` BCs, `InitialCondition` (value & derivative), `PhysicalScaling` nondimensionalization, **VAL-04** identifiability diagnostics, `PINNSolver` (Adam + RAR + L-BFGS), inverse parameter discovery |
| `synapse-corrosion` | Hybrid Physics-ML pipeline corrosion (`dh/dt = -CR_phys * exp(g_θ(x))`), De Waard–Milliams CO₂ & constant baselines, ILI/UT data fusion, monotonicity constraints, remaining life & Monte Carlo PoF |
| `synapse-physics` | Public facade (`synapse_physics::prelude::*`), PRD `CNN-F1` (52,138 params with microbatch accumulation & atomic checksummed save/resume), tiled CNN sweep, and scientific benchmarks |
| `synapse-studio` | Arc-styled interactive web GUI (Arc `foundation.css`, inset screen shell, live SVG charts, light/dark + 6 accents) served by a zero-Python pure-Rust HTTP/JSON API |
| `synapse-cli` | Standalone `synapse` CLI (`studio`, `doctor`, `verify-ad`, `plan-demo`, `cnn-train`, `benchmark`, `corrosion`, `corrosion-eval`) |
| `synapse-conformance` | Independent conformance & adversarial suite testing Propositions A/B/C, VAL-02/03/04, operator parity, microbatch accumulation, resume equivalence, and 10 adversarial witness mutations |

## Quick Commands

```powershell
# 0. Launch the Arc-styled interactive Synapse Studio GUI in your browser
cargo run --release -p synapse-cli -- studio --port 7860

# 1. Inspect system profile and verified operator/AD capability matrix
cargo run --release -p synapse-cli -- doctor

# 2. Run full workspace unit, scientific validation, and conformance test suites
cargo test --workspace --release

# 3. Verify Forward, Reverse, Mixed-Mode Higher-Order AD, VAL-03 witness, and VAL-04 identifiability
cargo run --release -p synapse-cli -- verify-ad

# 4. Run Joint Tile-and-Checkpoint Planner, Dijkstra/Bellman-Ford oracle, Tiled CNN sweep, & Checkpointed MLP
cargo run --release -p synapse-cli -- plan-demo

# 5. Train PRD CNN-F1 (52,138 params) with microbatch accumulation, budget guard, and manifest export
cargo run --release -p synapse-cli -- cnn-train --effective-batch 32 --microbatch 4 --tile-rows 4 --manifest run-manifest.json

# 6. Run all scientific PINN & hybrid benchmarks (Decay, Harmonic, Poisson, Heat, VAL-02, Inverse Heat, Corrosion)
cargo run --release -p synapse-cli -- benchmark --name all

# 7. Run the synthetic corrosion and remaining life demo
cargo run --release -p synapse-cli -- corrosion --initial-thickness 12.7 --min-thickness 6.0 --export corrosion.csv

# 8. Predict the last inspection of each joint in the bundled ILI sample
cargo run --release -p synapse-cli -- corrosion-eval --export forecasts.csv
```

In Studio, open **Corrosion integrity** and click **Evaluate ILI sample**. The model fits three inspections per joint and compares its forecast for the fourth with the last reading. For your own histories, use `corrosion-eval --input inspections.csv`. See the [CSV format, data preparation and measured errors](crates/synapse-corrosion/data/README.md).

## License

Code is dual-licensed under `MIT OR Apache-2.0`. The derived ILI dataset is adapted from [Yarveisy, Khan and Abbassi (2021)](https://doi.org/10.17632/c2h2jf5c54.1) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
