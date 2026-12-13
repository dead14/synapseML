# Synapse Rust ML & Physics (`synapseML`)

**New to Synapse?** Follow the English tutorial below to install the project, train a model, evaluate inspection data, and export results. All exercises run on a CPU. A complete [Indonesian tutorial](docs/TUTORIAL-ID.md) is also available.

## Beginner tutorial

### 1. Install Rust and get the project

You need an internet connection to download Rust, the project, and its dependencies. Python, Node.js, and a GPU are not required for these exercises.

- **Windows:** Install Rust using [rustup](https://rust-lang.org/tools/install/). If prompted, install Visual Studio C++ Build Tools with **Desktop development with C++** and the Windows SDK. Restart PowerShell afterward.
- **macOS:** Run `xcode-select --install` if developer tools are missing, then follow the [Rust installation guide](https://doc.rust-lang.org/book/ch01-01-installation.html).
- **Ubuntu/Debian:** Run `sudo apt update` and `sudo apt install build-essential curl`, then follow the Rust installation guide.

Clone the repository, or use **Code → Download ZIP** on GitHub and extract it:

```shell
git clone https://github.com/dead14/synapseML.git
cd synapseML
```

Run these commands one at a time from the project root, where `Cargo.toml` and `Cargo.lock` are located:

```shell
rustc --version
cargo --version
cargo run --release --locked -p synapse-cli -- doctor
```

The first build downloads dependencies and can take a while. An active backend of `synapse-cpu-reference (Cpu)` means you can continue; unsupported CUDA does not prevent CPU exercises. `--release` enables an optimized build, `--locked` uses the versions in `Cargo.lock`, and `--` separates Cargo options from the Synapse command. Use `cargo run --release --locked -p synapse-cli -- --help` to list commands.

### 2. Open Studio

```shell
cargo run --release --locked -p synapse-cli -- studio
```

If the browser does not open automatically, visit [http://127.0.0.1:7860](http://127.0.0.1:7860). Keep the terminal open while using Studio. Press `Ctrl+C` to stop it, or use a second terminal for other commands.

| Goal | Studio menu |
| --- | --- |
| Train from an equation and sensor data | **Build predictor** |
| Compare a solution with a known reference | **PINN & PDE solver** |
| Evaluate bundled pipe inspections | **Corrosion integrity** |
| Train on synthetic images | **CNN-F1 trainer** |
| Inspect planning and automatic differentiation | **Memory & planner** or **Doctor & AD checks** |

### 3. Train a cooling predictor

This exercise predicts relative temperature at time `2` from three earlier readings. A physics-informed neural network (PINN) learns from both observations and an equation: cooling is faster when temperature is farther above ambient temperature.

1. In **Build predictor → Domain**, select **Newton cooling ODE** before entering data. Check `t_min = 0` and `t_max = 3`, then click **Next: enter math equation**.
2. Leave the equation as `u_t + 0.8 * (u - 0.25) = 0`. Here `u` is relative temperature and `u_t` its time derivative. Leave **Discover unknown physical parameter** off and continue to **Conditions & data**.
3. Set **Initial condition** to `1.0` and leave **Initial derivative** empty. Paste the following, including the header, into **Optional CSV sensor observations**:

```csv
t,u
0.5,0.752740
1.0,0.586997
1.5,0.475896
```

![Studio showing the initial condition and sensor observations](docs/contoh/studio-csv.png)

4. Click **Next: train & predict**. Use hidden layer width `20`, `120` collocation points, `500` Adam epochs, and `100` L-BFGS polish iterations. Click **Train custom predictor**, wait for an **Active predictor ID**, and check that **Sensor rows fused** is `3`.
5. Set **Query time t** to `2`, click **Predict value**, and read **Predicted u**. Click **Export curve CSV** to download 41 points with columns `coord,u_predicted`.

The readings come from `u(t) = 0.25 + 0.75 * exp(-0.8 * t)`, which gives approximately `0.401422` at `t = 2`. A local run predicted `0.401454`; your final digits may differ. This checks consistency with the equation used to generate the data. The predictor lives in server memory and is lost when Studio restarts, so save the equation, inputs, settings, and exported CSV to repeat the exercise.

For your own sensors, use **1D ODE u(t)** with columns `t,u`, or **Heat 1D PDE** with `x,t,u`. Keep columns in order, include the header, avoid empty cells and decimal commas, and use units consistent with the equation. Hold out readings before training and compare predictions against them afterward. For an unknown coefficient, try **Inverse sensor calibration** and inspect **Identified parameter**. Layer width controls the number of neurons, collocation points determine where the equation is checked, Adam epochs control initial training, and L-BFGS iterations refine the result.

### 4. Evaluate the bundled corrosion data

This historical evaluation holds out the final inspection for each joint and compares the forecast with the observed thickness.

1. Open **Corrosion integrity** and click **Sample CSV**. The sample contains 32 joints with four inspection times each.
2. Click **Evaluate ILI sample**. For each joint, the model uses years `0`, `2`, and `4` to predict year `6`.
3. Compare **Hybrid model** with **Last reading** in **Forecast errors at the fourth inspection**. The latter assumes thickness stays at the most recent measured value.
4. Click **Export predictions** to download `ili-forecasts.csv`, with one row per joint. **Open synthetic ILI/UT demo** opens a separate simulation.

![Studio corrosion evaluation and per-joint results](docs/contoh/studio-ili.png)

To inspect joint `260` from the terminal:

```shell
cargo run --release --locked -p synapse-cli -- corrosion-eval --joint-id 260
```

The model predicts about `6.3819` mm, compared with an observed `6.7500` mm and a previous reading of `7.0300` mm. Across the sample, the last-reading baseline has lower MAE (about `0.2413` mm) than the hybrid model (about `0.4344` mm). This shows why a model should be evaluated against a simple baseline.

The [original dataset](https://doi.org/10.17632/c2h2jf5c54.1) records external corrosion defects. The sample estimates minimum thickness per joint by subtracting the deepest defect from nominal thickness; the deepest defect may change between inspections. These data are insufficient to establish safe remaining life or failure probability. See the [sample preparation and limitations](crates/synapse-corrosion/data/README.md).

### 5. Evaluate your own inspection data

First, run the included [practice CSV](docs/contoh/inspeksi.csv), which contains four simulated readings for each of two joints:

```shell
cargo run --release --locked -p synapse-cli -- corrosion-eval --input docs/contoh/inspeksi.csv --export practice-results.csv
```

Open `practice-results.csv` in the project root. It contains one result per joint. Choose a new output name for each run: `corrosion-eval` refuses to overwrite an existing file.

Prepare your own UTF-8 CSV using these exact column names:

| Column | Meaning |
| --- | --- |
| `joint_id` | Unsigned integer identifying one consistent inspection location |
| `time_years` | Nonnegative elapsed time in years |
| `source` | `ILI` or `UT` |
| `thickness_mm` | Positive remaining wall thickness in millimeters |
| `std_dev_mm` | Optional positive measurement standard deviation in millimeters |

```csv
joint_id,time_years,source,thickness_mm
101,0,UT,8.00
101,1,UT,7.92
101,2,UT,7.85
101,3,UT,7.78
```

Use at least three distinct inspection times per joint and resolve duplicate times. Map nonnumeric labels to integer IDs, keeping a separate mapping. Convert dates to elapsed years from the first inspection; for irregular dates, divide elapsed days by `365.25`. If starting with metal-loss depth, subtract it from nominal thickness only when both values refer to the same location and units. Do not fill missing measurements with zero. Omit `std_dev_mm` entirely if uncertainty is unknown. Export with commas between fields and periods for decimals.

To test one joint, replace the filename and ID with your own:

```shell
cargo run --release --locked -p synapse-cli -- corrosion-eval --input "my-inspections.csv" --joint-id 101 --prior-rate 0.05
```

`--prior-rate` sets the initial corrosion-rate assumption in mm/year; the default `0.05` is an example and should be justified for your data. The entire input is validated before filtering by joint. To evaluate all joints and export results:

```shell
cargo run --release --locked -p synapse-cli -- corrosion-eval --input "my-inspections.csv" --export "my-results.csv"
```

Each joint is trained separately. The last observed reading is held out for testing: do not add an invented future thickness. In the output, `train_count` is the number of training readings, `last_mm` the last training measurement, `predicted_mm` the forecast, `observed_mm` the held-out measurement, and `error_mm` prediction minus observation. MAE is the average absolute error; RMSE gives greater weight to large errors. Both are in millimeters, and smaller values are better. For the two practice joints, model MAE is approximately `0.10702` mm versus `0.05500` mm for the last-reading baseline. If repeatedly tuning against test results, reserve another period or set of locations for final evaluation.

### 6. Try other experiments

- **PINN:** Select **PINN & PDE solver → Decay ODE → Run PINN solver**, or run `cargo run --release --locked -p synapse-cli -- benchmark --name decay`. The reference solution for `du/dt + 1.5 * u = 0`, with initial value `1`, is `exp(-1.5 * t)`. Other benchmark names include `harmonic`, `poisson`, `heat`, `val02-heat`, `inverse-heat`, `corrosion`, and `all`. The corrosion benchmark is synthetic; use `corrosion-eval` for the inspection sample.
- **CNN:** Select **CNN-F1 trainer → Train CNN-F1**, or run the command below. It trains on synthetic images; the reported accuracy is on those training images. The manifest records metrics, not model weights.

```shell
cargo run --release --locked -p synapse-cli -- cnn-train --effective-batch 10 --microbatch 2 --tile-rows 4 --steps 4 --manifest target/cnn-practice.json
```

- **Checks:** Run `cargo run --release --locked -p synapse-cli -- verify-ad`, `cargo run --release --locked -p synapse-cli -- plan-demo`, or `cargo test --workspace --release --locked`. The intentionally negative identifiability case may report `UNIDENTIFIABLE DATASET`; check the final `STATUS` for the overall result. Planner working-memory figures do not include all process RAM.

### 7. Use Synapse from Rust

Run the included examples from the project root:

```shell
cargo run --release --locked -p synapse-physics --example autodiff_dual
cargo run --release --locked -p synapse-physics --example exponential_decay
```

The first example reports `value=4, derivative=4` for `f(x) = x²` at `x = 2`. To experiment, copy [exponential_decay.rs](crates/synapse-physics/examples/exponential_decay.rs) to `crates/synapse-physics/examples/practice_decay.rs`, change `let k = 1.5;` to `let k = 0.8;`, and add the following after `let sol = solver.train()?;`:

```rust
println!("Prediction at t = 1: {:.6}", sol.predict(&[1.0]));
```

Run `cargo run --release --locked -p synapse-physics --example practice_decay`. The prediction should be close to `0.449329`, or `exp(-0.8)`. More examples cover [harmonic oscillation](crates/synapse-physics/examples/harmonic_oscillator.rs), the [heat equation](crates/synapse-physics/examples/heat_equation.rs), and [corrosion growth](crates/synapse-physics/examples/corrosion_growth.rs).

### Troubleshooting

| Problem | What to check |
| --- | --- |
| `cargo` or `rustc` is not recognized | Restart the terminal and check that Rust and the user's `.cargo/bin` directory are on `PATH`. |
| `link.exe` or `linker cc not found` | Install the platform's C++ build tools and SDK, or the macOS/Linux build tools described above. |
| `could not find Cargo.toml` | Change to the project root; check for an extra nested folder after ZIP extraction. |
| `Address already in use` | Run `cargo run --release --locked -p synapse-cli -- studio --port 7861 --no-open`, then open [port 7861](http://127.0.0.1:7861). |
| Browser cannot connect | Keep the server terminal open and use the URL it prints. |
| `Unknown symbol` or `Unexpected token` | Use `u_t` for time derivatives, `u_xx` for second spatial derivatives, and explicit multiplication such as `0.8 * u`. |
| Wrong **Sensor rows fused** count | Check the header, column order, and empty cells, then train again. |
| CSV field or reading errors | Match the [inspection example](docs/contoh/inspeksi.csv); ensure each joint has at least three unique times and the input is measurement data rather than a prediction export. |
| Output file cannot be created | Choose a new filename in an existing writable directory and close any application locking the file. |
| Excel puts all values in one column | Import as text/CSV with comma field separators and a period decimal separator. |
| Predictor disappears after shutdown | Restart Studio and retrain using your saved inputs and settings. |

---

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

# 5. Train CNN-F1 on a synthetic batch and export run metrics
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
