import fs from 'node:fs';
import path from 'node:path';

const figDir = path.resolve('E:/Framework/papers/figures');
const outDir = path.resolve('E:/Framework/papers');

const loadSvg = name => fs.readFileSync(path.join(figDir, name), 'utf8').replace(/<\?xml[^>]*\?>\s*/g, '');

const fig1 = loadSvg('fig1_architecture.svg');
const fig2 = loadSvg('fig2_diffjet2.svg');
const fig3 = loadSvg('fig3_pinn_benchmarks.svg');
const fig4 = loadSvg('fig4_memory_sweeps.svg');
const fig5 = loadSvg('fig5_joint_planner.svg');
const fig6 = loadSvg('fig6_real_ili_corrosion.svg');

const html = `<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<title>SynapseML: A Memory-Budgeted Rust Framework for Verified Scheduling, Higher-Order Automatic Differentiation, and Physics-Informed Machine Learning</title>
<style>
  @page {
    size: A4;
    margin: 19mm 15mm 19mm 15mm;
    @top-left {
      content: "SynapseML: memory-budgeted Rust physics-informed ML";
      font-family: "Times New Roman", "Liberation Serif", Georgia, serif;
      font-size: 8.5pt;
      font-style: italic;
      color: #334155;
      border-bottom: 0.5pt solid #cbd5e1;
      padding-bottom: 3pt;
      width: 100%;
    }
    @top-right {
      content: "Research manuscript";
      font-family: "Times New Roman", "Liberation Serif", Georgia, serif;
      font-size: 8.5pt;
      font-style: italic;
      color: #334155;
      border-bottom: 0.5pt solid #cbd5e1;
      padding-bottom: 3pt;
    }
    @bottom-center {
      content: counter(page);
      font-family: "Times New Roman", "Liberation Serif", Georgia, serif;
      font-size: 9pt;
      color: #0f172a;
    }
  }
  @page :first {
    @top-left { content: none; border: none; }
    @top-right { content: none; border: none; }
  }

  * { box-sizing: border-box; }
  body {
    margin: 0;
    padding: 0;
    font-family: "Times New Roman", "Liberation Serif", Georgia, serif;
    font-size: 9.4pt;
    line-height: 1.36;
    color: #0f172a;
    background: #ffffff;
  }

  .top-banner {
    display: flex;
    justify-content: space-between;
    font-size: 8.5pt;
    letter-spacing: 0.08em;
    color: #0f766e;
    border-bottom: 1pt solid #0f766e;
    padding-bottom: 3pt;
    margin-bottom: 10pt;
    font-family: "Segoe UI", Arial, sans-serif;
    font-weight: 600;
  }

  h1.paper-title {
    margin: 0 0 6pt 0;
    font-size: 16.5pt;
    line-height: 1.22;
    font-weight: 700;
    color: #0f172a;
  }

  .author-block {
    margin: 0 0 10pt 0;
    font-size: 10.5pt;
    color: #1e293b;
  }
  .author-block .affil {
    display: block;
    font-size: 8.6pt;
    font-style: italic;
    color: #475569;
    margin-top: 2pt;
  }

  .front-grid {
    display: grid;
    grid-template-columns: 30% 1fr;
    gap: 14pt;
    border-top: 0.8pt solid #334155;
    border-bottom: 0.8pt solid #334155;
    padding: 8pt 0;
    margin-bottom: 10pt;
  }

  .meta-col h3, .abs-col h3 {
    margin: 0 0 4pt 0;
    font-size: 8.2pt;
    letter-spacing: 0.06em;
    color: #334155;
    border-bottom: 0.4pt solid #cbd5e1;
    padding-bottom: 2pt;
    font-family: "Segoe UI", Arial, sans-serif;
  }
  .meta-col p { margin: 0 0 6pt 0; font-size: 8.4pt; line-height: 1.34; }
  .meta-col .klabel { font-style: italic; color: #334155; display: block; margin-top: 4pt; }
  .abs-col p { margin: 0; font-size: 8.9pt; text-align: justify; line-height: 1.36; }

  .prog-summary {
    margin: 0 0 12pt 0;
    padding: 7pt 10pt;
    border: 0.6pt solid #cbd5e1;
    background: #f8fafc;
    font-size: 8.6pt;
    line-height: 1.35;
  }
  .prog-summary h3 {
    margin: 0 0 4pt 0;
    font-size: 8.8pt;
    font-weight: 700;
    letter-spacing: 0.04em;
    text-align: center;
    color: #0f172a;
  }
  .prog-summary p { margin: 2pt 0; text-align: justify; }
  .prog-summary i { font-style: italic; color: #0f172a; }

  .two-col {
    column-count: 2;
    column-gap: 6.5mm;
    text-align: justify;
    hyphens: auto;
  }

  h2 {
    margin: 10pt 0 4pt 0;
    font-size: 11pt;
    font-weight: 700;
    color: #0f172a;
    break-after: avoid;
  }
  h3 {
    margin: 7pt 0 3pt 0;
    font-size: 9.8pt;
    font-weight: 700;
    color: #1e293b;
    break-after: avoid;
  }
  p {
    margin: 0 0 5.5pt 0;
    text-indent: 0;
  }
  p + p { text-indent: 11pt; }
  h2 + p, h3 + p, .eq-row + p, figure + p, .table-wrap + p, ul + p { text-indent: 0; }

  ul, ol {
    margin: 3pt 0 6pt 14pt;
    padding: 0;
  }
  li { margin-bottom: 2.5pt; }

  .eq-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin: 5.5pt 0;
    padding: 2pt 0;
    break-inside: avoid;
  }
  .eq-body {
    flex: 1;
    text-align: center;
    font-family: "Times New Roman", Georgia, serif;
    font-size: 9.6pt;
  }
  .eq-num {
    flex: none;
    font-size: 9pt;
    color: #334155;
    padding-left: 6pt;
  }
  .frac {
    display: inline-flex;
    flex-direction: column;
    align-items: center;
    vertical-align: middle;
    margin: 0 2pt;
    font-size: 8.6pt;
    line-height: 1.05;
  }
  .frac .num { border-bottom: 0.6pt solid #0f172a; padding: 0 2pt 1pt 2pt; }
  .frac .den { padding: 1pt 2pt 0 2pt; }
  .math-i { font-style: italic; }

  figure {
    column-span: all;
    margin: 9pt 0 9pt 0;
    padding: 4pt 0 2pt 0;
    break-inside: avoid;
  }
  figure svg {
    display: block;
    width: 100%;
    height: auto;
    margin: 0 auto 4pt auto;
  }
  figcaption {
    font-size: 8.4pt;
    line-height: 1.32;
    color: #1e293b;
    text-align: justify;
  }
  figcaption strong { color: #0f172a; }

  .table-wrap {
    margin: 8pt 0;
    break-inside: avoid;
  }
  .table-wrap.span-all { column-span: all; }
  .table-caption {
    font-size: 8.4pt;
    line-height: 1.3;
    margin-bottom: 4pt;
    color: #1e293b;
    text-align: justify;
  }
  table.booktabs {
    width: 100%;
    border-collapse: collapse;
    font-size: 8.1pt;
    line-height: 1.28;
    font-variant-numeric: tabular-nums;
  }
  table.booktabs thead th {
    border-top: 1.1pt solid #0f172a;
    border-bottom: 0.6pt solid #0f172a;
    padding: 3.5pt 4pt;
    text-align: left;
    font-weight: 700;
    color: #0f172a;
  }
  table.booktabs thead th.num, table.booktabs tbody td.num { text-align: right; }
  table.booktabs tbody td {
    padding: 2.8pt 4pt;
    vertical-align: top;
    color: #0f172a;
  }
  table.booktabs tbody tr:last-child td {
    border-bottom: 1.1pt solid #0f172a;
  }

  code {
    font-family: "Consolas", "Courier New", monospace;
    font-size: 8pt;
    background: #f1f5f9;
    padding: 0.5pt 2.5pt;
    border-radius: 2pt;
  }
  pre.code-block {
    margin: 5pt 0 6pt 0;
    padding: 5pt 7pt;
    background: #f8fafc;
    border: 0.5pt solid #cbd5e1;
    border-radius: 3pt;
    font-family: "Consolas", "Courier New", monospace;
    font-size: 7.4pt;
    line-height: 1.32;
    overflow-wrap: break-word;
    white-space: pre-wrap;
    break-inside: avoid;
  }

  .prop-box {
    margin: 6pt 0;
    padding: 5pt 7pt;
    border-left: 2pt solid #0f766e;
    background: #f8fafc;
    break-inside: avoid;
  }
  .prop-box p { margin: 0 0 3pt 0; text-indent: 0; font-size: 8.8pt; }

  .refs ol {
    margin: 4pt 0 0 16pt;
    padding: 0;
    font-size: 7.9pt;
    line-height: 1.3;
  }
  .refs li { margin-bottom: 3pt; text-align: justify; }
  .doi { color: #0f766e; }
</style>
</head>
<body>

<div class="top-banner">
  <span>RESEARCH SOFTWARE</span>
  <span>RESEARCH ARTICLE</span>
</div>

<h1 class="paper-title">SynapseML: A memory-budgeted Rust framework for verified execution scheduling, mixed-mode higher-order automatic differentiation, and physics-informed machine learning</h1>

<div class="author-block">
  <strong>Muhammad Nur Rizki Fadillah</strong>
  <span class="affil">Independent Researcher, Synapse Physics Project &middot; Open-Source Repository: https://github.com/dead14/synapseML</span>
</div>

<div class="front-grid">
  <div class="meta-col">
    <h3>ARTICLE INFORMATION</h3>
    <p><span class="klabel">Keywords:</span>
      Physics-informed neural networks<br/>
      Higher-order automatic differentiation<br/>
      Memory-budgeted ML runtime<br/>
      Proof-carrying schedule witness<br/>
      Joint tiling and checkpointing<br/>
      Rust scientific computing<br/>
      Pipeline corrosion modeling
    </p>
    <p><span class="klabel">Scope:</span>
      CPU-first Rust scientific &amp; deep learning runtime with formal schedule verification; no GPU speedup claim or fitness-for-service certification.
    </p>
    <p><span class="klabel">License:</span>
      MIT OR Apache-2.0
    </p>
  </div>
  <div class="abs-col">
    <h3>ABSTRACT</h3>
    <p>
      Scientific machine learning frameworks commonly rely on Python runtimes, implicit dynamic allocators, and first-order reverse-mode automatic differentiation (AD) that must be nested to evaluate partial differential equation (PDE) residuals. On resource-constrained workstations (8 GB host RAM), training physics-informed neural networks (PINNs) and convolutional models routinely encounters silent memory growth, unverified kernel workspace spikes, or broken higher-order derivative graphs. This paper presents <strong>SynapseML</strong>, a 16-crate modular Rust framework that unifies deep learning, memory-budgeted execution planning, independent witness verification, and physics-informed scientific computing in a single standalone binary with zero Python runtime dependency. Three tightly coupled mechanisms define its design: (i) a mixed-mode higher-order AD engine (<code>DiffJet2</code> lifted over an arena-based Wengert reverse <code>Tape</code>) computing exact mixed parameter-coordinate derivatives &part;/&part;&theta;(&part;&sup2;u<sub>&theta;</sub>/&part;x&sup2;) in one reverse sweep; (ii) a proof-carrying memory-budgeted runtime separating untrusted joint tile-and-checkpoint planning from a minimal trusted verifier (<code>synapse-verify</code>) bound to a trusted kernel registry; and (iii) an integrated scientific-to-engineering workflow comprising a differentiable equation parser, Fisher identifiability diagnostics, and a positive-rate hybrid corrosion model. Across 42 automated conformance and validation tests, the mixed-mode AD engine achieves 4.44&times;10<sup>&minus;16</sup> absolute error on the non-zero-residual VAL-03 analytic oracle and 4.40&times;10<sup>&minus;11</sup> maximum parameter-gradient error on 105-parameter PDE networks. Six analytical ODE/PDE benchmarks converge to 3.45&times;10<sup>&minus;5</sup>&ndash;7.26&times;10<sup>&minus;3</sup> relative L<sub>2</sub> error (R&sup2; &ge; 0.9999), and inverse heat identification recovers thermal diffusivity within 0.26%. Native Rust memory sweeps reduce FP32 Conv2D im2col workspace by 39.0&times; (26.74 to 0.69 MiB) and 32-layer FP64 MLP activation storage by 3.00&times; with zero numerical drift, while the exact planner agrees with an independent Bellman&ndash;Ford oracle across 192/192 graph-budget instances and rejects 10/10 adversarial witness mutations. Finally, an honest temporal hold-out evaluation on 32 stratified girth welds from an open public pipeline in-line inspection (ILI) dataset (Yarveisy et al., 2021) reveals why monotonic physics constraints yield sub-0.06 mm accuracy on actively thinning joints yet incur higher aggregate MAE (0.434 mm vs. 0.241 mm carry-forward) when field inspection noise creates apparent wall thickening.
    </p>
  </div>
</div>

<div class="prog-summary">
  <h3>PROGRAM SUMMARY</h3>
  <p><i>Program title:</i> SynapseML (Synapse Rust ML &amp; Physics v0.1.0)</p>
  <p><i>Program files / Repository:</i> Public open-source Cargo workspace at <code>https://github.com/dead14/synapseML</code> (16 modular crates; commits <code>2fa8eb7</code>&ndash;<code>8eeac06</code>).</p>
  <p><i>Programming language:</i> Rust (2021 edition, compiled with <code>rustc 1.99.1</code>; zero external tensor/math crates, zero Python runtime dependency).</p>
  <p><i>Nature of problem:</i> Train and verify convolutional neural networks, physics-informed ODE/PDE solvers, inverse physical parameter estimators, and hybrid material-degradation models under explicit host and workspace memory budgets with auditable execution traces.</p>
  <p><i>Solution method:</i> Strict Clean Architecture anchored at <code>synapse-contracts</code>; mixed-mode second-order Taylor jets lifted over a flat arena reverse-mode Wengert tape (<code>DiffJet2</code>); two-stage Adam + L-BFGS optimization with Latin Hypercube sampling and Residual-based Adaptive Refinement (RAR); joint workspace-tiling and rematerialization planning cross-checked by Bellman&ndash;Ford and gated by an isolated witness verifier (<code>synapse-verify</code>); and an embedded pure-Rust HTTP/JSON Studio GUI.</p>
  <p><i>Additional comments:</i> All reported timings and numerical checks execute natively on CPU (Windows x86-64, 4 logical processors, 8 GB RAM profile). GPU execution for legacy Pascal (<code>sm_61</code>) is explicitly gated as unsupported until hardware-conformance tests pass.</p>
</div>

<div class="two-col">

<h2>1 Introduction</h2>
<p>
  Physics-informed machine learning (PIML) integrates governing differential equations, boundary conditions, and conservation laws directly into neural network objectives [1, 2]. While Python-based libraries such as DeepXDE [3], PyTorch [4], and JAX [5] dominate research prototyping, deploying reproducible scientific workflows on constrained engineering workstations (e.g., 8 GB host RAM without guaranteed datacenter GPUs) exposes three recurring software-engineering bottlenecks.
</p>
<p>
  First, training physics-informed neural networks (PINNs) requires mixed higher-order derivatives of the form &part;/&part;&theta;(&part;&sup2;u<sub>&theta;</sub>/&part;x&sup2;), which are total third-order mixed derivatives over the joint parameter-coordinate space. Standard deep learning frameworks designed around first-order vector-Jacobian products (VJPs) require nested tape-of-tapes differentiation or explicit graph retention; in the Rust ecosystem, general-purpose engines such as Burn explicitly note first-order built-in autodiff limitations [6], forcing users either to approximate spatial derivatives via finite differences or abandon end-to-end parameter differentiation.
</p>
<p>
  Second, peak memory consumption during training is governed not merely by model parameter counts, but by the simultaneous superposition of weights, gradients, optimizer moments, intermediate activations, AD graphs, and operator scratch workspaces [7, 8]. Selecting a fast convolution kernel (such as materialized full im2col) without jointly considering activation residency can trigger out-of-memory (OOM) failures or excessive rematerialization. Prior scheduling systems such as Checkmate [9], Dynamic Tensor Rematerialization [10], OLLA [11], Coop [12], and Rockmate/HiRemate [13, 14] address activation rematerialization and memory placement, yet typically leave kernel workspace contracts and higher-order derivative closure unverified by an independent checker.
</p>
<p>
  Third, industrial asset-integrity applications—specifically corrosion growth modeling from repeated in-line inspection (ILI) and ultrasonic thickness (UT) measurements—often suffer from opaque black-box extrapolation that violates basic physical monotonicity or from uncritical benchmark claims that conceal field measurement noise [15, 16].
</p>

<h3>1.1 Positioning and novel contributions</h3>
<p>
  To avoid unsupported priority claims, Table 1 positions SynapseML against established prior art across scientific ML, Rust ML runtimes, memory-budgeted schedulers, and proof-carrying verification. Individual techniques such as forward/reverse AD, im2col tiling, activation checkpointing, and proof-carrying code [17] are well-established in the literature. The scientific novelty of SynapseML lies in their <em>contractual unification and independent verification</em> across four concrete, falsifiable contributions:
</p>
<ol>
  <li><strong>Zero-overhead mixed-mode higher-order AD in safe Rust (<code>DiffJet2</code> over arena Wengert <code>Tape</code>):</strong> Propagating second-order univariate Taylor jets whose components are reverse-mode tape handles computes exact &part;/&part;&theta;(&part;&sup2;u<sub>&theta;</sub>/&part;x&sup2;) in a single linear reverse pass with buffer reuse, eliminating nested dynamic graph allocation and achieving 4.44&times;10<sup>&minus;16</sup> error on a non-zero-residual mixed-derivative oracle.</li>
  <li><strong>Proof-carrying memory-budgeted scheduling with an isolated trusted verifier (<code>synapse-verify</code>):</strong> Following Clean Architecture, the verifier depends strictly on <code>synapse-contracts</code> and reads operator workspace bounds exclusively from a trusted kernel registry rather than planner metadata. It recomputes peak memory across every trace event, enforces derivative-order closure and parameter-version integrity, and rejects forged or unsafe schedules prior to execution.</li>
  <li><strong>Joint workspace-tiling and activation-rematerialization planning:</strong> We demonstrate both analytically and empirically that jointly optimizing kernel workspace and tensor eviction outperforms greedy fastest-kernel selection on constrained budgets, supported by native Rust FP32 Conv2D tiling (39.0&times; workspace reduction) and 32-layer FP64 checkpointed MLP parity (3.00&times; activation reduction).</li>
  <li><strong>End-to-end scientific-to-industrial pipeline with identifiability gating and honest field evaluation:</strong> SynapseML couples a differentiable formula AST compiler, local Fisher identifiability diagnostics (detecting degenerate boundary/initial-time sensor designs), a positive-rate hybrid corrosion ODE solver, and an embedded Arc-styled GUI (<code>synapse-studio</code>) in a single standalone Rust executable—validated on both analytical PDE oracles and an open public 4-run pipeline ILI dataset [18].</li>
</ol>

<div class="table-wrap span-all">
  <div class="table-caption"><strong>Table 1.</strong> Methodological positioning of SynapseML relative to representative scientific ML, Rust deep learning, memory-budgeted scheduling, and verification systems. Comparisons reflect architectural contracts rather than cross-hardware speed rankings.</div>
  <table class="booktabs">
    <thead>
      <tr>
        <th>System / Study</th>
        <th>Language</th>
        <th>Higher-Order AD for PDEs</th>
        <th>Memory-Budgeted Joint Planner</th>
        <th>Independent Witness Verifier</th>
        <th>Standalone Runtime &amp; Domain Scope</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td>DeepXDE [3]</td>
        <td>Python</td>
        <td>Nested backend AD (TF/PyTorch/JAX)</td>
        <td>No explicit workspace/budget contract</td>
        <td>None</td>
        <td>Python runtime; forward/inverse PINN, DeepONet</td>
      </tr>
      <tr>
        <td>JAX [5] / PyTorch [4]</td>
        <td>Python/C++</td>
        <td>Composable JVP/VJP &amp; HVP</td>
        <td>Manual checkpoint / selective policies</td>
        <td>None</td>
        <td>Python ecosystem; general deep learning &amp; SciML</td>
      </tr>
      <tr>
        <td>Burn [6] / Candle</td>
        <td>Rust</td>
        <td>1st-order autodiff built-in</td>
        <td>Backend allocator; no joint schedule</td>
        <td>None</td>
        <td>Rust native; general deep learning</td>
      </tr>
      <tr>
        <td>Checkmate [9], HiRemate [14]</td>
        <td>Python/C++</td>
        <td>1st-order training graphs</td>
        <td>ILP / hierarchical rematerialization</td>
        <td>None</td>
        <td>Research schedulers; no kernel-workspace verifier</td>
      </tr>
      <tr>
        <td>OLLA [11], Coop [12]</td>
        <td>Python/C++</td>
        <td>1st-order training graphs</td>
        <td>Joint lifetime, placement, fragmentation</td>
        <td>None</td>
        <td>Memory planners; no higher-order AD closure</td>
      </tr>
      <tr>
        <td>Proof-Carrying Code [17], Luce [19]</td>
        <td>Formal / Rust</td>
        <td>Not applicable</td>
        <td>Memory preservation certificates</td>
        <td>Trusted checker</td>
        <td>Machine-code verification; not ML peak scheduling</td>
      </tr>
      <tr>
        <td><strong>SynapseML (this work)</strong></td>
        <td><strong>Pure Rust</strong></td>
        <td><strong>Mixed-mode DiffJet2 + Tape (order 3)</strong></td>
        <td><strong>Joint tile + checkpoint + exact oracle</strong></td>
        <td><strong>Isolated <code>synapse-verify</code></strong></td>
        <td><strong>Zero-Python binary: CNN, PINN, Expr AST, ILI corrosion</strong></td>
      </tr>
    </tbody>
  </table>
</div>

<h3>1.2 Research questions and evaluation boundaries</h3>
<p>
  Our empirical evaluation is structured around four testable research questions: (<strong>RQ1</strong>) Does the mixed-mode <code>DiffJet2</code>-over-<code>Tape</code> architecture deliver exact third-order mixed parameter-coordinate derivatives and converge across canonical ODE, PDE, and inverse problems? (<strong>RQ2</strong>) Does separating an untrusted planner from an isolated witness verifier guarantee managed memory safety and detect forged or stale-version traces? (<strong>RQ3</strong>) How large are the measured workspace and activation reductions of native Rust Conv2D tiling and MLP checkpointing under strict zero-drift parity? (<strong>RQ4</strong>) How does a monotonic physics-informed corrosion model behave when evaluated on real public multi-run ILI field data containing measurement noise?
</p>
<p>
  Evaluation boundaries are stated explicitly: all measurements run on CPU (Windows x86-64, 4 logical processors, 8 GB host RAM profile). No GPU benchmark or Pascal <code>sm_61</code> acceleration is claimed; the capability manifest explicitly marks CUDA Pascal as unsupported until hardware-verified CUDA 12.x conformance passes. Likewise, corrosion forecasts on the open ILI cohort serve as a transparent temporal benchmark rather than a fitness-for-service certification.
</p>

<h2>2 Software architecture and clean contracts</h2>
<p>
  SynapseML is structured as a 16-crate Cargo workspace adhering to Clean Architecture boundaries (Fig. 1). Dependency edges flow strictly downward toward <code>synapse-contracts</code>, which has zero internal Synapse dependencies and enforces internal acyclic ordering (<code>ports &rarr; plan &rarr; ir &rarr; types</code>). Three architectural invariants preserve auditability:
</p>
<ul>
  <li><strong>Isolated Trusted Computing Base (TCB):</strong> <code>synapse-verify</code> imports only <code>synapse-contracts</code>. It never imports planner heuristics, cost estimators, executors, or concrete backends.</li>
  <li><strong>Backend-agnostic runtime:</strong> <code>synapse-runtime</code> depends on <code>contracts</code>, <code>autodiff</code>, and <code>verify</code>, never on <code>synapse-cpu</code>. Concrete hardware kernels are wired at the facade layer (<code>synapse-physics</code> and <code>synapse-cli</code>).</li>
  <li><strong>Dedicated conformance isolation:</strong> <code>synapse-conformance</code> exercises all public contracts, mathematical oracles, and adversarial mutations, and is never imported by production crates.</li>
</ul>

<figure>
  ${fig1}
  <figcaption><strong>Figure 1.</strong> Clean Architecture dependency graph of the 16-crate SynapseML workspace. All edges point downward toward the zero-dependency <code>synapse-contracts</code> crate. The dashed teal boundary isolates the minimal trusted witness verifier (<code>synapse-verify</code>), while <code>synapse-conformance</code> remains strictly outside production dependencies.</figcaption>
</figure>

<h3>2.1 Checked tensor storage and deduplicated accounting</h3>
<p>
  In <code>synapse-tensor</code>, every N-dimensional tensor (<code>F32</code>, <code>F64</code>, <code>I64</code>, <code>Bool</code>) holds a checked <code>Shape</code>, explicit strides, offset, and an <code>Arc&lt;HostStorage&gt;</code> tagged with a generational <code>StorageId(index, generation)</code>. Dimension products and byte spans use checked arithmetic, rejecting overflow via <code>ContractError::SizeOverflow</code> before allocation. Zero-copy <code>view</code>, <code>transpose</code>, and <code>slice_axis0</code> operations share backing storage; memory accounting deduplicates capacity via <code>StorageId</code> rather than logical tensor count. In-place mutation (<code>try_as_mut_slice_f32</code>) enforces exclusive ownership (<code>Arc::get_mut</code>), preventing silent aliasing bugs.
</p>
<p>
  For host lifecycle tracking, <code>StorageRegistry</code> distinguishes <code>Active</code>, <code>PendingCompletion(fence_id)</code>, and <code>Reusable</code> states. Releasing a buffer with an active fence prohibits reuse until <code>complete_fence(fence_id)</code> executes; upon reuse, the storage generation increments so stale handles fail immediately with <code>ReplayStateMismatch</code>.
</p>

<h2>3 Mixed-mode higher-order automatic differentiation</h2>
<p>
  Consider a neural field <em>u</em><sub>&theta;</sub>(<em>x</em>, <em>t</em>) parameterized by flat vector &theta; &isin; &#x211D;<sup><em>P</em></sup> solving a time-dependent second-order PDE such as one-dimensional heat diffusion:
</p>
<div class="eq-row">
  <div class="eq-body">
    <span class="math-i">r</span><sub>&theta;</sub>(<span class="math-i">x</span>, <span class="math-i">t</span>) =
    <span class="frac"><span class="num">&part;<span class="math-i">u</span><sub>&theta;</sub></span><span class="den">&part;<span class="math-i">t</span></span></span>
    &minus; &alpha;
    <span class="frac"><span class="num">&part;&sup2;<span class="math-i">u</span><sub>&theta;</sub></span><span class="den">&part;<span class="math-i">x</span>&sup2;</span></span> = 0.
  </div>
  <div class="eq-num">(1)</div>
</div>
<p>
  Training minimizes the composite physics-informed objective:
</p>
<div class="eq-row">
  <div class="eq-body">
    <span class="math-i">L</span>(&theta;) =
    &lambda;<sub><span class="math-i">r</span></sub> <span class="math-i">L</span><sub>phys</sub> +
    &lambda;<sub><span class="math-i">b</span></sub> <span class="math-i">L</span><sub>BC</sub> +
    &lambda;<sub>0</sub> <span class="math-i">L</span><sub>IC</sub> +
    &lambda;<sub><span class="math-i">d</span></sub> <span class="math-i">L</span><sub>data</sub>,
  </div>
  <div class="eq-num">(2)</div>
</div>
<p>
  where <span class="math-i">L</span><sub>phys</sub> = <em>N</em><sub><em>r</em></sub><sup>&minus;1</sup> &sum;<sub><em>i</em>=1</sub><sup><em>N</em><sub><em>r</em></sub></sup> <em>r</em><sub>&theta;</sub>(<em>x</em><sub><em>i</em></sub>, <em>t</em><sub><em>i</em></sub>)&sup2;. Computing &nabla;<sub>&theta;</sub><em>L</em> requires differentiating &part;&sup2;<em>u</em><sub>&theta;</sub>/&part;<em>x</em>&sup2; with respect to every network parameter &theta;<sub><em>p</em></sub> (and any trainable inverse coefficient &alpha;).
</p>

<h3>3.1 DiffJet2 lifted over an arena-based Wengert tape</h3>
<p>
  Rather than constructing a nested reverse-over-reverse graph of closures, <code>synapse-autodiff</code> implements forward-over-reverse mixed-mode AD (Fig. 2). First, reverse-mode AD uses a flat contiguous arena <code>Tape</code> storing fixed-size unary/binary nodes <code>(val, parents[2], weights[2], arity)</code> indexed by copyable 8-byte <code>Var</code> handles. Clearing the tape via <code>Tape::clear()</code> retains heap capacity across all Adam and L-BFGS iterations with zero per-node dynamic allocations.
</p>
<p>
  Second, we define a differentiable second-order Taylor jet <code>DiffJet2 = (val, d1, d2) &isin; Var&sup3;</code> representing a scalar field and its first two derivatives along a seeded coordinate axis <em>s</em> &isin; {<em>x</em>, <em>t</em>}. For a seeded coordinate <em>s</em><sub>jet</sub> = (<em>s</em>, 1, 0) and parameter weight <em>w</em><sub><em>j</em></sub> &isin; <code>Var</code> (constant along <em>s</em>, hence <em>w</em>' = <em>w</em>'' = 0), affine accumulation requires only three tape multiplications per weight without redundant zero terms. For any smooth activation &sigma;(<em>z</em>) applied to jet (<em>z</em>, <em>z</em>', <em>z</em>''), the exact second-order chain rule is recorded directly onto the same reverse tape:
</p>
<div class="eq-row">
  <div class="eq-body">
    <span class="math-i">y</span> = &sigma;(<span class="math-i">z</span>), &emsp;
    <span class="math-i">y</span>' = &sigma;'(<span class="math-i">z</span>)<span class="math-i">z</span>', &emsp;
    <span class="math-i">y</span>'' = &sigma;''(<span class="math-i">z</span>)(<span class="math-i">z</span>')&sup2; + &sigma;'(<span class="math-i">z</span>)<span class="math-i">z</span>''.
  </div>
  <div class="eq-num">(3)</div>
</div>
<p>
  For hyperbolic tangent, &sigma;(<em>z</em>) = tanh(<em>z</em>), &sigma;' = 1 &minus; <em>y</em>&sup2;, and &sigma;'' = &minus;2<em>y</em>(1 &minus; <em>y</em>&sup2;); analogous closed-form rules are implemented for <code>sin</code>, <code>cos</code>, <code>exp</code>, <code>sigmoid</code>, <code>silu</code>, and <code>softplus</code>. In <code>FieldContext</code>, per-axis jet outputs are lazily cached so requesting both <code>grad(Axis::X)</code> and <code>grad2(Axis::X)</code> executes only a single forward pass. Once <em>L</em>(&theta;) is formed as a terminal <code>Var</code>, a single reverse sweep <code>tape.backward(loss)</code> computes exact &nabla;<sub>&theta;</sub><em>L</em>—including &part;/&part;&theta;(&part;&sup2;<em>u</em><sub>&theta;</sub>/&part;<em>x</em>&sup2;)—in <em>O</em>(|Tape|) time.
</p>

<figure>
  ${fig2}
  <figcaption><strong>Figure 2.</strong> Mixed-mode higher-order AD pipeline in <code>synapse-autodiff</code>. Forward propagation of <code>DiffJet2</code> triples records primal, first, and second spatial/temporal derivative rules onto a flat arena Wengert <code>Tape</code>; a single linear reverse sweep yields exact parameter gradients of PDE residuals and inverse coefficients.</figcaption>
</figure>

<h3>3.2 Non-zero-residual mixed-derivative oracle (VAL-03) and expression compiler</h3>
<p>
  Evaluating AD correctness at an exact PDE solution where <em>r</em> = 0 can mask a severed derivative graph because 2<em>r</em>(&part;<em>r</em>/&part;&theta;) vanishes identically. Following the VAL-03 protocol, we verify mixed derivatives on the non-degenerate analytic test field:
</p>
<div class="eq-row">
  <div class="eq-body">
    <span class="math-i">u</span><sub>&theta;</sub>(<span class="math-i">x</span>, <span class="math-i">t</span>) =
    <span class="math-i">a</span> e<sup>&minus;<span class="math-i">d</span><span class="math-i">t</span></sup> sin(<span class="math-i">b</span><span class="math-i">x</span> + <span class="math-i">c</span>) + <span class="math-i">e</span><span class="math-i">x</span>&sup2;<span class="math-i">t</span>,
  </div>
  <div class="eq-num">(4)</div>
</div>
<p>
  whose heat residual <em>r</em> = <em>u</em><sub><em>t</em></sub> &minus; &nu;<em>u</em><sub><em>xx</em></sub> and closed-form parameter sensitivity &part;<em>r</em>/&part;<em>b</em> are:
</p>
<div class="eq-row">
  <div class="eq-body">
    <span class="math-i">r</span> = <span class="math-i">a</span> e<sup>&minus;<span class="math-i">d</span><span class="math-i">t</span></sup>(&nu;<span class="math-i">b</span>&sup2; &minus; <span class="math-i">d</span>) sin(<span class="math-i">b</span><span class="math-i">x</span> + <span class="math-i">c</span>) + <span class="math-i">e</span>(<span class="math-i">x</span>&sup2; &minus; 2&nu;<span class="math-i">t</span>),
  </div>
  <div class="eq-num">(5)</div>
</div>
<div class="eq-row">
  <div class="eq-body">
    <span class="frac"><span class="num">&part;<span class="math-i">r</span></span><span class="den">&part;<span class="math-i">b</span></span></span> =
    <span class="math-i">a</span> e<sup>&minus;<span class="math-i">d</span><span class="math-i">t</span></sup>
    [2&nu;<span class="math-i">b</span> sin(<span class="math-i">b</span><span class="math-i">x</span> + <span class="math-i">c</span>) + (&nu;<span class="math-i">b</span>&sup2; &minus; <span class="math-i">d</span>)<span class="math-i">x</span> cos(<span class="math-i">b</span><span class="math-i">x</span> + <span class="math-i">c</span>)].
  </div>
  <div class="eq-num">(6)</div>
</div>
<p>
  Furthermore, <code>synapse-studio::expr</code> implements a zero-dependency recursive-descent mathematical expression compiler translating user strings (e.g., nonlinear Burgers <code>u_t + u * u_x - 0.02 * u_xx = 0</code> or inverse diffusion <code>u_t - alpha * u_xx = 0</code>) into a validated differentiable AST evaluated directly on <code>FieldContext</code>, enabling interactive PDE modeling without recompiling Rust.
</p>

<h3>3.3 Nondimensionalization and local Fisher identifiability (VAL-04)</h3>
<p>
  Physical coordinates <em>x</em> = <em>L</em>&xi;, <em>t</em> = <em>T</em>&tau;, <em>u</em> = <em>U</em><em>v</em> transform the diffusion PDE into <em>v</em><sub>&tau;</sub> &minus; &nu;&#x0303;<em>v</em><sub>&xi;&xi;</sub> = 0 with dimensionless diffusivity &nu;&#x0303; = &nu;<em>T</em>/<em>L</em>&sup2;, managed explicitly by <code>PhysicalScaling</code>. Positivity of learned physical coefficients is enforced via the smooth map &nu;(&eta;) = softplus(&eta;) + &nu;<sub>min</sub>. To guard against ill-posed inverse sensor layouts, <code>analyze_heat_identifiability</code> evaluates the analytical sensitivity &part;<em>u</em>*/&part;&nu; = &minus;&pi;&sup2;<em>t</em> e<sup>&minus;&nu;&pi;&sup2;<em>t</em></sup> sin(&pi;<em>x</em>) and local Fisher information:
</p>
<div class="eq-row">
  <div class="eq-body">
    <span class="math-i">I</span>(&nu;) = &sum;<sub><span class="math-i">i</span>=1</sub><sup><span class="math-i">M</span></sup>
    <span class="frac"><span class="num">(&part;<span class="math-i">u</span>*<sub><span class="math-i">i</span></sub> / &part;&nu;)&sup2;</span><span class="den">&sigma;<sub><span class="math-i">i</span></sub>&sup2;</span></span>.
  </div>
  <div class="eq-num">(7)</div>
</div>
<p>
  When observations lie exclusively at <em>t</em> = 0 or spatial boundaries <em>x</em> &isin; {0, 1}, <em>I</em>(&nu;) vanishes identically; SynapseML flags such datasets as unidentifiable rather than reporting misleading confidence from low training loss.
</p>

<h2>4 Memory-budgeted scheduling and independent witness verification</h2>
<p>
  For a memory domain <em>d</em> (host RAM or discrete VRAM) with unique physical storage set <em>S</em><sub><em>d</em></sub>, capacities <em>b</em><sub><em>s</em>,<em>d</em></sub>, active residency indicators <em>r</em><sub><em>s</em>,<em>d</em></sub>(<em>t</em>) &isin; {0, 1}, transient kernel workspace <em>W</em><sub><em>d</em></sub>(<em>t</em>), and external reserve <em>R</em><sub><em>d</em></sub>, peak managed memory over an execution trace &pi; = (<em>a</em><sub>1</sub>, &hellip;, <em>a</em><sub><em>T</em></sub>) is evaluated instantaneously rather than by summing asynchronous category peaks:
</p>
<div class="eq-row">
  <div class="eq-body">
    <span class="math-i">M</span><sub><span class="math-i">d</span></sub><sup>&pi;</sup>(<span class="math-i">t</span>) =
    &sum;<sub><span class="math-i">s</span>&isin;<span class="math-i">S</span><sub><span class="math-i">d</span></sub></sub>
    <span class="math-i">r</span><sub><span class="math-i">s</span>,<span class="math-i">d</span></sub>(<span class="math-i">t</span>)<span class="math-i">b</span><sub><span class="math-i">s</span>,<span class="math-i">d</span></sub>
    + <span class="math-i">W</span><sub><span class="math-i">d</span></sub>(<span class="math-i">t</span>) + <span class="math-i">R</span><sub><span class="math-i">d</span></sub>,
    &emsp;
    <span class="math-i">M</span><sub><span class="math-i">d</span>,peak</sub><sup>&pi;</sup> = max<sub><span class="math-i">t</span></sub> <span class="math-i">M</span><sub><span class="math-i">d</span></sub><sup>&pi;</sup>(<span class="math-i">t</span>) &le; <span class="math-i">B</span><sub><span class="math-i">d</span></sub>.
  </div>
  <div class="eq-num">(8)</div>
</div>

<h3>4.1 Operator tiling and activation checkpointing</h3>
<p>
  For a 2D convolution over NHWC input [<em>N</em>, <em>H</em>, <em>W</em>, <em>C</em><sub>in</sub>] with kernel <em>k</em><sub><em>h</em></sub>&times;<em>k</em><sub><em>w</em></sub>, output spatial grid <em>H</em><sub><em>o</em></sub>&times;<em>W</em><sub><em>o</em></sub>, and <em>s</em> bytes per element, full im2col materializes <em>M</em><sub>col</sub> = <em>s</em> <em>N</em> <em>H</em><sub><em>o</em></sub> <em>W</em><sub><em>o</em></sub> <em>k</em><sub><em>h</em></sub> <em>k</em><sub><em>w</em></sub> <em>C</em><sub>in</sub> bytes. Processing <em>T</em><sub><em>r</em></sub> output rows per tile in <code>synapse-cpu::conv2d_tiled_f32</code> reduces transient workspace to:
</p>
<div class="eq-row">
  <div class="eq-body">
    <span class="math-i">M</span><sub>col,tile</sub> = <span class="math-i">s</span> <span class="math-i">T</span><sub><span class="math-i">r</span></sub> <span class="math-i">W</span><sub><span class="math-i">o</span></sub> <span class="math-i">k</span><sub><span class="math-i">h</span></sub> <span class="math-i">k</span><sub><span class="math-i">w</span></sub> <span class="math-i">C</span><sub>in</sub>,
  </div>
  <div class="eq-num">(9)</div>
</div>
<p>
  reserved atomically through <code>BudgetedAllocator::reserve_workspace</code> before buffer allocation. Similarly, for an <em>L</em>-layer MLP chain with per-layer activation size <em>A</em>, checkpointing every <em>k</em> layers in <code>DeepCheckpointedMlp</code> reduces peak activation residency from <em>O</em>(<em>LA</em>) to <em>M</em><sub>act</sub>(<em>k</em>) &approx; <em>A</em>(<em>L</em>/<em>k</em> + <em>k</em>), minimized near <em>k</em> &approx; &radic;<em>L</em> [20]. For additive batch losses, microbatch gradient accumulation weights each chunk <em>j</em> of size <em>n</em><sub><em>j</em></sub> by <em>n</em><sub><em>j</em></sub>/<em>N</em>:
</p>
<div class="eq-row">
  <div class="eq-body">
    &nabla;<span class="math-i">L</span> = &sum;<sub><span class="math-i">j</span></sub>
    <span class="frac"><span class="num"><span class="math-i">n</span><sub><span class="math-i">j</span></sub></span><span class="den"><span class="math-i">N</span></span></span>
    &nabla;<span class="math-i">L</span><sub><span class="math-i">j</span></sub>,
  </div>
  <div class="eq-num">(10)</div>
</div>
<p>
  preserving exact gradient equivalence even for uneven trailing microbatches.
</p>

<h3>4.2 Joint planning, witness verification, and bounded propositions</h3>
<p>
  <code>JointPlanner::plan_exact</code> formulates joint kernel selection and tensor eviction on a typed DAG <em>G</em> = (<em>V</em>, <em>E</em>) as a shortest-path search over the finite resident-mask state graph. Transitions either compute a non-resident node <em>v</em> using any registered kernel <em>k</em> &isin; <em>K</em><sub><em>v</em></sub> meeting both the required derivative order and budget bound <em>M</em><sub>cur</sub> + <em>b</em><sub><em>v</em></sub> + <em>w</em><sub><em>v</em>,<em>k</em></sub> &le; <em>B</em><sub>eff</sub>, or evict a non-pinned pure tensor at zero cost. Every produced <code>AllocationWitness</code>—carrying schema version, FNV-1a graph structural hash, buffer table, parameter versions, and action trace—must pass <code>synapse-verify::verify_witness</code> before returning <code>PlanOutcome::VerifiedPlan</code>. Three explicitly scoped propositions hold within this model:
</p>

<div class="prop-box">
  <p><strong>Proposition A (Managed Budget Safety).</strong> Under fixed tensor shapes, exact kernel workspace contracts in <code>TrustedKernelRegistry</code>, and fence-respecting execution, if <code>verify_witness</code> accepts trace &pi; under budget <em>B</em><sub><em>d</em></sub>, then managed reservations satisfy max<sub><em>t</em></sub> <em>M</em><sub><em>d</em></sub><sup>&pi;</sup>(<em>t</em>) &le; <em>B</em><sub><em>d</em></sub> by induction over trace events. External OS/driver allocations outside the allocator remain bounded only by the reserve headroom <em>R</em><sub><em>d</em></sub>.</p>
  <p><strong>Proposition B (Rematerialization Equivalence).</strong> For pure deterministic operators with immutable parameters within an optimization step, replacing stored intermediate tensors with legal recomputation preserves exact mathematical outputs and gradients (subject to floating-point associativity when reduction order changes).</p>
  <p><strong>Proposition C (Finite-Catalog Oracle Optimality).</strong> On serial DAGs with non-negative kernel costs and complete legal transitions, Dijkstra's algorithm recovers the minimum-cost legal schedule in the finite catalog model, independently cross-checked by Bellman&ndash;Ford enumeration.</p>
</div>

<h2>5 Verification, conformance, and numerical experiments</h2>
<p>
  All experiments were executed in release mode (<code>cargo test --workspace --release</code> and <code>target/release/synapse.exe</code>) using <code>rustc 1.99.1</code> on Windows x86-64 with 4 logical CPUs and zero Python dependencies. Table 2 summarizes the 42 automated unit, scientific validation, and conformance tests passing with zero warnings or errors.
</p>

<div class="table-wrap">
  <div class="table-caption"><strong>Table 2.</strong> Automated test and conformance suite summary executed on the release build (<code>cargo test --workspace --release</code>).</div>
  <table class="booktabs">
    <thead>
      <tr>
        <th>Crate / Suite</th>
        <th>Scope Verified</th>
        <th class="num">Passed</th>
      </tr>
    </thead>
    <tbody>
      <tr><td><code>synapse-core</code></td><td>Linear algebra, RNG, metrics, FD</td><td class="num">7 / 7</td></tr>
      <tr><td><code>synapse-autodiff</code></td><td>Dual, Jet2, Hessian, Tape, DiffJet2</td><td class="num">7 / 7</td></tr>
      <tr><td><code>synapse-tensor</code></td><td>Overflow, views, alias guard, matmul</td><td class="num">3 / 3</td></tr>
      <tr><td><code>synapse-optim</code> &amp; <code>nn</code></td><td>Adam, L-BFGS Rosenbrock, MLP PDE grad</td><td class="num">3 / 3</td></tr>
      <tr><td><code>synapse-runtime</code>, <code>eq</code>, <code>corr</code></td><td>Fence reuse, LHS, hybrid calibration</td><td class="num">3 / 3</td></tr>
      <tr><td><code>synapse-studio</code></td><td>Differentiable math AST parser</td><td class="num">1 / 1</td></tr>
      <tr><td><code>scientific_validation</code></td><td>6 ODE/PDE/Inverse/Corrosion benchmarks</td><td class="num">6 / 6</td></tr>
      <tr><td><code>synapse-conformance</code></td><td>Operator parity, VAL-03/04, Props A&ndash;C</td><td class="num">12 / 12</td></tr>
      <tr><td><strong>Total</strong></td><td><strong>All workspace + Studio tests</strong></td><td class="num"><strong>42 / 42</strong></td></tr>
    </tbody>
  </table>
</div>

<h3>5.1 Automatic differentiation &amp; VAL-03/04 verification</h3>
<p>
  Running <code>synapse verify-ad</code> checks all four differentiation modes (Table 3). On the non-zero-residual VAL-03 witness (Eqs. 4&ndash;6) evaluated at &theta; = (1.2, 2.1, 0.3, 0.7, 0.1) and &nu; = 0.4 with mean squared residual 0.5230, <code>DiffJet2</code> matches the closed-form analytical &part;<em>L</em>/&part;<em>b</em> = 1.6554680782 with an absolute error of <strong>4.441&times;10<sup>&minus;16</sup></strong> (two ULPs in IEEE-754 double precision). For a 2-input [8, 8] Tanh MLP (105 parameters) evaluating heat PDE residual loss, maximum discrepancy against central finite differences across all 105 parameters is <strong>4.397&times;10<sup>&minus;11</sup></strong>. On VAL-04 identifiability diagnostics, four interior sensors yield ||&part;<em>u</em>*/&part;&nu;||<sub>2</sub> = 0.8681 and Fisher information <em>I</em>(&nu;) = 7.536&times;10<sup>3</sup> at &sigma; = 0.01, whereas a degenerate boundary/initial-time dataset yields zero sensitivity and is automatically rejected as unidentifiable.
</p>

<div class="table-wrap">
  <div class="table-caption"><strong>Table 3.</strong> Direct output of <code>synapse verify-ad</code> verifying first-, second-, and third-order mixed derivatives.</div>
  <table class="booktabs">
    <thead>
      <tr>
        <th>Verification Oracle</th>
        <th class="num">Abs. Error</th>
        <th>Status</th>
      </tr>
    </thead>
    <tbody>
      <tr><td>Forward <code>Dual</code> 1st derivative vs. FD</td><td class="num">1.276e&minus;10</td><td>PASS</td></tr>
      <tr><td>Forward <code>Jet2</code> 2nd derivative vs. FD</td><td class="num">9.208e&minus;9</td><td>PASS</td></tr>
      <tr><td>Mixed-mode MLP PDE grad (105 params)</td><td class="num">4.397e&minus;11</td><td>PASS</td></tr>
      <tr><td>PRD VAL-03 analytic witness (&part;<em>L</em>/&part;<em>b</em>)</td><td class="num">4.441e&minus;16</td><td>PASS</td></tr>
    </tbody>
  </table>
</div>

<h3>5.2 Analytical ODE, PDE, and inverse PINN benchmarks</h3>
<p>
  Table 4 and Fig. 3 report accuracy across six closed-form analytical ODE/PDE benchmarks plus a live runtime evaluation of the custom expression parser (<code>u_t + 0.8 * (u - 0.25) = 0</code>, <em>u</em>(0) = 1). Two-stage Adam warm-up followed by quasi-Newton L-BFGS polishing drives 1D ODE and Poisson relative <em>L</em><sub>2</sub> errors below 10<sup>&minus;4</sup> (<em>R</em>&sup2; = 1.000000). On the 2D space-time heat equation (&alpha; = 0.1) with Latin Hypercube sampling and Residual-based Adaptive Refinement (RAR), relative <em>L</em><sub>2</sub> error reaches 4.38&times;10<sup>&minus;3</sup>. On the stricter PRD VAL-02 benchmark (&nu; = 0.4, evaluated on an independent 41&times;41 holdout grid), relative <em>L</em><sub>2</sub> error reaches 7.26&times;10<sup>&minus;3</sup> (&lt; 10<sup>&minus;2</sup> gate) with maximum boundary violation 4.68&times;10<sup>&minus;3</sup>. In the inverse heat problem initialized at &alpha;<sub>0</sub> = 0.35 (3.5&times; the true value &alpha;* = 0.1000) with noisy interior observations (&sigma; = 0.002), joint parameter-weight optimization recovers &alpha;&#x0302; = <strong>0.09974</strong> (0.26% parameter error).
</p>

<div class="table-wrap span-all">
  <div class="table-caption"><strong>Table 4.</strong> Verified numerical accuracy of SynapseML PINN benchmarks against closed-form analytical solutions (<code>synapse benchmark --name all</code> and live custom AST evaluation).</div>
  <table class="booktabs">
    <thead>
      <tr>
        <th>Benchmark</th>
        <th>Governing Equation &amp; Reference Solution</th>
        <th class="num">Rel. L<sub>2</sub> Error</th>
        <th class="num">RMSE</th>
        <th class="num">Max Abs Err</th>
        <th class="num">R&sup2;</th>
        <th class="num">Time (s)</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td>Exponential Decay ODE</td>
        <td><em>u</em><sub><em>t</em></sub> + 1.5<em>u</em> = 0, <em>u</em>(0) = 1 &rarr; e<sup>&minus;1.5<em>t</em></sup></td>
        <td class="num">3.45e&minus;5</td>
        <td class="num">1.42e&minus;5</td>
        <td class="num">2.41e&minus;5</td>
        <td class="num">1.000000</td>
        <td class="num">4.03</td>
      </tr>
      <tr>
        <td>1D Poisson PDE</td>
        <td>&minus;<em>u</em><sub><em>xx</em></sub> = &pi;&sup2;sin(&pi;<em>x</em>), <em>u</em>(0)=<em>u</em>(1)=0 &rarr; sin(&pi;<em>x</em>)</td>
        <td class="num">7.37e&minus;5</td>
        <td class="num">5.19e&minus;5</td>
        <td class="num">1.01e&minus;4</td>
        <td class="num">1.000000</td>
        <td class="num">4.73</td>
      </tr>
      <tr>
        <td>Harmonic Oscillator</td>
        <td><em>u</em><sub><em>tt</em></sub> + 4<em>u</em> = 0, <em>u</em>(0)=1, <em>u</em>'(0)=0 &rarr; cos(2<em>t</em>)</td>
        <td class="num">9.73e&minus;5</td>
        <td class="num">6.92e&minus;5</td>
        <td class="num">1.75e&minus;4</td>
        <td class="num">1.000000</td>
        <td class="num">15.26</td>
      </tr>
      <tr>
        <td>1D Heat PDE (&alpha;=0.1)</td>
        <td><em>u</em><sub><em>t</em></sub> &minus; 0.1<em>u</em><sub><em>xx</em></sub> = 0 &rarr; sin(&pi;<em>x</em>)e<sup>&minus;0.1&pi;&sup2;<em>t</em></sup></td>
        <td class="num">4.38e&minus;3</td>
        <td class="num">2.01e&minus;3</td>
        <td class="num">5.86e&minus;3</td>
        <td class="num">0.999935</td>
        <td class="num">44.73</td>
      </tr>
      <tr>
        <td>PRD VAL-02 Heat (&nu;=0.4)</td>
        <td><em>u</em><sub><em>t</em></sub> &minus; 0.4<em>u</em><sub><em>xx</em></sub> = 0 (41&times;41 holdout grid)</td>
        <td class="num">7.26e&minus;3</td>
        <td class="num">1.87e&minus;3</td>
        <td class="num">6.22e&minus;3</td>
        <td class="num">0.999915</td>
        <td class="num">57.12</td>
      </tr>
      <tr>
        <td>Inverse Heat PDE</td>
        <td>Discover &alpha; (&alpha;<sub>0</sub>=0.35 &rarr; <strong>0.09974</strong>, 0.26% err)</td>
        <td class="num">5.48e&minus;3</td>
        <td class="num">2.52e&minus;3</td>
        <td class="num">8.38e&minus;3</td>
        <td class="num">0.999898</td>
        <td class="num">26.60</td>
      </tr>
      <tr>
        <td>Custom AST (Cooling ODE)</td>
        <td><code>u_t + 0.8*(u - 0.25) = 0</code>, <em>u</em>(1.0)=0.58720 vs 0.58700</td>
        <td class="num">&mdash;</td>
        <td class="num">&mdash;</td>
        <td class="num">1.98e&minus;4</td>
        <td class="num">&mdash;</td>
        <td class="num">2.10</td>
      </tr>
    </tbody>
  </table>
</div>

<figure>
  ${fig3}
  <figcaption><strong>Figure 3.</strong> Verified PINN convergence results from native Rust execution. (a) Relative L<sub>2</sub> errors across six closed-form analytical ODE/PDE benchmarks; all clear the 10<sup>&minus;2</sup> accuracy gate. (b) Dimensionless temperature profile evolution on the PRD VAL-02 heat problem (&nu; = 0.4, R&sup2; = 0.999915 on an independent 41&times;41 holdout grid).</figcaption>
</figure>

<h3>5.3 Native Rust memory sweeps, CNN-F1, and witness verification</h3>
<p>
  To measure memory-compute trade-offs directly in compiled Rust without Python overhead, we executed three runtime experiments via <code>synapse plan-demo</code> and <code>synapse-conformance</code> (Fig. 4 and Table 5):
</p>
<ul>
  <li><strong>2-Layer FP32 Conv2D Tiling Sweep:</strong> On input [1, 160, 160, 16] with two valid 3&times;3 convolutions (16&rarr;32&rarr;16, ReLU), 4-row tiling reduces im2col workspace from <strong>26.7363 MiB to 0.6855 MiB (39.0&times;)</strong> and total explicit tensor payload from <strong>31.3815 MiB to 6.1306 MiB (5.12&times;)</strong> with <code>0.000e0</code> maximum error against the direct reference kernel. Under a strict 2 MiB workspace cap, <code>BudgetedAllocator</code> rejects full im2col before allocation while permitting 4-row tiling.</li>
  <li><strong>32-Layer FP64 Checkpointed MLP:</strong> On width 64, batch 32, checkpointing at interval <em>k</em> = 6 reduces activation residency from <strong>0.5156 MiB to 0.1719 MiB (3.00&times;)</strong> while keeping weight and bias gradients bit-identical (<code>MaxGradErr = 0.000e0</code>) to saving all 32 layers.</li>
  <li><strong>CNN-F1 Classifier &amp; Resume Equivalence:</strong> The PRD <code>CNN-F1</code> architecture (exact count: <strong>52,138 FP32 parameters</strong>) verifies microbatch gradient accumulation parity (&lt; 2&times;10<sup>&minus;5</sup> even on uneven batch splits 3+3+1) and bit-identical atomic checkpoint save/resume via checksummed JSON.</li>
</ul>

<div class="table-wrap span-all">
  <div class="table-caption"><strong>Table 5.</strong> Native Rust CPU memory-budgeted sweeps executed via <code>synapse plan-demo</code> (left: 2-layer FP32 Conv2D [1, 160, 160, 16]; right: 32-layer FP64 Tanh MLP width 64, batch 32).</div>
  <table class="booktabs">
    <thead>
      <tr>
        <th>Conv2D Candidate</th>
        <th class="num">Workspace (MiB)</th>
        <th class="num">Payload (MiB)</th>
        <th class="num">Max Err</th>
        <th>MLP Schedule</th>
        <th class="num">Activation (MiB)</th>
        <th class="num">Payload (MiB)</th>
        <th class="num">Max Grad Err</th>
      </tr>
    </thead>
    <tbody>
      <tr><td><code>full_im2col</code> (158)</td><td class="num">26.7363</td><td class="num">31.3815</td><td class="num">0.000e0</td><td><code>save_all</code> (k=1)</td><td class="num">0.5156</td><td class="num">2.5469</td><td class="num">0.000e0</td></tr>
      <tr><td><code>tiled_64_rows</code></td><td class="num">10.9688</td><td class="num">15.6140</td><td class="num">0.000e0</td><td><code>checkpoint_2</code></td><td class="num">0.2812</td><td class="num">2.3125</td><td class="num">0.000e0</td></tr>
      <tr><td><code>tiled_16_rows</code></td><td class="num">2.7422</td><td class="num">7.3874</td><td class="num">0.000e0</td><td><code>checkpoint_4</code></td><td class="num">0.1875</td><td class="num">2.2188</td><td class="num">0.000e0</td></tr>
      <tr><td><strong><code>tiled_4_rows</code></strong></td><td class="num"><strong>0.6855</strong></td><td class="num"><strong>6.1306</strong></td><td class="num"><strong>0.000e0</strong></td><td><strong><code>checkpoint_6</code></strong></td><td class="num"><strong>0.1719</strong></td><td class="num"><strong>2.2031</strong></td><td class="num"><strong>0.000e0</strong></td></tr>
      <tr><td><code>tiled_1_rows</code></td><td class="num">0.1714</td><td class="num">6.1306</td><td class="num">0.000e0</td><td><code>checkpoint_8</code></td><td class="num">0.1875</td><td class="num">2.2188</td><td class="num">0.000e0</td></tr>
    </tbody>
  </table>
</div>

<figure>
  ${fig4}
  <figcaption><strong>Figure 4.</strong> Native Rust CPU memory-budgeted trade-offs. (a) Workspace tiling reduces Conv2D im2col scratch by 39.0&times; at 4 rows without changing FP32 outputs. (b) Activation checkpointing on a 32-layer FP64 MLP attains a 3.00&times; activation minimum near k = &radic;32 &approx; 6 with exact gradient parity.</figcaption>
</figure>

<p>
  For joint planning verification (Fig. 5), on the 5-node DAG <em>R</em> &rarr; <em>A</em> &rarr; <em>B</em> &rarr; <em>C</em> with skip edge <em>A</em> &rarr; <em>D</em> and budget 20, selecting the zero-workspace slower kernel for <em>C</em> keeps <em>A</em> resident, achieving <strong>verified cost 14 and peak 16</strong> (0 recomputes). By contrast, greedily forcing the fastest kernel for <em>C</em> (workspace 8) forces eviction and recomputation of <em>A</em>, raising cost to <strong>20 (+42.9%) and peak to 19</strong>. Across 192 enumerated graph-budget-policy instances (24 random DAGs of 3&ndash;8 nodes &times; 4 budgets &times; 2 policies), Dijkstra and the independent Bellman&ndash;Ford checker record <strong>0 disagreements</strong>. Finally, <code>synapse-verify</code> rejects <strong>10/10 adversarial witness mutations</strong>: forged peak claims, forged cost claims, tampered graph hashes, unregistered kernels, stale parameter versions, missing operands, illegal pinned-root eviction, undersized buffers, illegal buffer overlaps, and kernels failing PINN order-3 derivative contracts.
</p>

<figure>
  ${fig5}
  <figcaption><strong>Figure 5.</strong> Proof-carrying joint scheduling verification. (a) Five-node DAG illustrating coupling between skip-edge activation residency (A) and kernel workspace choice (C). (b) Joint planning achieves cost 14 and peak 16 without recomputation, versus cost 20 and peak 19 for fastest-kernel-first; both match Bellman&ndash;Ford exactly and pass <code>synapse-verify</code>.</figcaption>
</figure>

<h2>6 Physics-informed corrosion evaluation on open public ILI data</h2>
<p>
  To evaluate SynapseML on real industrial asset-integrity records rather than idealized curves alone, <code>synapse-corrosion</code> formulates pipeline wall-thickness evolution as a positive-rate hybrid differential equation:
</p>
<div class="eq-row">
  <div class="eq-body">
    <span class="frac"><span class="num">d<span class="math-i">h</span>(<span class="math-i">t</span>)</span><span class="den">d<span class="math-i">t</span></span></span> =
    &minus;<span class="math-i">CR</span><sub>phys</sub>(<span class="math-i">x</span>) exp(<span class="math-i">g</span><sub>&phi;</sub>(<span class="math-i">t</span>, <span class="math-i">x</span>)),
    &emsp; <span class="math-i">CR</span><sub>&theta;</sub> &gt; 0,
  </div>
  <div class="eq-num">(11)</div>
</div>
<p>
  where <em>CR</em><sub>phys</sub> is either a constant prior or a modified De Waard&ndash;Milliams CO<sub>2</sub> mechanistic baseline, and <em>g</em><sub>&phi;</sub> is a bounded neural log-rate correction trained jointly with a wall-thickness surrogate <em>h</em><sub>&theta;</sub>(<em>t</em>) under a composite loss fusing ILI/UT observations, ODE residual, initial thickness, and an explicit non-thickening monotonicity penalty ReLU(d<em>h</em>/d<em>t</em>)&sup2;.
</p>

<h3>6.1 Open public dataset and temporal holdout protocol</h3>
<p>
  We evaluate the solver on the open-access cross-country pipeline ILI dataset published by Yarveisy, Khan, and Abbassi (2021) on Mendeley Data (DOI: <code>10.17632/c2h2jf5c54.1</code>, CC BY 4.0) [18], containing 3,198,420 reported external corrosion features across four surveys (years 1, 3, 5, and 7, mapped to elapsed years 0, 2, 4, and 6). Per girth weld ID (<code>GWNUM</code>), minimum remaining wall thickness is derived by subtracting maximum reported defect depth from nominal wall thickness. Of 19,479 distinct weld IDs, 15,470 satisfy four-run completeness, constant nominal thickness, and joint-length stability (&le; 0.15 m). Thirty-two stratified midpoint joints are bundled in <code>crates/synapse-corrosion/data/ili.csv</code> without outcome-dependent filtering. For each joint, the first three readings (elapsed 0, 2, 4 years) train an independent model (prior 0.05 mm/yr, 12 collocation points, 150 Adam + 35 L-BFGS iterations), and the fourth reading (year 6) is held out strictly for scoring.
</p>

<h3>6.2 Honest empirical findings and diagnostic analysis</h3>
<p>
  Executing <code>synapse corrosion-eval</code> yields aggregate held-out errors of <strong>MAE = 0.43442 mm</strong> and <strong>RMSE = 0.55610 mm</strong> for the monotonic hybrid model, compared with <strong>MAE = 0.24125 mm</strong> and <strong>RMSE = 0.34001 mm</strong> for a simple carry-forward baseline (predicting <em>h</em>(6) = <em>h</em>(4)). Rather than concealing this negative aggregate comparison, Fig. 6 decomposes the error across all 32 joints and exposes the exact physical mechanism:
</p>
<ul>
  <li><strong>On joints exhibiting genuine physical thinning (<em>h</em>(6) &le; <em>h</em>(4)):</strong> The hybrid physics-ML model tracks metal loss closely, outperforming carry-forward substantially on actively corroding welds—for example, joint 5810 (observed 5.33 mm, hybrid 5.3275 mm, error <strong>&minus;0.0025 mm</strong> vs. carry-forward +0.35 mm), joint 10209 (error <strong>&minus;0.0121 mm</strong> vs. +0.20 mm), joint 8158 (error <strong>&minus;0.0397 mm</strong>), and joint 750 (error <strong>+0.0520 mm</strong> vs. +0.35 mm).</li>
  <li><strong>On joints exhibiting apparent wall thickening (<em>h</em>(6) &gt; <em>h</em>(4)):</strong> Because MFL tool sizing noise, reporting thresholds, and run-to-run feature re-grouping can cause derived joint minima to increase between runs (e.g., joint 13455 jumps from 4.03 to 4.83 mm; joint 14004 from 5.75 to 6.61 mm), enforcing d<em>h</em>/d<em>t</em> &le; 0 strictly prohibits upward jumps and produces large negative residuals (&minus;1.38 mm and &minus;1.21 mm) that dominate aggregate RMSE.</li>
</ul>
<p>
  This finding has direct scientific significance: coupling deterministic monotonic ODE constraints directly to raw uncalibrated ILI thickness proxies without an explicit observation-error latent state (as in Bayesian state-space corrosion models [15, 16]) penalizes physics-informed predictors whenever inspection noise exceeds true two-year metal loss.
</p>

<figure>
  ${fig6}
  <figcaption><strong>Figure 6.</strong> Held-out year-6 evaluation on 32 stratified pipeline girth welds from the open public ILI dataset of Yarveisy et al. (2021) [18]. (a) Per-joint absolute error comparing the monotonic hybrid model (blue) against carry-forward (amber), sorted by observed interval change h(6) &minus; h(4). (b) Signed hybrid error versus observed interval change: monotonic physics achieves near-zero error on thinning joints (teal, left) while deliberately refusing non-physical apparent thickening caused by inspection sizing noise (red, right).</figcaption>
</figure>

<h2>7 Reproducibility and interactive Synapse Studio</h2>
<p>
  Every numerical table and figure in this manuscript can be reproduced deterministically from the public GitHub repository without installing Python or Node.js using the compiled Rust CLI:
</p>
<pre class="code-block">cargo test --workspace --release
cargo run --release -p synapse-cli -- doctor
cargo run --release -p synapse-cli -- verify-ad
cargo run --release -p synapse-cli -- plan-demo
cargo run --release -p synapse-cli -- benchmark --name all
cargo run --release -p synapse-cli -- corrosion-eval
cargo run --release -p synapse-cli -- studio --port 7860</pre>
<p>
  The <code>studio</code> subcommand launches <code>synapse-studio</code>, an embedded multi-threaded pure-Rust HTTP/JSON server hosting an Arc-styled workspace GUI with six interactive views: <em>Overview</em>, a 4-step <em>Build predictor</em> wizard (domain &rarr; live differentiable equation parser &rarr; IC/BC/CSV observations &rarr; live training and coordinate prediction calculator), <em>PINN &amp; PDE solver</em>, <em>Memory &amp; planner</em>, <em>CNN-F1 trainer</em>, <em>Corrosion integrity</em>, and <em>Doctor &amp; AD checks</em>.
</p>

<h2>8 Limitations and outlook</h2>
<p>
  Five current limitations bound the claims of this v0.1.0 release: (i) all compiled kernels execute single-precision or double-precision arithmetic on CPU; discrete GPU execution (including legacy Pascal <code>sm_61</code> under CUDA 12.x) requires a dedicated hardware-conformance adapter; (ii) the exact bitmask Dijkstra oracle scales to DAG subgraphs of &le; 24 nodes, requiring hierarchical frontier partitioning and bounded beam search for large residual networks; (iii) PINN benchmarks currently target 1D/2D continuous smooth domains without weak-form or discontinuous shock-capturing formulations; (iv) the real-world ILI evaluation uses a single public pipeline cohort without fluid operating covariates or independent feature-identity adjudication; and (v) coupling latent measurement-noise variables <em>y</em><sub><em>i</em></sub> = <em>h</em>(<em>t</em><sub><em>i</em></sub>) + &epsilon;<sub><em>i</em></sub> into the hybrid corrosion loss is needed to handle non-monotonic inspection noise cleanly.
</p>

<h2>9 Conclusion</h2>
<p>
  SynapseML demonstrates that higher-order differentiable physics, proof-carrying memory-budgeted scheduling, and standalone deep learning can share a single zero-Python Rust architecture without sacrificing mathematical transparency. Mixed-mode <code>DiffJet2</code>-over-<code>Tape</code> differentiation attains machine-precision third-order mixed gradients (4.44&times;10<sup>&minus;16</sup> on VAL-03) and solves six canonical ODE, PDE, and inverse benchmarks accurately. Separating untrusted joint tile-and-checkpoint planning from an isolated verifier eliminates silent workspace overruns, reduces Conv2D workspace by 39.0&times; and 32-layer MLP activations by 3.00&times; with zero numerical drift, and blocks 10/10 adversarial witness mutations. Finally, transparent evaluation on 32 public pipeline ILI histories illustrates both the fidelity of physics constraints on thinning welds and the necessity of explicit observation-noise modeling on field inspection data.
</p>

<h2>Declarations</h2>
<p>
  <strong>Author contributions.</strong> Muhammad Nur Rizki Fadillah conceived the framework architecture, implemented and verified the Rust software, executed all computational benchmarks, and authored the manuscript.<br/>
  <strong>Data and code availability.</strong> All source code, conformance tests, CLI commands, and figure generation scripts are publicly available under MIT OR Apache-2.0 at <code>https://github.com/dead14/synapseML</code>. The external corrosion ILI cohort is redistributed under CC BY 4.0 from Yarveisy et al. (2021), Mendeley Data, DOI: <code>10.17632/c2h2jf5c54.1</code>.<br/>
  <strong>Competing interests.</strong> The author declares no competing financial or personal interests.
</p>

<div class="refs">
<h2>References</h2>
<ol>
  <li>M. Raissi, P. Perdikaris, G.E. Karniadakis, Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations, <em>Journal of Computational Physics</em> 378 (2019) 686&ndash;707. <span class="doi">doi:10.1016/j.jcp.2018.10.045</span>.</li>
  <li>G.E. Karniadakis, I.G. Kevrekidis, L. Lu, P. Perdikaris, S. Wang, L. Yang, Physics-informed machine learning, <em>Nature Reviews Physics</em> 3 (2021) 422&ndash;440. <span class="doi">doi:10.1038/s42254-021-00314-5</span>.</li>
  <li>L. Lu, X. Meng, Z. Mao, G.E. Karniadakis, DeepXDE: A deep learning library for solving differential equations, <em>SIAM Review</em> 63 (2021) 208&ndash;228. <span class="doi">doi:10.1137/19M1274067</span>.</li>
  <li>A. Paszke et al., PyTorch: An imperative style, high-performance deep learning library, <em>Advances in Neural Information Processing Systems</em> 32 (2019) 8024&ndash;8035.</li>
  <li>J. Bradbury et al., JAX: Composable transformations of Python+NumPy programs, GitHub repository (2018).</li>
  <li>Burn Contributors, Burn: Comprehensive dynamic deep learning framework in Rust, Project Architecture Documentation (2025).</li>
  <li>T. Chen, B. Xu, C. Zhang, C. Guestrin, Training deep nets with sublinear memory cost, arXiv:1604.06174 (2016).</li>
  <li>J. Lin, W.-M. Chen, H. Cai, C. Gan, S. Han, MCUNetV2: Memory-efficient patch-based inference for tiny deep learning, <em>NeurIPS</em> 34 (2021) 2346&ndash;2358.</li>
  <li>P. Jain et al., Checkmate: Breaking the memory wall with optimal tensor rematerialization, <em>Proceedings of Machine Learning and Systems (MLSys)</em> 2 (2020) 497&ndash;511.</li>
  <li>M. Kirisame et al., Dynamic tensor rematerialization, <em>International Conference on Learning Representations (ICLR)</em> (2021).</li>
  <li>B. Steiner, M. Elhoushi, J. Kahn, J. Hegarty, OLLA: Optimizing the lifetime and location of arrays to reduce the memory usage of neural networks, arXiv:2210.12924 (2022).</li>
  <li>Y. Zhang et al., Coop: Memory is not a commodity, <em>Advances in Neural Information Processing Systems (NeurIPS)</em> 36 (2023).</li>
  <li>X. Zhao et al., Rockmate: An efficient, fast, automatic and generic tool for re-materialization in PyTorch, <em>ICML</em> 202 (2023) 42018&ndash;42045.</li>
  <li>J. Gusak et al., HiRemate: Hierarchical rematerialization for large-scale neural networks, <em>ICML</em> 267 (2025).</li>
  <li>S. Zhang, W. Zhou, Bayesian dynamic linear model for growth of corrosion defects on energy pipelines, <em>Reliability Engineering &amp; System Safety</em> 128 (2014) 24&ndash;31. <span class="doi">doi:10.1016/j.ress.2014.04.001</span>.</li>
  <li>M.R. Dann, L. Huyse, The effect of inspection sizing uncertainty on the maximum corrosion growth in pipelines, <em>Structural Safety</em> 70 (2018) 71&ndash;81. <span class="doi">doi:10.1016/j.strusafe.2017.10.005</span>.</li>
  <li>G.C. Necula, Proof-carrying code, <em>Proceedings of the 24th ACM SIGPLAN-SIGACT Symposium on Principles of Programming Languages (POPL)</em> (1997) 106&ndash;119. <span class="doi">doi:10.1145/263699.263712</span>.</li>
  <li>R. Yarveisy, F. Khan, R. Abbassi, Dataset for: Cross-country pipeline inspection data analysis and testing of probabilistic degradation models, Mendeley Data V1 (2021). <span class="doi">doi:10.17632/c2h2jf5c54.1</span>.</li>
  <li>F. Verbeek et al., Luce: Formal memory preservation verification for machine code, SSRG Virginia Tech (2024).</li>
  <li>A. Griewank, A. Walther, <em>Evaluating Derivatives: Principles and Techniques of Algorithmic Differentiation</em>, 2nd ed., SIAM, Philadelphia (2008). <span class="doi">doi:10.1137/1.9780898717761</span>.</li>
  <li>C. De Waard, U. Lotz, D.E. Milliams, Predictive model for CO<sub>2</sub> corrosion engineering in wet natural gas pipelines, <em>Corrosion</em> 51 (1995) 883&ndash;891. <span class="doi">doi:10.5006/1.3293565</span>.</li>
  <li>T. Bastek, J. Denecke, J. Schmidt, Future directions for data-driven approaches in pipeline integrity management: Risk assessment, in-line inspection, and machine learning, <em>Reliability Engineering &amp; System Safety</em> (2026) 112300. <span class="doi">doi:10.1016/j.ress.2026.112300</span>.</li>
</ol>
</div>

</div>
</body>
</html>`;

fs.writeFileSync(path.join(outDir, 'SynapseML_Manuscript_Scopus.html'), html);
console.log('Wrote HTML manuscript:', path.join(outDir, 'SynapseML_Manuscript_Scopus.html'));
