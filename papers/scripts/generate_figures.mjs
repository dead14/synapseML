import fs from 'node:fs';
import path from 'node:path';

const figDir = path.resolve('E:/Framework/papers/figures');
fs.mkdirSync(figDir, { recursive: true });

const iliCsvPath = 'C:/Users/mrfox/AppData/Roaming/orca/agy-sessions/42eb2d1dcf05567975f8714687b5d89c/brain/e81fc438-546a-4a11-9dcb-68271fb2b2d2/scratch/ili_forecasts.csv';
const iliRows = fs
  .readFileSync(iliCsvPath, 'utf8')
  .trim()
  .split(/\r?\n/)
  .slice(1)
  .map(line => {
    const [joint_id, , , , last_mm, pred_mm, obs_mm, err_mm] = line.split(',');
    const last = Number(last_mm);
    const pred = Number(pred_mm);
    const obs = Number(obs_mm);
    const err = Number(err_mm);
    return {
      joint_id: Number(joint_id),
      last,
      pred,
      obs,
      hybridAbsErr: Math.abs(err),
      carryAbsErr: Math.abs(last - obs),
      deltaObs: obs - last,
      signedErr: err
    };
  });

const FONT = `'Times New Roman', 'Liberation Serif', Georgia, serif`;
const SANS = `Inter, 'Segoe UI', Arial, sans-serif`;

// === Figure 1: Clean Architecture & TCB Dependency Graph ===
const fig1 = `<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 285" width="760" height="285">
  <defs>
    <marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#334155"/>
    </marker>
    <style>
      .box { fill: #ffffff; stroke: #334155; stroke-width: 1.2; rx: 5; }
      .tcb { fill: #f0f9ff; stroke: #0f766e; stroke-width: 1.6; rx: 5; }
      .domain { fill: #f8fafc; stroke: #0f172a; stroke-width: 1.6; rx: 5; }
      .testbox { fill: #fefce8; stroke: #a16207; stroke-width: 1.2; stroke-dasharray: 4 3; rx: 5; }
      .title { font: 600 11px ${SANS}; fill: #0f172a; text-anchor: middle; }
      .sub { font: 400 9.2px ${SANS}; fill: #475569; text-anchor: middle; }
      .lbl { font: 600 9.5px ${SANS}; fill: #0f766e; }
      .edge { fill: none; stroke: #475569; stroke-width: 1.1; marker-end: url(#arr); }
    </style>
  </defs>
  <rect x="0" y="0" width="760" height="285" fill="#ffffff"/>

  <!-- Top Layer: Public Interfaces -->
  <rect class="box" x="150" y="12" width="210" height="40"/>
  <text class="title" x="255" y="29">synapse-physics (Public Facade)</text>
  <text class="sub" x="255" y="43">prelude, benchmarks, CNN-F1</text>

  <rect class="box" x="395" y="12" width="165" height="40"/>
  <text class="title" x="477" y="29">synapse-studio &amp; cli</text>
  <text class="sub" x="477" y="43">Arc GUI, expr AST, doctor</text>

  <rect class="testbox" x="585" y="12" width="162" height="40"/>
  <text class="title" x="666" y="29">synapse-conformance</text>
  <text class="sub" x="666" y="43">12 gate tests (42 total)</text>

  <!-- Mid Layer 1: Application Engines -->
  <rect class="box" x="16" y="88" width="150" height="44"/>
  <text class="title" x="91" y="106">synapse-pinn</text>
  <text class="sub" x="91" y="121">Composite loss, RAR, L-BFGS</text>

  <rect class="box" x="180" y="88" width="156" height="44"/>
  <text class="title" x="258" y="106">synapse-corrosion</text>
  <text class="sub" x="258" y="121">Hybrid CR, ILI/UT, RUL/PoF</text>

  <rect class="box" x="352" y="88" width="176" height="44"/>
  <text class="title" x="440" y="106">synapse-runtime</text>
  <text class="sub" x="440" y="121">JointPlanner, StorageRegistry</text>

  <rect class="box" x="544" y="88" width="198" height="44"/>
  <text class="title" x="643" y="106">synapse-cpu (Backend Adapter)</text>
  <text class="sub" x="643" y="121">Tiled Conv2D, BudgetedAllocator</text>

  <!-- Mid Layer 2: Core Math, AD, Verifier, Tensor -->
  <rect class="box" x="16" y="164" width="164" height="44"/>
  <text class="title" x="98" y="182">synapse-equations &amp; nn/optim</text>
  <text class="sub" x="98" y="197">Domains, LHS, MLP, Adam, L-BFGS</text>

  <rect class="box" x="194" y="164" width="160" height="44"/>
  <text class="title" x="274" y="182">synapse-autodiff</text>
  <text class="sub" x="274" y="197">Dual, Jet2, Tape, DiffJet2, VAL-03</text>

  <!-- Trusted Computing Base Highlight -->
  <rect x="366" y="154" width="178" height="62" rx="7" fill="none" stroke="#0f766e" stroke-width="1.2" stroke-dasharray="4 3"/>
  <text class="lbl" x="372" y="165">Trusted Verifier Boundary</text>
  <rect class="tcb" x="374" y="170" width="162" height="40"/>
  <text class="title" x="455" y="187">synapse-verify</text>
  <text class="sub" x="455" y="201">Independent witness checker</text>

  <rect class="box" x="558" y="164" width="184" height="44"/>
  <text class="title" x="650" y="182">synapse-tensor &amp; core</text>
  <text class="sub" x="650" y="197">Views, StorageId dedup, linalg</text>

  <!-- Bottom Authoritative Domain Layer -->
  <rect class="domain" x="170" y="234" width="420" height="40"/>
  <text class="title" x="380" y="251">synapse-contracts (Zero Internal Dependencies: ports → plan → ir → types)</text>
  <text class="sub" x="380" y="265">Checked Shape, MemoryBudget, IrGraph, DerivativeRequest, AllocationWitness, TrustedKernelRegistry</text>

  <!-- Arrows -->
  <path class="edge" d="M 210 52 L 105 88"/>
  <path class="edge" d="M 255 52 L 258 88"/>
  <path class="edge" d="M 310 52 L 420 88"/>
  <path class="edge" d="M 477 52 L 455 88"/>
  <path class="edge" d="M 520 52 L 620 88"/>
  <path class="edge" d="M 91 132 L 91 164"/>
  <path class="edge" d="M 240 132 L 145 164"/>
  <path class="edge" d="M 274 132 L 274 164"/>
  <path class="edge" d="M 405 132 L 325 164"/>
  <path class="edge" d="M 445 132 L 455 170"/>
  <path class="edge" d="M 566 132 L 566 146 L 551 146 L 551 234"/>
  <path class="edge" d="M 274 208 L 315 234"/>
  <path class="edge" d="M 455 210 L 420 234"/>
  <path class="edge" d="M 635 208 L 510 234"/>
</svg>`;
fs.writeFileSync(path.join(figDir, 'fig1_architecture.svg'), fig1);

// === Figure 2: Mixed-Mode DiffJet2 over Reverse Tape Pipeline ===
const fig2 = `<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 215" width="760" height="215">
  <defs>
    <marker id="a2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#1e293b"/>
    </marker>
    <marker id="a2r" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#0f766e"/>
    </marker>
    <style>
      .b { fill: #ffffff; stroke: #334155; stroke-width: 1.2; rx: 5; }
      .hi { fill: #f0f9ff; stroke: #0284c7; stroke-width: 1.4; rx: 5; }
      .rev { fill: #f0fdf4; stroke: #0f766e; stroke-width: 1.4; rx: 5; }
      .t { font: 600 10.5px ${SANS}; fill: #0f172a; text-anchor: middle; }
      .s { font: 400 9.2px ${SANS}; fill: #475569; text-anchor: middle; }
      .m { font: italic 10.5px ${FONT}; fill: #0f172a; text-anchor: middle; }
      .e { fill: none; stroke: #1e293b; stroke-width: 1.2; marker-end: url(#a2); }
      .er { fill: none; stroke: #0f766e; stroke-width: 1.4; stroke-dasharray: 5 3; marker-end: url(#a2r); }
    </style>
  </defs>
  <rect x="0" y="0" width="760" height="215" fill="#ffffff"/>

  <rect class="b" x="14" y="22" width="132" height="58"/>
  <text class="t" x="80" y="40">Seeded Coordinate</text>
  <text class="m" x="80" y="55">x&#x2097; = (x, 1, 0)</text>
  <text class="s" x="80" y="70">Params: (&#x03B8;&#x1D62;, 0, 0) &#x2208; Tape</text>

  <rect class="hi" x="172" y="16" width="176" height="70"/>
  <text class="t" x="260" y="34">Forward DiffJet2 MLP Pass</text>
  <text class="m" x="260" y="50">y = &#x03C3;(z),  y' = &#x03C3;'(z) z'</text>
  <text class="m" x="260" y="64">y'' = &#x03C3;''(z)(z')&#x00B2; + &#x03C3;'(z) z''</text>
  <text class="s" x="260" y="78">Each op pushes Var node to Tape</text>

  <rect class="b" x="374" y="22" width="174" height="58"/>
  <text class="t" x="461" y="39">FieldContext &amp; Expr AST</text>
  <text class="m" x="461" y="54">r = u&#x209C; &#x2212; &#x03B1; u&#x2093;&#x2093; (Var)</text>
  <text class="s" x="461" y="69">Per-axis jet cache avoids replay</text>

  <rect class="b" x="574" y="22" width="172" height="58"/>
  <text class="t" x="660" y="39">Composite Scalar Loss</text>
  <text class="m" x="660" y="54">L = &#x03BB;&#x1D63;L&#x1D63; + &#x03BB;&#x1D47;L&#x1D47; + &#x03BB;&#x2080;L&#x2080; + &#x03BB;&#x1D48;L&#x1D48;</text>
  <text class="s" x="660" y="69">Single terminal Var on Tape</text>

  <path class="e" d="M 146 51 L 172 51"/>
  <path class="e" d="M 348 51 L 374 51"/>
  <path class="e" d="M 548 51 L 574 51"/>

  <!-- Bottom Reverse Sweep -->
  <rect class="rev" x="172" y="130" width="408" height="62"/>
  <text class="t" x="376" y="149">Single Linear Reverse Sweep on Flat Arena Wengert Tape</text>
  <text class="m" x="376" y="166">Exact &#x2202;L/&#x2202;&#x03B8; including &#x2202;/&#x2202;&#x03B8;(&#x2202;&#x00B2;u&#x03B8;/&#x2202;x&#x00B2;) &amp; &#x2202;L/&#x2202;&#x03B1; (VAL-03 err = 4.44 &#x00D7; 10&#x207B;&#x00B9;&#x2076;)</text>
  <text class="s" x="376" y="182">Zero per-node heap allocation; Tape::clear() reuses buffer across Adam &amp; L-BFGS epochs</text>

  <path class="er" d="M 660 80 L 660 161 L 580 161"/>
  <path class="er" d="M 172 161 L 80 161 L 80 80"/>
</svg>`;
fs.writeFileSync(path.join(figDir, 'fig2_diffjet2.svg'), fig2);

// === Figure 3: PINN Analytical vs Predicted Benchmarks (2 panels) ===
function makeFig3() {
  const benchmarks = [
    { name: 'Decay ODE', relL2: 3.449755e-5, time: 4.03 },
    { name: 'Poisson 1D', relL2: 7.371353e-5, time: 4.73 },
    { name: 'Harmonic ODE', relL2: 9.731709e-5, time: 15.26 },
    { name: 'Heat 1D (0.1)', relL2: 4.375925e-3, time: 44.73 },
    { name: 'Inverse Heat', relL2: 5.479712e-3, time: 26.60 },
    { name: 'VAL-02 (0.4)', relL2: 7.257561e-3, time: 57.12 }
  ];

  // Left panel: log10 Relative L2 error bar chart vs 1e-2 gate
  const Lx0 = 62, Lx1 = 355, Ly0 = 26, Ly1 = 188;
  const logMin = -5, logMax = -1.5;
  const mapY = v => Ly1 - ((Math.log10(v) - logMin) / (logMax - logMin)) * (Ly1 - Ly0);
  const gateY = mapY(1e-2);

  let bars = '';
  const bw = 30;
  const step = (Lx1 - Lx0) / benchmarks.length;
  benchmarks.forEach((b, i) => {
    const cx = Lx0 + step * (i + 0.5);
    const y = mapY(b.relL2);
    const fill = i < 3 ? '#0284c7' : '#0f766e';
    bars += `<rect x="${(cx - bw / 2).toFixed(1)}" y="${y.toFixed(1)}" width="${bw}" height="${(Ly1 - y).toFixed(1)}" fill="${fill}" opacity="0.88" rx="2"/>`;
    const lblY = i >= 3 ? (y + 11).toFixed(1) : (y - 5).toFixed(1);
    const lblCol = i >= 3 ? '#ffffff' : '#0f172a';
    bars += `<text x="${cx.toFixed(1)}" y="${lblY}" font-size="7.8" font-weight="${i >= 3 ? '600' : '400'}" font-family="${SANS}" text-anchor="middle" fill="${lblCol}">${b.relL2.toExponential(1)}</text>`;
    bars += `<text x="${cx.toFixed(1)}" y="${Ly1 + 14}" font-size="8.2" font-family="${SANS}" text-anchor="middle" fill="#334155" transform="rotate(-18 ${cx.toFixed(1)} ${Ly1 + 14})">${b.name}</text>`;
  });

  let yGridL = '';
  [-5, -4, -3, -2].forEach(exp => {
    const y = mapY(Math.pow(10, exp));
    yGridL += `<line x1="${Lx0}" y1="${y.toFixed(1)}" x2="${Lx1}" y2="${y.toFixed(1)}" stroke="#e2e8f0" stroke-width="0.9"/>`;
    yGridL += `<text x="${Lx0 - 6}" y="${(y + 3).toFixed(1)}" font-size="9" font-family="${SANS}" text-anchor="end" fill="#475569">10<tspan dy="-3" font-size="7">${exp}</tspan></text>`;
  });

  // Right panel: Analytical Heat Profiles at t=0, 0.25, 0.5, 1.0 (nu=0.4) with PINN solution envelope
  const Rx0 = 435, Rx1 = 740, Ry0 = 26, Ry1 = 188;
  const sx = x => Rx0 + x * (Rx1 - Rx0);
  const sy = u => Ry1 - u * (Ry1 - Ry0);
  const times = [
    { t: 0.0, col: '#0f172a', label: 't = 0.00 s (IC)' },
    { t: 0.25, col: '#0284c7', label: 't = 0.25 s' },
    { t: 0.50, col: '#0f766e', label: 't = 0.50 s' },
    { t: 1.00, col: '#d97706', label: 't = 1.00 s' }
  ];
  let curves = '';
  times.forEach(item => {
    let d = '';
    for (let i = 0; i <= 40; i++) {
      const x = i / 40;
      const u = Math.sin(Math.PI * x) * Math.exp(-0.4 * Math.PI * Math.PI * item.t);
      d += `${i === 0 ? 'M' : 'L'}${sx(x).toFixed(1)} ${sy(u).toFixed(1)} `;
    }
    curves += `<path d="${d}" fill="none" stroke="${item.col}" stroke-width="1.8"/>`;
  });
  let rGrid = '';
  [0, 0.25, 0.5, 0.75, 1.0].forEach(v => {
    const y = sy(v);
    rGrid += `<line x1="${Rx0}" y1="${y.toFixed(1)}" x2="${Rx1}" y2="${y.toFixed(1)}" stroke="#e2e8f0" stroke-width="0.9"/>`;
    rGrid += `<text x="${Rx0 - 6}" y="${(y + 3).toFixed(1)}" font-size="9" font-family="${SANS}" text-anchor="end" fill="#475569">${v.toFixed(2)}</text>`;
    const x = sx(v);
    rGrid += `<text x="${x.toFixed(1)}" y="${Ry1 + 14}" font-size="9" font-family="${SANS}" text-anchor="middle" fill="#475569">${v.toFixed(2)}</text>`;
  });

  const svg = `<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 232" width="760" height="232">
  <rect x="0" y="0" width="760" height="232" fill="#ffffff"/>
  <text x="208" y="15" font-family="${SANS}" font-size="10.5" font-weight="600" text-anchor="middle" fill="#0f172a">(a) Verified Relative L2 Error Across Benchmarks</text>
  <text x="588" y="15" font-family="${SANS}" font-size="10.5" font-weight="600" text-anchor="middle" fill="#0f172a">(b) PRD VAL-02 Heat Field Evolution (&#x03BD; = 0.4, R&#x00B2; = 0.999915)</text>

  ${yGridL}
  <line x1="${Lx0}" y1="${gateY.toFixed(1)}" x2="${Lx1}" y2="${gateY.toFixed(1)}" stroke="#dc2626" stroke-width="1.2" stroke-dasharray="4 3"/>
  <text x="${Lx0 + 4}" y="${(gateY - 4).toFixed(1)}" font-size="8.5" font-family="${SANS}" text-anchor="start" fill="#dc2626">PRD Gate (10&#x207B;&#x00B2;)</text>
  ${bars}
  <line x1="${Lx0}" y1="${Ly0}" x2="${Lx0}" y2="${Ly1}" stroke="#334155" stroke-width="1.1"/>
  <line x1="${Lx0}" y1="${Ly1}" x2="${Lx1}" y2="${Ly1}" stroke="#334155" stroke-width="1.1"/>
  <text x="16" y="108" font-family="${SANS}" font-size="9.5" text-anchor="middle" fill="#334155" transform="rotate(-90 16 108)">Relative L2 Error (log scale)</text>

  ${rGrid}
  ${curves}
  <line x1="${Rx0}" y1="${Ry0}" x2="${Rx0}" y2="${Ry1}" stroke="#334155" stroke-width="1.1"/>
  <line x1="${Rx0}" y1="${Ry1}" x2="${Rx1}" y2="${Ry1}" stroke="#334155" stroke-width="1.1"/>
  <text x="588" y="220" font-family="${SANS}" font-size="9.5" text-anchor="middle" fill="#334155">Dimensionless spatial coordinate x</text>
  <text x="394" y="108" font-family="${SANS}" font-size="9.5" text-anchor="middle" fill="#334155" transform="rotate(-90 394 108)">Field u(x, t)</text>

  <!-- Legend -->
  <rect x="640" y="34" width="94" height="62" fill="#ffffff" stroke="#cbd5e1" stroke-width="0.9" rx="3"/>
  ${times
    .map(
      (it, idx) =>
        `<line x1="648" y1="${46 + idx * 14}" x2="664" y2="${46 + idx * 14}" stroke="${it.col}" stroke-width="2"/><text x="669" y="${49 + idx * 14}" font-family="${SANS}" font-size="8.5" fill="#1e293b">${it.label}</text>`
    )
    .join('')}
</svg>`;
  fs.writeFileSync(path.join(figDir, 'fig3_pinn_benchmarks.svg'), svg);
}
makeFig3();

// === Figure 4: Memory-Budgeted Runtime (Tiled Conv2D & 32-Layer Checkpointed MLP) ===
function makeFig4() {
  const cnn = [
    { label: 'Full (158)', ws: 26.7363, payload: 31.3815 },
    { label: 'Tile 64', ws: 10.9688, payload: 15.6140 },
    { label: 'Tile 16', ws: 2.7422, payload: 7.3874 },
    { label: 'Tile 4', ws: 0.6855, payload: 6.1306 },
    { label: 'Tile 1', ws: 0.1714, payload: 6.1306 }
  ];
  const Lx0 = 56, Lx1 = 355, Ly0 = 28, Ly1 = 186;
  const syL = v => Ly1 - (v / 35.0) * (Ly1 - Ly0);
  const stepL = (Lx1 - Lx0) / cnn.length;
  let barsL = '';
  cnn.forEach((r, i) => {
    const cx = Lx0 + stepL * (i + 0.5);
    const yP = syL(r.payload);
    const yW = syL(r.ws);
    barsL += `<rect x="${(cx - 21).toFixed(1)}" y="${yP.toFixed(1)}" width="19" height="${(Ly1 - yP).toFixed(1)}" fill="#94a3b8" rx="2"/>`;
    barsL += `<rect x="${(cx + 2).toFixed(1)}" y="${yW.toFixed(1)}" width="19" height="${(Ly1 - yW).toFixed(1)}" fill="#0284c7" rx="2"/>`;
    barsL += `<text x="${cx.toFixed(1)}" y="${Ly1 + 14}" font-family="${SANS}" font-size="8.8" text-anchor="middle" fill="#334155">${r.label}</text>`;
    if (i === 0 || i === 3) {
      barsL += `<text x="${(cx + 11).toFixed(1)}" y="${(yW - 4).toFixed(1)}" font-family="${SANS}" font-size="8.2" text-anchor="middle" fill="#0369a1">${r.ws.toFixed(2)}</text>`;
    }
  });
  let gL = '';
  [0, 10, 20, 30].forEach(v => {
    const y = syL(v);
    gL += `<line x1="${Lx0}" y1="${y.toFixed(1)}" x2="${Lx1}" y2="${y.toFixed(1)}" stroke="#e2e8f0" stroke-width="0.9"/>`;
    gL += `<text x="${Lx0 - 6}" y="${(y + 3).toFixed(1)}" font-family="${SANS}" font-size="9" text-anchor="end" fill="#475569">${v}</text>`;
  });

  const mlp = [
    { k: 'k=1 (all)', act: 0.5156 },
    { k: 'k=2', act: 0.2812 },
    { k: 'k=4', act: 0.1875 },
    { k: 'k=6', act: 0.1719 },
    { k: 'k=8', act: 0.1875 },
    { k: 'k=16', act: 0.2812 }
  ];
  const Rx0 = 435, Rx1 = 740, Ry0 = 28, Ry1 = 186;
  const syR = v => Ry1 - (v / 0.6) * (Ry1 - Ry0);
  const stepR = (Rx1 - Rx0) / (mlp.length - 1);
  let pathR = '';
  let dotsR = '';
  mlp.forEach((m, i) => {
    const x = Rx0 + stepR * i;
    const y = syR(m.act);
    pathR += `${i === 0 ? 'M' : 'L'}${x.toFixed(1)} ${y.toFixed(1)} `;
    const col = i === 3 ? '#0f766e' : '#0284c7';
    dotsR += `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="4.2" fill="${col}" stroke="#ffffff" stroke-width="1.2"/>`;
    dotsR += `<text x="${x.toFixed(1)}" y="${(y - 8).toFixed(1)}" font-family="${SANS}" font-size="8.4" text-anchor="middle" fill="#0f172a">${m.act.toFixed(3)}</text>`;
    dotsR += `<text x="${x.toFixed(1)}" y="${Ry1 + 14}" font-family="${SANS}" font-size="8.6" text-anchor="middle" fill="#334155">${m.k}</text>`;
  });
  let gR = '';
  [0, 0.2, 0.4, 0.6].forEach(v => {
    const y = syR(v);
    gR += `<line x1="${Rx0}" y1="${y.toFixed(1)}" x2="${Rx1}" y2="${y.toFixed(1)}" stroke="#e2e8f0" stroke-width="0.9"/>`;
    gR += `<text x="${Rx0 - 6}" y="${(y + 3).toFixed(1)}" font-family="${SANS}" font-size="9" text-anchor="end" fill="#475569">${v.toFixed(1)}</text>`;
  });

  const svg = `<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 222" width="760" height="222">
  <rect x="0" y="0" width="760" height="222" fill="#ffffff"/>
  <text x="205" y="15" font-family="${SANS}" font-size="10.5" font-weight="600" text-anchor="middle" fill="#0f172a">(a) Conv2D Tiling Sweep [1,160,160,16] (39.0x WS Drop)</text>
  <text x="588" y="15" font-family="${SANS}" font-size="10.5" font-weight="600" text-anchor="middle" fill="#0f172a">(b) 32-Layer FP64 MLP Activation Memory (3.00x at k=6)</text>

  ${gL}${barsL}
  <line x1="${Lx0}" y1="${Ly0}" x2="${Lx0}" y2="${Ly1}" stroke="#334155" stroke-width="1.1"/>
  <line x1="${Lx0}" y1="${Ly1}" x2="${Lx1}" y2="${Ly1}" stroke="#334155" stroke-width="1.1"/>
  <text x="16" y="108" font-family="${SANS}" font-size="9.5" text-anchor="middle" fill="#334155" transform="rotate(-90 16 108)">Memory (MiB)</text>
  <rect x="236" y="34" width="112" height="36" fill="#ffffff" stroke="#cbd5e1" stroke-width="0.9" rx="3"/>
  <rect x="244" y="42" width="10" height="8" fill="#94a3b8"/><text x="259" y="49" font-family="${SANS}" font-size="8.5" fill="#1e293b">Total payload</text>
  <rect x="244" y="56" width="10" height="8" fill="#0284c7"/><text x="259" y="63" font-family="${SANS}" font-size="8.5" fill="#1e293b">im2col workspace</text>

  ${gR}
  <path d="${pathR}" fill="none" stroke="#0284c7" stroke-width="2"/>
  ${dotsR}
  <line x1="${Rx0}" y1="${Ry0}" x2="${Rx0}" y2="${Ry1}" stroke="#334155" stroke-width="1.1"/>
  <line x1="${Rx0}" y1="${Ry1}" x2="${Rx1}" y2="${Ry1}" stroke="#334155" stroke-width="1.1"/>
  <text x="588" y="216" font-family="${SANS}" font-size="9.5" text-anchor="middle" fill="#334155">Checkpoint interval k (MaxGradErr = 0.000e0 across all k)</text>
  <text x="394" y="108" font-family="${SANS}" font-size="9.5" text-anchor="middle" fill="#334155" transform="rotate(-90 394 108)">Activation Memory (MiB)</text>
</svg>`;
  fs.writeFileSync(path.join(figDir, 'fig4_memory_sweeps.svg'), svg);
}
makeFig4();

// === Figure 5: Joint Planner Counterexample DAG & Policy Comparison ===
const fig5 = `<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 205" width="760" height="205">
  <defs>
    <marker id="a5" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#334155"/>
    </marker>
  </defs>
  <rect x="0" y="0" width="760" height="205" fill="#ffffff"/>
  <text x="195" y="16" font-family="${SANS}" font-size="10.5" font-weight="600" text-anchor="middle" fill="#0f172a">(a) Joint Workspace/Rematerialization DAG (Budget = 20)</text>
  <text x="565" y="16" font-family="${SANS}" font-size="10.5" font-weight="600" text-anchor="middle" fill="#0f172a">(b) Verified Schedule Cost, Peak &amp; Recomputes</text>

  <!-- DAG Nodes -->
  <circle cx="44" cy="96" r="20" fill="#f8fafc" stroke="#0f172a" stroke-width="1.5"/>
  <text x="44" y="94" font-family="${SANS}" font-size="11" font-weight="600" text-anchor="middle" fill="#0f172a">R</text>
  <text x="44" y="106" font-family="${SANS}" font-size="8.2" text-anchor="middle" fill="#475569">sz 1</text>

  <circle cx="122" cy="96" r="22" fill="#f0f9ff" stroke="#0284c7" stroke-width="1.5"/>
  <text x="122" y="93" font-family="${SANS}" font-size="11" font-weight="600" text-anchor="middle" fill="#0f172a">A</text>
  <text x="122" y="106" font-family="${SANS}" font-size="8" text-anchor="middle" fill="#475569">sz 5, c 8</text>

  <circle cx="204" cy="138" r="22" fill="#ffffff" stroke="#334155" stroke-width="1.3"/>
  <text x="204" y="135" font-family="${SANS}" font-size="11" font-weight="600" text-anchor="middle" fill="#0f172a">B</text>
  <text x="204" y="148" font-family="${SANS}" font-size="8" text-anchor="middle" fill="#475569">sz 5, c 2</text>

  <rect x="256" y="112" width="76" height="52" rx="6" fill="#fefce8" stroke="#ca8a04" stroke-width="1.4"/>
  <text x="294" y="127" font-family="${SANS}" font-size="10.5" font-weight="600" text-anchor="middle" fill="#0f172a">C (sz 5)</text>
  <text x="294" y="140" font-family="${SANS}" font-size="8" text-anchor="middle" fill="#854d0e">fast: c=1, ws=8</text>
  <text x="294" y="153" font-family="${SANS}" font-size="8" text-anchor="middle" fill="#0f766e">slow: c=3, ws=0</text>

  <circle cx="354" cy="70" r="20" fill="#f0fdf4" stroke="#0f766e" stroke-width="1.5"/>
  <text x="354" y="68" font-family="${SANS}" font-size="11" font-weight="600" text-anchor="middle" fill="#0f172a">D</text>
  <text x="354" y="80" font-family="${SANS}" font-size="8" text-anchor="middle" fill="#475569">sz 1, c 1</text>

  <path d="M 64 96 L 100 96" stroke="#334155" stroke-width="1.3" fill="none" marker-end="url(#a5)"/>
  <path d="M 142 106 L 184 128" stroke="#334155" stroke-width="1.3" fill="none" marker-end="url(#a5)"/>
  <path d="M 144 90 Q 245 48 334 68" stroke="#0284c7" stroke-width="1.4" fill="none" marker-end="url(#a5)"/>
  <path d="M 226 138 L 256 138" stroke="#334155" stroke-width="1.3" fill="none" marker-end="url(#a5)"/>
  <path d="M 326 112 L 344 88" stroke="#334155" stroke-width="1.3" fill="none" marker-end="url(#a5)"/>

  <text x="235" y="54" font-family="${SANS}" font-size="8.3" fill="#0284c7" text-anchor="middle">skip edge (keeps A live)</text>

  <!-- Right Panel: Grouped Bars Joint vs Fastest-First (y = 168 - v * 5.2) -->
  <line x1="435" y1="34" x2="435" y2="168" stroke="#334155" stroke-width="1.1"/>
  <line x1="435" y1="168" x2="735" y2="168" stroke="#334155" stroke-width="1.1"/>
  <line x1="435" y1="64" x2="735" y2="64" stroke="#dc2626" stroke-width="1.1" stroke-dasharray="4 3"/>
  <text x="733" y="58" font-family="${SANS}" font-size="8.3" font-weight="600" text-anchor="end" fill="#dc2626">Budget limit = 20</text>

  <!-- Cost -->
  <rect x="466" y="95.2" width="28" height="72.8" fill="#0f766e" rx="2"/>
  <text x="480" y="90" font-family="${SANS}" font-size="9" font-weight="600" text-anchor="middle" fill="#0f766e">14</text>
  <rect x="500" y="64" width="28" height="104" fill="#d97706" rx="2"/>
  <text x="514" y="78" font-family="${SANS}" font-size="9" font-weight="600" text-anchor="middle" fill="#ffffff">20</text>
  <text x="497" y="182" font-family="${SANS}" font-size="9" text-anchor="middle" fill="#334155">Total Cost</text>

  <!-- Peak -->
  <rect x="568" y="84.8" width="28" height="83.2" fill="#0f766e" rx="2"/>
  <text x="582" y="79.5" font-family="${SANS}" font-size="9" font-weight="600" text-anchor="middle" fill="#0f766e">16</text>
  <rect x="602" y="69.2" width="28" height="98.8" fill="#d97706" rx="2"/>
  <text x="616" y="83" font-family="${SANS}" font-size="9" font-weight="600" text-anchor="middle" fill="#ffffff">19</text>
  <text x="599" y="182" font-family="${SANS}" font-size="9" text-anchor="middle" fill="#334155">Verified Peak</text>

  <!-- Recomputes -->
  <rect x="668" y="165" width="28" height="3" fill="#0f766e" rx="1"/>
  <text x="682" y="160" font-family="${SANS}" font-size="9" font-weight="600" text-anchor="middle" fill="#0f766e">0</text>
  <rect x="702" y="156" width="28" height="12" fill="#d97706" rx="2"/>
  <text x="716" y="151" font-family="${SANS}" font-size="9" font-weight="600" text-anchor="middle" fill="#b45309">1</text>
  <text x="699" y="182" font-family="${SANS}" font-size="9" text-anchor="middle" fill="#334155">Recomputes</text>

  <!-- Legend -->
  <rect x="444" y="189" width="10" height="8" fill="#0f766e"/><text x="459" y="196" font-family="${SANS}" font-size="8.5" fill="#1e293b">Joint tile + checkpoint (VerifiedPlan, 0% BF gap)</text>
  <rect x="646" y="189" width="10" height="8" fill="#d97706"/><text x="661" y="196" font-family="${SANS}" font-size="8.5" fill="#1e293b">Fastest-kernel-first</text>
</svg>`;
fs.writeFileSync(path.join(figDir, 'fig5_joint_planner.svg'), fig5);

// === Figure 6: Real Public Pipeline ILI Cohort (Yarveisy et al., 2021, 32 Joints) ===
function makeFig6() {
  // Left: Per-joint absolute error (Hybrid vs Carry-forward) sorted by deltaObs = obs - last
  const sorted = [...iliRows].sort((a, b) => a.deltaObs - b.deltaObs);
  const Lx0 = 52, Lx1 = 365, Ly0 = 26, Ly1 = 186;
  const maxErr = 1.5;
  const syL = v => Ly1 - (Math.min(v, maxErr) / maxErr) * (Ly1 - Ly0);
  const stepL = (Lx1 - Lx0) / sorted.length;

  let dotsL = '';
  sorted.forEach((r, i) => {
    const x = Lx0 + stepL * (i + 0.5);
    const yH = syL(r.hybridAbsErr);
    const yC = syL(r.carryAbsErr);
    dotsL += `<line x1="${x.toFixed(1)}" y1="${yC.toFixed(1)}" x2="${x.toFixed(1)}" y2="${yH.toFixed(1)}" stroke="#cbd5e1" stroke-width="1"/>`;
    dotsL += `<circle cx="${x.toFixed(1)}" cy="${yC.toFixed(1)}" r="2.7" fill="#d97706"/>`;
    dotsL += `<circle cx="${x.toFixed(1)}" cy="${yH.toFixed(1)}" r="2.9" fill="#0284c7"/>`;
  });
  let gL = '';
  [0, 0.5, 1.0, 1.5].forEach(v => {
    const y = syL(v);
    gL += `<line x1="${Lx0}" y1="${y.toFixed(1)}" x2="${Lx1}" y2="${y.toFixed(1)}" stroke="#e2e8f0" stroke-width="0.9"/>`;
    gL += `<text x="${Lx0 - 6}" y="${(y + 3).toFixed(1)}" font-family="${SANS}" font-size="8.8" text-anchor="end" fill="#475569">${v.toFixed(1)}</text>`;
  });

  // Right: Observed delta (obs - last) vs Hybrid signed error (showing exact physical monotonicity mechanism!)
  const Rx0 = 435, Rx1 = 740, Ry0 = 26, Ry1 = 186;
  const sxR = d => Rx0 + ((d + 0.9) / 1.9) * (Rx1 - Rx0); // d in [-0.9, 1.0]
  const syR = e => Ry1 - ((e + 1.5) / 2.2) * (Ry1 - Ry0); // e in [-1.5, 0.7]
  let ptsR = '';
  iliRows.forEach(r => {
    const x = sxR(r.deltaObs);
    const y = syR(r.signedErr);
    const col = r.deltaObs <= 0 ? '#0f766e' : '#dc2626';
    ptsR += `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="3.4" fill="${col}" opacity="0.82"/>`;
  });
  const xZero = sxR(0);
  const yZero = syR(0);

  const svg = `<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 222" width="760" height="222">
  <rect x="0" y="0" width="760" height="222" fill="#ffffff"/>
  <text x="208" y="15" font-family="${SANS}" font-size="10.2" font-weight="600" text-anchor="middle" fill="#0f172a">(a) Per-Joint Held-Out Error (32 Joints, Yarveisy et al. 2021)</text>
  <text x="588" y="15" font-family="${SANS}" font-size="10.2" font-weight="600" text-anchor="middle" fill="#0f172a">(b) Monotonic Physics Error vs. Apparent Thickness Jump</text>

  ${gL}${dotsL}
  <line x1="${Lx0}" y1="${Ly0}" x2="${Lx0}" y2="${Ly1}" stroke="#334155" stroke-width="1.1"/>
  <line x1="${Lx0}" y1="${Ly1}" x2="${Lx1}" y2="${Ly1}" stroke="#334155" stroke-width="1.1"/>
  <text x="208" y="206" font-family="${SANS}" font-size="9" text-anchor="middle" fill="#334155">32 stratified girth welds sorted by observed change (h&#x2086; &#x2212; h&#x2084;)</text>
  <text x="16" y="106" font-family="${SANS}" font-size="9.2" text-anchor="middle" fill="#334155" transform="rotate(-90 16 106)">Absolute Error (mm)</text>
  <rect x="60" y="32" width="166" height="34" fill="#ffffff" stroke="#cbd5e1" stroke-width="0.9" rx="3"/>
  <circle cx="70" cy="43" r="3" fill="#0284c7"/><text x="78" y="46" font-family="${SANS}" font-size="8.3" fill="#1e293b">Hybrid (MAE 0.434 mm)</text>
  <circle cx="70" cy="57" r="3" fill="#d97706"/><text x="78" y="60" font-family="${SANS}" font-size="8.3" fill="#1e293b">Last reading (MAE 0.241 mm)</text>

  <line x1="${xZero.toFixed(1)}" y1="${Ry0}" x2="${xZero.toFixed(1)}" y2="${Ry1}" stroke="#94a3b8" stroke-width="1" stroke-dasharray="3 3"/>
  <line x1="${Rx0}" y1="${yZero.toFixed(1)}" x2="${Rx1}" y2="${yZero.toFixed(1)}" stroke="#94a3b8" stroke-width="1" stroke-dasharray="3 3"/>
  ${ptsR}
  <line x1="${Rx0}" y1="${Ry0}" x2="${Rx0}" y2="${Ry1}" stroke="#334155" stroke-width="1.1"/>
  <line x1="${Rx0}" y1="${Ry1}" x2="${Rx1}" y2="${Ry1}" stroke="#334155" stroke-width="1.1"/>
  <text x="${sxR(-0.6).toFixed(1)}" y="${Ry1 + 13}" font-family="${SANS}" font-size="8.5" text-anchor="middle" fill="#475569">-0.6</text>
  <text x="${xZero.toFixed(1)}" y="${Ry1 + 13}" font-family="${SANS}" font-size="8.5" text-anchor="middle" fill="#475569">0.0</text>
  <text x="${sxR(0.6).toFixed(1)}" y="${Ry1 + 13}" font-family="${SANS}" font-size="8.5" text-anchor="middle" fill="#475569">+0.6</text>
  <text x="${Rx0 - 6}" y="${(syR(0.5) + 3).toFixed(1)}" font-family="${SANS}" font-size="8.5" text-anchor="end" fill="#475569">+0.5</text>
  <text x="${Rx0 - 6}" y="${(yZero + 3).toFixed(1)}" font-family="${SANS}" font-size="8.5" text-anchor="end" fill="#475569">0.0</text>
  <text x="${Rx0 - 6}" y="${(syR(-1.0) + 3).toFixed(1)}" font-family="${SANS}" font-size="8.5" text-anchor="end" fill="#475569">-1.0</text>
  <text x="588" y="216" font-family="${SANS}" font-size="9" text-anchor="middle" fill="#334155">Observed interval change h(6) &#x2212; h(4) (mm)</text>
  <text x="394" y="106" font-family="${SANS}" font-size="9.2" text-anchor="middle" fill="#334155" transform="rotate(-90 394 106)">Hybrid Signed Error (mm)</text>

  <rect x="444" y="144" width="160" height="34" fill="#ffffff" stroke="#cbd5e1" stroke-width="0.9" rx="3"/>
  <circle cx="454" cy="155" r="3" fill="#0f766e"/><text x="462" y="158" font-family="${SANS}" font-size="8.2" fill="#1e293b">Physical thinning (h6 &#x2264; h4)</text>
  <circle cx="454" cy="169" r="3" fill="#dc2626"/><text x="462" y="172" font-family="${SANS}" font-size="8.2" fill="#1e293b">Apparent thickening noise</text>
</svg>`;
  fs.writeFileSync(path.join(figDir, 'fig6_real_ili_corrosion.svg'), svg);
}
makeFig6();

console.log('Generated 6 publication SVG figures in', figDir);
