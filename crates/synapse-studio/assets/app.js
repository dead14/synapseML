(() => {
  'use strict';

  const state = {
    view: 'overview',
    doctor: null,
    adReport: null,
    builder: {
      step: 1,
      preset: 'heat',
      mode: 'pde_2d',
      x_min: 0.0,
      x_max: 1.0,
      t_min: 0.0,
      t_max: 1.0,
      equation: 'u_t - 0.1 * u_xx = 0',
      ic_expr: 'sin(pi * x)',
      ic_deriv_expr: '',
      bc_left_expr: '0',
      bc_right_expr: '0',
      use_inverse_param: false,
      inverse_init: 0.35,
      csv_observations: '',
      hidden_width: 20,
      collocation_points: 120,
      epochs: 500,
      lbfgs_iters: 100,
      running: false,
      result: null,
      error: null,
      pred_x: 0.5,
      pred_t: 0.5,
      pred_out: null,
      pred_err: null
    },
    pinn: {
      problem: 'heat',
      alpha: 0.1,
      collocation_points: 120,
      epochs: 500,
      lbfgs_iters: 100,
      use_rar: false,
      running: false,
      result: null,
      error: null
    },
    planner: {
      budget_units: 20,
      planResult: null,
      cnnSweep: null,
      ckptMlp: null,
      busy: false,
      error: null
    },
    cnn: {
      effective_batch: 16,
      microbatch: 4,
      tile_rows: 4,
      steps: 8,
      workspace_budget_mib: 16,
      running: false,
      result: null,
      error: null
    },
    corrosion: {
      sample: true,
      evaluation: null,
      evaluating: false,
      evaluationError: null,
      initial_thickness_mm: 12.7,
      min_allowable_thickness_mm: 6.0,
      mechanistic_model: 'constant',
      prior_rate: 0.25,
      observed_rate: 0.35,
      horizon_years: 25,
      temperature_c: 60,
      ph: 5.0,
      pco2_bar: 1.2,
      water_cut: 0.4,
      running: false,
      result: null,
      error: null
    },
    overviewKpi: 0,
    compareBaseline: false
  };

  const VIEW_TITLES = {
    overview: 'Overview',
    builder: 'Build predictor',
    pinn: 'PINN & PDE solver',
    planner: 'Memory & planner',
    cnn: 'CNN-F1 trainer',
    corrosion: 'Corrosion integrity',
    doctor: 'Doctor & AD checks'
  };

  const shell = document.getElementById('studioShell');
  const pageRoot = document.getElementById('pageRoot');
  const topbarTitle = document.getElementById('topbarTitle');
  const detailDrawer = document.getElementById('detailDrawer');
  const drawerTitle = document.getElementById('drawerTitle');
  const drawerBody = document.getElementById('drawerBody');

  function esc(str) {
    return String(str)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;');
  }

  function fmtSci(val) {
    if (val === null || val === undefined || Number.isNaN(val)) return 'n/a';
    if (val === 0) return '0.00e+0';
    if (Math.abs(val) < 1e-2 || Math.abs(val) >= 1e4) return Number(val).toExponential(2);
    return Number(val).toFixed(4);
  }

  async function apiGet(url) {
    const res = await fetch(url);
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || 'Request failed');
    return data;
  }

  async function apiPost(url, payload) {
    const res = await fetch(url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload || {})
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || 'Request failed');
    return data;
  }

  function downloadFile(filename, content, mime) {
    const blob = new Blob([content], { type: mime });
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  }

  function openDrawer(title, kvs, description) {
    drawerTitle.textContent = title;
    drawerBody.innerHTML = `
      <p style="margin:0;color:var(--text-secondary);font-size:var(--text-sm);">${esc(description)}</p>
      <div class="kv-grid">
        ${kvs
          .map(
            ([k, v]) => `
          <div class="kv-cell">
            <span class="kv-k">${esc(k)}</span>
            <span class="kv-v">${esc(v)}</span>
          </div>`
          )
          .join('')}
      </div>
    `;
    detailDrawer.hidden = false;
  }

  function closeDrawer() {
    detailDrawer.hidden = true;
  }

  // === SVG Chart Helpers (Arc semantic tokens only) ===
  function buildDualLineSvg(points, xKey, y1Key, y2Key, opts = {}) {
    if (!points || points.length < 2) {
      return '<div style="display:grid;place-items:center;height:100%;color:var(--text-muted);font-size:var(--text-sm);">Run a solver to plot data.</div>';
    }
    const W = 720, H = 220, padL = 48, padR = 16, padT = 14, padB = 26;
    const xs = points.map(p => Number(p[xKey]));
    const y1s = points.map(p => Number(p[y1Key]));
    const y2s = y2Key ? points.map(p => Number(p[y2Key])) : [];
    const allY = y1s.concat(y2s).concat(opts.extraY || []);
    const xMin = Math.min(...xs), xMax = Math.max(...xs);
    let yMin = opts.yMin !== undefined ? opts.yMin : Math.min(...allY);
    let yMax = opts.yMax !== undefined ? opts.yMax : Math.max(...allY);
    if (yMax - yMin < 1e-9) { yMin -= 0.5; yMax += 0.5; }

    const sx = x => padL + ((x - xMin) / Math.max(1e-12, xMax - xMin)) * (W - padL - padR);
    const sy = y => padT + (1 - (y - yMin) / Math.max(1e-12, yMax - yMin)) * (H - padT - padB);

    const path1 = points.map((p, i) => `${i === 0 ? 'M' : 'L'}${sx(p[xKey]).toFixed(1)} ${sy(p[y1Key]).toFixed(1)}`).join(' ');
    const area1 = `${path1} L${sx(xs[xs.length - 1]).toFixed(1)} ${sy(yMin).toFixed(1)} L${sx(xs[0]).toFixed(1)} ${sy(yMin).toFixed(1)} Z`;
    const path2 = y2Key
      ? points.map((p, i) => `${i === 0 ? 'M' : 'L'}${sx(p[xKey]).toFixed(1)} ${sy(p[y2Key]).toFixed(1)}`).join(' ')
      : '';

    let bandSvg = '';
    if (opts.bandLowerKey && opts.bandUpperKey) {
      const upper = points.map((p, i) => `${i === 0 ? 'M' : 'L'}${sx(p[xKey]).toFixed(1)} ${sy(p[opts.bandUpperKey]).toFixed(1)}`).join(' ');
      const lower = [...points].reverse().map(p => `L${sx(p[xKey]).toFixed(1)} ${sy(p[opts.bandLowerKey]).toFixed(1)}`).join(' ');
      bandSvg = `<path class="chart-band" d="${upper} ${lower} Z" />`;
    }

    let thresholdSvg = '';
    if (opts.thresholdY !== undefined) {
      const ty = sy(opts.thresholdY).toFixed(1);
      thresholdSvg = `<line class="chart-line-danger" x1="${padL}" y1="${ty}" x2="${W - padR}" y2="${ty}" />`;
    }

    const ticks = 4;
    let grid = '';
    for (let i = 0; i <= ticks; i++) {
      const val = yMin + (i / ticks) * (yMax - yMin);
      const y = sy(val).toFixed(1);
      grid += `<line class="chart-grid-line" x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" />`;
      grid += `<text class="chart-axis-text" x="${padL - 8}" y="${Number(y) + 4}" text-anchor="end">${opts.logY ? '1e' + val.toFixed(1) : val.toFixed(2)}</text>`;
    }
    for (let i = 0; i <= 4; i++) {
      const val = xMin + (i / 4) * (xMax - xMin);
      const x = sx(val).toFixed(1);
      grid += `<text class="chart-axis-text" x="${x}" y="${H - 6}" text-anchor="middle">${val.toFixed(opts.xDecimals ?? 2)}</text>`;
    }

    return `
      <svg class="chart-svg" viewBox="0 0 ${W} ${H}" preserveAspectRatio="none" role="img" aria-label="${esc(opts.ariaLabel || 'Metric chart')}">
        ${grid}
        ${bandSvg || `<path class="chart-area" d="${area1}" />`}
        ${thresholdSvg}
        ${path2 ? `<path class="chart-line-2" d="${path2}" />` : ''}
        <path class="chart-line-1" d="${path1}" />
      </svg>
    `;
  }

  // === View 1: Overview (Arc 1:1 Metrics Dashboard Layout) ===
  function renderOverview() {
    const doc = state.doctor;
    const overviewSeries = [
      {
        label: 'Verified benchmarks',
        pts: [
          { x: 0, v: 0.9995, b: 0.96 },
          { x: 1, v: 1.0, b: 0.97 },
          { x: 2, v: 1.0, b: 0.98 },
          { x: 3, v: 1.0, b: 0.985 },
          { x: 4, v: 0.9999, b: 0.99 },
          { x: 5, v: 0.9999, b: 0.991 }
        ],
        yMin: 0.95, yMax: 1.005, title: 'R-squared across validated ODE/PDE benchmarks'
      },
      {
        label: 'AD precision (-log10 err)',
        pts: [
          { x: 0, v: 9.89, b: 6.0 },
          { x: 1, v: 8.04, b: 5.5 },
          { x: 2, v: 10.36, b: 6.2 },
          { x: 3, v: 15.35, b: 7.0 }
        ],
        yMin: 4, yMax: 16, title: 'Automatic differentiation accuracy (-log10 absolute error)'
      },
      {
        label: 'CNN workspace (MiB)',
        pts: [
          { x: 158, v: 26.74, b: 26.74 },
          { x: 64, v: 10.97, b: 26.74 },
          { x: 16, v: 2.74, b: 26.74 },
          { x: 4, v: 0.69, b: 26.74 },
          { x: 1, v: 0.17, b: 26.74 }
        ],
        yMin: 0, yMax: 28, title: 'Conv2D workspace reduction by tile row count (MiB)'
      },
      {
        label: '32-layer MLP activations (MiB)',
        pts: [
          { x: 1, v: 0.5156, b: 0.5156 },
          { x: 2, v: 0.2812, b: 0.5156 },
          { x: 4, v: 0.1875, b: 0.5156 },
          { x: 6, v: 0.1719, b: 0.5156 },
          { x: 8, v: 0.1875, b: 0.5156 },
          { x: 16, v: 0.2812, b: 0.5156 }
        ],
        yMin: 0, yMax: 0.6, title: 'Sublinear activation checkpoint memory curve (MiB)'
      },
      {
        label: 'Corrosion wall thickness (mm)',
        pts: [
          { x: 0, v: 12.7, b: 12.7 },
          { x: 5, v: 11.0, b: 11.45 },
          { x: 10, v: 9.3, b: 10.2 },
          { x: 15, v: 7.6, b: 8.95 },
          { x: 20, v: 5.9, b: 7.7 }
        ],
        yMin: 5, yMax: 13.5, title: 'Calibrated hybrid pipeline wall loss trajectory (mm)'
      }
    ];
    const active = overviewSeries[state.overviewKpi] || overviewSeries[0];

    const crates = doc ? doc.crates : [];
    const caps = doc ? doc.capabilities : [];

    pageRoot.innerHTML = `
      <div class="page-head">
        <div>
          <h1 class="page-title">Overview</h1>
          <p class="page-subtitle">Memory-budgeted Rust runtime, higher-order AD, PINN solvers, and asset integrity in one verified workspace.</p>
        </div>
        <button type="button" class="btn btn-primary btn-md" id="launchPinnBtn">Build custom predictor</button>
      </div>

      <!-- Arc 5-Column KPI Strip + Chart Card -->
      <section class="surface-card" aria-label="Framework verification metrics">
        <div class="kpi-strip" role="tablist">
          <button type="button" class="kpi-cell" role="tab" data-kpi="0" aria-selected="${state.overviewKpi === 0}">
            <span class="kpi-label">Conformance suite</span>
            <span class="kpi-value">41 / 41</span>
            <span class="kpi-delta" data-tone="success">GATE-00 to GATE-02 pass</span>
          </button>
          <button type="button" class="kpi-cell" role="tab" data-kpi="1" aria-selected="${state.overviewKpi === 1}">
            <span class="kpi-label">VAL-03 AD error</span>
            <span class="kpi-value">4.44e-16</span>
            <span class="kpi-delta" data-tone="success">IEEE-754 machine precision</span>
          </button>
          <button type="button" class="kpi-cell" role="tab" data-kpi="2" aria-selected="${state.overviewKpi === 2}">
            <span class="kpi-label">CNN workspace drop</span>
            <span class="kpi-value">39.0x</span>
            <span class="kpi-delta" data-tone="info">26.74 to 0.69 MiB (0 error)</span>
          </button>
          <button type="button" class="kpi-cell" role="tab" data-kpi="3" aria-selected="${state.overviewKpi === 3}">
            <span class="kpi-label">Checkpointed MLP</span>
            <span class="kpi-value">3.00x</span>
            <span class="kpi-delta" data-tone="info">Interval 6, 0.00e+0 grad err</span>
          </button>
          <button type="button" class="kpi-cell" role="tab" data-kpi="4" aria-selected="${state.overviewKpi === 4}">
            <span class="kpi-label">Inverse alpha error</span>
            <span class="kpi-value">0.26%</span>
            <span class="kpi-delta" data-tone="success">0.35 init to 0.09974</span>
          </button>
        </div>

        <div class="card-body">
          <div class="chart-toolbar">
            <div class="chart-legend">
              <span class="legend-item"><span class="legend-line"></span>${esc(active.title)}</span>
              ${state.compareBaseline ? '<span class="legend-item"><span class="legend-line dashed"></span>Untuned baseline</span>' : ''}
            </div>
            <button type="button" class="arc-switch" id="compareSwitch" role="switch" aria-checked="${state.compareBaseline}">
              <span class="switch-track"><span class="switch-thumb"></span></span>
              <span>Compare baseline</span>
            </button>
          </div>
          <div class="chart-box">
            ${buildDualLineSvg(
              active.pts,
              'x',
              'v',
              state.compareBaseline ? 'b' : null,
              { yMin: active.yMin, yMax: active.yMax, xDecimals: 0, ariaLabel: active.title }
            )}
          </div>
        </div>
      </section>

      <!-- Arc 3-Column Breakdown Cards -->
      <section class="grid-3" aria-label="Workspace architecture and verified gates">
        <div class="surface-card">
          <div class="card-header">
            <div>
              <h2 class="card-title">Clean Architecture crates</h2>
              <p class="card-subtitle">Click any crate to inspect contract boundaries</p>
            </div>
            <span class="badge" data-tone="info">15 crates</span>
          </div>
          <ul class="bar-list">
            ${crates
              .map(
                (c, i) => `
              <li>
                <button type="button" class="bar-row" data-inspect-crate="${i}">
                  <span class="bar-fill" style="width:${Math.max(28, 92 - i * 8)}%;"></span>
                  <span class="bar-name">${esc(c.name)}</span>
                  <span class="bar-val">${esc(c.layer)}</span>
                </button>
              </li>`
              )
              .join('')}
          </ul>
        </div>

        <div class="surface-card">
          <div class="card-header">
            <div>
              <h2 class="card-title">Operator capability gate</h2>
              <p class="card-subtitle">Verified CPU path, explicit GPU guard</p>
            </div>
            <span class="badge" data-tone="success">CPU-8G</span>
          </div>
          <ul class="bar-list">
            ${caps
              .map(
                (cap, i) => `
              <li>
                <button type="button" class="bar-row" data-inspect-cap="${i}">
                  <span class="bar-fill" style="width:${cap.status === 'verified' ? 88 : 22}%;"></span>
                  <span class="bar-name">${esc(cap.op)}</span>
                  <span class="bar-val">AD ${cap.max_derivative_order}</span>
                </button>
              </li>`
              )
              .join('')}
          </ul>
        </div>

        <div class="surface-card">
          <div class="card-header">
            <div>
              <h2 class="card-title">Interactive workspaces</h2>
              <p class="card-subtitle">Run live Rust solvers directly from Studio</p>
            </div>
          </div>
          <ul class="bar-list">
            <li><button type="button" class="bar-row" data-jump="builder"><span class="bar-fill" style="width:98%;"></span><span class="bar-name">Step-by-step custom equation builder</span><span class="bar-val">4 steps</span></button></li>
            <li><button type="button" class="bar-row" data-jump="pinn"><span class="bar-fill" style="width:90%;"></span><span class="bar-name">PINN &amp; PDE forward / inverse</span><span class="bar-val">Open</span></button></li>
            <li><button type="button" class="bar-row" data-jump="planner"><span class="bar-fill" style="width:86%;"></span><span class="bar-name">Joint tile + checkpoint planner</span><span class="bar-val">Open</span></button></li>
            <li><button type="button" class="bar-row" data-jump="cnn"><span class="bar-fill" style="width:76%;"></span><span class="bar-name">CNN-F1 microbatch trainer</span><span class="bar-val">Open</span></button></li>
            <li><button type="button" class="bar-row" data-jump="corrosion"><span class="bar-fill" style="width:82%;"></span><span class="bar-name">Hybrid corrosion &amp; RUL</span><span class="bar-val">Open</span></button></li>
            <li><button type="button" class="bar-row" data-jump="doctor"><span class="bar-fill" style="width:70%;"></span><span class="bar-name">AD &amp; VAL-03/04 verification</span><span class="bar-val">Open</span></button></li>
          </ul>
        </div>
      </section>
    `;

    document.getElementById('launchPinnBtn').addEventListener('click', () => navigate('builder'));
    document.querySelectorAll('[data-kpi]').forEach(btn => {
      btn.addEventListener('click', () => {
        state.overviewKpi = Number(btn.dataset.kpi);
        renderView();
      });
    });
    document.getElementById('compareSwitch').addEventListener('click', () => {
      state.compareBaseline = !state.compareBaseline;
      renderView();
    });
    document.querySelectorAll('[data-jump]').forEach(btn => {
      btn.addEventListener('click', () => navigate(btn.dataset.jump));
    });
    document.querySelectorAll('[data-inspect-crate]').forEach(btn => {
      btn.addEventListener('click', () => {
        const c = crates[Number(btn.dataset.inspectCrate)];
        if (c) {
          openDrawer(
            c.name,
            [
              ['Layer', c.layer],
              ['Status', c.status],
              ['Runtime', 'Pure Rust'],
              ['Python dep', 'None']
            ],
            c.role
          );
        }
      });
    });
    document.querySelectorAll('[data-inspect-cap]').forEach(btn => {
      btn.addEventListener('click', () => {
        const c = caps[Number(btn.dataset.inspectCap)];
        if (c) {
          openDrawer(
            c.op,
            [
              ['DTypes', c.dtypes.join(', ')],
              ['Layouts', c.layouts.join(', ')],
              ['Max AD order', `Order ${c.max_derivative_order}`],
              ['Deterministic', c.deterministic ? 'Yes' : 'No']
            ],
            `Capability status: ${c.status}`
          );
        }
      });
    });
  }

  // === View 1B: Step-by-Step Custom Physics Predictor Builder ===
  const BUILDER_PRESETS = {
    heat: {
      label: 'Heat 1D PDE',
      mode: 'pde_2d',
      x_min: 0, x_max: 1, t_min: 0, t_max: 1,
      equation: 'u_t - 0.1 * u_xx = 0',
      ic_expr: 'sin(pi * x)',
      ic_deriv_expr: '',
      bc_left_expr: '0',
      bc_right_expr: '0',
      use_inverse_param: false,
      inverse_init: 0.35,
      csv_observations: ''
    },
    burgers: {
      label: 'Burgers nonlinear PDE',
      mode: 'pde_2d',
      x_min: -1, x_max: 1, t_min: 0, t_max: 1,
      equation: 'u_t + u * u_x - 0.02 * u_xx = 0',
      ic_expr: '-sin(pi * x)',
      ic_deriv_expr: '',
      bc_left_expr: '0',
      bc_right_expr: '0',
      use_inverse_param: false,
      inverse_init: 0.05,
      csv_observations: ''
    },
    cooling: {
      label: 'Newton cooling ODE',
      mode: 'ode_1d',
      x_min: 0, x_max: 1, t_min: 0, t_max: 3,
      equation: 'u_t + 0.8 * (u - 0.25) = 0',
      ic_expr: '1.0',
      ic_deriv_expr: '',
      bc_left_expr: '',
      bc_right_expr: '',
      use_inverse_param: false,
      inverse_init: 0.5,
      csv_observations: ''
    },
    harmonic: {
      label: 'Harmonic oscillator',
      mode: 'ode_1d',
      x_min: 0, x_max: 1, t_min: 0, t_max: 3.14159,
      equation: 'u_tt + 4 * u = 0',
      ic_expr: '1.0',
      ic_deriv_expr: '0.0',
      bc_left_expr: '',
      bc_right_expr: '',
      use_inverse_param: false,
      inverse_init: 1.0,
      csv_observations: ''
    },
    inverse: {
      label: 'Inverse sensor calibration',
      mode: 'pde_2d',
      x_min: 0, x_max: 1, t_min: 0, t_max: 1,
      equation: 'u_t - alpha * u_xx = 0',
      ic_expr: 'sin(pi * x)',
      ic_deriv_expr: '',
      bc_left_expr: '0',
      bc_right_expr: '0',
      use_inverse_param: true,
      inverse_init: 0.35,
      csv_observations: [
        'x, t, u',
        '0.25, 0.25, 0.5522',
        '0.50, 0.25, 0.7810',
        '0.75, 0.25, 0.5522',
        '0.25, 0.50, 0.4313',
        '0.50, 0.50, 0.6100',
        '0.75, 0.50, 0.4313',
        '0.50, 0.75, 0.4765',
        '0.50, 1.00, 0.3722'
      ].join('\n')
    }
  };

  function renderBuilder() {
    const b = state.builder;
    const is2d = b.mode === 'pde_2d';
    const res = b.result;

    let stepBody = '';
    if (b.step === 1) {
      stepBody = `
        <section class="surface-card">
          <div class="card-header">
            <div>
              <h2 class="card-title">Step 1: Choose domain and problem template</h2>
              <p class="card-subtitle">Start from a preset or configure a custom 1D time ODE or 2D space-time PDE domain</p>
            </div>
            <div class="segmented" role="group" aria-label="Domain dimension">
              <button type="button" class="seg-btn" data-b-mode="ode_1d" aria-pressed="${!is2d}">1D ODE u(t)</button>
              <button type="button" class="seg-btn" data-b-mode="pde_2d" aria-pressed="${is2d}">2D PDE u(x, t)</button>
            </div>
          </div>
          <div class="card-body" style="display:grid;gap:20px;">
            <div>
              <div style="font-size:var(--text-xs);color:var(--text-secondary);font-weight:500;margin-bottom:8px;">Quick templates (fills all 4 steps automatically)</div>
              <div class="chip-row">
                ${Object.entries(BUILDER_PRESETS)
                  .map(
                    ([k, v]) =>
                      `<button type="button" class="btn ${b.preset === k ? 'btn-primary' : 'btn-secondary'}" data-b-preset="${k}">${esc(v.label)}</button>`
                  )
                  .join('')}
              </div>
            </div>

            <div class="form-grid">
              ${
                is2d
                  ? `
                <div class="field">
                  <label for="bXmin">Space x_min</label>
                  <input class="input" id="bXmin" type="number" step="0.1" value="${b.x_min}" />
                </div>
                <div class="field">
                  <label for="bXmax">Space x_max</label>
                  <input class="input" id="bXmax" type="number" step="0.1" value="${b.x_max}" />
                </div>`
                  : ''
              }
              <div class="field">
                <label for="bTmin">Time t_min</label>
                <input class="input" id="bTmin" type="number" step="0.1" value="${b.t_min}" />
              </div>
              <div class="field">
                <label for="bTmax">Time t_max</label>
                <input class="input" id="bTmax" type="number" step="0.1" value="${b.t_max}" />
              </div>
            </div>
          </div>
          <div class="step-footer">
            <span style="font-size:var(--text-xs);color:var(--text-muted);">Step 1 of 4: domain bounds</span>
            <button type="button" class="btn btn-primary" data-b-goto="2">Next: enter math equation</button>
          </div>
        </section>
      `;
    } else if (b.step === 2) {
      stepBody = `
        <section class="surface-card">
          <div class="card-header">
            <div>
              <h2 class="card-title">Step 2: Enter physics equation</h2>
              <p class="card-subtitle">Write your ODE or PDE directly; Rust compiles it into a differentiable mixed-mode AD graph</p>
            </div>
            <span class="badge" data-tone="info">Exact 2nd-order AD</span>
          </div>
          <div class="card-body" style="display:grid;gap:16px;">
            <div class="field">
              <label for="bEq">Equation (form: LHS = RHS or residual = 0)</label>
              <input class="formula-input" id="bEq" type="text" value="${esc(b.equation)}" placeholder="e.g. u_t - 0.1 * u_xx = 0" />
            </div>

            <div>
              <div style="font-size:var(--text-xs);color:var(--text-muted);margin-bottom:6px;">Click a symbol to insert into your equation:</div>
              <div class="chip-row">
                ${['u', 'u_t', 'u_x', 'u_xx', 'u_tt', 'x', 't', 'alpha', 'pi', 'sin(', 'cos(', 'exp(', 'tanh(', '^2']
                  .map(tok => `<button type="button" class="token-chip" data-insert-tok="${esc(tok)}">${esc(tok)}</button>`)
                  .join('')}
              </div>
            </div>

            <div style="display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:16px;padding-top:8px;border-top:1px solid var(--border-subtle);">
              <button type="button" class="arc-switch" id="bInvSwitch" role="switch" aria-checked="${b.use_inverse_param}">
                <span class="switch-track"><span class="switch-thumb"></span></span>
                <span>Discover unknown physical parameter (alpha / nu / k) from data</span>
              </button>
              ${
                b.use_inverse_param
                  ? `
                <div class="field" style="width:180px;">
                  <label for="bInvInit">Initial guess</label>
                  <input class="input" id="bInvInit" type="number" step="0.05" value="${b.inverse_init}" />
                </div>`
                  : ''
              }
            </div>
          </div>
          <div class="step-footer">
            <button type="button" class="btn btn-secondary" data-b-goto="1">Back</button>
            <button type="button" class="btn btn-primary" data-b-goto="3">Next: conditions &amp; CSV data</button>
          </div>
        </section>
      `;
    } else if (b.step === 3) {
      stepBody = `
        <section class="surface-card">
          <div class="card-header">
            <div>
              <h2 class="card-title">Step 3: Initial conditions, boundaries, and sensor CSV</h2>
              <p class="card-subtitle">Define physical constraints and optionally paste measured sensor readings</p>
            </div>
          </div>
          <div class="card-body" style="display:grid;gap:18px;">
            <div class="form-grid">
              <div class="field">
                <label for="bIc">Initial condition u(x, t_min)</label>
                <input class="formula-input" style="height:40px;font-size:var(--text-sm);" id="bIc" type="text" value="${esc(b.ic_expr)}" placeholder="e.g. sin(pi * x) or 1.0" />
              </div>
              <div class="field">
                <label for="bIcd">Initial derivative u_t(x, t_min) (optional)</label>
                <input class="formula-input" style="height:40px;font-size:var(--text-sm);" id="bIcd" type="text" value="${esc(b.ic_deriv_expr)}" placeholder="e.g. 0.0 for 2nd-order ODE" />
              </div>
              ${
                is2d
                  ? `
                <div class="field">
                  <label for="bBcl">Left boundary u(x_min, t)</label>
                  <input class="formula-input" style="height:40px;font-size:var(--text-sm);" id="bBcl" type="text" value="${esc(b.bc_left_expr)}" placeholder="e.g. 0" />
                </div>
                <div class="field">
                  <label for="bBcr">Right boundary u(x_max, t)</label>
                  <input class="formula-input" style="height:40px;font-size:var(--text-sm);" id="bBcr" type="text" value="${esc(b.bc_right_expr)}" placeholder="e.g. 0" />
                </div>`
                  : ''
              }
            </div>

            <div class="field">
              <label for="bCsv">Optional CSV sensor observations (${is2d ? 'columns: x, t, u' : 'columns: t, u'})</label>
              <textarea class="textarea-csv" id="bCsv" placeholder="${is2d ? 'x, t, u\n0.5, 0.25, 0.781\n0.5, 0.50, 0.610' : 't, u\n0.5, 0.75\n1.0, 0.58'}">${esc(b.csv_observations)}</textarea>
            </div>
          </div>
          <div class="step-footer">
            <button type="button" class="btn btn-secondary" data-b-goto="2">Back</button>
            <button type="button" class="btn btn-primary" data-b-goto="4">Next: train &amp; predict</button>
          </div>
        </section>
      `;
    } else {
      stepBody = `
        <section class="surface-card">
          <div class="card-header">
            <div>
              <h2 class="card-title">Step 4: Train model and run live predictions</h2>
              <p class="card-subtitle">Equation: <span style="font-family:monospace;color:var(--foreground);">${esc(b.equation)}</span></p>
            </div>
            <div style="display:flex;gap:8px;flex-wrap:wrap;">
              ${res ? '<button type="button" class="btn btn-secondary" id="bExportCsvBtn">Export curve CSV</button>' : ''}
              <button type="button" class="btn btn-primary" id="bTrainBtn" ${b.running ? 'disabled' : ''}>
                ${b.running ? 'Training in Rust...' : 'Train custom predictor'}
              </button>
            </div>
          </div>
          <div class="card-body">
            <div class="form-grid">
              <div class="field">
                <label for="bWidth">Hidden layer width <span class="field-val" id="bWidthVal">${b.hidden_width}</span></label>
                <input class="slider" id="bWidth" type="range" min="12" max="40" step="4" value="${b.hidden_width}" />
              </div>
              <div class="field">
                <label for="bCol">Collocation points <span class="field-val" id="bColVal">${b.collocation_points}</span></label>
                <input class="slider" id="bCol" type="range" min="40" max="240" step="20" value="${b.collocation_points}" />
              </div>
              <div class="field">
                <label for="bEp">Adam epochs <span class="field-val" id="bEpVal">${b.epochs}</span></label>
                <input class="slider" id="bEp" type="range" min="200" max="1000" step="100" value="${b.epochs}" />
              </div>
              <div class="field">
                <label for="bLb">L-BFGS polish iters <span class="field-val" id="bLbVal">${b.lbfgs_iters}</span></label>
                <input class="slider" id="bLb" type="range" min="0" max="180" step="20" value="${b.lbfgs_iters}" />
              </div>
            </div>
          </div>
          <div class="step-footer">
            <button type="button" class="btn btn-secondary" data-b-goto="3">Back to conditions</button>
            <span style="font-size:var(--text-xs);color:var(--text-muted);">Model runs 100% locally in Rust (f64 DiffJet2)</span>
          </div>
        </section>

        ${b.error ? `<div class="alert" data-tone="danger"><strong>Formula or solver error:</strong> ${esc(b.error)}</div>` : ''}

        ${
          b.running
            ? `<div class="surface-card"><div class="card-body" aria-busy="true"><div class="skeleton" style="width:40%;margin-bottom:12px;"></div><div class="skeleton" style="height:200px;"></div></div></div>`
            : res
            ? `
          <section class="metric-grid">
            <div class="metric-card">
              <span class="kpi-label">Active predictor ID</span>
              <span class="kpi-value">${esc(res.model_id)}</span>
              <span class="kpi-delta" data-tone="success">${res.num_params} trainable params</span>
            </div>
            <div class="metric-card">
              <span class="kpi-label">Final composite loss</span>
              <span class="kpi-value">${fmtSci(res.final_loss)}</span>
              <span class="kpi-delta">Physics residual ${fmtSci(res.final_physics_loss)}</span>
            </div>
            <div class="metric-card">
              <span class="kpi-label">${res.inverse_param_estimated !== null ? 'Identified parameter' : 'Sensor rows fused'}</span>
              <span class="kpi-value">${res.inverse_param_estimated !== null ? res.inverse_param_estimated.toFixed(5) : res.num_observations}</span>
              <span class="kpi-delta" data-tone="info">${res.inverse_param_estimated !== null ? 'Calibrated from physics + data' : 'Collocation + IC/BC'}</span>
            </div>
            <div class="metric-card">
              <span class="kpi-label">Rust training time</span>
              <span class="kpi-value">${res.elapsed_secs.toFixed(2)} s</span>
              <span class="kpi-delta" data-tone="success">Ready for live queries</span>
            </div>
          </section>

          <!-- Live Prediction Machine Calculator -->
          <section class="surface-card">
            <div class="card-header">
              <div>
                <h2 class="card-title">Live prediction machine (${esc(res.model_id)})</h2>
                <p class="card-subtitle">Query your trained physics model at any coordinate and inspect exact AD derivatives</p>
              </div>
              <button type="button" class="btn btn-primary" id="bPredictBtn">Predict value</button>
            </div>
            <div class="card-body" style="display:grid;gap:16px;">
              <div class="form-grid">
                ${
                  is2d
                    ? `
                  <div class="field">
                    <label for="bPredX">Query coordinate x</label>
                    <input class="input" id="bPredX" type="number" step="0.05" value="${b.pred_x}" />
                  </div>`
                    : ''
                }
                <div class="field">
                  <label for="bPredT">Query time t</label>
                  <input class="input" id="bPredT" type="number" step="0.05" value="${b.pred_t}" />
                </div>
              </div>
              ${b.pred_err ? `<div class="alert" data-tone="danger">${esc(b.pred_err)}</div>` : ''}
              ${
                b.pred_out
                  ? `
                <div class="kv-grid">
                  <div class="kv-cell"><span class="kv-k">Predicted u</span><span class="kv-v" style="color:var(--accent-strong);font-size:var(--text-lg);">${b.pred_out.value.toFixed(6)}</span></div>
                  <div class="kv-cell"><span class="kv-k">Rate du/dt</span><span class="kv-v">${b.pred_out.du_dt.toFixed(6)}</span></div>
                  ${b.pred_out.du_dx !== null ? `<div class="kv-cell"><span class="kv-k">Gradient du/dx</span><span class="kv-v">${b.pred_out.du_dx.toFixed(6)}</span></div>` : ''}
                  ${b.pred_out.d2u_dx2 !== null ? `<div class="kv-cell"><span class="kv-k">Curvature d²u/dx²</span><span class="kv-v">${b.pred_out.d2u_dx2.toFixed(6)}</span></div>` : `<div class="kv-cell"><span class="kv-k">Acceleration d²u/dt²</span><span class="kv-v">${b.pred_out.d2u_dt2.toFixed(6)}</span></div>`}
                </div>`
                  : `<p style="margin:0;font-size:var(--text-xs);color:var(--text-muted);">Enter any coordinate above and click <strong>Predict value</strong> to evaluate the trained Rust model instantaneously.</p>`
              }
            </div>
          </section>

          <section class="grid-2">
            <div class="surface-card">
              <div class="card-header">
                <div>
                  <h2 class="card-title">Predicted field profile</h2>
                  <p class="card-subtitle">${esc(res.slice_label)}</p>
                </div>
              </div>
              <div class="card-body">
                <div class="chart-box">
                  ${buildDualLineSvg(res.preview_curve, 'coord', 'predicted', null, {
                    ariaLabel: 'Custom predictor profile'
                  })}
                </div>
              </div>
            </div>
            <div class="surface-card">
              <div class="card-header">
                <div>
                  <h2 class="card-title">Training loss convergence (log10)</h2>
                  <p class="card-subtitle">Composite total loss vs physics residual</p>
                </div>
              </div>
              <div class="card-body">
                <div class="chart-box">
                  ${buildDualLineSvg(
                    res.loss_curve.map(pt => ({
                      epoch: pt.epoch,
                      logTotal: Math.log10(Math.max(pt.total, 1e-12)),
                      logPhys: Math.log10(Math.max(pt.physics, 1e-12))
                    })),
                    'epoch',
                    'logTotal',
                    'logPhys',
                    { logY: true, xDecimals: 0, ariaLabel: 'Custom predictor loss curve' }
                  )}
                </div>
              </div>
            </div>
          </section>
        `
            : ''
        }
      `;
    }

    pageRoot.innerHTML = `
      <div class="page-head">
        <div>
          <h1 class="page-title">Build predictor</h1>
          <p class="page-subtitle">Follow the 4 steps below to enter your own mathematical equation, add optional sensor CSV data, train in Rust, and query live predictions.</p>
        </div>
      </div>

      <nav class="stepper" aria-label="Predictor builder steps">
        ${[
          [1, 'Domain', is2d ? `x in [${b.x_min},${b.x_max}], t in [${b.t_min},${b.t_max}]` : `t in [${b.t_min},${b.t_max}]`],
          [2, 'Equation', b.equation],
          [3, 'Conditions & data', b.csv_observations.trim() ? 'IC/BC + CSV data' : 'IC / BC formulas'],
          [4, 'Train & predict', res ? `Ready (${res.model_id})` : 'Run Rust solver']
        ]
          .map(
            ([num, name, hint]) => `
          <button type="button" class="step-tab" data-b-goto="${num}" aria-current="${b.step === num ? 'step' : 'false'}" data-done="${b.step > num}">
            <span class="step-num">${num}</span>
            <span class="step-meta">
              <span class="step-name">${esc(name)}</span>
              <span class="step-hint">${esc(hint)}</span>
            </span>
          </button>`
          )
          .join('')}
      </nav>

      ${stepBody}
    `;

    // Sync inputs before switching steps
    const captureCurrentStep = () => {
      const readNum = (id, key) => {
        const el = document.getElementById(id);
        if (el && el.value !== '') b[key] = Number(el.value);
      };
      const readStr = (id, key) => {
        const el = document.getElementById(id);
        if (el) b[key] = el.value;
      };
      readNum('bXmin', 'x_min');
      readNum('bXmax', 'x_max');
      readNum('bTmin', 't_min');
      readNum('bTmax', 't_max');
      readStr('bEq', 'equation');
      readNum('bInvInit', 'inverse_init');
      readStr('bIc', 'ic_expr');
      readStr('bIcd', 'ic_deriv_expr');
      readStr('bBcl', 'bc_left_expr');
      readStr('bBcr', 'bc_right_expr');
      readStr('bCsv', 'csv_observations');
      readNum('bPredX', 'pred_x');
      readNum('bPredT', 'pred_t');
    };

    document.querySelectorAll('[data-b-goto]').forEach(btn => {
      btn.addEventListener('click', () => {
        captureCurrentStep();
        b.step = Number(btn.dataset.bGoto);
        renderView();
      });
    });

    document.querySelectorAll('[data-b-mode]').forEach(btn => {
      btn.addEventListener('click', () => {
        captureCurrentStep();
        b.mode = btn.dataset.bMode;
        renderView();
      });
    });

    document.querySelectorAll('[data-b-preset]').forEach(btn => {
      btn.addEventListener('click', () => {
        const key = btn.dataset.bPreset;
        const p = BUILDER_PRESETS[key];
        if (!p) return;
        Object.assign(b, p, { preset: key, result: null, pred_out: null, error: null });
        renderView();
      });
    });

    document.querySelectorAll('[data-insert-tok]').forEach(btn => {
      btn.addEventListener('click', () => {
        const input = document.getElementById('bEq');
        if (!input) return;
        const tok = btn.dataset.insertTok;
        const start = input.selectionStart ?? input.value.length;
        const end = input.selectionEnd ?? input.value.length;
        input.value = input.value.slice(0, start) + tok + input.value.slice(end);
        b.equation = input.value;
        input.focus();
        input.setSelectionRange(start + tok.length, start + tok.length);
      });
    });

    const invSw = document.getElementById('bInvSwitch');
    if (invSw) {
      invSw.addEventListener('click', () => {
        captureCurrentStep();
        b.use_inverse_param = !b.use_inverse_param;
        renderView();
      });
    }

    const bindSlider = (id, key, valId) => {
      const el = document.getElementById(id);
      if (!el) return;
      el.addEventListener('input', () => {
        b[key] = Number(el.value);
        document.getElementById(valId).textContent = String(b[key]);
      });
    };
    bindSlider('bWidth', 'hidden_width', 'bWidthVal');
    bindSlider('bCol', 'collocation_points', 'bColVal');
    bindSlider('bEp', 'epochs', 'bEpVal');
    bindSlider('bLb', 'lbfgs_iters', 'bLbVal');

    const trainBtn = document.getElementById('bTrainBtn');
    if (trainBtn) {
      trainBtn.addEventListener('click', async () => {
        captureCurrentStep();
        b.running = true;
        b.error = null;
        b.pred_out = null;
        renderView();
        try {
          b.result = await apiPost('/api/builder/train', {
            mode: b.mode,
            x_min: b.x_min,
            x_max: b.x_max,
            t_min: b.t_min,
            t_max: b.t_max,
            equation: b.equation,
            ic_expr: b.ic_expr,
            ic_deriv_expr: b.ic_deriv_expr,
            bc_left_expr: b.bc_left_expr,
            bc_right_expr: b.bc_right_expr,
            use_inverse_param: b.use_inverse_param,
            inverse_init: b.inverse_init,
            csv_observations: b.csv_observations,
            hidden_width: b.hidden_width,
            collocation_points: b.collocation_points,
            epochs: b.epochs,
            lbfgs_iters: b.lbfgs_iters
          });
          // Automatically evaluate initial prediction point
          b.pred_x = 0.5 * (b.x_min + b.x_max);
          b.pred_t = 0.5 * (b.t_min + b.t_max);
          b.pred_out = await apiPost('/api/builder/predict', {
            model_id: b.result.model_id,
            x: b.pred_x,
            t: b.pred_t
          });
        } catch (e) {
          b.error = e.message;
        } finally {
          b.running = false;
          renderView();
        }
      });
    }

    const predBtn = document.getElementById('bPredictBtn');
    if (predBtn && res) {
      predBtn.addEventListener('click', async () => {
        captureCurrentStep();
        b.pred_err = null;
        try {
          b.pred_out = await apiPost('/api/builder/predict', {
            model_id: res.model_id,
            x: b.pred_x,
            t: b.pred_t
          });
        } catch (e) {
          b.pred_err = e.message;
        }
        renderView();
      });
    }

    const expBtn = document.getElementById('bExportCsvBtn');
    if (expBtn && res) {
      expBtn.addEventListener('click', () => {
        const lines = ['coord,u_predicted'];
        res.preview_curve.forEach(pt => lines.push(`${pt.coord},${pt.predicted}`));
        downloadFile(`synapse_${res.model_id}_predictions.csv`, lines.join('\n'), 'text/csv');
      });
    }
  }

  // === View 2: PINN & PDE Studio ===
  function renderPinn() {
    const p = state.pinn;
    const res = p.result;

    pageRoot.innerHTML = `
      <div class="page-head">
        <div>
          <h1 class="page-title">PINN &amp; PDE solver</h1>
          <p class="page-subtitle">Train physics-informed neural networks with exact mixed-mode second derivatives, Adam, and L-BFGS in native Rust.</p>
        </div>
        <div style="display:flex;gap:8px;flex-wrap:wrap;">
          ${res ? '<button type="button" class="btn btn-secondary btn-md" id="pinnCsvBtn">Export CSV</button>' : ''}
          <button type="button" class="btn btn-primary btn-md" id="runPinnBtn" ${p.running ? 'disabled' : ''}>
            ${p.running ? 'Training in Rust...' : 'Run PINN solver'}
          </button>
        </div>
      </div>

      <section class="surface-card">
        <div class="card-header">
          <div>
            <h2 class="card-title">Equation and solver configuration</h2>
            <p class="card-subtitle">Select an analytical benchmark or inverse diffusion problem</p>
          </div>
          <div class="segmented" role="group" aria-label="Select PDE benchmark">
            ${[
              ['heat', 'Heat 1D'],
              ['val02_heat', 'VAL-02 (nu=0.4)'],
              ['decay', 'Decay ODE'],
              ['harmonic', 'Harmonic'],
              ['poisson', 'Poisson 1D'],
              ['inverse_heat', 'Inverse heat']
            ]
              .map(
                ([id, label]) =>
                  `<button type="button" class="seg-btn" data-pinn-prob="${id}" aria-pressed="${p.problem === id}">${label}</button>`
              )
              .join('')}
          </div>
        </div>
        <div class="card-body">
          <div class="form-grid">
            <div class="field">
              <label for="pinnAlpha">Diffusivity alpha / nu <span class="field-val" id="pinnAlphaVal">${p.alpha.toFixed(2)}</span></label>
              <input class="slider" id="pinnAlpha" type="range" min="0.05" max="0.50" step="0.05" value="${p.alpha}" />
            </div>
            <div class="field">
              <label for="pinnCol">Collocation points <span class="field-val" id="pinnColVal">${p.collocation_points}</span></label>
              <input class="slider" id="pinnCol" type="range" min="40" max="240" step="20" value="${p.collocation_points}" />
            </div>
            <div class="field">
              <label for="pinnEpochs">Adam epochs <span class="field-val" id="pinnEpochsVal">${p.epochs}</span></label>
              <input class="slider" id="pinnEpochs" type="range" min="200" max="1000" step="100" value="${p.epochs}" />
            </div>
            <div class="field">
              <label for="pinnLbfgs">L-BFGS polish iters <span class="field-val" id="pinnLbfgsVal">${p.lbfgs_iters}</span></label>
              <input class="slider" id="pinnLbfgs" type="range" min="0" max="180" step="20" value="${p.lbfgs_iters}" />
            </div>
          </div>
          <div style="margin-top:16px;display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:12px;">
            <button type="button" class="arc-switch" id="rarSwitch" role="switch" aria-checked="${p.use_rar}">
              <span class="switch-track"><span class="switch-thumb"></span></span>
              <span>Residual-based adaptive refinement (RAR)</span>
            </button>
            <span style="font-size:var(--text-xs);color:var(--text-muted);">Backend: f64 DiffJet2 mixed-mode AD</span>
          </div>
        </div>
      </section>

      ${p.error ? `<div class="alert" data-tone="danger"><strong>Solver error:</strong> ${esc(p.error)}</div>` : ''}

      ${
        p.running
          ? `<div class="surface-card"><div class="card-body" aria-busy="true"><div class="skeleton" style="width:45%;margin-bottom:12px;"></div><div class="skeleton" style="height:200px;"></div></div></div>`
          : res
          ? `
        <section class="metric-grid">
          <div class="metric-card">
            <span class="kpi-label">Relative L2 error</span>
            <span class="kpi-value">${fmtSci(res.metrics.relative_l2_error)}</span>
            <span class="kpi-delta" data-tone="${res.metrics.relative_l2_error < 1e-2 ? 'success' : 'warning'}">${res.metrics.relative_l2_error < 1e-2 ? 'Passes VAL-02 gate' : 'Refine epochs'}</span>
          </div>
          <div class="metric-card">
            <span class="kpi-label">R-squared accuracy</span>
            <span class="kpi-value">${res.metrics.r_squared.toFixed(6)}</span>
            <span class="kpi-delta">RMSE ${fmtSci(res.metrics.rmse)}</span>
          </div>
          <div class="metric-card">
            <span class="kpi-label">Max absolute error</span>
            <span class="kpi-value">${fmtSci(res.metrics.max_abs_error)}</span>
            <span class="kpi-delta">Final loss ${fmtSci(res.final_loss)}</span>
          </div>
          <div class="metric-card">
            <span class="kpi-label">${res.alpha_identified !== null ? 'Identified alpha' : 'Rust solve time'}</span>
            <span class="kpi-value">${res.alpha_identified !== null ? res.alpha_identified.toFixed(5) : res.elapsed_secs.toFixed(2) + ' s'}</span>
            <span class="kpi-delta" data-tone="success">${res.alpha_error_pct !== null ? 'Param error ' + res.alpha_error_pct.toFixed(2) + '%' : res.equation}</span>
          </div>
        </section>

        <section class="grid-2">
          <div class="surface-card">
            <div class="card-header">
              <div>
                <h2 class="card-title">PINN prediction vs analytical ground truth</h2>
                <p class="card-subtitle">${esc(res.slice_label)}</p>
              </div>
            </div>
            <div class="card-body">
              <div class="chart-toolbar">
                <div class="chart-legend">
                  <span class="legend-item"><span class="legend-line"></span>PINN u_theta</span>
                  <span class="legend-item"><span class="legend-line s2"></span>Analytical exact u*</span>
                </div>
              </div>
              <div class="chart-box">
                ${buildDualLineSvg(res.solution_curve, 'x', 'predicted', 'exact', {
                  ariaLabel: 'PINN prediction versus analytical solution'
                })}
              </div>
            </div>
          </div>

          <div class="surface-card">
            <div class="card-header">
              <div>
                <h2 class="card-title">Training loss convergence (log10)</h2>
                <p class="card-subtitle">Composite total loss across Adam epochs</p>
              </div>
            </div>
            <div class="card-body">
              <div class="chart-toolbar">
                <div class="chart-legend">
                  <span class="legend-item"><span class="legend-line"></span>log10(Total loss)</span>
                  <span class="legend-item"><span class="legend-line s2"></span>log10(Physics residual)</span>
                </div>
              </div>
              <div class="chart-box">
                ${buildDualLineSvg(
                  res.loss_curve.map(pt => ({
                    epoch: pt.epoch,
                    logTotal: Math.log10(Math.max(pt.total, 1e-12)),
                    logPhys: Math.log10(Math.max(pt.physics, 1e-12))
                  })),
                  'epoch',
                  'logTotal',
                  'logPhys',
                  { logY: true, xDecimals: 0, ariaLabel: 'Training loss curve' }
                )}
              </div>
            </div>
          </div>
        </section>
      `
          : `<div class="surface-card"><div class="card-body" style="color:var(--text-secondary);font-size:var(--text-sm);">Configure an ODE or PDE above and click <strong>Run PINN solver</strong> to train in Rust and compare against the closed-form analytical solution.</div></div>`
      }
    `;

    document.querySelectorAll('[data-pinn-prob]').forEach(btn => {
      btn.addEventListener('click', () => {
        p.problem = btn.dataset.pinnProb;
        if (p.problem === 'val02_heat') p.alpha = 0.4;
        renderView();
      });
    });

    const bindSlider = (id, key, valId, fmt) => {
      const el = document.getElementById(id);
      if (!el) return;
      el.addEventListener('input', () => {
        p[key] = Number(el.value);
        document.getElementById(valId).textContent = fmt(p[key]);
      });
    };
    bindSlider('pinnAlpha', 'alpha', 'pinnAlphaVal', v => v.toFixed(2));
    bindSlider('pinnCol', 'collocation_points', 'pinnColVal', v => String(v));
    bindSlider('pinnEpochs', 'epochs', 'pinnEpochsVal', v => String(v));
    bindSlider('pinnLbfgs', 'lbfgs_iters', 'pinnLbfgsVal', v => String(v));

    document.getElementById('rarSwitch').addEventListener('click', () => {
      p.use_rar = !p.use_rar;
      renderView();
    });

    document.getElementById('runPinnBtn').addEventListener('click', async () => {
      p.running = true;
      p.error = null;
      renderView();
      try {
        p.result = await apiPost('/api/pinn/run', {
          problem: p.problem,
          alpha: p.alpha,
          collocation_points: p.collocation_points,
          epochs: p.epochs,
          lbfgs_iters: p.lbfgs_iters,
          use_rar: p.use_rar
        });
      } catch (e) {
        p.error = e.message;
      } finally {
        p.running = false;
        renderView();
      }
    });

    const csvBtn = document.getElementById('pinnCsvBtn');
    if (csvBtn && res) {
      csvBtn.addEventListener('click', () => {
        const lines = ['x,u_predicted,u_exact,abs_error'];
        res.solution_curve.forEach(pt =>
          lines.push(`${pt.x},${pt.predicted},${pt.exact},${pt.abs_error}`)
        );
        downloadFile(`synapse_pinn_${p.problem}.csv`, lines.join('\n'), 'text/csv');
      });
    }
  }

  // === View 3: Memory & Planner Lab (PRD Runtime + Verifier) ===
  function renderPlanner() {
    const pl = state.planner;
    const pr = pl.planResult;
    const sw = pl.cnnSweep;
    const ck = pl.ckptMlp;

    pageRoot.innerHTML = `
      <div class="page-head">
        <div>
          <h1 class="page-title">Memory &amp; planner</h1>
          <p class="page-subtitle">Joint tile-and-checkpoint planning with independent witness verification, Bellman-Ford oracle checks, and CPU memory sweeps.</p>
        </div>
        <button type="button" class="btn btn-primary btn-md" id="runPlannerAllBtn" ${pl.busy ? 'disabled' : ''}>
          ${pl.busy ? 'Running Rust runtime...' : 'Run planner and sweeps'}
        </button>
      </div>

      ${pl.error ? `<div class="alert" data-tone="danger">${esc(pl.error)}</div>` : ''}

      <section class="surface-card">
        <div class="card-header">
          <div>
            <h2 class="card-title">PRD 4.7 Joint tile + checkpoint oracle</h2>
            <p class="card-subtitle">Slide budget to test feasibility transitions (try budget 15, 18, 20, or 24)</p>
          </div>
          <div style="display:flex;align-items:center;gap:12px;">
            <label for="budgetSlider" style="font-size:var(--text-xs);color:var(--text-secondary);">Budget: <strong class="tabular" style="font-weight:500;color:var(--foreground);" id="budgetVal">${pl.budget_units} units</strong></label>
            <input class="slider" id="budgetSlider" type="range" min="12" max="26" step="1" value="${pl.budget_units}" style="width:150px;" />
            <button type="button" class="btn btn-secondary" id="replanBtn" ${pl.busy ? 'disabled' : ''}>Verify plan</button>
          </div>
        </div>
        <div class="card-body">
          ${
            pr
              ? `
            <div class="grid-2">
              ${[pr.joint, pr.fastest_first]
                .map(
                  s => `
                <div class="surface-card">
                  <div class="card-header">
                    <h3 class="card-title">${esc(s.policy)}</h3>
                    <span class="badge" data-tone="${s.feasible ? 'success' : 'danger'}">${esc(s.status)}</span>
                  </div>
                  <div class="card-body" style="display:grid;gap:12px;">
                    <div class="kv-grid">
                      <div class="kv-cell"><span class="kv-k">Verified cost</span><span class="kv-v">${s.verified_cost ?? 'Infeasible'}</span></div>
                      <div class="kv-cell"><span class="kv-k">Bellman-Ford oracle</span><span class="kv-v">${s.bellman_ford_cost ?? 'Infeasible'}</span></div>
                      <div class="kv-cell"><span class="kv-k">Verified peak</span><span class="kv-v">${s.verified_peak ?? 'n/a'} units</span></div>
                      <div class="kv-cell"><span class="kv-k">Recomputations</span><span class="kv-v">${s.recompute_count}</span></div>
                    </div>
                    ${
                      s.feasible
                        ? `<div class="trace-list">${s.actions.map(a => `<span class="trace-step">${esc(a)}</span>`).join('')}</div>`
                        : `<div class="alert" data-tone="warning">${esc(s.reason || 'Budget infeasible')}</div>`
                    }
                  </div>
                </div>`
                )
                .join('')}
            </div>
            <p style="margin:12px 0 0;font-size:var(--text-xs);color:var(--text-muted);">Graph structural hash: <span class="tabular">${esc(pr.graph_hash)}</span> (checked independently by synapse-verify)</p>
          `
              : `<p style="margin:0;color:var(--text-secondary);font-size:var(--text-sm);">Click <strong>Verify plan</strong> to compare Joint Tile+Checkpoint against Fastest-Kernel-First and cross-check with Bellman-Ford.</p>`
          }
        </div>
      </section>

      <section class="grid-2">
        <div class="surface-card">
          <div class="card-header">
            <div>
              <h2 class="card-title">Tiled Conv2D sweep [1, 160, 160, 16]</h2>
              <p class="card-subtitle">Native Rust FP32 2-layer CNN workspace reduction</p>
            </div>
            ${sw ? `<span class="badge" data-tone="success">${sw.workspace_reduction_factor.toFixed(1)}x smaller</span>` : ''}
          </div>
          <div class="table-scroll">
            ${
              sw
                ? `
              <table class="data-table">
                <thead><tr><th>Candidate</th><th class="num">Workspace MiB</th><th class="num">Payload MiB</th><th class="num">Time ms</th><th class="num">Max error</th></tr></thead>
                <tbody>
                  ${sw.rows
                    .map(
                      r => `<tr><td>${esc(r.label)}</td><td class="num">${r.workspace_mib.toFixed(4)}</td><td class="num">${r.tensor_payload_mib.toFixed(4)}</td><td class="num">${r.elapsed_ms.toFixed(1)}</td><td class="num">${fmtSci(r.max_abs_error)}</td></tr>`
                    )
                    .join('')}
                </tbody>
              </table>`
                : `<div class="card-body" style="color:var(--text-secondary);font-size:var(--text-sm);">Run planner and sweeps to measure workspace tiling live on your CPU.</div>`
            }
          </div>
        </div>

        <div class="surface-card">
          <div class="card-header">
            <div>
              <h2 class="card-title">Checkpointed 32-layer MLP (FP64)</h2>
              <p class="card-subtitle">Sublinear activation memory vs exact gradient parity</p>
            </div>
            ${ck ? `<span class="badge" data-tone="info">${ck.activation_reduction_factor.toFixed(2)}x act drop</span>` : ''}
          </div>
          <div class="table-scroll">
            ${
              ck
                ? `
              <table class="data-table">
                <thead><tr><th>Schedule</th><th class="num">Act MiB</th><th class="num">Payload MiB</th><th class="num">Fwd ops</th><th class="num">Max grad err</th></tr></thead>
                <tbody>
                  ${ck.rows
                    .map(
                      r => `<tr><td>${esc(r.label)}</td><td class="num">${r.activation_mib.toFixed(4)}</td><td class="num">${r.payload_mib.toFixed(4)}</td><td class="num">${r.forward_evals}</td><td class="num">${fmtSci(r.max_grad_err)}</td></tr>`
                    )
                    .join('')}
                </tbody>
              </table>`
                : `<div class="card-body" style="color:var(--text-secondary);font-size:var(--text-sm);">Run planner and sweeps to verify 32-layer activation checkpointing parity.</div>`
            }
          </div>
        </div>
      </section>
    `;

    const slider = document.getElementById('budgetSlider');
    slider.addEventListener('input', () => {
      pl.budget_units = Number(slider.value);
      document.getElementById('budgetVal').textContent = `${pl.budget_units} units`;
    });

    document.getElementById('replanBtn').addEventListener('click', async () => {
      pl.busy = true;
      pl.error = null;
      renderView();
      try {
        pl.planResult = await apiPost('/api/planner/run', { budget_units: pl.budget_units });
      } catch (e) {
        pl.error = e.message;
      } finally {
        pl.busy = false;
        renderView();
      }
    });

    document.getElementById('runPlannerAllBtn').addEventListener('click', async () => {
      pl.busy = true;
      pl.error = null;
      renderView();
      try {
        const [pRes, cRes, mRes] = await Promise.all([
          apiPost('/api/planner/run', { budget_units: pl.budget_units }),
          apiPost('/api/planner/cnn-sweep', {}),
          apiPost('/api/planner/checkpoint-mlp', {})
        ]);
        pl.planResult = pRes;
        pl.cnnSweep = cRes;
        pl.ckptMlp = mRes;
      } catch (e) {
        pl.error = e.message;
      } finally {
        pl.busy = false;
        renderView();
      }
    });
  }

  // === View 4: CNN-F1 Trainer ===
  function renderCnn() {
    const c = state.cnn;
    const res = c.result;

    pageRoot.innerHTML = `
      <div class="page-head">
        <div>
          <h1 class="page-title">CNN-F1 trainer</h1>
          <p class="page-subtitle">PRD Section 3.1 classifier (52,138 FP32 parameters) with microbatch gradient accumulation and budgeted tiled Conv2D.</p>
        </div>
        <div style="display:flex;gap:8px;flex-wrap:wrap;">
          ${res ? '<button type="button" class="btn btn-secondary btn-md" id="downloadManifestBtn">Download manifest JSON</button>' : ''}
          <button type="button" class="btn btn-primary btn-md" id="runCnnBtn" ${c.running ? 'disabled' : ''}>
            ${c.running ? 'Training CNN-F1...' : 'Train CNN-F1'}
          </button>
        </div>
      </div>

      <section class="surface-card">
        <div class="card-header">
          <h2 class="card-title">Training and budget controls</h2>
          <span class="badge" data-tone="info">52,138 FP32 params</span>
        </div>
        <div class="card-body">
          <div class="form-grid">
            <div class="field">
              <label for="cnnEff">Effective batch <span class="field-val" id="cnnEffVal">${c.effective_batch}</span></label>
              <input class="slider" id="cnnEff" type="range" min="8" max="32" step="4" value="${c.effective_batch}" />
            </div>
            <div class="field">
              <label for="cnnMb">Microbatch size <span class="field-val" id="cnnMbVal">${c.microbatch}</span></label>
              <input class="slider" id="cnnMb" type="range" min="1" max="16" step="1" value="${c.microbatch}" />
            </div>
            <div class="field">
              <label for="cnnTile">Conv2D tile rows <span class="field-val" id="cnnTileVal">${c.tile_rows}</span></label>
              <input class="slider" id="cnnTile" type="range" min="1" max="28" step="1" value="${c.tile_rows}" />
            </div>
            <div class="field">
              <label for="cnnSteps">Optimization steps <span class="field-val" id="cnnStepsVal">${c.steps}</span></label>
              <input class="slider" id="cnnSteps" type="range" min="4" max="16" step="2" value="${c.steps}" />
            </div>
          </div>
        </div>
      </section>

      ${c.error ? `<div class="alert" data-tone="danger">${esc(c.error)}</div>` : ''}

      ${
        res
          ? `
        <section class="metric-grid">
          <div class="metric-card">
            <span class="kpi-label">Final cross-entropy loss</span>
            <span class="kpi-value">${res.final_loss.toFixed(4)}</span>
            <span class="kpi-delta" data-tone="success">Fused stable log-softmax</span>
          </div>
          <div class="metric-card">
            <span class="kpi-label">Top-1 accuracy</span>
            <span class="kpi-value">${(res.final_accuracy * 100).toFixed(1)}%</span>
            <span class="kpi-delta">Effective batch ${res.effective_batch}</span>
          </div>
          <div class="metric-card">
            <span class="kpi-label">Peak tiled workspace</span>
            <span class="kpi-value">${res.peak_workspace_mib.toFixed(4)} MiB</span>
            <span class="kpi-delta" data-tone="info">Tile ${res.tile_rows} rows, mb ${res.microbatch}</span>
          </div>
          <div class="metric-card">
            <span class="kpi-label">Budget violations</span>
            <span class="kpi-value">${res.manifest.memory_report.budget_violations}</span>
            <span class="kpi-delta" data-tone="success">Pre-allocation guard active</span>
          </div>
        </section>

        <section class="surface-card">
          <div class="card-header">
            <h2 class="card-title">Training loss and accuracy curve</h2>
            <span class="badge" data-tone="success">Standalone Rust CPU</span>
          </div>
          <div class="card-body">
            <div class="chart-toolbar">
              <div class="chart-legend">
                <span class="legend-item"><span class="legend-line"></span>Cross-entropy loss</span>
                <span class="legend-item"><span class="legend-line s2"></span>Top-1 accuracy (0 to 1)</span>
              </div>
            </div>
            <div class="chart-box">
              ${buildDualLineSvg(res.history, 'step', 'loss', 'accuracy', {
                yMin: 0,
                xDecimals: 0,
                ariaLabel: 'CNN-F1 loss and accuracy curve'
              })}
            </div>
          </div>
        </section>
      `
          : `<div class="surface-card"><div class="card-body" style="color:var(--text-secondary);font-size:var(--text-sm);">Configure microbatch and tile size above, then click <strong>Train CNN-F1</strong> to run live FP32 training in Rust and generate a reproducibility manifest.</div></div>`
      }
    `;

    const bind = (id, key, valId) => {
      const el = document.getElementById(id);
      el.addEventListener('input', () => {
        c[key] = Number(el.value);
        document.getElementById(valId).textContent = String(c[key]);
      });
    };
    bind('cnnEff', 'effective_batch', 'cnnEffVal');
    bind('cnnMb', 'microbatch', 'cnnMbVal');
    bind('cnnTile', 'tile_rows', 'cnnTileVal');
    bind('cnnSteps', 'steps', 'cnnStepsVal');

    document.getElementById('runCnnBtn').addEventListener('click', async () => {
      c.running = true;
      c.error = null;
      renderView();
      try {
        c.result = await apiPost('/api/cnn/train', {
          effective_batch: c.effective_batch,
          microbatch: c.microbatch,
          tile_rows: c.tile_rows,
          steps: c.steps,
          workspace_budget_mib: c.workspace_budget_mib
        });
      } catch (e) {
        c.error = e.message;
      } finally {
        c.running = false;
        renderView();
      }
    });

    const dlBtn = document.getElementById('downloadManifestBtn');
    if (dlBtn && res) {
      dlBtn.addEventListener('click', () => {
        downloadFile(
          'synapse-cnn-f1-manifest.json',
          JSON.stringify(res.manifest, null, 2),
          'application/json'
        );
      });
    }
  }

  // === View 5: Corrosion & Asset Integrity ===
  function renderInspections(co) {
    const result = co.evaluation;
    pageRoot.innerHTML = `
      <div class="page-head">
        <div>
          <h1 class="page-title">Corrosion integrity</h1>
          <p class="page-subtitle">External corrosion · 32 pipe joints · Four in-line inspections per joint</p>
        </div>
        <button type="button" class="btn btn-secondary btn-md" id="openDemo">Open synthetic ILI/UT demo</button>
      </div>
      <section class="surface-card">
        <div class="card-header">
          <div>
            <h2 class="card-title">Can the first three inspections predict the fourth?</h2>
            <p class="card-subtitle">For each joint, compare a hybrid model with reusing the last reading. The forecast spans two years.</p>
          </div>
          <a class="btn btn-secondary btn-md" href="/api/corrosion/ili.csv" download="ili.csv">Sample CSV</a>
        </div>
        <div class="card-body">
          <p>We estimate minimum wall thickness by subtracting the deepest reported defect from the nominal wall thickness.
            The deepest defect can change between inspections. These estimates cannot establish safe service life.</p>
          <p class="card-subtitle">Adapted from <a href="https://doi.org/10.17632/c2h2jf5c54.1" target="_blank" rel="noopener">Yarveisy, Khan &amp; Abbassi (2021)</a>
            · <a href="https://creativecommons.org/licenses/by/4.0/" target="_blank" rel="noopener">CC BY 4.0</a></p>
          <div style="margin-top:16px;">
            ${result ? '<button type="button" class="btn btn-secondary btn-md" id="saveForecasts">Export predictions</button>' :
              `<button type="button" class="btn btn-primary btn-md" id="evalSample" ${co.evaluating ? 'disabled' : ''}>
                ${co.evaluating ? 'Evaluating joints…' : 'Evaluate ILI sample'}</button>`}
          </div>
        </div>
      </section>
      ${co.evaluationError ? `<div class="alert" data-tone="danger">${esc(co.evaluationError)}</div>` : ''}
      ${result ? `
        <section class="surface-card">
          <div class="card-header">
            <div>
              <h2 class="card-title">Forecast errors at the fourth inspection</h2>
              <p class="card-subtitle">Lower is better · Constant prior of ${result.prior_mm_per_year} mm/year · One forecast per joint</p>
            </div>
          </div>
          <div class="table-scroll"><table class="data-table">
            <thead><tr><th>Method</th><th class="num">MAE (mm)</th><th class="num">RMSE (mm)</th></tr></thead>
            <tbody>
              <tr><td>Hybrid model</td><td class="num">${result.mae_mm.toFixed(4)}</td><td class="num">${result.rmse_mm.toFixed(4)}</td></tr>
              <tr><td>Last reading</td><td class="num">${result.persistence_mae_mm.toFixed(4)}</td><td class="num">${result.persistence_rmse_mm.toFixed(4)}</td></tr>
            </tbody>
          </table></div>
        </section>
        <section class="surface-card">
          <div class="card-header"><h2 class="card-title">Minimum wall thickness by joint (mm)</h2></div>
          <div class="table-scroll"><table class="data-table">
            <thead><tr><th>Joint</th><th class="num">Last reading</th><th class="num">Hybrid</th><th class="num">Observed</th><th class="num">Hybrid − observed</th></tr></thead>
            <tbody>${result.forecasts.map(f => `<tr><td>${f.joint_id}</td>
              ${[f.last_mm, f.predicted_mm, f.observed_mm, f.error_mm].map(v => `<td class="num">${v.toFixed(3)}</td>`).join('')}</tr>`).join('')}</tbody>
          </table></div>
        </section>` : ''}
    `;
    document.getElementById('openDemo').onclick = () => { co.sample = false; renderView(); };
    if (result) {
      document.getElementById('saveForecasts').onclick = () => {
        const rows = result.forecasts;
        const keys = Object.keys(rows[0]);
        const lines = [keys.join(','), ...rows.map(row => keys.map(key => row[key]).join(','))];
        downloadFile('ili-forecasts.csv', lines.join('\n'), 'text/csv');
      };
      return;
    }
    document.getElementById('evalSample').onclick = async () => {
      co.evaluating = true;
      co.evaluationError = null;
      renderView();
      try {
        co.evaluation = await apiPost('/api/corrosion/evaluate');
      } catch (err) {
        co.evaluationError = err.message;
      } finally {
        co.evaluating = false;
        if (state.view === 'corrosion' && co.sample) renderView();
      }
    };
  }

  function renderCorrosion() {
    const co = state.corrosion;
    if (co.sample) return renderInspections(co);
    const res = co.result;

    pageRoot.innerHTML = `
      <div class="page-head">
        <div>
          <h1 class="page-title">Corrosion integrity</h1>
          <p class="page-subtitle">Synthetic ILI/UT demo · Illustrative lifetime and probability estimates</p>
        </div>
        <div style="display:flex;gap:8px;flex-wrap:wrap;">
          <button type="button" class="btn btn-secondary btn-md" id="openSample">Back to ILI sample</button>
          ${res ? '<button type="button" class="btn btn-secondary btn-md" id="corrCsvBtn">Export CSV</button>' : ''}
          <button type="button" class="btn btn-primary btn-md" id="runCorrBtn" ${co.running ? 'disabled' : ''}>
            ${co.running ? 'Calibrating model...' : 'Run hybrid calibration'}
          </button>
        </div>
      </div>

      <section class="surface-card">
        <div class="card-header">
          <h2 class="card-title">Pipeline and operating conditions</h2>
          <div class="segmented" role="group" aria-label="Mechanistic baseline model">
            <button type="button" class="seg-btn" data-mech="constant" aria-pressed="${co.mechanistic_model === 'constant'}">Constant prior</button>
            <button type="button" class="seg-btn" data-mech="de_waard_milliams" aria-pressed="${co.mechanistic_model === 'de_waard_milliams'}">De Waard-Milliams CO2</button>
          </div>
        </div>
        <div class="card-body">
          <div class="form-grid">
            <div class="field">
              <label for="corrH0">Initial thickness (mm) <span class="field-val" id="corrH0Val">${co.initial_thickness_mm.toFixed(1)}</span></label>
              <input class="slider" id="corrH0" type="range" min="8.0" max="20.0" step="0.1" value="${co.initial_thickness_mm}" />
            </div>
            <div class="field">
              <label for="corrHmin">Min allowable (mm) <span class="field-val" id="corrHminVal">${co.min_allowable_thickness_mm.toFixed(1)}</span></label>
              <input class="slider" id="corrHmin" type="range" min="3.0" max="10.0" step="0.1" value="${co.min_allowable_thickness_mm}" />
            </div>
            <div class="field">
              <label for="corrPrior">Prior CR (mm/yr) <span class="field-val" id="corrPriorVal">${co.prior_rate.toFixed(2)}</span></label>
              <input class="slider" id="corrPrior" type="range" min="0.10" max="0.80" step="0.05" value="${co.prior_rate}" />
            </div>
            <div class="field">
              <label for="corrObs">Observed ILI/UT CR (mm/yr) <span class="field-val" id="corrObsVal">${co.observed_rate.toFixed(2)}</span></label>
              <input class="slider" id="corrObs" type="range" min="0.10" max="0.80" step="0.05" value="${co.observed_rate}" />
            </div>
            <div class="field">
              <label for="corrTemp">Temperature (C) <span class="field-val" id="corrTempVal">${co.temperature_c.toFixed(0)}</span></label>
              <input class="slider" id="corrTemp" type="range" min="25" max="110" step="5" value="${co.temperature_c}" />
            </div>
            <div class="field">
              <label for="corrPh">Fluid pH <span class="field-val" id="corrPhVal">${co.ph.toFixed(1)}</span></label>
              <input class="slider" id="corrPh" type="range" min="3.5" max="7.0" step="0.1" value="${co.ph}" />
            </div>
          </div>
        </div>
      </section>

      ${co.error ? `<div class="alert" data-tone="danger">${esc(co.error)}</div>` : ''}

      ${
        res
          ? `
        <section class="metric-grid">
          <div class="metric-card">
            <span class="kpi-label">Nominal remaining life</span>
            <span class="kpi-value">${res.nominal_life_years.toFixed(2)} yr</span>
            <span class="kpi-delta" data-tone="info">Band [${res.lower_life_years.toFixed(1)}, ${res.upper_life_years.toFixed(1)}] yr</span>
          </div>
          <div class="metric-card">
            <span class="kpi-label">Calibrated corrosion rate</span>
            <span class="kpi-value">${res.calibrated_rate_mm_per_year.toFixed(3)} mm/yr</span>
            <span class="kpi-delta" data-tone="success">${res.rate_correction_factor.toFixed(2)}x mechanistic prior</span>
          </div>
          <div class="metric-card">
            <span class="kpi-label">Mechanistic baseline</span>
            <span class="kpi-value">${res.mechanistic_rate_mm_per_year.toFixed(3)} mm/yr</span>
            <span class="kpi-delta">Guaranteed positive CR</span>
          </div>
          <div class="metric-card">
            <span class="kpi-label">Composite training loss</span>
            <span class="kpi-value">${fmtSci(res.final_loss)}</span>
            <span class="kpi-delta" data-tone="success">Monotonicity enforced</span>
          </div>
        </section>

        <section class="grid-2">
          <div class="surface-card">
            <div class="card-header">
              <div>
                <h2 class="card-title">Wall thickness forecast and sensitivity band</h2>
                <p class="card-subtitle">Red dashed line marks minimum allowable thickness (${res.min_allowable_thickness_mm.toFixed(1)} mm)</p>
              </div>
            </div>
            <div class="card-body">
              <div class="chart-box">
                ${buildDualLineSvg(res.trajectory, 'time_years', 'thickness_nominal_mm', null, {
                  bandLowerKey: 'thickness_lower_mm',
                  bandUpperKey: 'thickness_upper_mm',
                  thresholdY: res.min_allowable_thickness_mm,
                  yMin: 0,
                  yMax: res.initial_thickness_mm + 1,
                  xDecimals: 0,
                  ariaLabel: 'Wall thickness degradation forecast'
                })}
              </div>
            </div>
          </div>

          <div class="surface-card">
            <div class="card-header">
              <div>
                <h2 class="card-title">Monte Carlo failure probability P(h &le; h_min)</h2>
                <p class="card-subtitle">500 rate perturbation samples over service horizon</p>
              </div>
            </div>
            <div class="card-body">
              <div class="chart-box">
                ${buildDualLineSvg(
                  res.trajectory.map(pt => ({
                    t: pt.time_years,
                    pof: pt.failure_probability * 100
                  })),
                  't',
                  'pof',
                  null,
                  { yMin: 0, yMax: 100, xDecimals: 0, ariaLabel: 'Probability of failure curve' }
                )}
              </div>
            </div>
          </div>
        </section>
      `
          : `<div class="surface-card"><div class="card-body" style="color:var(--text-secondary);font-size:var(--text-sm);">Adjust pipeline thickness and operating conditions above, then click <strong>Run hybrid calibration</strong> to solve the physics-guided corrosion ODE in Rust.</div></div>`
      }
    `;

    document.getElementById('openSample').onclick = () => { co.sample = true; renderView(); };
    document.querySelectorAll('[data-mech]').forEach(btn => {
      btn.addEventListener('click', () => {
        co.mechanistic_model = btn.dataset.mech;
        renderView();
      });
    });

    const bind = (id, key, valId, fmt) => {
      const el = document.getElementById(id);
      el.addEventListener('input', () => {
        co[key] = Number(el.value);
        document.getElementById(valId).textContent = fmt(co[key]);
      });
    };
    bind('corrH0', 'initial_thickness_mm', 'corrH0Val', v => v.toFixed(1));
    bind('corrHmin', 'min_allowable_thickness_mm', 'corrHminVal', v => v.toFixed(1));
    bind('corrPrior', 'prior_rate', 'corrPriorVal', v => v.toFixed(2));
    bind('corrObs', 'observed_rate', 'corrObsVal', v => v.toFixed(2));
    bind('corrTemp', 'temperature_c', 'corrTempVal', v => v.toFixed(0));
    bind('corrPh', 'ph', 'corrPhVal', v => v.toFixed(1));

    document.getElementById('runCorrBtn').addEventListener('click', async () => {
      co.running = true;
      co.error = null;
      renderView();
      try {
        co.result = await apiPost('/api/corrosion/run', {
          initial_thickness_mm: co.initial_thickness_mm,
          min_allowable_thickness_mm: co.min_allowable_thickness_mm,
          mechanistic_model: co.mechanistic_model,
          prior_rate: co.prior_rate,
          observed_rate: co.observed_rate,
          horizon_years: co.horizon_years,
          temperature_c: co.temperature_c,
          ph: co.ph,
          pco2_bar: co.pco2_bar,
          water_cut: co.water_cut
        });
      } catch (e) {
        co.error = e.message;
      } finally {
        co.running = false;
        renderView();
      }
    });

    const csvBtn = document.getElementById('corrCsvBtn');
    if (csvBtn && res) {
      csvBtn.addEventListener('click', () => {
        const lines = ['time_years,nominal_mm,lower_mm,upper_mm,cr_mm_yr,pof'];
        res.trajectory.forEach(pt =>
          lines.push(
            `${pt.time_years},${pt.thickness_nominal_mm},${pt.thickness_lower_mm},${pt.thickness_upper_mm},${pt.corrosion_rate_mm_per_year},${pt.failure_probability}`
          )
        );
        downloadFile('synapse_corrosion_forecast.csv', lines.join('\n'), 'text/csv');
      });
    }
  }

  // === View 6: Doctor & AD Verification ===
  function renderDoctor() {
    const doc = state.doctor;
    const ad = state.adReport;

    pageRoot.innerHTML = `
      <div class="page-head">
        <div>
          <h1 class="page-title">Doctor &amp; AD checks</h1>
          <p class="page-subtitle">Hardware capability manifest, higher-order derivative verification, PRD VAL-03 witness, and VAL-04 identifiability checks.</p>
        </div>
        <button type="button" class="btn btn-primary btn-md" id="runAdChecksBtn">Run AD and VAL-03 checks</button>
      </div>

      ${
        doc
          ? `
        <section class="metric-grid">
          <div class="metric-card">
            <span class="kpi-label">Operating system</span>
            <span class="kpi-value">${esc(doc.os)} / ${esc(doc.arch)}</span>
            <span class="kpi-delta">${doc.logical_cpus} logical CPUs detected</span>
          </div>
          <div class="metric-card">
            <span class="kpi-label">Active backend</span>
            <span class="kpi-value">CPU reference</span>
            <span class="kpi-delta" data-tone="success">${esc(doc.backend_name)}</span>
          </div>
          <div class="metric-card">
            <span class="kpi-label">Python dependency</span>
            <span class="kpi-value">Zero</span>
            <span class="kpi-delta" data-tone="success">Standalone native Rust</span>
          </div>
          <div class="metric-card">
            <span class="kpi-label">Target memory profile</span>
            <span class="kpi-value">CPU-8G</span>
            <span class="kpi-delta">Host &le; 2 GiB, WS 64-128 MiB</span>
          </div>
        </section>

        <section class="surface-card">
          <div class="card-header">
            <h2 class="card-title">Versioned operator &amp; AD capability matrix</h2>
            <span class="badge" data-tone="info">Schema v1</span>
          </div>
          <div class="table-scroll">
            <table class="data-table">
              <thead><tr><th>Operator family</th><th>DTypes</th><th>Layouts</th><th>Max AD</th><th>Status</th></tr></thead>
              <tbody>
                ${doc.capabilities
                  .map(
                    c => `
                  <tr>
                    <td>${esc(c.op)}</td>
                    <td>${esc(c.dtypes.join(', '))}</td>
                    <td>${esc(c.layouts.join(', '))}</td>
                    <td>Order ${c.max_derivative_order}</td>
                    <td><span class="badge" data-tone="${c.status === 'verified' ? 'success' : 'warning'}">${esc(c.status)}</span></td>
                  </tr>`
                  )
                  .join('')}
              </tbody>
            </table>
          </div>
        </section>
      `
          : ''
      }

      ${
        ad
          ? `
        <section class="surface-card">
          <div class="card-header">
            <div>
              <h2 class="card-title">Live automatic differentiation &amp; VAL-03/04 verification</h2>
              <p class="card-subtitle">Computed directly inside the Rust engine against central finite differences and closed-form oracles</p>
            </div>
            <span class="badge" data-tone="${ad.all_passed ? 'success' : 'danger'}">${ad.all_passed ? 'All checks passed' : 'Check failed'}</span>
          </div>
          <div class="table-scroll">
            <table class="data-table">
              <thead><tr><th>Oracle check</th><th>AD output</th><th>Reference</th><th class="num">Absolute error</th><th>Status</th></tr></thead>
              <tbody>
                ${ad.checks
                  .map(
                    r => `
                  <tr>
                    <td>${esc(r.name)}<div style="font-size:var(--text-xs);color:var(--text-muted);">${esc(r.detail)}</div></td>
                    <td class="tabular">${esc(r.ad_value)}</td>
                    <td class="tabular">${esc(r.reference_value)}</td>
                    <td class="num">${fmtSci(r.error)}</td>
                    <td><span class="badge" data-tone="${r.passed ? 'success' : 'danger'}">${r.passed ? 'Pass' : 'Fail'}</span></td>
                  </tr>`
                  )
                  .join('')}
              </tbody>
            </table>
          </div>
          <div class="card-body" style="display:grid;gap:10px;">
            <div class="alert" data-tone="success"><span><strong>VAL-04 interior sensors:</strong> ${esc(ad.identifiability_ok)}</span></div>
            <div class="alert" data-tone="warning"><span><strong>VAL-04 negative dataset guard:</strong> ${esc(ad.identifiability_negative)}</span></div>
          </div>
        </section>
      `
          : ''
      }
    `;

    document.getElementById('runAdChecksBtn').addEventListener('click', runAdVerification);
  }

  async function runAdVerification() {
    const btn = document.getElementById('quickVerifyBtn');
    if (btn) btn.textContent = 'Checking...';
    try {
      state.adReport = await apiPost('/api/verify-ad', {});
      const badge = document.getElementById('engineBadge');
      if (badge) {
        badge.textContent = state.adReport.all_passed ? 'AD & VAL-03 verified' : 'AD check failed';
        badge.setAttribute('data-tone', state.adReport.all_passed ? 'success' : 'danger');
      }
    } finally {
      if (btn) btn.textContent = 'Verify AD';
      renderView();
    }
  }

  function navigate(view) {
    state.view = view;
    closeDrawer();
    shell.setAttribute('data-mobile-open', 'false');
    topbarTitle.textContent = VIEW_TITLES[view] || 'Overview';
    document.querySelectorAll('.nav-item').forEach(item => {
      if (item.dataset.view === view) item.setAttribute('aria-current', 'page');
      else item.removeAttribute('aria-current');
    });
    renderView();
  }

  function renderView() {
    switch (state.view) {
      case 'builder': renderBuilder(); break;
      case 'pinn': renderPinn(); break;
      case 'planner': renderPlanner(); break;
      case 'cnn': renderCnn(); break;
      case 'corrosion': renderCorrosion(); break;
      case 'doctor': renderDoctor(); break;
      default: renderOverview(); break;
    }
  }

  // === Shell Controls & Arc Keyboard Shortcuts ===
  document.querySelectorAll('.nav-item').forEach(btn => {
    btn.addEventListener('click', () => navigate(btn.dataset.view));
  });
  document.getElementById('brandBtn').addEventListener('click', () => navigate('overview'));
  document.getElementById('collapseBtn').addEventListener('click', () => {
    const cur = shell.getAttribute('data-collapsed') === 'true';
    shell.setAttribute('data-collapsed', String(!cur));
  });
  document.getElementById('mobileMenuBtn').addEventListener('click', () => {
    const open = shell.getAttribute('data-mobile-open') === 'true';
    shell.setAttribute('data-mobile-open', String(!open));
  });
  document.getElementById('mobileBackdrop').addEventListener('click', () => {
    shell.setAttribute('data-mobile-open', 'false');
  });
  document.getElementById('drawerCloseBtn').addEventListener('click', closeDrawer);
  document.getElementById('quickVerifyBtn').addEventListener('click', () => {
    navigate('doctor');
    runAdVerification();
  });

  // Theme & Accent Switching (Arc foundation.css tokens)
  document.getElementById('themeToggleBtn').addEventListener('click', () => {
    const html = document.documentElement;
    const next = html.getAttribute('data-theme') === 'dark' ? 'light' : 'dark';
    html.setAttribute('data-theme', next);
  });

  document.querySelectorAll('.accent-dot').forEach(btn => {
    btn.addEventListener('click', () => {
      const swatch = btn.dataset.swatch;
      document.documentElement.setAttribute('data-accent', swatch);
      document.querySelectorAll('.accent-dot').forEach(d => d.setAttribute('aria-pressed', String(d === btn)));
    });
  });

  // Sidebar Filter
  const navFilter = document.getElementById('navFilter');
  navFilter.addEventListener('input', () => {
    const q = navFilter.value.trim().toLowerCase();
    document.querySelectorAll('#primaryNav li').forEach(li => {
      const txt = li.textContent.toLowerCase();
      li.style.display = !q || txt.includes(q) ? '' : 'none';
    });
  });

  document.addEventListener('keydown', e => {
    const tag = document.activeElement ? document.activeElement.tagName : '';
    if (e.key === '[' && tag !== 'INPUT' && tag !== 'TEXTAREA') {
      e.preventDefault();
      const cur = shell.getAttribute('data-collapsed') === 'true';
      shell.setAttribute('data-collapsed', String(!cur));
    }
    if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
      e.preventDefault();
      shell.setAttribute('data-collapsed', 'false');
      navFilter.focus();
    }
    if (e.key === 'Escape') {
      closeDrawer();
      shell.setAttribute('data-mobile-open', 'false');
    }
  });

  // Boot: load live doctor & initial planner + AD status from Rust engine
  async function boot() {
    renderView();
    try {
      const [doc, ad, plan] = await Promise.all([
        apiGet('/api/doctor'),
        apiPost('/api/verify-ad', {}),
        apiPost('/api/planner/run', { budget_units: 20 })
      ]);
      state.doctor = doc;
      state.adReport = ad;
      state.planner.planResult = plan;
      const cpuEl = document.getElementById('sidebarCpuCount');
      if (cpuEl) cpuEl.textContent = `${doc.logical_cpus} CPUs`;
      renderView();
    } catch (err) {
      console.error('Boot fetch failed:', err);
    }
  }

  boot();
})();
