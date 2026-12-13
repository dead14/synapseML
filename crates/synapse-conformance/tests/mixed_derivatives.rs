use synapse_autodiff::run_val03_mixed_derivative_witness;
use synapse_equations::{analyze_heat_identifiability, PhysicalScaling, PositiveParamMap};

#[test]
fn gate02_val03_mixed_derivative_analytic_witness() {
    // Exact PRD Section 7.5.1 non-zero-residual test:
    // u_θ(x,t) = a * exp(-d*t) * sin(b*x + c) + e * x^2 * t
    let theta = [1.2, 2.1, 0.3, 0.7, 0.1];
    let nu = 0.4;
    let pts = vec![
        (0.15, 0.25),
        (0.42, 0.61),
        (0.73, 0.18),
        (0.88, 0.92),
        (0.51, 0.50),
    ];

    let report = run_val03_mixed_derivative_witness(theta, nu, &pts);

    // Ensure residual is genuinely non-zero so a broken graph cannot pass trivially
    assert!(
        report.mean_sq_residual > 0.5,
        "VAL-03 residual unexpectedly small: {}",
        report.mean_sq_residual
    );
    assert!(
        report.abs_error < 1e-11,
        "VAL-03 ∂L/∂b mismatch: AD={}, Analytic={}, err={:.3e}",
        report.ad_grad_b,
        report.analytic_grad_b,
        report.abs_error
    );
}

#[test]
fn gate02_val04_identifiability_and_negative_dataset_detection() {
    // Informative interior space-time observations
    let interior = vec![(0.25, 0.2), (0.5, 0.4), (0.75, 0.6), (0.5, 0.8)];
    let ok_rep = analyze_heat_identifiability(0.4, &interior, Some(0.01));
    assert!(ok_rep.locally_identifiable);
    assert!(ok_rep.fisher_information.unwrap() > 100.0);

    // Negative dataset: points solely at t = 0 or spatial boundaries x in {0, 1}
    // Analytical sensitivity ∂u*/∂ν = -π² t exp(-ν π² t) sin(π x) is identically 0!
    let unidentifiable = vec![(0.5, 0.0), (0.25, 0.0), (0.0, 0.5), (1.0, 0.8)];
    let bad_rep = analyze_heat_identifiability(0.4, &unidentifiable, Some(0.01));
    assert!(
        !bad_rep.locally_identifiable,
        "Boundary/t=0 dataset must be flagged as unidentifiable!"
    );
    assert!(bad_rep.sensitivity_l2_norm < 1e-12);
}

#[test]
fn gate02_nondimensionalization_and_positive_param_map() {
    let scaling = PhysicalScaling::new(2.0, 10.0, 100.0);
    let nu_phys = 0.04;
    let nu_tilde = scaling.dimless_diffusivity(nu_phys);
    // ν̃ = 0.04 * 10 / 2^2 = 0.1
    assert!((nu_tilde - 0.1).abs() < 1e-12);
    assert!((scaling.physical_diffusivity(nu_tilde) - nu_phys).abs() < 1e-12);

    let map = PositiveParamMap::new(1e-4);
    for target_nu in [0.005, 0.1, 0.4, 2.5] {
        let eta = map.inverse(target_nu);
        let recovered = map.forward(eta);
        assert!((recovered - target_nu).abs() < 1e-9);
        assert!(map.forward(-100.0) >= 1e-4);
    }
}
