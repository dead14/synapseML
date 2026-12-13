use synapse_physics::benchmarks;

#[test]
fn benchmark_exponential_decay_converges() {
    let report = benchmarks::run_exponential_decay(false).unwrap();
    assert!(
        report.metrics.relative_l2_error < 1e-2,
        "Exponential decay rel L2 too high:\n{report}"
    );
}

#[test]
fn benchmark_harmonic_oscillator_converges() {
    let report = benchmarks::run_harmonic_oscillator(false).unwrap();
    assert!(
        report.metrics.relative_l2_error < 2e-2,
        "Harmonic oscillator rel L2 too high:\n{report}"
    );
}

#[test]
fn benchmark_poisson_1d_converges() {
    let report = benchmarks::run_poisson_1d(false).unwrap();
    assert!(
        report.metrics.relative_l2_error < 1e-2,
        "Poisson 1D rel L2 too high:\n{report}"
    );
}

#[test]
fn benchmark_heat_equation_1d_converges() {
    let report = benchmarks::run_heat_equation_1d(false).unwrap();
    assert!(
        report.metrics.relative_l2_error < 2e-2,
        "Heat equation 1D rel L2 too high:\n{report}"
    );
}

#[test]
fn benchmark_inverse_heat_recovers_diffusivity() {
    let report = benchmarks::run_inverse_heat_equation(false).unwrap();
    assert!(
        report.metrics.relative_l2_error < 3e-2,
        "Inverse heat field rel L2 too high:\n{report}"
    );
}

#[test]
fn benchmark_corrosion_growth_calibrates() {
    let report = benchmarks::run_corrosion_benchmark().unwrap();
    assert!(
        report.metrics.relative_l2_error < 3e-2,
        "Corrosion growth rel L2 too high:\n{report}"
    );
}
