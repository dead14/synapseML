use synapse_physics::prelude::*;

fn main() -> Result<()> {
    println!("=== Synapse Physics: Hybrid Physics-ML Pipeline Corrosion Growth ===");

    let conditions = OperatingConditions {
        temperature_c: 65.0,
        pressure_bar: 45.0,
        ph: 4.8,
        pco2_bar: 1.5,
        flow_velocity_ms: 2.2,
        salinity_ppm: 40_000.0,
        water_cut: 0.45,
    };

    let mechanistic = DeWaardMilliamsModel {
        inhibitor_efficiency: 0.90,
    };
    let prior_cr = mechanistic.corrosion_rate_mm_per_year(&conditions);
    println!(
        "Mechanistic prior ({}): {:.4} mm/year",
        mechanistic.name(),
        prior_cr
    );

    // Simulated ILI + UT inspection records for an actual pipeline degrading at ~0.35 mm/year
    let h0 = 12.7;
    let true_cr = 0.35;
    let inspections = vec![
        InspectionMeasurement::ili(2.0, h0 - true_cr * 2.0 + 0.05, 0.15, conditions),
        InspectionMeasurement::ut(4.0, h0 - true_cr * 4.0 - 0.02, 0.06, conditions),
        InspectionMeasurement::ili(6.0, h0 - true_cr * 6.0 + 0.03, 0.15, conditions),
        InspectionMeasurement::ut(8.0, h0 - true_cr * 8.0 + 0.01, 0.06, conditions),
        InspectionMeasurement::ut(10.0, h0 - true_cr * 10.0 - 0.02, 0.06, conditions),
    ];

    let cfg = CorrosionConfig {
        initial_thickness_mm: h0,
        min_allowable_thickness_mm: 6.0,
        horizon_years: 25.0,
        collocation_points: 50,
        epochs: 900,
        lbfgs_iters: 120,
        ..Default::default()
    };

    let (_model, report) = HybridCorrosionModel::fit(&mechanistic, conditions, &inspections, cfg)?;

    println!("Calibrated corrosion rate : {:.4} mm/year", report.calibrated_rate_mm_per_year);
    println!("Physics correction factor : {:.3}x", report.rate_correction_factor);
    println!(
        "Remaining useful life     : {:.2} years (Lower: {:.2} yr | Upper: {:.2} yr)",
        report.nominal_life_years, report.lower_life_years, report.upper_life_years
    );
    println!("\nSample Degradation Forecast:");
    println!("  Year | Nominal (mm) | Lower (mm) | Upper (mm) | PoF");
    for pt in report.trajectory.iter().step_by(10) {
        println!(
            "  {:4.1} | {:12.3} | {:10.3} | {:10.3} | {:5.1}%",
            pt.time_years,
            pt.thickness_nominal_mm,
            pt.thickness_lower_mm,
            pt.thickness_upper_mm,
            pt.failure_probability * 100.0
        );
    }

    Ok(())
}
