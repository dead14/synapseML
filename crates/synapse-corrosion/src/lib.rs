use serde::{Deserialize, Serialize};
use std::fs;
use std::io::Write;
use std::path::Path;

use synapse_autodiff::{Tape, Var};
use synapse_core::{units, Result, Rng, SynapseError};
use synapse_nn::{Activation, MLP};
use synapse_optim::{Adam, Optimizer, LBFGS};

pub mod inspection;

// Same smooth log-rate limit for the physics residual and reported rates.
fn bounded_correction(tape: &mut Tape, raw: Var) -> Var {
    let half = tape.scale(raw, 0.5);
    let bounded = tape.tanh(half);
    tape.scale(bounded, 2.0)
}

/// Process & environmental operating conditions affecting pipeline corrosion.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct OperatingConditions {
    /// Fluid temperature [°C]
    pub temperature_c: f64,
    /// Operating pressure [bar]
    pub pressure_bar: f64,
    /// Acidity [pH]
    pub ph: f64,
    /// CO2 partial pressure [bar]
    pub pco2_bar: f64,
    /// Flow velocity [m/s]
    pub flow_velocity_ms: f64,
    /// Salinity [ppm]
    pub salinity_ppm: f64,
    /// Water cut fraction [0.0..=1.0]
    pub water_cut: f64,
}

impl Default for OperatingConditions {
    fn default() -> Self {
        Self {
            temperature_c: 60.0,
            pressure_bar: 40.0,
            ph: 5.0,
            pco2_bar: 1.2,
            flow_velocity_ms: 2.0,
            salinity_ppm: 35_000.0,
            water_cut: 0.4,
        }
    }
}

impl OperatingConditions {
    /// Convert operating conditions into a normalized 7-element feature vector for ML models.
    pub fn to_normalized_features(&self) -> [f64; 7] {
        [
            (self.temperature_c - 60.0) / 40.0,
            (self.pressure_bar - 40.0) / 40.0,
            (self.ph - 5.5) / 2.0,
            (self.pco2_bar.max(1e-3).ln()) / 2.0,
            (self.flow_velocity_ms - 2.0) / 3.0,
            (self.salinity_ppm - 35_000.0) / 35_000.0,
            self.water_cut.clamp(0.0, 1.0),
        ]
    }
}

/// Mechanistic physics baseline predicting corrosion rate in `[mm/year]`.
pub trait MechanisticCorrosionModel: Send + Sync {
    fn corrosion_rate_mm_per_year(&self, cond: &OperatingConditions) -> f64;
    fn name(&self) -> &'static str;
}

/// Constant nominal corrosion rate model `[mm/year]`.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct ConstantRateModel {
    pub rate_mm_per_year: f64,
}

impl ConstantRateModel {
    pub fn new(rate_mm_per_year: f64) -> Self {
        Self {
            rate_mm_per_year: rate_mm_per_year.max(1e-6),
        }
    }
}

impl MechanisticCorrosionModel for ConstantRateModel {
    fn corrosion_rate_mm_per_year(&self, _cond: &OperatingConditions) -> f64 {
        self.rate_mm_per_year
    }

    fn name(&self) -> &'static str {
        "ConstantRateModel"
    }
}

/// Simplified De Waard–Milliams CO2 corrosion rate model `[mm/year]`
/// with pH buffering, water-cut wetness, and flow-velocity enhancement factors.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct DeWaardMilliamsModel {
    /// Inhibitor efficiency in `[0.0, 1.0)` (0 = uninhibited, 0.85 = 85% inhibition).
    pub inhibitor_efficiency: f64,
}

impl Default for DeWaardMilliamsModel {
    fn default() -> Self {
        Self {
            inhibitor_efficiency: 0.85,
        }
    }
}

impl MechanisticCorrosionModel for DeWaardMilliamsModel {
    fn corrosion_rate_mm_per_year(&self, cond: &OperatingConditions) -> f64 {
        let t_k = units::celsius_to_kelvin(cond.temperature_c).max(273.15);
        let pco2 = cond.pco2_bar.max(1e-4);

        // Classic De Waard-Milliams base equation: log10(V_cor) = 5.8 - 1710/T + 0.67 * log10(pCO2)
        let log10_cr = 5.8 - (1710.0 / t_k) + 0.67 * pco2.log10();
        let base_cr = 10.0_f64.powf(log10_cr);

        // pH attenuation factor (higher pH reduces free H+ corrosion)
        let ph_factor = 10.0_f64.powf(-0.32 * (cond.ph - 4.0).max(0.0));
        // Water-cut wetting factor
        let water_factor = cond.water_cut.clamp(0.05, 1.0).powf(0.5);
        // Mild flow enhancement
        let flow_factor = 1.0 + 0.08 * cond.flow_velocity_ms.max(0.0).powf(0.8);
        // Inhibitor reduction
        let inhib_factor = (1.0 - self.inhibitor_efficiency.clamp(0.0, 0.99)).max(0.01);

        (base_cr * ph_factor * water_factor * flow_factor * inhib_factor).max(1e-5)
    }

    fn name(&self) -> &'static str {
        "DeWaardMilliamsCO2"
    }
}

/// Source modality of an inspection wall-thickness reading.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum InspectionSource {
    /// In-Line Inspection (intelligent pigging).
    ILI,
    /// Ultrasonic Thickness (UT) monitoring / spot measurement.
    UT,
}

/// Single inspection measurement for pipeline wall thickness.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct InspectionMeasurement {
    pub source: InspectionSource,
    /// Elapsed service time [years].
    pub time_years: f64,
    /// Measured remaining wall thickness [mm].
    pub thickness_mm: f64,
    /// Measurement standard deviation [mm] (used for inverse-variance weighting).
    pub std_dev_mm: f64,
    /// Operating conditions associated with this reading.
    pub conditions: OperatingConditions,
}

impl InspectionMeasurement {
    pub fn ili(time_years: f64, thickness_mm: f64, std_dev_mm: f64, conditions: OperatingConditions) -> Self {
        Self {
            source: InspectionSource::ILI,
            time_years,
            thickness_mm,
            std_dev_mm: std_dev_mm.max(1e-3),
            conditions,
        }
    }

    pub fn ut(time_years: f64, thickness_mm: f64, std_dev_mm: f64, conditions: OperatingConditions) -> Self {
        Self {
            source: InspectionSource::UT,
            time_years,
            thickness_mm,
            std_dev_mm: std_dev_mm.max(1e-3),
            conditions,
        }
    }
}

/// Composite loss weights for the hybrid physics-ML corrosion solver:
/// `L = λ_ILI L_ILI + λ_UT L_UT + λ_phys L_physics + λ_ic L_IC + λ_cons L_constraint + λ_reg L_reg`.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct CorrosionLossWeights {
    pub ili: f64,
    pub ut: f64,
    pub physics: f64,
    pub initial_thickness: f64,
    pub monotonicity: f64,
    pub regularization: f64,
}

impl Default for CorrosionLossWeights {
    fn default() -> Self {
        Self {
            ili: 15.0,
            ut: 30.0,
            physics: 10.0,
            initial_thickness: 25.0,
            monotonicity: 20.0,
            regularization: 1e-4,
        }
    }
}

/// Configuration for the hybrid physics-informed corrosion growth solver.
#[derive(Debug, Clone)]
pub struct CorrosionConfig {
    pub initial_thickness_mm: f64,
    pub min_allowable_thickness_mm: f64,
    pub horizon_years: f64,
    pub collocation_points: usize,
    pub epochs: usize,
    pub lbfgs_iters: usize,
    pub learning_rate: f64,
    pub loss_weights: CorrosionLossWeights,
    pub seed: u64,
}

impl Default for CorrosionConfig {
    fn default() -> Self {
        Self {
            initial_thickness_mm: 12.7,
            min_allowable_thickness_mm: 6.0,
            horizon_years: 25.0,
            collocation_points: 60,
            epochs: 1200,
            lbfgs_iters: 120,
            learning_rate: 5e-3,
            loss_weights: CorrosionLossWeights::default(),
            seed: 42,
        }
    }
}

/// Single time-step forecast point with uncertainty sensitivity bounds.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DegradationPoint {
    pub time_years: f64,
    pub thickness_nominal_mm: f64,
    pub thickness_lower_mm: f64,
    pub thickness_upper_mm: f64,
    pub corrosion_rate_mm_per_year: f64,
    pub failure_probability: f64,
}

/// Remaining useful life and reliability assessment summary.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RemainingLifeReport {
    pub initial_thickness_mm: f64,
    pub min_allowable_thickness_mm: f64,
    pub mechanistic_rate_mm_per_year: f64,
    pub calibrated_rate_mm_per_year: f64,
    pub rate_correction_factor: f64,
    pub nominal_life_years: f64,
    pub lower_life_years: f64,
    pub upper_life_years: f64,
    pub final_loss: f64,
    pub trajectory: Vec<DegradationPoint>,
}

impl RemainingLifeReport {
    /// Export predicted degradation trajectory & uncertainty bands to CSV.
    pub fn export_csv<P: AsRef<Path>>(&self, path: P) -> Result<()> {
        let mut f = fs::File::create(path)?;
        writeln!(
            f,
            "time_years,thickness_nominal_mm,thickness_lower_mm,thickness_upper_mm,corrosion_rate_mm_per_year,failure_probability"
        )?;
        for pt in &self.trajectory {
            writeln!(
                f,
                "{:.4},{:.6},{:.6},{:.6},{:.6},{:.6}",
                pt.time_years,
                pt.thickness_nominal_mm,
                pt.thickness_lower_mm,
                pt.thickness_upper_mm,
                pt.corrosion_rate_mm_per_year,
                pt.failure_probability
            )?;
        }
        Ok(())
    }
}

/// Trained Physics-Informed Hybrid Corrosion Growth Model.
///
/// Enforces:
/// - Wall thickness ODE: `dh(t)/dt = -CR_θ(t, x)`
/// - Positive physics-guided rate: `CR_θ(t, x) = CR_physics(x) * exp(g_θ(t_norm, x_norm))`
/// - Monotonic non-increasing wall thickness constraint `dh/dt <= 0`
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HybridCorrosionModel {
    /// Thickness surrogate network `h_θ(t_norm) -> h_norm`.
    pub thickness_net: MLP,
    /// Log-rate residual correction network `g_φ(t_norm, features) -> delta_log_cr`.
    pub correction_net: MLP,
    pub initial_thickness_mm: f64,
    pub horizon_years: f64,
    pub nominal_conditions: OperatingConditions,
    pub base_mechanistic_rate: f64,
}

impl HybridCorrosionModel {
    /// Predict wall thickness `[mm]` at elapsed service time `t` [years].
    pub fn predict_thickness_mm(&self, time_years: f64) -> f64 {
        let t_norm = time_years / self.horizon_years;
        let h_norm = self.thickness_net.eval_scalar(&[t_norm]);
        (h_norm * self.initial_thickness_mm).max(0.0)
    }

    /// Predict instantaneous calibrated corrosion rate `[mm/year]` at `(t, conditions)`:
    /// `CR_θ = CR_physics(cond) * exp(g_φ(t_norm, cond_norm))`.
    pub fn predict_corrosion_rate_mm_per_year(
        &self,
        time_years: f64,
        conditions: &OperatingConditions,
        mechanistic: &dyn MechanisticCorrosionModel,
    ) -> f64 {
        let cr_phys = mechanistic.corrosion_rate_mm_per_year(conditions);
        let feat = Self::build_correction_input(time_years / self.horizon_years, conditions);
        let mut tape = Tape::with_capacity(4);
        let raw = tape.constant(self.correction_net.eval_scalar(&feat));
        let g = bounded_correction(&mut tape, raw);
        cr_phys * tape.val(g).exp()
    }

    fn build_correction_input(t_norm: f64, cond: &OperatingConditions) -> Vec<f64> {
        let f = cond.to_normalized_features();
        vec![t_norm, f[0], f[1], f[2], f[3], f[4], f[5], f[6]]
    }

    /// Train a hybrid physics-ML corrosion model combining mechanistic physics and ILI/UT inspection data.
    pub fn fit(
        mechanistic: &dyn MechanisticCorrosionModel,
        nominal_conditions: OperatingConditions,
        inspections: &[InspectionMeasurement],
        config: CorrosionConfig,
    ) -> Result<(Self, RemainingLifeReport)> {
        if config.initial_thickness_mm <= config.min_allowable_thickness_mm {
            return Err(SynapseError::InvalidConfig(
                "initial_thickness_mm must be greater than min_allowable_thickness_mm".into(),
            ));
        }

        let thickness_net = MLP::builder()
            .input_dim(1)
            .hidden_layers(&[16, 16])
            .output_dim(1)
            .activation(Activation::Tanh)
            .seed(config.seed)
            .build()?;

        let correction_net = MLP::builder()
            .input_dim(8)
            .hidden_layers(&[12, 12])
            .output_dim(1)
            .activation(Activation::Tanh)
            .seed(config.seed.wrapping_add(101))
            .build()?;

        let h0 = config.initial_thickness_mm;
        let t_max = config.horizon_years;
        let base_cr = mechanistic.corrosion_rate_mm_per_year(&nominal_conditions);

        // Uniform collocation points over [0, 1] normalized time
        let collocation_t: Vec<f64> = (0..config.collocation_points)
            .map(|i| (i as f64 + 0.5) / config.collocation_points as f64)
            .collect();
        let nom_feats: Vec<Vec<f64>> = collocation_t
            .iter()
            .map(|&tn| Self::build_correction_input(tn, &nominal_conditions))
            .collect();

        let n_h = thickness_net.num_params();
        let mut joint_params = thickness_net.params().to_vec();
        joint_params.extend_from_slice(correction_net.params());

        let weights = config.loss_weights;
        let mut tape = Tape::with_capacity(16_384);

        let eval_objective = |tape: &mut Tape, params: &[f64]| -> (f64, Vec<f64>) {
            tape.clear();
            let all_vars = tape.vars(params);
            let h_vars = &all_vars[..n_h];
            let g_vars = &all_vars[n_h..];

            let mut total = tape.constant(0.0);

            // 1) Initial thickness condition: h_norm(0) = 1.0
            let h_at_0 = thickness_net.forward_var(tape, h_vars, &[0.0])[0];
            let ic_diff = tape.sub_const(h_at_0, 1.0);
            let ic_loss = tape.square(ic_diff);
            let ic_term = tape.scale(ic_loss, weights.initial_thickness);
            total = tape.add(total, ic_term);

            // 2) Physics ODE residual: (dh_norm/dt_norm) + (t_max / h0) * CR_phys * exp(g_φ) = 0
            //    and monotonicity constraint: penalty on max(0, dh_norm/dt_norm)^2
            let mut phys_res = Vec::with_capacity(collocation_t.len());
            let mut mono_pen = Vec::with_capacity(collocation_t.len());
            let mut reg_terms = Vec::with_capacity(collocation_t.len());
            let scale_cr = (t_max / h0) * base_cr;

            for (i, &tn) in collocation_t.iter().enumerate() {
                let jet = thickness_net.forward_diff_jet2(tape, h_vars, &[tn], 0)[0];
                let dh_dt = jet.d1;

                let g_raw = correction_net.forward_var(tape, g_vars, &nom_feats[i])[0];
                let g_bounded = bounded_correction(tape, g_raw);
                let exp_g = tape.exp(g_bounded);

                let norm_rate = tape.scale(exp_g, scale_cr);
                let res = tape.add(dh_dt, norm_rate);
                phys_res.push(res);

                // Monotonicity penalty: ReLU(dh_dt) > 0 means non-physical wall thickening
                let pos_slope = tape.relu(dh_dt);
                mono_pen.push(pos_slope);

                // Regularization pulling g_φ toward 0 when unchallenged by data
                reg_terms.push(g_bounded);
            }

            let l_phys = tape.mean_square(&phys_res);
            let t_phys = tape.scale(l_phys, weights.physics);
            total = tape.add(total, t_phys);

            let l_mono = tape.mean_square(&mono_pen);
            let t_mono = tape.scale(l_mono, weights.monotonicity);
            total = tape.add(total, t_mono);

            let l_reg = tape.mean_square(&reg_terms);
            let t_reg = tape.scale(l_reg, weights.regularization);
            total = tape.add(total, t_reg);

            // 3) Inspection data losses (ILI and UT separated with inverse-variance weighting)
            let mut ili_sq = Vec::new();
            let mut ili_w_sum = 0.0;
            let mut ut_sq = Vec::new();
            let mut ut_w_sum = 0.0;

            for m in inspections {
                let tn = m.time_years / t_max;
                let pred_h_norm = thickness_net.forward_var(tape, h_vars, &[tn])[0];
                let target_norm = m.thickness_mm / h0;
                let diff = tape.sub_const(pred_h_norm, target_norm);
                let sq = tape.square(diff);
                let inv_var = 1.0 / (m.std_dev_mm / h0).powi(2).max(1e-6);
                let weighted = tape.scale(sq, inv_var);

                match m.source {
                    InspectionSource::ILI => {
                        ili_sq.push(weighted);
                        ili_w_sum += inv_var;
                    }
                    InspectionSource::UT => {
                        ut_sq.push(weighted);
                        ut_w_sum += inv_var;
                    }
                }
            }

            if !ili_sq.is_empty() && weights.ili > 0.0 {
                let s = tape.sum(&ili_sq);
                let mean_ili = tape.scale(s, weights.ili / ili_w_sum);
                total = tape.add(total, mean_ili);
            }
            if !ut_sq.is_empty() && weights.ut > 0.0 {
                let s = tape.sum(&ut_sq);
                let mean_ut = tape.scale(s, weights.ut / ut_w_sum);
                total = tape.add(total, mean_ut);
            }

            let loss_val = tape.val(total);
            let grads = tape.backward(total).wrt_slice(&all_vars);
            (loss_val, grads)
        };

        // Stage 1: Adam
        let mut opt = Adam::new(config.learning_rate).with_grad_clip(10.0);
        let mut final_loss = f64::INFINITY;
        for _ in 0..config.epochs {
            let (loss, grads) = eval_objective(&mut tape, &joint_params);
            if !loss.is_finite() {
                return Err(SynapseError::NumericalError(
                    "Non-finite loss in corrosion solver".into(),
                ));
            }
            opt.step(&mut joint_params, &grads);
            final_loss = loss;
        }

        // Stage 2: L-BFGS polish
        if config.lbfgs_iters > 0 {
            let lbfgs = LBFGS::new(15);
            let res = lbfgs.minimize(&mut joint_params, config.lbfgs_iters, 1e-10, |p| {
                eval_objective(&mut tape, p)
            });
            final_loss = res.final_loss;
        }

        let mut trained_h = thickness_net;
        let mut trained_g = correction_net;
        trained_h.set_params(&joint_params[..n_h])?;
        trained_g.set_params(&joint_params[n_h..])?;

        let model = HybridCorrosionModel {
            thickness_net: trained_h,
            correction_net: trained_g,
            initial_thickness_mm: h0,
            horizon_years: t_max,
            nominal_conditions,
            base_mechanistic_rate: base_cr,
        };

        // Estimate empirical inspection uncertainty for Monte Carlo sensitivity & PoF
        let empirical_rate_std = if inspections.is_empty() {
            0.25 * base_cr
        } else {
            let rmse_mm = (inspections
                .iter()
                .map(|m| (model.predict_thickness_mm(m.time_years) - m.thickness_mm).powi(2))
                .sum::<f64>()
                / inspections.len() as f64)
                .sqrt();
            (rmse_mm / t_max.max(1.0) * 2.0).max(0.05 * base_cr)
        };

        let report = model.assess_remaining_life(
            mechanistic,
            config.min_allowable_thickness_mm,
            empirical_rate_std,
            final_loss,
            config.seed,
        );

        Ok((model, report))
    }

    /// Generate a full remaining-life trajectory, rate sensitivity band, and Monte Carlo failure probability.
    pub fn assess_remaining_life(
        &self,
        mechanistic: &dyn MechanisticCorrosionModel,
        min_allowable_thickness_mm: f64,
        rate_uncertainty_mm_per_year: f64,
        final_loss: f64,
        seed: u64,
    ) -> RemainingLifeReport {
        let steps = 50usize;
        let dt = self.horizon_years / steps as f64;
        let mut trajectory = Vec::with_capacity(steps + 1);
        let mut rng = Rng::from_seed(seed ^ 0xA5A5_5A5A);
        let mc_samples = 500usize;

        // Pre-draw multiplicative rate perturbations for consistent Monte Carlo PoF curves
        let mut rate_deltas = Vec::with_capacity(mc_samples);
        for _ in 0..mc_samples {
            rate_deltas.push(rng.normal_dist(0.0, rate_uncertainty_mm_per_year));
        }

        let mut mean_cr = 0.0;
        for i in 0..=steps {
            let t = i as f64 * dt;
            let h_nom = self.predict_thickness_mm(t);
            let cr = self.predict_corrosion_rate_mm_per_year(t, &self.nominal_conditions, mechanistic);
            mean_cr += cr;

            // Sensitivity band: +/- rate_uncertainty * t
            let band = rate_uncertainty_mm_per_year * t;
            let h_lower = (h_nom - band).max(0.0);
            let h_upper = (h_nom + band).min(self.initial_thickness_mm);

            // Monte Carlo Probability of Failure P(h(t) <= h_min)
            let failures = rate_deltas
                .iter()
                .filter(|&&delta| (h_nom - delta * t) <= min_allowable_thickness_mm)
                .count();
            let pof = failures as f64 / mc_samples as f64;

            trajectory.push(DegradationPoint {
                time_years: t,
                thickness_nominal_mm: h_nom,
                thickness_lower_mm: h_lower,
                thickness_upper_mm: h_upper,
                corrosion_rate_mm_per_year: cr,
                failure_probability: pof,
            });
        }
        mean_cr /= (steps + 1) as f64;

        let allowance = (self.initial_thickness_mm - min_allowable_thickness_mm).max(0.0);
        let nominal_life = find_crossing_time(
            &trajectory,
            |p| p.thickness_nominal_mm,
            min_allowable_thickness_mm,
        )
        .unwrap_or_else(|| allowance / mean_cr.max(1e-6));

        let lower_life = find_crossing_time(
            &trajectory,
            |p| p.thickness_lower_mm,
            min_allowable_thickness_mm,
        )
        .unwrap_or_else(|| allowance / (mean_cr + rate_uncertainty_mm_per_year).max(1e-6));

        let upper_life = find_crossing_time(
            &trajectory,
            |p| p.thickness_upper_mm,
            min_allowable_thickness_mm,
        )
        .unwrap_or_else(|| allowance / (mean_cr - rate_uncertainty_mm_per_year).max(1e-3));

        RemainingLifeReport {
            initial_thickness_mm: self.initial_thickness_mm,
            min_allowable_thickness_mm,
            mechanistic_rate_mm_per_year: self.base_mechanistic_rate,
            calibrated_rate_mm_per_year: mean_cr,
            rate_correction_factor: mean_cr / self.base_mechanistic_rate.max(1e-9),
            nominal_life_years: nominal_life,
            lower_life_years: lower_life,
            upper_life_years: upper_life,
            final_loss,
            trajectory,
        }
    }
}

fn find_crossing_time<F>(
    trajectory: &[DegradationPoint],
    getter: F,
    threshold: f64,
) -> Option<f64>
where
    F: Fn(&DegradationPoint) -> f64,
{
    for w in trajectory.windows(2) {
        let h0 = getter(&w[0]);
        let h1 = getter(&w[1]);
        if h0 >= threshold && h1 <= threshold {
            let denom = h0 - h1;
            if denom.abs() < 1e-12 {
                return Some(w[1].time_years);
            }
            let frac = (h0 - threshold) / denom;
            return Some(w[0].time_years + frac * (w[1].time_years - w[0].time_years));
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hybrid_corrosion_calibrates_from_ili_and_ut_data() {
        // Mechanistic prior says 0.25 mm/yr, actual pipeline degrades at 0.35 mm/yr
        let mech = ConstantRateModel::new(0.25);
        let cond = OperatingConditions::default();
        let true_rate = 0.35;
        let h0 = 12.7;

        let inspections = vec![
            InspectionMeasurement::ili(2.0, h0 - true_rate * 2.0, 0.15, cond),
            InspectionMeasurement::ut(4.0, h0 - true_rate * 4.0, 0.08, cond),
            InspectionMeasurement::ili(6.0, h0 - true_rate * 6.0, 0.15, cond),
            InspectionMeasurement::ut(8.0, h0 - true_rate * 8.0, 0.08, cond),
            InspectionMeasurement::ut(10.0, h0 - true_rate * 10.0, 0.08, cond),
        ];

        let cfg = CorrosionConfig {
            initial_thickness_mm: h0,
            min_allowable_thickness_mm: 6.0,
            horizon_years: 25.0,
            collocation_points: 40,
            epochs: 600,
            lbfgs_iters: 80,
            learning_rate: 5e-3,
            ..Default::default()
        };

        let (model, report) = HybridCorrosionModel::fit(&mech, cond, &inspections, cfg).unwrap();

        let input = HybridCorrosionModel::build_correction_input(0.4, &cond);
        let raw = model.correction_net.eval_scalar(&input);
        let expected_rate = 0.25 * (2.0 * (raw / 2.0).tanh()).exp();
        let rate = model.predict_corrosion_rate_mm_per_year(10.0, &cond, &mech);
        assert!((rate - expected_rate).abs() < 1e-12);

        // Check thickness prediction accuracy at t = 10 yrs (exact = 9.20 mm)
        let pred_10 = model.predict_thickness_mm(10.0);
        assert!(
            (pred_10 - 9.20).abs() < 0.15,
            "Expected ~9.20 mm at t=10yr, got {pred_10:.4} mm"
        );

        // Calibrated rate should move from prior 0.25 toward true 0.35 mm/yr
        assert!(
            (report.calibrated_rate_mm_per_year - true_rate).abs() < 0.05,
            "Expected calibrated rate ~0.35, got {:.4}",
            report.calibrated_rate_mm_per_year
        );

        // Expected nominal life: (12.7 - 6.0) / 0.35 ≈ 19.14 years
        assert!(
            (report.nominal_life_years - 19.14).abs() < 2.0,
            "Expected nominal life ~19.14 yr, got {:.2} yr",
            report.nominal_life_years
        );
    }
}
