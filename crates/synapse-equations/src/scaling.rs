use std::f64::consts::PI;

/// Explicit physical nondimensionalization transformation (PRD Section 7.5.2):
/// `x = L * ξ`, `t = T * τ`, `u = U * v`, yielding scaled diffusivity `ν̃ = ν * T / L²`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PhysicalScaling {
    /// Characteristic length scale `L` [m].
    pub length_l: f64,
    /// Characteristic time scale `T` [s].
    pub time_t: f64,
    /// Characteristic field scale `U` [e.g., K or mm].
    pub field_u: f64,
}

impl PhysicalScaling {
    pub fn new(length_l: f64, time_t: f64, field_u: f64) -> Self {
        assert!(length_l > 0.0 && time_t > 0.0 && field_u > 0.0);
        Self {
            length_l,
            time_t,
            field_u,
        }
    }

    #[inline]
    pub fn to_dimless_x(&self, x_phys: f64) -> f64 {
        x_phys / self.length_l
    }

    #[inline]
    pub fn to_dimless_t(&self, t_phys: f64) -> f64 {
        t_phys / self.time_t
    }

    #[inline]
    pub fn to_physical_u(&self, v_dimless: f64) -> f64 {
        v_dimless * self.field_u
    }

    #[inline]
    pub fn to_dimless_u(&self, u_phys: f64) -> f64 {
        u_phys / self.field_u
    }

    /// Dimensionless Fourier diffusivity `ν̃ = ν * T / L²`.
    #[inline]
    pub fn dimless_diffusivity(&self, nu_phys: f64) -> f64 {
        nu_phys * self.time_t / (self.length_l * self.length_l)
    }

    /// Recover physical diffusivity `ν = ν̃ * L² / T`.
    #[inline]
    pub fn physical_diffusivity(&self, nu_dimless: f64) -> f64 {
        nu_dimless * (self.length_l * self.length_l) / self.time_t
    }
}

/// Positive smooth physical parameter map `ν(η) = softplus(η) + ν_min` (PRD Section 7.6 VAL-04).
#[derive(Debug, Clone, Copy)]
pub struct PositiveParamMap {
    pub min_value: f64,
}

impl PositiveParamMap {
    pub fn new(min_value: f64) -> Self {
        assert!(min_value > 0.0);
        Self { min_value }
    }

    /// Forward transform `η -> ν = ln(1 + exp(η)) + ν_min`.
    pub fn forward(&self, eta: f64) -> f64 {
        let sp = if eta > 30.0 {
            eta
        } else {
            (1.0 + eta.exp()).ln()
        };
        sp + self.min_value
    }

    /// Derivative `dν / dη = sigmoid(η)`.
    pub fn deriv(&self, eta: f64) -> f64 {
        1.0 / (1.0 + (-eta).exp())
    }

    /// Inverse transform `ν -> η` for initializing unconstrained parameter from physical guess.
    pub fn inverse(&self, nu: f64) -> f64 {
        let delta = (nu - self.min_value).max(1e-9);
        if delta > 30.0 {
            delta
        } else {
            (delta.exp() - 1.0).max(1e-12).ln()
        }
    }
}

/// Local scalar identifiability report for inverse heat diffusion (PRD Section 7.6 VAL-04).
#[derive(Debug, Clone)]
pub struct IdentifiabilityReport {
    pub num_observations: usize,
    /// `||∂u*/∂ν||_2` over observation locations (works for noiseless & noisy cases).
    pub sensitivity_l2_norm: f64,
    /// Local Fisher Information `I(ν) = ∑ (∂u*/∂ν)² / σ²` when `sigma > 0`.
    pub fisher_information: Option<f64>,
    /// True if observations carry non-degenerate sensitivity to `ν`.
    pub locally_identifiable: bool,
    pub diagnostic: String,
}

/// Evaluate local identifiability of diffusion coefficient `ν` for 1D heat observations `(x_i, t_i)`
/// using the exact analytical sensitivity `∂u*/∂ν = -π² * t * exp(-ν π² t) * sin(π x)`.
///
/// Explicitly catches unidentifiable negative datasets (e.g., all points on `t = 0` or `x ∈ {0, 1}`).
pub fn analyze_heat_identifiability(
    nu: f64,
    obs_coords: &[(f64, f64)],
    noise_sigma: Option<f64>,
) -> IdentifiabilityReport {
    let mut sq_sum = 0.0;
    for &(x, t) in obs_coords {
        let sens = -PI * PI * t * (-nu * PI * PI * t).exp() * (PI * x).sin();
        sq_sum += sens * sens;
    }
    let norm = sq_sum.sqrt();
    let fisher = noise_sigma.and_then(|sig| {
        if sig > 0.0 {
            Some(sq_sum / (sig * sig))
        } else {
            None
        }
    });
    let identifiable = norm > 1e-6;
    let diagnostic = if identifiable {
        format!(
            "Locally identifiable: ||∂u*/∂ν||_2 = {norm:.4e}{}",
            fisher.map_or(String::new(), |fi| format!(", I(ν) = {fi:.4e}"))
        )
    } else {
        "UNIDENTIFIABLE DATASET: sensitivity ∂u*/∂ν ≈ 0 at all observation locations (e.g., t=0 or spatial boundaries); low training loss does NOT identify ν!".into()
    };

    IdentifiabilityReport {
        num_observations: obs_coords.len(),
        sensitivity_l2_norm: norm,
        fisher_information: fisher,
        locally_identifiable: identifiable,
        diagnostic,
    }
}
