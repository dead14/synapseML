use serde::{Deserialize, Serialize};
use std::fmt;

use crate::error::{Result, SynapseError};

/// Quantitative scientific validation metrics comparing predictions against reference/analytical values.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ValidationMetrics {
    pub num_samples: usize,
    pub relative_l2_error: f64,
    pub rmse: f64,
    pub mae: f64,
    pub max_abs_error: f64,
    pub r_squared: f64,
}

impl ValidationMetrics {
    pub fn compute(predicted: &[f64], reference: &[f64]) -> Result<Self> {
        if predicted.len() != reference.len() {
            return Err(SynapseError::DimensionMismatch {
                expected: reference.len().to_string(),
                actual: predicted.len().to_string(),
            });
        }
        if predicted.is_empty() {
            return Err(SynapseError::InvalidConfig(
                "Cannot compute metrics on empty arrays".into(),
            ));
        }

        let n = predicted.len() as f64;
        let mut sq_err_sum = 0.0;
        let mut abs_err_sum = 0.0;
        let mut max_abs = 0.0_f64;
        let mut ref_sq_sum = 0.0;
        let ref_mean = reference.iter().sum::<f64>() / n;
        let mut ss_tot = 0.0;

        for (&p, &r) in predicted.iter().zip(reference.iter()) {
            let err = p - r;
            let abs_err = err.abs();
            sq_err_sum += err * err;
            abs_err_sum += abs_err;
            max_abs = max_abs.max(abs_err);
            ref_sq_sum += r * r;
            ss_tot += (r - ref_mean).powi(2);
        }

        let rmse = (sq_err_sum / n).sqrt();
        let mae = abs_err_sum / n;
        let relative_l2_error = if ref_sq_sum > 1e-30 {
            (sq_err_sum / ref_sq_sum).sqrt()
        } else {
            sq_err_sum.sqrt()
        };
        let r_squared = if ss_tot > 1e-30 {
            1.0 - (sq_err_sum / ss_tot)
        } else {
            1.0
        };

        Ok(Self {
            num_samples: predicted.len(),
            relative_l2_error,
            rmse,
            mae,
            max_abs_error: max_abs,
            r_squared,
        })
    }
}

impl fmt::Display for ValidationMetrics {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "Validation Metrics (N = {}):", self.num_samples)?;
        writeln!(f, "  Relative L2 Error : {:.6e}", self.relative_l2_error)?;
        writeln!(f, "  RMSE              : {:.6e}", self.rmse)?;
        writeln!(f, "  MAE               : {:.6e}", self.mae)?;
        writeln!(f, "  Max Abs Error     : {:.6e}", self.max_abs_error)?;
        write!(f, "  R^2               : {:.6}", self.r_squared)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_match_metrics() {
        let y = vec![1.0, 2.0, 3.0, 4.0];
        let m = ValidationMetrics::compute(&y, &y).unwrap();
        assert_eq!(m.relative_l2_error, 0.0);
        assert_eq!(m.rmse, 0.0);
        assert_eq!(m.max_abs_error, 0.0);
        assert!((m.r_squared - 1.0).abs() < 1e-12);
    }
}
