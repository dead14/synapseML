//! Chronological evaluation of independent joint histories. See data/README.md.
use super::{
    ConstantRateModel, CorrosionConfig, HybridCorrosionModel, InspectionMeasurement,
    InspectionSource, OperatingConditions,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::io::Write;
use synapse_core::{Result, SynapseError, ValidationMetrics};

/// Derived from Yarveisy, Khan & Abbassi (2021), doi:10.17632/c2h2jf5c54.1, CC BY 4.0.
pub const ILI_SAMPLE: &str = include_str!("../data/ili.csv");
pub const DEFAULT_PRIOR: f64 = 0.05;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Reading {
    joint_id: u64,
    time_years: f64,
    source: InspectionSource,
    thickness_mm: f64,
    #[serde(default)]
    std_dev_mm: Option<f64>,
}

#[derive(Debug, Serialize)]
pub struct Forecast {
    pub joint_id: u64,
    pub train_count: usize,
    pub last_time_years: f64,
    pub test_time_years: f64,
    pub last_mm: f64,
    pub predicted_mm: f64,
    pub observed_mm: f64,
    pub error_mm: f64,
}

#[derive(Debug, Serialize)]
pub struct Evaluation {
    pub prior_mm_per_year: f64,
    pub forecasts: Vec<Forecast>,
    pub mae_mm: f64,
    pub rmse_mm: f64,
    pub persistence_mae_mm: f64,
    pub persistence_rmse_mm: f64,
}

impl Evaluation {
    pub fn write_csv(&self, output: impl Write) -> Result<()> {
        let mut writer = csv::Writer::from_writer(output);
        for forecast in &self.forecasts {
            writer
                .serialize(forecast)
                .map_err(|e| SynapseError::IoError(e.to_string()))?;
        }
        writer.flush()?;
        Ok(())
    }
}

fn parse_csv(input: &str) -> Result<BTreeMap<u64, Vec<Reading>>> {
    let mut reader = csv::ReaderBuilder::new()
        .trim(csv::Trim::All)
        .from_reader(input.as_bytes());
    let mut groups = BTreeMap::<u64, Vec<Reading>>::new();
    for row in reader.deserialize::<Reading>() {
        let r = row.map_err(|e| SynapseError::InvalidConfig(format!("Inspection CSV: {e}")))?;
        if !r.time_years.is_finite()
            || r.time_years < 0.0
            || !r.thickness_mm.is_finite()
            || r.thickness_mm <= 0.0
            || r.std_dev_mm.is_some_and(|s| !s.is_finite() || s <= 0.0)
        {
            return Err(SynapseError::InvalidConfig(format!(
                "Joint {} needs finite nonnegative time and positive thickness and uncertainty",
                r.joint_id
            )));
        }
        groups.entry(r.joint_id).or_default().push(r);
    }
    if groups.is_empty() {
        return Err(SynapseError::InvalidConfig(
            "Inspection CSV contains no readings".into(),
        ));
    }
    for (id, series) in &mut groups {
        series.sort_by(|a, b| a.time_years.total_cmp(&b.time_years));
        if series.len() < 3
            || series
                .windows(2)
                .any(|w| w[0].time_years == w[1].time_years)
        {
            return Err(SynapseError::InvalidConfig(format!(
                "Joint {id} needs at least three readings with unique times"
            )));
        }
    }
    Ok(groups)
}

/// Reserve the latest observation of each joint. Only its timestamp sets the forecast horizon.
/// The first reading anchors the initial condition, since installation age is unknown.
pub fn evaluate_csv(
    input: &str,
    prior_mm_per_year: f64,
    joint_id: Option<u64>,
) -> Result<Evaluation> {
    if !prior_mm_per_year.is_finite() || prior_mm_per_year <= 0.0 {
        return Err(SynapseError::InvalidConfig(
            "Prior rate must be finite and positive".into(),
        ));
    }
    let groups = parse_csv(input)?;
    let prior = ConstantRateModel::new(prior_mm_per_year);
    // External ILI records have no process covariates. Keep the feature vector fixed.
    let conditions = OperatingConditions::default();
    let mut forecasts = Vec::new();
    for (id, series) in groups {
        if joint_id.is_some_and(|selected| id != selected) {
            continue;
        }
        let (test, train) = series.split_last().unwrap();
        let first = &train[0];
        let last = train.last().unwrap();
        let horizon_years = test.time_years - first.time_years;
        let inspections: Vec<_> = train
            .iter()
            .map(|r| InspectionMeasurement {
                source: r.source,
                time_years: r.time_years - first.time_years,
                thickness_mm: r.thickness_mm,
                // Equal relative weights when no instrument uncertainties are supplied.
                std_dev_mm: r.std_dev_mm.unwrap_or(1.0),
                conditions,
            })
            .collect();
        let config = CorrosionConfig {
            initial_thickness_mm: first.thickness_mm,
            min_allowable_thickness_mm: 0.0, // No engineering threshold in this evaluation.
            horizon_years,
            collocation_points: 12,
            epochs: 150,
            lbfgs_iters: 35,
            ..Default::default()
        };
        let (model, report) = HybridCorrosionModel::fit(&prior, conditions, &inspections, config)?;
        let predicted_mm = model.predict_thickness_mm(horizon_years);
        if !report.final_loss.is_finite() || !predicted_mm.is_finite() {
            return Err(SynapseError::NumericalError(format!(
                "Non-finite result for joint {id}"
            )));
        }
        forecasts.push(Forecast {
            joint_id: id,
            train_count: train.len(),
            last_time_years: last.time_years,
            test_time_years: test.time_years,
            last_mm: last.thickness_mm,
            predicted_mm,
            observed_mm: test.thickness_mm,
            error_mm: predicted_mm - test.thickness_mm,
        });
    }
    if forecasts.is_empty() {
        return Err(SynapseError::InvalidConfig(
            "Joint ID not found in inspection CSV".into(),
        ));
    }
    let observed: Vec<_> = forecasts.iter().map(|f| f.observed_mm).collect();
    let metrics = |get: fn(&Forecast) -> f64| {
        ValidationMetrics::compute(&forecasts.iter().map(get).collect::<Vec<_>>(), &observed)
    };
    let hybrid = metrics(|f| f.predicted_mm)?;
    let persistence = metrics(|f| f.last_mm)?;
    Ok(Evaluation {
        prior_mm_per_year: prior.rate_mm_per_year,
        forecasts,
        mae_mm: hybrid.mae,
        rmse_mm: hybrid.rmse,
        persistence_mae_mm: persistence.mae,
        persistence_rmse_mm: persistence.rmse,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bundled_series_cover_all_four_inspections() {
        let series = parse_csv(ILI_SAMPLE).unwrap();
        assert_eq!(series.len(), 32);
        for rows in series.values() {
            assert_eq!(rows.len(), 4);
            for (i, row) in rows.iter().enumerate() {
                assert_eq!(row.source, InspectionSource::ILI);
                assert_eq!(row.time_years, 2.0 * i as f64);
            }
        }
    }

    #[test]
    fn holdout_changes_scores_but_not_the_prediction() {
        let run = |thickness| {
            let input = format!(
                "joint_id,time_years,source,thickness_mm,std_dev_mm\n\
                 7,10,UT,{thickness},0.05\n7,6,ILI,7.1,0.1\n7,8,UT,6.9,0.05"
            );
            evaluate_csv(&input, DEFAULT_PRIOR, None).unwrap()
        };
        let a = run(6.7);
        let b = run(5.0);
        let f = &a.forecasts[0];
        assert_eq!(f.train_count, 2);
        assert_eq!(f.last_time_years, 8.0);
        assert_eq!(f.test_time_years, 10.0);
        assert!(f.predicted_mm.is_finite() && f.predicted_mm > 0.0);
        assert_eq!(f.predicted_mm, b.forecasts[0].predicted_mm);
        assert_ne!(a.mae_mm, b.mae_mm);
        assert_eq!(a.mae_mm, f.error_mm.abs());
        assert!((a.persistence_rmse_mm - 0.2).abs() < 1e-12);
        let mut bytes = Vec::new();
        a.write_csv(&mut bytes).unwrap();
        let csv = String::from_utf8(bytes).unwrap();
        assert_eq!(csv.lines().count(), 2);
        assert!(csv.contains("7,2,8.0,10.0,6.9,"));
    }

    #[test]
    fn invalid_series_do_not_fall_back_to_demo_data() {
        let input = "joint_id,time_years,source,thickness_mm\n7,0,ILI,7\n7,1,UT,6\n";
        for row in [
            "",
            "7,1,UT,5",
            "7,2,UT,NaN",
            "7,2,UT,0",
            "7,-1,UT,6",
            "7,2,OTHER,6",
            "8,2,ILI,6",
        ] {
            assert!(parse_csv(&format!("{input}{row}")).is_err(), "{row}");
        }
        assert!(evaluate_csv(ILI_SAMPLE, 0.0, None).is_err());
        assert!(evaluate_csv(ILI_SAMPLE, DEFAULT_PRIOR, Some(0)).is_err());
    }
}
