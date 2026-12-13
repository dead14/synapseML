pub mod error;
pub mod linalg;
pub mod metrics;
pub mod numdiff;
pub mod rng;
pub mod units;

pub use error::{Result, SynapseError};
pub use linalg::{Matrix, Vector};
pub use metrics::ValidationMetrics;
pub use rng::Rng;
