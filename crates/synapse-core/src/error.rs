use std::fmt;

/// Unified error type across the Synapse Physics framework.
#[derive(Debug, Clone, PartialEq)]
pub enum SynapseError {
    /// Dimension or shape mismatch in tensor/vector/matrix or model layers.
    DimensionMismatch {
        expected: String,
        actual: String,
    },
    /// Invalid configuration or hyperparameter.
    InvalidConfig(String),
    /// Numerical failure (NaN, Inf, singular matrix, divergence).
    NumericalError(String),
    /// Invalid domain or boundary specification.
    DomainError(String),
    /// I/O or serialization error.
    IoError(String),
}

impl fmt::Display for SynapseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SynapseError::DimensionMismatch { expected, actual } => {
                write!(f, "Dimension mismatch: expected {expected}, got {actual}")
            }
            SynapseError::InvalidConfig(msg) => write!(f, "Invalid configuration: {msg}"),
            SynapseError::NumericalError(msg) => write!(f, "Numerical error: {msg}"),
            SynapseError::DomainError(msg) => write!(f, "Domain error: {msg}"),
            SynapseError::IoError(msg) => write!(f, "I/O error: {msg}"),
        }
    }
}

impl std::error::Error for SynapseError {}

impl From<std::io::Error> for SynapseError {
    fn from(err: std::io::Error) -> Self {
        SynapseError::IoError(err.to_string())
    }
}

/// Convenience Result alias for Synapse Physics.
pub type Result<T> = std::result::Result<T, SynapseError>;
