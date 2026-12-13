use serde::{Deserialize, Serialize};
use std::fmt;

/// Numeric element type supported by Synapse tensors and kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DType {
    F32,
    F64,
    I64,
    I8,
    Bool,
}

impl DType {
    #[inline]
    pub const fn size_bytes(self) -> usize {
        match self {
            DType::F32 => 4,
            DType::F64 => 8,
            DType::I64 => 8,
            DType::I8 => 1,
            DType::Bool => 1,
        }
    }
}

/// Execution device descriptor with explicit architecture identity (e.g. Pascal `sm_61`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DeviceKind {
    Cpu,
    Cuda {
        compute_cap_major: u8,
        compute_cap_minor: u8,
    },
    Wgpu,
}

/// Separate memory accounting domains (host RAM vs discrete VRAM vs unified iGPU RAM).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MemoryDomain {
    HostRam,
    DeviceVram(u32),
    UnifiedRam,
}

/// Tensor memory layout contract.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Layout {
    Contiguous,
    Nhwc,
    Nchw,
    Strided,
}

/// Generational/typed identifiers to avoid raw index confusion across IR, storage, and witnesses.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct NodeId(pub usize);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct StorageId {
    pub index: usize,
    pub generation: u64,
}

impl StorageId {
    pub const fn new(index: usize, generation: u64) -> Self {
        Self { index, generation }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct ParamId(pub usize);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct VersionId(pub u64);

#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct KernelId(pub String);

impl KernelId {
    pub fn new(id: impl Into<String>) -> Self {
        Self(id.into())
    }
}

/// Checked N-dimensional shape specification.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Shape {
    dims: Vec<usize>,
}

impl Shape {
    pub fn new(dims: Vec<usize>) -> ContractResult<Self> {
        let mut prod: usize = 1;
        for &d in &dims {
            prod = prod.checked_mul(d).ok_or_else(|| ContractError::SizeOverflow {
                context: format!("shape element count overflow for {dims:?}"),
            })?;
        }
        Ok(Self { dims })
    }

    pub fn scalar() -> Self {
        Self { dims: Vec::new() }
    }

    #[inline]
    pub fn dims(&self) -> &[usize] {
        &self.dims
    }

    #[inline]
    pub fn rank(&self) -> usize {
        self.dims.len()
    }

    pub fn num_elements(&self) -> ContractResult<usize> {
        let mut prod: usize = 1;
        for &d in &self.dims {
            prod = prod.checked_mul(d).ok_or_else(|| ContractError::SizeOverflow {
                context: format!("num_elements overflow for {:?}", self.dims),
            })?;
        }
        Ok(prod)
    }

    pub fn byte_len(&self, dtype: DType) -> ContractResult<usize> {
        let elems = self.num_elements()?;
        elems
            .checked_mul(dtype.size_bytes())
            .ok_or_else(|| ContractError::SizeOverflow {
                context: format!("byte_len overflow for {:?} ({dtype:?})", self.dims),
            })
    }

    /// Standard row-major contiguous strides.
    pub fn contiguous_strides(&self) -> Vec<usize> {
        if self.dims.is_empty() {
            return Vec::new();
        }
        let mut strides = vec![1usize; self.dims.len()];
        for i in (0..self.dims.len() - 1).rev() {
            strides[i] = strides[i + 1].saturating_mul(self.dims[i + 1]);
        }
        strides
    }

    /// Compute NumPy-style broadcast output shape between two shapes.
    pub fn broadcast_with(&self, other: &Shape) -> ContractResult<Shape> {
        let r = self.rank().max(other.rank());
        let mut out = vec![1usize; r];
        for i in 0..r {
            let a = if i < r - self.rank() {
                1
            } else {
                self.dims[i - (r - self.rank())]
            };
            let b = if i < r - other.rank() {
                1
            } else {
                other.dims[i - (r - other.rank())]
            };
            if a == b || a == 1 || b == 1 {
                out[i] = a.max(b);
            } else {
                return Err(ContractError::InvalidShape {
                    expected: format!("broadcast-compatible with {:?}", self.dims),
                    actual: format!("{:?}", other.dims),
                });
            }
        }
        Shape::new(out)
    }
}

/// Explicit memory budget contract checked prior to allocation and execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryBudget {
    /// Maximum managed host RAM bytes.
    pub host_bytes: usize,
    /// Optional discrete GPU VRAM budget bytes.
    pub device_bytes: Option<usize>,
    /// Maximum workspace bytes allowed per single operator launch.
    pub workspace_bytes: usize,
    /// Headroom reserve kept free for OS/runtime outside allocator pools.
    pub reserve_bytes: usize,
}

impl MemoryBudget {
    pub fn host_mib(mib: usize) -> Self {
        let bytes = mib.saturating_mul(1024 * 1024);
        Self {
            host_bytes: bytes,
            device_bytes: None,
            workspace_bytes: (128 * 1024 * 1024).min(bytes),
            reserve_bytes: 0,
        }
    }

    pub fn host_bytes_exact(bytes: usize) -> Self {
        Self {
            host_bytes: bytes,
            device_bytes: None,
            workspace_bytes: bytes,
            reserve_bytes: 0,
        }
    }

    pub fn with_workspace_bytes(mut self, bytes: usize) -> Self {
        self.workspace_bytes = bytes;
        self
    }

    pub fn with_workspace_mib(mut self, mib: usize) -> Self {
        self.workspace_bytes = mib.saturating_mul(1024 * 1024);
        self
    }

    pub fn with_reserve_bytes(mut self, bytes: usize) -> Self {
        self.reserve_bytes = bytes;
        self
    }

    pub fn with_device_mib(mut self, mib: usize) -> Self {
        self.device_bytes = Some(mib.saturating_mul(1024 * 1024));
        self
    }

    /// Effective usable host limit after subtracting reserve.
    pub fn effective_host_limit(&self) -> usize {
        self.host_bytes.saturating_sub(self.reserve_bytes)
    }
}

/// Strongly-typed contract error enum covering all PRD safety, capability, and budget boundaries.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ContractError {
    InvalidShape {
        expected: String,
        actual: String,
    },
    SizeOverflow {
        context: String,
    },
    UnsupportedOperator {
        op: String,
        device: String,
    },
    UnsupportedDType {
        op: String,
        dtype: DType,
    },
    UnsupportedDerivative {
        op: String,
        requested: String,
    },
    BudgetInfeasible {
        domain: MemoryDomain,
        requested_bytes: usize,
        budget_bytes: usize,
        mandatory_live_bytes: usize,
        min_workspace_bytes: usize,
        reason: String,
    },
    AllocationFailed {
        domain: MemoryDomain,
        requested_bytes: usize,
        reason: String,
    },
    DeviceLost {
        device: String,
    },
    ParameterVersionMismatch {
        param: ParamId,
        expected: VersionId,
        actual: VersionId,
    },
    ReplayStateMismatch {
        reason: String,
    },
    CheckpointIncompatible {
        expected_schema: u32,
        actual_schema: u32,
        reason: String,
    },
    WitnessInvalid {
        reason: String,
    },
    NonFiniteDetected {
        op: String,
    },
    Io(String),
}

impl fmt::Display for ContractError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ContractError::InvalidShape { expected, actual } => {
                write!(f, "InvalidShape: expected {expected}, got {actual}")
            }
            ContractError::SizeOverflow { context } => write!(f, "SizeOverflow: {context}"),
            ContractError::UnsupportedOperator { op, device } => {
                write!(f, "UnsupportedOperator: {op} on {device}")
            }
            ContractError::UnsupportedDType { op, dtype } => {
                write!(f, "UnsupportedDType: {op} does not support {dtype:?}")
            }
            ContractError::UnsupportedDerivative { op, requested } => {
                write!(f, "UnsupportedDerivative: {op} cannot satisfy {requested}")
            }
            ContractError::BudgetInfeasible {
                domain,
                requested_bytes,
                budget_bytes,
                mandatory_live_bytes,
                min_workspace_bytes,
                reason,
            } => write!(
                f,
                "BudgetInfeasible({domain:?}): requested={requested_bytes}B > budget={budget_bytes}B \
                 (mandatory_live={mandatory_live_bytes}B, min_workspace={min_workspace_bytes}B) — {reason}"
            ),
            ContractError::AllocationFailed {
                domain,
                requested_bytes,
                reason,
            } => write!(
                f,
                "AllocationFailed({domain:?}): {requested_bytes}B — {reason}"
            ),
            ContractError::DeviceLost { device } => write!(f, "DeviceLost: {device}"),
            ContractError::ParameterVersionMismatch {
                param,
                expected,
                actual,
            } => write!(
                f,
                "ParameterVersionMismatch for {param:?}: expected {expected:?}, got {actual:?}"
            ),
            ContractError::ReplayStateMismatch { reason } => {
                write!(f, "ReplayStateMismatch: {reason}")
            }
            ContractError::CheckpointIncompatible {
                expected_schema,
                actual_schema,
                reason,
            } => write!(
                f,
                "CheckpointIncompatible: expected schema v{expected_schema}, got v{actual_schema} ({reason})"
            ),
            ContractError::WitnessInvalid { reason } => write!(f, "WitnessInvalid: {reason}"),
            ContractError::NonFiniteDetected { op } => {
                write!(f, "NonFiniteDetected in operator {op}")
            }
            ContractError::Io(msg) => write!(f, "IoError: {msg}"),
        }
    }
}

impl std::error::Error for ContractError {}

pub type ContractResult<T> = std::result::Result<T, ContractError>;
