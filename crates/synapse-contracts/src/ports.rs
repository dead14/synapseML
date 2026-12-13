use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

use crate::ir::KernelSpec;
use crate::types::{ContractResult, DType, DeviceKind, KernelId, Layout, MemoryDomain};

/// Trusted kernel registry bound to compiled kernel implementations.
/// Used independently by `synapse-verify` so the planner cannot forge smaller workspaces.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TrustedKernelRegistry {
    kernels: BTreeMap<KernelId, KernelSpec>,
}

impl TrustedKernelRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register(&mut self, spec: KernelSpec) {
        self.kernels.insert(spec.id.clone(), spec);
    }

    pub fn get(&self, id: &KernelId) -> Option<&KernelSpec> {
        self.kernels.get(id)
    }

    pub fn all(&self) -> impl Iterator<Item = &KernelSpec> {
        self.kernels.values()
    }
}

/// Capability matrix row reported by `synapse doctor` and checked before execution.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CapabilityEntry {
    pub op: String,
    pub dtypes: Vec<DType>,
    pub layouts: Vec<Layout>,
    pub device: DeviceKind,
    pub max_derivative_order: u8,
    pub deterministic: bool,
    pub status: String,
}

/// Versioned hardware & operator capability manifest.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CapabilityManifest {
    pub schema_version: u32,
    pub backend_name: String,
    pub device: DeviceKind,
    pub entries: Vec<CapabilityEntry>,
}

/// Separated memory accounting metrics mandated by PRD Section 4.6 & VAL-08.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryReport {
    pub domain: Option<MemoryDomain>,
    pub live_tensor_bytes: usize,
    pub workspace_bytes: usize,
    pub allocated_arena_bytes: usize,
    pub reserved_allocator_bytes: usize,
    pub peak_live_bytes: usize,
    pub peak_reserved_bytes: usize,
    pub recompute_count: usize,
    pub budget_violations: usize,
}

/// Reproducibility experiment manifest mandated by PRD Section 7.9.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunManifest {
    pub schema_version: u32,
    pub framework_version: String,
    pub experiment_name: String,
    pub backend: String,
    pub dtype: DType,
    pub seed: u64,
    pub graph_hash: u64,
    pub host_budget_bytes: usize,
    pub workspace_budget_bytes: usize,
    pub memory_report: MemoryReport,
    pub metrics: BTreeMap<String, f64>,
    pub notes: Vec<String>,
}

/// Port trait for kernel candidate discovery.
pub trait KernelProvider: Send + Sync {
    fn registry(&self) -> &TrustedKernelRegistry;
    fn capability_manifest(&self) -> CapabilityManifest;
}

/// Port trait for budget-enforced storage allocation.
pub trait StorageAllocator: Send + Sync {
    fn reserve(&self, domain: MemoryDomain, bytes: usize) -> ContractResult<()>;
    fn release(&self, domain: MemoryDomain, bytes: usize);
    fn report(&self, domain: MemoryDomain) -> MemoryReport;
}

/// Port trait for scalar telemetry & memory tracing without retaining tensor graphs.
pub trait TelemetrySink: Send + Sync {
    fn record_scalar(&mut self, step: usize, name: &str, value: f64);
    fn record_memory(&mut self, step: usize, report: MemoryReport);
}
