pub mod types;
pub mod ir;
pub mod plan;
pub mod ports;

pub use ir::{EffectKind, IrGraph, IrNode, KernelSpec, OpKind, TensorSpec};
pub use plan::{
    AllocationWitness, BufferSpec, DerivativeOrder, DerivativeRequest, PlanOutcome,
    ScheduleAction, CHECKPOINT_SCHEMA_VERSION, WITNESS_SCHEMA_VERSION,
};
pub use ports::{
    CapabilityEntry, CapabilityManifest, KernelProvider, MemoryReport, RunManifest,
    StorageAllocator, TelemetrySink, TrustedKernelRegistry,
};
pub use types::{
    ContractError, ContractResult, DType, DeviceKind, KernelId, Layout, MemoryBudget,
    MemoryDomain, NodeId, ParamId, Shape, StorageId, VersionId,
};
