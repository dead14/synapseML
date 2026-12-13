use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

use crate::types::{KernelId, MemoryBudget, MemoryDomain, NodeId, ParamId, StorageId, VersionId};

/// Schema version for witnesses and checkpoints.
pub const WITNESS_SCHEMA_VERSION: u32 = 1;
pub const CHECKPOINT_SCHEMA_VERSION: u32 = 1;

/// Required derivative capability order for a computation query `Q`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum DerivativeOrder {
    /// Forward inference only (0).
    Primal = 0,
    /// First-order VJP/JVP (standard CNN/MLP training) (1).
    FirstOrder = 1,
    /// Second-order spatial/temporal derivatives (u_xx, Laplacian) (2).
    SecondOrderCoord = 2,
    /// Mixed derivative closure: `∂/∂θ (∂²u_θ / ∂x²)` required by PDE PINNs (3).
    MixedParamSecondCoord = 3,
}

/// Explicit mathematical derivative query contract attached to planning and verification.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DerivativeRequest {
    pub query_outputs: Vec<NodeId>,
    pub wrt_params: Vec<ParamId>,
    pub required_order: DerivativeOrder,
    pub retain_graph: bool,
}

impl DerivativeRequest {
    pub fn primal(outputs: Vec<NodeId>) -> Self {
        Self {
            query_outputs: outputs,
            wrt_params: Vec::new(),
            required_order: DerivativeOrder::Primal,
            retain_graph: false,
        }
    }

    pub fn first_order_training(outputs: Vec<NodeId>, params: Vec<ParamId>) -> Self {
        Self {
            query_outputs: outputs,
            wrt_params: params,
            required_order: DerivativeOrder::FirstOrder,
            retain_graph: false,
        }
    }

    pub fn pinn_mixed_second_order(outputs: Vec<NodeId>, params: Vec<ParamId>) -> Self {
        Self {
            query_outputs: outputs,
            wrt_params: params,
            required_order: DerivativeOrder::MixedParamSecondCoord,
            retain_graph: true,
        }
    }
}

/// Physical storage buffer declaration inside an [`AllocationWitness`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BufferSpec {
    pub storage: StorageId,
    pub capacity_bytes: usize,
    pub alignment: usize,
    pub domain: MemoryDomain,
    pub persistent: bool,
}

/// Discrete event in a serialized execution trace `π = (a_1, ..., a_T)`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ScheduleAction {
    /// Compute `node` using `kernel_id`, storing its result in `output_storage`.
    Compute {
        node: NodeId,
        kernel_id: KernelId,
        output_storage: StorageId,
        /// Parameter version observed when launching this action.
        param_versions: BTreeMap<ParamId, VersionId>,
    },
    /// Release a resident transient tensor after all prior consumers have completed.
    Free { node: NodeId, storage: StorageId },
    /// Explicit synchronization fence guaranteeing prior readers finished before reuse.
    Fence { fence_id: u64 },
}

/// Auditable schedule witness checked independently by `synapse-verify`.
///
/// The verifier NEVER trusts `claimed_peak_bytes` or `claimed_total_cost`; it recomputes both
/// from the trace actions and trusted kernel contracts and rejects forged or unsafe plans.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AllocationWitness {
    pub schema_version: u32,
    pub graph_hash: u64,
    pub budget: MemoryBudget,
    pub derivative_request: DerivativeRequest,
    pub buffers: Vec<BufferSpec>,
    pub initial_residents: BTreeMap<NodeId, StorageId>,
    pub expected_param_versions: BTreeMap<ParamId, VersionId>,
    pub actions: Vec<ScheduleAction>,
    pub claimed_peak_bytes: usize,
    pub claimed_total_cost: u64,
}

/// Three distinct planner outcomes mandated by PRD Section 5.1.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum PlanOutcome {
    /// A legal schedule passed independent verification.
    VerifiedPlan {
        witness: AllocationWitness,
        verified_peak_bytes: usize,
        verified_total_cost: u64,
        recompute_count: usize,
    },
    /// Search heuristic/time budget exhausted without proving mathematical infeasibility.
    NoPlanFound {
        reason: String,
        explored_states: usize,
    },
    /// Exhaustive model search or valid lower bound proved no schedule fits within budget.
    ProvenInfeasibleWithinModel {
        mandatory_live_bytes: usize,
        min_workspace_bytes: usize,
        budget_bytes: usize,
        reason: String,
    },
}
