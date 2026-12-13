use serde::{Deserialize, Serialize};

use crate::types::{DType, DeviceKind, KernelId, Layout, NodeId, ParamId, Shape};

/// Side-effect classification used by planner & verifier to guard legal rematerialization.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum EffectKind {
    /// Pure deterministic mathematical function: freely rematerializable.
    Pure,
    /// Stochastic operation with explicit reproducible key/counter provenance.
    StatefulRng { key: u64, counter: u64 },
    /// Mutates a parameter or optimizer state: never silently replayed across version boundaries.
    MutatesParam(ParamId),
    /// External I/O or non-repeatable side effect.
    ExternalIo,
}

/// Canonical IR operator family shared by CNN, MLP, and Scientific ML graphs.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum OpKind {
    Input,
    Parameter(ParamId),
    Add,
    Sub,
    Mul,
    MatMul,
    Conv2D {
        kernel_h: usize,
        kernel_w: usize,
        stride: usize,
        padding: usize,
    },
    MaxPool2D {
        kernel: usize,
        stride: usize,
    },
    ReLU,
    Tanh,
    Sin,
    Exp,
    Linear,
    CrossEntropy,
    ReduceMean,
    PdeResidual,
    Custom(String),
}

/// Tensor type metadata carried on IR edges.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TensorSpec {
    pub shape: Shape,
    pub dtype: DType,
    pub layout: Layout,
    pub device: DeviceKind,
}

/// Trusted kernel contract bound to binary/version in the kernel registry.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KernelSpec {
    pub id: KernelId,
    pub op_name: String,
    /// Guaranteed upper bound on transient workspace bytes for the bound shape.
    pub workspace_bytes: usize,
    /// Surrogate or profiled execution cost (non-negative units, e.g. microseconds or model units).
    pub estimated_cost: u64,
    pub supported_dtypes: Vec<DType>,
    /// Maximum supported differentiation order (0=primal only, 1=VJP/JVP, 2=2nd coord, 3=mixed ∂_θ ∂²_x).
    pub max_derivative_order: u8,
    pub deterministic: bool,
    pub binary_hash: String,
}

/// Single immutable node in a typed DAG IR.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IrNode {
    pub id: NodeId,
    pub name: String,
    pub op: OpKind,
    pub inputs: Vec<NodeId>,
    /// Output tensor logical size in bytes (or model units for oracle fixtures).
    pub output_bytes: usize,
    pub effect: EffectKind,
    /// Whether this node is an immutable pinned root/parameter that cannot be evicted.
    pub pin_resident: bool,
    /// Candidate kernel IDs from the trusted kernel registry capable of executing this node.
    pub candidate_kernels: Vec<KernelId>,
}

/// Typed DAG IR representing a computation graph prior to scheduling.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IrGraph {
    pub name: String,
    pub nodes: Vec<IrNode>,
    pub outputs: Vec<NodeId>,
}

impl IrGraph {
    pub fn new(name: impl Into<String>, nodes: Vec<IrNode>, outputs: Vec<NodeId>) -> Self {
        Self {
            name: name.into(),
            nodes,
            outputs,
        }
    }

    pub fn node(&self, id: NodeId) -> Option<&IrNode> {
        self.nodes.iter().find(|n| n.id == id)
    }

    /// Deterministic FNV-1a 64-bit structural hash binding witnesses to exact graph/query structure.
    pub fn structural_hash(&self) -> u64 {
        let mut h: u64 = 0xcbf29ce484222325;
        let mix = |h: &mut u64, bytes: &[u8]| {
            for &b in bytes {
                *h ^= b as u64;
                *h = h.wrapping_mul(0x100000001b3);
            }
        };
        mix(&mut h, self.name.as_bytes());
        for node in &self.nodes {
            mix(&mut h, &node.id.0.to_le_bytes());
            mix(&mut h, node.name.as_bytes());
            mix(&mut h, &node.output_bytes.to_le_bytes());
            mix(&mut h, &[node.pin_resident as u8]);
            for inp in &node.inputs {
                mix(&mut h, &inp.0.to_le_bytes());
            }
            for k in &node.candidate_kernels {
                mix(&mut h, k.0.as_bytes());
            }
        }
        for out in &self.outputs {
            mix(&mut h, &out.0.to_le_bytes());
        }
        h
    }
}
