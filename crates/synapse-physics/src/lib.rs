pub mod benchmarks;
pub mod cnn;

pub use synapse_autodiff as autodiff;
pub use synapse_contracts as contracts;
pub use synapse_core as core;
pub use synapse_corrosion as corrosion;
pub use synapse_cpu as cpu;
pub use synapse_equations as equations;
pub use synapse_nn as nn;
pub use synapse_optim as optim;
pub use synapse_pinn as pinn;
pub use synapse_runtime as runtime;
pub use synapse_tensor as tensor;
pub use synapse_verify as verify;

/// Ergonomic prelude importing primary types across Scientific ML, CNN, Memory-Budgeted Runtime,
/// Higher-Order Autodiff, Verifier, and Corrosion Engineering.
pub mod prelude {
    pub use crate::cnn::{
        run_tiled_cnn_sweep, CnnAdamState, CnnCheckpoint, CnnF1, CnnF1Grads, TiledCnnSweepRow,
    };
    pub use synapse_autodiff::{
        forward_derivative, forward_gradient, forward_hessian, forward_jacobian,
        forward_laplacian, forward_second_derivative, run_val03_mixed_derivative_witness, DiffJet2,
        Dual, Gradients, Jet2, Tape, Val03WitnessReport, Var,
    };
    pub use synapse_contracts::{
        AllocationWitness, BufferSpec, CapabilityEntry, CapabilityManifest, ContractError,
        ContractResult, DType, DerivativeOrder, DerivativeRequest, DeviceKind, EffectKind, IrGraph,
        IrNode, KernelId, KernelProvider, KernelSpec, Layout, MemoryBudget, MemoryDomain,
        MemoryReport, NodeId, OpKind, ParamId, PlanOutcome, RunManifest, ScheduleAction, Shape,
        StorageAllocator, StorageId, TensorSpec, TrustedKernelRegistry, VersionId,
    };
    pub use synapse_core::{Matrix, Result, Rng, SynapseError, ValidationMetrics, Vector};
    pub use synapse_corrosion::{
        ConstantRateModel, CorrosionConfig, CorrosionLossWeights, DeWaardMilliamsModel,
        DegradationPoint, HybridCorrosionModel, InspectionMeasurement, InspectionSource,
        MechanisticCorrosionModel, OperatingConditions, RemainingLifeReport,
    };
    pub use synapse_cpu::{BudgetedAllocator, Conv2dConfig, CpuBackend};
    pub use synapse_equations::{
        analyze_heat_identifiability, Axis, Boundary, BoundaryCondition, Dirichlet, Domain,
        DomainBox, FieldContext, IdentifiabilityReport, InitialCondition, Interval, Neumann,
        Observation, PhysicalScaling, PositiveParamMap, Problem, SamplingStrategy, SpaceTime, ODE,
        PDE,
    };
    pub use synapse_nn::{Activation, MLPBuilder, MLP};
    pub use synapse_optim::{Adam, LBFGSResult, Optimizer, LBFGS, SGD};
    pub use synapse_pinn::{
        AdaptiveRefinement, EpochRecord, LossWeights, PINNSolver, PINNSolverBuilder, Solution,
        TrainingHistory,
    };
    pub use synapse_runtime::{
        build_synthetic_joint_counterexample, CheckpointedMlpResult, DeepCheckpointedMlp,
        JointPlanner, PlannerPolicy, Session, SessionBuilder, StorageRegistry, StorageState,
    };
    pub use synapse_tensor::{unique_storage_bytes, Tensor};
    pub use synapse_verify::{verify_witness, VerifiedReport};
}
