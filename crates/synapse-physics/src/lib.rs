pub mod benchmarks;

pub use synapse_autodiff as autodiff;
pub use synapse_core as core;
pub use synapse_corrosion as corrosion;
pub use synapse_equations as equations;
pub use synapse_nn as nn;
pub use synapse_optim as optim;
pub use synapse_pinn as pinn;

/// Ergonomic prelude importing the primary Synapse Physics types and builders.
pub mod prelude {
    pub use synapse_autodiff::{
        forward_derivative, forward_gradient, forward_hessian, forward_jacobian,
        forward_laplacian, forward_second_derivative, DiffJet2, Dual, Gradients, Jet2, Tape, Var,
    };
    pub use synapse_core::{Matrix, Result, Rng, SynapseError, ValidationMetrics, Vector};
    pub use synapse_corrosion::{
        ConstantRateModel, CorrosionConfig, CorrosionLossWeights, DeWaardMilliamsModel,
        DegradationPoint, HybridCorrosionModel, InspectionMeasurement, InspectionSource,
        MechanisticCorrosionModel, OperatingConditions, RemainingLifeReport,
    };
    pub use synapse_equations::{
        Axis, Boundary, BoundaryCondition, Dirichlet, Domain, DomainBox, FieldContext,
        InitialCondition, Interval, Neumann, Observation, Problem, SamplingStrategy, SpaceTime,
        ODE, PDE,
    };
    pub use synapse_nn::{Activation, MLPBuilder, MLP};
    pub use synapse_optim::{Adam, LBFGSResult, Optimizer, LBFGS, SGD};
    pub use synapse_pinn::{
        AdaptiveRefinement, EpochRecord, LossWeights, PINNSolver, PINNSolverBuilder, Solution,
        TrainingHistory,
    };
}
