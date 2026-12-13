use std::sync::Arc;
use synapse_autodiff::{DiffJet2, Tape, Var};
use synapse_nn::MLP;

use crate::domain::{Axis, Boundary, Domain};

/// Evaluation context passed into user-defined ODE/PDE residual closures.
///
/// Lazily computes and caches mixed-mode higher-order derivatives `(u, ∂u/∂axis, ∂²u/∂axis²)`
/// per axis at the current collocation point, avoiding redundant forward passes.
pub struct FieldContext<'a> {
    tape: &'a mut Tape,
    model: &'a MLP,
    model_params: &'a [Var],
    inverse_params: &'a [Var],
    domain: &'a Domain,
    coords: &'a [f64],
    cached_jets: Vec<Option<DiffJet2>>,
    cached_val: Option<Var>,
}

impl<'a> FieldContext<'a> {
    pub fn new(
        tape: &'a mut Tape,
        model: &'a MLP,
        model_params: &'a [Var],
        inverse_params: &'a [Var],
        domain: &'a Domain,
        coords: &'a [f64],
    ) -> Self {
        Self {
            tape,
            model,
            model_params,
            inverse_params,
            domain,
            coords,
            cached_jets: vec![None; coords.len()],
            cached_val: None,
        }
    }

    fn ensure_jet(&mut self, axis_idx: usize) -> DiffJet2 {
        if let Some(j) = self.cached_jets[axis_idx] {
            return j;
        }
        let out = self.model.forward_diff_jet2(
            self.tape,
            self.model_params,
            self.coords,
            axis_idx,
        )[0];
        self.cached_jets[axis_idx] = Some(out);
        if self.cached_val.is_none() {
            self.cached_val = Some(out.val);
        }
        out
    }

    /// Coordinate value along `axis` at the current collocation point.
    #[inline]
    pub fn coord(&self, axis: Axis) -> f64 {
        let idx = self.domain.resolve_axis(axis);
        self.coords[idx]
    }

    /// Full coordinate slice at the current collocation point.
    #[inline]
    pub fn coords(&self) -> &[f64] {
        self.coords
    }

    /// Network scalar field prediction `u_θ(coords)`.
    pub fn u(&mut self) -> Var {
        if let Some(v) = self.cached_val {
            return v;
        }
        let v = self
            .model
            .forward_var(self.tape, self.model_params, self.coords)[0];
        self.cached_val = Some(v);
        v
    }

    /// First partial derivative `∂u_θ / ∂axis` (differentiable w.r.t. network parameters `θ`).
    pub fn grad(&mut self, axis: Axis) -> Var {
        let idx = self.domain.resolve_axis(axis);
        self.ensure_jet(idx).d1
    }

    /// Second partial derivative `∂²u_θ / ∂axis²` (differentiable w.r.t. network parameters `θ`).
    pub fn grad2(&mut self, axis: Axis) -> Var {
        let idx = self.domain.resolve_axis(axis);
        self.ensure_jet(idx).d2
    }

    /// Spatial Laplacian `∑_i ∂²u_θ / ∂x_i²` over all spatial axes (excludes time in SpaceTime).
    pub fn laplacian(&mut self) -> Var {
        let spatial_dims = match self.domain {
            Domain::SpaceTime2D(_) => 1,
            Domain::BoxND(b) if b.has_time_axis => b.intervals.len() - 1,
            _ => self.coords.len(),
        };
        let mut acc = self.ensure_jet(0).d2;
        for d in 1..spatial_dims {
            let d2 = self.ensure_jet(d).d2;
            acc = self.tape.add(acc, d2);
        }
        acc
    }

    /// Access trainable inverse physics parameter `idx` (e.g., unknown diffusivity `α`).
    #[inline]
    pub fn param(&self, idx: usize) -> Var {
        self.inverse_params[idx]
    }

    /// Mutable access to the underlying reverse-mode AD [`Tape`].
    #[inline]
    pub fn tape(&mut self) -> &mut Tape {
        self.tape
    }

    // Convenience arithmetic delegates for clean residual expressions
    #[inline]
    pub fn add(&mut self, a: Var, b: Var) -> Var {
        self.tape.add(a, b)
    }

    #[inline]
    pub fn sub(&mut self, a: Var, b: Var) -> Var {
        self.tape.sub(a, b)
    }

    #[inline]
    pub fn mul(&mut self, a: Var, b: Var) -> Var {
        self.tape.mul(a, b)
    }

    #[inline]
    pub fn scale(&mut self, a: Var, c: f64) -> Var {
        self.tape.scale(a, c)
    }

    #[inline]
    pub fn add_const(&mut self, a: Var, c: f64) -> Var {
        self.tape.add_const(a, c)
    }

    #[inline]
    pub fn sub_const(&mut self, a: Var, c: f64) -> Var {
        self.tape.sub_const(a, c)
    }
}

/// Differential equation residual `R(u_θ, coords) = 0`.
#[derive(Clone)]
pub struct PDE {
    residual: Arc<dyn Fn(&mut FieldContext<'_>) -> Var + Send + Sync>,
}

impl PDE {
    pub fn new<F>(f: F) -> Self
    where
        F: Fn(&mut FieldContext<'_>) -> Var + Send + Sync + 'static,
    {
        Self {
            residual: Arc::new(f),
        }
    }

    pub fn eval_residual(&self, ctx: &mut FieldContext<'_>) -> Var {
        (self.residual)(ctx)
    }
}

/// Alias for 1D ordinary differential equations using the same unified residual abstraction.
pub type ODE = PDE;

/// Boundary condition type.
#[derive(Clone)]
pub enum BoundaryCondition {
    /// Fixed field value `u(x) = g(x)` on the boundary.
    Dirichlet(Arc<dyn Fn(&[f64]) -> f64 + Send + Sync>),
    /// Outward normal derivative `∂u/∂n(x) = g(x)` on the boundary.
    Neumann(Arc<dyn Fn(&[f64]) -> f64 + Send + Sync>),
}

/// Constructor helpers for Dirichlet boundary conditions.
pub struct Dirichlet;

impl Dirichlet {
    pub fn constant(value: f64) -> BoundaryCondition {
        BoundaryCondition::Dirichlet(Arc::new(move |_| value))
    }

    pub fn func<F>(f: F) -> BoundaryCondition
    where
        F: Fn(&[f64]) -> f64 + Send + Sync + 'static,
    {
        BoundaryCondition::Dirichlet(Arc::new(f))
    }
}

/// Constructor helpers for Neumann boundary conditions.
pub struct Neumann;

impl Neumann {
    pub fn constant(value: f64) -> BoundaryCondition {
        BoundaryCondition::Neumann(Arc::new(move |_| value))
    }

    pub fn func<F>(f: F) -> BoundaryCondition
    where
        F: Fn(&[f64]) -> f64 + Send + Sync + 'static,
    {
        BoundaryCondition::Neumann(Arc::new(f))
    }
}

/// Initial condition applied at `t = t_min`.
#[derive(Clone)]
pub enum InitialCondition {
    /// Initial state `u(x, t_0) = f(x)`.
    Value(Arc<dyn Fn(&[f64]) -> f64 + Send + Sync>),
    /// Initial time derivative `∂u/∂t(x, t_0) = v(x)` (e.g., initial velocity for 2nd-order ODE/PDE).
    Derivative(Arc<dyn Fn(&[f64]) -> f64 + Send + Sync>),
}

/// Observed measurement `(coords, value)` for supervised / hybrid / inverse PINN training.
#[derive(Debug, Clone)]
pub struct Observation {
    pub coords: Vec<f64>,
    pub value: f64,
    pub weight: f64,
}

impl Observation {
    pub fn new(coords: Vec<f64>, value: f64) -> Self {
        Self {
            coords,
            value,
            weight: 1.0,
        }
    }

    pub fn with_weight(mut self, weight: f64) -> Self {
        self.weight = weight;
        self
    }
}

/// Complete specification of a physics-informed differential equation problem.
#[derive(Clone)]
pub struct Problem {
    pub domain: Domain,
    pub equation: PDE,
    pub boundary_conditions: Vec<(Boundary, BoundaryCondition)>,
    pub initial_conditions: Vec<InitialCondition>,
    pub observations: Vec<Observation>,
    pub inverse_param_inits: Vec<(String, f64)>,
}

impl Problem {
    pub fn new<D: Into<Domain>>(domain: D, equation: PDE) -> Self {
        Self {
            domain: domain.into(),
            equation,
            boundary_conditions: Vec::new(),
            initial_conditions: Vec::new(),
            observations: Vec::new(),
            inverse_param_inits: Vec::new(),
        }
    }

    pub fn boundary_condition(
        mut self,
        boundary: Boundary,
        condition: BoundaryCondition,
    ) -> Self {
        self.boundary_conditions.push((boundary, condition));
        self
    }

    /// Add an initial state condition `u(x, t_0) = f(x)` where `x` is the primary spatial coordinate.
    pub fn initial_condition<F>(mut self, f: F) -> Self
    where
        F: Fn(f64) -> f64 + Send + Sync + 'static,
    {
        self.initial_conditions
            .push(InitialCondition::Value(Arc::new(move |coords| f(coords[0]))));
        self
    }

    /// Add a constant initial value `u(t_0) = u0` (handy for 1D ODEs).
    pub fn initial_value(mut self, u0: f64) -> Self {
        self.initial_conditions
            .push(InitialCondition::Value(Arc::new(move |_| u0)));
        self
    }

    /// Add an initial time-derivative condition `∂u/∂t(x, t_0) = v(x)`.
    pub fn initial_derivative<F>(mut self, f: F) -> Self
    where
        F: Fn(f64) -> f64 + Send + Sync + 'static,
    {
        self.initial_conditions
            .push(InitialCondition::Derivative(Arc::new(move |coords| {
                f(coords[0])
            })));
        self
    }

    /// Add observed data points `(coords, value)` for data loss / inverse problems.
    pub fn observations(mut self, obs: Vec<Observation>) -> Self {
        self.observations.extend(obs);
        self
    }

    /// Register a trainable physical parameter for inverse modeling (e.g., thermal diffusivity `α`).
    pub fn inverse_param(mut self, name: impl Into<String>, initial_guess: f64) -> Self {
        self.inverse_param_inits.push((name.into(), initial_guess));
        self
    }
}
