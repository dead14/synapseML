use synapse_core::{Result, Rng, SynapseError};

/// Coordinate axis identifier for physics equations and boundary specifications.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Axis {
    X,
    Y,
    Z,
    Time,
    Index(usize),
}

/// 1D closed interval `[min, max]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Interval {
    pub min: f64,
    pub max: f64,
}

impl Interval {
    pub fn new(min: f64, max: f64) -> Self {
        assert!(max > min, "Interval max ({max}) must be > min ({min})");
        Self { min, max }
    }

    pub fn length(&self) -> f64 {
        self.max - self.min
    }

    pub fn contains(&self, x: f64) -> bool {
        x >= self.min && x <= self.max
    }
}

/// 1D spatial interval combined with a time interval: `[x_min, x_max] × [t_min, t_max]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpaceTime {
    pub space: Interval,
    pub time: Interval,
}

impl SpaceTime {
    pub fn new(space: Interval, time: Interval) -> Self {
        Self { space, time }
    }
}

/// General N-dimensional box domain.
#[derive(Debug, Clone, PartialEq)]
pub struct DomainBox {
    pub intervals: Vec<Interval>,
    pub has_time_axis: bool,
}

impl DomainBox {
    pub fn new(intervals: Vec<Interval>, has_time_axis: bool) -> Result<Self> {
        if intervals.is_empty() {
            return Err(SynapseError::DomainError(
                "DomainBox requires at least one interval".into(),
            ));
        }
        Ok(Self {
            intervals,
            has_time_axis,
        })
    }
}

/// Unified domain representation supporting 1D intervals, Space-Time, and N-D boxes.
#[derive(Debug, Clone, PartialEq)]
pub enum Domain {
    Interval1D(Interval),
    SpaceTime2D(SpaceTime),
    BoxND(DomainBox),
}

impl From<Interval> for Domain {
    fn from(interval: Interval) -> Self {
        Domain::Interval1D(interval)
    }
}

impl From<SpaceTime> for Domain {
    fn from(st: SpaceTime) -> Self {
        Domain::SpaceTime2D(st)
    }
}

impl From<DomainBox> for Domain {
    fn from(b: DomainBox) -> Self {
        Domain::BoxND(b)
    }
}

/// Boundary face identifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Boundary {
    /// Minimum bound on X axis (`x = x_min`).
    Left,
    /// Maximum bound on X axis (`x = x_max`).
    Right,
    /// Minimum bound on Y axis.
    Bottom,
    /// Maximum bound on Y axis.
    Top,
    /// Generic axis face.
    Face { axis: usize, upper: bool },
}

/// Strategy for generating collocation and boundary points.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SamplingStrategy {
    Uniform,
    Random,
    LatinHypercube,
}

impl Domain {
    pub fn dim(&self) -> usize {
        match self {
            Domain::Interval1D(_) => 1,
            Domain::SpaceTime2D(_) => 2,
            Domain::BoxND(b) => b.intervals.len(),
        }
    }

    pub fn intervals(&self) -> Vec<Interval> {
        match self {
            Domain::Interval1D(i) => vec![*i],
            Domain::SpaceTime2D(st) => vec![st.space, st.time],
            Domain::BoxND(b) => b.intervals.clone(),
        }
    }

    /// Resolve a symbolic [`Axis`] to a numeric coordinate index in this domain.
    pub fn resolve_axis(&self, axis: Axis) -> usize {
        match (self, axis) {
            (Domain::Interval1D(_), Axis::X | Axis::Time) => 0,
            (Domain::SpaceTime2D(_), Axis::X) => 0,
            (Domain::SpaceTime2D(_), Axis::Time) => 1,
            (Domain::BoxND(b), Axis::Time) if b.has_time_axis => b.intervals.len() - 1,
            (_, Axis::X) => 0,
            (_, Axis::Y) => 1,
            (_, Axis::Z) => 2,
            (_, Axis::Time) => self.dim() - 1,
            (_, Axis::Index(i)) => i,
        }
    }

    /// Resolve the time axis index (for initial conditions).
    pub fn time_axis(&self) -> usize {
        match self {
            Domain::Interval1D(_) => 0,
            Domain::SpaceTime2D(_) => 1,
            Domain::BoxND(b) => {
                if b.has_time_axis {
                    b.intervals.len() - 1
                } else {
                    0
                }
            }
        }
    }

    /// Sample interior collocation points inside the domain.
    pub fn sample_interior(
        &self,
        n: usize,
        strategy: SamplingStrategy,
        rng: &mut Rng,
    ) -> Vec<Vec<f64>> {
        let ivs = self.intervals();
        let dim = ivs.len();
        if n == 0 {
            return Vec::new();
        }

        match strategy {
            SamplingStrategy::Uniform => {
                if dim == 1 {
                    let iv = ivs[0];
                    (0..n)
                        .map(|i| {
                            let frac = (i as f64 + 0.5) / n as f64;
                            vec![iv.min + frac * iv.length()]
                        })
                        .collect()
                } else if dim == 2 {
                    let nx = (n as f64).sqrt().round().max(2.0) as usize;
                    let nt = ((n + nx - 1) / nx).max(2);
                    let mut pts = Vec::with_capacity(nx * nt);
                    for ix in 0..nx {
                        let x = ivs[0].min + ((ix as f64 + 0.5) / nx as f64) * ivs[0].length();
                        for it in 0..nt {
                            let t = ivs[1].min + ((it as f64 + 0.5) / nt as f64) * ivs[1].length();
                            pts.push(vec![x, t]);
                        }
                    }
                    pts.truncate(n);
                    pts
                } else {
                    // Fallback to LHS for >2D uniform requests
                    self.sample_interior(n, SamplingStrategy::LatinHypercube, rng)
                }
            }
            SamplingStrategy::Random => (0..n)
                .map(|_| {
                    ivs.iter()
                        .map(|iv| rng.uniform_range(iv.min, iv.max))
                        .collect()
                })
                .collect(),
            SamplingStrategy::LatinHypercube => {
                // Stratified sampling with independent random permutations per axis
                let mut per_axis: Vec<Vec<f64>> = Vec::with_capacity(dim);
                for iv in &ivs {
                    let mut vals: Vec<f64> = (0..n)
                        .map(|i| {
                            let u = (i as f64 + rng.uniform()) / n as f64;
                            iv.min + u * iv.length()
                        })
                        .collect();
                    rng.shuffle(&mut vals);
                    per_axis.push(vals);
                }
                (0..n)
                    .map(|i| (0..dim).map(|d| per_axis[d][i]).collect())
                    .collect()
            }
        }
    }

    /// Sample points on a specified boundary face and return `(points, outward_normal_axis, normal_sign)`.
    pub fn sample_boundary(
        &self,
        boundary: Boundary,
        n: usize,
        rng: &mut Rng,
    ) -> (Vec<Vec<f64>>, usize, f64) {
        let ivs = self.intervals();
        let (axis, upper) = match boundary {
            Boundary::Left => (0, false),
            Boundary::Right => (0, true),
            Boundary::Bottom => (1, false),
            Boundary::Top => (1, true),
            Boundary::Face { axis, upper } => (axis, upper),
        };
        let fixed_val = if upper {
            ivs[axis].max
        } else {
            ivs[axis].min
        };
        let normal_sign = if upper { 1.0 } else { -1.0 };

        if ivs.len() == 1 {
            return (vec![vec![fixed_val]], axis, normal_sign);
        }

        let mut pts = Vec::with_capacity(n);
        for i in 0..n {
            let mut coord = Vec::with_capacity(ivs.len());
            for (d, iv) in ivs.iter().enumerate() {
                if d == axis {
                    coord.push(fixed_val);
                } else {
                    // Stratified sampling along remaining axes
                    let u = (i as f64 + rng.uniform()) / (n.max(1) as f64);
                    coord.push(iv.min + u * iv.length());
                }
            }
            pts.push(coord);
        }
        (pts, axis, normal_sign)
    }

    /// Sample points at the initial time slice `t = t_min`.
    pub fn sample_initial(&self, n: usize, rng: &mut Rng) -> Vec<Vec<f64>> {
        let ivs = self.intervals();
        let t_axis = self.time_axis();
        let t0 = ivs[t_axis].min;

        if ivs.len() == 1 {
            return vec![vec![t0]];
        }

        let mut pts = Vec::with_capacity(n);
        for i in 0..n {
            let mut coord = Vec::with_capacity(ivs.len());
            for (d, iv) in ivs.iter().enumerate() {
                if d == t_axis {
                    coord.push(t0);
                } else {
                    let u = if n == 1 {
                        0.5
                    } else {
                        (i as f64 + rng.uniform()) / n as f64
                    };
                    coord.push(iv.min + u * iv.length());
                }
            }
            pts.push(coord);
        }
        pts
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lhs_samples_stay_within_bounds() {
        let dom = Domain::from(SpaceTime::new(
            Interval::new(0.0, 1.0),
            Interval::new(0.0, 2.0),
        ));
        let mut rng = Rng::from_seed(99);
        let pts = dom.sample_interior(200, SamplingStrategy::LatinHypercube, &mut rng);
        assert_eq!(pts.len(), 200);
        for p in &pts {
            assert!(p[0] >= 0.0 && p[0] <= 1.0);
            assert!(p[1] >= 0.0 && p[1] <= 2.0);
        }
    }
}
