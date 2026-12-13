use std::f64::consts::PI;
use synapse_physics::prelude::*;

fn main() -> Result<()> {
    let alpha = 0.1;

    let domain = SpaceTime::new(Interval::new(0.0, 1.0), Interval::new(0.0, 1.0));

    let model = MLP::builder()
        .input_dim(2)
        .hidden_layers(&[24, 24])
        .output_dim(1)
        .activation(Activation::Tanh)
        .seed(42)
        .build()?;

    let equation = PDE::new(move |ctx| {
        let u_t = ctx.grad(Axis::Time);
        let u_xx = ctx.grad2(Axis::X);
        let diff = ctx.scale(u_xx, alpha);
        ctx.sub(u_t, diff)
    });

    let problem = Problem::new(domain, equation)
        .boundary_condition(Boundary::Left, Dirichlet::constant(0.0))
        .boundary_condition(Boundary::Right, Dirichlet::constant(0.0))
        .initial_condition(|x| (PI * x).sin());

    let solver = PINNSolver::builder()
        .model(model)
        .problem(problem)
        .collocation_points(180)
        .boundary_points(30)
        .initial_points(30)
        .sampling(SamplingStrategy::LatinHypercube)
        .optimizer(Adam::new(0.005))
        .epochs(800)
        .lbfgs_iters(150)
        .loss_weights(LossWeights::new(1.0, 1.0, 15.0, 15.0))
        .adaptive_refinement(400, 300, 20)
        .log_interval(200)
        .build()?;

    let solution = solver.train()?;

    // Validate against analytical solution u(x,t) = sin(pi*x) * exp(-alpha * pi^2 * t)
    let mut grid = Vec::new();
    for ix in 0..=20 {
        for it in 0..=20 {
            grid.push(vec![ix as f64 / 20.0, it as f64 / 20.0]);
        }
    }
    let exact = |p: &[f64]| (PI * p[0]).sin() * (-alpha * PI * PI * p[1]).exp();
    let metrics = solution.validate(&grid, exact)?;
    println!("\n{metrics}");
    println!(
        "Peak temperature at x=0.5, t=0.5 -> PINN: {:.5}, Exact: {:.5}",
        solution.predict(&[0.5, 0.5]),
        exact(&[0.5, 0.5])
    );

    Ok(())
}
