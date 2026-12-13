use std::f64::consts::PI;
use synapse_physics::prelude::*;

fn main() -> Result<()> {
    let omega = 2.0;
    let omega_sq = omega * omega;
    let domain = Interval::new(0.0, PI);

    let model = MLP::builder()
        .input_dim(1)
        .hidden_layers(&[24, 24])
        .output_dim(1)
        .activation(Activation::Tanh)
        .seed(11)
        .build()?;

    let eq = ODE::new(move |ctx| {
        let u = ctx.u();
        let u_tt = ctx.grad2(Axis::Time);
        let w2u = ctx.scale(u, omega_sq);
        ctx.add(u_tt, w2u)
    });

    let problem = Problem::new(domain, eq)
        .initial_value(1.0)
        .initial_derivative(|_| 0.0);

    let solver = PINNSolver::builder()
        .model(model)
        .problem(problem)
        .collocation_points(80)
        .sampling(SamplingStrategy::Uniform)
        .optimizer(Adam::new(5e-3))
        .epochs(900)
        .lbfgs_iters(180)
        .loss_weights(LossWeights::new(1.0, 1.0, 1.0, 20.0))
        .log_interval(300)
        .build()?;

    let sol = solver.train()?;
    let pts: Vec<Vec<f64>> = (0..=100).map(|i| vec![PI * i as f64 / 100.0]).collect();
    let metrics = sol.validate(&pts, |p| (omega * p[0]).cos())?;
    println!("\n{metrics}");
    Ok(())
}
