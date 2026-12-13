use synapse_physics::prelude::*;

fn main() -> Result<()> {
    let k = 1.5;
    let domain = Interval::new(0.0, 2.0);

    let model = MLP::builder()
        .input_dim(1)
        .hidden_layers(&[20, 20])
        .output_dim(1)
        .activation(Activation::Tanh)
        .seed(42)
        .build()?;

    let eq = ODE::new(move |ctx| {
        let u = ctx.u();
        let u_t = ctx.grad(Axis::Time);
        let ku = ctx.scale(u, k);
        ctx.add(u_t, ku)
    });

    let problem = Problem::new(domain, eq).initial_value(1.0);

    let solver = PINNSolver::builder()
        .model(model)
        .problem(problem)
        .collocation_points(60)
        .sampling(SamplingStrategy::Uniform)
        .optimizer(Adam::new(5e-3))
        .epochs(600)
        .lbfgs_iters(120)
        .loss_weights(LossWeights::new(1.0, 1.0, 1.0, 10.0))
        .log_interval(200)
        .build()?;

    let sol = solver.train()?;
    let pts: Vec<Vec<f64>> = (0..=100).map(|i| vec![2.0 * i as f64 / 100.0]).collect();
    let metrics = sol.validate(&pts, |p| (-k * p[0]).exp())?;
    println!("\n{metrics}");
    Ok(())
}
