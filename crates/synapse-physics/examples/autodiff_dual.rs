use synapse_physics::prelude::*;

fn main() {
    println!("=== Synapse Physics: Automatic Differentiation Demo ===");

    // 1. Forward-mode Dual Number: f(x) = x^2 at x = 2
    let x = Dual::variable(2.0);
    let y = x * x;
    println!("Dual f(x)=x^2 at x=2 -> value={}, derivative={}", y.value, y.derivative);

    // 2. Second-order Jet2: f(x) = sin(pi * x) at x = 0.25
    let pi = std::f64::consts::PI;
    let (v, d1, d2) = forward_second_derivative(|x| (x * pi).sin(), 0.25);
    println!(
        "Jet2 sin(pi*x) at x=0.25 -> val={:.6}, d1={:.6}, d2={:.6}",
        v, d1, d2
    );

    // 3. Mixed-mode Higher-Order AD: exact ∂/∂θ (∂²u_θ/∂x²)
    let model = MLP::builder()
        .input_dim(1)
        .hidden_layers(&[8, 8])
        .output_dim(1)
        .activation(Activation::Tanh)
        .seed(42)
        .build()
        .unwrap();

    let mut tape = Tape::new();
    let p_vars = tape.vars(model.params());
    let jet = model.forward_diff_jet2(&mut tape, &p_vars, &[0.5], 0)[0];
    let loss = tape.square(jet.d2);
    let grads = tape.backward(loss);

    println!(
        "MLP at x=0.5 -> u={:.6}, u_x={:.6}, u_xx={:.6}, ||∂(u_xx^2)/∂θ||={:.6}",
        tape.val(jet.val),
        tape.val(jet.d1),
        tape.val(jet.d2),
        grads
            .wrt_slice(&p_vars)
            .iter()
            .map(|g| g * g)
            .sum::<f64>()
            .sqrt()
    );
}
