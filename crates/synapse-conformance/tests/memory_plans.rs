use std::collections::BTreeMap;

use synapse_contracts::{
    ContractError, DType, DerivativeOrder, DerivativeRequest, EffectKind, IrGraph, IrNode,
    KernelId, KernelSpec, MemoryBudget, NodeId, OpKind, ParamId, PlanOutcome, ScheduleAction,
    TrustedKernelRegistry, VersionId,
};
use synapse_core::Rng;
use synapse_runtime::{
    build_synthetic_joint_counterexample, DeepCheckpointedMlp, JointPlanner, PlannerPolicy,
};
use synapse_verify::verify_witness;

#[test]
fn proposition_c_synthetic_joint_counterexample_matches_prd_section_4_7() {
    let (graph, reg, budget) = build_synthetic_joint_counterexample();
    let req = DerivativeRequest::primal(vec![NodeId(4)]);

    let joint = JointPlanner::plan_exact(
        &graph,
        &reg,
        budget,
        req.clone(),
        BTreeMap::new(),
        PlannerPolicy::JointTileAndCheckpoint,
    );
    let greedy = JointPlanner::plan_exact(
        &graph,
        &reg,
        budget,
        req,
        BTreeMap::new(),
        PlannerPolicy::FastestKernelOnly,
    );

    match joint {
        PlanOutcome::VerifiedPlan {
            verified_peak_bytes,
            verified_total_cost,
            recompute_count,
            ..
        } => {
            assert_eq!(verified_total_cost, 14);
            assert_eq!(verified_peak_bytes, 16);
            assert_eq!(recompute_count, 0);
        }
        other => panic!("Expected VerifiedPlan for joint counterexample, got {other:?}"),
    }

    match greedy {
        PlanOutcome::VerifiedPlan {
            verified_peak_bytes,
            verified_total_cost,
            recompute_count,
            ..
        } => {
            assert_eq!(verified_total_cost, 20);
            assert_eq!(verified_peak_bytes, 19);
            assert_eq!(recompute_count, 1);
        }
        other => panic!("Expected VerifiedPlan for greedy counterexample, got {other:?}"),
    }
}

#[test]
fn proposition_c_dijkstra_vs_bellman_ford_zero_disagreements_192_cases() {
    // Reproduce PRD Section 9.2 cross-solver oracle verification:
    // 24 random DAGs (3..=8 nodes) x 4 budgets x 2 policies = 192 comparisons, 0 disagreements!
    let mut rng = Rng::from_seed(20261213);
    let mut total_cases = 0usize;
    let mut feasible_count = 0usize;

    for g_idx in 0..24 {
        let n = 3 + (rng.next_u64() as usize % 6); // 3..=8 nodes
        let mut reg = TrustedKernelRegistry::new();
        let mut nodes = Vec::with_capacity(n);

        // Node 0: pinned root
        nodes.push(IrNode {
            id: NodeId(0),
            name: "root".into(),
            op: OpKind::Input,
            inputs: vec![],
            output_bytes: 1 + (rng.next_u64() as usize % 3),
            effect: EffectKind::Pure,
            pin_resident: true,
            candidate_kernels: vec![],
        });

        for i in 1..n {
            let num_in = 1 + (rng.next_u64() as usize % 2).min(i - 1);
            let mut inputs = Vec::new();
            for _ in 0..num_in {
                let src = rng.gen_index(i);
                inputs.push(NodeId(src));
            }
            let out_bytes = 2 + (rng.next_u64() as usize % 5);
            let k_fast = KernelId::new(format!("g{g_idx}_n{i}_fast"));
            let k_slow = KernelId::new(format!("g{g_idx}_n{i}_slow"));
            let slow_cost = 3 + (rng.next_u64() % 5);
            let fast_cost = 1 + (rng.next_u64() % slow_cost.max(2));
            let fast_ws = 2 + (rng.next_u64() as usize % 7);

            reg.register(KernelSpec {
                id: k_fast.clone(),
                op_name: format!("op_{i}"),
                workspace_bytes: fast_ws,
                estimated_cost: fast_cost,
                supported_dtypes: vec![DType::F32],
                max_derivative_order: 3,
                deterministic: true,
                binary_hash: "oracle".into(),
            });
            reg.register(KernelSpec {
                id: k_slow.clone(),
                op_name: format!("op_{i}"),
                workspace_bytes: 0,
                estimated_cost: slow_cost,
                supported_dtypes: vec![DType::F32],
                max_derivative_order: 3,
                deterministic: true,
                binary_hash: "oracle".into(),
            });

            nodes.push(IrNode {
                id: NodeId(i),
                name: format!("n{i}"),
                op: OpKind::Custom(format!("op_{i}")),
                inputs,
                output_bytes: out_bytes,
                effect: EffectKind::Pure,
                pin_resident: false,
                candidate_kernels: vec![k_fast, k_slow],
            });
        }

        let graph = IrGraph::new(format!("rand_dag_{g_idx}"), nodes, vec![NodeId(n - 1)]);
        let req = DerivativeRequest::primal(vec![NodeId(n - 1)]);

        for budget_val in [8usize, 12, 16, 22] {
            let budget = MemoryBudget::host_bytes_exact(budget_val);
            for policy in [
                PlannerPolicy::JointTileAndCheckpoint,
                PlannerPolicy::FastestKernelOnly,
            ] {
                total_cases += 1;
                let dijk = JointPlanner::plan_exact(
                    &graph,
                    &reg,
                    budget,
                    req.clone(),
                    BTreeMap::new(),
                    policy,
                );
                let bf = JointPlanner::bellman_ford_min_cost(
                    &graph,
                    &reg,
                    budget,
                    DerivativeOrder::Primal,
                    policy,
                );

                match (dijk, bf) {
                    (
                        PlanOutcome::VerifiedPlan {
                            verified_total_cost,
                            ..
                        },
                        Some(bf_cost),
                    ) => {
                        feasible_count += 1;
                        assert_eq!(
                            verified_total_cost, bf_cost,
                            "Dijkstra vs Bellman-Ford mismatch on graph {g_idx} budget {budget_val} policy {policy:?}"
                        );
                    }
                    (PlanOutcome::ProvenInfeasibleWithinModel { .. }, None) => {}
                    (other_d, other_bf) => {
                        panic!("Feasibility disagreement on graph {g_idx}: dijk={other_d:?}, bf={other_bf:?}");
                    }
                }
            }
        }
    }

    assert_eq!(total_cases, 192);
    assert!(feasible_count > 40, "Expected substantial feasible test coverage, got {feasible_count}");
}

#[test]
fn proposition_a_adversarial_witness_mutations_rejected_by_verifier() {
    let (graph, reg, budget) = build_synthetic_joint_counterexample();
    let mut param_vers = BTreeMap::new();
    param_vers.insert(ParamId(0), VersionId(7));

    let req = DerivativeRequest::pinn_mixed_second_order(vec![NodeId(4)], vec![ParamId(0)]);
    let outcome = JointPlanner::plan_exact(
        &graph,
        &reg,
        budget,
        req,
        param_vers,
        PlannerPolicy::JointTileAndCheckpoint,
    );

    let valid_witness = match outcome {
        PlanOutcome::VerifiedPlan { witness, .. } => witness,
        other => panic!("Expected VerifiedPlan, got {other:?}"),
    };
    assert!(verify_witness(&graph, &valid_witness, &reg).is_ok());

    // Mutation 1: Forged lower peak claim
    let mut w1 = valid_witness.clone();
    w1.claimed_peak_bytes -= 1;
    assert!(matches!(
        verify_witness(&graph, &w1, &reg),
        Err(ContractError::WitnessInvalid { .. })
    ));

    // Mutation 2: Forged lower cost claim
    let mut w2 = valid_witness.clone();
    w2.claimed_total_cost -= 1;
    assert!(matches!(
        verify_witness(&graph, &w2, &reg),
        Err(ContractError::WitnessInvalid { .. })
    ));

    // Mutation 3: Tampered graph hash
    let mut w3 = valid_witness.clone();
    w3.graph_hash ^= 0x1;
    assert!(matches!(
        verify_witness(&graph, &w3, &reg),
        Err(ContractError::WitnessInvalid { .. })
    ));

    // Mutation 4: Unknown / unregistered kernel
    let mut w4 = valid_witness.clone();
    if let ScheduleAction::Compute { kernel_id, .. } = &mut w4.actions[0] {
        *kernel_id = KernelId::new("forged_zero_ws_kernel");
    }
    assert!(matches!(
        verify_witness(&graph, &w4, &reg),
        Err(ContractError::WitnessInvalid { .. })
    ));

    // Mutation 5: Stale parameter version mid-step
    let mut w5 = valid_witness.clone();
    if let ScheduleAction::Compute { param_versions, .. } = &mut w5.actions[0] {
        param_versions.insert(ParamId(0), VersionId(8));
    }
    assert!(matches!(
        verify_witness(&graph, &w5, &reg),
        Err(ContractError::ParameterVersionMismatch { .. })
    ));

    // Mutation 6: Missing operand (delete first Compute action producing A)
    let mut w6 = valid_witness.clone();
    w6.actions.remove(0);
    assert!(matches!(
        verify_witness(&graph, &w6, &reg),
        Err(ContractError::WitnessInvalid { .. })
    ));

    // Mutation 7: Illegal eviction of pinned root R
    let mut w7 = valid_witness.clone();
    let root_storage = w7.initial_residents[&NodeId(0)];
    w7.actions.insert(
        0,
        ScheduleAction::Free {
            node: NodeId(0),
            storage: root_storage,
        },
    );
    assert!(matches!(
        verify_witness(&graph, &w7, &reg),
        Err(ContractError::WitnessInvalid { .. })
    ));

    // Mutation 8: Buffer too small for output tensor
    let mut w8 = valid_witness.clone();
    w8.buffers[1].capacity_bytes = 1;
    assert!(matches!(
        verify_witness(&graph, &w8, &reg),
        Err(ContractError::WitnessInvalid { .. })
    ));

    // Mutation 9: Illegal buffer overlap (reuse root storage for node A)
    let mut w9 = valid_witness.clone();
    let root_sid = w9.initial_residents[&NodeId(0)];
    if let ScheduleAction::Compute { output_storage, .. } = &mut w9.actions[0] {
        *output_storage = root_sid;
    }
    assert!(matches!(
        verify_witness(&graph, &w9, &reg),
        Err(ContractError::WitnessInvalid { .. })
    ));

    // Mutation 10: Kernel fails PINN higher-order derivative capability contract
    let mut reg_low_ad = reg.clone();
    let mut k_a = reg.get(&KernelId::new("k_A")).unwrap().clone();
    k_a.max_derivative_order = 1; // Cannot satisfy MixedParamSecondCoord (order 3)
    reg_low_ad.register(k_a);
    assert!(matches!(
        verify_witness(&graph, &valid_witness, &reg_low_ad),
        Err(ContractError::UnsupportedDerivative { .. })
    ));
}

#[test]
fn proposition_b_checkpointed_32_layer_mlp_exact_gradient_parity_and_memory_savings() {
    let mlp = DeepCheckpointedMlp::new(32, 32, 42);
    let x = vec![0.3_f64; 16 * 32];
    let y = vec![-0.2_f64; 16 * 32];

    let save_all = mlp.forward_backward(&x, &y, 16, 1);
    let ckpt6 = mlp.forward_backward(&x, &y, 16, 6);

    // Activation memory must decrease substantially (~3x)
    assert!(
        ckpt6.activation_bytes * 2 < save_all.activation_bytes,
        "Expected >2x activation reduction: save_all={}, ckpt6={}",
        save_all.activation_bytes,
        ckpt6.activation_bytes
    );

    // Exact gradient parity across all 32 layers (Proposition B)
    assert!((save_all.loss - ckpt6.loss).abs() < 1e-14);
    for l in 0..32 {
        for (&a, &b) in save_all.grad_weights[l].iter().zip(ckpt6.grad_weights[l].iter()) {
            assert!(
                (a - b).abs() < 1e-13,
                "Layer {l} weight grad mismatch: {a} vs {b}"
            );
        }
        for (&a, &b) in save_all.grad_biases[l].iter().zip(ckpt6.grad_biases[l].iter()) {
            assert!(
                (a - b).abs() < 1e-13,
                "Layer {l} bias grad mismatch: {a} vs {b}"
            );
        }
    }
}
