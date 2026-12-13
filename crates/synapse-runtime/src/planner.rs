use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap, HashMap};

use synapse_contracts::{
    AllocationWitness, BufferSpec, DerivativeOrder, DerivativeRequest, EffectKind, IrGraph, IrNode,
    KernelId, KernelSpec, MemoryBudget, MemoryDomain, NodeId, OpKind, ParamId, PlanOutcome,
    ScheduleAction, StorageId, TrustedKernelRegistry, VersionId, WITNESS_SCHEMA_VERSION,
};
use synapse_verify::verify_witness;

/// Scheduling policy for ablation experiments (PRD Section 4.7 & 9.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlannerPolicy {
    /// Jointly optimizes kernel workspace choice + activation retention/rematerialization.
    JointTileAndCheckpoint,
    /// Ablation baseline: always picks the fastest kernel per operator first, then rematerializes.
    FastestKernelOnly,
}

#[derive(Debug, Clone)]
enum EdgeAction {
    Compute {
        node_idx: usize,
        kernel_id: KernelId,
    },
    Free {
        node_idx: usize,
    },
}

/// Joint Tile-and-Checkpoint Planner with exact finite-state Dijkstra oracle,
/// independent Bellman–Ford cross-checker, and mandatory `synapse-verify` gating.
pub struct JointPlanner;

impl JointPlanner {
    /// Plan a verified schedule for a serial DAG (`nodes.len() <= 24`) under explicit `MemoryBudget`
    /// and `DerivativeRequest`.
    ///
    /// Guarantees Proposition C (optimal within the finite serial catalog model) and enforces
    /// Proposition A by unconditionally validating the resulting witness via `synapse-verify`.
    pub fn plan_exact(
        graph: &IrGraph,
        registry: &TrustedKernelRegistry,
        budget: MemoryBudget,
        derivative_request: DerivativeRequest,
        expected_param_versions: BTreeMap<ParamId, VersionId>,
        policy: PlannerPolicy,
    ) -> PlanOutcome {
        let n = graph.nodes.len();
        if n == 0 || n > 24 {
            return PlanOutcome::NoPlanFound {
                reason: format!("Exact bitmask oracle supports 1..=24 nodes, got {n}"),
                explored_states: 0,
            };
        }

        // Map NodeId -> dense bit index 0..n
        let mut id_to_idx: HashMap<NodeId, usize> = HashMap::with_capacity(n);
        for (i, node) in graph.nodes.iter().enumerate() {
            id_to_idx.insert(node.id, i);
        }

        let budget_limit = budget.effective_host_limit();
        let required_order = derivative_request.required_order as u8;

        // Build filtered kernel candidates per node according to derivative contract & policy
        let mut allowed_kernels: Vec<Vec<&KernelSpec>> = Vec::with_capacity(n);
        let mut min_ws_global = 0usize;
        for node in &graph.nodes {
            if node.pin_resident {
                allowed_kernels.push(Vec::new());
                continue;
            }
            let mut cands: Vec<&KernelSpec> = node
                .candidate_kernels
                .iter()
                .filter_map(|kid| registry.get(kid))
                .filter(|spec| {
                    spec.max_derivative_order >= required_order
                        && spec.workspace_bytes <= budget.workspace_bytes
                })
                .collect();

            if cands.is_empty() {
                return PlanOutcome::ProvenInfeasibleWithinModel {
                    mandatory_live_bytes: node.output_bytes,
                    min_workspace_bytes: node
                        .candidate_kernels
                        .iter()
                        .filter_map(|k| registry.get(k))
                        .map(|s| s.workspace_bytes)
                        .min()
                        .unwrap_or(0),
                    budget_bytes: budget_limit,
                    reason: format!(
                        "No kernel for node '{}' satisfies derivative order {} and workspace budget {}",
                        node.name, required_order, budget.workspace_bytes
                    ),
                };
            }

            if policy == PlannerPolicy::FastestKernelOnly {
                cands.sort_by(|a, b| {
                    a.estimated_cost
                        .cmp(&b.estimated_cost)
                        .then_with(|| a.workspace_bytes.cmp(&b.workspace_bytes))
                        .then_with(|| a.id.cmp(&b.id))
                });
                cands.truncate(1);
            } else {
                cands.sort_by(|a, b| a.id.cmp(&b.id));
            }

            min_ws_global = min_ws_global.max(
                cands
                    .iter()
                    .map(|c| c.workspace_bytes)
                    .min()
                    .unwrap_or(0),
            );
            allowed_kernels.push(cands);
        }

        // Precompute input bitmasks, initial pinned mask, and target outputs bitmask
        let mut input_masks = vec![0u32; n];
        let mut init_mask = 0u32;
        let mut mandatory_live = 0usize;
        for (i, node) in graph.nodes.iter().enumerate() {
            if node.pin_resident {
                init_mask |= 1u32 << i;
                mandatory_live += node.output_bytes;
            }
            for inp in &node.inputs {
                if let Some(&idx) = id_to_idx.get(inp) {
                    input_masks[i] |= 1u32 << idx;
                }
            }
        }

        if mandatory_live > budget_limit {
            return PlanOutcome::ProvenInfeasibleWithinModel {
                mandatory_live_bytes: mandatory_live,
                min_workspace_bytes: min_ws_global,
                budget_bytes: budget_limit,
                reason: "Pinned root/parameter buffers alone exceed effective host budget".into(),
            };
        }

        let mut target_mask = 0u32;
        for out_id in graph
            .outputs
            .iter()
            .chain(derivative_request.query_outputs.iter())
        {
            if let Some(&idx) = id_to_idx.get(out_id) {
                target_mask |= 1u32 << idx;
            }
        }

        let mask_bytes = |mask: u32| -> usize {
            let mut sum = 0usize;
            for i in 0..n {
                if (mask & (1u32 << i)) != 0 {
                    sum += graph.nodes[i].output_bytes;
                }
            }
            sum
        };

        // Dijkstra shortest-path search on finite resident-mask state graph
        // Priority: (cost, peak_bytes, mask) for deterministic tie-breaking
        let mut best: HashMap<u32, (u64, usize)> = HashMap::new();
        let mut parent: HashMap<u32, (u32, EdgeAction)> = HashMap::new();
        let mut heap: BinaryHeap<Reverse<(u64, usize, u32)>> = BinaryHeap::new();

        let init_bytes = mask_bytes(init_mask);
        best.insert(init_mask, (0, init_bytes));
        heap.push(Reverse((0, init_bytes, init_mask)));

        let mut best_goal: Option<(u64, usize, u32)> = None;
        let mut explored = 0usize;

        while let Some(Reverse((cost, peak, mask))) = heap.pop() {
            if let Some(&(bc, bp)) = best.get(&mask) {
                if (cost, peak) > (bc, bp) {
                    continue;
                }
            }
            explored += 1;

            if (mask & target_mask) == target_mask {
                best_goal = Some((cost, peak, mask));
                break;
            }

            let cur_bytes = mask_bytes(mask);

            // Transition 1: Compute any non-resident node whose inputs are all resident
            for i in 0..n {
                if (mask & (1u32 << i)) != 0 || graph.nodes[i].pin_resident {
                    continue;
                }
                if (mask & input_masks[i]) != input_masks[i] {
                    continue;
                }
                for spec in &allowed_kernels[i] {
                    let transient = cur_bytes + graph.nodes[i].output_bytes + spec.workspace_bytes;
                    if transient > budget_limit {
                        continue;
                    }
                    let next_mask = mask | (1u32 << i);
                    let next_cost = cost + spec.estimated_cost;
                    let next_peak = peak.max(transient);
                    let improved = match best.get(&next_mask) {
                        Some(&(bc, bp)) => (next_cost, next_peak) < (bc, bp),
                        None => true,
                    };
                    if improved {
                        best.insert(next_mask, (next_cost, next_peak));
                        parent.insert(
                            next_mask,
                            (
                                mask,
                                EdgeAction::Compute {
                                    node_idx: i,
                                    kernel_id: spec.id.clone(),
                                },
                            ),
                        );
                        heap.push(Reverse((next_cost, next_peak, next_mask)));
                    }
                }
            }

            // Transition 2: Free any non-pinned resident node (rematerialization eviction)
            for i in 0..n {
                if (mask & (1u32 << i)) == 0 || graph.nodes[i].pin_resident {
                    continue;
                }
                // Effectful nodes cannot be freely evicted & replayed
                if matches!(
                    graph.nodes[i].effect,
                    EffectKind::MutatesParam(_) | EffectKind::ExternalIo
                ) {
                    continue;
                }
                let next_mask = mask & !(1u32 << i);
                let improved = match best.get(&next_mask) {
                    Some(&(bc, bp)) => (cost, peak) < (bc, bp),
                    None => true,
                };
                if improved {
                    best.insert(next_mask, (cost, peak));
                    parent.insert(next_mask, (mask, EdgeAction::Free { node_idx: i }));
                    heap.push(Reverse((cost, peak, next_mask)));
                }
            }
        }

        let Some((total_cost, peak_bytes, goal_mask)) = best_goal else {
            return PlanOutcome::ProvenInfeasibleWithinModel {
                mandatory_live_bytes: mandatory_live,
                min_workspace_bytes: min_ws_global,
                budget_bytes: budget_limit,
                reason: format!(
                    "Exhaustive search ({explored} states) found no legal schedule within budget {budget_limit}"
                ),
            };
        };

        // Reconstruct action sequence from goal_mask back to init_mask
        let mut rev_edges = Vec::new();
        let mut cur = goal_mask;
        while cur != init_mask {
            let (prev, edge) = parent[&cur].clone();
            rev_edges.push(edge);
            cur = prev;
        }
        rev_edges.reverse();

        // Assign distinct generational storage buffers per node allocation lifetime
        let mut buffers = Vec::new();
        let mut initial_residents = BTreeMap::new();
        let mut active_storage: HashMap<usize, StorageId> = HashMap::new();
        let mut next_storage_idx = 1usize;

        for (i, node) in graph.nodes.iter().enumerate() {
            if node.pin_resident {
                let sid = StorageId::new(next_storage_idx, 1);
                next_storage_idx += 1;
                buffers.push(BufferSpec {
                    storage: sid,
                    capacity_bytes: node.output_bytes,
                    alignment: 64,
                    domain: MemoryDomain::HostRam,
                    persistent: true,
                });
                initial_residents.insert(node.id, sid);
                active_storage.insert(i, sid);
            }
        }

        let mut actions = Vec::with_capacity(rev_edges.len());
        let mut fence_counter = 1u64;
        for edge in rev_edges {
            match edge {
                EdgeAction::Compute {
                    node_idx,
                    kernel_id,
                    ..
                } => {
                    let node = &graph.nodes[node_idx];
                    let sid = StorageId::new(next_storage_idx, 1);
                    next_storage_idx += 1;
                    buffers.push(BufferSpec {
                        storage: sid,
                        capacity_bytes: node.output_bytes,
                        alignment: 64,
                        domain: MemoryDomain::HostRam,
                        persistent: false,
                    });
                    active_storage.insert(node_idx, sid);
                    actions.push(ScheduleAction::Compute {
                        node: node.id,
                        kernel_id,
                        output_storage: sid,
                        param_versions: expected_param_versions.clone(),
                    });
                }
                EdgeAction::Free { node_idx } => {
                    let node = &graph.nodes[node_idx];
                    let sid = active_storage.remove(&node_idx).unwrap();
                    actions.push(ScheduleAction::Fence {
                        fence_id: fence_counter,
                    });
                    fence_counter += 1;
                    actions.push(ScheduleAction::Free {
                        node: node.id,
                        storage: sid,
                    });
                }
            }
        }

        let witness = AllocationWitness {
            schema_version: WITNESS_SCHEMA_VERSION,
            graph_hash: graph.structural_hash(),
            budget,
            derivative_request,
            buffers,
            initial_residents,
            expected_param_versions,
            actions,
            claimed_peak_bytes: peak_bytes,
            claimed_total_cost: total_cost,
        };

        // Mandatory independent verification gate (PRD Section 5.2 step 8: no bypass allowed!)
        match verify_witness(graph, &witness, registry) {
            Ok(report) => PlanOutcome::VerifiedPlan {
                witness,
                verified_peak_bytes: report.verified_peak_bytes,
                verified_total_cost: report.verified_total_cost,
                recompute_count: report.recompute_count,
            },
            Err(err) => PlanOutcome::NoPlanFound {
                reason: format!("Verifier rejected planner witness: {err}"),
                explored_states: explored,
            },
        }
    }

    /// Independent Bellman–Ford shortest-path solver on the exact finite state space
    /// to cross-check Dijkstra (PRD Section 4.7 & 9.2 Proposition C).
    pub fn bellman_ford_min_cost(
        graph: &IrGraph,
        registry: &TrustedKernelRegistry,
        budget: MemoryBudget,
        required_order: DerivativeOrder,
        policy: PlannerPolicy,
    ) -> Option<u64> {
        let n = graph.nodes.len();
        assert!(n <= 12, "Bellman-Ford full state-space enumeration is for small oracle graphs <=12 nodes");
        let num_states = 1usize << n;
        let budget_limit = budget.effective_host_limit();
        let req_ord = required_order as u8;

        let mut id_to_idx: HashMap<NodeId, usize> = HashMap::new();
        for (i, node) in graph.nodes.iter().enumerate() {
            id_to_idx.insert(node.id, i);
        }

        let mut allowed_kernels: Vec<Vec<&KernelSpec>> = Vec::with_capacity(n);
        for node in &graph.nodes {
            if node.pin_resident {
                allowed_kernels.push(Vec::new());
                continue;
            }
            let mut cands: Vec<&KernelSpec> = node
                .candidate_kernels
                .iter()
                .filter_map(|kid| registry.get(kid))
                .filter(|s| s.max_derivative_order >= req_ord && s.workspace_bytes <= budget.workspace_bytes)
                .collect();
            if cands.is_empty() {
                return None;
            }
            if policy == PlannerPolicy::FastestKernelOnly {
                cands.sort_by(|a, b| {
                    a.estimated_cost
                        .cmp(&b.estimated_cost)
                        .then_with(|| a.workspace_bytes.cmp(&b.workspace_bytes))
                        .then_with(|| a.id.cmp(&b.id))
                });
                cands.truncate(1);
            }
            allowed_kernels.push(cands);
        }

        let mut input_masks = vec![0usize; n];
        let mut init_mask = 0usize;
        for (i, node) in graph.nodes.iter().enumerate() {
            if node.pin_resident {
                init_mask |= 1 << i;
            }
            for inp in &node.inputs {
                input_masks[i] |= 1 << id_to_idx[inp];
            }
        }
        let mut target_mask = 0usize;
        for out_id in &graph.outputs {
            target_mask |= 1 << id_to_idx[out_id];
        }

        let mut state_bytes = vec![0usize; num_states];
        for s in 0..num_states {
            let mut sum = 0;
            for i in 0..n {
                if (s & (1 << i)) != 0 {
                    sum += graph.nodes[i].output_bytes;
                }
            }
            state_bytes[s] = sum;
        }
        if state_bytes[init_mask] > budget_limit {
            return None;
        }

        // Enumerate all directed edges (u -> v, weight)
        let mut edges: Vec<(usize, usize, u64)> = Vec::new();
        for s in 0..num_states {
            if (s & init_mask) != init_mask || state_bytes[s] > budget_limit {
                continue;
            }
            for i in 0..n {
                if (s & (1 << i)) == 0 && !graph.nodes[i].pin_resident {
                    if (s & input_masks[i]) == input_masks[i] {
                        for spec in &allowed_kernels[i] {
                            let transient =
                                state_bytes[s] + graph.nodes[i].output_bytes + spec.workspace_bytes;
                            if transient <= budget_limit {
                                edges.push((s, s | (1 << i), spec.estimated_cost));
                            }
                        }
                    }
                } else if (s & (1 << i)) != 0 && !graph.nodes[i].pin_resident {
                    if !matches!(
                        graph.nodes[i].effect,
                        EffectKind::MutatesParam(_) | EffectKind::ExternalIo
                    ) {
                        edges.push((s, s & !(1 << i), 0));
                    }
                }
            }
        }

        let mut dist = vec![u64::MAX; num_states];
        dist[init_mask] = 0;

        for _ in 0..num_states {
            let mut changed = false;
            for &(u, v, w) in &edges {
                if dist[u] != u64::MAX {
                    let cand = dist[u].saturating_add(w);
                    if cand < dist[v] {
                        dist[v] = cand;
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }

        (0..num_states)
            .filter(|&s| (s & target_mask) == target_mask && dist[s] != u64::MAX)
            .map(|s| dist[s])
            .min()
    }
}

/// Reproduce the exact synthetic joint-workspace/rematerialization counterexample from PRD Section 4.7:
/// `R -> A -> B -> C`, `D(A, C)`; sizes `1, 5, 5, 5, 1`; costs `A=8, B=2, D=1`;
/// `C_fast=(cost 1, ws 8)`, `C_slow=(cost 3, ws 0)`; budget = `20`.
///
/// Expected result:
/// - `JointTileAndCheckpoint`: cost **14**, peak **16** (keeps A, picks slow C with 0 workspace)
/// - `FastestKernelOnly`: cost **20**, peak **19** (must evict and recompute A!)
pub fn build_synthetic_joint_counterexample() -> (IrGraph, TrustedKernelRegistry, MemoryBudget) {
    let mut reg = TrustedKernelRegistry::new();
    let mk_kernel = |id: &str, ws: usize, cost: u64| KernelSpec {
        id: KernelId::new(id),
        op_name: id.into(),
        workspace_bytes: ws,
        estimated_cost: cost,
        supported_dtypes: vec![synapse_contracts::DType::F32],
        max_derivative_order: 3,
        deterministic: true,
        binary_hash: format!("oracle-{id}-v1"),
    };

    reg.register(mk_kernel("k_A", 0, 8));
    reg.register(mk_kernel("k_B", 0, 2));
    reg.register(mk_kernel("k_C_fast", 8, 1));
    reg.register(mk_kernel("k_C_slow", 0, 3));
    reg.register(mk_kernel("k_D", 0, 1));

    let nodes = vec![
        IrNode {
            id: NodeId(0),
            name: "R".into(),
            op: OpKind::Input,
            inputs: vec![],
            output_bytes: 1,
            effect: EffectKind::Pure,
            pin_resident: true,
            candidate_kernels: vec![],
        },
        IrNode {
            id: NodeId(1),
            name: "A".into(),
            op: OpKind::Custom("A".into()),
            inputs: vec![NodeId(0)],
            output_bytes: 5,
            effect: EffectKind::Pure,
            pin_resident: false,
            candidate_kernels: vec![KernelId::new("k_A")],
        },
        IrNode {
            id: NodeId(2),
            name: "B".into(),
            op: OpKind::Custom("B".into()),
            inputs: vec![NodeId(1)],
            output_bytes: 5,
            effect: EffectKind::Pure,
            pin_resident: false,
            candidate_kernels: vec![KernelId::new("k_B")],
        },
        IrNode {
            id: NodeId(3),
            name: "C".into(),
            op: OpKind::Custom("C".into()),
            inputs: vec![NodeId(2)],
            output_bytes: 5,
            effect: EffectKind::Pure,
            pin_resident: false,
            candidate_kernels: vec![KernelId::new("k_C_fast"), KernelId::new("k_C_slow")],
        },
        IrNode {
            id: NodeId(4),
            name: "D".into(),
            op: OpKind::Custom("D".into()),
            inputs: vec![NodeId(1), NodeId(3)],
            output_bytes: 1,
            effect: EffectKind::Pure,
            pin_resident: false,
            candidate_kernels: vec![KernelId::new("k_D")],
        },
    ];

    let graph = IrGraph::new("synthetic_joint_counterexample", nodes, vec![NodeId(4)]);
    let budget = MemoryBudget::host_bytes_exact(20);
    (graph, reg, budget)
}
