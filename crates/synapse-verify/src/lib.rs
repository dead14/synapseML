use std::collections::{BTreeMap, HashMap, HashSet};

use synapse_contracts::{
    AllocationWitness, BufferSpec, ContractError, ContractResult, EffectKind, IrGraph,
    MemoryDomain, NodeId, ScheduleAction, StorageId, TrustedKernelRegistry, WITNESS_SCHEMA_VERSION,
};

/// Independently recomputed verification summary produced by [`verify_witness`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifiedReport {
    pub verified_peak_bytes: usize,
    pub verified_total_cost: u64,
    pub recompute_count: usize,
    pub action_count: usize,
}

/// Independently verify an [`AllocationWitness`] against the graph IR and trusted kernel registry.
///
/// Security & scientific invariants enforced (PRD Section 4.8 & Proposition A):
/// - Schema version & graph structural hash must match.
/// - Workspace bytes and execution cost are read ONLY from `TrustedKernelRegistry`, never trusted
///   from planner metadata.
/// - Every operand must be resident before launch; no illegal buffer overlap or use-after-free.
/// - Parameter versions must match expected versions (guards against stale replay across updates).
/// - Kernel derivative capability must satisfy `derivative_request.required_order`.
/// - Peak memory `M_d^π(t)` is recomputed across every event and checked against `budget`.
/// - Forged `claimed_peak_bytes` or `claimed_total_cost` below verified truth are rejected.
pub fn verify_witness(
    graph: &IrGraph,
    witness: &AllocationWitness,
    registry: &TrustedKernelRegistry,
) -> ContractResult<VerifiedReport> {
    if witness.schema_version != WITNESS_SCHEMA_VERSION {
        return Err(ContractError::WitnessInvalid {
            reason: format!(
                "Schema version mismatch: expected {}, got {}",
                WITNESS_SCHEMA_VERSION, witness.schema_version
            ),
        });
    }

    let actual_hash = graph.structural_hash();
    if witness.graph_hash != actual_hash {
        return Err(ContractError::WitnessInvalid {
            reason: format!(
                "Graph hash mismatch: witness={:#x}, graph={:#x}",
                witness.graph_hash, actual_hash
            ),
        });
    }

    // 1. Validate buffer table (unique StorageId, non-zero capacity, power-of-two alignment)
    let mut buffer_map: HashMap<StorageId, &BufferSpec> = HashMap::new();
    for buf in &witness.buffers {
        if buf.capacity_bytes == 0 {
            return Err(ContractError::WitnessInvalid {
                reason: format!("Buffer {:?} has zero capacity", buf.storage),
            });
        }
        if buf.alignment == 0 || !buf.alignment.is_power_of_two() {
            return Err(ContractError::WitnessInvalid {
                reason: format!(
                    "Buffer {:?} has invalid alignment {}",
                    buf.storage, buf.alignment
                ),
            });
        }
        if buffer_map.insert(buf.storage, buf).is_some() {
            return Err(ContractError::WitnessInvalid {
                reason: format!("Duplicate BufferSpec for {:?}", buf.storage),
            });
        }
    }

    // 2. Initialize resident state from initial_residents (pinned roots / parameters)
    let mut node_to_storage: BTreeMap<NodeId, StorageId> = BTreeMap::new();
    let mut storage_to_node: HashMap<StorageId, NodeId> = HashMap::new();
    let mut resident_bytes: usize = 0;

    for (&node_id, &storage_id) in &witness.initial_residents {
        let node = graph.node(node_id).ok_or_else(|| ContractError::WitnessInvalid {
            reason: format!("Initial resident {node_id:?} not found in graph"),
        })?;
        let buf = buffer_map
            .get(&storage_id)
            .ok_or_else(|| ContractError::WitnessInvalid {
                reason: format!("Initial storage {storage_id:?} missing from buffer table"),
            })?;
        if buf.capacity_bytes < node.output_bytes {
            return Err(ContractError::WitnessInvalid {
                reason: format!(
                    "Initial buffer {:?} too small ({} < {} bytes) for node {}",
                    storage_id, buf.capacity_bytes, node.output_bytes, node.name
                ),
            });
        }
        if let Some(prev) = storage_to_node.insert(storage_id, node_id) {
            return Err(ContractError::WitnessInvalid {
                reason: format!(
                    "Illegal initial buffer overlap on {:?} between {:?} and {:?}",
                    storage_id, prev, node_id
                ),
            });
        }
        node_to_storage.insert(node_id, storage_id);
        resident_bytes = resident_bytes
            .checked_add(buf.capacity_bytes)
            .ok_or_else(|| ContractError::SizeOverflow {
                context: "initial resident bytes overflow".into(),
            })?;
    }

    let budget_limit = witness.budget.effective_host_limit();
    let mut peak_bytes = resident_bytes;
    if peak_bytes > budget_limit {
        return Err(ContractError::BudgetInfeasible {
            domain: MemoryDomain::HostRam,
            requested_bytes: peak_bytes,
            budget_bytes: budget_limit,
            mandatory_live_bytes: resident_bytes,
            min_workspace_bytes: 0,
            reason: "Initial resident state exceeds effective host budget".into(),
        });
    }

    let required_order = witness.derivative_request.required_order as u8;
    let mut computed_once: HashSet<NodeId> = witness.initial_residents.keys().copied().collect();
    let mut recompute_count: usize = 0;
    let mut total_cost: u64 = 0;

    // 3. Replay every trace action and independently recompute peak memory & cost
    for (step_idx, action) in witness.actions.iter().enumerate() {
        match action {
            ScheduleAction::Compute {
                node: node_id,
                kernel_id,
                output_storage,
                param_versions,
            } => {
                let node = graph.node(*node_id).ok_or_else(|| ContractError::WitnessInvalid {
                    reason: format!("Step {step_idx}: unknown node {node_id:?}"),
                })?;

                // Verify kernel is permitted for this node AND registered in TrustedKernelRegistry
                if !node.candidate_kernels.contains(kernel_id) {
                    return Err(ContractError::WitnessInvalid {
                        reason: format!(
                            "Step {step_idx}: kernel '{}' is not an allowed candidate for node '{}'",
                            kernel_id.0, node.name
                        ),
                    });
                }
                let kernel_spec = registry.get(kernel_id).ok_or_else(|| {
                    ContractError::WitnessInvalid {
                        reason: format!(
                            "Step {step_idx}: unknown/untrusted kernel '{}'",
                            kernel_id.0
                        ),
                    }
                })?;

                // Verify derivative contract closure
                if kernel_spec.max_derivative_order < required_order {
                    return Err(ContractError::UnsupportedDerivative {
                        op: format!("{} ({})", node.name, kernel_id.0),
                        requested: format!(
                            "order {required_order} (kernel supports max order {})",
                            kernel_spec.max_derivative_order
                        ),
                    });
                }

                // Verify parameter versions match expected step versions
                for (&param_id, &expected_ver) in &witness.expected_param_versions {
                    match param_versions.get(&param_id) {
                        Some(&actual_ver) if actual_ver == expected_ver => {}
                        Some(&actual_ver) => {
                            return Err(ContractError::ParameterVersionMismatch {
                                param: param_id,
                                expected: expected_ver,
                                actual: actual_ver,
                            });
                        }
                        None => {
                            return Err(ContractError::WitnessInvalid {
                                reason: format!(
                                    "Step {step_idx}: missing parameter version proof for {param_id:?}"
                                ),
                            });
                        }
                    }
                }

                // Check illegal rematerialization of stateful/effectful operations
                if computed_once.contains(node_id) {
                    match &node.effect {
                        EffectKind::MutatesParam(_) | EffectKind::ExternalIo => {
                            return Err(ContractError::ReplayStateMismatch {
                                reason: format!(
                                    "Step {step_idx}: illegal rematerialization of effectful node '{}'",
                                    node.name
                                ),
                            });
                        }
                        EffectKind::Pure | EffectKind::StatefulRng { .. } => {
                            recompute_count += 1;
                        }
                    }
                }

                // Verify every input operand is currently resident (supports repeated operands cleanly)
                for &inp in &node.inputs {
                    if !node_to_storage.contains_key(&inp) {
                        return Err(ContractError::WitnessInvalid {
                            reason: format!(
                                "Step {step_idx}: operand {inp:?} required by '{}' is not resident",
                                node.name
                            ),
                        });
                    }
                }

                // Verify output storage capacity and absence of illegal buffer overlap
                let out_buf = buffer_map.get(output_storage).ok_or_else(|| {
                    ContractError::WitnessInvalid {
                        reason: format!(
                            "Step {step_idx}: output storage {output_storage:?} not declared"
                        ),
                    }
                })?;
                if out_buf.capacity_bytes < node.output_bytes {
                    return Err(ContractError::WitnessInvalid {
                        reason: format!(
                            "Step {step_idx}: output buffer {:?} capacity {} < required {} bytes",
                            output_storage, out_buf.capacity_bytes, node.output_bytes
                        ),
                    });
                }
                if let Some(&occupant) = storage_to_node.get(output_storage) {
                    return Err(ContractError::WitnessInvalid {
                        reason: format!(
                            "Step {step_idx}: illegal buffer overlap on {:?} (already live for {:?})",
                            output_storage, occupant
                        ),
                    });
                }
                if node_to_storage.contains_key(node_id) {
                    return Err(ContractError::WitnessInvalid {
                        reason: format!(
                            "Step {step_idx}: node '{}' is already resident without prior Free",
                            node.name
                        ),
                    });
                }

                // Enforce per-operator workspace limit
                if kernel_spec.workspace_bytes > witness.budget.workspace_bytes {
                    return Err(ContractError::BudgetInfeasible {
                        domain: out_buf.domain,
                        requested_bytes: kernel_spec.workspace_bytes,
                        budget_bytes: witness.budget.workspace_bytes,
                        mandatory_live_bytes: resident_bytes,
                        min_workspace_bytes: kernel_spec.workspace_bytes,
                        reason: format!(
                            "Step {step_idx}: kernel '{}' workspace exceeds workspace budget",
                            kernel_id.0
                        ),
                    });
                }

                // Transient peak during compute: current residents + output buffer + trusted kernel workspace
                let transient_bytes = resident_bytes
                    .checked_add(out_buf.capacity_bytes)
                    .and_then(|v| v.checked_add(kernel_spec.workspace_bytes))
                    .ok_or_else(|| ContractError::SizeOverflow {
                        context: format!("step {step_idx} transient peak overflow"),
                    })?;

                if transient_bytes > budget_limit {
                    return Err(ContractError::BudgetInfeasible {
                        domain: out_buf.domain,
                        requested_bytes: transient_bytes,
                        budget_bytes: budget_limit,
                        mandatory_live_bytes: resident_bytes,
                        min_workspace_bytes: kernel_spec.workspace_bytes,
                        reason: format!(
                            "Step {step_idx}: transient peak for '{}' ({}) exceeds budget ({})",
                            node.name, transient_bytes, budget_limit
                        ),
                    });
                }

                peak_bytes = peak_bytes.max(transient_bytes);
                resident_bytes += out_buf.capacity_bytes;
                node_to_storage.insert(*node_id, *output_storage);
                storage_to_node.insert(*output_storage, *node_id);
                computed_once.insert(*node_id);
                total_cost = total_cost.saturating_add(kernel_spec.estimated_cost);
            }
            ScheduleAction::Free {
                node: node_id,
                storage,
            } => {
                let node = graph.node(*node_id).ok_or_else(|| ContractError::WitnessInvalid {
                    reason: format!("Step {step_idx}: Free unknown node {node_id:?}"),
                })?;
                if node.pin_resident {
                    return Err(ContractError::WitnessInvalid {
                        reason: format!(
                            "Step {step_idx}: illegal eviction of pinned root '{}'",
                            node.name
                        ),
                    });
                }
                match node_to_storage.get(node_id) {
                    Some(&live_storage) if live_storage == *storage => {
                        let buf = buffer_map[storage];
                        node_to_storage.remove(node_id);
                        storage_to_node.remove(storage);
                        resident_bytes = resident_bytes.saturating_sub(buf.capacity_bytes);
                    }
                    _ => {
                        return Err(ContractError::WitnessInvalid {
                            reason: format!(
                                "Step {step_idx}: Free mismatch — node {:?} is not resident in {:?}",
                                node_id, storage
                            ),
                        });
                    }
                }
            }
            ScheduleAction::Fence { .. } => {
                // Explicit synchronization barrier recorded
            }
        }
    }

    // 4. Verify all required graph & derivative-query outputs are resident at termination
    for &out_id in &graph.outputs {
        if !node_to_storage.contains_key(&out_id) {
            return Err(ContractError::WitnessInvalid {
                reason: format!("Required graph output {out_id:?} is not resident at end of trace"),
            });
        }
    }
    for &q_id in &witness.derivative_request.query_outputs {
        if !node_to_storage.contains_key(&q_id) {
            return Err(ContractError::WitnessInvalid {
                reason: format!("Required query output {q_id:?} is not resident at end of trace"),
            });
        }
    }

    // 5. Reject forged planner peak or cost under-claims
    if witness.claimed_peak_bytes < peak_bytes {
        return Err(ContractError::WitnessInvalid {
            reason: format!(
                "Forged peak claim: witness claimed {} bytes, verifier computed {} bytes",
                witness.claimed_peak_bytes, peak_bytes
            ),
        });
    }
    if witness.claimed_total_cost < total_cost {
        return Err(ContractError::WitnessInvalid {
            reason: format!(
                "Forged cost claim: witness claimed {}, verifier computed {}",
                witness.claimed_total_cost, total_cost
            ),
        });
    }

    Ok(VerifiedReport {
        verified_peak_bytes: peak_bytes,
        verified_total_cost: total_cost,
        recompute_count,
        action_count: witness.actions.len(),
    })
}
