use std::sync::Mutex;

use synapse_contracts::{
    ContractError, ContractResult, MemoryBudget, MemoryDomain, MemoryReport, StorageAllocator,
};

#[derive(Debug, Default)]
struct AllocState {
    live_bytes: usize,
    workspace_bytes: usize,
    peak_live_bytes: usize,
    peak_reserved_bytes: usize,
    budget_violations: usize,
}

/// Budget-enforced host memory allocator implementing atomic pre-allocation reservation (PRD 6.4 Rule 5).
///
/// Tracks live tensor bytes, transient workspace bytes, and peaks separately; rejects any
/// allocation that would violate `MemoryBudget` BEFORE allocating memory.
pub struct BudgetedAllocator {
    budget: MemoryBudget,
    state: Mutex<AllocState>,
}

impl BudgetedAllocator {
    pub fn new(budget: MemoryBudget) -> Self {
        Self {
            budget,
            state: Mutex::new(AllocState::default()),
        }
    }

    pub fn budget(&self) -> MemoryBudget {
        self.budget
    }

    /// Reserve transient kernel workspace bytes with both per-op workspace cap and total host budget checks.
    pub fn reserve_workspace(&self, bytes: usize) -> ContractResult<WorkspaceGuard<'_>> {
        let mut st = self.state.lock().unwrap();
        let effective_limit = self.budget.effective_host_limit();

        if bytes > self.budget.workspace_bytes {
            st.budget_violations += 1;
            return Err(ContractError::BudgetInfeasible {
                domain: MemoryDomain::HostRam,
                requested_bytes: bytes,
                budget_bytes: self.budget.workspace_bytes,
                mandatory_live_bytes: st.live_bytes,
                min_workspace_bytes: bytes,
                reason: "Operator workspace exceeds configured per-operator workspace budget".into(),
            });
        }

        let projected = st
            .live_bytes
            .checked_add(st.workspace_bytes)
            .and_then(|v| v.checked_add(bytes))
            .ok_or_else(|| ContractError::SizeOverflow {
                context: "workspace reservation overflow".into(),
            })?;

        if projected > effective_limit {
            st.budget_violations += 1;
            return Err(ContractError::BudgetInfeasible {
                domain: MemoryDomain::HostRam,
                requested_bytes: projected,
                budget_bytes: effective_limit,
                mandatory_live_bytes: st.live_bytes,
                min_workspace_bytes: bytes,
                reason: "Live payload + workspace exceeds effective host RAM budget".into(),
            });
        }

        st.workspace_bytes += bytes;
        let total = st.live_bytes + st.workspace_bytes;
        st.peak_live_bytes = st.peak_live_bytes.max(total);
        st.peak_reserved_bytes = st.peak_reserved_bytes.max(total);

        Ok(WorkspaceGuard {
            allocator: self,
            bytes,
        })
    }

    fn release_workspace(&self, bytes: usize) {
        let mut st = self.state.lock().unwrap();
        st.workspace_bytes = st.workspace_bytes.saturating_sub(bytes);
    }

    /// Allocate a zero-initialized F32 buffer guarded by the host budget.
    pub fn alloc_f32(&self, len: usize) -> ContractResult<Vec<f32>> {
        let bytes = len
            .checked_mul(4)
            .ok_or_else(|| ContractError::SizeOverflow {
                context: "alloc_f32 byte size overflow".into(),
            })?;
        self.reserve(MemoryDomain::HostRam, bytes)?;
        Ok(vec![0.0_f32; len])
    }

    pub fn free_f32(&self, buf: Vec<f32>) {
        let bytes = buf.len() * 4;
        drop(buf);
        self.release(MemoryDomain::HostRam, bytes);
    }
}

/// RAII guard automatically releasing reserved workspace bytes on drop.
pub struct WorkspaceGuard<'a> {
    allocator: &'a BudgetedAllocator,
    bytes: usize,
}

impl Drop for WorkspaceGuard<'_> {
    fn drop(&mut self) {
        self.allocator.release_workspace(self.bytes);
    }
}

impl StorageAllocator for BudgetedAllocator {
    fn reserve(&self, domain: MemoryDomain, bytes: usize) -> ContractResult<()> {
        let mut st = self.state.lock().unwrap();
        let limit = match domain {
            MemoryDomain::HostRam | MemoryDomain::UnifiedRam => self.budget.effective_host_limit(),
            MemoryDomain::DeviceVram(_) => self.budget.device_bytes.unwrap_or(0),
        };
        let projected = st
            .live_bytes
            .checked_add(st.workspace_bytes)
            .and_then(|v| v.checked_add(bytes))
            .ok_or_else(|| ContractError::SizeOverflow {
                context: "storage reservation overflow".into(),
            })?;
        if projected > limit {
            st.budget_violations += 1;
            return Err(ContractError::BudgetInfeasible {
                domain,
                requested_bytes: projected,
                budget_bytes: limit,
                mandatory_live_bytes: st.live_bytes,
                min_workspace_bytes: st.workspace_bytes,
                reason: "Tensor reservation exceeds domain memory budget".into(),
            });
        }
        st.live_bytes += bytes;
        let total = st.live_bytes + st.workspace_bytes;
        st.peak_live_bytes = st.peak_live_bytes.max(total);
        st.peak_reserved_bytes = st.peak_reserved_bytes.max(total);
        Ok(())
    }

    fn release(&self, _domain: MemoryDomain, bytes: usize) {
        let mut st = self.state.lock().unwrap();
        st.live_bytes = st.live_bytes.saturating_sub(bytes);
    }

    fn report(&self, domain: MemoryDomain) -> MemoryReport {
        let st = self.state.lock().unwrap();
        MemoryReport {
            domain: Some(domain),
            live_tensor_bytes: st.live_bytes,
            workspace_bytes: st.workspace_bytes,
            allocated_arena_bytes: st.live_bytes + st.workspace_bytes,
            reserved_allocator_bytes: st.live_bytes + st.workspace_bytes,
            peak_live_bytes: st.peak_live_bytes,
            peak_reserved_bytes: st.peak_reserved_bytes,
            recompute_count: 0,
            budget_violations: st.budget_violations,
        }
    }
}
