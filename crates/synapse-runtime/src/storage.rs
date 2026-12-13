use std::collections::HashMap;

use synapse_contracts::{
    ContractError, ContractResult, MemoryBudget, MemoryDomain, MemoryReport, StorageId,
};

/// Lifecycle state of a physical storage slot (PRD Section 6.4 Rule 4: drop host != completion).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StorageState {
    Active,
    PendingCompletion { fence_id: u64 },
    Reusable,
}

#[derive(Debug, Clone)]
pub struct StorageRecord {
    pub id: StorageId,
    pub capacity_bytes: usize,
    pub alignment: usize,
    pub domain: MemoryDomain,
    pub state: StorageState,
    pub persistent: bool,
}

/// Single source of truth for managed storage reservations, generational handles,
/// fence-aware reuse, and separated memory accounting (PRD Section 6.4).
#[derive(Debug)]
pub struct StorageRegistry {
    budget: MemoryBudget,
    next_index: usize,
    records: HashMap<StorageId, StorageRecord>,
    live_bytes: usize,
    reserved_bytes: usize,
    peak_live_bytes: usize,
    peak_reserved_bytes: usize,
    budget_violations: usize,
}

impl StorageRegistry {
    pub fn new(budget: MemoryBudget) -> Self {
        Self {
            budget,
            next_index: 1,
            records: HashMap::new(),
            live_bytes: 0,
            reserved_bytes: 0,
            peak_live_bytes: 0,
            peak_reserved_bytes: 0,
            budget_violations: 0,
        }
    }

    /// Allocate or reuse a pooled storage slot after enforcing the domain memory budget.
    pub fn allocate(
        &mut self,
        capacity_bytes: usize,
        alignment: usize,
        domain: MemoryDomain,
        persistent: bool,
    ) -> ContractResult<StorageId> {
        if alignment == 0 || !alignment.is_power_of_two() {
            return Err(ContractError::InvalidShape {
                expected: "power-of-two alignment".into(),
                actual: alignment.to_string(),
            });
        }

        // Attempt reuse of a `Reusable` slot in the same domain with sufficient capacity
        if !persistent {
            let reusable_id = self
                .records
                .values()
                .filter(|r| {
                    r.state == StorageState::Reusable
                        && r.domain == domain
                        && !r.persistent
                        && r.capacity_bytes >= capacity_bytes
                        && r.alignment >= alignment
                })
                .min_by_key(|r| r.capacity_bytes)
                .map(|r| r.id);

            if let Some(old_id) = reusable_id {
                let mut rec = self.records.remove(&old_id).unwrap();
                let new_id = StorageId::new(old_id.index, old_id.generation + 1);
                rec.id = new_id;
                rec.state = StorageState::Active;
                self.live_bytes += rec.capacity_bytes;
                self.peak_live_bytes = self.peak_live_bytes.max(self.live_bytes);
                self.records.insert(new_id, rec);
                return Ok(new_id);
            }
        }

        let limit = match domain {
            MemoryDomain::HostRam | MemoryDomain::UnifiedRam => self.budget.effective_host_limit(),
            MemoryDomain::DeviceVram(_) => self.budget.device_bytes.unwrap_or(0),
        };

        let projected = self
            .reserved_bytes
            .checked_add(capacity_bytes)
            .ok_or_else(|| ContractError::SizeOverflow {
                context: "StorageRegistry reserved_bytes overflow".into(),
            })?;

        if projected > limit {
            self.budget_violations += 1;
            return Err(ContractError::BudgetInfeasible {
                domain,
                requested_bytes: projected,
                budget_bytes: limit,
                mandatory_live_bytes: self.live_bytes,
                min_workspace_bytes: 0,
                reason: "StorageRegistry allocation exceeds domain budget".into(),
            });
        }

        let id = StorageId::new(self.next_index, 1);
        self.next_index += 1;
        self.records.insert(
            id,
            StorageRecord {
                id,
                capacity_bytes,
                alignment,
                domain,
                state: StorageState::Active,
                persistent,
            },
        );
        self.live_bytes += capacity_bytes;
        self.reserved_bytes += capacity_bytes;
        self.peak_live_bytes = self.peak_live_bytes.max(self.live_bytes);
        self.peak_reserved_bytes = self.peak_reserved_bytes.max(self.reserved_bytes);
        Ok(id)
    }

    /// Release an active storage slot. If `fence_id` is `Some`, it enters `PendingCompletion`
    /// and CANNOT be reused until `complete_fence(fence_id)` is called.
    pub fn release(&mut self, id: StorageId, fence_id: Option<u64>) -> ContractResult<()> {
        let rec = self
            .records
            .get_mut(&id)
            .ok_or_else(|| ContractError::ReplayStateMismatch {
                reason: format!("Stale or unknown StorageId {id:?} on release"),
            })?;
        if rec.state != StorageState::Active {
            return Err(ContractError::ReplayStateMismatch {
                reason: format!("Double release of StorageId {id:?} (state={:?})", rec.state),
            });
        }
        self.live_bytes = self.live_bytes.saturating_sub(rec.capacity_bytes);
        rec.state = match fence_id {
            Some(fid) => StorageState::PendingCompletion { fence_id: fid },
            None => StorageState::Reusable,
        };
        Ok(())
    }

    /// Mark all pending buffers up to `fence_id` as completed and legally reusable.
    pub fn complete_fence(&mut self, fence_id: u64) {
        for rec in self.records.values_mut() {
            if let StorageState::PendingCompletion { fence_id: fid } = rec.state {
                if fid <= fence_id {
                    rec.state = StorageState::Reusable;
                }
            }
        }
    }

    pub fn get(&self, id: StorageId) -> Option<&StorageRecord> {
        self.records.get(&id)
    }

    pub fn report(&self, domain: MemoryDomain) -> MemoryReport {
        MemoryReport {
            domain: Some(domain),
            live_tensor_bytes: self.live_bytes,
            workspace_bytes: 0,
            allocated_arena_bytes: self.reserved_bytes,
            reserved_allocator_bytes: self.reserved_bytes,
            peak_live_bytes: self.peak_live_bytes,
            peak_reserved_bytes: self.peak_reserved_bytes,
            recompute_count: 0,
            budget_violations: self.budget_violations,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fence_guards_reuse_and_generational_handle_catches_stale_use() {
        let mut reg = StorageRegistry::new(MemoryBudget::host_bytes_exact(1024));
        let s1 = reg.allocate(256, 64, MemoryDomain::HostRam, false).unwrap();
        reg.release(s1, Some(10)).unwrap();

        // While fence 10 is incomplete, slot cannot be reused -> allocates fresh slot
        let s2 = reg.allocate(256, 64, MemoryDomain::HostRam, false).unwrap();
        assert_ne!(s1.index, s2.index);

        // Complete fence 10 -> s1 becomes reusable with incremented generation
        reg.complete_fence(10);
        let s3 = reg.allocate(256, 64, MemoryDomain::HostRam, false).unwrap();
        assert_eq!(s3.index, s1.index);
        assert_eq!(s3.generation, s1.generation + 1);

        // Old generational handle s1 must be rejected
        assert!(reg.release(s1, None).is_err());
    }
}
