use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use synapse_contracts::{
    ContractError, ContractResult, DType, MemoryBudget, MemoryDomain, MemoryReport, RunManifest,
};

/// Reproducible execution session holding budget, precision policy, and seed (PRD Section 6.6).
#[derive(Debug, Clone)]
pub struct Session {
    pub backend_name: String,
    pub budget: MemoryBudget,
    pub dtype: DType,
    pub seed: u64,
}

#[derive(Debug, Clone)]
pub struct SessionBuilder {
    backend_name: String,
    budget: MemoryBudget,
    dtype: DType,
    seed: u64,
}

impl Default for SessionBuilder {
    fn default() -> Self {
        Self {
            backend_name: "synapse-cpu-reference".into(),
            budget: MemoryBudget::host_mib(1024),
            dtype: DType::F32,
            seed: 42,
        }
    }
}

impl SessionBuilder {
    pub fn backend_name(mut self, name: impl Into<String>) -> Self {
        self.backend_name = name.into();
        self
    }

    pub fn memory(mut self, budget: MemoryBudget) -> Self {
        self.budget = budget;
        self
    }

    pub fn dtype(mut self, dtype: DType) -> Self {
        self.dtype = dtype;
        self
    }

    pub fn seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    pub fn build(self) -> ContractResult<Session> {
        if self.budget.host_bytes == 0 {
            return Err(ContractError::BudgetInfeasible {
                domain: MemoryDomain::HostRam,
                requested_bytes: 1,
                budget_bytes: 0,
                mandatory_live_bytes: 0,
                min_workspace_bytes: 0,
                reason: "Host budget must be > 0 bytes".into(),
            });
        }
        Ok(Session {
            backend_name: self.backend_name,
            budget: self.budget,
            dtype: self.dtype,
            seed: self.seed,
        })
    }
}

impl Session {
    pub fn builder() -> SessionBuilder {
        SessionBuilder::default()
    }

    /// Construct a standardized reproducibility [`RunManifest`] (PRD Section 7.9).
    pub fn create_manifest(
        &self,
        experiment_name: impl Into<String>,
        graph_hash: u64,
        memory_report: MemoryReport,
        metrics: BTreeMap<String, f64>,
        notes: Vec<String>,
    ) -> RunManifest {
        RunManifest {
            schema_version: 1,
            framework_version: env!("CARGO_PKG_VERSION").into(),
            experiment_name: experiment_name.into(),
            backend: self.backend_name.clone(),
            dtype: self.dtype,
            seed: self.seed,
            graph_hash,
            host_budget_bytes: self.budget.host_bytes,
            workspace_budget_bytes: self.budget.workspace_bytes,
            memory_report,
            metrics,
            notes,
        }
    }

    /// Atomically persist a JSON reproducibility manifest via temp-file + rename (PRD Section 8.4).
    pub fn write_manifest<P: AsRef<Path>>(manifest: &RunManifest, path: P) -> ContractResult<()> {
        let json = serde_json::to_string_pretty(manifest)
            .map_err(|e| ContractError::Io(e.to_string()))?;
        let dest = path.as_ref();
        let tmp = dest.with_extension("tmp");
        fs::write(&tmp, &json).map_err(|e| ContractError::Io(e.to_string()))?;
        fs::rename(&tmp, dest).or_else(|_| {
            let _ = fs::remove_file(dest);
            fs::rename(&tmp, dest)
        }).map_err(|e| ContractError::Io(e.to_string()))?;
        Ok(())
    }
}
