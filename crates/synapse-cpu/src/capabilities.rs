use synapse_contracts::{
    CapabilityEntry, CapabilityManifest, DType, DeviceKind, KernelId, KernelProvider, KernelSpec,
    Layout, TrustedKernelRegistry,
};

/// Verified CPU backend exposing reference & tiled kernels and its versioned capability manifest.
#[derive(Debug, Clone)]
pub struct CpuBackend {
    registry: TrustedKernelRegistry,
    manifest: CapabilityManifest,
}

impl Default for CpuBackend {
    fn default() -> Self {
        Self::reference()
    }
}

impl CpuBackend {
    pub fn reference() -> Self {
        let mut registry = TrustedKernelRegistry::new();

        registry.register(KernelSpec {
            id: KernelId::new("cpu.conv2d.direct_ref"),
            op_name: "Conv2D".into(),
            workspace_bytes: 0,
            estimated_cost: 20,
            supported_dtypes: vec![DType::F32, DType::F64],
            max_derivative_order: 1,
            deterministic: true,
            binary_hash: "synapse-cpu-0.1.0-direct".into(),
        });
        registry.register(KernelSpec {
            id: KernelId::new("cpu.conv2d.tiled_4"),
            op_name: "Conv2D".into(),
            workspace_bytes: 702_000,
            estimated_cost: 12,
            supported_dtypes: vec![DType::F32],
            max_derivative_order: 1,
            deterministic: true,
            binary_hash: "synapse-cpu-0.1.0-tiled4".into(),
        });
        registry.register(KernelSpec {
            id: KernelId::new("cpu.conv2d.full_im2col"),
            op_name: "Conv2D".into(),
            workspace_bytes: 28_035_000,
            estimated_cost: 15,
            supported_dtypes: vec![DType::F32],
            max_derivative_order: 1,
            deterministic: true,
            binary_hash: "synapse-cpu-0.1.0-im2col".into(),
        });
        registry.register(KernelSpec {
            id: KernelId::new("cpu.mlp.tanh_diffjet2"),
            op_name: "MLP_Tanh_PINN".into(),
            workspace_bytes: 0,
            estimated_cost: 5,
            supported_dtypes: vec![DType::F64],
            max_derivative_order: 3,
            deterministic: true,
            binary_hash: "synapse-cpu-0.1.0-diffjet2".into(),
        });

        let entries = vec![
            CapabilityEntry {
                op: "Conv2D (reference & tiled im2col)".into(),
                dtypes: vec![DType::F32, DType::F64],
                layouts: vec![Layout::Nhwc],
                device: DeviceKind::Cpu,
                max_derivative_order: 1,
                deterministic: true,
                status: "verified".into(),
            },
            CapabilityEntry {
                op: "MaxPool2D / ReLU / Linear / FusedCrossEntropy".into(),
                dtypes: vec![DType::F32],
                layouts: vec![Layout::Nhwc, Layout::Contiguous],
                device: DeviceKind::Cpu,
                max_derivative_order: 1,
                deterministic: true,
                status: "verified".into(),
            },
            CapabilityEntry {
                op: "MatMul / Broadcast Arithmetic / Views".into(),
                dtypes: vec![DType::F32, DType::F64],
                layouts: vec![Layout::Contiguous, Layout::Strided],
                device: DeviceKind::Cpu,
                max_derivative_order: 1,
                deterministic: true,
                status: "verified".into(),
            },
            CapabilityEntry {
                op: "MLP (Tanh/Sin/Sigmoid/SiLU/Softplus) + DiffJet2".into(),
                dtypes: vec![DType::F64],
                layouts: vec![Layout::Contiguous],
                device: DeviceKind::Cpu,
                max_derivative_order: 3,
                deterministic: true,
                status: "verified".into(),
            },
            CapabilityEntry {
                op: "CUDA Pascal (sm_61) Adapter".into(),
                dtypes: vec![DType::F32],
                layouts: vec![Layout::Nhwc, Layout::Nchw],
                device: DeviceKind::Cuda {
                    compute_cap_major: 6,
                    compute_cap_minor: 1,
                },
                max_derivative_order: 0,
                deterministic: false,
                status: "unsupported (requires verified CUDA 12.x sm_61 hardware gate)".into(),
            },
        ];

        let manifest = CapabilityManifest {
            schema_version: 1,
            backend_name: "synapse-cpu-reference".into(),
            device: DeviceKind::Cpu,
            entries,
        };

        Self { registry, manifest }
    }
}

impl KernelProvider for CpuBackend {
    fn registry(&self) -> &TrustedKernelRegistry {
        &self.registry
    }

    fn capability_manifest(&self) -> CapabilityManifest {
        self.manifest.clone()
    }
}
