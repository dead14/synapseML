use std::collections::HashSet;
use std::fmt;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use synapse_contracts::{
    ContractError, ContractResult, DType, DeviceKind, Layout, Shape, StorageId, TensorSpec,
};

static NEXT_STORAGE_INDEX: AtomicUsize = AtomicUsize::new(1);

#[derive(Clone)]
enum StorageData {
    F32(Vec<f32>),
    F64(Vec<f64>),
    I64(Vec<i64>),
    Bool(Vec<bool>),
}

impl StorageData {
    fn dtype(&self) -> DType {
        match self {
            StorageData::F32(_) => DType::F32,
            StorageData::F64(_) => DType::F64,
            StorageData::I64(_) => DType::I64,
            StorageData::Bool(_) => DType::Bool,
        }
    }

    fn byte_capacity(&self) -> usize {
        match self {
            StorageData::F32(v) => v.capacity() * 4,
            StorageData::F64(v) => v.capacity() * 8,
            StorageData::I64(v) => v.capacity() * 8,
            StorageData::Bool(v) => v.capacity(),
        }
    }
}

/// Backing storage record with a unique generational [`StorageId`].
#[derive(Clone)]
pub struct HostStorage {
    id: StorageId,
    data: StorageData,
}

impl HostStorage {
    fn new(data: StorageData) -> Arc<Self> {
        let idx = NEXT_STORAGE_INDEX.fetch_add(1, Ordering::Relaxed);
        Arc::new(Self {
            id: StorageId::new(idx, 1),
            data,
        })
    }

    pub fn id(&self) -> StorageId {
        self.id
    }

    pub fn dtype(&self) -> DType {
        self.data.dtype()
    }

    pub fn byte_capacity(&self) -> usize {
        self.data.byte_capacity()
    }
}

/// Dynamic-shape N-D Tensor with checked arithmetic, zero-copy views/transposes,
/// and alias-safe mutation guards.
#[derive(Clone)]
pub struct Tensor {
    storage: Arc<HostStorage>,
    shape: Shape,
    strides: Vec<usize>,
    offset: usize,
    layout: Layout,
}

impl fmt::Debug for Tensor {
    /// Metadata-only Debug (PRD 6.4: never implicitly copies or dumps large payloads).
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Tensor")
            .field("storage_id", &self.storage.id())
            .field("shape", &self.shape.dims())
            .field("strides", &self.strides)
            .field("offset", &self.offset)
            .field("dtype", &self.dtype())
            .field("layout", &self.layout)
            .finish()
    }
}

impl Tensor {
    pub fn from_f32(dims: Vec<usize>, data: Vec<f32>) -> ContractResult<Self> {
        let shape = Shape::new(dims)?;
        let expected = shape.num_elements()?;
        if data.len() != expected {
            return Err(ContractError::InvalidShape {
                expected: format!("{expected} elements for {:?}", shape.dims()),
                actual: format!("{} elements", data.len()),
            });
        }
        let strides = shape.contiguous_strides();
        Ok(Self {
            storage: HostStorage::new(StorageData::F32(data)),
            shape,
            strides,
            offset: 0,
            layout: Layout::Contiguous,
        })
    }

    pub fn from_f64(dims: Vec<usize>, data: Vec<f64>) -> ContractResult<Self> {
        let shape = Shape::new(dims)?;
        let expected = shape.num_elements()?;
        if data.len() != expected {
            return Err(ContractError::InvalidShape {
                expected: format!("{expected} elements for {:?}", shape.dims()),
                actual: format!("{} elements", data.len()),
            });
        }
        let strides = shape.contiguous_strides();
        Ok(Self {
            storage: HostStorage::new(StorageData::F64(data)),
            shape,
            strides,
            offset: 0,
            layout: Layout::Contiguous,
        })
    }

    pub fn from_i64(dims: Vec<usize>, data: Vec<i64>) -> ContractResult<Self> {
        let shape = Shape::new(dims)?;
        let expected = shape.num_elements()?;
        if data.len() != expected {
            return Err(ContractError::InvalidShape {
                expected: format!("{expected} elements for {:?}", shape.dims()),
                actual: format!("{} elements", data.len()),
            });
        }
        let strides = shape.contiguous_strides();
        Ok(Self {
            storage: HostStorage::new(StorageData::I64(data)),
            shape,
            strides,
            offset: 0,
            layout: Layout::Contiguous,
        })
    }

    pub fn from_bool(dims: Vec<usize>, data: Vec<bool>) -> ContractResult<Self> {
        let shape = Shape::new(dims)?;
        let expected = shape.num_elements()?;
        if data.len() != expected {
            return Err(ContractError::InvalidShape {
                expected: format!("{expected} elements for {:?}", shape.dims()),
                actual: format!("{} elements", data.len()),
            });
        }
        let strides = shape.contiguous_strides();
        Ok(Self {
            storage: HostStorage::new(StorageData::Bool(data)),
            shape,
            strides,
            offset: 0,
            layout: Layout::Contiguous,
        })
    }

    pub fn zeros_f32(dims: Vec<usize>) -> ContractResult<Self> {
        let shape = Shape::new(dims)?;
        let n = shape.num_elements()?;
        Self::from_f32(shape.dims().to_vec(), vec![0.0; n])
    }

    pub fn zeros_f64(dims: Vec<usize>) -> ContractResult<Self> {
        let shape = Shape::new(dims)?;
        let n = shape.num_elements()?;
        Self::from_f64(shape.dims().to_vec(), vec![0.0; n])
    }

    #[inline]
    pub fn storage_id(&self) -> StorageId {
        self.storage.id()
    }

    #[inline]
    pub fn dtype(&self) -> DType {
        self.storage.dtype()
    }

    #[inline]
    pub fn shape(&self) -> &Shape {
        &self.shape
    }

    #[inline]
    pub fn dims(&self) -> &[usize] {
        self.shape.dims()
    }

    #[inline]
    pub fn strides(&self) -> &[usize] {
        &self.strides
    }

    #[inline]
    pub fn offset(&self) -> usize {
        self.offset
    }

    #[inline]
    pub fn layout(&self) -> Layout {
        self.layout
    }

    pub fn spec(&self) -> TensorSpec {
        TensorSpec {
            shape: self.shape.clone(),
            dtype: self.dtype(),
            layout: self.layout,
            device: DeviceKind::Cpu,
        }
    }

    pub fn is_contiguous(&self) -> bool {
        self.strides == self.shape.contiguous_strides()
    }

    pub fn logical_bytes(&self) -> ContractResult<usize> {
        self.shape.byte_len(self.dtype())
    }

    pub fn storage_capacity_bytes(&self) -> usize {
        self.storage.byte_capacity()
    }

    /// Number of live handles sharing the same underlying [`HostStorage`].
    pub fn alias_count(&self) -> usize {
        Arc::strong_count(&self.storage)
    }

    /// Zero-copy transpose of two axes sharing the exact same backing [`StorageId`].
    pub fn transpose(&self, axis0: usize, axis1: usize) -> ContractResult<Self> {
        let rank = self.shape.rank();
        if axis0 >= rank || axis1 >= rank {
            return Err(ContractError::InvalidShape {
                expected: format!("axes < rank ({rank})"),
                actual: format!("({axis0}, {axis1})"),
            });
        }
        let mut dims = self.shape.dims().to_vec();
        let mut strides = self.strides.clone();
        dims.swap(axis0, axis1);
        strides.swap(axis0, axis1);
        Ok(Self {
            storage: Arc::clone(&self.storage),
            shape: Shape::new(dims)?,
            strides,
            offset: self.offset,
            layout: Layout::Strided,
        })
    }

    /// Zero-copy view reshape for contiguous tensors.
    pub fn view(&self, new_dims: Vec<usize>) -> ContractResult<Self> {
        if !self.is_contiguous() {
            return Err(ContractError::InvalidShape {
                expected: "contiguous tensor for zero-copy view".into(),
                actual: format!("strided layout {:?}", self.strides),
            });
        }
        let new_shape = Shape::new(new_dims)?;
        if new_shape.num_elements()? != self.shape.num_elements()? {
            return Err(ContractError::InvalidShape {
                expected: format!("{} elements", self.shape.num_elements()?),
                actual: format!("{} elements", new_shape.num_elements()?),
            });
        }
        let strides = new_shape.contiguous_strides();
        Ok(Self {
            storage: Arc::clone(&self.storage),
            shape: new_shape,
            strides,
            offset: self.offset,
            layout: Layout::Contiguous,
        })
    }

    /// Zero-copy slice along axis 0 `[start..end)` sharing the same [`StorageId`].
    pub fn slice_axis0(&self, start: usize, end: usize) -> ContractResult<Self> {
        if self.shape.rank() == 0 || start > end || end > self.dims()[0] {
            return Err(ContractError::InvalidShape {
                expected: format!("valid slice range within {:?}", self.dims()),
                actual: format!("{start}..{end}"),
            });
        }
        let mut dims = self.dims().to_vec();
        dims[0] = end - start;
        let delta = start
            .checked_mul(self.strides[0])
            .ok_or_else(|| ContractError::SizeOverflow {
                context: "slice offset overflow".into(),
            })?;
        let new_offset = self
            .offset
            .checked_add(delta)
            .ok_or_else(|| ContractError::SizeOverflow {
                context: "slice offset add overflow".into(),
            })?;
        Ok(Self {
            storage: Arc::clone(&self.storage),
            shape: Shape::new(dims)?,
            strides: self.strides.clone(),
            offset: new_offset,
            layout: self.layout,
        })
    }

    /// Compute flat backing storage index for a multi-dimensional coordinate with bounds checks.
    fn flat_index(&self, indices: &[usize]) -> ContractResult<usize> {
        if indices.len() != self.shape.rank() {
            return Err(ContractError::InvalidShape {
                expected: format!("rank {}", self.shape.rank()),
                actual: format!("{} indices", indices.len()),
            });
        }
        let mut idx = self.offset;
        for (i, (&pos, (&dim, &stride))) in indices
            .iter()
            .zip(self.dims().iter().zip(self.strides.iter()))
            .enumerate()
        {
            if pos >= dim {
                return Err(ContractError::InvalidShape {
                    expected: format!("index[{i}] < {dim}"),
                    actual: pos.to_string(),
                });
            }
            idx = idx
                .checked_add(pos.checked_mul(stride).ok_or_else(|| {
                    ContractError::SizeOverflow {
                        context: "stride indexing overflow".into(),
                    }
                })?)
                .ok_or_else(|| ContractError::SizeOverflow {
                    context: "offset indexing overflow".into(),
                })?;
        }
        Ok(idx)
    }

    pub fn get_f32(&self, indices: &[usize]) -> ContractResult<f32> {
        let idx = self.flat_index(indices)?;
        match &self.storage.data {
            StorageData::F32(v) => Ok(v[idx]),
            other => Err(ContractError::UnsupportedDType {
                op: "get_f32".into(),
                dtype: other.dtype(),
            }),
        }
    }

    pub fn get_f64(&self, indices: &[usize]) -> ContractResult<f64> {
        let idx = self.flat_index(indices)?;
        match &self.storage.data {
            StorageData::F64(v) => Ok(v[idx]),
            other => Err(ContractError::UnsupportedDType {
                op: "get_f64".into(),
                dtype: other.dtype(),
            }),
        }
    }

    /// Borrow contiguous F32 slice without copying.
    pub fn as_slice_f32(&self) -> ContractResult<&[f32]> {
        if !self.is_contiguous() {
            return Err(ContractError::InvalidShape {
                expected: "contiguous tensor".into(),
                actual: "strided view".into(),
            });
        }
        let n = self.shape.num_elements()?;
        match &self.storage.data {
            StorageData::F32(v) => Ok(&v[self.offset..self.offset + n]),
            other => Err(ContractError::UnsupportedDType {
                op: "as_slice_f32".into(),
                dtype: other.dtype(),
            }),
        }
    }

    /// Borrow contiguous F64 slice without copying.
    pub fn as_slice_f64(&self) -> ContractResult<&[f64]> {
        if !self.is_contiguous() {
            return Err(ContractError::InvalidShape {
                expected: "contiguous tensor".into(),
                actual: "strided view".into(),
            });
        }
        let n = self.shape.num_elements()?;
        match &self.storage.data {
            StorageData::F64(v) => Ok(&v[self.offset..self.offset + n]),
            other => Err(ContractError::UnsupportedDType {
                op: "as_slice_f64".into(),
                dtype: other.dtype(),
            }),
        }
    }

    /// Alias-safe in-place F32 mutation guard (PRD Rule 3: rejects if aliases exist).
    pub fn try_as_mut_slice_f32(&mut self) -> ContractResult<&mut [f32]> {
        if !self.is_contiguous() || self.offset != 0 {
            return Err(ContractError::InvalidShape {
                expected: "unoffset contiguous tensor for in-place mutation".into(),
                actual: format!("offset={}, strides={:?}", self.offset, self.strides),
            });
        }
        let storage = Arc::get_mut(&mut self.storage).ok_or_else(|| {
            ContractError::ReplayStateMismatch {
                reason: "Cannot mutate tensor in-place while live view aliases exist".into(),
            }
        })?;
        match &mut storage.data {
            StorageData::F32(v) => Ok(v.as_mut_slice()),
            other => Err(ContractError::UnsupportedDType {
                op: "try_as_mut_slice_f32".into(),
                dtype: other.dtype(),
            }),
        }
    }

    /// Materialize a contiguous copy (preserving dtype).
    pub fn contiguous(&self) -> ContractResult<Self> {
        let n = self.shape.num_elements()?;
        let dims = self.dims();
        let rank = dims.len();
        let mut coord = vec![0usize; rank];

        match &self.storage.data {
            StorageData::F32(src) => {
                let mut out = Vec::with_capacity(n);
                for _ in 0..n {
                    let idx = self.flat_index(&coord)?;
                    out.push(src[idx]);
                    increment_coord(&mut coord, dims);
                }
                Self::from_f32(dims.to_vec(), out)
            }
            StorageData::F64(src) => {
                let mut out = Vec::with_capacity(n);
                for _ in 0..n {
                    let idx = self.flat_index(&coord)?;
                    out.push(src[idx]);
                    increment_coord(&mut coord, dims);
                }
                Self::from_f64(dims.to_vec(), out)
            }
            StorageData::I64(src) => {
                let mut out = Vec::with_capacity(n);
                for _ in 0..n {
                    let idx = self.flat_index(&coord)?;
                    out.push(src[idx]);
                    increment_coord(&mut coord, dims);
                }
                Self::from_i64(dims.to_vec(), out)
            }
            StorageData::Bool(_) => Err(ContractError::UnsupportedDType {
                op: "contiguous".into(),
                dtype: DType::Bool,
            }),
        }
    }

    /// Explicit conversion to FP32.
    pub fn to_f32(&self) -> ContractResult<Self> {
        let c = if self.is_contiguous() && self.offset == 0 {
            self.clone()
        } else {
            self.contiguous()?
        };
        match &c.storage.data {
            StorageData::F32(_) => Ok(c),
            StorageData::F64(v) => {
                Self::from_f32(c.dims().to_vec(), v.iter().map(|&x| x as f32).collect())
            }
            other => Err(ContractError::UnsupportedDType {
                op: "to_f32".into(),
                dtype: other.dtype(),
            }),
        }
    }

    /// Explicit conversion to FP64.
    pub fn to_f64(&self) -> ContractResult<Self> {
        let c = if self.is_contiguous() && self.offset == 0 {
            self.clone()
        } else {
            self.contiguous()?
        };
        match &c.storage.data {
            StorageData::F64(_) => Ok(c),
            StorageData::F32(v) => {
                Self::from_f64(c.dims().to_vec(), v.iter().map(|&x| x as f64).collect())
            }
            other => Err(ContractError::UnsupportedDType {
                op: "to_f64".into(),
                dtype: other.dtype(),
            }),
        }
    }

    /// Broadcasted elementwise addition supporting FP32 and FP64.
    pub fn add_broadcast(&self, rhs: &Self) -> ContractResult<Self> {
        if self.dtype() != rhs.dtype() {
            return Err(ContractError::UnsupportedDType {
                op: "add_broadcast (dtype mismatch)".into(),
                dtype: rhs.dtype(),
            });
        }
        let out_shape = self.shape.broadcast_with(&rhs.shape)?;
        let out_dims = out_shape.dims();
        let n = out_shape.num_elements()?;
        let mut coord = vec![0usize; out_dims.len()];

        match self.dtype() {
            DType::F32 => {
                let mut out = Vec::with_capacity(n);
                for _ in 0..n {
                    let a_idx = broadcast_coord(&coord, self.dims());
                    let b_idx = broadcast_coord(&coord, rhs.dims());
                    out.push(self.get_f32(&a_idx)? + rhs.get_f32(&b_idx)?);
                    increment_coord(&mut coord, out_dims);
                }
                Self::from_f32(out_dims.to_vec(), out)
            }
            DType::F64 => {
                let mut out = Vec::with_capacity(n);
                for _ in 0..n {
                    let a_idx = broadcast_coord(&coord, self.dims());
                    let b_idx = broadcast_coord(&coord, rhs.dims());
                    out.push(self.get_f64(&a_idx)? + rhs.get_f64(&b_idx)?);
                    increment_coord(&mut coord, out_dims);
                }
                Self::from_f64(out_dims.to_vec(), out)
            }
            dt => Err(ContractError::UnsupportedDType {
                op: "add_broadcast".into(),
                dtype: dt,
            }),
        }
    }

    /// 2D Matrix multiplication `[M, K] x [K, N] -> [M, N]` for FP32 and FP64.
    pub fn matmul(&self, rhs: &Self) -> ContractResult<Self> {
        if self.dtype() != rhs.dtype() {
            return Err(ContractError::UnsupportedDType {
                op: "matmul".into(),
                dtype: rhs.dtype(),
            });
        }
        if self.shape.rank() != 2 || rhs.shape.rank() != 2 || self.dims()[1] != rhs.dims()[0] {
            return Err(ContractError::InvalidShape {
                expected: format!("[M, {}] x [{}, N]", self.dims().get(1).copied().unwrap_or(0), self.dims().get(1).copied().unwrap_or(0)),
                actual: format!("{:?} x {:?}", self.dims(), rhs.dims()),
            });
        }
        let m = self.dims()[0];
        let k = self.dims()[1];
        let n = rhs.dims()[1];
        let a = self.contiguous()?;
        let b = rhs.contiguous()?;

        match self.dtype() {
            DType::F32 => {
                let sa = a.as_slice_f32()?;
                let sb = b.as_slice_f32()?;
                let mut out = vec![0.0_f32; m * n];
                for i in 0..m {
                    for p in 0..k {
                        let aip = sa[i * k + p];
                        let b_row = &sb[p * n..(p + 1) * n];
                        let c_row = &mut out[i * n..(i + 1) * n];
                        for j in 0..n {
                            c_row[j] += aip * b_row[j];
                        }
                    }
                }
                Self::from_f32(vec![m, n], out)
            }
            DType::F64 => {
                let sa = a.as_slice_f64()?;
                let sb = b.as_slice_f64()?;
                let mut out = vec![0.0_f64; m * n];
                for i in 0..m {
                    for p in 0..k {
                        let aip = sa[i * k + p];
                        let b_row = &sb[p * n..(p + 1) * n];
                        let c_row = &mut out[i * n..(i + 1) * n];
                        for j in 0..n {
                            c_row[j] += aip * b_row[j];
                        }
                    }
                }
                Self::from_f64(vec![m, n], out)
            }
            dt => Err(ContractError::UnsupportedDType {
                op: "matmul".into(),
                dtype: dt,
            }),
        }
    }
}

/// Deduplicated unique storage accounting across a collection of live tensors (PRD Rule 2).
/// Views sharing the same [`StorageId`] are counted exactly once.
pub fn unique_storage_bytes(tensors: &[&Tensor]) -> usize {
    let mut seen = HashSet::new();
    let mut total = 0usize;
    for t in tensors {
        if seen.insert(t.storage_id()) {
            total += t.storage_capacity_bytes();
        }
    }
    total
}

fn increment_coord(coord: &mut [usize], dims: &[usize]) {
    for d in (0..dims.len()).rev() {
        coord[d] += 1;
        if coord[d] < dims[d] {
            return;
        }
        coord[d] = 0;
    }
}

fn broadcast_coord(out_coord: &[usize], in_dims: &[usize]) -> Vec<usize> {
    let shift = out_coord.len() - in_dims.len();
    in_dims
        .iter()
        .enumerate()
        .map(|(i, &dim)| if dim == 1 { 0 } else { out_coord[i + shift] })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn views_deduplicate_storage_and_guard_mutation() {
        let mut t = Tensor::from_f32(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let t_t = t.transpose(0, 1).unwrap();
        assert_eq!(t.storage_id(), t_t.storage_id());
        assert_eq!(
            unique_storage_bytes(&[&t, &t_t]),
            t.storage_capacity_bytes()
        );
        // Mutation must be rejected while view alias is alive
        assert!(t.try_as_mut_slice_f32().is_err());
        drop(t_t);
        // Now mutation is safe
        assert!(t.try_as_mut_slice_f32().is_ok());
    }

    #[test]
    fn checked_overflow_rejected() {
        let err = Shape::new(vec![usize::MAX, 2]).unwrap_err();
        assert!(matches!(err, ContractError::SizeOverflow { .. }));
    }

    #[test]
    fn broadcast_add_and_matmul() {
        let a = Tensor::from_f32(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let b = Tensor::from_f32(vec![1, 3], vec![10.0, 20.0, 30.0]).unwrap();
        let c = a.add_broadcast(&b).unwrap();
        assert_eq!(c.as_slice_f32().unwrap(), &[11.0, 22.0, 33.0, 14.0, 25.0, 36.0]);

        let m = a.matmul(&a.transpose(0, 1).unwrap()).unwrap();
        assert_eq!(m.dims(), &[2, 2]);
        assert_eq!(m.as_slice_f32().unwrap(), &[14.0, 32.0, 32.0, 77.0]);
    }
}
