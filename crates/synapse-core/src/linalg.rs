use serde::{Deserialize, Serialize};
use std::ops::{Add, Index, IndexMut, Mul, Sub};

use crate::error::{Result, SynapseError};

/// Dense 1D vector of `f64` elements.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Vector {
    data: Vec<f64>,
}

impl Vector {
    pub fn new(data: Vec<f64>) -> Self {
        Self { data }
    }

    pub fn zeros(len: usize) -> Self {
        Self {
            data: vec![0.0; len],
        }
    }

    pub fn ones(len: usize) -> Self {
        Self {
            data: vec![1.0; len],
        }
    }

    pub fn linspace(start: f64, end: f64, n: usize) -> Result<Self> {
        if n == 0 {
            return Err(SynapseError::InvalidConfig(
                "linspace requires at least 1 point".into(),
            ));
        }
        if n == 1 {
            return Ok(Self::new(vec![start]));
        }
        let step = (end - start) / (n - 1) as f64;
        let data = (0..n).map(|i| start + i as f64 * step).collect();
        Ok(Self { data })
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.data.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    #[inline]
    pub fn as_slice(&self) -> &[f64] {
        &self.data
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [f64] {
        &mut self.data
    }

    pub fn into_vec(self) -> Vec<f64> {
        self.data
    }

    pub fn dot(&self, rhs: &Self) -> Result<f64> {
        if self.len() != rhs.len() {
            return Err(SynapseError::DimensionMismatch {
                expected: self.len().to_string(),
                actual: rhs.len().to_string(),
            });
        }
        Ok(self.data.iter().zip(&rhs.data).map(|(a, b)| a * b).sum())
    }

    pub fn l2_norm(&self) -> f64 {
        self.data.iter().map(|x| x * x).sum::<f64>().sqrt()
    }

    pub fn l_inf_norm(&self) -> f64 {
        self.data
            .iter()
            .map(|x| x.abs())
            .fold(0.0_f64, f64::max)
    }

    pub fn mean(&self) -> f64 {
        if self.data.is_empty() {
            0.0
        } else {
            self.data.iter().sum::<f64>() / self.data.len() as f64
        }
    }

    pub fn scale(&self, factor: f64) -> Self {
        Self {
            data: self.data.iter().map(|x| x * factor).collect(),
        }
    }

    /// Compute `self += alpha * rhs` in place.
    pub fn axpy(&mut self, alpha: f64, rhs: &Self) -> Result<()> {
        if self.len() != rhs.len() {
            return Err(SynapseError::DimensionMismatch {
                expected: self.len().to_string(),
                actual: rhs.len().to_string(),
            });
        }
        for (a, b) in self.data.iter_mut().zip(&rhs.data) {
            *a += alpha * b;
        }
        Ok(())
    }

    pub fn map<F: Fn(f64) -> f64>(&self, f: F) -> Self {
        Self {
            data: self.data.iter().copied().map(f).collect(),
        }
    }
}

impl From<Vec<f64>> for Vector {
    fn from(data: Vec<f64>) -> Self {
        Self { data }
    }
}

impl From<&[f64]> for Vector {
    fn from(slice: &[f64]) -> Self {
        Self {
            data: slice.to_vec(),
        }
    }
}

impl Index<usize> for Vector {
    type Output = f64;
    #[inline]
    fn index(&self, idx: usize) -> &f64 {
        &self.data[idx]
    }
}

impl IndexMut<usize> for Vector {
    #[inline]
    fn index_mut(&mut self, idx: usize) -> &mut f64 {
        &mut self.data[idx]
    }
}

impl Add for &Vector {
    type Output = Vector;
    fn add(self, rhs: &Vector) -> Vector {
        assert_eq!(self.len(), rhs.len(), "Vector addition dimension mismatch");
        Vector::new(
            self.data
                .iter()
                .zip(&rhs.data)
                .map(|(a, b)| a + b)
                .collect(),
        )
    }
}

impl Sub for &Vector {
    type Output = Vector;
    fn sub(self, rhs: &Vector) -> Vector {
        assert_eq!(self.len(), rhs.len(), "Vector subtraction dimension mismatch");
        Vector::new(
            self.data
                .iter()
                .zip(&rhs.data)
                .map(|(a, b)| a - b)
                .collect(),
        )
    }
}

impl Mul<f64> for &Vector {
    type Output = Vector;
    fn mul(self, rhs: f64) -> Vector {
        self.scale(rhs)
    }
}

/// Dense row-major 2D matrix of `f64` elements.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Matrix {
    rows: usize,
    cols: usize,
    data: Vec<f64>,
}

impl Matrix {
    pub fn new(rows: usize, cols: usize, data: Vec<f64>) -> Result<Self> {
        if rows * cols != data.len() {
            return Err(SynapseError::DimensionMismatch {
                expected: format!("{}x{} ({})", rows, cols, rows * cols),
                actual: data.len().to_string(),
            });
        }
        Ok(Self { rows, cols, data })
    }

    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            data: vec![0.0; rows * cols],
        }
    }

    pub fn identity(n: usize) -> Self {
        let mut m = Self::zeros(n, n);
        for i in 0..n {
            m[(i, i)] = 1.0;
        }
        m
    }

    #[inline]
    pub fn rows(&self) -> usize {
        self.rows
    }

    #[inline]
    pub fn cols(&self) -> usize {
        self.cols
    }

    #[inline]
    pub fn as_slice(&self) -> &[f64] {
        &self.data
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [f64] {
        &mut self.data
    }

    pub fn row(&self, r: usize) -> &[f64] {
        let start = r * self.cols;
        &self.data[start..start + self.cols]
    }

    pub fn transpose(&self) -> Self {
        let mut out = Self::zeros(self.cols, self.rows);
        for r in 0..self.rows {
            for c in 0..self.cols {
                out[(c, r)] = self[(r, c)];
            }
        }
        out
    }

    pub fn matvec(&self, v: &Vector) -> Result<Vector> {
        if self.cols != v.len() {
            return Err(SynapseError::DimensionMismatch {
                expected: format!("vector len {}", self.cols),
                actual: format!("vector len {}", v.len()),
            });
        }
        let mut out = vec![0.0; self.rows];
        for r in 0..self.rows {
            let row = self.row(r);
            let mut sum = 0.0;
            for c in 0..self.cols {
                sum += row[c] * v[c];
            }
            out[r] = sum;
        }
        Ok(Vector::new(out))
    }

    pub fn matmul(&self, rhs: &Self) -> Result<Self> {
        if self.cols != rhs.rows {
            return Err(SynapseError::DimensionMismatch {
                expected: format!("rhs rows {}", self.cols),
                actual: format!("rhs rows {}", rhs.rows),
            });
        }
        let mut out = Self::zeros(self.rows, rhs.cols);
        for i in 0..self.rows {
            for k in 0..self.cols {
                let a = self[(i, k)];
                let rhs_row = rhs.row(k);
                let out_start = i * rhs.cols;
                for j in 0..rhs.cols {
                    out.data[out_start + j] += a * rhs_row[j];
                }
            }
        }
        Ok(out)
    }

    /// Solve linear system `A x = b` via Gaussian elimination with partial pivoting.
    pub fn solve(&self, b: &Vector) -> Result<Vector> {
        if self.rows != self.cols {
            return Err(SynapseError::DimensionMismatch {
                expected: "square matrix".into(),
                actual: format!("{}x{}", self.rows, self.cols),
            });
        }
        if self.rows != b.len() {
            return Err(SynapseError::DimensionMismatch {
                expected: self.rows.to_string(),
                actual: b.len().to_string(),
            });
        }
        let n = self.rows;
        let mut a = self.clone();
        let mut rhs = b.as_slice().to_vec();

        for col in 0..n {
            // Partial pivoting
            let mut pivot_row = col;
            let mut max_val = a[(col, col)].abs();
            for row in (col + 1)..n {
                let val = a[(row, col)].abs();
                if val > max_val {
                    max_val = val;
                    pivot_row = row;
                }
            }
            if max_val < 1e-14 {
                return Err(SynapseError::NumericalError(
                    "Matrix is singular or nearly singular".into(),
                ));
            }
            if pivot_row != col {
                for j in col..n {
                    let tmp = a[(col, j)];
                    a[(col, j)] = a[(pivot_row, j)];
                    a[(pivot_row, j)] = tmp;
                }
                rhs.swap(col, pivot_row);
            }

            let pivot = a[(col, col)];
            for row in (col + 1)..n {
                let factor = a[(row, col)] / pivot;
                a[(row, col)] = 0.0;
                for j in (col + 1)..n {
                    a[(row, j)] -= factor * a[(col, j)];
                }
                rhs[row] -= factor * rhs[col];
            }
        }

        // Back substitution
        let mut x = vec![0.0; n];
        for i in (0..n).rev() {
            let mut sum = rhs[i];
            for j in (i + 1)..n {
                sum -= a[(i, j)] * x[j];
            }
            x[i] = sum / a[(i, i)];
        }
        Ok(Vector::new(x))
    }

    pub fn trace(&self) -> Result<f64> {
        if self.rows != self.cols {
            return Err(SynapseError::DimensionMismatch {
                expected: "square matrix".into(),
                actual: format!("{}x{}", self.rows, self.cols),
            });
        }
        Ok((0..self.rows).map(|i| self[(i, i)]).sum())
    }
}

impl Index<(usize, usize)> for Matrix {
    type Output = f64;
    #[inline]
    fn index(&self, (r, c): (usize, usize)) -> &f64 {
        &self.data[r * self.cols + c]
    }
}

impl IndexMut<(usize, usize)> for Matrix {
    #[inline]
    fn index_mut(&mut self, (r, c): (usize, usize)) -> &mut f64 {
        &mut self.data[r * self.cols + c]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vector_ops() {
        let a = Vector::new(vec![1.0, 2.0, 3.0]);
        let b = Vector::new(vec![4.0, 5.0, 6.0]);
        assert!((a.dot(&b).unwrap() - 32.0).abs() < 1e-12);
        let c = &a + &b;
        assert_eq!(c.as_slice(), &[5.0, 7.0, 9.0]);
    }

    #[test]
    fn matrix_matmul_and_solve() {
        let a = Matrix::new(2, 2, vec![3.0, 2.0, 1.0, 2.0]).unwrap();
        let b = Vector::new(vec![5.0, 5.0]);
        let x = a.solve(&b).unwrap();
        // 3*0 + 2*2.5 = 5, 1*0 + 2*2.5 = 5
        assert!((x[0] - 0.0).abs() < 1e-12);
        assert!((x[1] - 2.5).abs() < 1e-12);

        let id = Matrix::identity(2);
        let prod = a.matmul(&id).unwrap();
        assert_eq!(prod, a);
    }
}
