use std::{array::TryFromSliceError, f32, f64};

use ndarray::{ArrayBase, ArrayRef, Dim, Dimension, RawData};

use crate::TolenarErr;

pub trait NDArrayGetShape {
    fn get_shape(&self) -> &[usize];
}

impl<Repr, D, F> NDArrayGetShape for ArrayBase<Repr, Dim<D>, F>
where
    Repr: RawData<Elem = F>,
    Dim<D>: Dimension,
{
    fn get_shape(&self) -> &[usize] {
        self.shape()
    }
}

impl<D, F> NDArrayGetShape for ArrayRef<F, Dim<D>>
where
    Dim<D>: Dimension,
{
    fn get_shape(&self) -> &[usize] {
        self.shape()
    }
}

pub trait TryShapeIntoDimType<D> {
    fn try_shape_into_dim(self) -> Result<D, TolenarErr>;
}

impl<const N: usize> TryShapeIntoDimType<[usize; N]> for &[usize] {
    fn try_shape_into_dim(self) -> Result<[usize; N], TolenarErr> {
        let try_into: Result<[usize; N], TryFromSliceError> = self.try_into();
        try_into.map_err(|err| {
            TolenarErr::StdTryFromSliceErr(
                format!(
                    "TryShapeIntoDimType::try_shape_into_dim. can't make slice {:?} into array [usize; {}]",
                    self, N
                ),
                err,
            )
        })
    }
}

pub trait FloatPI {
    fn pi() -> Self;
}

impl FloatPI for f32 {
    fn pi() -> Self {
        f32::consts::PI
    }
}

impl FloatPI for f64 {
    fn pi() -> Self {
        f64::consts::PI
    }
}
