use ndarray::{Array, ArrayBase, ArrayRef, ArrayView, Dim, Dimension, RawData};

use crate::{Permute, ViewArrayWrapper};

pub trait ViewValue {
    type Value;
}

pub trait TakeArr {
    type Take;
    fn take(&mut self) -> Self::Take
    where
        Self: Sized;
}

impl<A, V> TakeArr for ViewArrayWrapper<A, V> {
    type Take = A;
    fn take(&mut self) -> Self::Take
    where
        Self: Sized,
    {
        self.array.take().unwrap()
    }
}

impl<E, V, C> TakeArr for Permute<E, V, C>
where
    C: TakeArr,
{
    type Take = C::Take;

    fn take(&mut self) -> Self::Take
    where
        Self: Sized,
    {
        self.comp.take()
    }
}
