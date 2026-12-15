use ndarray::{Array, ArrayBase, Dim, Dimension, RawData};

use crate::{Backward, Forward};

pub trait NDArrayMark {
    type F;
    type D;
}

impl<Repr, D, F> NDArrayMark for ArrayBase<Repr, D, F>
where
    Repr: RawData<Elem = F>,
{
    type D = D;
    type F = F;
}

pub trait NDArrayGetShape {
    type D;
    fn get_shape(&self) -> Self::D;
}

impl<F, const N: usize> NDArrayGetShape for Array<F, Dim<[usize; N]>>
where
    Dim<[usize; N]>: Dimension,
{
    type D = [usize; N];
    fn get_shape(&self) -> Self::D {
        self.shape().try_into().unwrap()
    }
}

impl<Repr, F, D> Forward for ArrayBase<Repr, Dim<D>, F>
where
    Repr: RawData<Elem = F>,
{
    type Out = Self;

    fn predict(&mut self) -> &Self::Out {
        self
    }
}

impl<Repr, D, F, PrvG> Backward<PrvG> for ArrayBase<Repr, Dim<D>, F>
where
    Repr: RawData<Elem = F>,
{
    fn backward_rec(&mut self, _: Option<&PrvG>) {}

    fn backward(&mut self) {}
}
