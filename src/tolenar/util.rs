use ndarray::{ArrayBase, ArrayRef, Dim, Dimension, RawData};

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
