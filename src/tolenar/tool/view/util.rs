use ndarray::{Array, ArrayBase, ArrayRef, ArrayView, Dim, Dimension, RawData};

pub trait ViewValue {
    type Value;
}

pub trait NDArrayToView {
    type Out<'a>
    where
        Self: 'a;
    fn to_view(&self) -> Self::Out<'_>;
}

impl<D, F> NDArrayToView for Array<F, Dim<D>>
where
    Dim<D>: Dimension,
{
    type Out<'a>
        = ArrayView<'a, F, Dim<D>>
    where
        Self: 'a;

    fn to_view(&self) -> Self::Out<'_> {
        ArrayRef::view(self)
    }
}
