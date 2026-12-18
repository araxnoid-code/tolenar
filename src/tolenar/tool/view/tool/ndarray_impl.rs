use ndarray::{Array, ArrayRef, ArrayView, ArrayViewMut, Dim, Dimension, IntoDimension};

use crate::{NDArrayPermute, NDArrayPermuteMut, NDArrayPermutedOutput};

/// IMPL NDArrayPermutedOutput
impl<F, D, E> NDArrayPermutedOutput<E> for Array<F, Dim<D>>
where
    E: IntoDimension<Dim = Dim<D>>,
{
    type Out<'a>
        = Self
    where
        Self: 'a;
}

impl<F, D, E> NDArrayPermutedOutput<E> for ArrayView<'_, F, Dim<D>>
where
    E: IntoDimension<Dim = Dim<D>>,
{
    type Out<'a>
        = Self
    where
        Self: 'a;
}

impl<F, D, E> NDArrayPermutedOutput<E> for ArrayViewMut<'_, F, Dim<D>>
where
    E: IntoDimension<Dim = Dim<D>>,
{
    type Out<'a>
        = Self
    where
        Self: 'a;
}

/// IMPL NDArrayPermute
impl<F, D> NDArrayPermute for ArrayView<'_, F, Dim<D>>
where
    Dim<D>: Dimension,
{
    type D = D;
    type Out<'a>
        = ArrayView<'a, F, Dim<D>>
    where
        Self: 'a;

    fn permute<E>(&self, axes: E) -> Self::Out<'_>
    where
        E: IntoDimension<Dim = Dim<Self::D>>,
    {
        ArrayRef::view(self).permuted_axes(axes)
    }
}

impl<F, D> NDArrayPermute for ArrayViewMut<'_, F, Dim<D>>
where
    Dim<D>: Dimension,
{
    type D = D;
    type Out<'a>
        = ArrayView<'a, F, Dim<D>>
    where
        Self: 'a;

    fn permute<E>(&self, axes: E) -> Self::Out<'_>
    where
        E: IntoDimension<Dim = Dim<Self::D>>,
    {
        ArrayRef::view(self).permuted_axes(axes)
    }
}

/// IMPL NDArrayPermuteMut
impl<F, D> NDArrayPermuteMut for ArrayViewMut<'_, F, Dim<D>>
where
    Dim<D>: Dimension,
{
    type D = D;
    type Out<'a>
        = ArrayViewMut<'a, F, Dim<D>>
    where
        Self: 'a;

    fn permute<E>(&mut self, axes: E) -> Self::Out<'_>
    where
        E: IntoDimension<Dim = Dim<Self::D>>,
    {
        ArrayRef::view_mut(self).permuted_axes(axes)
    }
}
