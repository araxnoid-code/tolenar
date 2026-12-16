use ndarray::{
    ArcArray, Array, ArrayBase, ArrayRef, ArrayView, ArrayViewMut, Dim, Dimension, IntoDimension,
    RawData, ShapeBuilder,
};
use num_traits::Zero;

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

impl<F, const N: usize> NDArrayGetShape for ArcArray<F, Dim<[usize; N]>>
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
    fn backward_rec(&mut self, _: Option<PrvG>) {}

    fn backward(&mut self) {}
}

pub trait NDArrayToArc {
    type Out;
    fn to_arc(&self) -> Self::Out;
}

impl<D, F> NDArrayToArc for Array<F, Dim<D>>
where
    F: Clone,
    Dim<D>: Dimension,
{
    type Out = ArcArray<F, Dim<D>>;

    fn to_arc(&self) -> Self::Out {
        Array::to_shared(self)
    }
}

pub trait NDArrayInit {
    type D;
    type Out;
    fn new_zeros<Sh>(sh: Sh) -> Self::Out
    where
        Sh: ShapeBuilder<Dim = Dim<Self::D>>;
}

impl<F, D> NDArrayInit for Array<F, Dim<D>>
where
    F: Clone + Zero,
    Dim<D>: Dimension,
{
    type D = D;
    type Out = Self;
    fn new_zeros<Sh>(sh: Sh) -> Self::Out
    where
        Sh: ShapeBuilder<Dim = Dim<Self::D>>,
    {
        Array::zeros(sh)
    }
}

pub trait NDArrayPemute {
    type D;
    type Out<'a>
    where
        Self: 'a;

    fn permute<A>(&self, axes: A) -> Self::Out<'_>
    where
        A: IntoDimension<Dim = Dim<Self::D>>;
}

impl<F, D> NDArrayPemute for Array<F, Dim<D>>
where
    Dim<D>: Dimension,
{
    type D = D;
    type Out<'a>
        = ArrayView<'a, F, Dim<D>>
    where
        Self: 'a;
    fn permute<A>(&self, axes: A) -> Self::Out<'_>
    where
        A: IntoDimension<Dim = Dim<Self::D>>,
    {
        ArrayRef::view(self).permuted_axes(axes)
    }
}

impl<F, D> NDArrayPemute for ArrayView<'_, F, Dim<D>>
where
    Dim<D>: Dimension,
{
    type D = D;
    type Out<'a>
        = ArrayView<'a, F, Dim<D>>
    where
        Self: 'a;
    fn permute<A>(&self, axes: A) -> Self::Out<'_>
    where
        A: IntoDimension<Dim = Dim<Self::D>>,
    {
        ArrayRef::view(self).permuted_axes(axes)
    }
}

impl<F, D> NDArrayPemute for ArrayViewMut<'_, F, Dim<D>>
where
    Dim<D>: Dimension,
{
    type D = D;
    type Out<'a>
        = ArrayView<'a, F, Dim<D>>
    where
        Self: 'a;
    fn permute<A>(&self, axes: A) -> Self::Out<'_>
    where
        A: IntoDimension<Dim = Dim<Self::D>>,
    {
        ArrayRef::view(self).permuted_axes(axes)
    }
}

impl<F, D> NDArrayPemute for ArcArray<F, Dim<D>>
where
    Dim<D>: Dimension,
{
    type D = D;
    type Out<'a>
        = ArrayView<'a, F, Dim<D>>
    where
        Self: 'a;
    fn permute<A>(&self, axes: A) -> Self::Out<'_>
    where
        A: IntoDimension<Dim = Dim<Self::D>>,
    {
        ArrayRef::view(self).permuted_axes(axes)
    }
}

pub trait NDArrayPemuteMut<'a> {
    type F;
    type D;
    type GradMutOut;
    fn permute_mut<A>(self, axes: A) -> Self::GradMutOut
    where
        A: IntoDimension<Dim = Dim<Self::D>>;
}

impl<'a, F, D> NDArrayPemuteMut<'a> for ArrayViewMut<'a, F, Dim<D>>
where
    Dim<D>: Dimension,
{
    type F = F;
    type D = D;
    type GradMutOut = ArrayViewMut<'a, Self::F, Dim<Self::D>>;
    fn permute_mut<A>(self, axes: A) -> Self::GradMutOut
    where
        A: IntoDimension<Dim = Dim<D>>,
    {
        self.permuted_axes(axes)
    }
}
