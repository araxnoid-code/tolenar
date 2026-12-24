use ndarray::{
    Array, ArrayBase, ArrayRef, ArrayView, ArrayViewMut, Dim, Dimension, IntoDimension, RawData,
};

trait NDArrayMark {
    type D;
    type F;
}

impl<Repr, F, D> NDArrayMark for ArrayBase<Repr, Dim<D>, F>
where
    Repr: RawData<Elem = F>,
{
    type D = D;
    type F = F;
}

//

//
// pub trait NDArrayToView {
//     type F;
//     type D;
//     type ViewType<'a>
//     where
//         Self: 'a;
//     fn to_view(&self) -> Self::ViewType<'_>;
//
//     type ViewMutType<'a>
//     where
//         Self: 'a;
//     fn to_view_mut(&mut self) -> Self::ViewMutType<'_>;
// }
//
// impl<D, F> NDArrayToView for Array<F, Dim<D>>
// where
//     Dim<D>: Dimension,
// {
//     type D = D;
//     type F = F;
//
//     type ViewType<'a>
//         = ArrayView<'a, Self::F, Dim<Self::D>>
//     where
//         Self: 'a;
//
//     fn to_view(&self) -> ArrayView<'_, Self::F, Dim<Self::D>> {
//         ArrayRef::view(self)
//     }
//
//     type ViewMutType<'a>
//         = ArrayViewMut<'a, Self::F, Dim<Self::D>>
//     where
//         Self: 'a;
//
//     fn to_view_mut(&mut self) -> ArrayViewMut<'_, Self::F, Dim<Self::D>> {
//         ArrayRef::view_mut(self)
//     }
// }
//
// //
// pub trait NDArrayPermute {
//     type D;
//     type Output<'a>
//     where
//         Self: 'a;
//
//     fn permute<E>(&self, axes: E) -> Self::Output<'_>
//     where
//         E: IntoDimension<Dim = Dim<Self::D>>;
// }
//
// pub trait NDArrayPermuteMut {
//     type D;
//
//     type OutputMut<'a>
//     where
//         Self: 'a;
//
//     fn permute_mut<E>(&mut self, axes: E) -> Self::OutputMut<'_>
//     where
//         E: IntoDimension<Dim = Dim<Self::D>>;
// }
//
// impl<F, D> NDArrayPermute for Array<F, Dim<D>>
// where
//     Dim<D>: Dimension,
// {
//     type D = D;
//     type Output<'a>
//         = ArrayView<'a, F, Dim<D>>
//     where
//         Self: 'a;
//
//     fn permute<E>(&self, axes: E) -> Self::Output<'_>
//     where
//         E: IntoDimension<Dim = Dim<D>>,
//     {
//         ArrayRef::view(self).permuted_axes(axes)
//     }
// }
//
// impl<F, D> NDArrayPermuteMut for Array<F, Dim<D>>
// where
//     Dim<D>: Dimension,
// {
//     type D = D;
//
//     type OutputMut<'a>
//         = ArrayViewMut<'a, F, Dim<D>>
//     where
//         Self: 'a;
//
//     fn permute_mut<E>(&mut self, axes: E) -> Self::OutputMut<'_>
//     where
//         E: IntoDimension<Dim = Dim<D>>,
//     {
//         ArrayRef::view_mut(self).permuted_axes(axes)
//     }
// }
//
// impl<F, D> NDArrayPermute for ArrayViewMut<'_, F, Dim<D>>
// where
//     Dim<D>: Dimension,
// {
//     type D = D;
//     type Output<'a>
//         = ArrayView<'a, F, Dim<D>>
//     where
//         Self: 'a;
//
//     fn permute<E>(&self, axes: E) -> Self::Output<'_>
//     where
//         E: IntoDimension<Dim = Dim<D>>,
//     {
//         ArrayRef::view(self).permuted_axes(axes)
//     }
// }
//
// impl<F, D> NDArrayPermuteMut for ArrayViewMut<'_, F, Dim<D>>
// where
//     Dim<D>: Dimension,
// {
//     type D = D;
//
//     type OutputMut<'a>
//         = ArrayViewMut<'a, F, Dim<D>>
//     where
//         Self: 'a;
//
//     fn permute_mut<E>(&mut self, axes: E) -> Self::OutputMut<'_>
//     where
//         E: IntoDimension<Dim = Dim<D>>,
//     {
//         ArrayRef::view_mut(self).permuted_axes(axes)
//     }
// }
//
// impl<F, D> NDArrayPermute for ArrayView<'_, F, Dim<D>>
// where
//     Dim<D>: Dimension,
// {
//     type D = D;
//     type Output<'a>
//         = ArrayView<'a, F, Dim<D>>
//     where
//         Self: 'a;
//
//     fn permute<E>(&self, axes: E) -> Self::Output<'_>
//     where
//         E: IntoDimension<Dim = Dim<D>>,
//     {
//         ArrayRef::view(self).permuted_axes(axes)
//     }
// }
