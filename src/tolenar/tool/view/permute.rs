use ndarray::{Array, ArrayRef, ArrayView, ArrayViewMut, Dim, Dimension, IntoDimension};

use crate::{ViewBackward, ViewForward};

pub trait NDArrayPermute {
    type D;
    type Out<'a>
    where
        Self: 'a;

    fn permute<E>(&self, axes: E) -> Self::Out<'_>
    where
        E: IntoDimension<Dim = Dim<Self::D>>;
}

pub trait NDArrayPermuteMut {
    type D;
    type Out<'a>
    where
        Self: 'a;

    fn permute<E>(&mut self, axes: E) -> Self::Out<'_>
    where
        E: IntoDimension<Dim = Dim<Self::D>>;
}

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

pub trait NDArrayPermutedOutput {
    type Out<'a>
    where
        Self: 'a;
}

impl<F, D> NDArrayPermutedOutput for ArrayView<'_, F, Dim<D>> {
    type Out<'a>
        = Self
    where
        Self: 'a;
}

impl<F, D> NDArrayPermutedOutput for ArrayViewMut<'_, F, Dim<D>> {
    type Out<'a>
        = Self
    where
        Self: 'a;
}
//
pub struct Permute<E, V, C> {
    axes: E,
    value: Option<V>,
    comp: C,
}

impl<E, V, C> Permute<E, V, C> {
    pub fn new<'a, D>(axes: E, comp: C) -> Permute<E, V, C>
    where
        E: IntoDimension<Dim = Dim<D>>,
        C: ViewValue,
        C::Value: NDArrayPermute<D = D> + 'a + NDArrayPermutedOutput<Out<'a> = V>,
    {
        Self {
            axes,
            comp,
            value: None,
        }
    }
}

pub trait ViewValue {
    type Value;
}

impl<E, V, C> ViewValue for Permute<E, V, C> {
    type Value = V;
}

impl<F, D> ViewValue for ArrayView<'_, F, Dim<D>> {
    type Value = Self;
}

impl<F, D> ViewValue for ArrayViewMut<'_, F, Dim<D>> {
    type Value = Self;
}

//
impl<'a, E, C, COut> ViewForward<'a> for Permute<E, COut::Out<'a>, C>
where
    C: ViewForward<'a, Out = COut>,
    COut: NDArrayPermute,
    E: IntoDimension<Dim = Dim<COut::D>> + Clone,
{
    type Out = COut::Out<'a>;
    fn forward(&'a mut self) -> &'a Self::Out {
        let input = self.comp.forward();
        let permute = input.permute(self.axes.clone());
        self.value = Some(permute);
        self.value.as_ref().unwrap()
    }
}

impl<'a, E, C, COut> ViewBackward<'a> for Permute<E, COut::Out<'a>, C>
where
    C: ViewBackward<'a, Out = COut>,
    COut: NDArrayPermuteMut,
    E: IntoDimension<Dim = Dim<COut::D>> + Clone,
{
    type Out = COut::Out<'a>;
    fn backward(&'a mut self) -> &'a mut Self::Out {
        let input = self.comp.backward();
        let permute = input.permute(self.axes.clone());
        self.value = Some(permute);
        self.value.as_mut().unwrap()
    }
}

impl<'a, F, D> ViewForward<'a> for ArrayView<'a, F, Dim<D>> {
    type Out = ArrayView<'a, F, Dim<D>>;
    fn forward(&'a mut self) -> &'a Self::Out {
        self
    }
}

impl<'a, F, D> ViewBackward<'a> for ArrayViewMut<'a, F, Dim<D>> {
    type Out = ArrayViewMut<'a, F, Dim<D>>;
    fn backward(&'a mut self) -> &'a mut Self::Out {
        self
    }
}
