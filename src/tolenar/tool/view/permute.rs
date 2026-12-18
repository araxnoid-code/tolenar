use crate::{
    NDArrayPermute, NDArrayPermuteMut, NDArrayPermutedOutput, ViewBackward, ViewForward, ViewValue,
};
use ndarray::{ArrayView, ArrayViewMut, Dim, IntoDimension};
use std::marker::PhantomData;

/// # Permute
pub struct Permute<E, V, C> {
    pub axes: E,
    pub value: Option<V>,
    pub comp: C,
}

impl<E, V, C> Permute<E, V, C> {
    pub fn init<'a, D>(axes: E, comp: C) -> Permute<E, V, C>
    where
        E: IntoDimension<Dim = Dim<D>>,
        C: ViewValue,
        C::Value: NDArrayPermutedOutput<E, Out<'a> = V> + 'a,
    {
        Self {
            axes,
            comp,
            value: None,
        }
    }
}

// IMPL ViewForward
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

// IMPL ViewBackward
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

// IMPL ViewValue
impl<E, V, C> ViewValue for Permute<E, V, C> {
    type Value = V;
}

impl<F, D> ViewValue for ArrayView<'_, F, Dim<D>> {
    type Value = Self;
}

impl<F, D> ViewValue for ArrayViewMut<'_, F, Dim<D>> {
    type Value = Self;
}
