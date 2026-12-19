use crate::{
    NDArrayPermute, NDArrayPermuteMut, NDArrayPermutedOutput, ViewBackward, ViewForward, ViewValue,
};
use ndarray::{Array, ArrayRef, ArrayView, ArrayViewMut, Dim, Dimension, IntoDimension};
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
impl<E, C, COut, Out> ViewForward for Permute<E, Out, C>
where
    for<'a> C: ViewForward<Out<'a> = COut> + 'a,
    for<'a> COut: NDArrayPermuteMut<Out<'a> = Out> + 'a,
    E: IntoDimension<Dim = Dim<COut::D>> + Clone,
{
    type Out<'a>
        = COut::Out<'a>
    where
        Self: 'a;

    fn forward(&mut self) -> &mut Self::Out<'_> {
        let input = self.comp.forward();
        let permute = input.permute(self.axes.clone());
        self.value = Some(permute);
        self.value.as_mut().unwrap()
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

pub trait NDArrayViewOutput {
    type Out<'a>
    where
        Self: 'a;
}

impl<F, D> NDArrayViewOutput for Array<F, Dim<D>> {
    type Out<'a>
        = ArrayView<'a, F, Dim<D>>
    where
        Self: 'a;
}

pub trait NDArrayViewMutOutput {
    type Out<'a>
    where
        Self: 'a;
}

impl<F, D> NDArrayViewMutOutput for Array<F, Dim<D>> {
    type Out<'a>
        = ArrayViewMut<'a, F, Dim<D>>
    where
        Self: 'a;
}

pub struct ViewArrayWrapper<A, V> {
    pub array: Option<A>,
    pub value: Option<V>,
}

impl<A, V> ViewArrayWrapper<A, V> {
    pub fn new<'a>(array: A) -> ViewArrayWrapper<A, V>
    where
        A: NDArrayViewMutOutput<Out<'a> = V> + 'a,
    {
        Self {
            array: Some(array),
            value: None,
        }
    }
}

impl<F, D> ViewForward for ViewArrayWrapper<Array<F, Dim<D>>, ArrayViewMut<'_, F, Dim<D>>>
where
    Dim<D>: Dimension,
    for<'a> ArrayViewMut<'a, F, Dim<D>>: 'a,
    for<'a> F: 'a,
    for<'a> D: 'a,
{
    type Out<'a>
        = ArrayViewMut<'a, F, Dim<D>>
    where
        Self: 'a;

    fn forward(&mut self) -> &mut Self::Out<'_> {
        if let Some(a) = &mut self.array {
            self.value = Some(ArrayRef::view_mut(a));
            // self.value.as_mut().unwrap()
        } else {
        }
        panic!("Something Wrong. Trust Me");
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

impl<A, V> ViewValue for ViewArrayWrapper<A, V> {
    type Value = V;
}

impl<F, D> ViewValue for ArrayViewMut<'_, F, Dim<D>> {
    type Value = Self;
}
