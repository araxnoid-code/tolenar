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

impl<'a, E, F, D> ViewForward<'a> for Permute<E, ArrayView<'a, F, Dim<D>>, Array<F, Dim<D>>>
where
    Dim<D>: Dimension,
    E: IntoDimension<Dim = Dim<D>> + Clone,
{
    type Out = ArrayView<'a, F, Dim<D>>;

    fn forward(&'a mut self) -> &'a Self::Out {
        let input = ArrayRef::view(&self.comp).permuted_axes(self.axes.clone());
        self.value = Some(input);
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

pub struct ViewArrayWrapper<A, V> {
    pub array: A,
    pub value: Option<V>,
}

impl<A, V> ViewArrayWrapper<A, V> {
    pub fn new<'a>(array: A) -> ViewArrayWrapper<A, V>
    where
        A: NDArrayViewOutput<Out<'a> = V> + 'a,
    {
        Self { array, value: None }
    }
}

impl<'a, F, D> ViewForward<'a> for ViewArrayWrapper<Array<F, Dim<D>>, ArrayView<'a, F, Dim<D>>>
where
    Dim<D>: Dimension,
{
    type Out = ArrayView<'a, F, Dim<D>>;
    fn forward(&'a mut self) -> &'a Self::Out {
        // let a = self.array;
        self.value = Some(ArrayRef::view(&self.array));
        self.value.as_ref().unwrap()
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

impl<A, V> ViewValue for ViewArrayWrapper<A, V> {
    type Value = V;
}

impl<F, D> ViewValue for ArrayViewMut<'_, F, Dim<D>> {
    type Value = Self;
}
