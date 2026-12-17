use std::marker::PhantomData;

use ndarray::{
    Array, Array2, ArrayRef, ArrayView, ArrayView2, Dim, Dimension, IntoDimension, ShapeBuilder, s,
};

pub struct BlankComp;
trait CompRecursiveAble {}

pub struct PermuteComp<E, V, C, I> {
    pub axes: E,
    pub comp: C,
    value: Option<V>,
    _phantom: PhantomData<I>,
}

impl<E> PermuteComp<E, BlankComp, BlankComp, BlankComp> {
    pub fn new<V, I>(axes: E) -> PermuteComp<E, V, BlankComp, I> {
        PermuteComp {
            axes,
            comp: BlankComp,
            value: None,
            _phantom: PhantomData::default(),
        }
    }
}

impl<E, V, C, I> PermuteComp<E, V, C, I> {
    pub fn then<T>(self, then: T) -> T::Out
    where
        T: CompBuilder<Self>,
    {
        then.update_comp(self)
    }
}

impl<E, V, C, I> CompRecursiveAble for PermuteComp<E, V, C, I> {}

pub trait CompBuilder<T> {
    type Out;
    fn update_comp(self, then: T) -> Self::Out;
}

impl<T, E, V, C, I> CompBuilder<T> for PermuteComp<E, V, C, I>
where
    T: CompForward,
{
    type Out = PermuteComp<E, T::Out, T, I>;
    fn update_comp(self, then: T) -> Self::Out {
        PermuteComp {
            axes: self.axes,
            comp: then,
            value: None,
            _phantom: PhantomData::default(),
        }
    }
}

pub trait NDArrayPermute<'a> {
    type D;
    type Out;
    fn permute<Sh>(&'a self, sh: Sh) -> Self::Out
    where
        Sh: IntoDimension<Dim = Dim<Self::D>>;
}

impl<'a, F, D> NDArrayPermute<'a> for ArrayView<'a, F, Dim<D>>
where
    Dim<D>: Dimension,
{
    type D = D;
    type Out = ArrayView<'a, F, Dim<D>>;

    fn permute<Sh>(&'a self, sh: Sh) -> Self::Out
    where
        Sh: IntoDimension<Dim = Dim<Self::D>>,
    {
        // self.permuted_axes(sh)
        ArrayRef::view(&self).permuted_axes(sh)
    }
}

pub trait CompForward {
    type I;
    type Out;
    fn forward(&self, input: &Self::I) -> Self::Out;
}

// impl<'a, I, E, C, D, Out> CompForward<I> for PermuteComp<'a, E, C>
// where
//     C: CompForward<I> + CompRecursiveAble,
//     <C as CompForward<I>>::Out: 'a,
//     E: IntoDimension<Dim = Dim<D>> + Clone,
//     C::Out: NDArrayPermute<'a, D = D, Out = Out>,
// {
//     type Out = Out;
//     fn forward(&self, input: &I) -> Self::Out {
//         let input = self.comp.forward(input);
//         input.permute(self.axes.clone())
//     }
// }
//
impl<I, E, V, D, Out> CompForward for PermuteComp<E, V, BlankComp, I>
where
    E: IntoDimension<Dim = Dim<D>> + Clone,
    for<'a> I: NDArrayPermute<'a, D = D, Out = Out>,
{
    type I = I;
    type Out = Out;
    fn forward(&self, input: &Self::I) -> Self::Out {
        input.permute(self.axes.clone())
    }
}

// impl<'a, F> CompForward<ArrayView2<'a, F>> for BlankComp {
//     type Out = ArrayView2<'a, F>;
//
//     fn forward(&self, input: &ArrayView2<'a, F>) -> Self::Out {
//         panic!()
//     }
// }
