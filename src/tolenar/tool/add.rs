use std::ops::{Add, AddAssign};

use ndarray::{Array, ArrayRef, Dim, Dimension, ShapeBuilder};
use num_traits::One;

use crate::{
    BottomTool, Forward, GetGradient, GetShape, GradientAble, GradientType, ThenDownRecursive,
    ThenDownRecursiveAble,
};

#[derive(Debug)]
pub struct AddTool<R, G, T> {
    rhs: R,
    grad: Option<G>,
    then: T,
}

impl<R, G, T> GetGradient for AddTool<R, G, T> {
    type Gradient = G;
    fn get_gradient(&self) -> Option<&Self::Gradient> {
        self.grad.as_ref()
    }

    fn get_gradient_mut(&mut self) -> Option<&mut Self::Gradient> {
        self.grad.as_mut()
    }
}

impl<R> AddTool<R, BottomTool, BottomTool> {
    pub fn new(rhs: R) -> AddTool<R, R::G, BottomTool>
    where
        R: GradientType,
    {
        AddTool {
            rhs,
            grad: None,
            then: BottomTool,
        }
    }
}

impl<R, G, T> ThenDownRecursiveAble for AddTool<R, G, T> {}

impl<R, G, T> ThenDownRecursive<T> for AddTool<R, G, BottomTool> {
    type Out = AddTool<R, G, T>;
    fn rec(self, then: T) -> Self::Out {
        AddTool {
            rhs: self.rhs,
            grad: self.grad,
            then,
        }
    }
}

impl<R, G, T, Then> ThenDownRecursive<Then> for AddTool<R, G, T>
where
    T: ThenDownRecursiveAble + ThenDownRecursive<Then>,
{
    type Out = AddTool<R, G, <T as ThenDownRecursive<Then>>::Out>;
    fn rec(self, then: Then) -> Self::Out {
        AddTool {
            rhs: self.rhs,
            grad: self.grad,
            then: self.then.rec(then),
        }
    }
}

impl<R, G, T> AddTool<R, G, T> {
    pub fn then<Then>(self, then: Then) -> <Self as ThenDownRecursive<Then>>::Out
    where
        Self: ThenDownRecursive<Then>,
    {
        self.rec(then)
    }
}

impl<I, R, G, T, Out> Forward<I> for AddTool<R, G, T>
where
    for<'a> &'a I: Add<&'a R, Output = Out>,
    T: Forward<Out> + ThenDownRecursiveAble,
    G: GradientAble<Grad = G>,
    Out: GetShape,
    Out::Shape: ShapeBuilder<Dim = Dim<G::D>>,
{
    type Res = T::Res;
    fn forward(&mut self, input: I) -> Self::Res {
        let forward = input.add(&self.rhs);
        self.grad = Some(G::zeros(forward.get_shape()));
        self.then.forward(forward)
    }
}

impl<I, R, G, Out> Forward<I> for AddTool<R, G, BottomTool>
where
    for<'a> &'a I: Add<&'a R, Output = Out>,
    G: GradientAble<Grad = G>,
    Out: GetShape,
    Out::Shape: ShapeBuilder<Dim = Dim<G::D>>,
{
    type Res = Out;
    fn forward(&mut self, input: I) -> Self::Res {
        let forward = &input + &self.rhs;

        self.grad = Some(G::zeros(forward.get_shape()));
        forward
    }
}

pub trait Backward<I, G> {
    fn fit(&mut self, input: &I, prev_grad: Option<&mut G>);
}

impl<R, I, F, D, T> Backward<I, Array<F, Dim<D>>> for AddTool<R, Array<F, Dim<D>>, T>
where
    T: Backward<I, Array<F, Dim<D>>> + ThenDownRecursiveAble,
    for<'a> Array<F, Dim<D>>: AddAssign<&'a Array<F, Dim<D>>>,
{
    fn fit(&mut self, input: &I, prev_grad: Option<&mut Array<F, Dim<D>>>) {
        self.then.fit(input, self.grad.as_mut());
        if let Some((prev_grad, gradient)) = prev_grad.zip(self.grad.as_ref()) {
            AddAssign::add_assign(prev_grad, &gradient);
        }
    }
}

impl<R, I, F, D> Backward<I, Array<F, Dim<D>>> for AddTool<R, Array<F, Dim<D>>, BottomTool>
where
    F: One + Clone,
    Dim<D>: Dimension,
    for<'a> Array<F, Dim<D>>: AddAssign<&'a Array<F, Dim<D>>>,
{
    fn fit(&mut self, _: &I, prev_grad: Option<&mut Array<F, Dim<D>>>) {
        if let Some(gradient) = self.grad.as_mut() {
            ArrayRef::fill(gradient, F::one());

            if let Some(prev_grad) = prev_grad {
                AddAssign::add_assign(prev_grad, gradient);
            }
        }
    }
}
