use std::ops::Add;

use ndarray::{Dim, ShapeBuilder};

use crate::{
    BottomTool, Forward, GetShape, GradientAble, ThenDownRecursive, ThenDownRecursiveAble,
};

#[derive(Debug)]
pub struct AddTool<R, G, T> {
    rhs: R,
    grad: Option<G>,
    then: T,
}

impl<R> AddTool<R, BottomTool, BottomTool> {
    pub fn new<G>(rhs: R) -> AddTool<R, G, BottomTool> {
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
    fn forward(&mut self, input: &I) -> Self::Res {
        let forward = input.add(&self.rhs);
        self.grad = Some(G::zeros(forward.get_shape()));
        self.then.forward(&forward)
    }
}

impl<I, R, G, Out> Forward<I> for AddTool<R, G, BottomTool>
where
    for<'a> &'a I: Add<&'a R, Output = Out>,
{
    type Res = Out;
    fn forward(&mut self, input: &I) -> Self::Res {
        let forward = input.add(&self.rhs);
        forward
    }
}
