use std::{
    cell::RefCell,
    fmt::Debug,
    ops::{Add, Deref},
    rc::Rc,
};

use ndarray::{Dim, ShapeBuilder};

use crate::{
    Backward, BlankType, BranchAble, Forward, Gradient, NDArrayGetShape, NDArrayGradientAble,
    NDArrayGradientType, SharedGradient, SharedValue, ToolSetGrad, Value, ValueAble,
};

#[derive(Debug)]
pub struct AddTool<L, R, V, Grad> {
    pub lhs: L,
    pub rhs: R,
    pub value: V,
    pub grad: Grad,
}

// METHOD
impl<L, R> AddTool<L, R, BlankType, BlankType> {
    pub fn new<V, G>(lhs: L, rhs: R) -> AddTool<L, R, Value<V>, Gradient<G>>
    where
        L: Forward,
        R: Forward,
        for<'a> &'a L::Out: Add<&'a R::Out, Output = V>,
        V: NDArrayGradientType<G = G>,
    {
        AddTool {
            lhs,
            rhs,
            value: Value { value: None },
            grad: Gradient { grad: None },
        }
    }
}

impl<L, R, V, G> AddTool<L, R, Value<V>, Gradient<G>> {
    pub fn into_shared_gradient(self) -> AddTool<L, R, SharedValue<V>, SharedGradient<G>> {
        AddTool {
            lhs: self.lhs,
            rhs: self.rhs,
            value: SharedValue {
                value: Rc::new(self.value.value),
            },
            grad: SharedGradient {
                grad: Rc::new(RefCell::new(self.grad.grad)),
            },
        }
    }
}

// IMPL FORWARD
impl<L, R, G, V, LOut, ROut, Out> Forward for AddTool<L, R, V, G>
where
    V: ValueAble<Value = Out> + Deref<Target = Option<Out>>,
    L: Forward<Out = LOut>,
    R: Forward<Out = ROut>,
    for<'a> &'a LOut: Add<&'a ROut, Output = Out>,
    Out: NDArrayGetShape,
    Out::D: ShapeBuilder<Dim = Dim<Out::D>>,
    G: NDArrayGradientAble<D = Out::D>,
{
    type Out = Out;

    fn predict(&mut self) -> &Self::Out {
        if self.value.is_none() {
            let lhs = self.lhs.predict();
            let rhs = self.rhs.predict();

            let forward = lhs.add(rhs);

            self.value.set(Some(forward));
        }

        self.value
            .as_ref()
            .expect("internal error. an error in a flow that should not have a problem (trust me)")
    }
}

// IMPL BACKWARD
impl<L, R, V, I, G> Backward<G> for AddTool<L, R, V, Gradient<G>>
where
    V: Deref<Target = Option<I>>,
    L: Backward<G>,
    R: Backward<G>,
    G: NDArrayGradientAble + Clone,
    I: NDArrayGetShape,
    I::D: ShapeBuilder<Dim = Dim<I::D>>,
    Gradient<G>: NDArrayGradientAble<Grad = G, D = I::D>,
{
    fn backward_rec(&mut self, prev_grad: Option<G>) {
        if let Some(prv_grad) = prev_grad {
            self.grad.grad = Some(prv_grad);

            if let Some(grad) = self.grad.grad.as_ref() {
                self.lhs.backward_rec(Some(grad.clone()));
                self.rhs.backward_rec(Some(grad.clone()));
            }
        }
    }

    fn backward(&mut self) {
        if let Some(value) = self.value.as_ref() {
            self.grad.new_ones(value.get_shape());
            if let Some(grad) = self.grad.grad.as_mut() {
                self.lhs.backward_rec(Some(grad.clone()));
                self.rhs.backward_rec(Some(grad.clone()));
            }
        }
    }
}

impl<L, R, V, I, G> Backward<G> for AddTool<L, R, V, SharedGradient<G>>
where
    V: Deref<Target = Option<I>>,
    L: Backward<G>,
    R: Backward<G>,
    G: NDArrayGradientAble + Clone,
    I: NDArrayGetShape,
    I::D: ShapeBuilder<Dim = Dim<I::D>>,
    SharedGradient<G>: NDArrayGradientAble<D = I::D, Grad = G>,
{
    fn backward_rec(&mut self, _: Option<G>) {
        if let Some(grad) = self.grad.grad.borrow().as_ref() {
            self.lhs.backward_rec(Some(grad.clone()));
            self.rhs.backward_rec(Some(grad.clone()));
        }
    }

    fn backward(&mut self) {
        if let Some(value) = self.value.as_ref() {
            self.grad.new_ones(value.get_shape());
        }

        if let Some(grad) = self.grad.grad.borrow_mut().as_mut() {
            grad.fill_ones();
            self.lhs.backward_rec(Some(grad.clone()));
            self.rhs.backward_rec(Some(grad.clone()));
        }
    }
}

// IMPL BRANCHABLE
impl<L, R, V, G> BranchAble for AddTool<L, R, SharedValue<V>, SharedGradient<G>> {
    type SharedValue = V;
    type SharedGrad = G;
    fn get_shared_value(&self) -> Rc<Option<Self::SharedValue>> {
        self.value.value.clone()
    }

    fn get_shared_gradient(&self) -> Rc<RefCell<Option<Self::SharedGrad>>> {
        self.grad.grad.clone()
    }
}

// IMPL TOOL
impl<L, R, V, G> ToolSetGrad for AddTool<L, R, V, G>
where
    G: NDArrayGradientAble + ToolSetGrad<Grad = <G as NDArrayGradientAble>::Grad>,
{
    type Grad = <G as NDArrayGradientAble>::Grad;

    fn set_grad(&mut self, grad: Self::Grad) {
        self.grad.set_grad(grad);
    }
}
