use std::{cell::RefCell, fmt::Debug, ops::Add, rc::Rc};

use ndarray::{Dim, ShapeBuilder};

use crate::{
    Backward, BlackType, BranchAble, Forward, Gradient, NDArrayGetShape, NDArrayGradientAble,
    NDArrayGradientType, SharedGradient,
};

#[derive(Debug)]
pub struct AddTool<L, R, V, Grad> {
    pub lhs: L,
    pub rhs: R,
    pub value: Option<V>,
    pub grad: Grad,
}

// METHOD
impl<L, R> AddTool<L, R, BlackType, BlackType> {
    pub fn new<V, G>(lhs: L, rhs: R) -> AddTool<L, R, V, Gradient<G>>
    where
        L: Forward,
        R: Forward,
        for<'a> &'a L::Out: Add<&'a R::Out, Output = V>,
        V: NDArrayGradientType<G = G>,
    {
        AddTool {
            lhs,
            rhs,
            value: None,
            grad: Gradient { grad: None },
        }
    }
}

impl<L, R, V, G> AddTool<L, R, V, Gradient<G>> {
    pub fn into_shared_gradient(self) -> AddTool<L, R, V, SharedGradient<G>> {
        AddTool {
            lhs: self.lhs,
            rhs: self.rhs,
            value: self.value,
            grad: SharedGradient {
                grad: Rc::new(RefCell::new(self.grad.grad)),
            },
        }
    }
}

// IMPL FORWARD
impl<L, R, G, Out> Forward for AddTool<L, R, Out, G>
where
    L: Forward,
    R: Forward,
    for<'a> &'a L::Out: Add<&'a R::Out, Output = Out>,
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

            self.value = Some(forward);
        }

        self.value
            .as_ref()
            .expect("internal error. an error in a flow that should not have a problem (trust me)")
    }
}

// IMPL BACKWARD
impl<L, R, V, G> Backward<G> for AddTool<L, R, V, Gradient<G>>
where
    L: Backward<G>,
    R: Backward<G>,
    G: NDArrayGradientAble + Clone,
    V: NDArrayGetShape,
    V::D: ShapeBuilder<Dim = Dim<V::D>>,
    Gradient<G>: NDArrayGradientAble<Grad = G, D = V::D>,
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

impl<L, R, V, G> Backward<G> for AddTool<L, R, V, SharedGradient<G>>
where
    L: Backward<G>,
    R: Backward<G>,
    G: NDArrayGradientAble + Clone,
    V: NDArrayGetShape,
    V::D: ShapeBuilder<Dim = Dim<V::D>>,
    SharedGradient<G>: NDArrayGradientAble<D = V::D, Grad = G>,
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
impl<L, R, V, G> BranchAble for AddTool<L, R, V, SharedGradient<G>> {
    type SharedGrad = G;
    fn get_shared_gradient(&self) -> Rc<RefCell<Option<Self::SharedGrad>>> {
        self.grad.grad.clone()
    }
}
