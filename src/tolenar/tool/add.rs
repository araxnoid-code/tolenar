use std::{
    cell::RefCell,
    ops::{Add, AddAssign},
    rc::Rc,
};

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

            self.grad.new_zeros(forward.get_shape());
            self.value = Some(forward);
        }

        self.value
            .as_ref()
            .expect("internal error. an error in a flow that should not have a problem (trust me)")
    }
}

// IMPL BACKWARD
impl<L, R, V, G, PrvG> Backward<PrvG> for AddTool<L, R, V, Gradient<G>>
where
    L: Backward<G>,
    R: Backward<G>,
    G: NDArrayGradientAble,
    Self: Forward<Out = PrvG>,
    for<'a> G: AddAssign<&'a PrvG>,
{
    fn backward_rec(&mut self, prev_grad: Option<&PrvG>) {
        if let Some((grad, prv_grad)) = self.grad.grad.as_mut().zip(prev_grad) {
            grad.add_assign(prv_grad);

            self.lhs.backward_rec(Some(grad));
            self.rhs.backward_rec(Some(grad));
        }
    }

    fn backward(&mut self) {
        if let Some(grad) = self.grad.grad.as_mut() {
            grad.fill_ones();
            self.lhs.backward_rec(Some(grad));
            self.rhs.backward_rec(Some(grad));
        }
    }
}

impl<L, R, V, G, PrvG> Backward<PrvG> for AddTool<L, R, V, SharedGradient<G>>
where
    L: Backward<G>,
    R: Backward<G>,
    G: NDArrayGradientAble,
    Self: Forward<Out = PrvG>,
    for<'a> G: AddAssign<&'a PrvG>,
{
    fn backward_rec(&mut self, prev_grad: Option<&PrvG>) {
        if let Some((grad, prv_grad)) = self.grad.grad.borrow_mut().as_mut().zip(prev_grad) {
            grad.add_assign(prv_grad);

            self.lhs.backward_rec(Some(grad));
            self.rhs.backward_rec(Some(grad));
        }
    }

    fn backward(&mut self) {
        if let Some(grad) = self.grad.grad.borrow_mut().as_mut() {
            grad.fill_ones();
            self.lhs.backward_rec(Some(grad));
            self.rhs.backward_rec(Some(grad));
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
