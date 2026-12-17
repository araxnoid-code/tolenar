use crate::{Gradient, SharedGradient};

pub trait ToolSetGrad {
    type Grad;
    fn set_grad(&mut self, grad: Self::Grad);
}

impl<G> ToolSetGrad for Gradient<G> {
    type Grad = G;
    fn set_grad(&mut self, grad: Self::Grad) {
        self.grad = Some(grad);
    }
}

impl<G> ToolSetGrad for SharedGradient<G> {
    type Grad = G;
    fn set_grad(&mut self, grad: Self::Grad) {
        *self.grad.borrow_mut() = Some(grad);
    }
}
