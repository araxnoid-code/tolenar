use crate::{GradientWrapper, SharedGradientWrapper};

pub trait ToolTrait {
    type Value;
    fn take_value(&mut self) -> Option<Self::Value>;
}

pub trait SetGrad {
    type Grad;
    fn set_grad(&mut self, grad: Self::Grad);
}

impl<G> SetGrad for GradientWrapper<G> {
    type Grad = G;
    fn set_grad(&mut self, grad: Self::Grad) {
        self.grad = Some(grad);
    }
}

impl<G> SetGrad for SharedGradientWrapper<G> {
    type Grad = G;
    fn set_grad(&mut self, grad: Self::Grad) {
        *self.grad.borrow_mut() = Some(grad);
    }
}
