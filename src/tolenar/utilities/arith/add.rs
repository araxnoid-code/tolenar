use std::ops::{Add, AddAssign};

use crate::{GradientType, NDArrayToView};

pub struct AddTool<L, R, G> {
    lhs: L,
    rhs: R,
    grad: Option<G>,
}

impl<L, R, G> AddTool<L, R, G> {
    pub fn new<Out>(lhs: L, rhs: R) -> (AddTool<L, R, G>, Out)
    where
        for<'a> &'a L: Add<&'a R, Output = Out>,
        Out: GradientType<GradType = G>,
    {
        let result = &lhs + &rhs;

        (
            Self {
                lhs,
                rhs,
                grad: None,
            },
            result,
        )
    }

    pub fn gradient_to_view_mut(&mut self) -> G::ViewMutType<'_>
    where
        G: NDArrayToView,
    {
        self.grad.as_mut().unwrap().to_view_mut()
    }

    pub fn backward<PrvG, F>(&mut self, gradient: &PrvG, mut then: F)
    where
        F: FnMut(&PrvG, &PrvG),
    {
        then(gradient, gradient);
    }

    pub fn bakcward_from_grad<F>(&mut self, mut then: F)
    where
        F: FnMut(&G, &G),
    {
        then(self.grad.as_ref().unwrap(), self.grad.as_ref().unwrap());
    }

    pub fn set_grad(&mut self, grad: G) {
        self.grad = Some(grad);
    }

    pub fn add_assign_grad<'a, I>(&mut self, rhs: &'a I)
    where
        G: AddAssign<&'a I>,
    {
        self.grad.as_mut().unwrap().add_assign(rhs);
    }
}
