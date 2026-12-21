use std::ops::{Add, AddAssign};

use crate::{GradientType, NDArrayToView, TolenarErr};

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

    pub fn gradient_to_view_mut(&mut self) -> Result<G::ViewMutType<'_>, TolenarErr>
    where
        G: NDArrayToView,
    {
        Ok(self
            .grad
            .as_mut()
            .ok_or(TolenarErr::Utilities(String::from(
                "AddTool::gradient_to_view_mut. Gradient is None",
            )))?
            .to_view_mut())
    }

    pub fn backward<PrvG, F>(&mut self, gradient: PrvG, mut then: F)
    where
        PrvG: Clone,
        F: FnMut(PrvG, PrvG),
    {
        then(gradient.clone(), gradient);
    }

    pub fn bakcward_from_grad<F>(&mut self, mut then: F) -> Result<(), TolenarErr>
    where
        G: Clone,
        F: FnMut(G, G),
    {
        let take = self.grad.take().ok_or(TolenarErr::Utilities(String::from(
            "AddTool::gradient_to_view_mut. Gradient is None",
        )))?;

        then(take.clone(), take);

        Ok(())
    }

    pub fn set_grad(&mut self, grad: G) {
        self.grad = Some(grad);
    }

    pub fn add_assign_grad<'a, I>(&mut self, rhs: &'a I) -> Result<(), TolenarErr>
    where
        G: AddAssign<&'a I>,
    {
        self.grad
            .as_mut()
            .ok_or(TolenarErr::Utilities(String::from(
                "AddTool::gradient_to_view_mut. Gradient is None",
            )))?
            .add_assign(rhs);

        Ok(())
    }
}
