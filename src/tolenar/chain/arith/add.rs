use std::ops::Add;

use crate::GradientType;

pub struct AddTool<L, R> {
    lhs: L,
    rhs: R,
}

impl<L, R> AddTool<L, R> {
    pub fn new<Out>(lhs: L, rhs: R) -> (AddTool<L, R>, Out)
    where
        for<'a> &'a L: Add<&'a R, Output = Out>,
    {
        let result = &lhs + &rhs;

        (
            Self {
                lhs,
                rhs,
                // grad: None,
            },
            result,
        )
    }

    pub fn bakcward<G, F>(&mut self, gradient: &G, mut then: F)
    where
        F: FnMut(&G, &G),
    {
        then(gradient, gradient);
    }
}
