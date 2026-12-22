use std::ops::{AddAssign, Deref, DerefMut, Mul, Sub, SubAssign};

use crate::{Optimizer, OptimizerInit};

pub struct SgdInit<F> {
    pub lr: F,
}

impl<F> SgdInit<F> {
    pub fn new(lr: F) -> SgdInit<F> {
        Self { lr }
    }
}

impl<A, F> OptimizerInit<A, F> for SgdInit<F>
where
    F: Copy,
{
    type Optim = Sgd<A, F>;
    fn new_optim(&self, array: A) -> Self::Optim {
        Sgd::new(array, self.lr)
    }
}

//
pub struct Sgd<A, F> {
    pub array: A,
    pub lr: F,
}

impl<A, F, G, Out> Optimizer<G> for Sgd<A, F>
where
    F: Copy,
    for<'a> &'a G: Mul<F, Output = Out>,
    for<'a> A: SubAssign<&'a Out>,
{
    fn optim(&mut self, gradient: &G) {
        let lr = self.lr;
        self.sub_assign(&gradient.mul(lr));
    }
}

impl<A, F> Sgd<A, F> {
    pub fn new(array: A, lr: F) -> Sgd<A, F> {
        Self { array, lr }
    }
}

impl<A, F> Deref for Sgd<A, F> {
    type Target = A;
    fn deref(&self) -> &Self::Target {
        &self.array
    }
}

impl<A, F> DerefMut for Sgd<A, F> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.array
    }
}
