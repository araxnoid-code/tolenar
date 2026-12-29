use std::{
    fmt::Display,
    ops::{Deref, DerefMut, Mul, SubAssign},
};

use ndarray::Array;

use crate::{Optimizer, OptimizerInit};

/// # SgdInit
/// initializer for `Sgd`
///
/// SGD formula:
/// ```md
/// w_new = w_old - lr * gradient
/// ```
pub struct SgdInit<F> {
    pub lr: F,
}

impl<F> SgdInit<F> {
    /// Requires a Learning Rate (lr) to be provided during SGD initialization.
    pub fn new(lr: F) -> SgdInit<F> {
        Self { lr }
    }
}

impl<A, F> OptimizerInit<A, F> for SgdInit<F>
where
    F: Copy,
{
    type Optim = Sgd<A, F>;

    /// Returns a `Sgd` struct based on the array of weights to be updated and the learning rate (lr) from the `SgdInit` property.
    fn new_optim(&self, array: A) -> Self::Optim {
        Sgd::new(array, self.lr)
    }
}

/// # Sgd
/// Type that runs the SGD optimizer
///
/// SGD formula:
/// ```md
/// w_new = w_old - lr * gradient
/// ```
#[derive(Clone)]
pub struct Sgd<A, F> {
    pub array: A,
    pub lr: F,
}

impl<A, F> Sgd<A, F> {
    /// Accepts an array as the weight to be updated and the learning rate (lr).
    pub fn new(array: A, lr: F) -> Sgd<A, F> {
        Self { array, lr }
    }
}

impl<A, F, G, Out> Optimizer<G> for Sgd<A, F>
where
    F: Copy,
    G: Display,
    for<'a> &'a G: Mul<F, Output = Out>,
    for<'a> A: SubAssign<&'a Out>,
{
    /// SGD formula:
    /// ```md
    /// w_new = w_old - lr * gradient
    /// ```
    fn optim(&mut self, gradient: &G) {
        let lr = self.lr;
        self.sub_assign(&gradient.mul(lr));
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

impl<F, D> From<Sgd<Array<F, D>, F>> for Array<F, D> {
    fn from(value: Sgd<Array<F, D>, F>) -> Self {
        value.array
    }
}
