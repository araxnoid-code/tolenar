/// # OptimizerInit
/// Trait intended to initialize the Optimizer
pub trait OptimizerInit<A, F> {
    type Optim;
    fn new_optim(&self, array: A) -> Self::Optim;
}

/// # Optimizer
/// Traits intended for types that perform updates on arrays or weights
pub trait Optimizer<Grad> {
    fn optim(&mut self, gradient: &Grad);
}
