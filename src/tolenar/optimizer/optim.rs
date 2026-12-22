pub trait OptimizerInit<A, F> {
    type Optim;
    fn new_optim(&self, array: A) -> Self::Optim;
}

pub trait Optimizer<Grad> {
    fn optim(&mut self, gradient: &Grad);
}
