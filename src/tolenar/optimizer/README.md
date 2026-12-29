# Optimizer
Collects types that are useful in optimizing parameters.

## Optimizer Trait
Has 2 core traits, including:

### OptimizerInit
```rs
pub trait OptimizerInit<A, F> {
    type Optim;
    fn new_optim(&self, array: A) -> Self::Optim;
}
```
Plays a role in the type that becomes the initializer of the optimizer..\
requires a generic type in the form of `A` as the parameter type and `F` as the learning rate type\
and the association type that becomes the initialized optimizer type.

### Optimizer
```rs
pub trait Optimizer<Grad> {
    fn optim(&mut self, gradient: &Grad);
}
```
It is a trait that allows for parameter optimization. It is implemented by a type that acts as an optimizer.

## Types that have been implemented
### SGD (Stochastic Gradient Descent)
SGD is implemented on Tolenar in two divisions.
1. `SgdInit`. This is the initialization for `Sgd`.
2. `Sgd`, as the primary unit, performs optimization on the parameters.

#### SgdInit
```rs
pub struct SgdInit<F> {
    pub lr: F,
}
```

can be initialized using the `SgdInit::new(lr: F)` method, \
`F` is a generic type which is the learning rate (preferably Float).

`SgdInit` implements the `OptimizerInit` trait, which allows initializing `Sgd` via `OptimizerInit::new_optim`.

#### Sgd
```rs
pub struct Sgd<A, F> {
    pub array: A,
    pub lr: F,
}
```
`Sgd` implements the `Optimizer` trait which allows updating its parameter (array) via `Optimizer::optim`.

The formula for updating weight on Sgd is:
```
w_new = w_old - lr * gradient
```
