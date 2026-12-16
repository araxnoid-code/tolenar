use std::{cell::RefCell, rc::Rc};

use ndarray::{
    Array, ArrayBase, ArrayRef, ArrayView, ArrayViewMut, Dim, Dimension, RawData, ShapeBuilder,
};
use num_traits::{One, Zero};

pub trait NDArrayGradientAble {
    type D;
    type Grad;

    fn new_zeros<Sh>(&mut self, sh: Sh)
    where
        Sh: ShapeBuilder<Dim = Dim<Self::D>>;

    fn new_ones<Sh>(&mut self, sh: Sh)
    where
        Sh: ShapeBuilder<Dim = Dim<Self::D>>;

    fn new_from(&mut self, from: Self::Grad);

    fn fill_ones(&mut self);
}

impl<F, D> NDArrayGradientAble for Array<F, Dim<D>>
where
    F: Zero + Clone + One,
    Dim<D>: Dimension,
{
    type D = D;
    type Grad = Self;

    fn new_zeros<Sh>(&mut self, _: Sh)
    where
        Sh: ShapeBuilder<Dim = Dim<Self::D>>,
    {
    }

    fn new_ones<Sh>(&mut self, sh: Sh)
    where
        Sh: ShapeBuilder<Dim = Dim<Self::D>>,
    {
    }

    fn new_from(&mut self, _: Self) {}

    fn fill_ones(&mut self) {}
}

pub trait NDArrayGradientType {
    type G;
}

impl<Repr, D, F> NDArrayGradientType for ArrayBase<Repr, Dim<D>, F>
where
    Repr: RawData<Elem = F>,
{
    type G = Array<F, Dim<D>>;
}

#[derive(Debug)]
pub struct Gradient<G> {
    pub grad: Option<G>,
}

impl<F, D> NDArrayGradientAble for Gradient<Array<F, Dim<D>>>
where
    F: Zero + Clone + One,
    Dim<D>: Dimension,
{
    type D = D;
    type Grad = Array<F, Dim<Self::D>>;

    fn new_zeros<Sh>(&mut self, sh: Sh)
    where
        Sh: ShapeBuilder<Dim = Dim<Self::D>>,
    {
        self.grad = Some(Array::zeros(sh));
    }

    fn new_ones<Sh>(&mut self, sh: Sh)
    where
        Sh: ShapeBuilder<Dim = Dim<Self::D>>,
    {
        self.grad = Some(Array::ones(sh));
    }

    fn new_from(&mut self, from: Self::Grad) {
        self.grad = Some(from);
    }

    fn fill_ones(&mut self) {
        if let Some(grad) = self.grad.as_mut() {
            ArrayRef::fill(grad, F::one());
        }
    }
}

#[derive(Debug)]
pub struct SharedGradient<G> {
    pub grad: Rc<RefCell<Option<G>>>,
}

impl<F, D> NDArrayGradientAble for SharedGradient<Array<F, Dim<D>>>
where
    F: Zero + Clone + One,
    Dim<D>: Dimension,
{
    type D = D;
    type Grad = Array<F, Dim<D>>;

    fn new_zeros<Sh>(&mut self, sh: Sh)
    where
        Sh: ShapeBuilder<Dim = Dim<Self::D>>,
    {
        *self.grad.borrow_mut() = Some(Array::zeros(sh));
    }

    fn new_ones<Sh>(&mut self, sh: Sh)
    where
        Sh: ShapeBuilder<Dim = Dim<Self::D>>,
    {
        *self.grad.borrow_mut() = Some(Array::ones(sh));
    }

    fn new_from(&mut self, from: Self::Grad) {
        *self.grad.borrow_mut() = Some(from);
    }

    fn fill_ones(&mut self) {
        if let Some(grad) = self.grad.borrow_mut().as_mut() {
            ArrayRef::fill(grad, F::one());
        }
    }
}

pub trait NDArrayGradientMutType {
    type GradMut<'a>
    where
        Self: 'a;
}

impl<F, D> NDArrayGradientMutType for Array<F, Dim<D>> {
    type GradMut<'a>
        = ArrayViewMut<'a, F, Dim<D>>
    where
        Self: 'a;
}

impl<F, D> NDArrayGradientMutType for ArrayView<'_, F, Dim<D>> {
    type GradMut<'a>
        = ArrayViewMut<'a, F, Dim<D>>
    where
        Self: 'a;
}
