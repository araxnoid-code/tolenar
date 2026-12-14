use std::task;

use ndarray::{Array, Array2, ArrayBase, Dim, Dimension, RawData, ShapeBuilder};
use num_traits::Zero;

pub trait GradientAble {
    type D;
    type Grad;
    fn zeros<Sh>(shape: Sh) -> Self::Grad
    where
        Sh: ShapeBuilder<Dim = Dim<Self::D>>;
}

pub trait GetShape {
    type Shape;
    fn get_shape(&self) -> Self::Shape;
}

impl<F, const N: usize> GetShape for Array<F, Dim<[usize; N]>>
where
    Dim<[usize; N]>: Dimension,
{
    type Shape = [usize; N];

    fn get_shape(&self) -> Self::Shape {
        ArrayBase::shape(&self).try_into().unwrap()
    }
}

pub trait GradientType {
    type G;
}

impl<Repr, F, D> GradientType for ArrayBase<Repr, Dim<D>, F>
where
    Repr: RawData<Elem = F>,
{
    type G = Array<F, Dim<D>>;
}

impl<F, D> GradientAble for Array<F, Dim<D>>
where
    F: Zero + Clone,
    Dim<D>: Dimension,
{
    type D = D;
    type Grad = Array<F, Dim<D>>;
    fn zeros<Sh>(shape: Sh) -> Self::Grad
    where
        Sh: ShapeBuilder<Dim = Dim<D>>,
    {
        Array::<F, Dim<D>>::zeros(shape)
    }
}

pub trait GetGradient {
    type Gradient;
    fn get_gradient(&self) -> Option<&Self::Gradient>;

    fn get_gradient_mut(&mut self) -> Option<&mut Self::Gradient>;
}
