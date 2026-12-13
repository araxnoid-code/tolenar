use ndarray::{Array, Array2, ArrayBase, Dim, Dimension, ShapeBuilder};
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

impl<F> GetShape for Array2<F> {
    type Shape = [usize; 2];

    fn get_shape(&self) -> Self::Shape {
        ArrayBase::shape(&self).try_into().unwrap()
    }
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
