use ndarray::{Array, ArrayBase, ArrayRef, Dim, Dimension, RawData, ShapeBuilder};
use num_traits::{One, Zero};

pub trait NDArrayGradientAble {
    type D;
    type Out;

    fn new_zeros<Sh>(sh: Sh) -> Self::Out
    where
        Sh: ShapeBuilder<Dim = Dim<Self::D>>;

    fn fill_ones(&mut self);
}

impl<F, D> NDArrayGradientAble for Array<F, Dim<D>>
where
    F: Zero + Clone + One,
    Dim<D>: Dimension,
{
    type D = D;
    type Out = Self;
    fn new_zeros<Sh>(sh: Sh) -> Self::Out
    where
        Sh: ShapeBuilder<Dim = Dim<D>>,
    {
        Self::zeros(sh)
    }

    fn fill_ones(&mut self) {
        ArrayRef::fill(self, F::one());
    }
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
