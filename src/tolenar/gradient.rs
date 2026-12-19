use ndarray::{Array, ArrayBase, Dim, RawData};

pub trait GradientType {
    type GradType;
}

impl<Repr, D, F> GradientType for ArrayBase<Repr, Dim<D>, F>
where
    Repr: RawData<Elem = F>,
{
    type GradType = Array<F, Dim<D>>;
}
