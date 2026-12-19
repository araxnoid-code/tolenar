use std::{cell::RefCell, fmt::Debug, rc::Rc};

use ndarray::{Array, ArrayBase, Dim, Dimension, RawData, ShapeBuilder};
use num_traits::Float;

pub struct BranchInit<G> {
    grad: Rc<RefCell<G>>,
}

impl<F, D> BranchInit<Array<F, Dim<D>>> {
    pub fn new<Repr>(input: ArrayBase<Repr, Dim<D>, F>) -> (Self, Rc<ArrayBase<Repr, Dim<D>, F>>)
    where
        F: Clone + Float,
        D: ShapeBuilder<Dim = Dim<D>>,
        Dim<D>: Dimension,
        for<'a> D: TryFrom<&'a [usize]>,
        for<'a> <D as TryFrom<&'a [usize]>>::Error: Debug,
        Repr: RawData<Elem = F>,
    {
        let shape: D = input.shape().try_into().unwrap();
        let gradient = Array::<F, Dim<D>>::zeros(shape);

        (
            Self {
                grad: Rc::new(RefCell::new(gradient)),
            },
            Rc::new(input),
        )
    }
}
