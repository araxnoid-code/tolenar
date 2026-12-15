use std::ops::Add;

use ndarray::{Dim, ShapeBuilder};

use crate::{Forward, NDArrayGetShape, NDArrayGradientAble, NDArrayGradientType, PhantomType};

pub struct AddTool<L, R, V, G> {
    lhs: L,
    rhs: R,
    value: Option<V>,
    grad: Option<G>,
}

impl<L, R> AddTool<L, R, PhantomType, PhantomType> {
    pub fn new(
        lhs: L,
        rhs: R,
    ) -> AddTool<
        L,
        R,
        <L::Out as Add<R::Out>>::Output,
        <<L::Out as Add<R::Out>>::Output as NDArrayGradientType>::G,
    >
    where
        L: Forward,
        R: Forward,
        L::Out: Add<R::Out>,
        <L::Out as Add<R::Out>>::Output: NDArrayGradientType,
    {
        AddTool {
            lhs,
            rhs,
            value: None,
            grad: None,
        }
    }
}

impl<L, R, G, Out> Forward for AddTool<L, R, Out, G>
where
    L: Forward,
    R: Forward,
    for<'a> &'a L::Out: Add<&'a R::Out, Output = Out>,
    Out: NDArrayGetShape,
    Out::D: ShapeBuilder<Dim = Dim<Out::D>>,
    G: NDArrayGradientAble<Out = G, D = Out::D>,
{
    type Out = Out;
    fn predict(&mut self) -> &Self::Out {
        if self.value.is_none() {
            let lhs = self.lhs.predict();
            let rhs = self.rhs.predict();

            let forward = lhs.add(rhs);
            let gradient = G::new_zeros(forward.get_shape());

            self.value = Some(forward);
            self.grad = Some(gradient);
        }

        self.value
            .as_ref()
            .expect("internal error. an error in a flow that should not have a problem (trust me)")
    }
}
