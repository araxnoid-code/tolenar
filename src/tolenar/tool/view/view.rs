use ndarray::{Dim, ShapeBuilder};

use crate::{Forward, NDArrayGetShape, NDArrayGradientAble, NDArrayInit, ToolSetGrad};

pub struct ViewTool<T, C> {
    tool: T,
    compunent: C,
}

impl<T, C> ViewTool<T, C> {
    pub fn new<D, G>(mut tool: T, compunent: C) -> ViewTool<T, C>
    where
        T: Forward + ToolSetGrad<Grad = G>,
        <T as ToolSetGrad>::Grad: NDArrayInit<D = D, Out = G>,
        T::Out: NDArrayGetShape<D = D>,
        D: ShapeBuilder<Dim = Dim<D>>,
    {
        let forward = tool.predict();
        let shape = forward.get_shape();
        let grad = <<T as ToolSetGrad>::Grad as NDArrayInit>::new_zeros(shape);
        tool.set_grad(grad);
        Self { tool, compunent }
    }
}

// IMPL FORWARD
impl<T, C> Forward for ViewTool<T, C>
where
    T: Forward,
{
    type Out = ();

    fn predict(&mut self) -> &Self::Out {
        let forward = self.tool.predict();
        panic!()
    }
}
