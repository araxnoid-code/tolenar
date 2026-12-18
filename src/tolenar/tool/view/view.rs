use ndarray::{Dim, Dimension, IntoDimension};

use crate::{
    BlankType, Forward, NDAarrayInit, NDArrayGetShape, NDArrayGradientType, NDArrayViewOutput,
    ToolTrait, ViewArrayWrapper, ViewBackward, ViewForward,
};

// pub struct Chain;

pub struct ViewTool<A, T> {
    pub tool: T,
    pub value: A,
    pub gradient: A,
}

impl<T> ViewTool<BlankType, T> {
    pub fn new<'a, A, Out>(mut tool: T) -> ViewTool<ViewArrayWrapper<A, A::Out<'a>>, T>
    where
        for<'b> T: Forward<'b, Out = Out> + ToolTrait<Value = A>,
        Out: NDArrayGradientType<G = A>,
        A: NDAarrayInit + NDArrayViewOutput,
        Dim<A::D>: Dimension,
        A::D: IntoDimension<Dim = Dim<A::D>>,
        Out: NDArrayGetShape<D = A::D>,
    {
        let shape = tool.forward().get_shape();
        let zeros = ViewArrayWrapper::new(<A as NDAarrayInit>::new_zeros(shape));
        let view = ViewArrayWrapper::new(tool.take_value().unwrap());
        ViewTool {
            tool,
            gradient: zeros,
            value: view,
        }
    }
}

impl<A, T> ViewTool<A, T> {
    pub fn then<F, TA>(self, f: F) -> ViewTool<TA, T>
    where
        F: Fn(A) -> TA,
    {
        ViewTool {
            value: (&f)(self.value),
            gradient: f(self.gradient),
            tool: self.tool,
        }
    }

    pub fn view_forward<'a>(&'a mut self) -> &'a <A as ViewForward<'a>>::Out
    where
        A: ViewForward<'a>,
    {
        self.value.forward()
    }

    pub fn view_backward<'a>(&'a mut self) -> &'a mut <A as ViewBackward<'a>>::Out
    where
        A: ViewBackward<'a>,
    {
        self.gradient.backward()
    }
}

// IMPL Forward
impl<'a, A, T, Out> Forward<'a> for ViewTool<A, T>
where
    A: ViewForward<'a, Out = Out>,
{
    type Out = Out;

    fn forward(&'a mut self) -> &Self::Out {
        self.view_forward()
    }
}
