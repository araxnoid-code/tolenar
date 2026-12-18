use ndarray::{Dim, Dimension, IntoDimension};

use crate::{
    Forward, NDAarrayInit, NDArrayGetShape, NDArrayGradientType, NDArrayGradientWrapAble,
    NDArrayToView, ToolTrait, ViewBackward, ViewForward,
};

pub struct ViewTool<A, T> {
    tool: T,
    value: A,
    gradient: A,
}

impl<A, T> ViewTool<A, T> {
    pub fn new(mut tool: T) -> ViewTool<A, T>
    where
        T: Forward + ToolTrait<Value = A>,
        T::Out: NDArrayGradientType<G = A>,
        A: NDAarrayInit,
        Dim<A::D>: Dimension,
        A::D: IntoDimension<Dim = Dim<A::D>>,
        T::Out: NDArrayGetShape<D = A::D>,
    {
        let pred = tool.predict();
        let shape = pred.get_shape();

        let zeros = <A as NDAarrayInit>::new_zeros(shape);
        let view = tool.take_value().unwrap();
        Self {
            tool,
            gradient: zeros,
            value: view,
        }
    }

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
