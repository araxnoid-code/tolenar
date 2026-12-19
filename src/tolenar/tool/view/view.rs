use std::ops::AddAssign;

use ndarray::{Dim, Dimension, IntoDimension};

use crate::{
    Backward, BlankType, Forward, NDAarrayInit, NDArrayGetShape, NDArrayGradientType,
    NDArrayViewMutOutput, NDArrayViewOutput, TakeArr, ToolTrait, ViewArrayWrapper, ViewBackward,
    ViewForward,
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
        A: NDAarrayInit + NDArrayViewMutOutput,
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

    pub fn view_backward<'a>(&'a mut self) -> &'a mut <A as ViewForward<'a>>::Out
    where
        A: ViewForward<'a>,
    {
        self.gradient.forward()
    }
}

// IMPL Forward
impl<'a, A, T, Out> Forward<'a> for ViewTool<A, T>
where
    A: ViewForward<'a, Out = Out>,
{
    type Out = Out;

    fn forward(&'a mut self) -> &'a Self::Out {
        self.view_forward()
    }
}

impl<A, T, Out, PrvGrad> Backward<'_, PrvGrad> for ViewTool<A, T>
where
    // Out: 'a,
    for<'a> A: ViewForward<'a, Out = Out> + TakeArr,
    for<'b> &'b mut Out: AddAssign<&'b PrvGrad>,
{
    fn backward(&mut self) {
        panic!()
    }

    fn backward_rec(&mut self, prev_grad: Option<PrvGrad>) {
        if let Some(prev_grad) = prev_grad {
            let mut grad_mut = self.gradient.forward();
            grad_mut.add_assign(&prev_grad);
            let take = self.gradient.take();
        }
    }
}
