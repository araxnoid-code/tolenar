use ndarray::{Dim, Dimension, IntoDimension};

use crate::{BlackType, Forward, NDArrayPemute};

pub struct PermuteTool<I, A, V> {
    input: I,
    axes: A,
    value: Option<V>,
}
// METHOD
impl<I, A> PermuteTool<I, A, BlackType> {
    pub fn new<'p, Out>(input: I, axes: A) -> PermuteTool<I, A, Out::Out<'p>>
    where
        I: Forward<'p, Out = Out>,
        Out: NDArrayPemute,
        A: IntoDimension<Dim = Dim<Out::D>>,
    {
        PermuteTool {
            input,
            axes,
            value: None,
        }
    }
}

// FORWARD
impl<'a, I, A, IOut> Forward<'a> for PermuteTool<I, A, IOut::Out<'a>>
where
    I: Forward<'a, Out = IOut>,
    IOut: NDArrayPemute,
    A: IntoDimension<Dim = Dim<IOut::D>> + Clone,
{
    type Out = IOut::Out<'a>;

    fn predict(&'a mut self) -> &'a Self::Out {
        let input = self.input.predict();
        let forward = input.permute(self.axes.clone());
        self.value = Some(forward);
        self.value.as_ref().unwrap()
    }
}
