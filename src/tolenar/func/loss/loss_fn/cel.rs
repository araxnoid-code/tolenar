use ndarray::{Array, Dim, Dimension, IntoNdProducer};
use num_traits::Float;

use crate::{
    LossFnBackward, LossFnForward, LossFnState, NDArrayGetShape, TolenarErr, cross_entropy_loss,
    cross_entropy_loss_backward,
};

pub struct CELoss {
    pub batch_size: usize,
}

impl<P, L, F, D> LossFnForward<L, P> for CELoss
where
    F: Float,
    Dim<D>: Dimension,
    for<'a> &'a L: IntoNdProducer<Dim = Dim<D>, Item = &'a F>,
    for<'a> &'a P: IntoNdProducer<Dim = Dim<D>, Item = &'a F>,
    L: NDArrayGetShape,
    P: NDArrayGetShape,
{
    type Output = F;
    fn forward(&mut self, label: &L, prob: &P) -> Result<Self::Output, TolenarErr> {
        cross_entropy_loss(label, prob, self.batch_size)
    }
}

impl<P, L, G, F, D> LossFnBackward<L, P, G> for CELoss
where
    F: Float,
    Dim<D>: Dimension,
    for<'a> &'a L: IntoNdProducer<Dim = Dim<D>, Item = &'a F>,
    for<'a> &'a P: IntoNdProducer<Dim = Dim<D>, Item = &'a F>,
    for<'a> &'a G: IntoNdProducer<Dim = Dim<D>, Item = &'a F>,
    L: NDArrayGetShape,
    P: NDArrayGetShape,
{
    type Output = Array<F, Dim<D>>;

    fn backward(&self, label: &L, prob: &P, gradient: &G) -> Result<Self::Output, TolenarErr> {
        cross_entropy_loss_backward(label, prob, self.batch_size, gradient)
    }
}

impl<S> LossFnState<S> for CELoss {}
