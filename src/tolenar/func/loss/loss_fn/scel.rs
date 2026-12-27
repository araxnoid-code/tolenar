use std::ops::{Deref, Div};

use ndarray::{Array, ArrayRef, Dim, Dimension, IntoNdProducer, RemoveAxis};
use num_traits::Float;

use crate::{
    LossFnBackward, LossFnForward, LossFnState, NDArrayGetShape, TolenarErr, cross_entropy_loss,
    softmax, softmax_cross_entropy_loss_backward,
};

pub struct SCELoss<Arr> {
    axis: usize,
    batch_size: usize,
    softmax: Option<Arr>,
}

impl<Arr> SCELoss<Arr> {
    pub fn new(axis: usize, batch_size: usize) -> SCELoss<Arr> {
        Self {
            axis,
            batch_size,
            softmax: None,
        }
    }

    pub fn new_with_softmax_state(axis: usize, batch_size: usize, softmax: Arr) -> SCELoss<Arr> {
        Self {
            axis,
            batch_size,
            softmax: Some(softmax),
        }
    }
}

impl<L, P, F, D> LossFnForward<L, P> for SCELoss<Array<F, Dim<D>>>
where
    F: Float + 'static,
    Dim<D>: Dimension + RemoveAxis,
    P: Deref<Target = ArrayRef<F, Dim<D>>>,
    Array<F, Dim<D>>: Div<
            Array<F, <<Dim<D> as Dimension>::Smaller as Dimension>::Larger>,
            Output = Array<F, Dim<D>>,
        >,
    for<'a> &'a L: IntoNdProducer<Dim = Dim<D>, Item = &'a F>,
    L: NDArrayGetShape,
{
    type Output = F;

    fn forward(&mut self, label: &L, logit: &P) -> Result<Self::Output, TolenarErr> {
        let softmax = softmax(logit, self.axis);
        let loss =
            cross_entropy_loss::<_, Array<F, Dim<D>>, _, _>(label, &softmax, self.batch_size);
        self.softmax = Some(softmax);
        loss
    }
}

impl<L, P, G, Arr, F, D> LossFnBackward<L, P, G> for SCELoss<Arr>
where
    F: Float,
    Dim<D>: Dimension,
    for<'a> &'a L: IntoNdProducer<Dim = Dim<D>, Item = &'a F>,
    for<'a> &'a Arr: IntoNdProducer<Dim = Dim<D>, Item = &'a F>,
    for<'a> &'a G: IntoNdProducer<Dim = Dim<D>, Item = &'a F>,
    L: NDArrayGetShape,
    Arr: NDArrayGetShape,
{
    type Output = Array<F, Dim<D>>;

    fn backward(&self, label: &L, _: &P, gradient: &G) -> Result<Self::Output, TolenarErr> {
        let softmax = self.softmax.as_ref().ok_or(TolenarErr::Loss(String::from(
            "MLP::loss_layer_backward. softmax is None while backward phase",
        )))?;
        softmax_cross_entropy_loss_backward(label, softmax, self.batch_size, gradient)
    }
}

impl<S> LossFnState<S> for SCELoss<S> {}
