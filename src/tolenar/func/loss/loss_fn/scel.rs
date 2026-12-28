use crate::{
    LossFnBackward, LossFnForward, LossFnState, NDArrayGetShape, TolenarErr, cross_entropy_loss,
    softmax, softmax_cross_entropy_loss_backward,
};
use ndarray::{Array, ArrayRef, Dim, Dimension, IntoNdProducer, RemoveAxis};
use num_traits::Float;
use std::ops::{Deref, Div};

/// # SCELoss (Softmax Cross Entropy Loss)
/// ### Initialization
/// Uses `softmax` and `cross_entropy_loss` when forward and `softmax_cross_entropy_loss_backward` when backward.\
/// Requires usize as `axis`.
/// recommended use:
/// ```rs
/// SCELoss::new(1) // 1: axis
/// ```
///
/// struct that implements `LossFnForward`, using the `softmax` and `cross_entropy_loss` function in the forward method.\
/// `cross_entropy_loss` does not perform softmax and accepts probabilities,\
/// Loss will immediately run softmax when using this struct,\
/// make sure there is no use of softmax activation in the previous layer to avoid softmax being used twice.
/// ```md
/// batch_size = obtained from the first index of the input shape
/// prob = softmax(logit)
/// cel(label, prob) = sum(-label * ln(prob + eps)) / batch_size
/// ```
///
/// struct that implements `LossFnBackward`, using the `softmax_cross_entropy_loss_backward` function in the backward method.
/// ```md
/// batch_size = obtained from the first index of the input shape
/// d_cel(label, prob)/d_logit = (prob - label) / batch_size
/// d_L/d_logit = ((prob - label) / batch_size) * gradient
/// ```
/// the resulting gradient is the gradient against the logit `d_L/d_logit`
///
/// This struct stores state (in the form of the results of function operations used for backward), `LossFnState` is implemented as a marker for this state.
pub struct SCELoss<Arr> {
    axis: usize,
    softmax: Option<Arr>,
}

impl<Arr> SCELoss<Arr> {
    /// Requires usize as `axis`.
    /// ```rs
    /// SCELoss::new(1) // 1: axis
    /// ```
    /// `batch_size` digunakan oleh cross_entropy_loss
    pub fn new(axis: usize) -> SCELoss<Arr> {
        Self {
            axis,
            softmax: None,
        }
    }

    /// Initialize `SCELoss` with initial softmax.
    pub fn new_with_softmax_state(axis: usize, softmax: Arr) -> SCELoss<Arr> {
        Self {
            axis,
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

    /// using the `softmax` and `cross_entropy_loss` function
    /// ```md
    /// batch_size = obtained from the first index of the input shape
    /// prob = softmax(logit)
    /// cel(label, prob) = sum(-label * ln(prob + eps)) / batch_size
    /// ```
    /// Loss will immediately run softmax when using this struct,\
    /// make sure there is no use of softmax activation in the previous layer to avoid softmax being used twice.
    fn forward(&mut self, label: &L, logit: &P) -> Result<Self::Output, TolenarErr> {
        let softmax = softmax(logit, self.axis);
        let loss = cross_entropy_loss::<_, Array<F, Dim<D>>, _, _>(label, &softmax);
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

    /// using the `softmax_cross_entropy_loss_backward` function
    /// ```md
    /// batch_size = obtained from the first index of the input shape
    /// d_cel(label, prob)/d_logit = (prob - label) / batch_size
    /// d_L/d_logit = ((prob - label) / batch_size) * gradient
    /// ```
    /// the resulting gradient is the gradient against the logit `d_L/d_logit`
    fn backward(&self, label: &L, _: &P, gradient: &G) -> Result<Self::Output, TolenarErr> {
        let softmax = self.softmax.as_ref().ok_or(TolenarErr::Loss(String::from(
            "MLP::loss_layer_backward. softmax is None while backward phase",
        )))?;
        softmax_cross_entropy_loss_backward(label, softmax, gradient)
    }
}

/// This struct stores state (in the form of the results of function operations used for backward), `LossFnState` is implemented as a marker for this state.
impl<S> LossFnState<S> for SCELoss<S> {}
