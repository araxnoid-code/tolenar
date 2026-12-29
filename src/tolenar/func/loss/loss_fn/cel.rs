use crate::{
    LossFnBackward, LossFnForward, LossFnState, NDArrayGetShape, TolenarErr, cross_entropy_loss,
    cross_entropy_loss_backward,
};
use ndarray::{Array, Dim, Dimension, IntoNdProducer};
use num_traits::Float;

/// # CELoss (Cross Entropy Loss)
/// ### Initialization
/// Using the `cross_entropy_loss` function when forward and `cross_entropy_loss_backward` when backward.
///
/// struct that implements `LossFnForward`, using the `cross_entropy_loss` function in the forward method.\
/// `cross_entropy_loss` does not perform softmax and accepts probabilities,\
/// make sure there is an output layer that has an activation function that changes logit to probability (softmax).
/// ```md
/// eps = 1e-7
/// batch_size = obtained from the first index of the input shape
/// cel(label, prob) = sum(-label * ln(prob + eps)) / batch_size
/// ```
///
/// struct that implements `LossFnBackward`, using the `cross_entropy_loss_backward` function in the backward method.
/// '''md
/// eps = 1e-7
/// batch_size = obtained from the first index of the input shape
/// d_cel(label, prob)/d_prob = -label / ((prob + eps) * batch_size)
/// d_L/d_prob = -(label * gradient) / ((prob + eps) * batch_size)
/// '''
///
/// This struct stores state (in the form of the results of function operations used for backward), `LossFnState` is implemented as a marker for this state.
pub struct CELoss;

impl CELoss {
    /// Initializes itself
    pub fn new() -> CELoss {
        Self
    }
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

    /// using the `cross_entropy_loss` function
    /// ```md
    /// eps = 1e-7
    /// batch_size = obtained from the first index of the input shape
    /// cel(label, prob) = sum(-label * ln(prob + eps)) / batch_size
    /// ```
    fn forward(&mut self, label: &L, prob: &P) -> Result<Self::Output, TolenarErr> {
        cross_entropy_loss(label, prob)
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

    /// using the `cross_entropy_loss_backward` function
    /// ```md
    /// eps = 1e-7
    /// batch_size = obtained from the first index of the input shape
    /// d_cel(label, prob)/d_prob = -label / ((prob + eps) * batch_size)
    /// d_L/d_prob = -(label * gradient) / ((prob + eps) * batch_size)
    /// ```
    fn backward(&self, label: &L, prob: &P, gradient: &G) -> Result<Self::Output, TolenarErr> {
        cross_entropy_loss_backward(label, prob, gradient)
    }
}

/// Just as a marker.
impl<S> LossFnState<S> for CELoss {}
