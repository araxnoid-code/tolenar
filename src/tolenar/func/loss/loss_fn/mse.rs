use crate::{LossFnBackward, LossFnForward, LossFnState, TolenarErr, mse, mse_backward};
use ndarray::{Array, ArrayBase, Dim, Dimension, IntoNdProducer, RawData};
use num_traits::Float;

/// # MSE (Mean Squered Error) Loss
/// struct that implements `LossFnForward`, using the `mse` function in the forward method.
/// ```md
/// mse(label, pred) = 1/n * sum((label - pred)^2)
/// ```
///
/// struct that implements `LossFnBackward`, using the `mse_backward` function in the backward method.
/// '''md
/// d_mse(label, pred)/d_pred = -2(label - pred)/n
/// d_L/d_pred = -2(label - pred)/n * gradient
/// '''
///
/// struct that implements `LossFnState`, MSELoss does not have a state so it is only a marker.
pub struct MSELoss;

impl MSELoss {
    /// Initializes itself
    pub fn new() -> Self {
        Self
    }
}

impl<ReprL, ReprP, D, F> LossFnForward<ArrayBase<ReprL, Dim<D>, F>, ArrayBase<ReprP, Dim<D>, F>>
    for MSELoss
where
    F: Float,
    Dim<D>: Dimension,
    ReprL: RawData<Elem = F>,
    ReprP: RawData<Elem = F>,
    for<'a> &'a ArrayBase<ReprL, Dim<D>, F>: IntoNdProducer<Dim = Dim<D>, Item = &'a F>,
    for<'a> &'a ArrayBase<ReprP, Dim<D>, F>: IntoNdProducer<Dim = Dim<D>, Item = &'a F>,
{
    type Output = F;

    /// using the `mse` function
    /// ```md
    /// mse(label, pred) = 1/n * sum((label - pred)^2)
    /// ```
    fn forward(
        &mut self,
        label: &ArrayBase<ReprL, Dim<D>, F>,
        pred: &ArrayBase<ReprP, Dim<D>, F>,
    ) -> Result<Self::Output, TolenarErr> {
        mse(label, pred)
    }
}

impl<ReprL, ReprP, ReprG, D, F>
    LossFnBackward<
        ArrayBase<ReprL, Dim<D>, F>,
        ArrayBase<ReprP, Dim<D>, F>,
        ArrayBase<ReprG, Dim<D>, F>,
    > for MSELoss
where
    ReprL: RawData<Elem = F>,
    ReprP: RawData<Elem = F>,
    ReprG: RawData<Elem = F>,
    F: Float,
    Dim<D>: Dimension,
    for<'a> &'a ArrayBase<ReprL, Dim<D>, F>: IntoNdProducer<Dim = Dim<D>, Item = &'a F>,
    for<'a> &'a ArrayBase<ReprP, Dim<D>, F>: IntoNdProducer<Dim = Dim<D>, Item = &'a F>,
    for<'a> &'a ArrayBase<ReprG, Dim<D>, F>: IntoNdProducer<Dim = Dim<D>, Item = &'a F>,
{
    type Output = Array<F, Dim<D>>;

    /// using the `mse_backward` function
    /// ```md
    /// d_mse(label, pred)/d_pred = -2(label - pred)/n
    /// d_L/d_pred = -2(label - pred)/n * gradient
    /// ```
    fn backward(
        &self,
        label: &ArrayBase<ReprL, Dim<D>, F>,
        pred: &ArrayBase<ReprP, Dim<D>, F>,
        gradient: &ArrayBase<ReprG, Dim<D>, F>,
    ) -> Result<Self::Output, TolenarErr> {
        mse_backward(label, pred, gradient)
    }
}

/// Just as a marker.
impl<S> LossFnState<S> for MSELoss {}
