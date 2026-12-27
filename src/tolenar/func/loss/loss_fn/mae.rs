use crate::{LossFnBackward, LossFnForward, LossFnState, TolenarErr, mae, mae_backward};
use ndarray::{Array, ArrayBase, Dim, Dimension, IntoNdProducer, RawData};
use num_traits::Float;

/// # MAE (Mean Absolute Error) Loss
/// struct that implements `LossFnForward`, using the `mae` function in the forward method.
/// ```md
/// mae(label, pred) = 1/n * sum(|label - pred|)
/// ```
///
/// struct that implements `LossFnBackward`, using the `mae_backward` function in the backward method.
/// ``` md
/// d_mae(pred, label)/d_pred = -sign(label - pred)/n
/// d_L/d_pred = -sign(label - pred)/n * gradient
/// ```
///
/// struct that implements `LossFnState`, MAELoss does not have a state so it is only a marker.
pub struct MAELoss;

impl MAELoss {
    /// Initializes itself
    pub fn new() -> Self {
        Self
    }
}

impl<ReprL, ReprP, D, F> LossFnForward<ArrayBase<ReprL, Dim<D>, F>, ArrayBase<ReprP, Dim<D>, F>>
    for MAELoss
where
    F: Float,
    Dim<D>: Dimension,
    ReprL: RawData<Elem = F>,
    ReprP: RawData<Elem = F>,
    for<'a> &'a ArrayBase<ReprL, Dim<D>, F>: IntoNdProducer<Dim = Dim<D>, Item = &'a F>,
    for<'a> &'a ArrayBase<ReprP, Dim<D>, F>: IntoNdProducer<Dim = Dim<D>, Item = &'a F>,
{
    type Output = F;

    /// using the `mae` function
    /// ```md
    /// mae(label, pred) = 1/n * sum(|label - pred|)
    /// ```
    fn forward(
        &mut self,
        label: &ArrayBase<ReprL, Dim<D>, F>,
        pred: &ArrayBase<ReprP, Dim<D>, F>,
    ) -> Result<Self::Output, TolenarErr> {
        mae(label, pred)
    }
}

impl<ReprL, ReprP, ReprG, D, F>
    LossFnBackward<
        ArrayBase<ReprL, Dim<D>, F>,
        ArrayBase<ReprP, Dim<D>, F>,
        ArrayBase<ReprG, Dim<D>, F>,
    > for MAELoss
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

    /// using the `mae_backward` function
    /// ``` md
    /// d_mae(pred, label)/d_pred = -sign(label - pred)/n
    /// d_L/d_pred = -sign(label - pred)/n * gradient
    /// ```
    fn backward(
        &self,
        label: &ArrayBase<ReprL, Dim<D>, F>,
        pred: &ArrayBase<ReprP, Dim<D>, F>,
        gradient: &ArrayBase<ReprG, Dim<D>, F>,
    ) -> Result<Self::Output, TolenarErr> {
        mae_backward(label, pred, gradient)
    }
}

/// Just as a marker.
impl<S> LossFnState<S> for MAELoss {}
