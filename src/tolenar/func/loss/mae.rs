use crate::{LossFn, TolenarErr};
use ndarray::{Array, ArrayBase, Dim, Dimension, IntoNdProducer, OwnedRepr, RawData, Zip};
use num_traits::Float;
use std::ops::Sub;

/// # MAE (Mean Absolute Error)
/// type that implements LossFn. Runs the `mae` function when forward and `mae_backward` when backward
/// formula
/// ```md
/// # Forward
/// mae(label, pred) = 1/n sum(|label - pred|)
///
/// # Backward
/// d_mae(pred, label)/d_pred = -sign(label - pred)/n
/// d_L/d_pred = -sign(label - pred)/n * gradient
/// ```
pub struct MAE;
impl<ReprL, ReprP, ReprG, F, D>
    LossFn<ArrayBase<ReprL, Dim<D>, F>, ArrayBase<ReprP, Dim<D>, F>, ArrayBase<ReprG, Dim<D>, F>>
    for MAE
where
    F: Float,
    D:,
    Dim<D>: Dimension,
    ReprL: RawData<Elem = F>,
    ReprP: RawData<Elem = F>,
    ReprG: RawData<Elem = F>,
    for<'a> &'a ArrayBase<ReprL, Dim<D>, F>: IntoNdProducer<Dim = Dim<D>, Item = &'a F>,
    for<'a> &'a ArrayBase<ReprP, Dim<D>, F>: IntoNdProducer<Dim = Dim<D>, Item = &'a F>,
    for<'a> &'a ArrayBase<ReprG, Dim<D>, F>: IntoNdProducer<Dim = Dim<D>, Item = &'a F>,
    for<'a> &'a F: Sub<&'a F, Output = F>,
{
    type ForwardOutput = F;
    type BackwardOutput = Array<F, Dim<D>>;

    /// Execute `mae` function
    /// ``` md
    /// mae(label, pred) = 1/n sum(|label - pred|)
    /// ```
    fn forward<'a>(
        &self,
        label: &'a ArrayBase<ReprL, Dim<D>, F>,
        pred: &'a ArrayBase<ReprP, Dim<D>, F>,
    ) -> Result<Self::ForwardOutput, TolenarErr> {
        mae(label, pred)
    }

    /// Execute the `mae_backward` function
    /// ``` md
    /// d_mae(pred, label)/d_pred = -sign(label - pred)/n
    /// d_L/d_pred = -sign(label - pred)/n * gradient
    /// ```
    fn backward<'a>(
        &self,
        label: &'a ArrayBase<ReprL, Dim<D>, F>,
        pred: &'a ArrayBase<ReprP, Dim<D>, F>,
        gradient: &'a ArrayBase<ReprG, Dim<D>, F>,
    ) -> Result<Self::BackwardOutput, TolenarErr> {
        mae_backward(label, pred, gradient)
    }
}

/// # MAE (Mean Absolute Error) function
/// ``` md
/// mae(label, pred) = 1/n sum(|label - pred|)
/// ```
pub fn mae<'a, ReprL, ReprP, F, D>(
    label: &'a ArrayBase<ReprL, Dim<D>, F>,
    pred: &'a ArrayBase<ReprP, Dim<D>, F>,
) -> Result<F, TolenarErr>
where
    F: Float,
    Dim<D>: Dimension,
    ReprL: RawData<Elem = F>,
    ReprP: RawData<Elem = F>,
    &'a ArrayBase<ReprL, Dim<D>, F>: IntoNdProducer<Dim = Dim<D>, Item = &'a F>,
    &'a ArrayBase<ReprP, Dim<D>, F>: IntoNdProducer<Dim = Dim<D>, Item = &'a F>,
    &'a F: Sub<&'a F, Output = F>,
{
    Ok(Zip::from(label)
        .and(pred)
        .map_collect(|label, pred| (label - pred).abs())
        .sum()
        / F::from(pred.len()).ok_or(TolenarErr::Loss(String::from(
            "mae. failed to cast usize to F",
        )))?)
}

/// # MAE (Mean Absolute Error) Backward function
/// ``` md
/// d_mae(pred, label)/d_pred = -sign(label - pred)/n
/// d_L/d_pred = -sign(label - pred)/n * gradient
/// ```
pub fn mae_backward<'a, ReprL, ReprP, ReprG, F, D>(
    label: &'a ArrayBase<ReprL, Dim<D>, F>,
    pred: &'a ArrayBase<ReprP, Dim<D>, F>,
    gradient: &'a ArrayBase<ReprG, Dim<D>, F>,
) -> Result<ArrayBase<OwnedRepr<F>, Dim<D>, F>, TolenarErr>
where
    ReprL: RawData<Elem = F>,
    ReprP: RawData<Elem = F>,
    ReprG: RawData<Elem = F>,
    F: Float,
    Dim<D>: Dimension,
    &'a ArrayBase<ReprL, Dim<D>, F>: IntoNdProducer<Dim = Dim<D>, Item = &'a F>,
    &'a ArrayBase<ReprP, Dim<D>, F>: IntoNdProducer<Dim = Dim<D>, Item = &'a F>,
    &'a ArrayBase<ReprG, Dim<D>, F>: IntoNdProducer<Dim = Dim<D>, Item = &'a F>,
    &'a F: Sub<&'a F, Output = F>,
{
    let n_recip = F::from(pred.len())
        .ok_or(TolenarErr::Loss(String::from(
            "mae. failed to cast usize to F",
        )))?
        .recip();

    Ok(Zip::from(label)
        .and(pred)
        .and(gradient)
        .map_collect(|label, pred, grad| {
            let sub = label - pred;
            if sub.is_zero() {
                sub
            } else {
                -sub.signum() * n_recip * *grad
            }
        }))
}
