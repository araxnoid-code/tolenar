use std::ops::{Add, Div, Neg};

use ndarray::{Array, ArrayRef, Dim, Dimension, IntoNdProducer, RemoveAxis, Zip};
use num_traits::Float;

use crate::{TolenarErr, softmax};

/// # cross_entropy_loss
/// Accepts `label` in the form of a one-hot tensor and `pred_prob` (prediction probability) in the form of probabilities.
/// The sum of the cross entropy loss will be divided by the `batch_size`.
///
/// formula:
/// ```md
/// eps = 1e-7
/// batch_cel(label, pred_prop) = sum(-label * ln(pred_prop + eps)) / batch_size
/// ```
pub fn cross_entropy_loss<'a, L, P, D, F>(
    label: &'a L,
    pred_prob: &'a P,
    batch_size: usize,
) -> Result<F, TolenarErr>
where
    F: 'a + Float,
    for<'f> &'f F: Neg<Output = F> + Add<F, Output = F>,
    Dim<D>: Dimension,
    &'a L: IntoNdProducer<Dim = Dim<D>, Item = &'a F>,
    &'a P: IntoNdProducer<Dim = Dim<D>, Item = &'a F>,
{
    let epsilon = F::from(1e-7).ok_or(TolenarErr::Loss(String::from(
        "cross_entropy_loss. failed to cast usize to F",
    )))?;

    Ok(Zip::from(label)
        .and(pred_prob)
        .map_collect(|l, p| -l * (p + epsilon).ln())
        .sum()
        / F::from(batch_size).ok_or(TolenarErr::Loss(String::from(
            "batch_cross_entropy_loss. failed to cast usize to F",
        )))?)
}

/// # softmax_cross_entropy_loss
/// Accepts `label` in the form of a one-hot tensor and `logit`.
/// The sum of the cross entropy loss will be divided by the `batch_size`.
///
/// formula:
/// ```md
/// eps = 1e-7
/// batch_cel(label, logit) = sum(-label * ln(softmax(logit) + eps)) / batch_size
/// ```
pub fn softmax_cross_entropy_loss<'a, L, D, F>(
    label: &'a L,
    logit: &ArrayRef<F, Dim<D>>,
    axis: usize,
    batch_size: usize,
) -> Result<F, TolenarErr>
where
    F: 'static + Float,
    for<'f> &'f F: Neg<Output = F> + Add<F, Output = F>,
    Dim<D>: Dimension + RemoveAxis,
    &'a L: IntoNdProducer<Dim = Dim<D>, Item = &'a F>,
    Array<F, Dim<D>>: Div<
            Array<F, <<Dim<D> as Dimension>::Smaller as Dimension>::Larger>,
            Output = Array<F, Dim<D>>,
        >,
{
    let epsilon = F::from(1e-7).ok_or(TolenarErr::Loss(String::from(
        "cross_entropy_loss. failed to cast usize to F",
    )))?;

    let prop = softmax(logit, axis);

    Ok(Zip::from(label)
        .and(&prop)
        .map_collect(|l, p| -l * (p + epsilon).ln())
        .sum()
        / F::from(batch_size).ok_or(TolenarErr::Loss(String::from(
            "batch_cross_entropy_loss. failed to cast usize to F",
        )))?)
}
