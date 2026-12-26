use crate::{LossFn, NDArrayGetShape, TolenarErr};
use ndarray::{Array, ArrayBase, Dim, Dimension, IntoNdProducer, RawData, Zip};
use num_traits::Float;

pub struct CELoss {
    batch_size: usize,
}

impl CELoss {
    pub fn new(batch_size: usize) -> CELoss {
        Self { batch_size }
    }
}

impl<ReprL, ReprP, ReprG, F, D>
    LossFn<ArrayBase<ReprL, Dim<D>, F>, ArrayBase<ReprP, Dim<D>, F>, ArrayBase<ReprG, Dim<D>, F>>
    for CELoss
where
    F: Float,
    Dim<D>: Dimension,
    ReprL: RawData<Elem = F>,
    ReprP: RawData<Elem = F>,
    ReprG: RawData<Elem = F>,
    for<'a> &'a ArrayBase<ReprL, Dim<D>, F>: IntoNdProducer<Dim = Dim<D>, Item = &'a F>,
    for<'a> &'a ArrayBase<ReprP, Dim<D>, F>: IntoNdProducer<Dim = Dim<D>, Item = &'a F>,
    for<'a> &'a ArrayBase<ReprG, Dim<D>, F>: IntoNdProducer<Dim = Dim<D>, Item = &'a F>,
{
    type BackwardOutput = Array<F, Dim<D>>;
    type ForwardOutput = F;
    fn forward(
        &self,
        label: &ArrayBase<ReprL, Dim<D>, F>,
        pred: &ArrayBase<ReprP, Dim<D>, F>,
    ) -> Result<Self::ForwardOutput, TolenarErr> {
        cross_entropy_loss(label, pred, self.batch_size)
    }

    fn backward(
        &self,
        label: &ArrayBase<ReprL, Dim<D>, F>,
        pred: &ArrayBase<ReprP, Dim<D>, F>,
        gradient: &ArrayBase<ReprG, Dim<D>, F>,
    ) -> Result<Self::BackwardOutput, TolenarErr> {
        cross_entropy_loss_backward(label, pred, self.batch_size, gradient)
    }
}

/// # cross_entropy_loss
/// Accepts `label` in the form of a one-hot tensor and `prob` (prediction probability) in the form of probabilities.
/// The sum of the cross entropy loss will be divided by the `batch_size`.
///
/// formula:
/// ```md
/// eps = 1e-7
/// cel(label, prob) = sum(-label * ln(prob + eps)) / batch_size
/// ```
pub fn cross_entropy_loss<'a, L, P, D, F>(
    label: &'a L,
    prob: &'a P,
    batch_size: usize,
) -> Result<F, TolenarErr>
where
    F: 'a + Float,
    // for<'f> &'f F: Add<F, Output = F>,
    Dim<D>: Dimension,
    &'a L: IntoNdProducer<Dim = Dim<D>, Item = &'a F>,
    &'a P: IntoNdProducer<Dim = Dim<D>, Item = &'a F>,
    L: NDArrayGetShape,
    P: NDArrayGetShape,
{
    cel_check("cross_entropy_loss", label, prob, batch_size)?;

    let epsilon = F::from(1e-7).ok_or(TolenarErr::Loss(String::from(
        "cross_entropy_loss. failed to cast usize to F",
    )))?;

    Ok(-Zip::from(label)
        .and(prob)
        .map_collect(|l, p| *l * (*p + epsilon).ln())
        .sum()
        / F::from(batch_size).ok_or(TolenarErr::Loss(String::from(
            "cross_entropy_loss. failed to cast usize to F",
        )))?)
}

/// # cross_entropy_loss_backward
/// Accepts `label` in the form of a one-hot tensor and `prob` (prediction probability) in the form of probabilities.
/// The sum of the `cross entropy loss` will be divided by the `batch_size` within `cross_entropy_loss`.
///
/// formula:
/// ```md
/// eps = 1e-7
/// cel(label, prob) = sum(-label * ln(prob + eps)) / batch_size
///
/// d_cel(label, prob)/d_prob = -label / ((prob + eps) * batch_size)
/// d_L(label, prob)/d_prob = -(label * gradient) / ((prob + eps) * batch_size)
/// ```
pub fn cross_entropy_loss_backward<'a, L, P, G, D, F>(
    label: &'a L,
    prob: &'a P,
    batch_size: usize,
    gradient: &'a G,
) -> Result<Array<F, Dim<D>>, TolenarErr>
where
    F: 'a,
    Dim<D>: Dimension,
    &'a L: IntoNdProducer<Dim = Dim<D>, Item = &'a F>,
    &'a P: IntoNdProducer<Dim = Dim<D>, Item = &'a F>,
    &'a G: IntoNdProducer<Dim = Dim<D>, Item = &'a F>,
    F: Float,
    L: NDArrayGetShape,
    P: NDArrayGetShape,
{
    cel_check("cross_entropy_loss_backward", label, prob, batch_size)?;

    let epsilon = F::from(1e-7).ok_or(TolenarErr::Loss(String::from(
        "cross_entropy_loss_backward. failed to cast usize to F",
    )))?;

    let n = F::from(batch_size).ok_or(TolenarErr::Loss(String::from(
        "cross_entropy_loss_backward. failed to cast usize to F",
    )))?;

    Ok(Zip::from(label)
        .and(prob)
        .and(gradient)
        .map_collect(|l, p, g| -((*l * *g) / ((*p + epsilon) * n))))
}

/// # softmax_cross_entropy_loss_backward
/// Accepts `label` in the form of a one-hot tensor and `prob` (prediction probability) in the form of probabilities.
/// The sum of the `cross entropy loss` will be divided by the `batch_size` within `cross_entropy_loss`.
///
/// `softmax_cross_entropy_loss_backward` combining the softmax derivative formula and cross entropy loss,
/// the gradient produced by this function is the softmax gradient directly.
///
/// formula:
/// ```md
/// eps = 1e-7
/// cel(label, prob) = sum(-label * ln(prob + eps)) / batch_size
///
/// d_cel(label, prob)/d_logit = (prob - label) / batch_size
/// d_L(label, prob)/d_logit = ((prob - label) / batch_size) * gradient
/// ```
///
/// Note: Epsilon is not included in the derivative formula because it will interfere with the derivative expression of the cross entropy loss + softmax formula which is `softmax - label`.
/// Considering that epsilon is very small (1e-7), it is approximately omitted.
pub fn softmax_cross_entropy_loss_backward<'a, L, P, G, D, F>(
    label: &'a L,
    prob: &'a P,
    batch_size: usize,
    gradient: &'a G,
) -> Result<Array<F, Dim<D>>, TolenarErr>
where
    F: 'a + Float,
    Dim<D>: Dimension,
    &'a L: IntoNdProducer<Dim = Dim<D>, Item = &'a F>,
    &'a P: IntoNdProducer<Dim = Dim<D>, Item = &'a F>,
    &'a G: IntoNdProducer<Dim = Dim<D>, Item = &'a F>,
    L: NDArrayGetShape,
    P: NDArrayGetShape,
{
    cel_check(
        "softmax_cross_entropy_loss_backward",
        label,
        prob,
        batch_size,
    )?;

    let n = F::from(batch_size).ok_or(TolenarErr::Loss(String::from(
        "softmax_cross_entropy_loss_backward. failed to cast usize to F",
    )))?;

    Ok(Zip::from(prob)
        .and(label)
        .and(gradient)
        .map_collect(|p, l, g| ((*p - *l) / n) * *g))
}

/// # cel_check (Cross Entropy Loss Check)
/// local function which is useful for performing general validation on cross entropy loss.
///
/// Checks include:
/// - batch_size != 0
/// - label_shape == pred_shape
fn cel_check<L, P>(fn_name: &str, label: &L, pred: &P, batch_size: usize) -> Result<(), TolenarErr>
where
    L: NDArrayGetShape,
    P: NDArrayGetShape,
{
    if batch_size == 0 {
        return Err(TolenarErr::Loss(format!(
            "{}. batch_size must be > 0",
            fn_name
        )));
    }

    if label.get_shape() != pred.get_shape() {
        return Err(TolenarErr::Loss(format!(
            "{}. label shape {:?} != pred shape {:?}",
            fn_name,
            label.get_shape(),
            pred.get_shape()
        )));
    }

    Ok(())
}
