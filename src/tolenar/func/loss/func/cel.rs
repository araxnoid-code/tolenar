use crate::{NDArrayGetShape, TolenarErr};
use ndarray::{Array, Dim, Dimension, IntoNdProducer, Zip};
use num_traits::Float;

/// # cross_entropy_loss
/// Accepts `label` in the form of a one-hot tensor and `prob` (prediction probability) in the form of probabilities.
/// The sum of the cross entropy loss will be divided by the `batch_size`.
///
/// formula:
/// ```md
/// eps = 1e-7
/// batch_size = obtained from the first index of the input shape
/// cel(label, prob) = sum(-label * ln(prob + eps)) / batch_size
/// ```
pub fn cross_entropy_loss<'a, L, P, D, F>(label: &'a L, prob: &'a P) -> Result<F, TolenarErr>
where
    F: 'a + Float,
    Dim<D>: Dimension,
    &'a L: IntoNdProducer<Dim = Dim<D>, Item = &'a F>,
    &'a P: IntoNdProducer<Dim = Dim<D>, Item = &'a F>,
    L: NDArrayGetShape,
    P: NDArrayGetShape,
{
    cel_check("cross_entropy_loss", label, prob)?;
    let shape = label.get_shape();
    let batch_size = if shape.len() == 1 {
        1usize
    } else {
        *shape.get(0).unwrap()
    };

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
/// batch_size = obtained from the first index of the input shape
/// d_cel(label, prob)/d_prob = -label / ((prob + eps) * batch_size)
/// d_L/d_prob = -(label * gradient) / ((prob + eps) * batch_size)
/// ```
pub fn cross_entropy_loss_backward<'a, L, P, G, D, F>(
    label: &'a L,
    prob: &'a P,
    gradient: &'a G,
) -> Result<Array<F, Dim<D>>, TolenarErr>
where
    F: Float + 'a,
    Dim<D>: Dimension,
    &'a L: IntoNdProducer<Dim = Dim<D>, Item = &'a F>,
    &'a P: IntoNdProducer<Dim = Dim<D>, Item = &'a F>,
    &'a G: IntoNdProducer<Dim = Dim<D>, Item = &'a F>,
    L: NDArrayGetShape,
    P: NDArrayGetShape,
{
    cel_check("cross_entropy_loss_backward", label, prob)?;
    let shape = label.get_shape();
    let batch_size = if shape.len() == 1 {
        1usize
    } else {
        *shape.get(0).unwrap()
    };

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
/// batch_size = obtained from the first index of the input shape
/// d_cel(label, prob)/d_logit = (prob - label) / batch_size
/// d_L/d_logit = ((prob - label) / batch_size) * gradient
/// ```
///
/// Note: Epsilon is not included in the derivative formula because it will interfere with the derivative expression of the cross entropy loss + softmax formula which is `softmax - label`.
/// Considering that epsilon is very small (1e-7), it is approximately omitted.
pub fn softmax_cross_entropy_loss_backward<'a, L, P, G, D, F>(
    label: &'a L,
    prob: &'a P,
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
    cel_check("softmax_cross_entropy_loss_backward", label, prob)?;

    let shape = label.get_shape();
    let batch_size = if shape.len() == 1 {
        1usize
    } else {
        *shape.get(0).unwrap()
    };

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
/// - length label_shape != 0
/// - length pred_shape != 0
/// - label_shape == pred_shape
fn cel_check<L, P>(fn_name: &str, label: &L, pred: &P) -> Result<(), TolenarErr>
where
    L: NDArrayGetShape,
    P: NDArrayGetShape,
{
    if label.get_shape().len() == 0 {
        return Err(TolenarErr::Loss(format!(
            "{}. length label_shape != 0",
            fn_name
        )));
    } else if pred.get_shape().len() == 0 {
        return Err(TolenarErr::Loss(format!(
            "{}. length pred_shape != 0",
            fn_name
        )));
    } else if label.get_shape() != pred.get_shape() {
        return Err(TolenarErr::Loss(format!(
            "{}. label shape {:?} != pred shape {:?}",
            fn_name,
            label.get_shape(),
            pred.get_shape()
        )));
    }

    Ok(())
}
