use std::ops::{Div, Mul, Sub};

use ndarray::{Array, ArrayRef, Axis, Dim, Dimension, IntoNdProducer, RemoveAxis, Zip};
use num_traits::Float;

/// # softmax
/// formula:
/// ```md
/// softmax(x) = e^x/sum(e^x)
/// ```
pub fn softmax<F, D>(input: &ArrayRef<F, Dim<D>>, axis: usize) -> Array<F, Dim<D>>
where
    F: Float + 'static,
    Dim<D>: Dimension + RemoveAxis,
    Array<F, Dim<D>>: Div<
            Array<F, <<Dim<D> as Dimension>::Smaller as Dimension>::Larger>,
            Output = Array<F, Dim<D>>,
        >,
{
    let exp = input.exp();
    let sum = exp.sum_axis(Axis(axis)).insert_axis(Axis(axis));
    exp / sum
}

/// # softmax_backward_post_activate
/// Receives an array derived from the corresponding softmax output.
///
/// formula:
/// ```md
/// # Input
/// s = softmax(x)
///
/// # Process
/// d_softmax(x_i)/d_x_j = s_i * (& - s_j), if i == j {& = 1} else if i != j {& = 0}
/// d_L/d_x = s * (gradient - sum(s * gradient))
/// ```
pub fn softmax_backward_post_activate<'a, I, G, F, D>(
    input: &'a I,
    gradient: &'a G,
    axis: usize,
) -> Array<F, Dim<D>>
where
    F: Float + 'a,
    Dim<D>: Dimension + RemoveAxis,
    &'a I: Mul<&'a G, Output = Array<F, Dim<D>>> + IntoNdProducer<Item = &'a F, Dim = Dim<D>>,
    &'a G: IntoNdProducer<Dim = Dim<D>, Item = &'a F>,
    for<'b> &'a F: Sub<&'b F, Output = F> + Mul<F, Output = F>,
{
    let sum = (input * gradient)
        .sum_axis(Axis(axis))
        .insert_axis(Axis(axis));

    Zip::from(input)
        .and(gradient)
        .and_broadcast(&sum)
        .map_collect(|i, g, s| i * (g - s))
}
