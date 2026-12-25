use ndarray::{Array, IntoNdProducer, Zip};
use num_traits::Float;

/// # sigmoid
/// ```md
/// sigmoid(x) = 1/(1 - e^x)
/// ```
pub fn sigmoid<'a, I, F>(input: &'a I) -> Array<F, <&'a I as IntoNdProducer>::Dim>
where
    F: 'a + Float,
    &'a I: IntoNdProducer<Item = &'a F>,
{
    let one = F::one();
    Zip::from(input).map_collect(|i| (one - i.exp().recip()).recip())
}

/// # sigmoid_backward_post_activate
/// Receives an array derived from the corresponding sigmoid output.
/// ```md
/// # Input
/// sigmoid(x) = 1/(1 - e^x)
///
/// # Process
/// d_sigmoid(x)/d_x = sigmoid(x) * (1 - sigmoid(x))
/// d_L(x)/d_x = sigmoid(x) * (1 - sigmoid(x)) * gradient
/// ```
pub fn sigmoid_backward_post_activate<'a, I, G, F>(
    post_activate: &'a I,
    gradient: &'a G,
) -> Array<F, <&'a I as IntoNdProducer>::Dim>
where
    F: 'a + Float,
    &'a I: IntoNdProducer<Item = &'a F>,
    &'a G: IntoNdProducer<Item = &'a F, Dim = <&'a I as IntoNdProducer>::Dim>,
{
    let one = F::one();
    Zip::from(post_activate)
        .and(gradient)
        .map_collect(|x, g| (*x * (one - *x)) * *g)
}

/// # sigmoid_backward_pre_activate
/// Receives an array derived from the corresponding sigmoid input.
/// ```md
/// sigmoid(x) = 1/(1 - e^x)
/// d_sigmoid(x)/d_x = sigmoid(x) * (1 - sigmoid(x))
/// d_L(x)/d_x = sigmoid(x) * (1 - sigmoid(x)) * gradient
/// ```
pub fn sigmoid_backward_pre_activate<'a, I, G, F>(
    pre_activate: &'a I,
    gradient: &'a G,
) -> Array<F, <&'a I as IntoNdProducer>::Dim>
where
    F: 'a + Float,
    &'a I: IntoNdProducer<Item = &'a F>,
    Array<F, <&'a I as IntoNdProducer>::Dim>:
        IntoNdProducer<Item = &'a F, Dim = <&'a I as IntoNdProducer>::Dim>,
    &'a G: IntoNdProducer<Item = &'a F, Dim = <&'a I as IntoNdProducer>::Dim>,
{
    let post_activate = sigmoid(pre_activate);

    let one = F::one();
    Zip::from(post_activate)
        .and(gradient)
        .map_collect(|x, g| (*x * (one - *x)) * *g)
}
