use ndarray::{Array, IntoNdProducer, Zip};
use num_traits::Float;

/// # Relu
/// ```md
/// relu(x) = max(x, 0)
/// ```
pub fn relu<'a, I, F>(input: &'a I) -> Array<F, <&'a I as IntoNdProducer>::Dim>
where
    F: Float + 'a,
    &'a I: IntoNdProducer<Item = &'a F>,
{
    let zero = F::zero();
    Zip::from(input).map_collect(|i| if *i < zero { zero } else { *i })
}

/// # Relu Backward
/// ```md
/// d_relu(x)/d_x = if x <= 0 { 0 } else { 1 }
/// d_L(x)/d_x = if x <= 0 { 0 } else { gradient }
/// ```
pub fn relu_backward<'a, I, G, F>(
    input: &'a I,
    gradient: &'a G,
) -> Array<F, <&'a I as IntoNdProducer>::Dim>
where
    F: Float + 'a,
    &'a I: IntoNdProducer<Item = &'a F>,
    &'a G: IntoNdProducer<Item = &'a F, Dim = <&'a I as IntoNdProducer>::Dim>,
{
    let zero = F::zero();
    Zip::from(input)
        .and(gradient)
        .map_collect(|i, g| if *i <= zero { zero } else { *g });
    Zip::from(input).map_collect(|i| if *i < zero { zero } else { *i })
}
