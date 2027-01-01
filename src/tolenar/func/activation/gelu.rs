use ndarray::{Array, Dim, Dimension, IntoNdProducer, StrideShape, Zip};
use num_traits::{Float, FromPrimitive};
use scirs2_special::erf;

use crate::{FloatPI, NDArrayGetShape, TolenarErr, TryShapeIntoDimType};

/// # Gelu (Gaussian Error Linear Unit)
/// ```md
/// Gelu(x) = x * cdf(x)
/// = (x/2) * (1 + erf(x/sqrt(2)))
///
/// NOTE:
/// cdf(x): cumulative distribution function of the standard normal distribution.
/// ```
pub fn gelu<'a, I, F>(input: &'a I) -> Result<Array<F, <&'a I as IntoNdProducer>::Dim>, TolenarErr>
where
    F: 'a + FromPrimitive + Float,
    &'a I: IntoNdProducer<Item = &'a F>,
{
    let one = F::one();
    let two = F::from(2).ok_or(TolenarErr::Activation(String::from(
        "gelu. failed to cast 2 to F",
    )))?;
    let two_recip = two.recip();
    let sqrt_recip = two.sqrt().recip();

    Ok(Zip::from(input).map_collect(|x| (*x * two_recip) * (one + erf(*x * sqrt_recip))))
}

/// # Gelu (Gaussian Error Linear Unit) with erf
/// Gives output (Gelu(x), erf(x/sqrt(2))).
/// ```md
/// Gelu(x) = x * cdf(x)
/// = (x/2) * (1 + erf(x/sqrt(2)))
///
/// NOTE:
/// cdf(x): cumulative distribution function of the standard normal distribution.
/// ```
pub fn gelu_with_erf_cache<'a, I, F, D>(
    input: &'a I,
) -> Result<(Array<F, Dim<D>>, Array<F, Dim<D>>), TolenarErr>
where
    Dim<D>: Dimension,
    F: 'a + FromPrimitive + Float,
    D: Into<StrideShape<Dim<D>>>,
    for<'u> &'u [usize]: TryShapeIntoDimType<D>,
    &'a I: IntoNdProducer<Item = &'a F, Dim = Dim<D>>,
    I: NDArrayGetShape,
{
    let one = F::one();
    let two = F::from(2).ok_or(TolenarErr::Activation(String::from(
        "gelu_with_erf_cache. failed to cast 2 to F",
    )))?;
    let two_recip = two.recip();
    let sqrt_recip = two.sqrt().recip();

    let input_shape = input.get_shape();

    let mut erf_vec = Vec::with_capacity(input_shape.iter().product());
    let gelu = Zip::from(input).map_collect(|x| {
        let erf_value = erf(*x * sqrt_recip);
        erf_vec.push(erf_value);
        (*x * two_recip) * (one + erf_value)
    });

    let erf_arr =
        Array::from_shape_vec(input_shape.try_shape_into_dim()?, erf_vec).map_err(|err| {
            TolenarErr::NDArrayShapeErr(
                format!("gelu_with_erf_cache. ndarray error. failed to create array (cache) erf with shape {:?}", input.get_shape()),
                err,
            )
        })?;

    Ok((gelu, erf_arr))
}

/// # Gelu Backward
/// ```md
/// d_Gelu(x)/d_x = cdf(x) + x * pdf(x)
/// = 1/2 * (1 + erf(x/sqrt(2))) + x/sqrt(2 * pi)e^(-(x^2)/2)
///
/// d_L(x)/d_x = [cdf(x) + x * pdf(x)] * gradient
/// = [1/2 * (1 + erf(x/sqrt(2))) + x/sqrt(2 * pi)e^(-(x^2)/2)] * gradient
///
/// NOTE:
/// cdf(x): cumulative distribution function of the standard normal distribution.
/// pdf(x): probability density function of the standard normal distribution.
/// ```
pub fn gelu_backward<'a, I, G, F>(
    input: &'a I,
    gradient: &'a G,
) -> Result<Array<F, <&'a I as IntoNdProducer>::Dim>, TolenarErr>
where
    F: 'a + FromPrimitive + Float + FloatPI,
    &'a I: IntoNdProducer<Item = &'a F>,
    &'a G: IntoNdProducer<Dim = <&'a I as IntoNdProducer>::Dim, Item = &'a F>,
{
    let one = F::one();
    let two = F::from(2).ok_or(TolenarErr::Activation(String::from(
        "gelu_backward. failed to cast 2 to F",
    )))?;
    let two_recip = two.recip();
    let sqrt_recip = two.sqrt().recip();

    let pi2_sqrt_recip = (F::pi() * two).sqrt().recip();

    Ok(Zip::from(input).and(gradient).map_collect(|x, g| {
        let x = *x;
        (two_recip * (one + erf(x * sqrt_recip))
            + (x * pi2_sqrt_recip) * (-(x * x) * two_recip).exp())
            * *g
    }))
}

/// # Gelu Backward With erf
/// Get erf(x/sqrt(2)) from parameters
/// ```md
/// erf = erf(x/sqrt(2)) = from paramaters
/// d_Gelu(x)/d_x = cdf(x) + x * pdf(x)
/// = 1/2 * (1 + erf) + x/sqrt(2 * pi)e^(-(x^2)/2)
///
/// d_L(x)/d_x = [cdf(x) + x * pdf(x)] * gradient
/// = [1/2 * (1 + erf) + x/sqrt(2 * pi)e^(-(x^2)/2)] * gradient
///
/// NOTE:
/// cdf(x): cumulative distribution function of the standard normal distribution.
/// pdf(x): probability density function of the standard normal distribution.
/// ```
pub fn gelu_backward_with_erf_cache<'a, I, E, G, F>(
    input: &'a I,
    erf: &'a E,
    gradient: &'a G,
) -> Result<Array<F, <&'a I as IntoNdProducer>::Dim>, TolenarErr>
where
    F: 'a + FromPrimitive + Float + FloatPI,
    &'a I: IntoNdProducer<Item = &'a F>,
    &'a E: IntoNdProducer<Dim = <&'a I as IntoNdProducer>::Dim, Item = &'a F>,
    &'a G: IntoNdProducer<Dim = <&'a I as IntoNdProducer>::Dim, Item = &'a F>,
{
    let one = F::one();
    let two = F::from(2).ok_or(TolenarErr::Activation(String::from(
        "gelu_backward_with_erf. failed to cast 2 to F",
    )))?;
    let two_recip = two.recip();
    let pi2_sqrt_recip = (F::pi() * two).sqrt().recip();

    Ok(Zip::from(input)
        .and(erf)
        .and(gradient)
        .map_collect(|x, e, g| {
            let x = *x;
            (two_recip * (one + *e) + (x * pi2_sqrt_recip) * (-(x * x) * two_recip).exp()) * *g
        }))
}
