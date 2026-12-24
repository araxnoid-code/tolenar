use ndarray::{Array, IntoNdProducer, Zip};
use num_traits::Float;

pub fn sigmoid<'a, I, F>(input: &'a I) -> Array<F, <&'a I as IntoNdProducer>::Dim>
where
    F: 'a + Float,
    &'a I: IntoNdProducer<Item = &'a F>,
{
    let one = F::one();
    Zip::from(input).map_collect(|i| (one - i.exp().recip()).recip())
}
