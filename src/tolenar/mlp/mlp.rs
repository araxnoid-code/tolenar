use std::array;

use ndarray::{Array2, ArrayBase, ArrayRef, Dim, Dimension, OwnedRepr, RawData, linalg::Dot};
use ndarray_rand::{
    RandomExt,
    rand_distr::{self, Distribution, Normal, StandardNormal},
};
use num_traits::{Float, One};

pub struct MLP<F, const N: usize> {
    // INPUT
    pub input_size: (usize, usize),
    pub hidden_size: [(usize, usize); N],
    pub output_size: (usize, usize),

    // CONF
    // pub loss

    // WEIGHT
    pub input_weight: Array2<F>,
    pub input_bias: Array2<F>,
    pub hidden_weights: [Array2<F>; N],
    pub hidden_bias: [Array2<F>; N],
    pub output_weight: Array2<F>,
    pub output_bias: Array2<F>,
}

impl<F, const N: usize> MLP<F, N> {
    pub fn new(
        input_size: (usize, usize),
        hidden_size: [(usize, usize); N],
        output_size: (usize, usize),
    ) -> MLP<F, N>
    where
        F: Float,
        StandardNormal: Distribution<F>,
    {
        let std_dev = (F::one() + F::one()) / F::from(input_size.1).unwrap();
        let input_weight = Array2::random(
            (input_size.0, input_size.1),
            Normal::new(F::zero(), std_dev).unwrap(),
        );
        let input_bias = Array2::<F>::zeros([1, input_size.1]);

        let std_dev = (F::one() + F::one()) / F::from(output_size.1).unwrap();
        let output_weight = Array2::random(
            (output_size.0, output_size.1),
            Normal::new(F::zero(), std_dev).unwrap(),
        );
        let output_bias = Array2::<F>::zeros([1, output_size.1]);

        let hidden_weights: [Array2<F>; N] = array::from_fn(|i| {
            let size = hidden_size[i];
            let std_dev = (F::one() + F::one()) / F::from(size.1).unwrap();
            Array2::random((size.0, size.1), Normal::new(F::zero(), std_dev).unwrap())
        });
        let hidden_bias: [Array2<F>; N] = array::from_fn(|i| {
            let size = hidden_size[i];
            Array2::<F>::zeros([1, size.1])
        });

        Self {
            input_size,
            output_size,
            hidden_size,
            //
            input_weight,
            input_bias,
            hidden_weights,
            hidden_bias,
            output_weight,
            output_bias,
        }
    }

    pub fn predict<Repr>(&self, input: &ArrayBase<Repr, Dim<[usize; 2]>, F>) -> Array2<F>
    where
        Dim<[usize; 2]>: Dimension,
        Repr: RawData<Elem = F>,
        F: Clone + Float + 'static,
        ArrayBase<Repr, Dim<[usize; 2]>, F>: Dot<Array2<F>, Output = Array2<F>>,
    {
        let input_layer = input.dot(&self.input_weight) + &self.input_bias;
        let mut hidden_layer: Option<ArrayBase<OwnedRepr<F>, Dim<[usize; 2]>, F>> = None;
        for (weight, bias) in self.hidden_weights.iter().zip(self.hidden_bias.iter()) {
            if let Some(hidden) = &mut hidden_layer {
                *hidden = hidden.dot(weight) + bias;
            } else {
                hidden_layer = Some(input_layer.dot(weight) + bias);
            }
        }

        hidden_layer.unwrap().dot(&self.output_weight) + &self.output_bias
    }

    pub fn forward<Repr>(
        &self,
        input: &ArrayBase<Repr, Dim<[usize; 2]>, F>,
        label: &ArrayBase<Repr, Dim<[usize; 2]>, F>,
    ) -> (Array2<F>, Vec<Array2<F>>, Array2<F>)
    where
        Dim<[usize; 2]>: Dimension,
        Repr: RawData<Elem = F>,
        F: Clone + Float + 'static,
        ArrayBase<Repr, Dim<[usize; 2]>, F>: Dot<Array2<F>, Output = Array2<F>>,
    {
        let input_layer = input.dot(&self.input_weight) + &self.input_bias;
        let hidden_layer = self
            .hidden_weights
            .iter()
            .zip(&self.hidden_bias)
            .scan(&input_layer, |input, (weight, bias)| {
                Some(input.dot(weight) + bias)
            })
            .collect::<Vec<Array2<F>>>();
        let output_layer =
            hidden_layer.last().unwrap().dot(&self.output_weight) + &self.output_bias;

        (input_layer, hidden_layer, output_layer)
    }
}
