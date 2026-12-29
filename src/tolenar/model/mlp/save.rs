use std::fmt::Display;

use ndarray::Array2;
use serde::{Deserialize, Serialize};

use crate::{MLPActivationFn, MLPWeightInit};

/// # MLPParamsSaved
/// The struct that MLP uses to map each setting and parameter to serialization.
#[derive(Serialize, Deserialize)]
pub struct MLPParamsSaved<F>
where
    F: Serialize,
{
    // HEADER
    pub input_size: (usize, usize, MLPWeightInit, MLPActivationFn),
    pub hidden_size: Vec<(usize, usize, MLPWeightInit, MLPActivationFn)>,
    pub output_size: (usize, usize, MLPWeightInit, MLPActivationFn),
    // PARAMS
    pub input_weight: Array2<F>,
    pub input_bias: Array2<F>,
    pub hidden_weights: Vec<Array2<F>>,
    pub hidden_bias: Vec<Array2<F>>,
    pub output_weight: Array2<F>,
    pub output_bias: Array2<F>,
}

impl<F> Display for MLPParamsSaved<F>
where
    F: Display + Serialize,
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut print = format!(
            "input_weight:\n{}\n\ninput_bias:\n{}\n\n",
            self.input_weight, self.input_bias
        );

        for (i, (weight, bias)) in self
            .hidden_weights
            .iter()
            .zip(self.hidden_bias.iter())
            .enumerate()
        {
            print.push_str(&format!(
                "hidden_weight {i}:\n{weight}\n\nhidden_bias {i}:\n{bias}\n\n"
            ));
        }

        print.push_str(&format!(
            "output_weight:\n{}\n\noutput_bias:\n{}\n",
            self.output_weight, self.output_bias
        ));

        f.write_str(&print)
    }
}
