use crate::TolenarErr;
use num_traits::Float;
use serde::{Deserialize, Serialize};

/// # MLPAWeightInit
/// Enum that specifies the weight initialization method in MLP
#[derive(Serialize, Deserialize, Clone)]
pub enum MLPWeightInit {
    /// # HeIn
    /// He Initializes based on in_features
    /// ```md
    /// std_dev = sqrt(2/in_features)
    /// ```
    HeIn,

    /// # HeOut
    /// He Initializes based on out_features
    /// ```md
    /// std_dev = sqrt(2/out_features)
    /// ```
    HeOut,

    /// # Glorot
    /// Glorot Initializes
    /// ```md
    /// std_dev = sqrt(2/ (in_features + out_features))
    /// ```
    Glorot,
}

impl MLPWeightInit {
    /// The method used to calculate the standard deviation based on in_features, out_features and weight initialization methods.
    pub fn std_dev<F>(&self, in_f: usize, out_f: usize) -> Result<F, TolenarErr>
    where
        F: Float,
    {
        if in_f == 0 {
            return Err(TolenarErr::Model(String::from(
                "MLPAWeightInit::std_dev. in_feature must be > 0",
            )));
        }

        if out_f == 0 {
            return Err(TolenarErr::Model(String::from(
                "MLPAWeightInit::std_dev. out_feature must be > 0",
            )));
        }

        let two = F::from(2).ok_or(TolenarErr::Model(String::from(
            "MLPAWeightInit::std_dev. failed to cast 2 to F",
        )))?;

        match self {
            Self::HeIn => {
                let in_size = F::from(in_f).ok_or(TolenarErr::Model(String::from(
                    "MLPAWeightInit::std_dev. failed to cast usize to F",
                )))?;

                Ok((two / in_size).sqrt())
            }
            Self::HeOut => {
                let out_size = F::from(out_f).ok_or(TolenarErr::Model(String::from(
                    "MLPAWeightInit::std_dev. failed to cast usize to F",
                )))?;

                Ok((two / out_size).sqrt())
            }
            Self::Glorot => {
                let in_size = F::from(in_f).ok_or(TolenarErr::Model(String::from(
                    "MLPAWeightInit::std_dev. failed to cast usize to F",
                )))?;

                let out_size = F::from(out_f).ok_or(TolenarErr::Model(String::from(
                    "MLPAWeightInit::std_dev. failed to cast usize to F",
                )))?;

                Ok((two / (in_size + out_size)).sqrt())
            }
        }
    }
}

/// # MLPActivationFn
/// functions to determine the activation function used for each layer (input, hidden and output) in MLP.
#[derive(Serialize, Deserialize, Clone)]
pub enum MLPActivationFn {
    /// # MLPActivationFn::Identity
    /// is an identity function. In MLP, no operations are performed.
    ///
    /// ```md
    /// f(x) = x
    /// d_L/d_x = gradient
    /// ```
    Identity,

    /// # MLPActivationFn::Relu
    /// using the `relu` function when forward and `relu_backward` when backward
    ///
    /// ```md
    /// relu(x) = max(x, 0)
    /// d_L(x)/d_x = if x <= 0 { 0 } else { gradient }
    /// ```
    Relu,

    /// # MLPActivationFn::Sigmoid
    /// using `sigmoid` function when forward and `sigmoid_backward_post_activate` when backward
    ///
    /// ```md
    /// sigmoid(x) = 1/(1 - e^x)
    /// d_L(x)/d_x = sigmoid(x) * (1 - sigmoid(x)) * gradient
    /// ```
    Sigmoid,

    /// # MLPActivationFn::Softmax(usize)
    /// using the `softmax` function when forward and `softmax_backward_post_activate` when backward.
    ///
    /// requires usize as axis.
    ///
    /// ```md
    /// softmax(x) = e^x/sum(e^x)
    /// d_L/d_x = s * (gradient - sum(s * gradient))
    /// ```
    Softmax(usize),
}
