use crate::TolenarErr;
use num_traits::Float;

/// # MLPAWeightInit
/// Enum that specifies the weight initialization method in MLP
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

/// # MLPLossFn
/// functions to determine the loss function used for MLP.
pub enum MLPLossFn<A> {
    /// # MLPLossFn::MAE (Mean Absolute Error)
    /// Use the `mae` function when forward and `mae_backward` when backward.
    ///
    /// ```md
    /// mae(label, pred) = 1/n sum(|label - pred|)
    /// d_L/d_pred = -sign(label - pred)/n * gradient
    /// ```
    MAE,

    /// # MLPLossFn::MSE (Mean Squered Error)
    /// Use the `mse` function when forward and `mse_backward` when backward.
    ///
    /// ```md
    /// mse(pred, label) = 1/n * sum((label - pred)^2)
    /// d_L/d_pred = -2(label - pred)/n * gradient
    /// ```
    MSE,

    /// # MLPLossFn::CEL(usize) (Cross Entropy Loss)
    /// Using the `cross_entropy_loss` function when forward and `cross_entropy_loss_backward` when backward. Membutuhkan usize sebagai batch_size.
    ///
    /// `cross_entropy_loss` does not perform softmax and accepts probabilities,
    /// make sure there is an output layer that has an activation function that changes logit to probability (softmax).
    /// ```md
    /// cel(label, prob) = sum(-label * ln(prob + eps)) / batch_size
    /// d_L(label, prob)/d_prob = -(label * gradient) / ((prob + eps) * batch_size)
    /// ```
    CEL(usize),

    /// # MLPLossFn::SCEL(usize, usize, Option<A>) (Softmax Cross Entropy Loss)
    /// ### initialization
    /// recommended use:
    /// ```md
    /// MLPLossFn::softmax_cross_entropy_loss(batch_size: usize, axis: usize)
    /// ````
    ///
    /// ### Desc
    /// Uses `softmax` and `cross_entropy_loss` when forward and `softmax_cross_entropy_loss_backward` when backward.
    ///
    /// Requires usize as `batch_size` and usize as `axis`.
    ///
    /// Having `Option<A>` is the state required to store the `softmax` result when running forward,
    /// aims to avoid re-operation when using `softmax cross entropy loss backward`.
    /// during initialization, set None as default.
    ///
    /// MLP will immediately run softmax when using this enum field,
    /// make sure there is no use of softmax activation in the previous layer to avoid softmax being used twice.
    ///
    /// ```md
    /// prob = softmax(logit)
    /// cel(label, prob) = sum(-label * ln(prob + eps)) / batch_size
    /// d_L/d_logit = ((prob - label) / batch_size) * gradient
    /// ```
    /// the resulting gradient is the gradient against the logit `d_L/d_logit`
    SCEL(usize, usize, Option<A>),
}

impl<A> MLPLossFn<A> {
    /// return `MLPLossFn::MAE`
    pub fn mae() -> Self {
        MLPLossFn::MAE
    }

    /// return `MLPLossFn::MSE`
    pub fn mse() -> Self {
        MLPLossFn::MSE
    }

    /// return `MLPLossFn::CEL(batch_size)`
    pub fn cross_entropy_loss(batch_size: usize) -> Self {
        MLPLossFn::CEL(batch_size)
    }

    /// return `MLPLossFn::SCEL(batch_size, axis, None)`
    pub fn softmax_cross_entropy_loss(batch_size: usize, axis: usize) -> Self {
        MLPLossFn::SCEL(batch_size, axis, None)
    }
}
