use ndarray::Array2;

/// # MLPForwardOutput
/// collect the required output results from the forward phase for the backward phase in the MLP.
pub struct MLPForwardOutput<F> {
    pub input_layer: Array2<F>,
    pub hidden_layer: Vec<Array2<F>>,
    pub output_layer: Array2<F>,
    pub loss: F,
}

/// # MLPTrainCfg
/// Configuration provided when using the `MLP::train` method.
pub struct MLPTrainCfg<'a, F> {
    /// Displays the epoch for each iteration. Default, false
    pub show_epoch_each_iteration: bool,

    /// Displays the loss for each iteration. Default, false
    pub show_loss_each_iteration: bool,

    /// Provides steps when displaying epoch and loss. Default, 1
    pub print_step_loss_and_epoch: usize,

    /// Accepts a mutable borrow vector to store the loss for each epoch.\
    /// Accepting usize as a step.\
    /// Default, None
    pub save_loss_each_epoch: Option<(&'a mut Vec<F>, usize)>,
}

impl<F> Default for MLPTrainCfg<'_, F> {
    fn default() -> Self {
        MLPTrainCfg {
            show_epoch_each_iteration: false,
            show_loss_each_iteration: false,
            print_step_loss_and_epoch: 1,
            save_loss_each_epoch: None,
        }
    }
}
