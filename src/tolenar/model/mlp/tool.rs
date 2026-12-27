use ndarray::Array2;

pub struct MLPForwardOutput<F> {
    pub input_layer: Array2<F>,
    pub hidden_layer: Vec<Array2<F>>,
    pub output_layer: Array2<F>,
    pub loss: F,
}

pub struct MLPTrainCfg<I, L> {
    pub input: I,
    pub label: L,
    pub epoch: usize,
    // Optional
    pub show_epoch_each_iteration: bool,
    pub show_loss_each_iteration: bool,
    pub print_step_loss_and_epoch: usize,
}

impl Default for MLPTrainCfg<Array2<f32>, Array2<f32>> {
    fn default() -> Self {
        MLPTrainCfg {
            input: Array2::zeros([1, 1]),
            label: Array2::zeros([1, 1]),
            epoch: 0,
            show_epoch_each_iteration: false,
            show_loss_each_iteration: false,
            print_step_loss_and_epoch: 1,
        }
    }
}
