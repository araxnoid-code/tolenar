use ndarray::Array2;

pub struct MLPForwardOutput<F> {
    pub input_layer: Array2<F>,
    pub hidden_layer: Vec<Array2<F>>,
    pub output_layer: Array2<F>,
    pub loss: F,
}
