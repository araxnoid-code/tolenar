use ndarray::Array2;

pub struct ResMLPForwardOutput<F> {
    pub loss: F,
    pub embedding: Array2<F>,
    pub hidden_layer: Vec<Array2<F>>,
    pub pooling: Array2<F>,
    pub output_layer: Array2<F>,
}
