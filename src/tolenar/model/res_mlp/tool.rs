use ndarray::Array2;

use crate::ResMLPLayerForwardOutput;

pub struct ResMLPForwardOutput<F> {
    pub loss: F,
    pub embedding: Array2<F>,
    pub hidden_layer: Vec<Option<ResMLPLayerForwardOutput<F>>>,
    pub pooling: Array2<F>,
    pub output_layer: Array2<F>,
}
