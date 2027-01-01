use ndarray::Array2;

pub struct CrossChannelForwardOutput<F> {
    pub affine_1_out: Array2<F>,
    pub linear_1_out: Array2<F>,
    pub gelu: (Array2<F>, Array2<F>),
    pub linear_2_out: Array2<F>,
    pub affine_2_out: Array2<F>,
    pub output: Array2<F>,
}

pub struct CrossPatchForwardOutput<F> {
    pub affine_1_out: Array2<F>,
    pub linear: Array2<F>,
    pub affine_2_out: Array2<F>,
    pub output: Array2<F>,
}

pub struct ResMLPLayerForwardOutput<F> {
    pub cross_patch_forward_output: CrossPatchForwardOutput<F>,
    pub cross_channel_forward_output: CrossChannelForwardOutput<F>,
}
