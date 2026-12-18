/// # ViewForward
pub trait ViewForward<'a> {
    type Out;
    fn forward(&'a mut self) -> &'a Self::Out;
}

/// # ViewBackward
pub trait ViewBackward<'a> {
    type Out;
    fn backward(&'a mut self) -> &'a mut Self::Out;
}
