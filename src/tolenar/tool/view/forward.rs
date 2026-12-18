/// # ViewForward
pub trait ViewForward<'a> {
    type Out;
    fn forward(&'a mut self) -> &'a Self::Out;
}

// impl ViewForward for Array

/// # ViewBackward
pub trait ViewBackward<'a> {
    type Out;
    fn backward(&'a mut self) -> &'a mut Self::Out;
}
