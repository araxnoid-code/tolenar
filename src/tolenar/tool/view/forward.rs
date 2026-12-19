/// # ViewForward
pub trait ViewForward {
    type Out<'a>
    where
        Self: 'a;
    fn forward(&mut self) -> &mut Self::Out<'_>;
}

// impl ViewForward for Array

/// # ViewBackward
pub trait ViewBackward<'a> {
    type Out;
    fn backward(&'a mut self) -> &'a mut Self::Out;
}
