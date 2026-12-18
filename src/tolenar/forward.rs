pub trait Forward<'a> {
    type Out;

    fn forward(&'a mut self) -> &Self::Out;
}
