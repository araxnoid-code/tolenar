pub trait Forward<'a> {
    type Out;

    fn predict(&'a mut self) -> &Self::Out;
}
