pub trait Forward<I> {
    type Res;
    fn forward(&mut self, input: &I) -> Self::Res;
}
