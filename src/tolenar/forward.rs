pub trait Forward {
    type Out;

    fn predict(&mut self) -> &Self::Out;
}
