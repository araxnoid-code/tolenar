pub trait Backward<'a, PrvG> {
    fn backward_rec(&'a mut self, prev_grad: Option<PrvG>);

    fn backward(&mut self);
}
