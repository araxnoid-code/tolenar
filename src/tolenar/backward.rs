pub trait Backward<PrvG> {
    fn backward_rec(&mut self, prev_grad: Option<&PrvG>);
    fn backward(&mut self);
}
