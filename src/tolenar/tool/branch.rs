// use std::{
//     cell::{Cell, RefCell},
//     ops::AddAssign,
//     rc::Rc,
// };
//
// use ndarray::{Dim, ShapeBuilder};
//
// use crate::{Backward, Forward, NDArrayGetShape, NDArrayGradientWrapAble, NDArrayInit};
//
// // BRANCH ABLE
// pub trait BranchAble {
//     type SharedValue;
//     type SharedGrad;
//     fn get_shared_value(&self) -> Rc<Option<Self::SharedValue>>;
//     fn get_shared_gradient(&self) -> Rc<RefCell<Option<Self::SharedGrad>>>;
// }
//
// pub struct BranchInit<V, T, G> {
//     shared_value: Rc<Option<V>>,
//     tool: Rc<RefCell<T>>,
//     shared_gradient: Rc<RefCell<Option<G>>>,
//     branch_counter: Cell<usize>,
//     counter: Cell<usize>,
// }
//
// // BRANCH INIT
// impl<V, T, G> BranchInit<V, T, G> {
//     pub fn new<'a>(mut tool: T) -> BranchInit<V, T, <T as BranchAble>::SharedGrad>
//     where
//         T: BranchAble<SharedGrad = G, SharedValue = V> + Forward<'a>,
//         V: NDArrayGetShape,
//         V::D: ShapeBuilder<Dim = Dim<V::D>>,
//         G: NDArrayInit<D = V::D, Out = G>,
//     {
//         tool.forward();
//         let shared_value = tool.get_shared_value();
//         let shape = shared_value.as_ref().as_ref().unwrap().get_shape();
//         let shared_gradient = tool.get_shared_gradient();
//
//         *shared_gradient.borrow_mut() = Some(G::new_zeros(shape));
//
//         BranchInit {
//             shared_value: shared_value,
//             shared_gradient,
//             tool: Rc::new(RefCell::new(tool)),
//             branch_counter: Cell::new(0),
//             counter: Cell::new(0),
//         }
//     }
//
//     pub fn branch(&self) -> BranchTool<'_, V, T, G> {
//         self.branch_counter.set(self.branch_counter.get() + 1);
//         self.counter.set(self.counter.get() + 1);
//         BranchTool {
//             shared_value: self.shared_value.clone(),
//             tool: self.tool.clone(),
//             shared_grad: self.shared_gradient.clone(),
//             branch_counter: &self.branch_counter,
//             counter: &self.counter,
//         }
//     }
// }
//
// // // BRANCH TOOL
// #[derive(Debug)]
// pub struct BranchTool<'a, V, T, G> {
//     shared_value: Rc<Option<V>>,
//     tool: Rc<RefCell<T>>,
//     shared_grad: Rc<RefCell<Option<G>>>,
//     branch_counter: &'a Cell<usize>,
//     counter: &'a Cell<usize>,
// }
//
// // IMPL FORWARD
// impl<V, T, G> Forward<'_> for BranchTool<'_, V, T, G> {
//     type Out = V;
//
//     fn forward(&mut self) -> &Self::Out {
//         self.shared_value
//             .as_ref()
//             .as_ref()
//             .expect("internal error. an error in a flow that should not have a problem (trust me)")
//     }
// }
//
// // IMPL BACKWARD
// impl<V, T, G> Backward<G> for BranchTool<'_, V, T, G>
// where
//     T: Backward<G>,
//     for<'a> G: NDArrayGradientWrapAble + AddAssign<&'a G>,
// {
//     fn backward(&mut self) {
//         let mut borrow_grad = self.shared_grad.borrow_mut();
//         if let Some(grad) = borrow_grad.as_mut() {
//             grad.fill_ones();
//         }
//         drop(borrow_grad);
//
//         self.counter.update(|i| i - 1);
//         if self.counter.get() == 0 {
//             self.counter.set(self.branch_counter.get());
//             self.tool.borrow_mut().backward_rec(None);
//         }
//     }
//
//     fn backward_rec(&mut self, prev_grad: Option<G>) {
//         if let Some(prev_grad) = prev_grad {
//             let mut borrow_grad = self.shared_grad.borrow_mut();
//             if let Some(grad) = borrow_grad.as_mut() {
//                 grad.add_assign(&prev_grad);
//             }
//             drop(borrow_grad);
//
//             self.counter.update(|i| i - 1);
//             if self.counter.get() == 0 {
//                 self.counter.set(self.branch_counter.get());
//                 self.tool.borrow_mut().backward_rec(None);
//             }
//         }
//     }
// }
