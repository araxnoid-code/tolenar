// use std::ops::AddAssign;
//
// use ndarray::{Dim, Dimension, IntoDimension};
//
// use crate::{
//     Backward, BlankType, Forward, NDArrayGradientMutType, NDArrayPemute, NDArrayPemuteMut,
// };
//
// pub struct PermuteTool<I, A, V, GM> {
//     input: I,
//     grad_mut: Option<GM>,
//     axes: A,
//     value: Option<V>,
// }
// // METHOD
// impl<I, A> PermuteTool<I, A, BlankType, BlankType> {
//     pub fn new<'p, Out, GM>(input: I, axes: A) -> PermuteTool<I, A, Out::Out<'p>, GM>
//     where
//         I: Forward<'p, Out = Out>,
//         Out: NDArrayPemute,
//         Out::Out<'p>: NDArrayGradientMutType<GradMut<'p> = GM>,
//         A: IntoDimension<Dim = Dim<Out::D>>,
//     {
//         PermuteTool {
//             input,
//             grad_mut: None,
//             axes,
//             value: None,
//         }
//     }
// }
//
// // FORWARD
// impl<'a, I, A, GM, IOut> Forward<'a> for PermuteTool<I, A, IOut::Out<'a>, GM>
// where
//     I: Forward<'a, Out = IOut>,
//     IOut: NDArrayPemute,
//     A: IntoDimension<Dim = Dim<IOut::D>> + Clone,
// {
//     type Out = IOut::Out<'a>;
//
//     fn predict(&'a mut self) -> &'a Self::Out {
//         let input = self.input.predict();
//         let forward = input.permute(self.axes.clone());
//         self.value = Some(forward);
//         self.value.as_ref().unwrap()
//     }
// }
//
// // STATE
// pub trait ViewChain<'a> {
//     type GradOut;
//
//     fn get_grad(&mut self) -> Self::GradOut;
// }
//
// impl<'a, I, A, V, IOut> ViewChain<'a> for PermuteTool<I, A, V, IOut::GradMutOut>
// where
//     I: ViewChain<'a, GradOut = IOut>,
//     IOut: NDArrayPemuteMut<'a>,
//     A: IntoDimension<Dim = Dim<IOut::D>> + Clone,
// {
//     type GradOut = IOut::GradMutOut;
//
//     fn get_grad(&mut self) -> Self::GradOut {
//         let grad = self.input.get_grad();
//         let permute = grad.permute_mut(self.axes.clone());
//         permute
//     }
// }
//
// impl<I, A, V, PrvG, IOut, GM> Backward<PrvG> for PermuteTool<I, A, V, GM>
// where
//     for<'a> I: ViewChain<'a, GradOut = IOut>,
//     for<'a> IOut: AddAssign<&'a PrvG>,
// {
//     fn backward(&mut self) {
//         panic!()
//     }
//
//     fn backward_rec(&mut self, prev_grad: Option<PrvG>) {
//         if let Some(prev_grad) = prev_grad {
//             let mut grad = self.input.get_grad();
//             grad.add_assign(&prev_grad);
//         }
//     }
// }
