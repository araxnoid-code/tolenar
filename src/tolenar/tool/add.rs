use std::{
    cell::RefCell,
    fmt::Debug,
    ops::{Add, Deref},
    rc::Rc,
};

use ndarray::{Dim, Dimension, ShapeBuilder};

use crate::{
    Backward, BlankType, Forward, GradientWrapper, NDAarrayInit, NDArrayGetShape,
    NDArrayGradientType, NDArrayGradientWrapAble, SetGrad, SharedGradientWrapper, SharedValue,
    ToolTrait, Value, ValueAble,
};

#[derive(Debug)]
pub struct AddTool<L, R, V, G> {
    pub lhs: L,
    pub rhs: R,
    pub value: V,
    pub grad: Option<G>,
}

// METHOD
impl<L, R> AddTool<L, R, BlankType, BlankType> {
    pub fn new<'a, V, G>(lhs: L, rhs: R) -> AddTool<L, R, Value<V>, G>
    where
        L: Forward<'a>,
        R: Forward<'a>,
        for<'b> &'b L::Out: Add<&'b R::Out, Output = V>,
        V: NDArrayGradientType<G = G>,
    {
        AddTool {
            lhs,
            rhs,
            value: Value { value: None },
            grad: None,
        }
    }
}

// impl<L, R, V, G> AddTool<L, R, Value<V>, GradientWrapper<G>> {
//     pub fn into_shared_gradient(self) -> AddTool<L, R, SharedValue<V>, SharedGradientWrapper<G>> {
//         AddTool {
//             lhs: self.lhs,
//             rhs: self.rhs,
//             value: SharedValue {
//                 value: Rc::new(self.value.value),
//             },
//             grad: SharedGradientWrapper {
//                 grad: Rc::new(RefCell::new(self.grad.grad)),
//             },
//         }
//     }
// }

// IMPL FORWARD
impl<L, R, G, V, LOut, ROut, Out> Forward<'_> for AddTool<L, R, V, G>
where
    V: ValueAble<Value = Out> + Deref<Target = Option<Out>>,
    for<'a> L: Forward<'a, Out = LOut>,
    for<'a> R: Forward<'a, Out = ROut>,
    for<'a> &'a LOut: Add<&'a ROut, Output = Out>,
    Out: NDArrayGetShape,
    Out::D: ShapeBuilder<Dim = Dim<Out::D>>,
    G: NDArrayGradientWrapAble<D = Out::D>,
{
    type Out = Out;

    fn forward(&mut self) -> &Self::Out {
        if self.value.is_none() {
            let lhs = self.lhs.forward();
            let rhs = self.rhs.forward();

            let forward = lhs.add(rhs);

            self.value.set(Some(forward));
        }

        self.value
            .as_ref()
            .expect("internal error. an error in a flow that should not have a problem (trust me)")
    }
}

// IMPL BACKWARD
impl<L, R, V, I, G> Backward<'_, G> for AddTool<L, R, V, G>
where
    V: Deref<Target = Option<I>>,
    for<'a> L: Backward<'a, G>,
    for<'a> R: Backward<'a, G>,
    I: NDArrayGetShape<D = G::D>,
    G: NDAarrayInit + Clone,
    G::D: ShapeBuilder<Dim = Dim<G::D>>,
{
    fn backward_rec(&mut self, prev_grad: Option<G>) {
        if let Some(prv_grad) = prev_grad {
            self.grad = Some(prv_grad);

            if let Some(grad) = self.grad.as_ref() {
                self.lhs.backward_rec(Some(grad.clone()));
                self.rhs.backward_rec(Some(grad.clone()));
            }
        }
    }

    fn backward(&mut self) {
        if let Some(value) = self.value.as_ref() {
            self.grad = Some(G::new_ones(value.get_shape()));
            if let Some(grad) = self.grad.as_mut() {
                self.lhs.backward_rec(Some(grad.clone()));
                self.rhs.backward_rec(Some(grad.clone()));
            }
        }
    }
}

// IMPL BRANCHABLE
// impl<L, R, V, G> BranchAble for AddTool<L, R, SharedValue<V>, SharedGradientWrapper<G>> {
//     type SharedValue = V;
//     type SharedGrad = G;
//     fn get_shared_value(&self) -> Rc<Option<Self::SharedValue>> {
//         self.value.value.clone()
//     }
//
//     fn get_shared_gradient(&self) -> Rc<RefCell<Option<Self::SharedGrad>>> {
//         self.grad.grad.clone()
//     }
// }

// // IMPL TOOL
// impl<L, R, V, G> SetGrad for AddTool<L, R, V, G>
// where
//     G: NDArrayGradientWrapAble + SetGrad<Grad = <G as NDArrayGradientWrapAble>::Grad>,
// {
//     type Grad = <G as NDArrayGradientWrapAble>::Grad;
//
//     fn set_grad(&mut self, grad: Self::Grad) {
//         self.grad.set_grad(grad);
//     }
// }
//

// IMPL ToolTrait
impl<L, R, V, G> ToolTrait for AddTool<L, R, V, G>
where
    V: ValueAble,
{
    type Value = V::Value;

    fn take_value(&mut self) -> Option<Self::Value> {
        self.value.take()
    }
}
