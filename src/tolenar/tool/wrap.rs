use std::marker::PhantomData;

use ndarray::{Array, ArrayRef, Dim, Dimension};
use num_traits::One;

use crate::{Backward, BottomTool, Forward, GetGradient, ThenDownRecursive, ThenDownRecursiveAble};

#[derive(Debug)]
pub struct WrapTool<Tool, TI, F, B, Then> {
    f: F,
    b: B,
    tool: Tool,
    then: Then,
    _phantom: PhantomData<TI>,
}

impl<Tool, F, B> WrapTool<Tool, BottomTool, F, B, BottomTool> {
    pub fn new<I, TI, PrevGrad>(tool: Tool, f: F, b: B) -> WrapTool<Tool, TI, F, B, BottomTool>
    where
        Tool: Forward<TI>,
        F: Fn(&mut Tool, I) -> Tool::Res,
        B: Fn(&mut Tool, &I, &mut PrevGrad),
    {
        WrapTool {
            f,
            b,
            tool,
            then: BottomTool,
            _phantom: Default::default(),
        }
    }
}

impl<Tool, TI, F, B, Then> ThenDownRecursiveAble for WrapTool<Tool, TI, F, B, Then> {}

impl<Tool, TI, F, B, Then> ThenDownRecursive<Then> for WrapTool<Tool, TI, F, B, BottomTool> {
    type Out = WrapTool<Tool, TI, F, B, Then>;
    fn rec(self, then: Then) -> Self::Out {
        WrapTool {
            b: self.b,
            f: self.f,
            tool: self.tool,
            then,
            _phantom: self._phantom,
        }
    }
}

impl<Tl, TI, F, B, Th, Then> ThenDownRecursive<Then> for WrapTool<Tl, TI, F, B, Th>
where
    Th: ThenDownRecursiveAble + ThenDownRecursive<Then>,
{
    type Out = WrapTool<Tl, TI, F, B, <Th as ThenDownRecursive<Then>>::Out>;

    fn rec(self, then: Then) -> Self::Out {
        WrapTool {
            b: self.b,
            f: self.f,
            tool: self.tool,
            then: self.then.rec(then),
            _phantom: self._phantom,
        }
    }
}

impl<Tool, TI, F, B, Th> WrapTool<Tool, TI, F, B, Th> {
    pub fn then<Then>(self, then: Then) -> <Self as ThenDownRecursive<Then>>::Out
    where
        Self: ThenDownRecursive<Then>,
    {
        self.rec(then)
    }
}

// FORWARD
impl<Tl, I, TI, F, B, Th> Forward<I> for WrapTool<Tl, TI, F, B, Th>
where
    Tl: Forward<TI>,
    F: Fn(&mut Tl, I) -> Tl::Res,
    Th: Forward<Tl::Res> + ThenDownRecursiveAble,
{
    type Res = Th::Res;

    fn forward(&mut self, input: I) -> Self::Res {
        let forward = (self.f)(&mut self.tool, input);
        self.then.forward(forward)
    }
}

impl<Tl, I, TI, F, B> Forward<I> for WrapTool<Tl, TI, F, B, BottomTool>
where
    Tl: Forward<TI>,
    F: Fn(&mut Tl, I) -> Tl::Res,
{
    type Res = Tl::Res;

    fn forward(&mut self, input: I) -> Self::Res {
        let forward = (self.f)(&mut self.tool, input);
        forward
    }
}

impl<Tl, I, TI, Fo, B, T, F, D, PrevGrad> Backward<I, PrevGrad> for WrapTool<Tl, TI, Fo, B, T>
where
    B: Fn(&mut Tl, &I, &mut PrevGrad),
    Tl: GetGradient<Gradient = Array<F, Dim<D>>>,
    T: Backward<I, Array<F, Dim<D>>> + ThenDownRecursiveAble,
{
    fn fit(&mut self, input: &I, prev_grad: Option<&mut PrevGrad>) {
        self.then.fit(input, self.tool.get_gradient_mut());

        if let Some(prev_gradient) = prev_grad {
            (self.b)(&mut self.tool, input, prev_gradient);
        }
    }
}

// impl<Tl, I, Fo, B, F, D, PrevGrad> Backward<PrevGrad> for WrapTool<Tl, I, Fo, B, BottomTool>
// where
//     F: One + Clone,
//     B: Fn(&mut Tl, &mut PrevGrad),
//     Tl: GetGradient<Gradient = Array<F, Dim<D>>>,
//     Dim<D>: Dimension,
// {
//     fn backward(&mut self, prev_grad: Option<&mut PrevGrad>) {
//         if let Some(gradient) = self.tool.get_gradient_mut() {
//             ArrayRef::fill(gradient, F::one());
//         }
//
//         if let Some(prev_gradient) = prev_grad {
//             (self.b)(&mut self.tool, prev_gradient);
//         }
//     }
// }

// impl<L, R, F, D, T> Backward<Array<F, Dim<D>>> for AddTool<L, R, Array<F, Dim<D>>, T>
// where
//     T: Backward<Array<F, Dim<D>>> + ThenDownRecursiveAble,
//     for<'a> Array<F, Dim<D>>: AddAssign<&'a Array<F, Dim<D>>>,
// {
//     fn backward(&mut self, prev_grad: Option<&mut Array<F, Dim<D>>>) {
//         self.then.backward(self.grad.as_mut());
//         if let Some((prev_grad, gradient)) = prev_grad.zip(self.grad.as_ref()) {
//             AddAssign::add_assign(prev_grad, &gradient);
//         }
//     }
// }
//
// impl<L, R, F, D> Backward<Array<F, Dim<D>>> for AddTool<L, R, Array<F, Dim<D>>, BottomTool>
// where
//     F: One + Clone,
//     Dim<D>: Dimension,
//     for<'a> Array<F, Dim<D>>: AddAssign<&'a Array<F, Dim<D>>>,
// {
//     fn backward(&mut self, prev_grad: Option<&mut Array<F, Dim<D>>>) {
//         if let Some(gradient) = self.grad.as_mut() {
//             ArrayRef::fill(gradient, F::one());
//
//             if let Some(prev_grad) = prev_grad {
//                 AddAssign::add_assign(prev_grad, gradient);
//             }
//         }
//     }
// }
