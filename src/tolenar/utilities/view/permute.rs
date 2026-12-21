use ndarray::{ArrayBase, ArrayViewMut, Dim, IntoDimension, ViewRepr};

use crate::{NDArrayPermute, NDArrayPermuteMut};

pub struct PermuteTool<'a, F, D> {
    gradient_view_mut: ArrayViewMut<'a, F, Dim<D>>,
}

impl<'a, F, D> PermuteTool<'a, F, D> {
    pub fn new<'e, I, G, E, IOut>(axes: E, input: &'e I, grad_view_mut: &'e mut G) -> (Self, IOut)
    where
        E: IntoDimension<Dim = Dim<I::D>> + Clone,
        I: NDArrayPermute<Output<'e> = IOut>,
        G: NDArrayPermuteMut<OutputMut<'e> = ArrayViewMut<'a, F, Dim<D>>, D = I::D>,
    {
        let input_permuted = input.permute(axes.clone());
        let grad_permuted = grad_view_mut.permute_mut(axes);

        (
            Self {
                gradient_view_mut: grad_permuted,
            },
            input_permuted,
        )
    }

    pub fn gradient_to_view_mut(&mut self) -> &mut ArrayBase<ViewRepr<&'a mut F>, Dim<D>, F> {
        &mut self.gradient_view_mut
    }
}
