use std::{
    cell::RefCell,
    ops::AddAssign,
    rc::Rc,
    sync::atomic::{
        AtomicUsize,
        Ordering::{self, Relaxed},
    },
};

use ndarray::{Dim, ShapeBuilder};

use crate::{Backward, Forward, NDArrayGetShape, NDArrayGradientAble, NDArrayInit, NDArrayToArc};

// BRANCH ABLE
pub trait BranchAble {
    type SharedValue;
    type SharedGrad;
    fn get_shared_value(&self) -> Rc<Option<Self::SharedValue>>;
    fn get_shared_gradient(&self) -> Rc<RefCell<Option<Self::SharedGrad>>>;
}

pub struct BranchInit<V, T, G> {
    shared_value: Rc<Option<V>>,
    tool: Rc<RefCell<T>>,
    shared_gradient: Rc<RefCell<Option<G>>>,
    counter: AtomicUsize,
}

// BRANCH INIT
impl<'a, V, T, G> BranchInit<V, T, G> {
    pub fn new(mut tool: T) -> BranchInit<V, T, <T as BranchAble>::SharedGrad>
    where
        T: BranchAble<SharedGrad = G, SharedValue = V> + Forward,
        T::Out: NDArrayToArc,
        V: NDArrayGetShape,
        V::D: ShapeBuilder<Dim = Dim<V::D>>,
        G: NDArrayInit<D = V::D, Out = G>,
    {
        tool.predict();
        let shared_value = tool.get_shared_value();
        let shape = shared_value.as_ref().as_ref().unwrap().get_shape();
        let shared_gradient = tool.get_shared_gradient();

        *shared_gradient.borrow_mut() = Some(G::new_zeros(shape));

        BranchInit {
            shared_value: shared_value,
            shared_gradient,
            tool: Rc::new(RefCell::new(tool)),
            counter: AtomicUsize::new(0),
        }
    }

    pub fn branch(&self) -> BranchTool<'_, V, T, G>
    where
        V: Clone,
    {
        self.counter.fetch_add(1, Ordering::Relaxed);
        BranchTool {
            shared_value: self.shared_value.clone(),
            tool: self.tool.clone(),
            shared_grad: self.shared_gradient.clone(),
            counter: &self.counter,
        }
    }
}

// // BRANCH TOOL
#[derive(Debug)]
pub struct BranchTool<'a, V, T, G> {
    shared_value: Rc<Option<V>>,
    tool: Rc<RefCell<T>>,
    shared_grad: Rc<RefCell<Option<G>>>,
    counter: &'a AtomicUsize,
}

// IMPL FORWARD
impl<V, T, G> Forward for BranchTool<'_, V, T, G> {
    type Out = V;

    fn predict(&mut self) -> &Self::Out {
        self.shared_value
            .as_ref()
            .as_ref()
            .expect("internal error. an error in a flow that should not have a problem (trust me)")
    }
}

// IMPL BACKWARD
impl<V, T, G> Backward<G> for BranchTool<'_, V, T, G>
where
    T: Backward<G>,
    for<'a> G: NDArrayGradientAble + AddAssign<&'a G>,
{
    fn backward(&mut self) {
        let mut borrow_grad = self.shared_grad.borrow_mut();
        if let Some(grad) = borrow_grad.as_mut() {
            grad.fill_ones();
        }
        drop(borrow_grad);

        if self.counter.fetch_sub(1, Relaxed) == 1 {
            self.tool.borrow_mut().backward_rec(None);
        }
    }

    fn backward_rec(&mut self, prev_grad: Option<G>) {
        if let Some(prev_grad) = prev_grad {
            let mut borrow_grad = self.shared_grad.borrow_mut();
            if let Some(grad) = borrow_grad.as_mut() {
                grad.add_assign(&prev_grad);
            }
            drop(borrow_grad);

            if self.counter.fetch_sub(1, Relaxed) == 1 {
                self.tool.borrow_mut().backward_rec(None);
            }
        }
    }
}
