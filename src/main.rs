use std::ops::Add;

use ndarray::{Array, Array2, ArrayBase, ArrayRef, Dim, Dimension, RawData, ShapeBuilder};
use num_traits::Zero;

fn main() {
    let seq = AddTool::new(Array2::<f32>::ones([2, 2]), Array2::<f32>::ones([2, 2]));
    let val = Array2::<f32>::ones([2, 2]);
    let seq = AddTool::new(seq, val.view());
    let mut seq = AddTool::new(seq, Array2::<f32>::ones([2, 2]));

    let a = seq.predict();
}

//
pub trait NDArrayGradientAble {
    type D;
    type Out;

    fn new_zeros<Sh>(sh: Sh) -> Self::Out
    where
        Sh: ShapeBuilder<Dim = Dim<Self::D>>;
}

impl<F, D> NDArrayGradientAble for Array<F, Dim<D>>
where
    F: Zero + Clone,
    Dim<D>: Dimension,
{
    type D = D;
    type Out = Self;
    fn new_zeros<Sh>(sh: Sh) -> Self::Out
    where
        Sh: ShapeBuilder<Dim = Dim<D>>,
    {
        Self::zeros(sh)
    }
}

pub trait NDArrayMark {
    type F;
    type D;
}

impl<Repr, D, F> NDArrayMark for ArrayBase<Repr, D, F>
where
    Repr: RawData<Elem = F>,
{
    type D = D;
    type F = F;
}

pub trait NDArrayGetShape {
    type D;
    fn get_shape(&self) -> Self::D;
}

impl<F, const N: usize> NDArrayGetShape for Array<F, Dim<[usize; N]>>
where
    Dim<[usize; N]>: Dimension,
{
    type D = [usize; N];
    fn get_shape(&self) -> Self::D {
        self.shape().try_into().unwrap()
    }
}

pub trait NDArrayGradientType {
    type G;
}

impl<Repr, D, F> NDArrayGradientType for ArrayBase<Repr, Dim<D>, F>
where
    Repr: RawData<Elem = F>,
{
    type G = Array<F, Dim<D>>;
}

impl<Repr, F, D> Forward for ArrayBase<Repr, Dim<D>, F>
where
    Repr: RawData<Elem = F>,
{
    type Out = Self;

    fn predict(&mut self) -> &Self::Out {
        self
    }
}

//
pub struct PhantomType;
pub struct BottomTool;

pub struct AddTool<L, R, V, G> {
    lhs: L,
    rhs: R,
    value: Option<V>,
    grad: Option<G>,
}

impl<L, R> AddTool<L, R, PhantomType, PhantomType> {
    pub fn new(
        lhs: L,
        rhs: R,
    ) -> AddTool<
        L,
        R,
        <L::Out as Add<R::Out>>::Output,
        <<L::Out as Add<R::Out>>::Output as NDArrayGradientType>::G,
    >
    where
        L: Forward,
        R: Forward,
        L::Out: Add<R::Out>,
        <L::Out as Add<R::Out>>::Output: NDArrayGradientType,
    {
        AddTool {
            lhs,
            rhs,
            value: None,
            grad: None,
        }
    }
}

pub trait Forward {
    type Out;
    fn predict(&mut self) -> &Self::Out;
}

impl<L, R, G, Out> Forward for AddTool<L, R, Out, G>
where
    L: Forward,
    R: Forward,
    for<'a> &'a L::Out: Add<&'a R::Out, Output = Out>,
    Out: NDArrayGetShape,
    Out::D: ShapeBuilder<Dim = Dim<Out::D>>,
    G: NDArrayGradientAble<Out = G, D = Out::D>,
{
    type Out = Out;
    fn predict(&mut self) -> &Self::Out {
        if self.value.is_none() {
            let lhs = self.lhs.predict();
            let rhs = self.rhs.predict();

            let forward = lhs.add(rhs);
            let gradient = G::new_zeros(forward.get_shape());

            self.value = Some(forward);
            self.grad = Some(gradient);
        }

        self.value
            .as_ref()
            .expect("internal error. an error in a flow that should not have a problem (trust me)")
    }
}

pub trait Backward<PrvG> {
    fn backward(&mut self, prev_grad: Option<PrvG>);
}
