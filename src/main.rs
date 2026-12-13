use std::ops::Add;

use ndarray::{Array, Array2, ArrayD};

fn main() {
    let sequence = AddTool::new(Array2::from_shape_vec([1, 2], vec![1., 1.]).unwrap());

    let sequence = sequence.then(AddTool::new(
        Array2::from_shape_vec([1, 2], vec![2., 2.]).unwrap(),
    ));

    let sequence = sequence.then(AddTool::new(
        Array2::from_shape_vec([1, 2], vec![3., 3.]).unwrap(),
    ));

    let sequence = sequence.then(AddTool::new(
        Array2::from_shape_vec([1, 2], vec![4., 4.]).unwrap(),
    ));

    let sequence = sequence.then(AddTool::new(
        Array2::from_shape_vec([1, 2], vec![5., 5.]).unwrap(),
    ));

    let sequence = sequence.then(AddTool::new(
        Array2::from_shape_vec([1, 2], vec![6., 6.]).unwrap(),
    ));

    let sequence = sequence.then(AddTool::new(
        Array2::from_shape_vec([1, 2], vec![7., 7.]).unwrap(),
    ));

    let a = sequence.forward(&Array2::from_shape_vec([1, 2], vec![0., 0.]).unwrap());
    println!("{}", a);
}

pub trait ThenDownRecursiveAble {}

pub trait ThenDownRecursive<T> {
    type Out;
    fn rec(self, then: T) -> Self::Out;
}

#[derive(Debug)]
struct BottomTool;

#[derive(Debug)]
pub struct AddTool<T, R> {
    rhs: R,
    then: T,
}
impl<T, R> ThenDownRecursiveAble for AddTool<T, R> {}

impl<T, R> ThenDownRecursive<T> for AddTool<BottomTool, R> {
    type Out = AddTool<T, R>;
    fn rec(self, then: T) -> Self::Out {
        AddTool {
            rhs: self.rhs,
            then,
        }
    }
}

pub trait Forward<Lhs> {
    type Res;
    fn forward(&self, input: &Lhs) -> Self::Res;
}

impl<L, T, R, Out> Forward<L> for AddTool<T, R>
where
    for<'a> &'a L: Add<&'a R, Output = Out>,
    T: Forward<Out> + ThenDownRecursiveAble,
{
    type Res = T::Res;
    fn forward(&self, input: &L) -> Self::Res {
        let forward = input.add(&self.rhs);
        self.then.forward(&forward)
    }
}

impl<L, R, Out> Forward<L> for AddTool<BottomTool, R>
where
    for<'a> &'a L: Add<&'a R, Output = Out>,
{
    type Res = Out;
    fn forward(&self, input: &L) -> Self::Res {
        let forward = input.add(&self.rhs);
        forward
    }
}

impl<T, R, Then> ThenDownRecursive<Then> for AddTool<T, R>
where
    T: ThenDownRecursiveAble + ThenDownRecursive<Then>,
{
    type Out = AddTool<<T as ThenDownRecursive<Then>>::Out, R>;
    fn rec(self, then: Then) -> Self::Out {
        AddTool {
            rhs: self.rhs,
            then: self.then.rec(then),
        }
    }
}

impl<R> AddTool<BottomTool, R> {
    pub fn new(rhs: R) -> AddTool<BottomTool, R> {
        Self {
            rhs,
            then: BottomTool,
        }
    }
}

impl<T, R> AddTool<T, R> {
    pub fn then<Then>(self, then: Then) -> <Self as ThenDownRecursive<Then>>::Out
    where
        Self: ThenDownRecursive<Then>,
    {
        self.rec(then)
    }
}
