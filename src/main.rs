use ndarray::Array2;
use tolenar::AddTool;

fn main() {
    let (mut add_1, out_1) = AddTool::new(Array2::<f32>::ones([2, 2]), Array2::<f32>::ones([2, 2]));
    let (mut add_2, out_2) = AddTool::new(out_1.view(), Array2::<f32>::ones([2, 2]));
    let (mut add_3, out_3) = AddTool::new(out_1.view(), out_2.view());

    println!("{}", 0f32.signum());

    add_3.bakcward(&Array2::<f32>::ones([2, 2]), |l, r| {
        add_1.set_grad(l.clone());
        //
        add_2.bakcward(r, |l, _| {
            add_1.add_assign_grad(l);
            add_1.bakcward_from_grad(|l, _| println!("{l}"));
            //
        });
    });
}
