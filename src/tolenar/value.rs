use std::{ops::Deref, rc::Rc};

pub trait ValueAble {
    type Value;
    fn set(&mut self, value: Option<Self::Value>);
    fn take(&mut self) -> Option<Self::Value>;
}

#[derive(Debug)]
pub struct Value<V> {
    pub value: Option<V>,
}

impl<V> Deref for Value<V> {
    type Target = Option<V>;
    fn deref(&self) -> &Self::Target {
        &self.value
    }
}

impl<V> ValueAble for Value<V> {
    type Value = V;
    fn set(&mut self, value: Option<Self::Value>) {
        self.value = value;
    }
    fn take(&mut self) -> Option<Self::Value> {
        self.value.take()
    }
}

#[derive(Debug)]
pub struct SharedValue<V> {
    pub value: Rc<Option<V>>,
}

impl<V> Deref for SharedValue<V> {
    type Target = Option<V>;
    fn deref(&self) -> &Self::Target {
        &self.value
    }
}

impl<V> ValueAble for SharedValue<V> {
    type Value = V;
    fn set(&mut self, value: Option<Self::Value>) {
        self.value = Rc::new(value);
    }

    fn take(&mut self) -> Option<Self::Value> {
        panic!()
        // self.value
    }
}
