//! Blender's `BLI_heap`: a binary min-heap whose ties break exactly as Blender's do (a node moves
//! up past an equal parent), so greedy passes driven by it visit equal costs in Blender's order.
//! A node is the id `insert` returns.

#[derive(Default)]
pub struct Heap {
    tree: Vec<usize>,
    value: Vec<f32>,
    slot: Vec<usize>,
}

impl Heap {
    pub fn insert(&mut self, value: f32) -> usize {
        let node = self.value.len();
        self.value.push(value);
        self.slot.push(self.tree.len());
        self.tree.push(node);
        self.up(self.tree.len() - 1);
        node
    }

    pub fn is_empty(&self) -> bool {
        self.tree.is_empty()
    }

    pub fn contains(&self, node: usize) -> bool {
        self.slot[node] != usize::MAX
    }

    pub fn value(&self, node: usize) -> f32 {
        self.value[node]
    }

    /// The minimum node and its value.
    pub fn top(&self) -> Option<(usize, f32)> {
        self.tree.first().map(|&n| (n, self.value[n]))
    }

    pub fn pop_min(&mut self) -> Option<usize> {
        let node = *self.tree.first()?;
        self.take(node);
        Some(node)
    }

    pub fn remove(&mut self, node: usize) {
        let mut i = self.slot[node];
        while i > 0 {
            self.swap((i - 1) / 2, i);
            i = (i - 1) / 2;
        }
        self.take(node);
    }

    pub fn update(&mut self, node: usize, value: f32) {
        let old = std::mem::replace(&mut self.value[node], value);
        if value < old {
            self.up(self.slot[node]);
        } else if value > old {
            self.down(self.slot[node]);
        }
    }

    /// Remove the root `node`.
    fn take(&mut self, node: usize) {
        let last = self.tree.len() - 1;
        self.swap(0, last);
        self.tree.pop();
        self.slot[node] = usize::MAX;
        if !self.tree.is_empty() {
            self.down(0);
        }
    }

    fn swap(&mut self, i: usize, j: usize) {
        self.tree.swap(i, j);
        self.slot[self.tree[i]] = i;
        self.slot[self.tree[j]] = j;
    }

    fn up(&mut self, mut i: usize) {
        while i > 0 {
            let p = (i - 1) / 2;
            if self.value[self.tree[p]] < self.value[self.tree[i]] {
                break;
            }
            self.swap(p, i);
            i = p;
        }
    }

    fn down(&mut self, mut i: usize) {
        loop {
            let mut smallest = i;
            for child in [2 * i + 1, 2 * i + 2] {
                if child < self.tree.len() && self.value[self.tree[child]] < self.value[self.tree[smallest]] {
                    smallest = child;
                }
            }
            if smallest == i {
                break;
            }
            self.swap(i, smallest);
            i = smallest;
        }
    }
}
