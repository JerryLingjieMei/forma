//! Undirected connected components of an edge list.

/// The root of `i`'s set in the forest `parent`, halving paths on the way.
pub fn find(parent: &mut [usize], mut i: usize) -> usize {
    while parent[i] != i {
        parent[i] = parent[parent[i]];
        i = parent[i];
    }
    i
}

/// Joins the sets of `a` and `b` under the smaller root.
pub fn union(parent: &mut [usize], a: usize, b: usize) {
    let (a, b) = (find(parent, a), find(parent, b));
    parent[a.max(b)] = a.min(b);
}

/// The component label of each of `node_count` nodes, numbered in order of the components' smallest
/// nodes (isolated nodes included): union-find rooted at each component's smallest node.
pub fn component_labels(edges: &[[usize; 2]], node_count: usize) -> Result<Vec<usize>, String> {
    let mut parent: Vec<usize> = (0..node_count).collect();
    for &[a, b] in edges {
        if a >= node_count || b >= node_count {
            return Err(format!(
                "component_labels: edge [{a}, {b}] outside {node_count} nodes"
            ));
        }
        union(&mut parent, a, b);
    }
    let mut labels = vec![0; node_count];
    let mut count = 0;
    for node in 0..node_count {
        let top = find(&mut parent, node);
        if top == node {
            labels[node] = count;
            count += 1;
        } else {
            labels[node] = labels[top];
        }
    }
    Ok(labels)
}
