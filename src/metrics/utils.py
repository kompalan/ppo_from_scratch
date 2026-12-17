def print_graph(fn, depth=0, seen=None, max_depth=12):
    seen = set() if seen is None else seen
    if fn is None or fn in seen or depth > max_depth:
        return
    seen.add(fn)
    name = type(fn).__name__
    if hasattr(fn, "variable"):                      # a leaf, i.e. a parameter
        name += f"  <- param {tuple(fn.variable.shape)}"
    print("  " * depth + name)
    for nxt, _ in fn.next_functions:
        print_graph(nxt, depth + 1, seen, max_depth)
