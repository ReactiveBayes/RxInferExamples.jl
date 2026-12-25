return (
    title = "Global Variables in Custom Rules",
    description = """
    A rule is a small function that RxInfer calls once per node and iteration, and a global variable that is not `const` makes every read of it, and every operation on its value, dynamic. This example writes a custom rule that loops over a grid of levels, first reading the grid from an ordinary global, and measures the cost: about ten times slower rule calls with more than a thousand allocations each, and an inference more than twice as slow. It then gives the rule its grid without an ordinary global, as a const or typed global, as a field of the algorithm, and as a service of the rule context, and keeps its working memory in the rule's scratch instead of a global cache. All variants give the same posterior.
    """,
    tags = ["making inference faster", "performance", "custom rules", "algorithms", "rule context", "scratch", "benchmarking"]
)
