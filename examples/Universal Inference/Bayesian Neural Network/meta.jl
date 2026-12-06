return (
    title = "Bayesian Neural Network with Universal Inference",
    description = """
    A two-layer Bayesian neural network (2 → 8 → Sigmoid) trained on 2D concentric circles via streaming natural-gradient message passing, with predictive mean and variance inferred directly through RxInfer. Built with DeltaMessagePassingRules' DetLinear, a plain smooth bijective activation with InverseFunctions.inverse, a 3-line Sigmoid likelihood node (no hand-written rules), and a minimal Join2/SplitTree vector-concatenation node. Achieves ~99% test accuracy in about 3 seconds (warm) and quantifies both decision-boundary and out-of-distribution epistemic uncertainty.
    """,
    tags = ["universal inference", "natural gradient", "bayesian neural network", "non-conjugate", "classification", "streaming", "deterministic nodes", "uncertainty"],
    wide_output = true
)
