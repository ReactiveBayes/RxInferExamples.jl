return (
    title = "Bayesian Neural Network with Universal Inference",
    description = """
    A two-layer Bayesian neural network (2 → 8 → Sigmoid) trained on 2D concentric circles via exact, relaxation-free streaming natural-gradient message passing, with predictive mean and uncertainty inferred directly through RxInfer. Built with DeltaMessagePassingRules' DetLinear (with biases folded into joint weight vectors via b = 0.0 and homogeneous coordinates), a plain smooth bijective activation with InverseFunctions.inverse, a 3-line Sigmoid likelihood node (no hand-written rules), and a minimal Join2/SplitTree vector-concatenation node. Achieves >99% test accuracy in ~5 seconds (warm) and quantifies decision-boundary epistemic mutual information and out-of-distribution logit uncertainty matching Monte Carlo.
    """,
    tags = ["universal inference", "natural gradient", "bayesian neural network", "non-conjugate", "classification", "streaming", "deterministic nodes", "uncertainty"],
    wide_output = true
)
