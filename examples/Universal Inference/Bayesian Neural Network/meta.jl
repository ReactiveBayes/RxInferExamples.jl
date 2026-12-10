return (
    title = "Bayesian Neural Network with Universal Inference",
    description = """
    A classifier should say how sure it is, not only which class it predicts. This example trains a small Bayesian neural network on two concentric rings with RxInfer, where natural-gradient message passing computes the messages of the activation function and the likelihood from their definitions. The network separates the rings; its uncertainty is highest along the class boundary, and the spread of its logit grows away from the data, in agreement with a Monte Carlo check.
    """,
    tags = ["universal inference", "natural gradient", "bayesian neural network", "non-conjugate", "classification", "streaming", "deterministic nodes", "uncertainty"],
    wide_output = true
)
