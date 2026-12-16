def apply_weight_decay(parameters: list[list[float]], gradients: list[list[float]], 
                       lr: float, weight_decay: float, apply_to_all: list[bool]) -> list[list[float]]:
    """
    Apply weight decay (L2 regularization) to parameters.
    
    Args:
        parameters: List of parameter arrays
        gradients: List of gradient arrays
        lr: Learning rate
        weight_decay: Weight decay factor
        apply_to_all: Boolean list indicating which parameter groups get weight decay
    
    Returns:
        Updated parameters
    """
    # Your code here
    updated_parameters: list[list[float]] = []

    for param_group, grad_group, should_decay in zip(
        parameters, gradients, apply_to_all
    ):
        if len(param_group) != len(grad_group):
            raise ValueError(
                "Each parameter group must have the same length as its gradient group."
            )

        # * 
        if should_decay:
            updated_group = [
                param - lr * (grad + weight_decay * param)
                for param, grad in zip(param_group, grad_group)
            ]
        else:
            updated_group = [
                param - lr * grad
                for param, grad in zip(param_group, grad_group)
            ]

        updated_parameters.append(updated_group)

    return updated_parameters