def numerical_delta(model, epsilon=1e-4):
    original = model.S0
    model.S0 = original + epsilon
    price_up = model.call_price()

    model.S0 = original - epsilon
    price_down = model.call_price()

    model.S0 = original
    return (price_up - price_down) / (2 * epsilon)
