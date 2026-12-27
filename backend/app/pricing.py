"""USD per million tokens. Prices change: check https://platform.claude.com/docs/en/about-claude/pricing
and edit this table. Unknown models are priced as 0 and flagged in the dashboard."""

PRICES = {
    #                      input  output  cache_write(5m)  cache_read
    "claude-opus-5-5":    (4.00, 20.00, 5.00, 0.20),
    "claude-sonnet-5-5":  (2.00, 10.00, 2.50, 0.10),
    "claude-haiku-5-5":   (0.10,  0.50, 0.125, 0.01),
}


def cost_usd(model: str, usage: dict) -> tuple[float, bool]:
    """Return (cost, known_model) for one API call's usage block."""
    price = PRICES.get(model)
    if price is None:
        return 0.0, False
    p_in, p_out, p_cw, p_cr = price
    cost = (
        usage.get("input_tokens", 0) * p_in
        + usage.get("output_tokens", 0) * p_out
        + usage.get("cache_creation_input_tokens", 0) * p_cw
        + usage.get("cache_read_input_tokens", 0) * p_cr
    ) / 1_000_000
    return round(cost, 8), True
