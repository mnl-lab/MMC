import math
from solver import MMC_Solver  


def run_arbitrage_simulation():
    print("--- Currency Arbitrage Simulation using AMMC ---\n")

    # 1. Define Exchange Rates (Source, Target, Rate)
    # A cycle with product > 1.0 means profit.
    # Let's plant a profitable loop: USD -> EUR -> GBP -> USD
    # 0.92 * 0.85 * 1.30 = 1.0166 (approx 1.66% profit per loop)
    market_rates = [
        ("USD", "EUR", 0.92),
        ("EUR", "GBP", 0.85),
        ("GBP", "USD", 1.30),  # The profitable leg
        ("EUR", "JPY", 158.5),  # Distraction paths
        ("JPY", "USD", 0.006),
        ("USD", "CAD", 1.36),
        ("CAD", "USD", 0.73),  # Loss cycle (1.36 * 0.73 = 0.992)
        ("GBP", "JPY", 185.0),
        ("JPY", "GBP", 0.0053),
    ]

    # 2. Build the Graph
    # Extract unique currencies to map them to integers 0..N-1
    currencies = set()
    for u, v, _ in market_rates:
        currencies.add(u)
        currencies.add(v)

    # Create mapping: Name -> Integer and Integer -> Name
    currency_list = list(currencies)
    name_to_id = {name: i for i, name in enumerate(currency_list)}
    id_to_name = {i: name for i, name in enumerate(currency_list)}

    n_vertices = len(currency_list)
    solver_edges = []

    print(f"Graph Nodes ({n_vertices}): {currency_list}")
    print("Building graph with weight = -ln(rate)...")

    for u, v, rate in market_rates:
        u_id = name_to_id[u]
        v_id = name_to_id[v]

        # TRANSFORMATION: Weight = -ln(rate)
        # Minimum Mean Cycle of these weights corresponds to
        # Maximum Geometric Mean of the rates.
        weight = -math.log(rate)

        solver_edges.append((u_id, v_id, weight))

    # 3. Run the AMMC Solver
    # Epsilon determines accuracy. For arbitrage, we want high precision
    # to detect small margins, so we use a small epsilon.
    epsilon = 1e-4
    solver = MMC_Solver(solver_edges, n_vertices, epsilon)

    print("\nRunning AMMC Solver...")
    cycle_ids, mean_weight = solver.solve()

    # 4. Interpret Results
    if not cycle_ids:
        print("\nNo cycle found (graph might be acyclic or disconnected).")
        return

    print("\n--- Results ---")

    # Convert integer IDs back to currency names
    cycle_names = [id_to_name[i] for i in cycle_ids]

    # Calculate theoretical profit
    # The solver returns mean_weight = -(1/k) * sum(ln(rates))
    # Average Return per Trade = exp(-mean_weight)
    avg_return = math.exp(-mean_weight)
    profit_percent = (avg_return - 1) * 100

    print(f"Optimal Cycle Found: {' -> '.join(cycle_names)} -> {cycle_names[0]}")
    print(f"Solver Mean Weight: {mean_weight:.6f}")

    if mean_weight < 0:
        print(f"\n[OPPORTUNITY DETECTED] Negative mean weight indicates profit!")
        print(f"Theoretical Return per Trade: {avg_return:.5f} (rate multiplier)")
        print(f"Profit per Transaction in Cycle: {profit_percent:.4f}%")

        # Verify the math manually for the user
        total_rate_product = 1.0
        print("\nVerification:")
        for i in range(len(cycle_names)):
            u = cycle_names[i]
            v = cycle_names[(i + 1) % len(cycle_names)]
            # Find the rate for this specific edge
            r = next(r for s, t, r in market_rates if s == u and t == v)
            print(f"  {u} -> {v}: x {r}")
            total_rate_product *= r

        print(f"  Total Cycle Product: {total_rate_product:.5f}")
    else:
        print("\n[NO ARBITRAGE] The best cycle has a positive mean weight (Loss).")
        print(f"Best available cycle yields loss of: {profit_percent:.4f}%")


if __name__ == "__main__":
    run_arbitrage_simulation()
