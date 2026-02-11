import math, random
from collections import defaultdict

class MMC_Solver:
    def __init__(self, edges, n_vertices, epsilon ):
        self.edges = edges
        self.n_vertices = n_vertices
        self.epsilon = epsilon

        # self.adj: Forward graph (u -> v)
        # self.rev_adj: Backward graph (v -> u)
        self.adj = defaultdict(list)
        self.rev_adj = defaultdict(list)

        # keeps track of the weights to query w(i,j) in O(1).
        self.weights = {}

        # W_max is crucial for determining our runtime and regularization.
        self.w_max = 0

        for u, v, w in edges:
            self.adj[u].append(v)
            self.rev_adj[v].append(u)
            self.weights[(u, v)] = w
            self.w_max = max(self.w_max, abs(w))

    def bfs(self, start_node, graph):
        """
        Helper for ADIAM.
        Returns the maximum distance found from start_node in the given graph.
        """
        visited = set()
        queue = [(start_node, 0)] # Store (node, distance)
        visited.add(start_node)
        max_dist = 0

        while queue:
            u, dist = queue.pop(0)
            max_dist = max(max_dist, dist)

            # 'graph' will be either self.adj or self.rev_adj
            for v in graph[u]:
                if v not in visited:
                    visited.add(v)
                    queue.append((v, dist + 1))

        return max_dist

    def get_diameter(self):
        """
        Implements ADIAM.
        Approximates graph diameter by running BFS forward and backward from an arbitrary node.
        """
        # Pick arbitrary node 0 (assuming graph is strongly connected)
        arbitrary_node = 0

        # Max distance FROM node 0 (using forward graph)
        d_out = self.bfs(arbitrary_node, self.adj)

        # Max distance TO node 0 (using backward graph)
        d_in = self.bfs(arbitrary_node, self.rev_adj)

        # The approximation is the sum of both directions
        return d_out + d_in

    def log_sum_exp(self, vals):
        """
        Computes log(sum(exp(x) for x in vals)) safely.
        Essential for Remark 6.3 to avoid overflow.
        """
        if not vals:
            return -float("inf")
        max_val = max(vals)
        # The trick: pull out max_val to keep exponentials small
        # log(sum(e^x)) = M + log(sum(e^{x-M}))
        sum_exp = sum(math.exp(v - max_val) for v in vals)
        return max_val + math.log(sum_exp)

    def balance_matrix(self, d):
        """
        Phase 1: Optimization via Random Osborne.
        We find vector x such that the matrix is approximately balanced.
        """
        m = len(self.edges)

        # 1. Calculate parameters (Theorem 4.8)
        # eta controls the 'sharpness' of the approximation.
        # We use the formula from the paper: eta = (2.5 * log(m)) / epsilon
        self.eta = (2.5 * math.log(m)) / self.epsilon

        # 2. Initialize potentials x to zero
        # x is size n_vertices.
        x = [0.0] * self.n_vertices

        # 3. Iteration Count

        iterations = int(5 * self.n_vertices * math.log(self.n_vertices + 1))

        # 4. Random Osborne Loop
        for _ in range(iterations):
            # Pick a random vertex k
            k = random.randint(0, self.n_vertices - 1)

            # --- Calculate Log-Inflow (Row Sum) ---
            # Sum over u in rev_adj[k]: exp(x_u - x_k - eta * w_uk)
            # log(Inflow) = log_sum_exp( [x_u - x_k - eta * w_uk] )
            #             = -x_k + log_sum_exp( [x_u - eta * w_uk] )

            in_terms = []
            for u in self.rev_adj[k]:
                # Recall: K_uk = exp(-eta * w_uk)
                # We work in log domain: val = x_u - eta * w(u, k)
                w_uk = self.weights[(u, k)]
                val = x[u] - (self.eta * w_uk)
                in_terms.append(val)

            # --- Calculate Log-Outflow (Column Sum) ---
            # Sum over v in adj[k]: exp(x_k - x_v - eta * w_kv)
            # log(Outflow) = x_k + log_sum_exp( [ -x_v - eta * w_kv ] )

            out_terms = []
            for v in self.adj[k]:
                w_kv = self.weights[(k, v)]
                val = -x[v] - (self.eta * w_kv)
                out_terms.append(val)

            # If a node has no incoming or outgoing edges, skip it (can't balance)
            if not in_terms or not out_terms:
                continue

            log_inflow_partial = self.log_sum_exp(in_terms)  # This is log(Inflow) + x_k
            log_outflow_partial = self.log_sum_exp(
                out_terms
            )  # This is log(Outflow) - x_k

            # The update rule (derived from making Inflow == Outflow):
            # x_new = x_old + 0.5 * (log(Inflow) - log(Outflow))
            # Substitute:
            # x_new = x + 0.5 * ( (log_in_part - x) - (log_out_part + x) )
            # x_new = x + 0.5 * ( log_in_part - log_out_part - 2x )
            # x_new = 0.5 * (log_in_part - log_out_part)

            x[k] = 0.5 * (log_inflow_partial - log_outflow_partial)

        return x

    def get_flow_matrix(self, x):
        """
        Converts potentials x back into the flow matrix P.
        P_ij = exp(x_i - x_j - eta * w_ij) / Total_Mass
        """
        P = {}

        # We perform a pass to find the max exponent for numerical safety
        max_exponent = -float("inf")

        # We only care about existing edges
        for (u, v), w in self.weights.items():
            # exponent = x_u - x_v - eta * w
            val = x[u] - x[v] - (self.eta * w)
            max_exponent = max(max_exponent, val)

        total_mass = 0.0

        # Now compute P unnormalized
        for (u, v), w in self.weights.items():
            val = x[u] - x[v] - (self.eta * w)
            # Shift by max_exponent to avoid overflow/underflow relative to largest term
            prob = math.exp(val - max_exponent)
            P[(u, v)] = prob
            total_mass += prob

        # Normalize so sum(P) == 1
        if total_mass > 0:
            for key in P:
                P[key] /= total_mass

        return P

    def round_q_circ(self, P):
        """
        Phase 2a: RoundQCirc.
        Corrects the 'leakage' in the flow matrix P by routing excess flow
        through a hub vertex (node 0) using shortest paths.
        """
        # 1. Calculate Net Flow Imbalance for every node
        # balance[u] = Inflow - Outflow
        balance = [0.0] * self.n_vertices

        for (u, v), flow in P.items():
            balance[v] += flow  # Inflow
            balance[u] -= flow  # Outflow

        # 2. Identify Surplus and Deficit nodes
        # Surplus: Nodes that have too much inflow (needs to send flow to Hub)
        # Deficit: Nodes that have too much outflow (needs to receive flow from Hub)
        # We define a small tolerance for floating point errors
        tolerance = 1e-9
        surplus_nodes = {u: bal for u, bal in enumerate(balance) if bal > tolerance}
        deficit_nodes = {u: -bal for u, bal in enumerate(balance) if bal < -tolerance}

        # 3. "Virtual" Routing
        # The paper says we route flow surplus -> hub -> deficit.
        # In a full implementation, we would physically add these edges to P.
        # However, for the decomposition step (round_cycle), we only need to traverse
        # edges with positive flow.

        # We can simulate this by adding 'virtual' flow to P along the shortest paths
        # to/from the hub (node 0).

        # We need shortest paths trees to/from node 0.
        # Since BFS is unweighted, we use it (assuming small integer weights or
        # just for structural connectivity). The paper actually allows
        # approximate shortest paths.

        # Helper to get parent pointers for path reconstruction
        def get_shortest_path_tree(start_node, graph):
            parents = {start_node: None}
            queue = [start_node]
            while queue:
                u = queue.pop(0)
                for v in graph[u]:
                    if v not in parents:
                        parents[v] = u
                        queue.append(v)
            return parents

        # Tree for paths TO node 0 (using reverse graph to find parents)
        to_hub_parents = get_shortest_path_tree(0, self.rev_adj)
        # Tree for paths FROM node 0
        from_hub_parents = get_shortest_path_tree(0, self.adj)

        # 4. Add corrective flow to P
        # For every surplus node u, route 'amt' flow u -> ... -> 0
        for u, amt in surplus_nodes.items():
            curr = u
            while curr != 0 and curr in to_hub_parents:
                parent = to_hub_parents[
                    curr
                ]  # parent in rev_graph is next node in forward path
                # Path u -> parent -> ... -> 0? No, rev_adj[u] contains v implies v->u.
                # Wait, BFS on rev_adj gives paths TO source.
                # If parent = to_hub_parents[curr], it means parent -> curr exists in rev_graph
                # which means curr -> parent exists in forward graph.
                # So we move curr -> parent.

                next_node = to_hub_parents[curr]
                if next_node is None:
                    break

                # Add flow to P
                P[(curr, next_node)] = P.get((curr, next_node), 0.0) + amt
                curr = next_node

        # For every deficit node v, route 'amt' flow 0 -> ... -> v
        for v, amt in deficit_nodes.items():
            # We need to trace from 0 down to v.
            # Using parent pointers from 0 is tricky because we need to go 0 -> child -> ... -> v
            # Easier trick: just add the flow path by backtracking from v to 0
            curr = v
            while curr != 0 and curr in from_hub_parents:
                parent = from_hub_parents[
                    curr
                ]  # parent -> curr exists in forward graph

                # Add flow to P
                P[(parent, curr)] = P.get((parent, curr), 0.0) + amt
                curr = parent

        return P

    def round_cycle(self, P):
        """
        Phase 2b: RoundCycle.
        Decomposes the flow P into cycles and returns the one with minimum mean weight.
        """
        # Filter P to only keep edges with significant flow
        # This speeds up the search significantly.
        threshold = 1e-10
        adj_flow = defaultdict(list)
        for (u, v), flow in P.items():
            if flow > threshold:
                adj_flow[u].append(v)

        visited = set()
        recursion_stack = set()
        path = []

        best_cycle = []
        min_mean_weight = float("inf")

        def get_cycle_mean(cycle_nodes):
            total_w = 0
            for i in range(len(cycle_nodes)):
                u = cycle_nodes[i]
                v = cycle_nodes[(i + 1) % len(cycle_nodes)]
                total_w += self.weights.get((u, v), 0)
            return total_w / len(cycle_nodes)

        # Iterative DFS to avoid recursion depth issues
        # We need to find *all* simple cycles in this flow graph.

        # Practical simplification:
        # Instead of full cycle decomposition (which modifies flows),
        # we can just run a DFS to find cycles. Because the probability mass
        # concentrates heavily on the optimal cycle (see Fig 1 in paper),
        # the "heavy" edges usually form the optimal cycle directly.

        def dfs(start_node):
            nonlocal min_mean_weight, best_cycle

            stack = [(start_node, iter(adj_flow[start_node]))]
            visited.add(start_node)
            recursion_stack.add(start_node)
            path.append(start_node)

            while stack:
                parent, children = stack[-1]
                try:
                    child = next(children)
                    if child in recursion_stack:
                        # Cycle detected!
                        # Extract cycle from path
                        try:
                            index = path.index(child)
                            cycle = path[index:]
                            mean_w = get_cycle_mean(cycle)
                            if mean_w < min_mean_weight:
                                min_mean_weight = mean_w
                                best_cycle = list(cycle)
                        except ValueError:
                            pass
                    elif child not in visited:
                        visited.add(child)
                        recursion_stack.add(child)
                        path.append(child)
                        stack.append((child, iter(adj_flow[child])))
                except StopIteration:
                    stack.pop()
                    recursion_stack.remove(parent)
                    path.pop()

        for i in range(self.n_vertices):
            if i not in visited and i in adj_flow:
                dfs(i)

        return best_cycle, min_mean_weight

    def solve(self):
        # Phase 0: Setup
        print("Calculating Diameter...")
        d = self.get_diameter()
        if d == 0:
            d = 1  # Avoid division by zero

        print("Phase 1: Balancing Matrix...")
        # Run Matrix Balancing
        # Note: self.eta is set inside balance_matrix
        potentials_x = self.balance_matrix(d)

        # Get the "Fluid" Flow P
        P = self.get_flow_matrix(potentials_x)

        print("Phase 2: Rounding...")
        # Fix leakages
        P_fixed = self.round_q_circ(P)

        # Find the best cycle
        cycle, mean_weight = self.round_cycle(P_fixed)

        return cycle, mean_weight
