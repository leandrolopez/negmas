# Manta Architecture Specification

## 1. The Math (Preferences & Pareto)

### 1.1 Linear Additive Utility Calculation

The **Linear Additive Utility Function** calculates the utility of an outcome $ \omega $ as the weighted sum of the utilities of its individual issue values.

**Formula:**

$$ U(\omega) = \text{bias} + \sum_{i=1}^{n} w_i \cdot V_i(\omega_i) $$

Where:
- $ \omega = (\omega_1, \omega_2, ..., \omega_n) $ is the outcome consisting of $ n $ issues.
- $ w_i $ is the weight assigned to issue $ i $.
- $ V_i(\omega_i) $ is the value function for issue $ i $, mapping the specific value $ \omega_i $ to a real number (utility).
- $ \text{bias} $ is a constant offset (often 0).

**Logic Flow:**
1.  **Input:** An outcome (dictionary or tuple of values).
2.  **Mapping:** For each issue in the outcome, calculate its local utility using its corresponding value function ($ V_i $).
    - If the issue is discrete, this is a dictionary lookup.
    - If continuous, it's a mathematical function (e.g., linear, polynomial).
3.  **Weighting:** Multiply each local utility by the issue's weight ($ w_i $).
4.  **Aggregation:** Sum all weighted values and add the bias.
5.  **Output:** The total utility score (float).

### 1.2 Pareto Frontier Sorting/Filtering

The **Pareto Frontier** consists of all outcomes that are not strictly "dominated" by any other outcome. An outcome $ A $ dominates $ B $ if $ A $ is at least as good as $ B $ for all agents and strictly better for at least one.

**Algorithm (Sorting/Filtering):**

1.  **Input:** A set of points (outcomes), where each point is a vector of utilities for the negotiating agents.
2.  **Pre-sorting (Heuristic):** Sort points descending by "Social Welfare" (sum of utilities) to speed up comparisons.
3.  **Filtering Loop:**
    - Initialize an empty list `frontier`.
    - Iterate through the sorted points. For each point `candidate`:
        - Compare `candidate` against all points currently in `frontier`.
        - If `candidate` is dominated by any point in `frontier`, discard it.
        - If `candidate` is not dominated, add it to `frontier`.
        - *Optimization:* Since we process by welfare descending, new points are unlikely to dominate existing frontier points (but must still be checked if they are "better" for one agent while "worse" for another).
4.  **Convex Hull (Optional Optimization):** For large datasets, compute the Convex Hull first. The Pareto Frontier is a subset of the Convex Hull's "upper-right" boundary.
5.  **Output:** A list of indices or outcomes representing the Pareto Frontier.

### 1.3 MESO (Multiple Equivalent Simultaneous Offers)

**Note:** The existing `NegMAS` SAO implementation primarily revolves around single-offer exchanges. However, the mathematical logic for generating MESO is derived from the Utility Function capabilities.

**Generation Logic:**
1.  **Target Utility:** The agent decides on a target utility level $ u_{target} $ for the current turn (based on its concession curve).
2.  **Search:** The agent searches the outcome space for all outcomes $ \omega $ such that $ |U(\omega) - u_{target}| < \epsilon $ (where $ \epsilon $ is a small tolerance).
    - Alternatively, it finds outcomes in a range $ [u_{min}, u_{max}] $.
3.  **Selection:** From the set of equivalent outcomes, select $ k $ distinct outcomes (where $ k $ is the MESO size).
    - Selection strategies can be random, or designed to maximize diversity (outcomes that are different in terms of issue values but similar in utility).
4.  **Proposal:** The agent sends this list of $ k $ outcomes as a single "offer".
5.  **Response:** The opponent selects the best outcome for themselves from the list.

**Proposed Manta Architecture for MESO:**
The `ProposeResponse` model should allow `propose(state)` to return `Union[Outcome, List[Outcome]]`.

---

## 2. The Agent Interface (`manta.core.agent`)

We are moving away from the heavy inheritance of `Negotiator` -> `GBNegotiator` -> `SAONegotiator`.

### 2.1 Abstract Methods

Every Agent must implement these core methods to participate in a protocol.

```python
from abc import ABC, abstractmethod
from typing import Union, List, Any
from pydantic import BaseModel

class AgentState(BaseModel):
    # Minimal state passed to the agent
    step: int
    time: float
    relative_time: float
    current_offer: Union[Any, None] # The offer on the table (Outcome)
    history: List[Any] # Simplified history

class AgentResult(BaseModel):
    response: str # "accept", "reject", "end", "wait"
    proposal: Union[Any, List[Any], None] = None # Outcome or List[Outcome] (MESO)
    data: dict = {}

class BaseAgent(ABC):

    @abstractmethod
    def propose(self, state: AgentState) -> AgentResult:
        """
        Called when it is the agent's turn to make an offer.
        Returns a proposal (or list of proposals).
        """
        pass

    @abstractmethod
    def respond(self, state: AgentState) -> AgentResult:
        """
        Called when the agent needs to respond to an incoming offer (state.current_offer).
        Returns 'accept', 'reject' (with optional counter-proposal), or 'end'.
        """
        pass
```

### 2.2 Lifecycle Hooks

Most hooks in NegMAS are rarely used. We will retain only the essential ones:

1.  `on_negotiation_start(state)`: To initialize internal state (e.g., concession curves) based on the specific negotiation settings.
2.  `on_error(error_details)`: To handle crashes or protocol violations gracefully.
3.  `on_negotiation_end(state)`: For learning agents to update their models based on the final result.

---

## 3. The Runner (`manta.negotiation.runner`)

The Runner replaces the `Mechanism` class. It manages the flow of the negotiation.

### 3.1 Simulation Loop Logic

The Runner executes a discrete event loop.

1.  **Initialization:** Load Agents, Utility Functions, and Protocol Rules (Deadlines).
2.  **Loop:** While not `Done`:
    a.  **Check Deadline:** If `step > max_steps` or `time > time_limit`, terminate with `Broken` or `TimedOut`.
    b.  **Determine Turn:** Identify which agent is the `Proposer` and which is the `Responder`.
    c.  **Action - Propose:** Call `Proposer.propose(state)`.
        - *Exception Handling:* If Agent crashes, catch exception, log it, and either auto-end negotiation or skip turn (configurable).
    d.  **Validation:** Check if the proposal is valid (within outcome space).
    e.  **Action - Respond:** Call `Responder.respond(state)` with the proposal.
    f.  **Process Response:**
        - `Accept`: Terminate with `Agreement`.
        - `Reject`: Continue loop. Update `current_offer` if a counter-proposal was made.
        - `End`: Terminate.
    g.  **Update State:** Increment `step`, update `history`.

### 3.2 Turn Management

-   **Standard SAO:** Alternating indices `[0, 1, 0, 1, ...]`.
-   **Indices:** The Runner maintains a `current_proposer_index`.
    -   `next_proposer_index = (current_proposer_index + 1) % num_agents`

### 3.3 Deadline Handling

Deadlines are handled essentially as a "Termination Condition" check at the start of every step.

-   **Step Limit:** `current_step >= max_steps` -> `Stop`.
-   **Time Limit:** `(now() - start_time) >= time_limit_seconds` -> `Stop`.

### 3.4 Exception Handling

To ensure the protocol doesn't freeze:
-   Wrap every call to user code (`agent.propose`, `agent.respond`) in a `try...except` block.
-   **Policy:**
    -   *Strict:* Immediate termination (`state.status = "Error"`).
    -   *Robust:* Treat exception as `No Response` or `End Negotiation`.
-   **Timeout:** Use `func_timeout` or similar mechanisms (or async/await with timeout) to prevent infinite loops within agents.

### 3.5 Pydantic Schema for Runner

```python
from pydantic import BaseModel, Field
from typing import List, Optional, Any, Literal

class NegotiationConfig(BaseModel):
    max_steps: Optional[int] = None
    time_limit: Optional[float] = None
    outcome_space: dict  # Simplified representation

class NegotiationState(BaseModel):
    running: bool = False
    step: int = 0
    start_time: float = 0.0
    current_proposer_id: str
    current_offer: Optional[Any] = None
    history: List[dict] = []
    status: Literal["ongoing", "success", "timedout", "broken"] = "ongoing"

class Runner(BaseModel):
    config: NegotiationConfig
    agents: List[BaseAgent]
    state: NegotiationState = Field(default_factory=NegotiationState)

    def run(self):
        # Implementation of the simulation loop
        pass
```

---

## 4. Addendum: Advanced Concepts & Architectures

The following concepts were identified during a deep dive into the legacy codebase and should be considered for the Manta rewrite.

### 4.1 Advanced Utility Functions (`negmas.preferences.discounted`)
Beyond Linear Additive utilities, the system must support discounting to model time pressure or negotiation costs.

*   **Linear Discounting (`LinDiscountedUFun`):**
    $$ U_{discounted}(t, \omega) = U(\omega) - \text{cost} \times f(t)^\text{power} $$
    The utility decreases by a fixed cost at each time step (or relative time).

*   **Exponential Discounting (`ExpDiscountedUFun`):**
    $$ U_{discounted}(t, \omega) = U(\omega) \times \text{discount}^{f(t)} $$
    The utility is multiplied by a discount factor ($0 < \delta < 1$) raised to the power of time.

**Recommendation:** The Pydantic `UtilityFunction` schema should include fields for `discount_type` ("linear", "exponential"), `discount_factor`, and `time_variable` (step vs real time).

### 4.2 Outcome Space Types (`negmas.outcomes`)
The outcome space is not just a list of issues. It can be:

1.  **Cartesian:** The product of independent issues (Discrete, Continuous, or Categorical).
2.  **Discrete/Enumerated:** A specific list of valid outcomes (useful for non-structured negotiations).
3.  **Dependent:** Issues where the validity of one depends on the value of another (e.g., "Car Model" depends on "Car Make").

**Recommendation:** Manta should abstract this into a `OutcomeSpace` model that validates proposals.

### 4.3 The BOA Architecture (`negmas.gb.negotiators.modular`)
Legacy NegMAS uses a "BOA" (Bidding, Opponent Modeling, Acceptance) pattern for modular agents.

*   **Bidding (Offering) Strategy:** Decides *what* to propose next (e.g., Concession curve, Niceness, Tit-for-Tat).
*   **Opponent Modeling:** Estimates the opponent's utility function, reserved value, or future moves based on history.
*   **Acceptance Strategy:** Decides whether to accept the current offer (e.g., $U(offer) \ge U(next\_proposal)$).

**Recommendation:** While Manta agents can be monolithic, providing a `ModularAgent` class that accepts `OfferingStrategy`, `OpponentModel`, and `AcceptanceStrategy` components would greatly enhance reusability.

### 4.4 Generalized Bargaining (GB) Mechanisms
The legacy `GBMechanism` supports parallel execution threads (`GBThread`).
*   **Parallel Execution:** In multi-lateral negotiations, an agent might be negotiating with multiple opponents simultaneously.
*   **Thread State:** Each "thread" (negotiation pair) maintains its own state (`accepted_offers`, `new_offer`).

**Recommendation:** For Manta's Phase 3 (Runner), consider if we need to support *1-to-N* negotiations (one agent negotiating with many simultaneously) or just *N-way* single negotiation. If 1-to-N, the Agent State must track multiple "threads".
