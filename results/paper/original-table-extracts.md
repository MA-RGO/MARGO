# Original manuscript table extracts

Page extracts from main_clean.pdf retain nearby prose and PDF reading order. Consult paper/MARGO_Full.pdf for revised wording and layout. The added Table 5a is in finetuning_drl.csv.

## Original Table 1

    Table 1. Closest offloading works. L local execution, M MEC server, V another vehi-
    cle over V2V, D DAG precedence, I interference-dependent V2I rate, Q per-resource
    availability tracked in the schedule; Y yes, N no, ? unclear in the full text, – not
    determinable from the abstract, † abstract only. Enc.: S recurrent sequence encoder,
    T Transformer, G+S graph network followed by a recurrent encoder, Gp graph net-
    work trained apart from the policy, Gi graph of the computing nodes rather than the
    DAG, G graph encoder trained with the policy. Last column: meta-training procedure;
    adaptation objective.
    Work
    L M V D I Q Enc. Meta-learning; adaptation objective
    MRLCO [47]
    Y Y N Y N Y
    S
    first-order; PPO with value head
    MRLATO [58]
    Y Y N Y N Y
    S
    first-order MAML; PPO with value
    GASTO [21]
    Y Y N Y N Y G+S inner/outer; PPO, adaptive KL, critic
    ALR-MRL [56]
    Y Y N Y N Y
    S
    adaptive step; PPO with value
    GTrXL-PR [22] Y Y N Y ? Y
    T
    Reptile; PPO with critic
    DAMRL [25]
    Y Y N Y N Y
    Gp
    context inference
    FedMAGS [15]
    Y Y N Y N Y G+S MAML, federated; PPO with value
    DMRLC [34]
    Y Y N Y N Y G+S meta-RL; TRPO with value
    GMRLO [55]
    Y Y N N Y ?
    Gi
    meta-PPO; PPO, value, entropy
    Fan et al.† [9]
    Y Y Y –
    –
    – none none (optimization)
    DVTP [8]
    Y Y Y Y N Y
    Gp
    none (DRL)
    MARGO
    Y Y Y Y Y Y
    G
    first-order; critic-free PPO, imitation
    best solution found so far. Meta-SAGE [44] meta-learns a scale-aware embed-
    ding module around such EAS-style adaptation, including its self-imitation term,
    and DIMES [35] meta-learns an initialization for per-instance fine-tuning. These
    search methods target routing, knapsack, graph, and job-shop problems, whose
    cost does not depend on wireless links or shared transfer queues.
    Positioning of MARGO. Fan et al. [9] and DVTP [8] use a local processor,
    edge servers, and other vehicles too, but neither learns across task sets, and
    DVTP does not model V2I interference. No meta-RL method in Table 1 places
    DAG subtasks over these three sites with tracked queues and interference on
    the V2I rate, judging by their full texts (only abstracts for SMRL-MTO [6] and
    VMRL [41]). Where these methods encode the DAG with a graph network, a re-
    current encoder rereads its output in a fixed order, or the network is pretrained
    and kept fixed. MARGO’s graph encoder, CRANE, is meta-trained with the
    policy, takes critical-path ranks as node features, and sets the decoder’s memory
    and initial state directly (Table 13). Its adaptation fits no value function, com-
    pares each sampled plan step by step with the argmax plan on the same DAG,
    and imitates the best plan found so far for each DAG. Greedy baselines [37,17,23]
    compare whole sequences instead, and the best-plan imitation follows EAS [13].
    EAS, Meta-SAGE, and DIMES adapt to each instance separately, while MARGO
    adapts one set of weights to all DAGs of a new task set together.


## Original Table 2

    Table 2. Main notation.
    Symbol
    Description
    G = (V, E), n
    application DAG and its number of subtasks
    P(i), S(i)
    predecessors and successors of subtask i
    Din
    i , Dout
    i
    input and result size of subtask i (bytes)
    ai ∈{0, 1, 2}
    site of i: requesting vehicle, MEC server, helper
    σ = (σ1, . . . , σn)
    order in which subtasks are placed
    fV, fM, fH
    processing rates of vehicle, MEC server, helper (bytes/s)
    N, ¯
    N
    number of V2I interferers and its mean
    rI(N), rS
    V2I and V2V (sidelink) transfer rates (bytes/s)
    τ q
    i , Φq
    service time of i on queue q; free time of q
    F q
    i , FTi
    finish time on queue q; result time at the vehicle
    Ai, ˆAi
    predecessor-ready times for local/helper and MEC upload
    T(G, a; N)
    makespan of plan a
    Ei, di, ψi
    energy, soft deadline, and criticality-weighted tardiness of i
    wT, wE, wD
    weights of makespan, energy, and tardiness
    Ω(G, a; N)
    weighted cost of plan a
    tmin, tmax, Emin
    G
    , Emax
    G
    per-DAG normalization constants
    3
    System Model
    This section describes the vehicular edge system: the sites, the applications, the
    radio links, the queues through which subtasks are served, and the energy and
    deadline accounts of a plan. The optimization problem is stated in Section 4.1
    and its MDP in Section 4.2. Table 2 lists the main symbols.
    3.1
    System Overview
    A requesting vehicle executes one application at a time, and each of its subtasks
    runs on one of three sites indexed by k ∈{0, 1, 2}. Site 0 is the requesting
    vehicle. Site 1 is an MEC server behind a roadside unit, reached over a vehicle-
    to-infrastructure (V2I) link, and site 2 is a nearby helper vehicle reached over
    a vehicle-to-vehicle (V2V) link. Processing rates are in bytes per second, so the
    input size of a subtask also sets its load. The requesting vehicle processes data
    at fV = 220 B/s and the MEC server at fM = 5fV.
    The assumptions behind the model are collected in Section 4.1.
    Relation to prior system models. GMRLO [55] summed V2I interference over
    moving vehicles without DAG structure, and DVTP [8] treated vehicles as sites
    with per-processor queues but no interference term. Fan et al. [9] let a vehicle
    compute locally or offload over V2I or V2V by optimization. Our geometry is
    simpler than that of GMRLO and DVTP. What it adds is a V2I rate that varies
    from DAG to DAG within a task set, together with a helper at a fixed V2V rate.
    Per-resource queues, used by every subtask of the DAG, couple the decisions
    across the three sites.


## Original Table 3

    Table 3. Method notation (Table 2 covers Section 3)
    θ, θ(m)
    meta-parameters
    Dk, D∗training set k, new set
    ϕ, ϕold
    task params., sampling copy
    B, S
    batch, plans per DAG
    πθ, Vϕ
    policy, value head
    ¯a, ¯rt
    argmax plan, its step reward
    τ max
    G
    longest service time of G
    bt
    argmax return-to-go
    ci
    critical-path features
    δt, At
    residual, advantage
    mi, g
    node memory, graph vector
    Rt
    reward-to-go
    ut
    clocks at step t
    µ, ς
    advantage mean, std.
    ξt
    probability ratio
    I∗
    incumbent buffer
    ϵ
    PPO clip range
    ainc(G) incumbent of G
    β, cv
    imitation, value-loss weight
    sinc
    t
    incumbent state
    λGAE
    GAE parameter
    C(G)
    candidate plans
    ηin, ηout, ηad learning rates
    U
    steps per batch
    M, I
    task sets per iteration, iterations
    K
    adaptation updates
    st, rt, γ
    MDP state, reward, discount
    π
    placement policy
    network is involved, and the plans are those of greedy, of the three single-site
    placements, and of uniform random placement with three seeds. The weights are
    then set so that each term holds a chosen share of the total weighted magnitude
    at greedy over these task sets. Greedy’s sums are −2.806, −0.765, and −13.85 for
    the makespan, energy, and tardiness terms. For a 60, 20, and 20 % split, wT = 1,
    wE = 0.2
    0.6 · 2.806/0.765 = 1.223, and wD = 0.2
    0.6 · 2.806/13.85 = 0.0675, which give
    weighted magnitudes of 2.81, 0.94, and 0.94 at greedy. The shares belong to the
    reference policy and to these task sets. Under uniform random placement the
    same weights give about 58, 9, and 33 %. Greedy’s deadline miss rate is 0.660 on
    the meta-training task sets against 0.4615 on set 4, so the tardiness term weighs
    less on set 4. The weights fix an exchange rate at one reference point and are
    not a result of this paper. No experiment here uses them, and the evaluation of
    Section 5 keeps w = (1, 0, 0) (Section 5.5).
    4.3
    Policy Network
    The policy is an encoder–decoder network in the graph-to-sequence form of
    Graph2Seq [54]. Its encoder, CRANE, turns the DAG into one vector per sub-
    task and one vector for the whole graph. The subtask vectors form the decoder’s
    attention memory and the graph vector sets its initial state; no recurrent en-
    coder reads the DAG as a sequence. The encoder is trained by the placement
    loss itself, and no fixed subtask order is imposed on its output a second time.
    The decoder places the subtasks in the order σ, one site at a time.
    Input and critical-path features. Let xi ∈R48 be the encoding of subtask i from
    Section 4.2. Its seven service times are divided by the longest single service time
    of the DAG,
    τ max
    G
    = max
    i∈V
    max
    q
    τ q
    i ,
    (16)


## Original Table 4

    Table 4. Parameters of meta-training and adaptation
    Symbol Meaning
    Meta-training Adaptation
    S
    plans per DAG and batch
    10
    10
    |B|
    plans per batch (100 DAGs)
    1000
    1000
    M
    task sets per iteration
    10
    –
    I
    meta-training iterations
    2000 + 901
    –
    K
    adaptation updates
    –
    100
    U
    Adam steps per batch
    3
    1
    ϵ
    PPO clip range
    0.2
    0.3
    γ, λGAE discount, GAE parameter
    0.99, 0.95
    0.99, 0.95
    ηin, ηout inner, outer learning rate
    5 × 10−4 each –
    ηad
    adaptation learning rate
    –
    5 × 10−4
    ϵAdam
    Adam constant
    10−8
    10−5
    cv
    value-loss weight
    0.5
    0
    β
    imitation weight
    –
    1
    –
    gradient-norm clip
    0.5
    0.5
    –
    advantage baseline
    value head
    bt of Equation (24)
    –
    cost weights w (reported policy) (1, 0, 0)
    (1, 0, 0)
    Adaptation loss. The two terms form the adaptation loss
    L(ϕ) = LCLIP(ϕ) + β LIL(ϕ),
    (29)
    and each gradient step applies Adam to L on the full batch, with the global
    gradient norm clipped and no entropy bonus. With U = 1 the ratio equals one
    on the only step taken on each batch, so ϵ does not bind; only the gradient-norm
    clip acts. Plans drawn only to score the adapted policy never enter the buffer.
    Each update adds one argmax decode and simulation per DAG and one teacher-
    forced pass over the incumbent per gradient step, and the buffer holds one plan
    per DAG of D∗. Algorithm 1 summarizes both phases, and Table 4 lists their
    parameters.
    4.6
    Design Rationale
    Why meta-learning. The conditions that decide a good placement change be-
    tween task sets. Task sets differ in the width and edge density of their DAGs
    (Section 3.2), and within one set the interferer count changes the V2I rate from
    DAG to DAG. A list scheduler applies the same rule to every set, and a sin-
    gle DRL policy trained on all training sets together minimizes their average
    loss without accounting for the updates it may later receive on a new set. Per-
    instance search tunes a policy to one DAG at a time [2,13] and starts again on
    every new DAG. Meta-learning [10,30] trains an initialization across task sets so
    that a bounded number of gradient updates on a new set can specialize it. A new
    task set then costs a fixed budget of K updates instead of a full training run.
    Section 5 compares it against sampling from the same initialization, against PPO


## Original Table 5

    Table 5. Mean makespan (s) on the development set and the five test sets, with all
    three sites. Set 4 is the development set. Learned rows give mean±sd over adaptation
    runs (n = 6 on set 4, n = 3 elsewhere; best-of-1100 n = 1). K is the number of
    adaptation updates. aTrained for 2000 iterations, against 2901 for MARGO.
    Method
    Set 4
    Set 8
    Set 12
    Set 16
    Set 20
    Set 24
    Fixed plans and heuristics (deterministic unless marked)
    All local
    1432.01
    1418.59
    1478.06
    1409.53
    1450.18
    1496.21
    All MEC
    2815.99
    2775.29
    2928.14
    2691.70
    2830.88
    2948.75
    All helper (V2V)
    1540.27
    1494.75
    1520.75
    1500.13
    1617.27
    1543.69
    Random (10 seeds)
    1353.94±153.78 1224.68±171.03 1148.71±192.09 1286.63±145.03 1546.02±127.27 1179.85±181.53
    Round-robin
    1176.40
    1065.64
    1061.21
    1143.43
    1447.13
    1105.08
    Greedy earliest finish
    683.25
    629.22
    606.76
    650.01
    780.42
    610.68
    HEFT, insertion
    676.43
    624.52
    604.31
    631.20
    765.22
    606.60
    CPOP, insertion
    679.23
    631.53
    630.08
    667.25
    761.57
    648.88
    PEFT, insertion
    709.99
    656.33
    637.44
    657.32
    807.00
    641.17
    Local search (1100 plans)
    673.54
    613.80
    595.19
    636.04
    770.50
    600.43
    Learned policies (mean±sd over adaptation runs)
    Best of 1100 samples from θ
    691.58
    622.74
    599.82
    640.75
    799.77
    603.23
    Bi-LSTM, PPO adaptationa
    715.90±12.80
    663.09±4.10
    633.23±2.30
    658.48±1.75
    795.10±0.67
    637.18±4.17
    θ, PPO adaptation (R1)
    682.75±2.68
    623.01±1.45
    603.86±2.20
    641.30±1.15
    780.68±0.66
    608.05±2.53
    MARGO, no update (K = 0)
    750.32±1.46
    669.27±0.20
    637.64±0.78
    680.84±1.08
    862.14±0.63
    637.80±0.54
    MARGO, K = 20
    687.77±1.32
    630.09±2.38
    609.10±1.23
    643.91±1.51
    785.71±1.87
    612.71±1.44
    MARGO, K = 100
    670.79±0.69
    608.81±1.61
    591.12±0.94
    629.22±2.64
    769.65±1.61
    593.65±0.29
    MARGO incumbent, K = 100
    669.02±0.63
    607.13±1.66
    587.73±0.34
    627.53±1.31
    767.83±1.50
    591.37±0.39
    greedy, and for the three single-site plans. The list scheduler ordered by HEFT
    rank gives the same values as greedy on all six sets. For random placement,
    round-robin, insertion-based HEFT, CPOP, PEFT, and local search, only the
    makespan was recorded, so these planners are compared on the makespan alone.
    5.2
    Comparison with Baselines
    Table 5 compares MARGO with the baselines of Section 5.1. After 100 updates,
    MARGO’s sampled plans are shorter than greedy’s on all six sets, by 12.46 s on
    set 4 and by 20.40, 15.64, 20.80, 10.77, and 17.03 s (1.38 to 3.24 %) on the test
    sets 8 to 24. They are also shorter than those of local search, which evaluates
    1100 plans per DAG, on every set. On set 20 the margin is only 0.85 s, against
    a standard deviation of 1.61 s of MARGO’s three runs, and with snapshot 3000
    local search is lower there (Section 5.1). The margin over greedy is smallest on
    set 20, where both insertion schedulers do better than MARGO: HEFT reaches
    765.22 s and CPOP 761.57 s, against 769.65 s after 100 updates and 767.83 s for
    MARGO’s incumbent. On the other five sets no heuristic is below MARGO. The
    closest are local search on sets 4, 8, 12, and 24 and insertion HEFT on set 16,
    which is 1.98 s above MARGO there, against a standard deviation of 2.64 s over
    MARGO’s three runs. The single-site plans, round-robin, and random placement
    all exceed 1000 s, against 606.76 to 780.42 s for greedy.
    Adapting the same checkpoint with standard PPO (R1) ends between 11.03
    and 14.40 s above MARGO on the test sets, and level with greedy on set 20. The
    LSTM policy in the style of MRLCO, trained with three sites and adapted with
    PPO, stays above greedy on every set after 100 updates. It was trained for fewer
    iterations, and in Section 5.9 the same policy ends 18.65 to 37.08 s lower when
    it is adapted with MARGO’s rule instead of PPO.


## Original Table 6

    Table 6. CP-SAT on the first 20 DAGs of each set. CP-SAT gives the simulator’s
    makespan of the plan it returns within 15 s; #opt counts DAGs proven optimal in the
    rounded model. The last column is MARGO’s gap after 100 updates on the same 20
    DAGs.
    Set
    Sites
    Greedy
    CP-SAT
    #opt
    MARGO, K = 100
    Gap (%)
    4
    all three
    652.72
    605.31
    19
    640.35±1.28
    +5.79
    8
    all three
    588.02
    537.08
    17
    571.21±3.49
    +6.35
    12
    all three
    565.82
    533.91
    4
    553.79±0.91
    +3.72
    16
    all three
    655.59
    576.43
    19
    626.50±3.71
    +8.69
    20
    all three
    715.40
    683.62
    20
    709.24±2.13
    +3.75
    24
    all three
    628.81
    588.36
    1
    609.76±0.94
    +3.64
    4
    local, MEC
    930.89
    861.56
    18
    913.06±1.67
    +5.98
    1
    10
    100
    −20
    0
    20
    40
    updates K
    makespan −greedy (s)
    (a) MARGO, six sets
    set 4
    set 8
    set 12
    set 16
    set 20
    set 24
    1
    10
    100
    680
    700
    720
    740
    updates K
    makespan (s)
    (b) adaptation rules, set 4
    R1
    R2
    R3
    R4
    MARGO
    Fig. 1. Mean makespan of the sampled plans against the number of updates (log scale;
    K = 0 is not drawn). The dashed line is greedy. Rules R1 to R4 are defined in Table 11.
    On the first 20 DAGs of each set (Table 6), MARGO stays 3.64 to 8.69 %
    above the CP-SAT plans after 100 updates with all three sites, and 5.98 % above
    them on set 4 with two sites. The solver proves optimality on most DAGs of sets
    4, 8, 16, and 20 but on few of sets 12 and 24, so on those two sets MARGO’s
    gap to the optimum may be larger than the gap shown.
    5.3
    Adaptation Behaviour
    Without any update, the meta-trained policy is worse than greedy on every set
    (Table 5, K = 0), by 27.12 to 81.72 s. Figure 1(a) shows how adaptation closes
    this gap. After 20 updates MARGO is below greedy only on set 16; after 50
    updates it is below greedy on all six sets, and from 100 to 200 updates it gains
    at most another 2.16 s. To separate the effect of the updates from that of the
    extra samples they draw, we also keep the best of M plans from the unchanged
    policy (Table 7). The best of 1100 samples from the unchanged policy is below
    greedy on sets 8, 12, 16, and 24 but not on sets 4 and 20, where it ends 8.33
    and 19.35 s above greedy. With the same number of candidate plans, MARGO’s


## Original Table 7

    Table 7. Best-of-M sampling from the meta-trained policy without updates (n = 1),
    against MARGO’s incumbent after 100 updates, which has seen 1100 candidate plans
    per DAG. K = 0: mean of the sampled plans in this run. Makespan in s.
    Set
    Greedy
    K = 0
    M = 10
    M = 100
    M = 1000
    M = 1100
    MARGO incumbent
    4
    683.25
    749.80
    716.46
    700.20
    691.66
    691.58
    669.02±0.63
    8
    629.22
    670.00
    644.45
    630.38
    622.89
    622.74
    607.13±1.66
    12
    606.76
    637.54
    617.76
    606.71
    600.05
    599.82
    587.73±0.34
    16
    650.01
    681.29
    658.04
    648.68
    640.85
    640.75
    627.53±1.31
    20
    780.42
    861.82
    830.62
    811.14
    800.05
    799.77
    767.83±1.50
    24
    610.68
    637.62
    618.48
    608.93
    603.44
    603.23
    591.37±0.39
    incumbent is lower on every set, by 11.86 to 31.94 s, so the extra samples alone
    do not explain its result.
    5.4
    Energy, Deadlines, and Tardiness
    This section reports energy and deadline quantities for the policy of the previous
    sections. They appear in the plan cost of Equation (13), but with zero weight in
    every run below. The policy was meta-trained and adapted with w = (1, 0, 0),
    so the 1000 plans sampled from it after 100 updates, ten per DAG, come from
    one meta-training checkpoint trained and adapted for the makespan alone. Their
    metrics are the only ones logged for MARGO, and none were recorded for the
    incumbent plans. The quantities are the vehicle-side energy per DAG, which
    includes the helper’s processing, the deadline miss rate, the mean tardiness ψi
    per subtask, the mean lateness of the late subtasks, and the share of DAGs that
    finish after dG (Section 5.1). The comparison is with greedy and the three single-
    site plans, the only planners for which all five quantities were recorded (Tables 8
    and 20).
    Against greedy, MARGO’s plans use less vehicle-side energy on all six sets,
    by 0.49 % on set 12 and by 3.52 % on set 20 (15.61 and 115.46 J). Counting only
    the vehicle’s processing and the radio airtime, the saving is 0.54 to 4.66 % on
    the six sets. The mean tardiness ψi per subtask is lower on all six sets, by 2.87
    to 23.05 %, and the late subtasks are less late, by 2.67 to 12.95 %. The share
    of DAGs that finish after dG is lower on five sets and higher on set 24, 0.987
    against 0.980.
    The deadline miss rate is higher than greedy’s on sets 4 and 8, 0.4709 against
    0.4615 and 0.7569 against 0.7540, and lower on the other four. The late subtasks
    are less late on every set, while the miss rate is higher on two of them. On
    sets 8, 12, and 24, three quarters or more of the subtasks miss their deadlines
    under every plan in the table, so with κ = 1.25 these deadlines are tight for the
    workload.
    All-MEC uses the least energy of any plan, and on every set that is less than
    half of MARGO’s energy, but it misses at least 0.9045 of the deadlines, and on
    set 4 its tardiness is 4.4863 per subtask against 0.1855 for greedy. All-local and
    all-helper placement use more energy than greedy and MARGO on every set and
    miss at least 0.8285 of the deadlines. No planner is best on all five quantities, and


## Original Table 8

    Table 8. Energy, deadline miss rate, and tardiness of the plans after 100 updates on the
    development set (4) and the five test sets; lower is better in every panel. MARGO was
    trained and adapted with w = (1, 0, 0), and its entries are mean±sd over adaptation
    runs of the 1000 sampled plans (n = 6 on set 4, n = 3 elsewhere). The other rows are
    deterministic and computed on the 100 DAGs of each set. Greedy’s values equal those
    of the list scheduler ordered by HEFT rank. Lateness and the share after dG are in
    Table 20.
    Set
    4
    8
    12
    16
    20
    24
    Energy per DAG (J)
    All local
    3669.8
    3635.4
    3787.8
    3612.2
    3716.4
    3834.4
    All MEC
    1528.4
    1516.8
    1574.0
    1485.3
    1540.9
    1597.4
    All helper
    3715.5
    3681.0
    3834.6
    3657.6
    3762.8
    3881.8
    Greedy (earliest finish)
    3180.7
    3104.3
    3206.3
    3070.6
    3278.3
    3233.8
    MARGO, K = 100
    3135.3±4.7
    3068.7±4.0
    3190.7±0.5
    3008.9±1.4
    3162.8±24.2
    3214.9±1.7
    Deadline miss rate
    All local
    0.9195
    0.9480
    0.9520
    0.8870
    0.8285
    0.9495
    All MEC
    0.9625
    0.9870
    0.9935
    0.9635
    0.9045
    0.9905
    All helper
    0.9405
    0.9530
    0.9845
    0.9255
    0.8990
    0.9655
    Greedy (earliest finish)
    0.4615
    0.7540
    0.8780
    0.5220
    0.2580
    0.8355
    MARGO, K = 100
    0.4709±0.0029
    0.7569±0.0074
    0.8761±0.0020
    0.5145±0.0070
    0.2324±0.0028
    0.8295±0.0015
    Tardiness ψi per subtask
    All local
    1.7031
    2.8955
    5.3729
    1.9812
    1.0282
    4.6334
    All MEC
    4.4863
    6.7257
    11.7834
    5.0362
    3.2041
    10.4994
    All helper
    1.9893
    3.1908
    5.6842
    2.2847
    1.3551
    4.9261
    Greedy (earliest finish)
    0.1855
    0.4974
    1.3832
    0.2784
    0.0813
    1.0823
    MARGO, K = 100
    0.1658±0.0026
    0.4762±0.0064
    1.3435±0.0032
    0.2440±0.0017
    0.0626±0.0014
    1.0476±0.0024
    the energy difference between MARGO and greedy is small next to the spread
    between the single-site plans.
    Figure 2 in the appendix follows the same plans over the adaptation updates,
    and Table 21 gives the values before the first update. Before the first update,
    the miss rate and ψi are above greedy’s on all six sets, and energy is above it on
    sets 8, 12, and 24. From 10 updates on, energy is below greedy’s on all six sets,
    and from 50 updates on ψi and the lateness of late subtasks are below greedy’s
    on all six. The miss rate falls below greedy’s on sets 12, 16, 20, and 24 by 50
    updates. On sets 4 and 8 it stays above, by 0.0061 and 0.0004 after 200 updates.
    The adaptation runs never use energy or tardiness. We have not tested whether
    the lower tardiness follows from the shorter makespan alone, which would need
    an adaptation run with a nonzero tardiness weight. The energy splits into four
    parts (Table 22). Relative to greedy, MARGO’s plans spend less on processing at
    the vehicle and on the helper on all six sets, and more on MEC airtime on all six.
    The share of subtasks sent to each site moves by at most 1.9 percentage points
    (Table 22). We do not break the energy difference down further. The energy is
    also a partial account (Section 3.5), so these figures are not battery lifetimes.
    These results are for one checkpoint, and the deadline outcome depends on
    it (Table 23). The second CRANE run, adapted with the same rule, uses less
    energy than greedy on set 4, 3150.3 J against 3180.7 J, but its miss rate and
    ψi are above greedy’s, 0.5205 against 0.4615 and 0.1957 against 0.1855. On the
    five test sets the second run uses 12.1 to 39.8 J less energy than greedy, but its
    miss rate is above greedy’s on all five, by 0.0042 to 0.0356, and its ψi is above
    greedy’s on set 8, by 0.0052, and below it on sets 12, 16, 20, and 24 (n = 3
    each; the energy-saving sign agrees with the first checkpoint, the deadline sign


## Original Table 9

    Table 9. Makespan (s) with the helper removed (local and MEC only). MARGO is
    the three-site checkpoint with the helper action masked, which it never saw in meta-
    training. aTrained with two sites for 2000 iterations.
    Method
    Set 4
    Set 8
    Set 12
    Set 16
    Set 20
    Set 24
    Greedy earliest finish
    981.03
    930.82
    939.53
    942.09
    1060.97
    950.90
    HEFT, insertion
    966.15
    928.42
    938.55
    915.92
    1023.63
    947.78
    CPOP, insertion
    953.04
    929.06
    959.87
    946.37
    991.59
    974.54
    PEFT, insertion
    1001.54
    962.70
    975.29
    947.46
    1046.49
    981.59
    Local search (1100 plans)
    947.93
    902.65
    927.24
    900.29
    1025.62
    934.80
    Bi-LSTM (two sites), PPO adapt.a 987.37±4.93 935.50±1.95 947.15±2.01 932.58±4.46 1061.22±9.19 954.58±2.11
    MARGO, K = 20
    997.88±2.58 942.67±2.63 950.89±1.46 944.57±2.93 1072.22±4.79 956.71±3.26
    MARGO, K = 100
    956.10±1.87 904.96±0.66 930.32±0.81 909.54±1.15 1030.84±0.90 937.15±0.76
    MARGO incumbent, K = 100
    952.02±0.07 901.37±1.34 925.94±0.22 906.51±1.59 1028.01±0.43 933.79±0.28
    does not). PPO adaptation from the reported checkpoint ends with a miss rate
    above greedy’s on sets 4 and 8 and with a ψi above MARGO’s on every set. The
    same quantities for the restricted-site, congestion, helper-speed, and DAG-size
    studies are in the appendix (Table 24). In these studies MARGO’s energy is
    below greedy’s in every row, but its miss rate is above greedy’s with a twice-as-
    fast helper (by 0.0339), on 40 and 50 subtasks (by 0.0026 and 0.0118), and with
    the helper removed on set 12 (by 0.0015), and at 50 subtasks its ψi is also above
    greedy’s.
    5.5
    Nonzero Energy and Tardiness Weights
    No experiment in this paper uses a nonzero energy or tardiness weight. The
    vector w = (1, 1.223, 0.0675) of Section 4.2 is given only as a scale-based choice,
    and no policy trained with it is compared here.
    5.6
    Effect of MEC Congestion and Helper Speed
    Table 14 in the appendix fixes the number of V2I interferers for every DAG of set
    4, and greedy and MARGO face the same N. With no interferer, the MEC link
    is fast and MARGO gains 6.83 s over greedy. The gain grows to 14.70, 18.07, and
    20.84 s for one, three, and five interferers and falls back to 10.37 s at eight. The
    checkpoint was meta-trained only with N drawn per DAG, so each fixed-N row
    is a shifted condition for it. A helper processor 1.5 times faster than the vehicle’s
    leaves the gain at 14.59 s. At twice the speed the gain drops to 1.93 s, with a
    standard deviation of 3.93 s, while greedy itself falls from 683.25 to 532.08 s.
    5.7
    Restricted Sites: Local and MEC Only
    With the helper removed (Table 9), plans use only the local processor and the
    MEC server. The policy was meta-trained with three sites and never saw the
    helper action masked. Here MARGO ends 9.21 to 32.55 s below greedy on every
    set after 100 updates, and also below the LSTM policy that was meta-trained
    with these two sites. Local search, however, is better than MARGO after 100


## Original Table 10

    Table 10. Transfer of the n = 20 checkpoint to larger DAGs, without retraining, all
    three sites, n = 3 runs per size. Edges: mean per DAG. Incumbent: best plan per DAG
    after 100 updates. ∆: makespan after 100 updates minus greedy (s).
    Subtasks Edges
    Greedy
    K = 0
    K = 20
    K = 100
    K = 200
    Incumbent
    ∆
    20
    34.9
    663.48
    713.00±0.54
    663.66±3.88
    644.16±0.72
    642.62±0.75
    641.93±0.15 -19.32±0.72
    30
    65.1
    938.29 1015.64±0.90
    953.41±0.74
    920.45±1.68
    914.73±1.27
    913.91±1.68 -17.84±1.68
    40
    103.3 1164.23 1280.73±1.48 1203.91±2.74 1156.14±3.44 1141.22±1.93 1139.00±1.08
    -8.09±3.44
    50
    147.3 1511.36 1654.62±1.74 1557.34±3.24 1519.13±7.16 1491.88±2.17 1483.63±1.79
    7.77±7.16
    updates on all six sets. CPOP is also better on sets 4 and 20 (953.04 against
    956.10 s and 991.59 against 1030.84 s), and insertion HEFT on set 20 (1023.63 s).
    MARGO’s incumbent is below local search on sets 8, 12, and 24 only. The same
    three-site checkpoint was also evaluated with the MEC action masked, so plans
    use only the local processor and the helper, at snapshots 1200 and 2000, not at
    checkpoint 2900 (Table 17). After 100 updates the means sit 2.67 s (sd 3.94 s) and
    4.78 s (sd 8.45 s) above greedy (796.22 s) at snapshots 1200 and 2000, both within
    about one standard deviation, and both fall below greedy after 200 updates.
    5.8
    Larger DAGs
    We apply the checkpoint, trained only on DAGs with 20 subtasks, to the four
    size sets without retraining (Table 10). The policy’s first layer takes only the
    first 20 adjacency entries and the first six predecessors and successors as input,
    while the encoder and the clock replay use the full adjacency. After 100 updates
    MARGO is 19.32 s below greedy at n = 20 and 17.84 s below at n = 30. At
    n = 40 the margin falls to 8.09 s, and at n = 50 MARGO is 7.77 s above greedy,
    with a standard deviation of 7.16 s, and all three runs are above greedy. With
    more updates the makespan falls further, and at n = 50 both the plans after
    200 updates and the incumbent after 100 updates are below greedy, at 1491.88
    and 1483.63 s. The gain shrinks as the DAGs get larger, and at n = 50 MARGO
    needs more than 100 updates to get below greedy.
    5.9
    Ablation Study
    Adaptation rule. In Table 11 and Figure 1(b), the parts of the adaptation rule
    are removed one at a time on set 4. R1 is standard critic-based PPO, R2 replaces
    the critic by the argmax-plan baseline, R3 adds incumbent imitation to R1, and
    R4 is MARGO with a value loss. Imitation accounts for most of the difference:
    it lowers the makespan after 100 updates from 682.75 to 671.95 s with the critic
    (R1 to R3) and from 678.58 to 670.79 s with the argmax baseline and no value
    loss (R2 to MARGO). Without imitation, the argmax baseline ends 4.17 s below
    the critic, a difference of less than two standard deviations of either arm. With
    imitation, R3, R4, and MARGO end within 1.16 s of each other, so on this set
    the argmax baseline and the value loss add little once the incumbent is imitated.
    The imitation weight matters little as well: β = 0.5, 1, and 2 give 670.91, 670.79,


## Original Table 11

    Table 11. Adaptation rules on set 4, all from checkpoint 2900. Baseline: what the
    advantage is measured against; IL: incumbent self-imitation; cv: value-loss weight.
    Makespan (s), mean±sd over n runs.
    Rule
    Baseline
    IL
    cv
    n
    K = 0
    K = 20
    K = 100
    K = 200
    R1
    value head
    –
    0.5
    6 749.18±0.56 699.73±1.80 682.75±2.68 677.64±1.14
    R2
    argmax plan –
    0
    6 749.63±0.51 696.37±2.73 678.58±2.78 675.26±1.10
    R3
    value head
    yes 0.5
    6 749.63±0.65 688.52±2.59 671.95±0.85 669.73±0.51
    R4
    argmax plan yes 0.5
    6 749.41±0.67 686.28±2.39 671.57±1.45 669.75±2.13
    MARGO
    argmax plan yes 0
    6 750.32±1.46 687.77±1.32 670.79±0.69 668.64±1.10
    MARGO, β = 0.5 argmax plan yes 0
    3 750.35±0.88 687.41±1.74 670.91±0.16 669.74±2.09
    MARGO, β = 2
    argmax plan yes 0
    3 749.76±0.25 688.69±1.18 672.69±1.57 671.26±1.31
    Table 12. Preliminary encoder comparison after 100 updates (s): one meta-training
    run of 2000 iterations per arm, n = 3 adaptation runs. The CRANE row is a second
    run with another seed, not the reported checkpoint. The LSTM and four-hop encoders
    get no critical-path features. Upper block: MARGO’s rule; lower row: PPO adaptation.
    Encoder
    Set 4
    Set 8
    Set 12
    Set 16
    Set 20
    Set 24
    CRANE, second run
    688.98±1.22 619.04±1.87 595.04±1.29 649.65±2.33 792.58±0.88 601.96±1.06
    Bi-LSTM sequence encoder
    678.82±0.95 626.24±3.90 606.79±4.01 637.17±1.03 776.45±1.46 609.72±0.80
    Four-hop Graph2Seq encoder
    680.78±2.53 621.66±1.51 605.50±1.11 645.15±3.23 778.72±2.15 603.68±4.02
    Bi-LSTM, PPO adaptation
    715.90±12.80 663.09±4.10 633.23±2.30 658.48±1.75 795.10±0.67 637.18±4.17
    and 672.69 s. Set 4 is also the set on which the checkpoint was chosen with
    MARGO’s rule. On the five test sets only R1 was run, and it stays 11.03 to
    14.40 s above MARGO (Table 5).
    Encoder. Table 12 compares three encoders under MARGO’s adaptation rule:
    CRANE, the bidirectional LSTM encoder of the MRLCO-style baseline, and a
    four-hop graph encoder with four neighbour slots per subtask. The three arms
    share the decoder, the clock inputs, the meta-training hyperparameters, and
    a budget of 2000 iterations. They differ in meta-training seed, and the LSTM
    run was resumed once from iteration 1200 with a new seed (Section 5.1). The
    LSTM and four-hop arms read the subtask encoding without the critical-path
    features, so the comparison does not isolate any single design choice of CRANE.
    No encoder is lowest on every set: CRANE is lowest on sets 8, 12, and 24,
    the LSTM encoder is lowest on sets 4, 16, and 20, and the four-hop encoder lies
    between the two on every set. Two CRANE runs of 2000 iterations with different
    seeds differ by 8.98 s on set 4 (680.00 against 688.98 s, Tables 12 and 15), which
    is the same order as the gaps between arms, 7.20 to 16.13 s across the sets. No
    ranking of the encoders follows from this comparison. The second CRANE run is
    above greedy after 100 updates on sets 4 and 20, by 5.73 and 12.16 s, so the gain
    over greedy in Table 5 does not hold for every meta-training run. A test with
    several meta-training seeds per arm and the budget of the reported checkpoint is
    still needed before any of CRANE’s design choices can be credited with a gain.
    The adaptation rule matters more for this LSTM policy than for MARGO’s:


## Original Table 12

    Table 12. Preliminary encoder comparison after 100 updates (s): one meta-training
    run of 2000 iterations per arm, n = 3 adaptation runs. The CRANE row is a second
    run with another seed, not the reported checkpoint. The LSTM and four-hop encoders
    get no critical-path features. Upper block: MARGO’s rule; lower row: PPO adaptation.
    Encoder
    Set 4
    Set 8
    Set 12
    Set 16
    Set 20
    Set 24
    CRANE, second run
    688.98±1.22 619.04±1.87 595.04±1.29 649.65±2.33 792.58±0.88 601.96±1.06
    Bi-LSTM sequence encoder
    678.82±0.95 626.24±3.90 606.79±4.01 637.17±1.03 776.45±1.46 609.72±0.80
    Four-hop Graph2Seq encoder
    680.78±2.53 621.66±1.51 605.50±1.11 645.15±3.23 778.72±2.15 603.68±4.02
    Bi-LSTM, PPO adaptation
    715.90±12.80 663.09±4.10 633.23±2.30 658.48±1.75 795.10±0.67 637.18±4.17
    and 672.69 s. Set 4 is also the set on which the checkpoint was chosen with
    MARGO’s rule. On the five test sets only R1 was run, and it stays 11.03 to
    14.40 s above MARGO (Table 5).
    Encoder. Table 12 compares three encoders under MARGO’s adaptation rule:
    CRANE, the bidirectional LSTM encoder of the MRLCO-style baseline, and a
    four-hop graph encoder with four neighbour slots per subtask. The three arms
    share the decoder, the clock inputs, the meta-training hyperparameters, and
    a budget of 2000 iterations. They differ in meta-training seed, and the LSTM
    run was resumed once from iteration 1200 with a new seed (Section 5.1). The
    LSTM and four-hop arms read the subtask encoding without the critical-path
    features, so the comparison does not isolate any single design choice of CRANE.
    No encoder is lowest on every set: CRANE is lowest on sets 8, 12, and 24,
    the LSTM encoder is lowest on sets 4, 16, and 20, and the four-hop encoder lies
    between the two on every set. Two CRANE runs of 2000 iterations with different
    seeds differ by 8.98 s on set 4 (680.00 against 688.98 s, Tables 12 and 15), which
    is the same order as the gaps between arms, 7.20 to 16.13 s across the sets. No
    ranking of the encoders follows from this comparison. The second CRANE run is
    above greedy after 100 updates on sets 4 and 20, by 5.73 and 12.16 s, so the gain
    over greedy in Table 5 does not hold for every meta-training run. A test with
    several meta-training seeds per arm and the budget of the reported checkpoint is
    still needed before any of CRANE’s design choices can be credited with a gain.
    The adaptation rule matters more for this LSTM policy than for MARGO’s:


## Original Table 13

    Table 13. Closest graph encoders in DAG offloading that we examined. CP rank input;
    Bi two-way aggregation; Hyb mean, max, attention readout; Dec output fed directly
    to a sequence decoder; Clk resource free times as policy input (in MARGO a decoder
    input, not CRANE); Meta meta-trained encoder. N not in the full text, ? unclear, –
    not applicable (Dec: no sequence decoder; Meta: not meta-RL), ∼partial (GA-DRL:
    rank-sampled neighbours, binary availability; Liang et al.: gating context); DVTP’s
    Clk is a calculated finish time.
    Work
    CP Bi Hyb Dec Clk Meta Work
    CP Bi Hyb Dec Clk Meta
    GASTO [21]
    N
    ?
    N
    N
    N
    ?
    Cao et al. [3]
    N
    N
    N
    –
    Y
    –
    FedMAGS [15]
    N
    ?
    N
    N
    N
    Y
    GA-DRL [26]
    ∼
    Y
    N
    –
    ∼
    –
    DAMRL [25]
    ?
    Y
    N
    –
    Y
    N
    Liang et al. [24]
    Y
    ?
    N
    –
    ∼
    –
    DMRLC [34]
    N
    ?
    N
    N
    ?
    ?
    MARGO (CRANE, clocks)
    Y
    Y
    Y
    Y
    Y
    Y
    DVTP [8]
    N
    N
    N
    –
    Y
    –
    Table 14. Set 4 with a fixed interferer count N for every DAG, and with a faster helper
    processor. The row N ∼Poisson(3) is the default setting (n = 6); the others have n = 3.
    Incumbent: best plan per DAG after 100 updates. ∆is MARGO’s makespan after 100
    updates minus greedy’s (s).
    Setting
    Greedy
    K = 0
    K = 20
    K = 100
    Incumbent
    ∆
    N = 0 for every DAG
    267.33 278.47±0.32 271.62±1.49 260.50±2.14 257.88±0.22
    −6.83
    N = 1 for every DAG
    601.61 651.58±0.10 610.38±2.93 586.91±2.22 585.90±1.61 −14.70
    N = 3 for every DAG
    720.15 784.48±1.35 723.95±2.26 702.08±0.85 701.03±1.18 −18.07
    N = 5 for every DAG
    755.70 845.54±1.00 764.61±1.31 734.86±1.02 732.94±0.52 −20.84
    N = 8 for every DAG
    777.67 923.50±1.30 808.25±5.97 767.31±4.52 757.21±0.45 −10.37
    N ∼Poisson(3), fH = fV
    683.25 750.32±1.46 687.77±1.32 670.79±0.69 669.02±0.63 −12.46
    fH = 1.5 fV
    605.45 649.08±0.79 608.31±1.76 590.86±1.47 589.08±1.32 −14.59
    fH = 2 fV
    532.08 596.53±0.52 552.66±2.13 530.15±3.93 528.47±3.89
    −1.93
    Future work. The most direct extension is a contact-window model in which
    the helper can leave during an application. Such a model must charge a failed
    remote subtask and its local re-execution. An energy budget or a target deadline
    miss rate could replace the fixed weights through a constrained formulation. A
    wider network model would let the V2I rate follow interferer positions within a
    DAG, add interference among sidelink users, and include more than one helper
    or MEC server. The encoder needs a test with several meta-training seeds per
    arm at the reported budget, and the rule ablation should be repeated on the
    test sets. The same adaptation run from an initialization that was not meta-
    trained would show what meta-training contributes. We also plan to meta-train
    on mixed DAG sizes and to draw task sets from other DAG generators.


## Original Table 14

    Table 14. Set 4 with a fixed interferer count N for every DAG, and with a faster helper
    processor. The row N ∼Poisson(3) is the default setting (n = 6); the others have n = 3.
    Incumbent: best plan per DAG after 100 updates. ∆is MARGO’s makespan after 100
    updates minus greedy’s (s).
    Setting
    Greedy
    K = 0
    K = 20
    K = 100
    Incumbent
    ∆
    N = 0 for every DAG
    267.33 278.47±0.32 271.62±1.49 260.50±2.14 257.88±0.22
    −6.83
    N = 1 for every DAG
    601.61 651.58±0.10 610.38±2.93 586.91±2.22 585.90±1.61 −14.70
    N = 3 for every DAG
    720.15 784.48±1.35 723.95±2.26 702.08±0.85 701.03±1.18 −18.07
    N = 5 for every DAG
    755.70 845.54±1.00 764.61±1.31 734.86±1.02 732.94±0.52 −20.84
    N = 8 for every DAG
    777.67 923.50±1.30 808.25±5.97 767.31±4.52 757.21±0.45 −10.37
    N ∼Poisson(3), fH = fV
    683.25 750.32±1.46 687.77±1.32 670.79±0.69 669.02±0.63 −12.46
    fH = 1.5 fV
    605.45 649.08±0.79 608.31±1.76 590.86±1.47 589.08±1.32 −14.59
    fH = 2 fV
    532.08 596.53±0.52 552.66±2.13 530.15±3.93 528.47±3.89
    −1.93
    Future work. The most direct extension is a contact-window model in which
    the helper can leave during an application. Such a model must charge a failed
    remote subtask and its local re-execution. An energy budget or a target deadline
    miss rate could replace the fixed weights through a constrained formulation. A
    wider network model would let the V2I rate follow interferer positions within a
    DAG, add interference among sidelink users, and include more than one helper
    or MEC server. The encoder needs a test with several meta-training seeds per
    arm at the reported budget, and the rule ablation should be repeated on the
    test sets. The same adaptation run from an initialization that was not meta-
    trained would show what meta-training contributes. We also plan to meta-train
    on mixed DAG sizes and to draw task sets from other DAG generators.


## Original Table 15

    Table 15. Before this choice was fixed, snapshots 2900 and 3000 had
    both been adapted on the five test sets, so the test sets informed it. Table 15
    gives both. On the test sets the two differ by at most 5.17 s. With 3000, MARGO
    stays below greedy on every test set, but on set 20 local search (770.50 s) is lower
    than MARGO (774.82 s), and on set 16 insertion HEFT (631.20 s) is lower than
    MARGO (631.48 s). Snapshots 3300 to 4000 come from a further continuation of
    snapshot 3000 with seed 3 and fresh Adam states. All results come from this one
    meta-training run. A second run with another seed is used only in the encoder
    comparison of Section 5.9.
    Adaptation and readout. Adaptation follows Section 4.5 for 200 updates, with
    the parameters of Table 4. After K ∈{0, 1, 10, 20, 50, 100, 200} updates, the
    current policy samples 10 plans per DAG, and we report the mean makespan
    of these 1000 plans; these plans never enter the incumbent buffer. K = 0 is the
    meta-trained policy without any update, and K = 100 is the headline setting.
    We also report the incumbent after 100 updates, the mean over DAGs of the
    best plan found so far. By then each DAG has had 1100 candidate plans, one
    argmax plan and 10 sampled plans per update, which is the budget we give the
    search baselines. Each adaptation is repeated from the same checkpoint with
    fresh sampling, six times on set 4 and three times elsewhere, and tables give the
    mean and sample standard deviation over these runs. Differences and gaps are


## Original Table 16

    Table 16. Seeds: meta-training seeds used up to the snapshot. Lower block: the
    two best snapshots on the test sets after 100 updates (n = 3).
    Snapshot
    Seeds
    K = 0
    K = 20
    K = 100
    K = 200
    2000
    1
    918.39±2.23
    725.41±2.84
    680.00±3.24
    672.40±2.26
    2900
    1, 2
    750.32±1.46
    687.77±1.32
    670.79±0.69
    668.64±1.10
    3000
    1, 2
    732.80±0.60
    685.32±0.79
    671.10±0.42
    669.32±1.38
    3300
    1, 2, 3
    711.01±0.91
    681.13±0.18
    671.68±0.98
    669.59±0.48
    3500
    1, 2, 3
    718.42±0.96
    680.52±1.34
    671.98±0.81
    670.83±0.63
    3700
    1, 2, 3
    713.13±0.64
    681.89±0.73
    672.34±0.96
    670.17±0.82
    4000
    1, 2, 3
    717.89±0.44
    681.52±1.04
    672.07±1.45
    669.97±1.61
    Snapshot
    Set 8
    Set 12
    Set 16
    Set 20
    Set 24
    2900
    608.81±1.61
    591.12±0.94
    629.22±2.64
    769.65±1.61
    593.65±0.29
    3000
    608.89±2.46
    591.93±1.60
    631.48±0.46
    774.82±1.65
    595.28±0.68
    Table 16. Earlier snapshots of the same meta-training run on set 4, all three sites,
    with the adaptation protocol of Section 5.1 (n = 6). PPO: adaptation with a learned
    value baseline, 100 updates, n = 3. Greedy: 683.25 s.
    Snapshot
    Seeds
    K = 0
    K = 100
    K = 200
    PPO, K = 100
    400
    1
    871.75±2.63
    730.04±9.33
    690.44±3.54
    785.49±2.51
    500
    1
    813.92±2.26
    703.46±4.37
    686.00±5.44
    761.25±14.10
    1200
    1
    881.02±1.45
    692.44±4.51
    679.09±1.85
    745.60±11.30
    2000
    1
    918.39±2.23
    680.00±3.24
    672.40±2.26
    709.12±2.79
    A
    Closest Graph Encoders
    B
    MEC Congestion and Helper Speed
    C
    Checkpoint Snapshots and Other Logged Evaluations
    Training beyond 2000 iterations lowers the makespan after 100 updates on set
    4 from 680.00 to 670.79 s (Table 15), but from snapshot 2900 to 4000 it stays
    between 670.79 and 672.34 s. Later snapshots start better without updates, at
    711.01 to 732.80 s instead of 750.32 s, yet they end at the same level. The starting
    point alone does not predict the adapted result. On the test sets, snapshot 2900
    is lower than 3000 on all five, by 0.07 to 5.17 s.
    Earlier snapshots of the same run were evaluated on set 4 with the same
    protocol (Table 16). After 100 updates, snapshots 400, 500, and 1200 are above
    greedy and snapshot 2000 is below it. PPO adaptation is above greedy at all four.
    On restricted sites (Table 17), snapshots 1200 and 2000 end below greedy after
    100 updates for local and MEC only, and above greedy for local and helper only.
    Checkpoint 2900 was not evaluated for local and helper only. After 100 updates
    the local-and-helper means sit 2.67 s (sd 3.94 s) and 4.78 s (sd 8.45 s) above greedy
    (796.22 s) at snapshots 1200 and 2000, both within about one standard deviation,
    and both fall below greedy after 200 updates. Local and MEC at snapshot 1200
    is only 1.46 s below greedy (sd 10.16 s). The two reruns in Table 18 used the


## Original Table 17

    Table 17. Restricted sites on set 4 at snapshots 1200 and 2000 (n = 3). Greedy uses
    the same restricted sites.
    Sites
    Greedy
    Snapshot
    K = 0
    K = 100
    K = 200
    Local, MEC
    981.03
    1200
    1209.48±3.09
    979.57±10.16
    958.49±5.19
    Local, MEC
    981.03
    2000
    1292.60±0.77
    969.94±3.35
    961.77±1.37
    Local, helper
    796.22
    1200
    958.64±0.84
    798.89±3.94
    784.89±2.16
    Local, helper
    796.22
    2000
    1085.89±0.88
    800.99±8.45
    781.37±1.11
    Table 18. Two single reruns of checkpoint 2900 on set 4, made to check that the code
    trees used for the experiments of Section 5 reproduce the sweep result (n = 1 each).
    Run
    K = 0
    K = 20
    K = 100
    K = 200
    Rerun 1, ablation code tree
    750.33
    685.30
    670.86
    669.68
    Rerun 2, comparison-arm code tree
    749.83
    688.96
    669.01
    667.90
    reported checkpoint and protocol. The first used the ablation code tree, and the
    second used the same code as the comparison arms.
    An earlier policy with a different graph encoder, labelled P8-N, reaches
    673.98±1.47 s after 100 updates on set 4 (Table 19). Its decoder configuration has
    not been re-checked against the reported one, so the figure is not a controlled
    comparison with checkpoint 2900.
    Two groups of logged results are not shown. The first is the readouts after
    20 updates at snapshots 400, 500, and 1200, which were taken from the training
    batches and not from separate readout plans. The second is the meta-training
    curves.
    D
    Energy and Deadline Details
    All tables of this appendix use the same logged plans and metrics as Table 8. G
    is greedy and M is MARGO after 100 updates, mean±sd over adaptation runs
    (n = 6 on set 4 and n = 3 elsewhere, unless noted). The quantities were recorded
    only for MARGO’s sampled plans, for greedy, for the single-site plans, and for
    the learned variants shown here. The rows of Table 24 in which MARGO is above
    greedy are named in Section 5.4.


## Original Table 18

    Table 18. Two single reruns of checkpoint 2900 on set 4, made to check that the code
    trees used for the experiments of Section 5 reproduce the sweep result (n = 1 each).
    Run
    K = 0
    K = 20
    K = 100
    K = 200
    Rerun 1, ablation code tree
    750.33
    685.30
    670.86
    669.68
    Rerun 2, comparison-arm code tree
    749.83
    688.96
    669.01
    667.90
    reported checkpoint and protocol. The first used the ablation code tree, and the
    second used the same code as the comparison arms.
    An earlier policy with a different graph encoder, labelled P8-N, reaches
    673.98±1.47 s after 100 updates on set 4 (Table 19). Its decoder configuration has
    not been re-checked against the reported one, so the figure is not a controlled
    comparison with checkpoint 2900.
    Two groups of logged results are not shown. The first is the readouts after
    20 updates at snapshots 400, 500, and 1200, which were taken from the training
    batches and not from separate readout plans. The second is the meta-training
    curves.
    D
    Energy and Deadline Details
    All tables of this appendix use the same logged plans and metrics as Table 8. G
    is greedy and M is MARGO after 100 updates, mean±sd over adaptation runs
    (n = 6 on set 4 and n = 3 elsewhere, unless noted). The quantities were recorded
    only for MARGO’s sampled plans, for greedy, for the single-site plans, and for
    the learned variants shown here. The rows of Table 24 in which MARGO is above
    greedy are named in Section 5.4.


## Original Table 19

    Table 19. Earlier policy (P8-N) after 100 updates on set 4 (n = 6): paper hyperpa-
    rameters, a different graph encoder and training run. The decoder configuration has
    not been re-checked against the reported one.
    Policy
    K = 100
    P8-N, old encoder 673.98±1.47
    Table 20. Share of DAGs finishing after dG and lateness of late subtasks (s) for the
    plans of Table 8; lower is better.
    Set
    4
    8
    12
    16
    20
    24
    Share of DAGs finishing after dG
    All local
    1.000
    1.000
    1.000
    1.000
    1.000
    1.000
    All MEC
    0.990
    1.000
    1.000
    1.000
    0.970
    1.000
    All helper
    1.000
    1.000
    1.000
    1.000
    1.000
    1.000
    Greedy (earliest finish)
    0.510
    0.940
    0.980
    0.700
    0.150
    0.980
    MARGO, K = 100
    0.472±0.015 0.896±0.014 0.971±0.001 0.608±0.014 0.103±0.007 0.987±0.006
    Lateness of late subtasks (s)
    All local
    450.20
    540.52
    691.71
    481.83
    369.34
    667.61
    All MEC
    1274.11
    1332.48
    1568.92
    1221.47
    1217.99
    1538.58
    All helper
    519.92
    595.67
    708.68
    538.95
    464.55
    699.94
    Greedy (earliest finish)
    97.17
    119.91
    199.51
    112.51
    91.33
    178.92
    MARGO, K = 100
    84.64±0.81 114.20±0.40 194.14±0.41
    99.37±0.83
    79.50±1.64 174.14±0.72
    Table 21. MARGO before the first update (K = 0) minus greedy: energy (J), deadline
    miss rate, and ψi per subtask, mean±sd over adaptation runs. A positive value is worse
    than greedy.
    Set
    Energy (J)
    Miss rate
    ψi per subtask
    4
    −57.3±2.4
    +0.1124±0.0029
    +0.0748±0.0015
    8
    +56.7±1.1
    +0.0296±0.0010
    +0.0794±0.0009
    12
    +35.7±2.4
    +0.0188±0.0005
    +0.0418±0.0039
    16
    −63.8±2.2
    +0.0541±0.0012
    +0.0304±0.0015
    20
    −106.5±2.4
    +0.1286±0.0017
    +0.0516±0.0001
    24
    +28.2±1.1
    +0.0096±0.0010
    +0.0433±0.0045
    1
    10
    100
    −100
    0
    updates K
    energy −greedy (J)
    (a) energy
    1
    10
    100
    0
    5 · 10−2
    0.1
    updates K
    miss rate −greedy
    (b) miss rate
    1
    10
    100
    −5 · 10−2
    0
    5 · 10−2
    0.1
    updates K
    ψi −greedy
    (c) tardiness
    set 4
    set 8
    set 12
    set 16
    set 20
    set 24
    Fig. 2. Energy, deadline miss rate, and tardiness of the sampled plans minus greedy’s,
    against the number of updates (log scale; K = 0 is in Table 21). Bars are one sd over
    adaptation runs. Values below the dashed line are better than greedy.


## Original Table 20

    Table 20. Share of DAGs finishing after dG and lateness of late subtasks (s) for the
    plans of Table 8; lower is better.
    Set
    4
    8
    12
    16
    20
    24
    Share of DAGs finishing after dG
    All local
    1.000
    1.000
    1.000
    1.000
    1.000
    1.000
    All MEC
    0.990
    1.000
    1.000
    1.000
    0.970
    1.000
    All helper
    1.000
    1.000
    1.000
    1.000
    1.000
    1.000
    Greedy (earliest finish)
    0.510
    0.940
    0.980
    0.700
    0.150
    0.980
    MARGO, K = 100
    0.472±0.015 0.896±0.014 0.971±0.001 0.608±0.014 0.103±0.007 0.987±0.006
    Lateness of late subtasks (s)
    All local
    450.20
    540.52
    691.71
    481.83
    369.34
    667.61
    All MEC
    1274.11
    1332.48
    1568.92
    1221.47
    1217.99
    1538.58
    All helper
    519.92
    595.67
    708.68
    538.95
    464.55
    699.94
    Greedy (earliest finish)
    97.17
    119.91
    199.51
    112.51
    91.33
    178.92
    MARGO, K = 100
    84.64±0.81 114.20±0.40 194.14±0.41
    99.37±0.83
    79.50±1.64 174.14±0.72
    Table 21. MARGO before the first update (K = 0) minus greedy: energy (J), deadline
    miss rate, and ψi per subtask, mean±sd over adaptation runs. A positive value is worse
    than greedy.
    Set
    Energy (J)
    Miss rate
    ψi per subtask
    4
    −57.3±2.4
    +0.1124±0.0029
    +0.0748±0.0015
    8
    +56.7±1.1
    +0.0296±0.0010
    +0.0794±0.0009
    12
    +35.7±2.4
    +0.0188±0.0005
    +0.0418±0.0039
    16
    −63.8±2.2
    +0.0541±0.0012
    +0.0304±0.0015
    20
    −106.5±2.4
    +0.1286±0.0017
    +0.0516±0.0001
    24
    +28.2±1.1
    +0.0096±0.0010
    +0.0433±0.0045
    1
    10
    100
    −100
    0
    updates K
    energy −greedy (J)
    (a) energy
    1
    10
    100
    0
    5 · 10−2
    0.1
    updates K
    miss rate −greedy
    (b) miss rate
    1
    10
    100
    −5 · 10−2
    0
    5 · 10−2
    0.1
    updates K
    ψi −greedy
    (c) tardiness
    set 4
    set 8
    set 12
    set 16
    set 20
    set 24
    Fig. 2. Energy, deadline miss rate, and tardiness of the sampled plans minus greedy’s,
    against the number of updates (log scale; K = 0 is in Table 21). Bars are one sd over
    adaptation runs. Values below the dashed line are better than greedy.


## Original Table 21

    Table 21. MARGO before the first update (K = 0) minus greedy: energy (J), deadline
    miss rate, and ψi per subtask, mean±sd over adaptation runs. A positive value is worse
    than greedy.
    Set
    Energy (J)
    Miss rate
    ψi per subtask
    4
    −57.3±2.4
    +0.1124±0.0029
    +0.0748±0.0015
    8
    +56.7±1.1
    +0.0296±0.0010
    +0.0794±0.0009
    12
    +35.7±2.4
    +0.0188±0.0005
    +0.0418±0.0039
    16
    −63.8±2.2
    +0.0541±0.0012
    +0.0304±0.0015
    20
    −106.5±2.4
    +0.1286±0.0017
    +0.0516±0.0001
    24
    +28.2±1.1
    +0.0096±0.0010
    +0.0433±0.0045
    1
    10
    100
    −100
    0
    updates K
    energy −greedy (J)
    (a) energy
    1
    10
    100
    0
    5 · 10−2
    0.1
    updates K
    miss rate −greedy
    (b) miss rate
    1
    10
    100
    −5 · 10−2
    0
    5 · 10−2
    0.1
    updates K
    ψi −greedy
    (c) tardiness
    set 4
    set 8
    set 12
    set 16
    set 20
    set 24
    Fig. 2. Energy, deadline miss rate, and tardiness of the sampled plans minus greedy’s,
    against the number of updates (log scale; K = 0 is in Table 21). Bars are one sd over
    adaptation runs. Values below the dashed line are better than greedy.


## Original Table 22

    Table 22. Vehicle-side energy per DAG (J) by component, and the share of subtasks
    (%) placed on each site, for greedy and MARGO after 100 updates (means over runs).
    Vehicle CPU and helper CPU are processing energy, MEC and helper radio are the
    airtime of the transfers (Equation (9)).
    Vehicle CPU
    Helper CPU
    MEC radio
    Helper radio
    Set
    G
    M
    G
    M
    G
    M
    G
    M
    4
    1645.3
    1607.6
    1326.4
    1308.4
    192.5
    203.1
    16.5
    16.3
    8
    1536.8
    1496.4
    1338.8
    1326.1
    211.9
    229.6
    16.8
    16.6
    12
    1513.6
    1490.8
    1405.3
    1399.4
    270.2
    283.3
    17.3
    17.2
    16
    1591.4
    1518.5
    1236.8
    1219.3
    226.9
    255.7
    15.6
    15.3
    20
    1912.7
    1785.1
    1161.8
    1144.9
    189.3
    218.5
    14.5
    14.3
    24
    1532.7
    1502.8
    1414.7
    1408.9
    268.9
    285.7
    17.5
    17.4
    On the vehicle
    On the MEC server
    On the helper
    Set
    G
    M
    G
    M
    G
    M
    4
    37.9
    38.3
    25.1
    24.3
    37.1
    37.3
    8
    36.0
    36.1
    28.0
    27.3
    36.0
    36.6
    12
    34.7
    34.8
    30.2
    30.3
    35.1
    35.0
    16
    39.4
    39.0
    25.7
    26.5
    34.9
    34.5
    20
    45.0
    43.6
    20.5
    22.4
    34.5
    34.0
    24
    34.8
    34.4
    28.9
    29.5
    36.2
    36.1


## Original Table 23

    Table 23. Energy and deadline quantities after 100 updates for the adaptation rules
    of Table 11 on set 4, for the second CRANE run, and for PPO adaptation (R1) on
    the test sets. Energy in J, lateness in s; lower is better in every column. The second
    CRANE run is a different checkpoint with n = 3; R1 has n = 3 on the test sets.
    Energy
    Miss rate
    After dG
    Lateness
    ψi
    Set 4 (development)
    Greedy
    3180.7
    0.4615
    0.510
    97.17
    0.1855
    MARGO
    3135.3±4.7 0.4709±0.0029 0.472±0.015
    84.64±0.81 0.1658±0.0026
    R1, PPO adaptation
    3160.2±18.1 0.4835±0.0041 0.519±0.010
    88.24±1.01 0.1766±0.0034
    R2, argmax baseline only
    3148.9±16.1 0.4727±0.0057 0.513±0.013
    88.48±1.25 0.1737±0.0038
    R3, imitation with critic
    3135.2±9.4 0.4748±0.0048 0.476±0.014
    84.64±0.42 0.1669±0.0015
    R4, MARGO plus value loss
    3131.3±12.1 0.4741±0.0027 0.477±0.017
    85.37±1.28 0.1684±0.0031
    Second CRANE run (seed 2),
    MARGO’s rule
    3150.3±8.2 0.5205±0.0048 0.558±0.014
    92.74±0.61 0.1957±0.0015
    Set 8 (test)
    Greedy
    3104.3
    0.7540
    0.940
    119.91
    0.4974
    MARGO
    3068.7±4.0 0.7569±0.0074 0.896±0.014 114.20±0.40 0.4762±0.0064
    R1, PPO adaptation
    3077.2±3.1 0.7629±0.0007 0.940±0.025 118.53±1.67 0.4992±0.0077
    Second CRANE run (seed 2)
    3064.4±3.0 0.7673±0.0015 0.921±0.009 119.57±0.86 0.5026±0.0035
    Set 12 (test)
    Greedy
    3206.3
    0.8780
    0.980
    199.51
    1.3832
    MARGO
    3190.7±0.5 0.8761±0.0020 0.971±0.001 194.14±0.41 1.3435±0.0032
    R1, PPO adaptation
    3195.9±3.3 0.8717±0.0040 0.974±0.006 199.30±1.16 1.3747±0.0090
    Second CRANE run (seed 2)
    3194.2±1.5 0.8919±0.0005 0.980±0.000 194.06±0.03 1.3666±0.0015
    Set 16 (test)
    Greedy
    3070.6
    0.5220
    0.700
    112.51
    0.2784
    MARGO
    3008.9±1.4 0.5145±0.0070 0.608±0.014
    99.37±0.83 0.2440±0.0017
    R1, PPO adaptation
    3067.4±8.3 0.5213±0.0031 0.641±0.014 103.14±1.47 0.2548±0.0037
    Second CRANE run (seed 2)
    3038.3±2.1 0.5576±0.0032 0.701±0.009 105.03±1.60 0.2741±0.0056
    Set 20 (test)
    Greedy
    3278.3
    0.2580
    0.150
    91.33
    0.0813
    MARGO
    3162.8±24.2 0.2324±0.0028 0.103±0.007
    79.50±1.64 0.0626±0.0014
    R1, PPO adaptation
    3265.4±28.4 0.2525±0.0038 0.114±0.004
    81.76±3.30 0.0692±0.0016
    Second CRANE run (seed 2)
    3246.6±6.6 0.2871±0.0048 0.168±0.014
    80.47±0.70 0.0772±0.0010
    Set 24 (test)
    Greedy
    3233.8
    0.8355
    0.980
    178.92
    1.0823
    MARGO
    3214.9±1.7 0.8295±0.0015 0.987±0.006 174.14±0.72 1.0476±0.0024
    R1, PPO adaptation
    3213.3±4.6 0.8350±0.0030 0.991±0.001 178.21±1.82 1.0778±0.0119
    Second CRANE run (seed 2)
    3210.3±2.1 0.8397±0.0022 0.994±0.005 176.58±0.94 1.0710±0.0029


## Original Table 24

    Table 24. Energy (J), deadline miss rate, and tardiness ψi per subtask with the helper
    removed, at a fixed interferer count or a faster helper on set 4, and for the larger DAGs
    of Table 10. G is greedy and M is MARGO with the helper action masked in the first
    block. All rows have n = 3 except N ∼Poisson(3) (n = 6).
    Energy (J)
    Miss rate
    ψi per subtask
    Setting
    G
    M
    G
    M
    G
    M
    Helper removed (local and MEC only)
    Set 4
    2834.2
    2783.8±1.4 0.7910 0.7879±0.0067 0.7335 0.7071±0.0018
    Set 8
    2762.2
    2733.4±1.3 0.9100 0.9079±0.0026 1.3467 1.3191±0.0039
    Set 12
    2865.2
    2857.8±0.9 0.9365 0.9380±0.0011 2.8569 2.8543±0.0026
    Set 16
    2754.1
    2709.3±2.2 0.7610 0.7564±0.0048 0.8799 0.8319±0.0052
    Set 20
    2974.5
    2875.3±1.1 0.6405 0.6287±0.0021 0.4305 0.3897±0.0010
    Set 24
    2891.7
    2878.2±1.1 0.9220 0.9198±0.0006 2.4041 2.3975±0.0056
    Set 4, interferers and helper speed
    N = 0 for every DAG
    788.4
    735.3±19.7 0.4405 0.4140±0.0026 0.1229 0.1075±0.0053
    N = 1 for every DAG
    2676.6
    2494.6±3.2 0.2160 0.1904±0.0110 0.0597 0.0511±0.0030
    N = 3 for every DAG
    3396.8
    3381.3±8.2 0.5460 0.5370±0.0024 0.2144 0.1881±0.0016
    N = 5 for every DAG
    3596.5
    3586.4±1.5 0.6150 0.6056±0.0014 0.2646 0.2438±0.0010
    N = 8 for every DAG
    3691.6
    3691.1±0.4 0.6355 0.6347±0.0011 0.2981 0.2858±0.0050
    N ∼Poisson(3), fH = fV 3180.7
    3135.3±4.7 0.4615 0.4709±0.0029 0.1855 0.1658±0.0026
    fH = 1.5 fV
    3242.5
    3206.6±4.3 0.2880 0.2675±0.0045 0.0851 0.0701±0.0018
    fH = 2 fV
    3303.7
    3288.7±3.3 0.3945 0.4284±0.0178 0.1226 0.1148±0.0066
    Larger DAGs
    20 subtasks
    3200.3 3153.4±12.0 0.6765 0.6688±0.0013 0.7191 0.6969±0.0019
    30 subtasks
    4624.5
    4559.7±0.7 0.7177 0.7080±0.0053 1.1106 1.0850±0.0022
    40 subtasks
    5997.9
    5939.5±4.0 0.8043 0.8069±0.0012 1.2736 1.2653±0.0019
    50 subtasks
    7835.8 7814.2±14.1 0.8194 0.8312±0.0020 1.6351 1.6366±0.0048
    Table 25. Mean per-DAG sum of each reward term at unit weight over the 1900 DAGs
    of the 19 meta-training task sets. A larger magnitude is a higher cost. The three terms
    are the negatives of ˆT, ˆE, and Ψ.
    Placement
    Makespan term
    Energy term
    Tardiness term
    Greedy (earliest finish)
    −2.806
    −0.765
    −13.85
    All local
    −6.841
    −0.966
    −66.62
    All MEC
    −10.726
    −0.008
    −148.84
    All helper
    −7.246
    −0.994
    −72.82
    Uniform random, 3 seeds
    −5.32 to −5.37
    −0.658 to −0.659
    −44.4 to −45.2


## Original Table 25

    Table 25. Mean per-DAG sum of each reward term at unit weight over the 1900 DAGs
    of the 19 meta-training task sets. A larger magnitude is a higher cost. The three terms
    are the negatives of ˆT, ˆE, and Ψ.
    Placement
    Makespan term
    Energy term
    Tardiness term
    Greedy (earliest finish)
    −2.806
    −0.765
    −13.85
    All local
    −6.841
    −0.966
    −66.62
    All MEC
    −10.726
    −0.008
    −148.84
    All helper
    −7.246
    −0.994
    −72.82
    Uniform random, 3 seeds
    −5.32 to −5.37
    −0.658 to −0.659
    −44.4 to −45.2
