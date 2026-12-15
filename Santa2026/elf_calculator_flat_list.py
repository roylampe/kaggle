import argparse
import ast
import json
import pickle
import time
from itertools import product

import pandas as pd

# 1. Parallel flat lists (index = node_id)
answers: list[int] = []  # Computed value
operators: list[str | None] = []  # '+', '-', '*', '/' (None for starting seeds)
operand1: list[int] = []  # Index of left operand (-1 for starting seeds)
operand2: list[int] = []  # Index of right operand (-1 for starting seeds)
levels: list[int] = []

# Fast O(1) lookup: value -> node_id
#value_to_id: dict[int, int] = {}
value_to_ids: dict[int, list[int]] = {}

def parse_arguments():
    ap = argparse.ArgumentParser(
        description="Create a program of instructions to calculate a set of targets using arithmetic math.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""examples:
    python3 elf_calculator_flat_list_dag.py
    python3 elf_calculator_flat_list_dag.py 14 --save-dag-to-file
    python3 elf_calculator_flat_list_dag.py 14 --load-dag-from-file
    """,
    )
    ap.add_argument(
        "puzzle",
        nargs="?",
        type=int,
        help='puzzle id to solve, a range "1-1000" (default: 61)',
    )
    ap.add_argument(
        "--puzzles-csv",
        metavar="FILE",
        help="puzzles csv file to read from (default: Santa2026/data/puzzles.csv)",
        default="Santa2026/data/puzzles.csv",
    )
    ap.add_argument(
        "--solution-csv",
        metavar="FILE",
        help="solution csv file to write to (default: Santa2026/data/solution_{puzzle_id}.csv)",
    )
    ap.add_argument(
        "--save-dag-to-file",
        action=argparse.BooleanOptionalAction,
        help="saves the DAG to a pickle file",
        default=False,
    )
    ap.add_argument(
        "--load-dag-from-file",
        action=argparse.BooleanOptionalAction,
        help="loads the DAG from a pickle file",
        default=False,
    )
    ap.add_argument(
        "--dag-file",
        metavar="FILE",
        help="backup dag pickle file (default: Santa2026/data/dag_{puzzle_id}.pkl)",
    )
    args = ap.parse_args()

    puzzle_id = args.puzzle if args.puzzle is not None else 61

    if args.solution_csv:
        solution_csv = args.solution_csv
    else:
        solution_csv = f"Santa2026/data/solution_{puzzle_id}.csv"

    if args.dag_file:
        dag_file = args.dag_file
    else:
        dag_file = f"Santa2026/data/dag_{puzzle_id}.pkl"

    return (
        puzzle_id,
        args.puzzles_csv,
        solution_csv,
        args.save_dag_to_file,
        args.load_dag_from_file,
        dag_file,
    )


def get_puzzle(puzzles_csv):
    puzzle = pd.read_csv(puzzles_csv)

    row = puzzle.iloc[puzzle_id - 1]
    raw_val = row["starting_values"]
    starting_values = ast.literal_eval(raw_val) if isinstance(raw_val, str) else raw_val
    raw_val = row["targets"]
    targets = ast.literal_eval(raw_val) if isinstance(raw_val, str) else raw_val
    value_limit = int(row["value_limit"])
    max_registers = int(row["registers"])
    min_value = 1

    return (
        starting_values,
        targets,
        value_limit,
        max_registers,
        min_value,
        row
    )


def replay(puzzle_row, prog):
    starts = json.loads(puzzle_row["starting_values"])
    targets = set(json.loads(puzzle_row["targets"]))
    limit = int(puzzle_row["value_limit"])
    n_regs = int(puzzle_row["registers"])
    assert len(prog) <= 4096, "Program exceeds 4096 steps"
    assert len(json.dumps(prog, separators=(",", ":")).encode("utf-8")) <= 131072
    regs = [None] * n_regs
    for idx, v in enumerate(starts):
        regs[idx] = v
    seen = set(starts)
    for step in prog:
        assert isinstance(step, list) and len(step) == 4
        op, i, j, d = step
        assert type(i) is int and type(j) is int and type(d) is int
        assert 0 <= i < n_regs and 0 <= j < n_regs and 0 <= d < n_regs
        a, b = regs[i], regs[j]
        assert a is not None and b is not None
        if op == "+":
            v = a + b
        elif op == "-":
            assert a > b
            v = a - b
        elif op == "*":
            v = a * b
        elif op == "/":
            assert b != 0 and a % b == 0
            v = a // b
        else:
            raise AssertionError(f"Invalid op: {op}")
        assert 1 <= v <= limit
        regs[d] = v
        seen.add(v)
    assert targets.issubset(seen), "Missing targets"
    return len(prog)


def add_seed(val: int) -> int:
    nid = len(answers)
    answers.append(val)
    operators.append(None)
    operand1.append(-1)
    operand2.append(-1)
    levels.append(0)
    value_to_ids[val] = [nid]
    return nid

def add_node(op: str, op1: int, op2: int, val: int, level: int) -> int:
    existing_nids = value_to_ids.get(val)

    if existing_nids is not None:
        #first_level = levels[existing_nids[0]]
        #if level > first_level + 1 or len(existing_nids) >= 25:
        #    return None

        if val == 1:
            return None
        
        # Avoid storing the exact same (op, op1, op2) recipe twice
        for old_nid in existing_nids:
            if operators[old_nid] == op and operand1[old_nid] == op1 and operand2[old_nid] == op2:
                return None
            if (operators[old_nid] == "+" or operators[old_nid] == "*") and operand1[old_nid] == op2:
                return None

    nid = len(answers)
    answers.append(val)
    operators.append(op)
    operand1.append(op1)
    operand2.append(op2)
    levels.append(level)

    if existing_nids is None:
        value_to_ids[val] = [nid]
    else:
        existing_nids.append(nid)

    #print(f"Added node: {operand1[nid]} {operators[nid]} {operand2[nid]} = {answers[nid]}, nid = {[nid]}")
    return nid


def process_addition(op1, op2, level):
    value = op1 + op2
    if min_value <= value <= value_limit:
        _ = add_node("+", op1, op2, value, level)


def process_subtraction(op1, op2, level):
    value = op1 - op2
    if min_value <= value <= value_limit:
        _ = add_node("-", op1, op2, value, level)


def process_multiplication(op1, op2, level):
    value = op1 * op2
    if min_value <= value <= value_limit and op1 != 1 and op2 != 1:
        _ = add_node("*", op1, op2, value, level)


def process_division(op1, op2, level):
    if op2 != 0 and op1 % op2 == 0:
        value = op1 // op2
        if min_value <= value <= value_limit:
            _ = add_node("/", op1, op2, value, level)


def show_values():
    print(" ")
    for value in answers:
        nids = value_to_ids[value]
        for nid in nids:
            print(f"level: {levels[nid]}, instruction: {operand1[nid]} {operators[nid]} {operand2[nid]} = {answers[nid]} {'<==' if answers[nid] in targets else ''}")


def get_found_targets():
    found_targets = []
    for target in targets:
        if target in value_to_ids and target not in found_targets:
            found_targets.append(target)
    return(found_targets)


def lookup_answer(target_answer: int):
    nid = value_to_id.get(target_answer)
    if nid is None:
        return None

    op = operators[nid]
    if op is None:
        return {
            "answer": target_answer,
            "level": levels[nid],
            "operator": None,
            "operand1": None,
            "operand2": None,
        }

    op1 = answers[operand1[nid]]
    op2 = answers[operand2[nid]]

    return {
        "answer": target_answer,
        "level": levels[nid],
        "operator": op,
        "operand1": op1,
        "operand2": op2,
    }


def save_dag(filepath: str) -> None:
    payload = {
        "answers": answers,
        "operators": operators,
        "operand1": operand1,
        "operand2": operand2,
        "levels": levels,
    }
    with open(filepath, "wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"\nDAG saved to {filepath}\n")


def load_dag(filepath: str):
    with open(filepath, "rb") as f:
        payload = pickle.load(f)
    print(f"\nDAG loaded from {filepath}\n")

    answers = payload["answers"]
    operators = payload["operators"]
    operand1 = payload["operand1"]
    operand2 = payload["operand2"]
    levels = payload["levels"]
    value_to_ids: dict[int, list[int]] = {}
    for idx, val in enumerate(answers):
        value_to_ids.setdefault(val, []).append(idx)
    return answers, operators, operand1, operand2, levels, value_to_ids


def get_all_paths(target_val: int, visiting: frozenset[int] = frozenset()) -> list[list[int]]:
    """
    Returns all possible valid DAG paths (as lists of unique nid's in execution order)
    that produce `target_val` without cycles.
    """
    if target_val in visiting:
        return []  # Prevent cycles (e.g., 4 -> 2 -> 4)

    next_visiting = visiting | {target_val}
    all_paths: list[list[int]] = []

    for nid in value_to_ids.get(target_val, []):
        op = operators[nid]

        # Base case: starting seed (costs 0 instructions, only needs its own seed nid)
        if op is None:
            all_paths.append([nid])
            continue

        op1_val = operand1[nid]
        op2_val = operand2[nid]

        # Skip useless identity ops like 5 / 1 = 5
        if op1_val == target_val or op2_val == target_val:
            continue

        # Recursively get all sub-paths for left and right operands
        left_paths = get_all_paths(op1_val, next_visiting)
        if not left_paths:
            continue

        # Optimization: if op1 == op2 (e.g., 4 + 4 = 8), reuse left_paths directly
        if op1_val == op2_val:
            for lp in left_paths:
                all_paths.append(lp + [nid])
        else:
            right_paths = get_all_paths(op2_val, next_visiting)
            for lp in left_paths:
                for rp in right_paths:
                    # Merge left and right node lists while preserving order and deduplicating shared nodes
                    merged = list(dict.fromkeys(lp + rp + [nid]))
                    all_paths.append(merged)

    return all_paths


def find_best_multi_target_program2(targets: list[int], max_paths_per_target: int = 200):
    # 1. Get all paths per target, sorted shortest-first (and optionally capped for larger puzzles)
    per_target_paths: list[list[list[int]]] = []
    for t in targets:
        print(f"\nProcessing target: {t}")
        paths = get_all_paths(t)
        print(f"{len(paths)} paths found for target {t}")
        paths.sort(key=lambda p: sum(1 for nid in p if operators[nid] is not None))
        per_target_paths.append(paths[:max_paths_per_target])

    best_merged_nids: list[int] | None = None
    best_cost = float("inf")

    # 2. Evaluate all combinations across the targets
    for combo in product(*per_target_paths):
        # Merge paths in order while deduplicating shared nid's
        merged: list[int] = []
        seen: set[int] = set()
        for path in combo:
            for nid in path:
                if nid not in seen:
                    seen.add(nid)
                    merged.append(nid)

        # Count actual instructions (exclude starting seeds where operators[nid] is None)
        cost = sum(1 for nid in merged if operators[nid] is not None)
        if cost < best_cost:
            best_cost = cost
            best_merged_nids = merged

    return best_merged_nids, int(best_cost)


def get_paths():
    paths = []
    for target in targets:
        target_nids = value_to_ids[target]
        for target_nid in target_nids:
            path = []
            path.append(target_nid)
            while True:
                operand1_nids = value_to_ids[operand1[target_nid]]
                for operand1_nid in operand1_nids:
                    if operand1[operand1_nid] == -1:
                        break

                operand2_nids = value_to_ids[operand2[target_nid]]
                for operand1_nid in operand1_nids:
                    for operand2_nid in operand2_nids:
                        if operand1[operand1_nid] == -1 or operand2[operand2_nid] == -1:

                            break


def nids_to_instructions(best_nids: list[int]) -> list[list]:
    # Keep only the first nid that produces each distinct value
    chosen_val_to_nid: dict[int, int] = {}
    unique_val_nids: list[int] = []

    for nid in best_nids:
        val = answers[nid]
        if val not in chosen_val_to_nid:
            chosen_val_to_nid[val] = nid
            unique_val_nids.append(nid)

    nodes = [(levels[nid], nid, True) for nid in unique_val_nids]
    return create_instructions(nodes, chosen_val_to_nid)


def get_nodes():
    node_list = []
    for target in targets:
        nids = value_to_ids[target]
        node_list.append((levels[nid], nid, False))  # (level, node id, processed_flag)

    all_nodes_processed = False
    while not all_nodes_processed:
        new_node_list = []
        for node in node_list:
            nid = node[1]
            if node[2]:
                new_node_list.append(node)
            else:
                if not any(n[1] == node[1] for n in new_node_list):
                    new_node_list.append((levels[node[1]], node[1], True))
                if operand1[node[1]] != -1:
                    nid = value_to_id[operand1[node[1]]]
                    new_node_list.append((levels[nid], nid, False))
                if operand2[node[1]] != -1:
                    nid = value_to_id[operand2[node[1]]]
                    new_node_list.append((levels[nid], nid, False))
        all_nodes_processed = all(n[2] for n in new_node_list)
        node_list = new_node_list
    node_list.sort(key=lambda x: (x[0], x[1]))
    return node_list

            
def create_instructions(nodes, chosen_val_to_nid):
    remaining_uses = {n[1]: 0 for n in nodes}
    for n in nodes:
        nid = n[1]
        if operators[nid] is not None:
            op1_nid = chosen_val_to_nid[operand1[nid]]
            op2_nid = chosen_val_to_nid[operand2[nid]]
            remaining_uses[op1_nid] += 1
            remaining_uses[op2_nid] += 1

    # Reserve registers 0..len(starting_values)-1 for starting seeds just like replay()
    nid_to_reg: dict[int, int] = {}
    free_regs = list(range(len(starting_values), max_registers))

    for idx, val in enumerate(starting_values):
        seed_nid = value_to_ids[val][0]
        nid_to_reg[seed_nid] = idx
        if remaining_uses.get(seed_nid, 0) == 0:
            free_regs.insert(0, idx)

    instructions = []

    for node in nodes:
        nid = node[1]
        if operators[nid] is None:
            continue

        op1_nid = chosen_val_to_nid[operand1[nid]]
        op2_nid = chosen_val_to_nid[operand2[nid]]

        operand1_reg = nid_to_reg[op1_nid]
        operand2_reg = nid_to_reg[op2_nid]

        remaining_uses[op1_nid] -= 1
        remaining_uses[op2_nid] -= 1

        if remaining_uses[op1_nid] == 0:
            free_regs.append(operand1_reg)
        if op2_nid != op1_nid and remaining_uses[op2_nid] == 0:
            free_regs.append(operand2_reg)

        answer_reg = free_regs.pop(0)
        nid_to_reg[nid] = answer_reg

        instruction = [operators[nid], operand1_reg, operand2_reg, answer_reg]
        instructions.append(instruction)

    return instructions

def process_iterations(starting_values):
    for val in starting_values:
        if val not in value_to_ids:
            add_seed(val)

    # Track unique values discovered in the previous iteration
    frontier = list(value_to_ids.keys())
    all_unique_vals = list(frontier)
    target_set = set(targets)
    found_set = target_set & set(frontier)

    for j in range(1, 20):
        if not frontier or len(found_set) == len(target_set):
            break

        iteration_start_time = time.perf_counter()
        old_vals = all_unique_vals[:-len(frontier)] if len(all_unique_vals) > len(frontier) else []
        print(f"\nIteration {j} starting: unique values: {len(all_unique_vals)} (frontier: {len(frontier)})")

        new_unique_vals = []

        # Local bindings avoid global dict/list lookups in tight loops
        v_limit = value_limit
        v_min = min_value
        v_ids = value_to_ids

        def try_add(op: str, a: int, b: int, val: int):
            existing = v_ids.get(val)
            if existing is None:
                add_node(op, a, b, val, j)
                new_unique_vals.append(val)
                if val in target_set:
                    found_set.add(val)
            elif levels[existing[0]] >= j - 1 and len(existing) < 15:
                # Only keep alternative recipes within 1 level of first discovery, capped at 15
                add_node(op, a, b, val, j)

        # 1. Pair new frontier values against all older values
        for op1 in frontier:
            for op2 in old_vals:
                # Commutative ops (+, *) run once per pair
                v = op1 + op2
                if v_min <= v <= v_limit:
                    try_add("+", op1, op2, v)

                if op1 > 1 and op2 > 1:
                    v = op1 * op2
                    if v <= v_limit:
                        try_add("*", op1, op2, v)

                # Non-commutative ops (-, /) run in the valid direction
                if op1 > op2:
                    v = op1 - op2
                    if v >= v_min:
                        try_add("-", op1, op2, v)
                    if op2 > 1 and op1 % op2 == 0:
                        v = op1 // op2
                        if v >= v_min:
                            try_add("/", op1, op2, v)
                elif op2 > op1:
                    v = op2 - op1
                    if v >= v_min:
                        try_add("-", op2, op1, v)
                    if op1 > 1 and op2 % op1 == 0:
                        v = op2 // op1
                        if v >= v_min:
                            try_add("/", op2, op1, v)

        # 2. Pair frontier values against other frontier values (upper triangle only)
        f_len = len(frontier)
        for idx1 in range(f_len):
            op1 = frontier[idx1]
            for idx2 in range(idx1, f_len):
                op2 = frontier[idx2]

                v = op1 + op2
                if v_min <= v <= v_limit:
                    try_add("+", op1, op2, v)

                if op1 > 1 and op2 > 1:
                    v = op1 * op2
                    if v <= v_limit:
                        try_add("*", op1, op2, v)

                if op1 > op2:
                    v = op1 - op2
                    if v >= v_min:
                        try_add("-", op1, op2, v)
                    if op2 > 1 and op1 % op2 == 0:
                        v = op1 // op2
                        if v >= v_min:
                            try_add("/", op1, op2, v)
                elif op2 > op1:
                    v = op2 - op1
                    if v >= v_min:
                        try_add("-", op2, op1, v)
                    if op1 > 1 and op2 % op1 == 0:
                        v = op2 // op1
                        if v >= v_min:
                            try_add("/", op2, op1, v)

        frontier = new_unique_vals
        all_unique_vals.extend(new_unique_vals)

        iteration_stop_time = time.perf_counter()
        print(f"Iteration {j} completed: total nodes: {len(answers)}, unique values: {len(all_unique_vals)}")
        print(f"Total time (seconds): {iteration_stop_time - iteration_start_time:.2f}")
        print(f"{len(found_set)} out of {len(target_set)} found")


def process_iterations2(starting_values):
    for val in starting_values:
        add_seed(val)
    for j in range(1, 20):
        iteration_start_time = time.perf_counter()
        answers_set = set(answers) # removes duplicates
        print(f"\nIteration {j} starting: starting count: {len(answers_set)}")
        for op1 in answers_set:
            for op2 in answers_set:
                process_addition(op1, op2, j)
                process_subtraction(op1, op2, j)
                process_multiplication(op1, op2, j)
                process_division(op1, op2, j)

        found_targets = get_found_targets()
        iteration_stop_time = time.perf_counter()
        print(f"Iteration {j} completed: total nodes: {len(answers)}, unique nodes: {len(set(answers))}")
        print(f"Total time (seconds): {iteration_stop_time - iteration_start_time:.2f}")
        print(f"{len(found_targets)} out of {len(targets)} found")
        if len(found_targets) == len(targets):
            break

def prune_supersets(paths: list[tuple[int, ...]]) -> list[tuple[int, ...]]:
    """
    Removes any path whose set of operation nid's is a strict superset of (or identical to)
    another path in `paths`. 100% lossless for minimum-instruction optimization.
    """
    if len(paths) <= 1:
        return paths

    # Sort shortest-first so smaller paths are checked first
    # Note: seed nodes (operators[nid] is None) cost 0 instructions, so exclude them from dominance
    annotated = []
    for p in paths:
        op_set = frozenset(nid for nid in p if operators[nid] is not None)
        annotated.append((len(op_set), op_set, p))
    annotated.sort(key=lambda x: x[0])

    kept_sets: list[frozenset[int]] = []
    kept_paths: list[tuple[int, ...]] = []

    for _, op_set, p in annotated:
        # If any already-kept path's op_set is a subset of this op_set, this path is dominated
        if any(existing <= op_set for existing in kept_sets):
            continue
        kept_sets.append(op_set)
        kept_paths.append(p)

    return kept_paths


def get_pareto_paths(
    target_val: int,
    visiting: frozenset[int] = frozenset(),
    memo: dict[tuple[int, frozenset[int]], list[tuple[int, ...]]] | None = None,
) -> list[tuple[int, ...]]:
    """
    Returns all Pareto-optimal (non-superset) valid DAG paths for `target_val`
    in topological execution order.
    """
    if memo is None:
        memo = {}

    if target_val in visiting:
        return []

    # Note: memoize by target_val when no ancestors are blocked, or by (target_val, visiting)
    state_key = (target_val, visiting)
    if state_key in memo:
        return memo[state_key]

    next_visiting = visiting | {target_val}
    raw_paths: list[tuple[int, ...]] = []

    for nid in value_to_ids.get(target_val, []):
        op = operators[nid]

        if op is None:
            raw_paths.append((nid,))
            continue

        op1_val = operand1[nid]
        op2_val = operand2[nid]

        if op1_val == target_val or op2_val == target_val:
            continue

        left_paths = get_pareto_paths(op1_val, next_visiting, memo)
        if not left_paths:
            continue

        if op1_val == op2_val:
            for lp in left_paths:
                raw_paths.append(lp + (nid,))
        else:
            right_paths = get_pareto_paths(op2_val, next_visiting, memo)
            for lp in left_paths:
                lp_set = set(lp)
                for rp in right_paths:
                    merged = lp + tuple(x for x in rp if x not in lp_set) + (nid,)
                    raw_paths.append(merged)

    # Prune dominated supersets BEFORE returning to parent callers!
    pruned = prune_supersets(raw_paths)
    memo[state_key] = pruned
    return pruned


def find_best_multi_target_program(targets: list[int]):
    shared_memo: dict[tuple[int, frozenset[int]], list[tuple[int, ...]]] = {}
    per_target_paths: list[list[tuple[int, ...]]] = []

    for t in targets:
        print(f"Processing target: {t}", flush=True)
        paths = get_pareto_paths(t, memo=shared_memo)
        if not paths:
            raise ValueError(f"No paths found for target {t}")
        print(f"  -> {len(paths)} Pareto-optimal paths kept")
        per_target_paths.append(paths)

    best_merged_nids: list[int] | None = None
    best_cost = float("inf")

    for combo in product(*per_target_paths):
        merged: list[int] = []
        seen: set[int] = set()
        for path in combo:
            for nid in path:
                if nid not in seen:
                    seen.add(nid)
                    merged.append(nid)

        cost = sum(1 for nid in merged if operators[nid] is not None)
        if cost < best_cost:
            best_cost = cost
            best_merged_nids = merged

    return best_merged_nids, int(best_cost)


if __name__ == "__main__":
    total_start_time = time.perf_counter()
    puzzle_id, puzzles_csv, solution_csv, save_dag_to_file, load_dag_from_file, dag_file = parse_arguments()
    starting_values, targets, value_limit, max_registers, min_value, row = get_puzzle(puzzles_csv)
    target_set = set(targets)

    print(f"\nInitial Values ({len(starting_values)}): {starting_values}")
    print(f"Targets ({len(targets)}): {targets}")
    print(f"Register Bounds: [{min_value}, {value_limit}] | Max Registers: {max_registers}")

    if load_dag_from_file:
        answers, operators, operand1, operand2, levels, value_to_ids = load_dag(dag_file)
        found_targets = get_found_targets()
    else:
        process_iterations(starting_values)
        
    if save_dag_to_file:
        save_dag(dag_file)

    #paths = get_all_paths(87128)
    #print(f"Found {len(paths)} acyclic paths for 87128:\n")

    #for idx, path in enumerate(paths, 1):
    #    # Filter to actual operations (skip starting seeds)
    #    steps = [nid for nid in path if operators[nid] is not None]
    #    exprs = [f"[{nid}] {operand1[nid]} {operators[nid]} {operand2[nid]} = {answers[nid]}" for nid in steps]
    #    print(f"Path {idx:2d} ({len(steps)} instructions): " + "  -->  ".join(exprs))

    best_nids, min_instructions = find_best_multi_target_program(targets)
    print(f"\nMinimum total instructions for {targets}: {min_instructions}\n")

    for nid in best_nids:
        if operators[nid] is not None:
            print(f"[{nid}] {operand1[nid]} {operators[nid]} {operand2[nid]} = {answers[nid]}")

    #show_values()
    #nodes = get_nodes()
    #print(f"\nNodes ({len(nodes)}):")
    #for node in nodes:
    #    print(f"Node: {node}, {operand1[node[1]]} {operators[node[1]]} {operand2[node[1]]} = {answers[node[1]]}")

    #instructions = create_instructions(nodes)

    instructions = nids_to_instructions(best_nids)
    print(f"\nInstructions ({len(instructions)}):")
    for step in instructions:
        print(step)
    program_length = replay(row, instructions)

    solution_df = pd.DataFrame(columns=["id", "program"])
    solution_df.loc[len(solution_df)] = [
        f"scored_{puzzle_id:04d}",
        json.dumps(instructions, separators=(",", ":")),
    ]
    solution_df.to_csv(solution_csv, index=False)
    print(f"\nSolution saved to {solution_csv}")

    total_end_time = time.perf_counter()
    print(f"\nTotal time taken: {total_end_time - total_start_time:.2f} seconds")
    