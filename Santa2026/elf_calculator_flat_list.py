import argparse
import ast
import json
import pickle
import time

import pandas as pd

# 1. Parallel flat lists (index = node_id)
answers: list[int] = []  # Computed value
operators: list[str | None] = []  # '+', '-', '*', '/' (None for starting seeds)
operand1: list[int] = []  # Index of left operand (-1 for starting seeds)
operand2: list[int] = []  # Index of right operand (-1 for starting seeds)
levels: list[int] = []

# Fast O(1) lookup: value -> node_id
value_to_id: dict[int, int] = {}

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
    value_to_id[val] = nid
    return nid

def add_node(op: str, op1: int, op2: int, val: int, level: int) -> int:
    #new_level = max(levels[value_to_id[op1]], levels[value_to_id[op2]]) + 1

    nid = len(answers)
    answers.append(val)
    operators.append(op)
    operand1.append(op1)
    operand2.append(op2)
    levels.append(level)
    value_to_id[val] = nid
    return nid


def process_addition(op1, op2, level):
    value = op1 + op2
    if min_value <= value <= value_limit and value not in value_to_id:
        _ = add_node("+", op1, op2, value, level)


def process_subtraction(op1, op2, level):
    value = op1 - op2
    if min_value <= value <= value_limit and value not in value_to_id:
        _ = add_node("-", op1, op2, value, level)


def process_multiplication(op1, op2, level):
    value = op1 * op2
    if min_value <= value <= value_limit and value not in value_to_id:
        _ = add_node("*", op1, op2, value, level)


def process_division(op1, op2, level):
    if op2 != 0 and op1 % op2 == 0:
        value = op1 // op2
        if min_value <= value <= value_limit and value not in value_to_id:
            _ = add_node("/", op1, op2, value, level)


def show_values():
    print(" ")
    for value in answers:
        nid = value_to_id[value]
        print(f"level: {levels[nid]}, instruction: {operand1[nid]} {operators[nid]} {operand2[nid]} = {answers[nid]} {'<==' if answers[nid] in targets else ''}")


def get_found_targets():
    found_targets = []
    for target in targets:
        if target in value_to_id and target not in found_targets:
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
    value_to_id = {val: idx for idx, val in enumerate(answers)}
    return answers, operators, operand1, operand2, levels, value_to_id


def get_nodes():
    node_list = []
    for target in targets:
        nid = value_to_id[target]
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

            
def create_instructions(nodes):
    # Initialize each nid remaining uses to 0
    remaining_uses = {n[1]: 0 for n in nodes}
    for n in nodes:
        nid = n[1]
        if operators[nid] is not None:
            remaining_uses[value_to_id[operand1[nid]]] += 1
            remaining_uses[value_to_id[operand2[nid]]] += 1
    free_regs = list(range(max_registers))
    new_node_list = [] # (nid, register)
    instructions = []
    for node in nodes:
        nid = node[1]
        if operators[nid] is None:
            new_node_list.append((nid, free_regs.pop(0)))
        else:
            for n in new_node_list:
                if n[0] == value_to_id[operand1[nid]]:
                    operand1_reg = n[1]
                    remaining_uses[n[0]] -= 1
                    if remaining_uses[n[0]] < 1:
                        free_regs.insert(0, n[1])
                    break
            for n in new_node_list:
                if n[0] == value_to_id[operand2[nid]]:
                    operand2_reg = n[1]
                    remaining_uses[n[0]] -= 1
                    if remaining_uses[n[0]] < 1:
                        free_regs.insert(0, n[1])
                    break
            answer_reg = free_regs.pop(0)
            instruction = [operators[nid], operand1_reg, operand2_reg, answer_reg]
            new_node_list.append((node[1], answer_reg))
            if instruction not in instructions:
                instructions.append(instruction)
    return instructions


def process_iterations(starting_values):
    for val in starting_values:
        add_seed(val)
    for j in range(1, 20):
        iteration_start_time = time.perf_counter()
        answers_set = set(answers)
        print(f"\nIteration {j} starting: starting count: {len(answers_set)}")
        for op1 in answers_set:
            for op2 in answers_set:
                process_addition(op1, op2, j)
                process_subtraction(op1, op2, j)
                process_multiplication(op1, op2, j)
                process_division(op1, op2, j)
            found_targets = get_found_targets()
            if len(found_targets) == len(targets):
                break

        found_targets = get_found_targets()
        iteration_stop_time = time.perf_counter()
        print(f"Iteration {j} completed: ending count: {len(answers)}")
        print(f"Total time (seconds): {iteration_stop_time - iteration_start_time:.2f}")
        print(f"{len(found_targets)} out of {len(targets)} found")
        if len(found_targets) == len(targets):
            break

if __name__ == "__main__":
    total_start_time = time.perf_counter()
    puzzle_id, puzzles_csv, solution_csv, save_dag_to_file, load_dag_from_file, dag_file = parse_arguments()
    starting_values, targets, value_limit, max_registers, min_value, row = get_puzzle(puzzles_csv)
    target_set = set(targets)

    print(f"\nInitial Values ({len(starting_values)}): {starting_values}")
    print(f"Targets ({len(targets)}): {targets}")
    print(f"Register Bounds: [{min_value}, {value_limit}] | Max Registers: {max_registers}")

    if load_dag_from_file:
        answers, operators, operand1, operand2, levels, value_to_id = load_dag(dag_file)
        found_targets = get_found_targets()
    else:
        process_iterations(starting_values)
        
    if save_dag_to_file:
        save_dag(dag_file)

    #show_values()
    nodes = get_nodes()
    print(f"\nNodes ({len(nodes)}):")
    for node in nodes:
        print(f"Node: {node}, {operand1[node[1]]} {operators[node[1]]} {operand2[node[1]]} = {answers[node[1]]}")
    instructions = create_instructions(nodes)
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
