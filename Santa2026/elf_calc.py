import argparse
import ast
import json
import pickle
import time
from dataclasses import dataclass

import pandas as pd
from treelib import Tree

# Todo:
# 1. In the dataclass store the id of operand2 as opposed to the value.  This will avoid the lookups every time that node needs to be computed.

@dataclass(slots=True)
class NodeData:
    operator: str
    operand2: int
    answer: int
    register: int

def parse_arguments():
    ap = argparse.ArgumentParser(
    description="Create a program of instructions to calculate a set of targets using arithmetic math.",
    formatter_class=argparse.RawDescriptionHelpFormatter,
    epilog="""examples:
    python3 elf_calculator.py
    python3 elf_calculator.py 61 --puzzles-csv "data/puzzles.csv" --solution-csv "data/solution_61.csv" --save-tree-to-file True --load-tree-from-file False
    """)
    ap.add_argument("puzzle", nargs="?", type=int,
                    help='puzzle id to solve, a range "1-1000" (default: 61)')
    ap.add_argument("--puzzles-csv", metavar="FILE", help="puzzles csv file to read from (default: data/puzzles.csv)",
                    default="data/puzzles.csv")
    ap.add_argument("--solution-csv", metavar="FILE", help="solution csv file to write to (default: data/solution_{puzzle_id}.csv)")
    ap.add_argument("--save-tree-to-file", metavar=bool,
                    help='saves the tree to a file, the file is stored as data/tree_{puzzle-id}.pkl',
                    default=True)
    ap.add_argument("--load-tree-from-file", metavar=bool,
                    help='loads the tree from a file, load from file data/tree_{puzzle-id}.pkl',
                    default=False)
    args = ap.parse_args()

    puzzle_id = args.puzzle if args.puzzle is not None else 61

    if args.solution_csv:
        solution_csv = args.solution_csv
    else:
        solution_csv = f"data/solution_{puzzle_id}.csv"
    return puzzle_id, args.puzzles_csv, solution_csv, args.save_tree_to_file, args.load_tree_from_file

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
        print(f"step: {step}, regs: {regs}")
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

def save_treelib(tree_obj: Tree, filepath: str) -> None:
    print(f"\nSaving tree to {filepath}\n")
    with open(filepath, "wb") as f:
        pickle.dump(tree_obj, f, protocol=pickle.HIGHEST_PROTOCOL)

def load_treelib(filepath: str) -> Tree:
    print(f"\nLoading tree from {filepath}\n")
    with open(filepath, "rb") as f:
        return pickle.load(f)

def get_next_available_register(node_list):
    # Loop through the node list and find any nodes that has a register assigned that doesn't have any nodes pointing to that node
    for node in node_list:
        register = None
        if node[1].data.register is not None and not node[3]:
            register = node[1].data.register
            for check_node in node_list:
                if check_node[1].data.register is None:
                    # Check to see if either the parent node or the operand2 node points to the node. If it does the register cannot be reused.
                    parent_node = tree.parent(check_node[1].identifier)
                    if node[1].identifier == parent_node.identifier:
                        register = None
                        break
                    operand2_node = next((n for n in node_list if n[1].data.answer == check_node[1].data.operand2), None)
                    if operand2_node is not None and node[1].identifier == operand2_node[1].identifier:
                        register = None
                        break
            if register is not None:
                break
    return register, node[1].identifier

total_start_time = time.perf_counter()
puzzle_id, puzzles_csv, solution_csv, save_tree_to_file, load_tree_from_file = parse_arguments()
puzzle = pd.read_csv(puzzles_csv)  # Load the CSV file into a DataFrame

# Get puzzle values
raw_val = puzzle.iloc[puzzle_id - 1]['starting_values']
starting_values = ast.literal_eval(raw_val) if isinstance(raw_val, str) else raw_val
raw_val = puzzle.iloc[puzzle_id - 1]['targets']
targets = ast.literal_eval(raw_val) if isinstance(raw_val, str) else raw_val
value_limit = puzzle.iloc[puzzle_id - 1]['value_limit']
max_registers = puzzle.iloc[puzzle_id - 1]['registers']

print(f"Initial Values: {starting_values}")
print(f"Targets ({len(targets)}): {targets}")
print(f"Register Bounds: [{0}, {value_limit}] | Max Registers: {max_registers}")

min_value = 1
register = 0
instructions = []

total_start_time = time.perf_counter()
puzzle_id, puzzles_csv, solution_csv, save_tree_to_file, load_tree_from_file = parse_arguments()
puzzle = pd.read_csv(puzzles_csv)  # Load the CSV file into a DataFrame

# Get puzzle values
raw_val = puzzle.iloc[puzzle_id - 1]['starting_values']
starting_values = ast.literal_eval(raw_val) if isinstance(raw_val, str) else raw_val
raw_val = puzzle.iloc[puzzle_id - 1]['targets']
targets = ast.literal_eval(raw_val) if isinstance(raw_val, str) else raw_val
value_limit = puzzle.iloc[puzzle_id - 1]['value_limit']
max_registers = puzzle.iloc[puzzle_id - 1]['registers']

print(f"Initial Values: {starting_values}")
print(f"Targets ({len(targets)}): {targets}")
print(f"Register Bounds: [{0}, {value_limit}] | Max Registers: {max_registers}")

if load_tree_from_file:
    tree = load_treelib(f"data/tree_{puzzle_id}.pkl")
    register = len(starting_values)
    found_targets = []
    for target in targets:
        # Find the node with the target value
        target_node = next((node for node in tree.all_nodes() if node.data.answer == target), None)
        if target_node:
            found_targets.append([target, target_node.identifier])  # Found target
else:
    tree = Tree()

    # Create root node.  This is a virtual node because the starting values are not a single value, but a list of values.
    tree.create_node(
        #tag="0",
        identifier="0",
        data=NodeData(operator=None, operand2=None, answer=None, register=None)
    )

    # Create a child node for each starting value.  These are the first level of nodes in the tree.
    for i, val in enumerate(starting_values):
        tree.create_node(
            #tag=f"0.{i+1}",
            identifier=f"0.{i+1}",
            parent="0",
            data=NodeData(operator=None, operand2=None, answer=val, register=register)
        )
        register += 1

    j = 0
    while j < 20:
        start_time = time.perf_counter()
        # Get a list of values in the tree
        tree_values = [
            node.data.answer
            for node in tree.all_nodes()
            if node.data is not None and node.data.answer is not None
        ]
        print(f"\nIteration {j} starting.  Processing {len(tree_values)} values.")
        tree_values_set = set(tree_values)  # Use a set for faster lookups
        
        for value1 in tree_values:
            node1 = next(node for node in tree.all_nodes() if node.data.answer == value1)
            i = len(tree.children(node1.identifier)) + 1
            for value2 in tree_values:
                # Process addition
                value = value1 + value2
                if value <= value_limit and value >= min_value and value not in tree_values_set:
                    tree.create_node(
                        #tag=f"{node1.tag}.{i}",
                        identifier=f"{node1.identifier}.{i}",
                        parent=node1.identifier,
                        data=NodeData(operator="+", operand2=value2, answer=value, register=None)
                    )
                    i += 1
                    tree_values_set.add(value)  # Add the new value to the set to avoid duplicates

                # Process subtraction
                value = value1 - value2
                if value <= value_limit and value >= min_value and value not in tree_values_set and value1 > value2:
                    # Get the identifier of the node with value1
                    tree.create_node(
                        #tag=f"{node1.tag}.{i}",
                        identifier=f"{node1.identifier}.{i}",
                        parent=node1.identifier,
                        data=NodeData(operator="-", operand2=value2, answer=value, register=None)
                    )
                    i += 1
                    tree_values_set.add(value)  # Add the new value to the set to avoid duplicates

                # Process multiplication
                value = value1 * value2
                if value <= value_limit and value >= min_value and value not in tree_values_set:
                    # Get the identifier of the node with value1
                    tree.create_node(
                        #tag=f"{node1.tag}.{i}",
                        identifier=f"{node1.identifier}.{i}",
                        parent=node1.identifier,
                        data=NodeData(operator="*", operand2=value2, answer=value, register=None)
                    )
                    i += 1
                    tree_values_set.add(value)  # Add the new value to the set to avoid duplicates

                # Process division
                if value2 != 0 and value1 % value2 == 0:
                    value = value1 // value2
                    if value <= value_limit and value >= min_value and value not in tree_values_set:
                        # Get the identifier of the node with value1
                        tree.create_node(
                            #tag=f"{node1.tag}.{i}",
                            identifier=f"{node1.identifier}.{i}",
                            parent=node1.identifier,
                            data=NodeData(operator="/", operand2=value2, answer=value, register=None)
                        )
                        i += 1
                        tree_values_set.add(value)  # Add the new value to the set to avoid duplicates
        
        found_targets = []
        for target in targets:
            # Find the node with the target value
            target_node = next((node for node in tree.all_nodes() if node.data.answer == target), None)
            if target_node:
                found_targets.append([target, target_node.identifier])  # Found target

        end_time = time.perf_counter()
        print(f"Iteration {j} complete.  Found {len(found_targets)} out of {len(targets)}.")
        print(f"Time taken for iteration {j}: {end_time - start_time:.2f} seconds")
        print(f"Total nodes created: {tree.size()}")
        if len(found_targets) == len(targets):
            print(f"\nAll targets found at iteration {j}")
            found_targets.sort(key=lambda x: x[0])  # Sort by target value
            print(f"Found Targets: {found_targets}")
            break

        j += 1

if save_tree_to_file:
    save_treelib(tree, f"data/tree_{puzzle_id}.pkl")

# Display the tree (disabling because the tree can be very large)
if tree.depth() <= 3:
    tree.show()
    tree.show(data_property="answer")

node_list = []
for target in found_targets:
    node = tree.get_node(target[1])
    node_list.append((None, node, False, False))  # (level, node, processed_flag, register_reassigned)

all_nodes_processed = False
level = 1
while not all_nodes_processed:
    new_node_list = []
    for node in node_list:
        if node[2] == False:
            # Add the parent node
            parent_node = tree.parent(node[1].identifier)
            if parent_node is not None and parent_node.identifier != "0":  # Exclude the root node
                # Check if node has already been added to the new_node_list
                if not any(n[1].identifier == parent_node.identifier for n in new_node_list):
                    new_node_list.append((level + 1, parent_node, False, False))
                else:
                    # Update the level for the existing node
                    for i, n in enumerate(new_node_list):
                        if n[1].identifier == parent_node.identifier:
                            new_node_list[i] = (level + 1, n[1], n[2], n[3])
                            break
            # Add the operand2 node
            operand2_node = next((n for n in tree.all_nodes() if n.data.answer == node[1].data.operand2), None)
            if operand2_node is not None and operand2_node.identifier != "0":  # Exclude the root node
                # Check if node has already been added to the new_node_list
                if not any(n[1].identifier == operand2_node.identifier for n in new_node_list):
                    new_node_list.append((level + 1, operand2_node, False, False))
                else:
                    # Update the level for the existing node
                    for i, n in enumerate(new_node_list):
                        if n[1].identifier == operand2_node.identifier:
                            new_node_list[i] = (level + 1, n[1], n[2], n[3])
                            break
            # Mark the current node as processed
            if not any(n[1].identifier == node[1].identifier for n in new_node_list):
                new_node_list.append((level, node[1], True, False))
            else:
                # Update the occurrence count for the existing node
                for i, n in enumerate(new_node_list):
                    if n[1].identifier == node[1].identifier:
                        new_node_list[i] = (n[0], n[1], n[2], n[3] + 1)
                        break
        else:
            if not any(n[1].identifier == node[1].identifier for n in new_node_list):
                new_node_list.append(node)

    # Check if all nodes are processed
    all_nodes_processed = all(n[2] for n in new_node_list)
    node_list = new_node_list
    level += 1

# Sort the node_list by level
node_list.sort(key=lambda x: x[0], reverse=True)

print(f"\nNode List ({len(node_list)}):")
for node in node_list:
    print(f"Level: {node[0]}, Node: {node[1].identifier}, Answer: {node[1].data.answer}, Operator: {node[1].data.operator}, Operand2 value: {node[1].data.operand2}, Processed: {node[2]}, Instruction assigned: {node[3]}, Register: {node[1].data.register}")

# Create instructions for all the nodes
for node in node_list:
    if node[1].data.operator is not None:
        parent_node = tree.parent(node[1].identifier)
        if parent_node.data.register is None:
            next_available_register, node_reassigned_identifier = get_next_available_register(node_list)
            if next_available_register is None:
                next_available_register = register
                register += 1
            else:
                for i, n in enumerate(node_list):
                    if n[1].identifier == node_reassigned_identifier:
                        node_list[i] = (n[0], n[1], n[2], True)
                        break
            parent_node.data.register = next_available_register
        operand2_node = next((n for n in tree.all_nodes() if n.data.answer == node[1].data.operand2), None)
        if operand2_node.data.register is None:
            next_available_register, node_reassigned_identifier = get_next_available_register(node_list)
            if next_available_register is None:
                next_available_register = register
                register += 1
            else:
                for i, n in enumerate(node_list):
                    if n[1].identifier == node_reassigned_identifier:
                        node_list[i] = (n[0], n[1], n[2], True)
                        break
            operand2_node.data.register = next_available_register
        if node[1].data.register is None:
            next_available_register, node_reassigned_identifier = get_next_available_register(node_list)
            if next_available_register is None:
                next_available_register = register
                register += 1
            else:
                for i, n in enumerate(node_list):
                    if n[1].identifier == node_reassigned_identifier:
                        node_list[i] = (n[0], n[1], n[2], True)
                        break
            node[1].data.register = next_available_register
        instruction = [node[1].data.operator, parent_node.data.register, operand2_node.data.register, node[1].data.register]
        if instruction not in instructions:
            instructions.append(instruction)

# Display the instructions
print(f"\nInstructions: {json.dumps(instructions).replace(' ', '')}\n")

program_length = replay(puzzle.iloc[puzzle_id-1], instructions)
print(f"\nProgram length: {program_length} steps")

program = []
solution_df = pd.DataFrame(columns=["id", "program"])
for inst in instructions:
    print(f"  {json.dumps(inst)}")
    program.append(inst)

solution_df.loc[len(solution_df)] = ['scored_' + f"{puzzle_id:04d}",json.dumps(program).replace(" ", "")]
solution_df.to_csv(solution_csv, index=False)
print(f"Solution saved to {solution_csv}")
total_end_time = time.perf_counter()
print(f"\nTotal time taken: {total_end_time - total_start_time:.2f} seconds")
        