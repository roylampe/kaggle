# Santa 2026

## To download a solution file from Kaggle:
env/bin/python3 -m kaggle kernels output roylampe/santa2026-execute-elf-calculator/22 --file-pattern "^data/solution_0005\.csv$" -p .

## To run on a linux server in background:
nohup python3 -u Santa2026/elf_calculator_flat_list.py 14 --save-dag-to-file > Santa2026/logs/out_14.log 2>&1 &