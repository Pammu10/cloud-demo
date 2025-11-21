import json
import re
import os

# Order of files to merge, respecting dependencies
files = [
    "config.py",
    "utils.py",
    "env.py",
    "ddpg_dps.py",
    "tdb_a_es.py",
    "tlpurr.py",
    "demo_integrated.py"
]

def read_file(filename):
    with open(filename, 'r', encoding='utf-8') as f:
        return f.read()

def clean_imports(code):
    lines = code.split('\n')
    new_lines = []
    for line in lines:
        # Remove local imports like 'from .env import ...' or 'from utils import ...'
        # We assume all these modules are now in the notebook namespace
        if re.match(r'^\s*from\s+\.?\w+\s+import\s+', line):
            # Check if it's one of our local modules
            modules = ['config', 'utils', 'env', 'ddpg_dps', 'tdb_a_es', 'tlpurr']
            is_local = False
            for mod in modules:
                if f"from {mod}" in line or f"from .{mod}" in line:
                    is_local = True
                    break
            if is_local:
                new_lines.append(f"# {line}  # Converted to notebook cell")
                continue
        new_lines.append(line)
    return '\n'.join(new_lines)

cells = []

# 1. Header Cell
header_source = [
    "# Integrated IoV Simulation Demo\n",
    "\n",
    "This notebook combines all modules into a single executable demo.\n",
    "It implements the Joint Optimization of Delay and Energy Consumption in Urban IoV.\n"
]
cells.append({
    "cell_type": "markdown",
    "metadata": {},
    "source": header_source
})

# 2. Standard Imports Cell
imports_source = [
    "import numpy as np\n",
    "import matplotlib.pyplot as plt\n",
    "from matplotlib.gridspec import GridSpec\n",
    "import torch\n",
    "import torch.nn as nn\n",
    "import torch.optim as optim\n",
    "from collections import deque\n",
    "import random\n",
    "import math\n",
    "import time\n",
    "import sys\n",
    "\n",
    "# Set random seeds for reproducibility\n",
    "np.random.seed(42)\n",
    "torch.manual_seed(42)\n",
    "random.seed(42)\n"
]
cells.append({
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": imports_source
})

# 3. Process each file into a cell
for filename in files:
    if not os.path.exists(filename):
        print(f"Warning: {filename} not found!")
        continue
        
    code = read_file(filename)
    cleaned_code = clean_imports(code)
    
    # Special handling for demo_integrated.py to make it runnable
    if filename == "demo_integrated.py":
        # Remove the if __name__ == "__main__": block and call main() directly
        cleaned_code = cleaned_code.replace('if __name__ == "__main__":', '# if __name__ == "__main__":')
        cleaned_code = cleaned_code.replace('    main()', '#    main()')
        
        # Add a markdown header before the file content
        cells.append({
            "cell_type": "markdown",
            "metadata": {},
            "source": [f"## Module: `{filename}`\n"]
        })
    else:
        cells.append({
            "cell_type": "markdown",
            "metadata": {},
            "source": [f"## Module: `{filename}`\n"]
        })

    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {
            "collapsed": True 
        },
        "outputs": [],
        "source": cleaned_code.splitlines(True) # splitlines(True) keeps newlines
    })

# 4. Execution Cell
exec_source = [
    "# Run the integrated demo\n",
    "print('Starting Demo...')\n",
    "demo = IntegratedDemo(num_episodes=50, num_buses=3, num_vehicles=10, phi=0.6)\n",
    "demo.run_demo()\n",
    "fig = demo.plot_results()\n",
    "plt.show()\n"
]
cells.append({
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": exec_source
})

# Construct Notebook JSON
notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "codemirror_mode": {
                "name": "ipython",
                "version": 3
            },
            "file_extension": ".py",
            "mimetype": "text/x-python",
            "name": "python",
            "nbconvert_exporter": "python",
            "pygments_lexer": "ipython3",
            "version": "3.8.5"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 4
}

with open("demo.ipynb", "w", encoding='utf-8') as f:
    json.dump(notebook, f, indent=2)

print("Successfully created demo.ipynb")
