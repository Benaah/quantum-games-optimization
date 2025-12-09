# Games & Optimization Projects

This directory contains implementations of quantum optimization algorithms applied to games, puzzles, and combinatorial optimization problems.

## Projects

### 1. QUBO Sudoku Solver (`qubo_sudoku_solver.py`)
**Difficulty**: Advanced  
**Description**: Solves Sudoku puzzles using Quantum Unconstrained Binary Optimization (QUBO) formulation and quantum optimization algorithms.

**Key Features**:
- Complete QUBO formulation for Sudoku constraints
- QAOA (Quantum Approximate Optimization Algorithm) implementation
- Classical brute force solver for comparison
- Advanced QUBO optimization techniques
- Iterative refinement approach
- Multiple solution method comparison
- Visualization of puzzle states and solution performance

**Supported Puzzle Sizes**:
- **4×4**: Small puzzles for testing and demonstration
- **9×9**: Standard Sudoku puzzles
- **16×16**: Larger puzzles (with appropriate hardware)

**Usage**:
```python
from qubo_sudoku_solver import QUBOSudokuSolver, AdvancedQUBOTechniques

# Create solver
solver = QUBOSudokuSolver(grid_size=9)

# Load or create puzzle
puzzle = solver.create_simple_puzzle()

# Create QUBO formulation
qubo = solver.create_sudoku_qubo(puzzle)

# Solve with QAOA
results = solver.solve_with_qaoa(qubo, num_layers=3, max_iter=100)

# Decode solution
solution = solver.decode_solution(results['best_solution'])

# Verify solution
is_valid = solver.verify_solution(solution)
```

**QUBO Constraints**:
- **Cell constraint**: Each cell contains exactly one number
- **Row constraint**: Each number appears once per row
- **Column constraint**: Each number appears once per column
- **Box constraint**: Each number appears once per box
- **Fixed constraints**: Given puzzle numbers are preserved

### 2. Traveling Salesman Problem (Coming Soon)
**Difficulty**: Advanced  
**Description**: Solve TSP using quantum optimization algorithms.

**Planned Features**:
- QUBO formulation for TSP
- Multiple quantum optimization algorithms
- Classical comparison algorithms
- Route visualization

### 3. Graph Coloring (Coming Soon)
**Difficulty**: Advanced  
**Description**: Solve graph coloring problems using quantum optimization.

**Planned Features**:
- QUBO formulation for graph coloring
- Chromatic number optimization
- Multiple graph types
- Coloring visualization

## QUBO Formulation

### Sudoku as QUBO
```python
# Binary variables x[i,j,k] = 1 if cell (i,j) contains value k+1
# Objective: Minimize constraint violations
# Constraints encoded as quadratic penalties
```

### General QUBO Structure
```python
# Minimize: x^T Q x + c^T x
# Subject to: x ∈ {0,1}^n
# Where Q is the QUBO matrix
```

## Quantum Optimization Algorithms

### QAOA Implementation
```python
# Quantum Approximate Optimization Algorithm
# Alternating application of problem and mixer Hamiltonians
# Classical optimization of parameters
```

### Available Optimizers
- **COBYLA**: Constrained optimization
- **SPSA**: Simultaneous perturbation
- **ADAM**: Adaptive moment estimation

## Requirements

- Qiskit >= 0.45.0
- D-Wave Ocean SDK (optional, for D-Wave solvers)
- NetworkX >= 3.1
- NumPy >= 1.24.0
- Matplotlib >= 3.7.0
- Seaborn >= 0.12.0

## Running the Projects

```bash
# Run Sudoku solver demonstration
python qubo_sudoku_solver.py

# Test with custom puzzle
python -c "from qubo_sudoku_solver import QUBOSudokuSolver; 
          solver = QUBOSudokuSolver(); 
          puzzle = solver.create_simple_puzzle(); 
          qubo = solver.create_sudoku_qubo(puzzle); 
          print(f'QUBO variables: {len(qubo)}')"
```

## Learning Objectives

1. **Understand QUBO formulation**
2. **Implement quantum optimization algorithms**
3. **Compare quantum vs classical optimization**
4. **Analyze optimization performance**
5. **Apply to real-world problems**

## Advanced Topics

### QUBO Optimization Techniques
- **Coefficient tuning**: Optimize penalty weights
- **Variable reduction**: Reduce problem size
- **Constraint relaxation**: Improve tractability

### Quantum Advantage Analysis
- **Solution quality**: Compare with classical methods
- **Scaling behavior**: Performance vs problem size
- **Hardware requirements**: Quantum resource analysis

### Hybrid Classical-Quantum
- **Pre-processing**: Classical problem simplification
- **Post-processing**: Classical solution refinement
- **Iterative approaches**: Combine both paradigms

## Problem Formulation

### Constraint Encoding
```python
# Equality constraints: (sum x_i - c)^2
# Inequality constraints: Slack variables
# Logical constraints: Quadratic penalties
```

### Objective Functions
```python
# Single objective: Direct minimization
# Multi-objective: Weighted combinations
# Hierarchical: Sequential optimization
```

## Next Steps

After mastering Sudoku:
1. Implement other puzzles (N-Queens, Knapsack)
2. Try portfolio optimization problems
3. Explore scheduling applications
4. Study maximum cut problems
5. Investigate machine learning applications

## References

- [QUBO Tutorial](https://arxiv.org/abs/1811.11538)
- [QAOA Original Paper](https://arxiv.org/abs/1411.4028)
- [D-Wave QUBO Guide](https://docs.dwavesys.com/docs/latest/c_gs_5.html)
- [Quantum Optimization Review](https://arxiv.org/abs/2012.01759)

## QUBO Applications

### Combinatorial Optimization
- **Graph problems**: Max-cut, graph coloring
- **Scheduling**: Job shop, vehicle routing
- **Allocation**: Bin packing, knapsack

### Machine Learning
- **Feature selection**: Optimal subset selection
- **Clustering**: K-means, hierarchical
- **Classification**: Support vector machines

### Financial Applications
- **Portfolio optimization**: Risk-return balance
- **Option pricing**: Risk-neutral valuation
- **Risk management**: VaR optimization

## Performance Tips

### Problem Formulation
- **Minimize variable count**: Reduce problem size
- **Balance constraints**: Avoid over-constraining
- **Scale coefficients**: Improve numerical stability

### Quantum Optimization
- **Start small**: Test with toy problems
- **Tune parameters**: Optimize algorithm settings
- **Monitor convergence**: Track solution quality

### Classical Comparison
- **Use appropriate baselines**: Compare with best classical methods
- **Consider problem instances**: Test representative cases
- **Analyze scaling**: Understand complexity growth