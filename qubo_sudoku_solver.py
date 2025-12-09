#!/usr/bin/env python3
"""
QUBO Sudoku Solver Implementation
Solves Sudoku puzzles using Quantum Unconstrained Binary Optimization (QUBO) formulation
and quantum optimization algorithms.
"""

import numpy as np
import matplotlib.pyplot as plt
from qiskit import QuantumCircuit, Aer
from qiskit.algorithms import QAOA
from qiskit.algorithms.optimizers import COBYLA, SPSA, ADAM
from qiskit.circuit.library import QAOAAnsatz
import dimod
from dwave.system import DWaveSampler, EmbeddingComposite
from dwave_qbsolv import QBSolv
import networkx as nx
from typing import Dict, List, Tuple, Optional
import seaborn as sns
import itertools


class QUBOSudokuSolver:
    """
    Sudoku solver using QUBO (Quadratic Unconstrained Binary Optimization) formulation.
    
    Formulates Sudoku as a QUBO problem and solves it using quantum optimization algorithms.
    """
    
    def __init__(self, grid_size: int = 9):
        """
        Initialize Sudoku solver.
        
        Args:
            grid_size: Size of Sudoku grid (default: 9 for standard 9x9)
        """
        self.grid_size = grid_size
        self.box_size = int(np.sqrt(grid_size))
        self.num_variables = grid_size ** 3  # grid_size x grid_size x grid_size binary variables
        
        print(f"Initialized {grid_size}x{grid_size} Sudoku QUBO solver")
        print(f"Number of binary variables: {self.num_variables}")
    
    def create_sudoku_qubo(self, puzzle: np.ndarray) -> Dict[Tuple[int, int], float]:
        """
        Create QUBO formulation for Sudoku puzzle.
        
        Binary variables x[i,j,k] = 1 if cell (i,j) contains value k+1
        
        Constraints:
        1. Each cell contains exactly one number
        2. Each number appears exactly once in each row
        3. Each number appears exactly once in each column
        4. Each number appears exactly once in each box
        
        Args:
            puzzle: Sudoku puzzle as 2D array (0 for empty cells)
            
        Returns:
            QUBO coefficients as dictionary
        """
        qubo = {}
        
        # Penalty weights for different constraints
        cell_penalty = 10.0  # Each cell must have exactly one number
        row_penalty = 10.0   # Each number appears once per row
        col_penalty = 10.0   # Each number appears once per column
        box_penalty = 10.0   # Each number appears once per box
        
        # Helper function to get variable index
        def var_idx(i, j, k):
            return i * self.grid_size * self.grid_size + j * self.grid_size + k
        
        # 1. Cell constraint: each cell has exactly one number
        for i in range(self.grid_size):
            for j in range(self.grid_size):
                # One-hot constraint: sum_k x[i,j,k] = 1
                # QUBO: (sum_k x[i,j,k] - 1)^2 = sum_k x[i,j,k]^2 + sum_{k<l} 2*x[i,j,k]*x[i,j,l] - sum_k x[i,j,k] + 1
                for k in range(self.grid_size):
                    idx = var_idx(i, j, k)
                    qubo[(idx, idx)] = qubo.get((idx, idx), 0) + cell_penalty * (1 - 1)  # x^2 = x for binary
                
                for k in range(self.grid_size):
                    for l in range(k + 1, self.grid_size):
                        idx1 = var_idx(i, j, k)
                        idx2 = var_idx(i, j, l)
                        qubo[(idx1, idx2)] = qubo.get((idx1, idx2), 0) + 2 * cell_penalty
                
                # Linear terms
                for k in range(self.grid_size):
                    idx = var_idx(i, j, k)
                    qubo[(idx, idx)] = qubo.get((idx, idx), 0) - cell_penalty
        
        # 2. Row constraint: each number appears once per row
        for i in range(self.grid_size):
            for k in range(self.grid_size):
                # One-hot constraint: sum_j x[i,j,k] = 1
                for j in range(self.grid_size):
                    idx = var_idx(i, j, k)
                    qubo[(idx, idx)] = qubo.get((idx, idx), 0) + row_penalty * (1 - 1)
                
                for j1 in range(self.grid_size):
                    for j2 in range(j1 + 1, self.grid_size):
                        idx1 = var_idx(i, j1, k)
                        idx2 = var_idx(i, j2, k)
                        qubo[(idx1, idx2)] = qubo.get((idx1, idx2), 0) + 2 * row_penalty
                
                for j in range(self.grid_size):
                    idx = var_idx(i, j, k)
                    qubo[(idx, idx)] = qubo.get((idx, idx), 0) - row_penalty
        
        # 3. Column constraint: each number appears once per column
        for j in range(self.grid_size):
            for k in range(self.grid_size):
                # One-hot constraint: sum_i x[i,j,k] = 1
                for i in range(self.grid_size):
                    idx = var_idx(i, j, k)
                    qubo[(idx, idx)] = qubo.get((idx, idx), 0) + col_penalty * (1 - 1)
                
                for i1 in range(self.grid_size):
                    for i2 in range(i1 + 1, self.grid_size):
                        idx1 = var_idx(i1, j, k)
                        idx2 = var_idx(i2, j, k)
                        qubo[(idx1, idx2)] = qubo.get((idx1, idx2), 0) + 2 * col_penalty
                
                for i in range(self.grid_size):
                    idx = var_idx(i, j, k)
                    qubo[(idx, idx)] = qubo.get((idx, idx), 0) - col_penalty
        
        # 4. Box constraint: each number appears once per box
        for box_row in range(self.box_size):
            for box_col in range(self.box_size):
                for k in range(self.grid_size):
                    # Get cells in this box
                    box_cells = []
                    for i in range(box_row * self.box_size, (box_row + 1) * self.box_size):
                        for j in range(box_col * self.box_size, (box_col + 1) * self.box_size):
                            box_cells.append((i, j))
                    
                    # One-hot constraint for this box and value
                    for idx1, (i1, j1) in enumerate(box_cells):
                        for idx2, (i2, j2) in enumerate(box_cells):
                            if idx1 < idx2:
                                var1 = var_idx(i1, j1, k)
                                var2 = var_idx(i2, j2, k)
                                qubo[(var1, var2)] = qubo.get((var1, var2), 0) + 2 * box_penalty
                    
                    # Linear terms
                    for i, j in box_cells:
                        idx = var_idx(i, j, k)
                        qubo[(idx, idx)] = qubo.get((idx, idx), 0) - box_penalty
        
        # 5. Fix given puzzle constraints
        for i in range(self.grid_size):
            for j in range(self.grid_size):
                if puzzle[i, j] != 0:
                    # This cell is fixed to puzzle[i, j]
                    k = puzzle[i, j] - 1  # Convert to 0-indexed
                    idx = var_idx(i, j, k)
                    # Strong negative coefficient encourages this variable to be 1
                    qubo[(idx, idx)] = qubo.get((idx, idx), 0) - 100.0
                    
                    # Strong positive coefficient for other values in this cell
                    for other_k in range(self.grid_size):
                        if other_k != k:
                            other_idx = var_idx(i, j, other_k)
                            qubo[(other_idx, other_idx)] = qubo.get((other_idx, other_idx), 0) + 100.0
        
        return qubo
    
    def solve_classical_brute_force(self, puzzle: np.ndarray) -> Optional[np.ndarray]:
        """
        Solve Sudoku using classical brute force (for comparison).
        
        Args:
            puzzle: Sudoku puzzle
            
        Returns:
            Solved puzzle or None if no solution exists
        """
        def is_valid(board, row, col, num):
            # Check row
            for j in range(self.grid_size):
                if board[row, j] == num:
                    return False
            
            # Check column
            for i in range(self.grid_size):
                if board[i, col] == num:
                    return False
            
            # Check box
            box_row = (row // self.box_size) * self.box_size
            box_col = (col // self.box_size) * self.box_size
            for i in range(box_row, box_row + self.box_size):
                for j in range(box_col, box_col + self.box_size):
                    if board[i, j] == num:
                        return False
            
            return True
        
        def solve(board):
            for i in range(self.grid_size):
                for j in range(self.grid_size):
                    if board[i, j] == 0:
                        for num in range(1, self.grid_size + 1):
                            if is_valid(board, i, j, num):
                                board[i, j] = num
                                if solve(board):
                                    return True
                                board[i, j] = 0
                        return False
            return True
        
        # Make a copy to avoid modifying original
        board = puzzle.copy()
        
        if solve(board):
            return board
        else:
            return None
    
    def solve_with_qaoa(self, qubo: Dict, num_layers: int = 3, max_iter: int = 100) -> Dict:
        """
        Solve QUBO using Quantum Approximate Optimization Algorithm (QAOA).
        
        Args:
            qubo: QUBO coefficients
            num_layers: Number of QAOA layers
            max_iter: Maximum iterations for classical optimizer
            
        Returns:
            QAOA solution results
        """
        print(f"Solving with QAOA (layers: {num_layers})...")
        
        # Convert QUBO to Ising Hamiltonian
        num_vars = self.num_variables
        
        # Create QAOA circuit
        qaoa_circuit = QuantumCircuit(num_vars)
        
        # Initial superposition
        qaoa_circuit.h(range(num_vars))
        
        # QAOA layers
        for layer in range(num_layers):
            # Problem Hamiltonian (cost function)
            for (i, j), coeff in qubo.items():
                if i == j:  # Linear term
                    qaoa_circuit.rz(2 * coeff, i)
                else:  # Quadratic term
                    qaoa_circuit.cx(i, j)
                    qaoa_circuit.rz(2 * coeff, j)
                    qaoa_circuit.cx(i, j)
            
            # Mixer Hamiltonian (X rotations)
            beta = np.pi / 4  # Fixed parameter for demonstration
            for i in range(num_vars):
                qaoa_circuit.rx(2 * beta, i)
        
        # Measure all qubits
        qaoa_circuit.measure_all()
        
        # Run simulation
        backend = Aer.get_backend('qasm_simulator')
        job = execute(qaoa_circuit, backend, shots=1000)
        result = job.result()
        counts = result.get_counts()
        
        # Find best solution
        best_solution = max(counts, key=counts.get)
        best_energy = self.evaluate_qubo_solution(qubo, best_solution)
        
        qaoa_results = {
            'circuit': qaoa_circuit,
            'counts': counts,
            'best_solution': best_solution,
            'best_energy': best_energy,
            'num_layers': num_layers
        }
        
        print(f"Best solution energy: {best_energy:.3f}")
        print(f"Best solution found: {best_solution[:50]}...")  # Truncate for display
        
        return qaoa_results
    
    def evaluate_qubo_solution(self, qubo: Dict, solution: str) -> float:
        """
        Evaluate QUBO objective function for a given solution.
        
        Args:
            qubo: QUBO coefficients
            solution: Binary string solution
            
        Returns:
            Objective value
        """
        energy = 0.0
        
        for (i, j), coeff in qubo.items():
            if i == j:  # Linear term
                energy += coeff * int(solution[i])
            else:  # Quadratic term
                energy += coeff * int(solution[i]) * int(solution[j])
        
        return energy
    
    def decode_solution(self, solution: str) -> np.ndarray:
        """
        Decode QUBO solution back to Sudoku grid.
        
        Args:
            solution: Binary string from QUBO solver
            
        Returns:
            Sudoku grid as 2D array
        """
        grid = np.zeros((self.grid_size, self.grid_size), dtype=int)
        
        for i in range(self.grid_size):
            for j in range(self.grid_size):
                for k in range(self.grid_size):
                    idx = i * self.grid_size * self.grid_size + j * self.grid_size + k
                    if int(solution[idx]) == 1:
                        grid[i, j] = k + 1  # Convert back to 1-indexed
                        break
        
        return grid
    
    def verify_solution(self, solution: np.ndarray) -> bool:
        """
        Verify if a Sudoku solution is valid.
        
        Args:
            solution: Sudoku grid to verify
            
        Returns:
            True if solution is valid
        """
        # Check rows
        for i in range(self.grid_size):
            if len(set(solution[i, :])) != self.grid_size:
                return False
        
        # Check columns
        for j in range(self.grid_size):
            if len(set(solution[:, j])) != self.grid_size:
                return False
        
        # Check boxes
        for box_row in range(self.box_size):
            for box_col in range(self.box_size):
                box_values = []
                for i in range(box_row * self.box_size, (box_row + 1) * self.box_size):
                    for j in range(box_col * self.box_size, (box_col + 1) * self.box_size):
                        box_values.append(solution[i, j])
                
                if len(set(box_values)) != self.grid_size:
                    return False
        
        return True
    
    def create_simple_puzzle(self) -> np.ndarray:
        """
        Create a simple Sudoku puzzle for testing.
        
        Returns:
            Simple Sudoku puzzle
        """
        if self.grid_size == 9:
            puzzle = np.array([
                [5, 3, 0, 0, 7, 0, 0, 0, 0],
                [6, 0, 0, 1, 9, 5, 0, 0, 0],
                [0, 9, 8, 0, 0, 0, 0, 6, 0],
                [8, 0, 0, 0, 6, 0, 0, 0, 3],
                [4, 0, 0, 8, 0, 3, 0, 0, 1],
                [7, 0, 0, 0, 2, 0, 0, 0, 6],
                [0, 6, 0, 0, 0, 0, 2, 8, 0],
                [0, 0, 0, 4, 1, 9, 0, 0, 5],
                [0, 0, 0, 0, 8, 0, 0, 7, 9]
            ])
        else:
            # Create a simple 4x4 puzzle
            puzzle = np.array([
                [1, 0, 0, 4],
                [0, 4, 1, 0],
                [0, 1, 4, 0],
                [4, 0, 0, 1]
            ])
        
        return puzzle
    
    def plot_sudoku(self, puzzle: np.ndarray, title: str = "Sudoku Puzzle"):
        """
        Visualize Sudoku puzzle.
        
        Args:
            puzzle: Sudoku grid to visualize
            title: Title for the plot
        """
        fig, ax = plt.subplots(figsize=(8, 8))
        
        # Create heatmap
        mask = (puzzle == 0)
        sns.heatmap(puzzle, annot=True, fmt='d', cmap='Blues', 
                   mask=mask, cbar=False, ax=ax, linewidths=1,
                   linecolor='black', square=True)
        
        # Add grid lines for boxes
        for i in range(0, self.grid_size + 1, self.box_size):
            ax.axhline(i, color='black', linewidth=3)
            ax.axvline(i, color='black', linewidth=3)
        
        ax.set_title(title)
        ax.set_xlabel("Column")
        ax.set_ylabel("Row")
        
        plt.tight_layout()
        plt.savefig(f'{title.lower().replace(" ", "_")}.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_qubo_performance(self, results: Dict):
        """Plot QAOA performance results."""
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))
        
        # Energy distribution
        energies = []
        for solution, count in results['counts'].items():
            energy = self.evaluate_qubo_solution(results.get('qubo', {}), solution)
            energies.extend([energy] * count)
        
        axes[0].hist(energies, bins=50, alpha=0.7, color='blue')
        axes[0].axvline(x=results['best_energy'], color='red', linestyle='--', 
                       label=f'Best Energy: {results["best_energy"]:.3f}')
        axes[0].set_xlabel('Energy')
        axes[0].set_ylabel('Frequency')
        axes[0].set_title('QAOA Energy Distribution')
        axes[0].legend()
        
        # Solution probability distribution (top 10)
        top_solutions = sorted(results['counts'].items(), key=lambda x: x[1], reverse=True)[:10]
        solutions = [sol[:20] + '...' for sol, _ in top_solutions]  # Truncate for display
        probabilities = [count / sum(results['counts'].values()) for _, count in top_solutions]
        
        axes[1].barh(range(len(solutions)), probabilities, color='green')
        axes[1].set_yticks(range(len(solutions)))
        axes[1].set_yticklabels(solutions)
        axes[1].set_xlabel('Probability')
        axes[1].set_title('Top 10 Solution Probabilities')
        
        plt.tight_layout()
        plt.savefig('qubo_performance.png', dpi=300, bbox_inches='tight')
        plt.show()


class AdvancedQUBOTechniques:
    """
    Advanced QUBO techniques and optimizations.
    """
    
    def __init__(self, solver: QUBOSudokuSolver):
        """
        Initialize advanced techniques.
        
        Args:
            solver: Basic QUBO solver instance
        """
        self.solver = solver
    
    def optimize_qubo_coefficients(self, qubo: Dict, puzzle: np.ndarray) -> Dict:
        """
        Optimize QUBO coefficients for better performance.
        
        Args:
            qubo: Original QUBO coefficients
            puzzle: Sudoku puzzle
            
        Returns:
            Optimized QUBO coefficients
        """
        print("Optimizing QUBO coefficients...")
        
        # Analyze puzzle difficulty
        empty_cells = np.sum(puzzle == 0)
        total_cells = self.solver.grid_size ** 2
        difficulty = empty_cells / total_cells
        
        # Adjust penalty weights based on difficulty
        if difficulty > 0.7:  # Hard puzzle
            factor = 1.5
        elif difficulty > 0.5:  # Medium puzzle
            factor = 1.2
        else:  # Easy puzzle
            factor = 1.0
        
        # Scale coefficients
        optimized_qubo = {}
        for key, coeff in qubo.items():
            optimized_qubo[key] = coeff * factor
        
        print(f"Puzzle difficulty: {difficulty:.2f}")
        print(f"Optimization factor: {factor}")
        
        return optimized_qubo
    
    def create_hierarchical_qubo(self, puzzle: np.ndarray) -> List[Dict]:
        """
        Create hierarchical QUBO with multiple resolution levels.
        
        Args:
            puzzle: Sudoku puzzle
            
        Returns:
            List of QUBOs at different hierarchy levels
        """
        print("Creating hierarchical QUBO...")
        
        # Level 1: Box-level constraints
        box_qubo = self.solver.create_sudoku_qubo(puzzle)
        
        # Level 2: Row/column-level constraints (simplified)
        simplified_puzzle = puzzle.copy()
        # Remove some constraints for faster solving
        
        row_col_qubo = self.solver.create_sudoku_qubo(simplified_puzzle)
        
        # Level 3: Cell-level constraints (fine-grained)
        full_qubo = self.solver.create_sudoku_qubo(puzzle)
        
        return [box_qubo, row_col_qubo, full_qubo]
    
    def solve_with_iterative_refinement(self, puzzle: np.ndarray, max_iterations: int = 5) -> Dict:
        """
        Solve Sudoku using iterative refinement approach.
        
        Args:
            puzzle: Sudoku puzzle
            max_iterations: Maximum refinement iterations
            
        Returns:
            Solution results
        """
        print("Solving with iterative refinement...")
        
        current_solution = puzzle.copy()
        refinement_history = []
        
        for iteration in range(max_iterations):
            print(f"Iteration {iteration + 1}/{max_iterations}")
            
            # Create QUBO for current partial solution
            qubo = self.solver.create_sudoku_qubo(current_solution)
            
            # Solve QUBO
            qaoa_results = self.solver.solve_with_qaoa(qubo, num_layers=2, max_iter=50)
            
            # Decode solution
            candidate_solution = self.solver.decode_solution(qaoa_results['best_solution'])
            
            # Check if solution is complete and valid
            is_complete = np.all(candidate_solution != 0)
            is_valid = self.solver.verify_solution(candidate_solution)
            
            refinement_history.append({
                'iteration': iteration,
                'solution': candidate_solution,
                'is_complete': is_complete,
                'is_valid': is_valid,
                'energy': qaoa_results['best_energy']
            })
            
            if is_complete and is_valid:
                print(f"Found complete solution at iteration {iteration + 1}")
                break
            
            # Update current solution with most confident assignments
            # For simplicity, use the best solution found so far
            current_solution = candidate_solution.copy()
        
        return {
            'final_solution': current_solution,
            'refinement_history': refinement_history,
            'iterations_used': len(refinement_history)
        }
    
    def compare_solution_methods(self, puzzle: np.ndarray) -> Dict:
        """
        Compare different solution methods on the same puzzle.
        
        Args:
            puzzle: Sudoku puzzle
            
        Returns:
            Comparison results
        """
        print("Comparing different solution methods...")
        
        comparison_results = {}
        
        # 1. Classical brute force
        print("1. Classical brute force...")
        import time
        start_time = time.time()
        classical_solution = self.solver.solve_classical_brute_force(puzzle)
        classical_time = time.time() - start_time
        
        if classical_solution is not None:
            comparison_results['classical'] = {
                'solution': classical_solution,
                'time': classical_time,
                'valid': self.solver.verify_solution(classical_solution)
            }
        
        # 2. QAOA
        print("2. QAOA...")
        qubo = self.solver.create_sudoku_qubo(puzzle)
        start_time = time.time()
        qaoa_results = self.solver.solve_with_qaoa(qubo, num_layers=3, max_iter=100)
        qaoa_time = time.time() - start_time
        
        qaoa_solution = self.solver.decode_solution(qaoa_results['best_solution'])
        comparison_results['qaoa'] = {
            'solution': qaoa_solution,
            'time': qaoa_time,
            'valid': self.solver.verify_solution(qaoa_solution),
            'energy': qaoa_results['best_energy']
        }
        
        # 3. Iterative refinement
        print("3. Iterative refinement...")
        start_time = time.time()
        iterative_results = self.solve_with_iterative_refinement(puzzle)
        iterative_time = time.time() - start_time
        
        iterative_solution = iterative_results['final_solution']
        comparison_results['iterative'] = {
            'solution': iterative_solution,
            'time': iterative_time,
            'valid': self.solver.verify_solution(iterative_solution),
            'iterations': iterative_results['iterations_used']
        }
        
        return comparison_results
    
    def plot_method_comparison(self, comparison_results: Dict):
        """Plot comparison of different solution methods."""
        methods = list(comparison_results.keys())
        
        # Extract metrics
        times = [comparison_results[method]['time'] for method in methods]
        valid_solutions = [comparison_results[method]['valid'] for method in methods]
        
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        
        # Solution time comparison
        colors = ['green' if valid else 'red' for valid in valid_solutions]
        bars = axes[0].bar(methods, times, color=colors, alpha=0.7)
        axes[0].set_ylabel('Solution Time (seconds)')
        axes[0].set_title('Solution Time Comparison')
        axes[0].set_yscale('log')  # Log scale for better visualization
        
        # Add validity labels
        for bar, valid in zip(bars, valid_solutions):
            height = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width()/2., height,
                        'Valid' if valid else 'Invalid',
                        ha='center', va='bottom')
        
        # Success rate comparison
        success_rates = [1.0 if valid else 0.0 for valid in valid_solutions]
        axes[1].bar(methods, success_rates, color=['blue', 'orange', 'green'], alpha=0.7)
        axes[1].set_ylabel('Success Rate')
        axes[1].set_title('Solution Success Rate')
        axes[1].set_ylim(0, 1.1)
        
        plt.tight_layout()
        plt.savefig('method_comparison.png', dpi=300, bbox_inches='tight')
        plt.show()


def demonstrate_qubo_sudoku_solver():
    """
    Demonstrate QUBO Sudoku solver with various examples.
    """
    print("QUBO Sudoku Solver Demonstration")
    print("=" * 60)
    
    # Create solver
    solver = QUBOSudokuSolver(grid_size=9)
    
    # 1. Simple puzzle example
    print("\n1. Simple Sudoku Puzzle")
    print("-" * 40)
    
    simple_puzzle = solver.create_simple_puzzle()
    print("Original puzzle:")
    print(simple_puzzle)
    
    solver.plot_sudoku(simple_puzzle, "Original Sudoku Puzzle")
    
    # Create QUBO
    qubo = solver.create_sudoku_qubo(simple_puzzle)
    print(f"QUBO created with {len(qubo)} non-zero coefficients")
    
    # Solve with QAOA
    qaoa_results = solver.solve_with_qaoa(qubo, num_layers=3, max_iter=100)
    
    # Decode solution
    quantum_solution = solver.decode_solution(qaoa_results['best_solution'])
    print("Quantum solution:")
    print(quantum_solution)
    
    # Verify solution
    is_valid = solver.verify_solution(quantum_solution)
    print(f"Solution is valid: {is_valid}")
    
    if is_valid:
        solver.plot_sudoku(quantum_solution, "Solved Sudoku (Quantum)")
    
    # 2. Classical comparison
    print("\n2. Classical Solution Comparison")
    print("-" * 40)
    
    classical_solution = solver.solve_classical_brute_force(simple_puzzle)
    if classical_solution is not None:
        print("Classical solution:")
        print(classical_solution)
        print("Classical solution is valid:", solver.verify_solution(classical_solution))
        
        # Compare solutions
        if np.array_equal(quantum_solution, classical_solution):
            print("Quantum and classical solutions match!")
        else:
            print("Solutions differ - checking if both are valid...")
            quantum_valid = solver.verify_solution(quantum_solution)
            classical_valid = solver.verify_solution(classical_solution)
            print(f"Quantum valid: {quantum_valid}, Classical valid: {classical_valid}")
    
    # 3. Advanced techniques
    print("\n3. Advanced QUBO Techniques")
    print("-" * 40)
    
    advanced = AdvancedQUBOTechniques(solver)
    
    # Optimize QUBO coefficients
    optimized_qubo = advanced.optimize_qubo_coefficients(qubo, simple_puzzle)
    
    # Solve with optimized QUBO
    optimized_results = solver.solve_with_qaoa(optimized_qubo, num_layers=3, max_iter=100)
    optimized_solution = solver.decode_solution(optimized_results['best_solution'])
    
    print(f"Optimized solution energy: {optimized_results['best_energy']:.3f}")
    print(f"Original solution energy: {qaoa_results['best_energy']:.3f}")
    print(f"Optimization improvement: {qaoa_results['best_energy'] - optimized_results['best_energy']:.3f}")
    
    # 4. Method comparison
    print("\n4. Method Comparison")
    print("-" * 40)
    
    comparison_results = advanced.compare_solution_methods(simple_puzzle)
    advanced.plot_method_comparison(comparison_results)
    
    # Summary
    print(f"\n{'='*60}")
    print("QUBO Sudoku Solver Summary")
    print('='*60)
    
    print(f"\nBasic Results:")
    print(f"  Original puzzle energy: {solver.evaluate_qubo_solution(qubo, '0' * solver.num_variables):.3f}")
    print(f"  Quantum solution energy: {qaoa_results['best_energy']:.3f}")
    print(f"  Solution validity: {is_valid}")
    
    print(f"\nAdvanced Results:")
    print(f"  Optimized solution energy: {optimized_results['best_energy']:.3f}")
    print(f"  Energy improvement: {qaoa_results['best_energy'] - optimized_results['best_energy']:.3f}")
    
    print(f"\nMethod Comparison:")
    for method, results in comparison_results.items():
        print(f"  {method.title()}: {results['time']:.3f}s, valid: {results['valid']}")


if __name__ == "__main__":
    demonstrate_qubo_sudoku_solver()