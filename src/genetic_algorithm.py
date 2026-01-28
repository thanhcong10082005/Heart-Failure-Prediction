"""
Genetic Algorithm for Feature Selection
========================================

This module implements Genetic Algorithm using DEAP framework for
feature selection in Heart Failure prediction.

Key components:
- Individual (Chromosome): Binary representation of feature subset
- Population: Collection of individuals
- Fitness Function: F1-Score using Random Forest
- Selection: Tournament Selection
- Crossover: Uniform Crossover
- Mutation: Bit-flip Mutation
- Elitism: Keep best individuals

Author: Nguyen Thanh Cong
Date: January 28, 2026
"""

import os
import sys
import random
import numpy as np
import pandas as pd
from deap import base, creator, tools, algorithms
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
from sklearn.metrics import f1_score, accuracy_score, roc_auc_score
import joblib
from tqdm import tqdm

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import GA_CONFIG, RANDOM_STATE, N_FEATURES, RESULTS_DIR


class GeneticFeatureSelector:
    """
    Genetic Algorithm for Feature Selection using DEAP
    """
    
    def __init__(self, X, y, config=None, feature_names=None):
        """
        Initialize GA Feature Selector
        
        Parameters:
        -----------
        X : np.ndarray
            Features (samples x features)
        y : np.ndarray
            Target variable
        config : dict, optional
            GA configuration
        feature_names : list, optional
            Names of features
        """
        self.X = X
        self.y = y
        self.config = config or GA_CONFIG
        self.feature_names = feature_names or [f"F{i}" for i in range(X.shape[1])]
        self.n_features = X.shape[1]
        
        # GA statistics
        self.best_individual = None
        self.best_fitness = None
        self.history = {
            'generation': [],
            'best_fitness': [],
            'avg_fitness': [],
            'std_fitness': [],
            'best_features': []
        }
        
        # Initialize DEAP
        self._setup_deap()
        
    def _setup_deap(self):
        """
        Setup DEAP framework for GA
        """
        # Create fitness and individual classes
        # Note: We need to check if they already exist to avoid conflicts
        if not hasattr(creator, "FitnessMax"):
            creator.create("FitnessMax", base.Fitness, weights=(1.0,))
        if not hasattr(creator, "Individual"):
            creator.create("Individual", list, fitness=creator.FitnessMax)
        
        # Initialize toolbox
        self.toolbox = base.Toolbox()
        
        # Register functions
        # Gene: 0 or 1 (feature not selected or selected)
        self.toolbox.register("attr_bool", random.randint, 0, 1)
        
        # Individual: List of genes
        self.toolbox.register(
            "individual",
            tools.initRepeat,
            creator.Individual,
            self.toolbox.attr_bool,
            n=self.n_features
        )
        
        # Population: List of individuals
        self.toolbox.register(
            "population",
            tools.initRepeat,
            list,
            self.toolbox.individual
        )
        
        # Register genetic operators
        self.toolbox.register("evaluate", self._evaluate_fitness)
        self.toolbox.register(
            "mate",
            tools.cxUniform,
            indpb=0.5  # Independent probability for each gene
        )
        self.toolbox.register(
            "mutate",
            tools.mutFlipBit,
            indpb=self.config['mutation_prob']
        )
        self.toolbox.register(
            "select",
            tools.selTournament,
            tournsize=self.config['tournament_size']
        )
        
    def _evaluate_fitness(self, individual):
        """
        Evaluate fitness of an individual
        
        Parameters:
        -----------
        individual : list
            Binary chromosome representing feature subset
            
        Returns:
        --------
        tuple : Fitness value (must be tuple for DEAP)
        """
        # Get selected features
        selected_indices = [i for i, gene in enumerate(individual) if gene == 1]
        
        # Check constraints
        min_features = self.config.get('min_features', 1)
        max_features = self.config.get('max_features', self.n_features)
        
        if len(selected_indices) < min_features or len(selected_indices) > max_features:
            # Penalty for violating constraints
            return (0.0,)
        
        if len(selected_indices) == 0:
            return (0.0,)
        
        # Select subset of features
        X_subset = self.X[:, selected_indices]
        
        # Choose model for fitness evaluation
        fitness_model = self.config.get('fitness_model', 'random_forest')
        
        if fitness_model == 'random_forest':
            model = RandomForestClassifier(
                n_estimators=50,  # Faster for GA
                max_depth=10,
                random_state=RANDOM_STATE,
                n_jobs=-1
            )
        else:
            # Can add other models here
            model = RandomForestClassifier(
                n_estimators=50,
                random_state=RANDOM_STATE,
                n_jobs=-1
            )
        
        # Calculate fitness using cross-validation
        try:
            fitness_metric = self.config.get('fitness_metric', 'f1')
            cv_folds = self.config.get('cv_folds', 5)
            
            scores = cross_val_score(
                model, X_subset, self.y,
                cv=cv_folds,
                scoring=fitness_metric,
                n_jobs=-1
            )
            
            fitness = scores.mean()
            
            # Optional: Add penalty for too many features to encourage parsimony
            # penalty = 0.001 * len(selected_indices)
            # fitness -= penalty
            
        except Exception as e:
            print(f"Error evaluating fitness: {e}")
            fitness = 0.0
        
        return (fitness,)
    
    def _record_statistics(self, population, generation):
        """
        Record statistics for current generation
        
        Parameters:
        -----------
        population : list
            Current population
        generation : int
            Current generation number
        """
        fitnesses = [ind.fitness.values[0] for ind in population]
        
        best_ind = tools.selBest(population, 1)[0]
        best_fit = best_ind.fitness.values[0]
        
        self.history['generation'].append(generation)
        self.history['best_fitness'].append(best_fit)
        self.history['avg_fitness'].append(np.mean(fitnesses))
        self.history['std_fitness'].append(np.std(fitnesses))
        self.history['best_features'].append(sum(best_ind))
        
        # Update best overall
        if self.best_fitness is None or best_fit > self.best_fitness:
            self.best_fitness = best_fit
            self.best_individual = best_ind[:]
    
    def evolve(self):
        """
        Run the genetic algorithm
        
        Returns:
        --------
        dict : Results containing best individual and statistics
        """
        print("\n" + "="*60)
        print("GENETIC ALGORITHM - FEATURE SELECTION")
        print("="*60)
        print(f"Population size: {self.config['population_size']}")
        print(f"Generations: {self.config['n_generations']}")
        print(f"Crossover prob: {self.config['crossover_prob']}")
        print(f"Mutation prob: {self.config['mutation_prob']}")
        print(f"Fitness metric: {self.config['fitness_metric']}")
        print("="*60 + "\n")
        
        # Set random seed for reproducibility
        random.seed(self.config.get('random_state', RANDOM_STATE))
        np.random.seed(self.config.get('random_state', RANDOM_STATE))
        
        # Create initial population
        population = self.toolbox.population(n=self.config['population_size'])
        
        # Evaluate initial population
        print("Evaluating initial population...")
        fitnesses = list(map(self.toolbox.evaluate, population))
        for ind, fit in zip(population, fitnesses):
            ind.fitness.values = fit
        
        # Record initial statistics
        self._record_statistics(population, 0)
        
        # Evolution loop
        n_generations = self.config['n_generations']
        cxpb = self.config['crossover_prob']
        mutpb = self.config['mutation_prob']
        elitism_ratio = self.config.get('elitism_ratio', 0.1)
        n_elites = max(1, int(elitism_ratio * self.config['population_size']))
        
        # Early stopping
        early_stopping_gens = self.config.get('early_stopping_generations', 10)
        no_improvement_count = 0
        previous_best = 0
        
        verbose = self.config.get('verbose', True)
        
        progress_bar = tqdm(range(1, n_generations + 1), desc="Evolving")
        
        for gen in progress_bar:
            # Select elites (best individuals to keep)
            elites = tools.selBest(population, n_elites)
            
            # Select the next generation individuals
            offspring = self.toolbox.select(population, len(population) - n_elites)
            
            # Clone the selected individuals
            offspring = list(map(self.toolbox.clone, offspring))
            
            # Apply crossover
            for child1, child2 in zip(offspring[::2], offspring[1::2]):
                if random.random() < cxpb:
                    self.toolbox.mate(child1, child2)
                    del child1.fitness.values
                    del child2.fitness.values
            
            # Apply mutation
            for mutant in offspring:
                if random.random() < mutpb:
                    self.toolbox.mutate(mutant)
                    del mutant.fitness.values
            
            # Evaluate individuals with invalid fitness
            invalid_ind = [ind for ind in offspring if not ind.fitness.valid]
            fitnesses = map(self.toolbox.evaluate, invalid_ind)
            for ind, fit in zip(invalid_ind, fitnesses):
                ind.fitness.values = fit
            
            # Replace population with offspring and elites
            population[:] = offspring + elites
            
            # Record statistics
            self._record_statistics(population, gen)
            
            # Update progress bar
            current_best = self.history['best_fitness'][-1]
            avg_fitness = self.history['avg_fitness'][-1]
            n_features_selected = self.history['best_features'][-1]
            
            progress_bar.set_postfix({
                'Best': f'{current_best:.4f}',
                'Avg': f'{avg_fitness:.4f}',
                'Features': n_features_selected
            })
            
            # Verbose output
            if verbose and gen % 5 == 0:
                print(f"\nGen {gen}: Best={current_best:.4f}, "
                      f"Avg={avg_fitness:.4f}, "
                      f"Features={n_features_selected}")
            
            # Early stopping check
            if current_best <= previous_best:
                no_improvement_count += 1
            else:
                no_improvement_count = 0
            
            if no_improvement_count >= early_stopping_gens:
                print(f"\n⚠ Early stopping at generation {gen} "
                      f"(no improvement for {early_stopping_gens} generations)")
                break
            
            previous_best = current_best
        
        progress_bar.close()
        
        # Get best individual
        best_ind = tools.selBest(population, 1)[0]
        selected_indices = [i for i, gene in enumerate(best_ind) if gene == 1]
        selected_features = [self.feature_names[i] for i in selected_indices]
        
        print("\n" + "="*60)
        print("GENETIC ALGORITHM COMPLETED")
        print("="*60)
        print(f"Best Fitness: {best_ind.fitness.values[0]:.4f}")
        print(f"Number of features selected: {len(selected_indices)}/{self.n_features}")
        print(f"Selected features: {selected_features}")
        print("="*60)
        
        results = {
            'best_individual': best_ind,
            'best_fitness': best_ind.fitness.values[0],
            'selected_indices': selected_indices,
            'selected_features': selected_features,
            'n_features_selected': len(selected_indices),
            'history': self.history,
            'final_population': population
        }
        
        return results
    
    def get_selected_features(self, individual=None):
        """
        Get selected features from an individual
        
        Parameters:
        -----------
        individual : list, optional
            Chromosome. If None, uses best individual
            
        Returns:
        --------
        dict : Dictionary with selected feature information
        """
        if individual is None:
            individual = self.best_individual
        
        if individual is None:
            raise ValueError("No individual provided and no best individual found")
        
        selected_indices = [i for i, gene in enumerate(individual) if gene == 1]
        selected_features = [self.feature_names[i] for i in selected_indices]
        
        return {
            'indices': selected_indices,
            'names': selected_features,
            'count': len(selected_indices),
            'chromosome': individual
        }
    
    def save_results(self, results, filepath=None):
        """
        Save GA results
        
        Parameters:
        -----------
        results : dict
            Results from evolve()
        filepath : str, optional
            Path to save results
        """
        if filepath is None:
            filepath = os.path.join(RESULTS_DIR, 'ga_results.pkl')
        
        # Create directory if needed
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        # Save
        joblib.dump(results, filepath)
        print(f"\n✓ GA results saved to {filepath}")
    
    @staticmethod
    def load_results(filepath=None):
        """
        Load GA results
        
        Parameters:
        -----------
        filepath : str, optional
            Path to saved results
            
        Returns:
        --------
        dict : Loaded results
        """
        if filepath is None:
            filepath = os.path.join(RESULTS_DIR, 'ga_results.pkl')
        
        results = joblib.load(filepath)
        print(f"\n✓ GA results loaded from {filepath}")
        return results


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def run_ga_feature_selection(X, y, feature_names=None, config=None, save=True):
    """
    Convenience function to run GA feature selection
    
    Parameters:
    -----------
    X : np.ndarray
        Features
    y : np.ndarray
        Target
    feature_names : list, optional
        Feature names
    config : dict, optional
        GA configuration
    save : bool, default=True
        Whether to save results
        
    Returns:
    --------
    dict : GA results
    """
    # Initialize GA
    ga_selector = GeneticFeatureSelector(X, y, config, feature_names)
    
    # Run evolution
    results = ga_selector.evolve()
    
    # Save results
    if save:
        ga_selector.save_results(results)
    
    return results


# ============================================================================
# MAIN EXECUTION (for testing)
# ============================================================================
if __name__ == "__main__":
    print("="*60)
    print("TESTING GENETIC ALGORITHM MODULE")
    print("="*60)
    
    # Load preprocessed data
    from data_preprocessing import load_processed_data
    
    data = load_processed_data()
    X_train = data['X_train']
    y_train = data['y_train']
    feature_names = data['feature_names']
    
    # Test with smaller population for quick testing
    test_config = GA_CONFIG.copy()
    test_config['population_size'] = 20
    test_config['n_generations'] = 10
    
    # Run GA
    results = run_ga_feature_selection(
        X_train, y_train,
        feature_names=feature_names,
        config=test_config,
        save=True
    )
    
    print("\n" + "="*60)
    print("GA TEST COMPLETED SUCCESSFULLY")
    print("="*60)
