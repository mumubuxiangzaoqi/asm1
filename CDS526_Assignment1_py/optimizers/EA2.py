import numpy as np
import benchmark
from utils.boundData import boundData

# Your second EA
def EA2(funcName, n, lb, ub, totalEvals):
    if totalEvals is None:
        raise ValueError("input_example :  not enough input")

    # Don't delete the following lines
    averagey = []  # vector to save average objective value in the population
    besty = []     # vector to save best objective value of the population
    evals = []     # vector to save the current evaluation number when saving objective

    # TODO: Here to set parameters of your algorithm
    mu = 100  # population size (you can change it)

    # Some local variables (No need to change)
    k = 1             # current generation number
    numEvals = 0      # current evaluation number
    fitnessParent = np.zeros(mu, dtype=float)     # for saving the fitness of current population
    fitnessOffspring = np.zeros(mu, dtype=float)  # for saving the fitness of offspring

    lb = np.asarray(lb, dtype=float)
    ub = np.asarray(ub, dtype=float)

    # Generate the initial population
    # TODO: You can change the initialisation
    population = lb + (ub - lb) * np.random.rand(mu, n)  # randomly generate individuals
    population = boundData(population, lb, ub)  # check the bounds

    # Evaluate the initial population
    for i in range(mu):
        fitnessParent[i] = evaluateFitness(funcName, population[i, :])
        numEvals += 1  # remember to increment the evaluation number

    # Save some intermediate results (DONT'T REMOVE)
    averagey.append(float(np.mean(fitnessParent)))  # save average objective value
    besty.append(float(np.min(fitnessParent)))      # save best objective value of the population
    evals.append(int(numEvals))                     # save the current evaluation number

    # Loop till the total evaluation number is reached
    while numEvals < totalEvals:

        # Reproduce offspring
        # TODO: do you have parent selection ?

        # TODO: do you have crossover ?

        # TODO: do you have mutation ?

        offspring = None  # <-- replace with your offspring matrix

        if offspring is None:
            raise NotImplementedError("TODO: generate offspring (parent selection/crossover/mutation).")

        offspring = np.asarray(offspring, dtype=float)

        # Bound the offspring (DONT'T REMOVE)
        # "offspring" saves the newly generated individuals
        offspring = boundData(offspring, lb, ub)

        # TODO: Evaluate offspring, you can use the function evaluateFitness
        # below is an example
        m = offspring.shape[0]
        if fitnessOffspring.shape[0] != m:
            fitnessOffspring = np.zeros(m, dtype=float)

        for i in range(m):
            if numEvals >= totalEvals:
                break
            fitnessOffspring[i] = evaluateFitness(funcName, offspring[i, :])
            numEvals += 1  # always update evaluation number

        # TODO: survival selection
        # TODO: update the population, and corresponding saved fitness values
        # population = ???;
        # fitnessParent = ???;
        raise NotImplementedError("TODO: survival selection; update population and fitnessParent.")

        # Save some intermediate results (DONT'T REMOVE)
        averagey.append(float(np.mean(fitnessParent)))
        besty.append(float(np.min(fitnessParent)))
        evals.append(int(numEvals))

        # Update generation number
        k += 1

    # Save the best individual in the final population (DONT'T REMOVE)
    index = int(np.argmin(fitnessParent))
    appry = float(fitnessParent[index])
    apprx = population[index, :].copy()
    return apprx, appry, averagey, besty, evals


def evaluateFitness(funcName, x):
    objective = getattr(benchmark, funcName)
    # Note that we are minimising the function
    return float(objective(x))
