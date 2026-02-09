"""
REFERENCE: [Yao1999Evolutionary]
Yao, Xin, Yong Liu, and Guangming Lin. "Evolutionary programming made faster." IEEE Transactions on Evolutionary computation 3.2 (1999): 82-102.
"""
import numpy as np
import benchmark  # 需要 benchmark/__init__.py 暴露 sphere/rosenbrock/schwefel222 等
from utils.boundData import boundData
from utils.cauchy import cauchy


def FEP(funcName, n, lb, ub, totalEvals):

    if totalEvals is None:
        raise ValueError("input_example :  not enough input")

    # Pass the variables (same as Matlab)
    tau = 1.0 / np.sqrt(2.0 * np.sqrt(n))
    taup = 1.0 / np.sqrt(2.0 * n)

    # same as in [Yao1999Evolutionary]
    q = 10
    initialEta = 3
    mu = 100

    averagey = []         # vector to save average objective value in the population
    besty = []            # vector to save best objective value in the population
    evals = []            # vector to save the current evaluation number when saving y

    lb = np.asarray(lb, dtype=float)
    ub = np.asarray(ub, dtype=float)

    # Generate the initial population
    population = lb + (ub - lb) * np.random.rand(mu, n)
    population = boundData(population, lb, ub)

    # standard deviations for mutations
    eta = initialEta * np.ones((mu, n), dtype=float)

    # Evaluate the population
    k = 1                 # generation number
    numEvals = 0          # evaluation number
    fitnessParent = np.zeros(mu, dtype=float)
    fitnessOffspring = np.zeros(mu, dtype=float)

    for i in range(mu):
        fitnessParent[i] = _evaluateFitness(funcName, population[i, :])
        numEvals += 1

    averagey.append(float(np.mean(fitnessParent)))
    besty.append(float(np.min(fitnessParent)))  # minimising
    evals.append(int(numEvals))

    while numEvals < totalEvals:
        # Reproduction
        offspring = population + eta * cauchy(mu, n)  # offspring
        offspring = boundData(offspring, lb, ub)

        # update eta
        etaOffspring = eta * np.exp(
            taup * np.random.randn(mu, n) + tau * np.random.randn(mu, n)
        )

        # Evaluate offspring
        for i in range(mu):
            fitnessOffspring[i] = _evaluateFitness(funcName, offspring[i, :])
            numEvals += 1
            if numEvals >= totalEvals:
                break

        # Pairwise comparison (round robin tournament selection)
        fitnessVector = np.concatenate([fitnessParent, fitnessOffspring], axis=0)
        individualList = np.vstack([population, offspring])
        etaList = np.vstack([eta, etaOffspring])

        # parents, offspring
        numWins = np.zeros(2 * mu, dtype=int)

        for i in range(2 * mu):
            selected = np.random.randint(0, n, size=q)
            numWins[i] = int(np.sum(fitnessVector[i] <= fitnessVector[selected]))

        indices = np.argsort(-numWins, kind="mergesort")

        # Update
        winners = indices[:mu]
        population = individualList[winners, :]
        fitnessParent = fitnessVector[winners]
        eta = etaList[winners, :]

        averagey.append(float(np.mean(fitnessParent)))
        besty.append(float(np.min(fitnessParent)))
        evals.append(int(numEvals))
        k += 1

    apprx = population[0, :].copy()
    appry = float(fitnessParent[0])
    return apprx, appry, averagey, besty, evals


def _evaluateFitness(funcName, x):
    # Matlab: eval(sprintf('objective=@%s;',funcName)); % Do not delete this line
    objective = getattr(benchmark, funcName)
    return float(objective(x))
