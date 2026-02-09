# Test file
# Used for testing your optimiser

import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu

from benchmark.Configurations import get_benchmarks
from optimizers import EA1
from optimizers import EA2


def main():
    # global configuration, DON'T CHANGE THIS PART
    os.makedirs("result", exist_ok=True)

    benchmarks = get_benchmarks()  # load benchmark

    numFunc = 2
    numRuns = 30         # Repeat each algorithm for 30 times
    totalEvals = 20000   # budget

    hValues = np.zeros(2)

    for funcIdx in [1, 3]:
        functionInfo = benchmarks[funcIdx - 1]
        objFunc = functionInfo["funcName"]

        # START TESTING THE FIRST ALGORITHM
        # below are log for saving intermediate results
        print(f"[Algorithm 1: Optimisation of function {objFunc}]")

        # optimum1: for saving results of the first algorithm
        optimum1 = np.zeros(numRuns, dtype=float)
        allAverageY1 = []
        allBestY1 = []

        for r in range(1, numRuns + 1):
            # Call EA1
            apprx1, appry1, averagey1, besty1, evals1 = EA1(
                objFunc,
                functionInfo["dimension"],
                functionInfo["bounds"][0],
                functionInfo["bounds"][1],
                totalEvals,
            )

            allAverageY1.append(np.asarray(averagey1, dtype=float))
            allBestY1.append(np.asarray(besty1, dtype=float))
            optimum1[r - 1] = float(appry1)

            # save results as NPZ
            np.savez(
                f"result/EA1-{objFunc}_RUN{r}.npz",
                apprx1=np.asarray(apprx1, dtype=float),
                appry1=float(appry1),
                averagey1=np.asarray(averagey1, dtype=float),
                besty1=np.asarray(besty1, dtype=float),
                evals1=np.asarray(evals1, dtype=float),
            )

            print(f"RUN {r}: Approximate optimal value={appry1:.3f}")

        print(
            "FINAL: Approximate optimal objective value averaged over %d runs is %.3f with STD %.3f\n"
            % (numRuns, float(np.mean(optimum1)), float(np.std(optimum1, ddof=0)))
        )

        # END TESTING THE FIRST ALGORITHM

        # START TESTING THE SECOND ALGORITHM
        # below are log for saving intermediate results
        print(f"[Algorithm 2: Optimisation of function {objFunc}]")

        optimum2 = np.zeros(numRuns, dtype=float)
        allAverageY2 = []
        allBestY2 = []

        for r in range(1, numRuns + 1):
            # Call EA2
            apprx2, appry2, averagey2, besty2, evals2 = EA2(
                objFunc,
                functionInfo["dimension"],
                functionInfo["bounds"][0],
                functionInfo["bounds"][1],
                totalEvals,
            )

            allAverageY2.append(np.asarray(averagey2, dtype=float))
            allBestY2.append(np.asarray(besty2, dtype=float))
            optimum2[r - 1] = float(appry2)

            # save results as NPZ
            np.savez(
                f"result/EA2-{objFunc}_RUN{r}.npz",
                apprx2=np.asarray(apprx2, dtype=float),
                appry2=float(appry2),
                averagey2=np.asarray(averagey2, dtype=float),
                besty2=np.asarray(besty2, dtype=float),
                evals2=np.asarray(evals2, dtype=float),
            )

            # print results
            print(f"RUN {r}: Approximate optimal value={appry2:.3f}")

        print(
            "FINAL: Averaged approximate optimal value=%.3f (%.3f)\n"
            % (float(np.mean(optimum2)), float(np.std(optimum2, ddof=0)))
        )

        # plot results
        meanAverageY1 = np.mean(np.vstack(allAverageY1), axis=0)
        meanBestY1 = np.mean(np.vstack(allBestY1), axis=0)
        meanAverageY2 = np.mean(np.vstack(allAverageY2), axis=0)
        meanBestY2 = np.mean(np.vstack(allBestY2), axis=0)

        plt.figure()
        plt.plot(evals1, meanAverageY1, linewidth=3)
        plt.plot(evals1, meanBestY1, linewidth=3)
        plt.plot(evals2, meanAverageY2, linewidth=3)
        plt.plot(evals2, meanBestY2, linewidth=3)
        plt.legend(
            ["EA1: average", "EA1: best", "EA2: average", "EA2: best"],
            loc="upper right",
        )
        plt.xlabel("Evaluation number")
        plt.ylabel("Objective value")
        plt.title(f"Convergence Curve on {objFunc}")
        plt.rcParams.update({"font.size": 16})
        plt.tight_layout()
        plt.savefig(f"result/convergenceCurve-{objFunc}.png", dpi=150)
        plt.show()
        plt.close()

        # statistical test
        u_stat, p = mannwhitneyu(optimum1, optimum2, alternative="two-sided")
        h = 1 if p < 0.05 else 0

        if h == 1:
            if np.mean(optimum1) < np.mean(optimum2):
                print("EA1 performed significantly better than EA2\n")
            else:
                print("EA1 performed significantly worse than EA2\n")
        else:
            print("Not significantly different\n")

        # Matlab: save(sprintf('result/f%d.mat',funcIdx));
        # Save the key variables (Python NPZ)
        np.savez(
            f"result/f{funcIdx}.npz",
            funcIdx=funcIdx,
            objFunc=objFunc,
            optimum1=optimum1,
            optimum2=optimum2,
            p=float(p),
            h=int(h),
        )


if __name__ == "__main__":
    main()
