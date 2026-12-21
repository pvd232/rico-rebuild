# Checking the control-program clusters

Run `cd lean && lake build exactKMeans` from the repository root before refitting the control bank. Lake reads the version in `lean-toolchain`.

RICO initializes each start with seeded k-means++ on the host. Lloyd iterations run on CUDA. The GPU computes distance proposals in binary64, accumulates the nonnegative binary32 program weights as integers, and rounds each cluster mean once to binary32.

The Lean executable reads the candidate weights, labels and centers for each final partition. It checks centroid rounding and nearest-center assignments, breaking distance ties by center index. It returns the exact sum of squared distances in units of 2⁻²⁹⁸. The first start with minimum verified inertia wins. This check covers each returned partition. Intermediate assignments, the NMF factors and global optimality remain outside its scope.
