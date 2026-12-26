# Numerical checks added in the revision

1a. Example of Proposition 4 (r=100, rho=0.7, k=100, F1 vs reference 0.5): F1 vs generating graph ranges over [0.20, 0.80]; bound 1-rho = 0.30 gives [0.20, 0.80]: PASS
1b. Proposition 4 bound on 20000 random (reference, generating graph, estimate) triples: violations 0, largest (difference - bound) 9.71e-17: PASS

2a. Forward model: delays on all 6 edges lie in [0.010, 49.759], within (0, M]: PASS
2. Reversed model with random and calendar-time-varying offsets (50000 incidents, K=6, M=50): largest |t - t'| = 1.16e-10; smallest reversed delay s'_c - s'_e = 25.000 (>= 0 required); largest reversed delay 100.0 <= M L = 100: PASS
3. Alarm sets: every incident has the same set of types in both models: PASS (185621 alarms, 12 distinct sets)
