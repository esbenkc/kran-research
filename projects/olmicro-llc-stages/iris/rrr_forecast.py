"""Pre-data forecast for the frozen RRR gate (PREREG 2(3)): M=N=3000, H=4700, r=500, nbeta=82.06, 300 steps.
Two necessary conditions for the null (singular) block, which holds lambda0/lambda = 69% of the truth:
 (i) mixing: the walk leaves the special point only if eps*gamma*T >~ 1 (spring relaxation time 1/(eps*gamma));
 (ii) weak enough spring: z = q*M'N'H'/lambda0 >~ 1, q = nbeta*k4/gamma^2, k4 = kappa/2 (llc-bias-law 2(3)).
Regular part (31%): each of r(M+N-r) directions reads 1/2 * 1/(1+g), g = gamma/(nbeta*h), h ~ kappa = H*."""
M = N = 3000; H = 4700; r = 500; nb = 512 / __import__("math").log(512); T = 300
lam, lam0, reg = 4_420_000, 3_045_000, 1_375_000
Mp, Np, Hp = M - r, N - r, H - r
for Hs in (1, 10, 100, 1000, 10000):
    rows = []
    for g in (100, 1000, 10000):
        for c in (0.003, 0.01, 0.03):
            eps = c / (nb * Hs + g); mix = eps * g * T
            q = nb * (Hs / 2) / g**2; z = q * Mp * Np * Hp / lam0
            regpart = reg / (1 + g / (nb * Hs))
            ok = mix >= 1 and z >= 1
            rows.append(f"g{g:>5} c{c:<5} epsgT={mix:7.3f} z={z:9.3g} reg={regpart/lam:5.2f}{' <-both' if ok else ''}")
    print(f"H*={Hs}:"); print("\n".join("   " + x for x in rows))
