Backend: Backend(numpy, <class 'numpy.float64'>); 400 SR steps, 1000 samples/step; energy = mean of last 20% of steps.

| case | N | params | exact E/N | VMC E/N | rel. error | ms/step |
|---|---|---|---|---|---|---|
| tfim_chain20_critical | 20 | 860 | -1.27455 | -1.27450 ± 0.00002 | 3.6e-05 | 69 |
| tfim_square4_critical | 16 | 35 | -3.25377 | -3.25376 ± 0.00001 | 3.8e-06 | 22 |
| tfim_cubic_3x3x2 | 18 | 39 | -5.15018 | -5.15018 ± 0.00000 | 8.0e-09 | 27 |
| tfim_square4_longitudinal | 16 | 35 | -2.94719 | -2.94719 ± 0.00000 | 1.9e-07 | 21 |
| tfim_triangular4_AFM | 16 | 69 | -1.39722 | -1.39718 ± 0.00002 | 2.9e-05 | 65 |
| heisenberg_chain16 | 16 | 35 | -1.78557 | -1.78554 ± 0.00001 | 1.7e-05 | 44 |
| xxz_chain16_Delta0.5 | 16 | 35 | -1.51069 | -1.51070 ± 0.00000 | 2.9e-06 | 43 |
| heisenberg_square4 | 16 | 35 | -2.80712 | -2.80361 ± 0.00028 | 1.3e-03 | 58 |
| j1j2_square4_J2=0.5_real | 16 | 69 | -2.11448 | -2.08528 ± 0.00076 | 1.4e-02 | 153 |
| j1j2_square4_J2=0.5_complex | 16 | 69 | -2.11448 | -2.07443 ± 0.00111 | 1.9e-02 | 781 |
