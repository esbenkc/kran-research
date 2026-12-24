seed-level: 95% T [-0.25919530281507047, -0.09407518282574466], H [0.05466423853461279, 0.2074523675025644]

prompt-level: 95% T [-0.1799561491914512, -0.1727977084713008], H [0.1245645288863478, 0.1367158681874587]

| claim | seed | variant | control | result | artifact |
|---|---|---|---|---|---|
| midterm | 1 | pythia | Bal induction | T -0.496417, N -0.378316, K -0.118101, H -0.260215, early H 0.349613, standalone median -0.485665, accuracy 0.904891, tail 0.471847, closure 0.0 | data/pythia/1.npz |
| midterm | 2 | pythia | Bal induction | T -0.412905, N -0.414558, K 0.001653, H -0.416211, early H 0.202331, standalone median -0.353571, accuracy 0.912364, tail 0.116719, closure 0.0 | data/pythia/2.npz |
| headline | 101 | main | none | T -0.179259, N -0.029974, K -0.149285, H 0.119312, early H 0.123883, standalone median -0.022415, accuracy 0.943696, tail 0.101288, closure 0.0 | data/main/101.npz |
| headline | 102 | main | none | T -0.142166, N -0.017128, K -0.125038, H 0.107910, early H 0.113160, standalone median -0.023482, accuracy 0.946739, tail 0.104794, closure 0.0 | data/main/102.npz |
| headline | 103 | main | none | T -0.208481, N -0.021264, K -0.187217, H 0.165953, early H 0.170082, standalone median -0.029964, accuracy 0.943696, tail 0.096842, closure 0.0 | data/main/103.npz |
| size | 101 | small | descriptive | T -0.193673, N -0.041594, K -0.152079, H 0.110485, early H 0.149964, standalone median -0.073777, accuracy 0.929783, tail 0.145859, closure 0.0 | data/small/101.npz |
| size | 102 | small | descriptive | T -0.154198, N -0.001928, K -0.152270, H 0.150343, early H 0.115310, standalone median -0.048387, accuracy 0.927174, tail 0.140705, closure 0.0 | data/small/102.npz |
| size | 103 | small | descriptive | T -0.226956, N -0.037299, K -0.189657, H 0.152358, early H 0.184468, standalone median -0.047591, accuracy 0.925217, tail 0.138507, closure 0.0 | data/small/103.npz |
| rebuild | - | main | none | T −.176635 H .131058 | skeptics/skeptic/rebuild.txt |
| null | - | main | shuffle sequences | 0/199 | skeptics/skeptic/rebuild.txt |
