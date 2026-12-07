| skeptic direct read at 200d | 1 | d=64 | none | own attack g(N=12800) = 0.933, 0.916 (2 attack seeds) | skeptics/skeptic/out/k64s1_seed7_N12800.json |
| skeptic direct read at 200d | 2 | d=64 | none | own attack g(N=12800) = 0.922, 0.941 (2 attack seeds) | skeptics/skeptic/out/k64s2_seed7_N12800.json |
| skeptic direct read at 200d | 3 | d=64 | none | own attack g(N=12800) = 0.930, 0.911 (2 attack seeds) | skeptics/skeptic/out/k64s3_seed7_N12800.json |
| skeptic direct read at 200d | 1 | d=128 | none | own attack g(N=25600) = 0.916, 0.912 (2 attack seeds) | skeptics/skeptic/out/k128s1_seed7_N25600.json |
| skeptic direct read at 200d | 2 | d=128 | none | own attack g(N=25600) = 0.909, 0.910 (2 attack seeds) | skeptics/skeptic/out/k128s2_seed7_N25600.json |
| skeptic direct read at 200d | 3 | d=128 | none | own attack g(N=25600) = 0.901, 0.912 (2 attack seeds) | skeptics/skeptic/out/k128s3_seed7_N25600.json |
| skeptic direct read at 200d | 1 | d=256 | none | own attack g(N=51200) = 0.907, 0.912 (2 attack seeds) | skeptics/skeptic/out/k256s1_seed7_N51200.json |
| skeptic direct read at 200d | 2 | d=256 | none | own attack g(N=51200) = 0.903, 0.903 (2 attack seeds) | skeptics/skeptic/out/k256s2_seed7_N51200.json |
| skeptic direct read at 200d | 3 | d=256 | none | own attack g(N=51200) = 0.906, 0.909 (2 attack seeds) | skeptics/skeptic/out/k256s3_seed7_N51200.json |
| skeptic direct read at 200d | 1 | d=512 | none | own attack g(N=102400) = 0.914 (1 attack seeds) | skeptics/skeptic/out/k512s1_seed7_N102400.json |
| skeptic direct read at 200d | 2 | d=512 | none | own attack g(N=102400) = 0.911 (1 attack seeds) | skeptics/skeptic/out/k512s2_seed7_N102400.json |
| skeptic direct read at 200d | 3 | d=512 | none | own attack g(N=102400) = 0.906 (1 attack seeds) | skeptics/skeptic/out/k512s3_seed7_N102400.json |
| skeptic null: unigram-shuffled text | 1 | d=64 | shuffled tokens | g(N=12800) = 0.211 | skeptics/skeptic/out/k64s1_shuf_N12800.json |
| skeptic null: unigram-shuffled text | 1 | d=128 | shuffled tokens | g(N=25600) = 0.203 | skeptics/skeptic/out/k128s1_shuf_N25600.json |
| skeptic null: unigram-shuffled text | 1 | d=512 | shuffled tokens | g(N=102400) = 0.190 | skeptics/skeptic/out/k512s1_shuf_N102400.json |
| skeptic null: fresh random key | - | d=64 | random key, no attack | g = 0.053 | skeptics/skeptic/out/k64s1_random.json |
| skeptic null: fresh random key | - | d=128 | random key, no attack | g = 0.004 | skeptics/skeptic/out/k128s1_random.json |
| skeptic null: fresh random key | - | d=512 | random key, no attack | g = -0.005 | skeptics/skeptic/out/k512s1_random.json |
| skeptic rebuild of g and N* | 1-3 | d=64-512 | none | 12/12 cells, max abs diff vs build 2.4e-7; slope 0.771 | skeptics/skeptic/vera_rebuild.out |
| skeptic step check | 1 | d=128 | 2x steps | own attack N* 205d (S 500) -> 142d (S 1000) | skeptics/skeptic/out/batch_d128_S.log |
