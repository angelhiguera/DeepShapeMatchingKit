# Can candidate restrictions improve frozen EchoMatch?

Every condition uses the same frozen EchoMatch descriptors for the final nearest neighbor and the same mapped source vertices for scoring.

| Candidate rule | Budget | Normalized geodesic error | GT retained | Mean size | Target fraction | Empty queries |
| --- | --- | --- | --- | --- | --- | --- |
| EchoMatch | all | 0.02451 | 100.00% | 2480.3 | 100.00% | 0 |
| E2 overlap | threshold | 0.09137 | 76.39% | 1021.0 | 42.90% | 0 |
| E3 overlap | threshold | 0.11144 | 77.19% | 986.6 | 41.07% | 0 |
| E2 descriptors | 1 | 0.23181 | 7.80% | 25.2 | 1.02% | 0 |
| E3 descriptors | 1 | 0.16654 | 11.51% | 25.2 | 1.02% | 0 |
| E2 descriptors | 5 | 0.15418 | 30.70% | 124.5 | 5.02% | 0 |
| E3 descriptors | 5 | 0.10342 | 37.25% | 124.5 | 5.02% | 0 |
| E2 descriptors | 10 | 0.10856 | 48.87% | 248.4 | 10.02% | 0 |
| E3 descriptors | 10 | 0.07713 | 54.77% | 248.4 | 10.02% | 0 |
| E2 descriptors | 25 | 0.06332 | 74.17% | 620.5 | 25.02% | 0 |
| E3 descriptors | 25 | 0.04375 | 79.84% | 620.5 | 25.02% | 0 |
| E2 descriptors | 50 | 0.03802 | 90.57% | 1240.4 | 50.01% | 0 |
| E3 descriptors | 50 | 0.02602 | 93.03% | 1240.4 | 50.01% | 0 |
| E2 descriptors | 100 | 0.02451 | 100.00% | 2480.3 | 100.00% | 0 |
| E3 descriptors | 100 | 0.02451 | 100.00% | 2480.3 | 100.00% | 0 |

Unrestricted EchoMatch had the lowest aggregate error. E3's query-specific candidates gave lower error than E2's at every restrictive budget. Even at 50%, E3 excluded about 7% of true targets and slightly increased error relative to unrestricted matching. Global E3 overlap retained more truths than global E2 overlap but had higher error. All global sets were nonempty.

![Candidate restriction curves](candidate-curves.png)

[Per-pair results](per-pair.csv) · [Directional results](per-direction.csv) · [Protocol and checkpoint provenance](protocol.md)
