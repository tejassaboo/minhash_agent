# Mined examples

## Q2: highest-J gated candidate the policy rejected (its answer fails the verifier)

```
{
  "J": 0.5280898876404494,
  "Jhat": 0.5546875,
  "action": "agent",
  "cand_id": "H-1b89e5",
  "cand_source": "history",
  "dataset": "tickets",
  "factor": "default",
  "key_match": true,
  "params_id": "c63d9f26",
  "reason": "below-threshold",
  "tid": "T-e08d15",
  "variant": "default",
  "verdict": false
}
```

## Q4: a revisions [reuse] diff, verbatim

default / POL-1000: read_file policy/v02.md (reason None, 2186 -> 414 chars)

```
[reuse] earlier tool result #1 (read_file policy/v01.md) with the changes below; every other line is identical. This result is read_file policy/v02.md.
Only these lines differ (numbered as in this file): "N<TAB>text" replaces line N of #1.
3	Revision: v02. Effective: 2023-04-04. Owner: Chief Compliance Officer.
25	- **R2.** Requests under this policy are approved or declined within 2 working days of submission.
```

## Q4: a logs fallback

default / INC-1000: read_file logs/search-06.log (reason below_floor, 7342 -> 7342 chars)

```
1	2026-01-27T18:27:05Z search-06 INFO  starting search 7.13.5 (build 6aa5bff) on search-06
2	2026-01-27T18:27:06Z search-06 INFO  config: max_connections=512
3	2026-01-27T18:27:06Z search-06 INFO  config: pool_size=16
4	2026-01-27T18:27:06Z search-06 INFO  config: request_timeout_ms=8000
5	2026-01-27T18:27:06Z search-06 INFO  config: cache_ttl_s=300
6	2026-01-27T18:27:06Z search-06 INFO  config: log_level=DEBUG
7	2026-01-27T18:27:06Z search-06 INFO  config: queue_depth=100
8	2026-01-27T18:27:06Z search-06 INFO  config: gc_interval_s=30
9	2026-01-27T18:27:07Z search-06 INFO  listening on 0.0.0.0:8080; workers=16
10	2026-01-27T18:27:05Z search-06 INFO  health check ok (latency 6ms)
11	2026-01-27T18:27:08Z search-06 INFO  POST /v1/refunds 200 in 134ms rid=ca961c
12	2026-01-27T18:27:16Z search-06 INFO  GET /v1/profile 200 in 66ms rid=7cc6b4
13	2026-01-27T18:27:22Z search-06 INFO  metrics: rps=186 p99=77ms heap=669MB goroutines=890
14	2026-01-27T18:27:24Z search-06 INFO  POST /v1/refunds 200 in 180ms rid=5de658
15	2026-01-27T18:27:32Z search-06 INFO  GET /v1/items/71141 200 in 121ms rid=984f6b
16	2026-01-27T18:27:35Z search-06 INFO  health check ok (latency 11ms)
17	2026-01-27T18:27:40Z search-06 INFO  GET /v1/items/27544 200 in 339ms rid=dd8417
18	2026-01-27T18:27:46Z search-06 WARN  connection pool at 34% capacity
19	2026-01-27T18:27:48Z search-06 INFO  GET /v1/items/49910 200 in 21ms rid=c1fc3b
20	2026-01-27T18:27:56Z search-06 INFO  GET /v1/items/17178 200 in 147ms rid=4bcca3
21	2026-01-27T18:28:04Z search-06 INFO  GET /v1/items/26407 200 in 399ms rid=86423e
22	2026-01-27T18:28:05Z search-06 INFO  health check ok (latency 5ms)
23	2026-01-27T18:28:12Z search-06 INFO  POST /v1/refunds 200 in 64ms rid=eb2a75
24	2026-01-27T18:28:20Z search-06 INFO  GET /v1/search 200 in 218ms rid=8d98f5
25	2026-01-27T18:28:28Z search-06 INFO  GET /v1/orders/29664 200 in 315ms rid=d77131
26	2026-01-27T18:28:35Z search-06 INFO  health check ok (latency 3ms)
27	2026-01-27T18:28:36Z search-06 INFO  PUT /v1/cart 200 in 350ms rid=3cefea
28	2026-01-27T18:28:44Z search-06 INFO  POST /v1/refunds 200 in 299ms rid=fcde89
29	2026-01-27T18:28:52Z search-06 INFO  PUT /v1/cart 200 in 127ms rid=1d22e0
30	2026-01-27T18:29:00Z search-06 INFO  PUT /v1/cart 200 in 169ms rid=b3a4d5
31	2026-01-27T18:29:05Z search-06 INFO  health check ok (latency 5ms)
32	2026-01-27T18:29:08Z search-06 INFO  GET /v1/profile 200 in 247ms rid=c80bab
33	2026-01-27T18:29:16Z search-06 INFO  POST /v1/payments 200 in 224ms rid=9ae024
34	2026-01-27T18:29:22Z search-06 INFO  metrics: rps=93 p99=43ms heap=897MB goroutines=867
35	2026-01-27T18:29:23Z search-06 WARN  retrying upstream call (attempt 3/3)
36	2026-01-27T18:29:24Z search-06 INFO  POST /v1/orders 200 in 205ms rid=a2f07e
37	2026-01-27T18:29:32Z search-06 INFO  POST /v1/refunds 200 in 366ms rid=2f1607
38	2026-01-27T18:29:35Z search-06 INFO  health check ok (latency 11ms)
39	2026-01-27T18:29:40Z search-06 INFO  PUT /v1/cart 200 in 123ms rid=2da020
40	2026-01-27T18:29:48Z search-06 INFO  GET /v1/orders/3699 200 in 293ms rid=bce526
41	2026-01-27T18:29:56Z search-06 INFO  PUT /v1/cart 200 in 32ms rid=5d6912
42	2026-01-27T18:30:04Z search-06 INFO  POST /v1/orders 200 in 262ms rid=53323e
43	2026-01-27T18:30:05Z search-06 INFO  health check ok (latency 3ms)
44	2026-01-27T18:30:12Z search-06 INFO  PUT /v1/cart 200 in 371ms rid=fde9bf
45	2026-01-27T18:30:20Z search-06 INFO  POST /v1/orders 200 in 227ms rid=d6b922
46	2026-01-27T18:30:28Z search-06 INFO  GET /v1/search 200 in 272ms rid=a84bf8
47	2026-01-27T18:30:35Z search-06 INFO  health check ok (latency 8ms)
48	2026-01-27T18:30:36Z search-06 INFO  GET /v1/orders/39069 200 in 338ms rid=3908a2
49	2026-01-27T18:30:44Z search-06 INFO  DELETE /v1/cart/67832 200 in 39ms rid=b1d426
50	2026-01-27T18:30:52Z search-06 INFO  DELETE /v1/cart/26259 200 in 148ms rid=653456
51	2026-01-27T18:31:00Z search-06 INFO  GET /v1/profile 200 in 368ms rid=d65152
52	2026-01-27T18:31:00Z search-06 WARN  connection pool at 
```

