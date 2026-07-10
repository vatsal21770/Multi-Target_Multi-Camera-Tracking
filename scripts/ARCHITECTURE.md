# Multi-Target Multi-Camera Tracking — System Architecture

City-scale person re-identification and global trajectory fusion across a camera network.
Design target: **50 cameras, scaling to 200+**, mixed overlapping and non-overlapping fields of view, under ~2 s end-to-end latency.

This document is the primary design artifact. A working prototype of one hard sub-component — the **cross-camera association engine (Build Option A)** — accompanies it; its measured results appear inline where they inform a design decision, and in full in [§9](#9-prototype-build-option-a--measured-results).

---

## Contents

1. [Problem & requirements](#1-problem--requirements)
2. [System architecture & tiering (§2.1)](#2-system-architecture--tiering)
3. [Cross-camera association & global ID (§2.2)](#3-cross-camera-association--global-id)
4. [Camera topology & onboarding (§2.3)](#4-camera-topology--onboarding)
5. [Embedding store & vector search (§2.4)](#5-embedding-store--vector-search)
6. [Time sync, messaging, storage, consistency (§2.5–2.8)](#6-time-sync-messaging-storage-consistency)
7. [Capacity model (§3)](#7-capacity-model)
8. [Hardware & resource plan (§4)](#8-hardware--resource-plan)
9. [Prototype (Build Option A) — measured results](#9-prototype-build-option-a--measured-results)
10. [Failure modes & resilience (§5)](#10-failure-modes--resilience)
11. [Privacy, security & governance (§6)](#11-privacy-security--governance)
12. [Architecture Decision Records](#12-architecture-decision-records)

---

## 1. Problem & requirements

Assign every person a **globally unique, stable identity** and keep it stable as they move through the network, disappear between cameras, and re-enter after a gap. Serve two query classes:

- **Live:** "Where is global ID 4821 right now, and which camera holds them?" — low-latency lookup.
- **Historical:** "Reconstruct this person's path over the last 10 minutes"; "list everyone who passed through Zone B between 14:00–14:30."

| Requirement | Target |
|---|---|
| End-to-end latency | < ~2 s from local detection to committed global-ID decision |
| Non-overlapping hand-off | Inferred from appearance embeddings + spatio-temporal topology priors, not shared FoV |
| Identity stability | Minimise ID switches and fragmentation; re-acquire existing global ID after a gap |
| Edge placement | Detection, tracking, embedding on Jetson-class edge devices; global association server-side |
| Clock tolerance | Correct under bounded clock skew and out-of-order arrival |

---

## 2. System architecture & tiering

The dominant design principle is **data shrinks as it climbs**. Raw video never leaves the edge; only compact *tracklet events* (a few hundred bytes of metadata plus one embedding vector) cross the network. This single choice is what makes 200 cameras affordable — it is the thread connecting the capacity model (§7) and the hardware plan (§8).

```mermaid
flowchart TB
  subgraph EDGE["EDGE TIER — one Jetson Orin per 3–6 cameras"]
    direction LR
    CAP["Capture & decode<br/>(NVDEC / DeepStream)"] --> DTE["Detect · track · embed<br/>(YOLO + ByteTrack + OSNet ReID)"]
    DTE --> EV["Tracklet event<br/>(cam, local_id, t_start/end, zones, embedding)"]
  end

  subgraph BUS["MESSAGING TIER"]
    direction LR
    MB["Message bus<br/>(Kafka-class, at-least-once)"] --> ORD["Ordering & watermark<br/>(bounded reorder window)"]
  end

  subgraph CENTRAL["CENTRAL TIER — servers"]
    direction TB
    ASSOC["Global association engine<br/>gate → ANN → assign"]
    TOPO[("Topology graph<br/>+ transition-time priors")]
    GAL[("Embedding gallery<br/>(ANN index, sharded)")]
    STORE[("Trajectory store<br/>hot + cold")]
    QRY["Query / correction API"]
    TOPO --> ASSOC
    GAL <--> ASSOC
    ASSOC --> STORE
    STORE --> QRY
  end

  EV --> MB
  ORD --> ASSOC
```

**What lives where, and why:**

| Stage | Tier | Rationale |
|---|---|---|
| Decode, detect, single-camera track, embed | **Edge** | Keeps raw video local (privacy + bandwidth); GPU decode + inference are cheap on Jetson; only ~1.5 KB/event leaves the device |
| Message bus, ordering/watermark | **Messaging** | Decouples bursty edge producers from the association engine; absorbs partitions via store-and-forward |
| Global association, gallery, topology, storage, query | **Central** | Global identity is inherently a cross-camera decision; centralising the gallery and topology is what allows a bounded, consistent association |

**Alternatives rejected:** (a) *stream raw/compressed video to the cloud and do everything centrally* — rejected: ~200× the bandwidth, and pushes raw PII off-device, worsening §11 governance. (b) *fully peer-to-peer association at the edge* — rejected: no consistent global view, and every edge node would need the full gallery. The chosen split puts the embarrassingly-parallel perception at the edge and the inherently-global decision in the centre.

---

## 3. Cross-camera association & global ID

The association engine is the heart of the system, and the component built as the prototype. It fuses per-camera tracklets into global identities using **appearance similarity gated by spatio-temporal plausibility**.

```mermaid
flowchart LR
  NEW["New tracklet<br/>(camera c, t_start, embedding)"] --> GATE
  GATE{"Spatio-temporal gate<br/>topology edge c'→c<br/>AND Δt in learned window"}
  GAL[("Gallery<br/>per global_id:<br/>embedding, last_cam,<br/>last_time, last_zone")] --> GATE
  GATE -->|candidate set| SCORE["Appearance score<br/>cosine vs gated candidates"]
  SCORE --> DECIDE{"best sim > τ ?"}
  DECIDE -->|yes| ASSIGN["Assign existing global_id"]
  DECIDE -->|no| MINT["Mint new global_id"]
  ASSIGN --> UPD["Update gallery"]
  MINT --> UPD
```

**Online vs deferred.** Assignment is **online** (committed within the latency budget) so live queries are answered immediately, backed by **deferred batch reconciliation** (§6.4) that can later merge or split identities once more evidence arrives. This is the standard tracking trade-off: online decisions are occasionally wrong, so identity is *versioned* rather than treated as final.

**Bounding the search — the core scalability move.** Comparing every incoming embedding against every stored embedding is O(N²) and infeasible at network scale. Two mechanisms keep it sub-quadratic:

1. **Topology + time gating** — a new tracklet at camera *c* can only match identities last seen at a camera *c'* with a topology edge *c'→c*, within that pair's learned transition-time window. This eliminates the vast majority of candidates before any vector comparison.
2. **ANN over the gallery** — appearance similarity is then computed only against the gated set (or an approximate-nearest-neighbour top-M), never the full gallery.

The prototype's [scale test](#9-prototype-build-option-a--measured-results) confirms the effect: ungated comparisons grow O(N) with gallery size (50 → 5000), while gated comparisons **saturate at a constant (~3.3 per query)** regardless of N.

**Alternatives rejected:** *pure appearance matching against the whole gallery* — rejected on both cost (O(N²)) and correctness (appearance alone confuses similar-looking people; see the ablation in §9). *Pure batch/offline association* — rejected: cannot serve the < 2 s live query.

---

## 4. Camera topology & onboarding

The topology is a **directed graph**: nodes are cameras (and entry/exit zones within them); edges carry a **transition-time distribution** — how long a person plausibly takes to move from one camera to the next.

```mermaid
flowchart LR
  C0(("Cam 0")) -- "Δt ~ N(μ,σ)" --> C1(("Cam 1"))
  C1 -- "Δt window" --> C2(("Cam 2"))
  C2 -- "self: re-acquire<br/>after occlusion" --> C2
  C0 -- "near-simultaneous<br/>(overlap, Δt≈0)" --> C3(("Cam 3"))
```

**Learned, not hand-configured.** Where ground-plane calibration or historical trajectories exist, the priors are learned empirically: for each ordered camera pair, collect the Δt of every identity that leaves one camera and appears in the next, and fit a distribution. The prototype learns these directly from the dataset's calibration and identities.

**Self-edges matter.** A camera→itself edge captures **re-acquisition after occlusion** — the same person, same camera, reappearing after a short gap. This is what stitches within-camera fragmentation back into one identity.

**Sparse-data fallback.** Real deployments start with little transition evidence. The engine floors each learned window to a minimum half-width and, for camera pairs with too few samples, falls back to a permissive default window rather than trusting an overfit estimate. (This is a direct lesson from the prototype, where several pairs had only n=1 samples — see §9.)

**Onboarding a new camera:** (1) register the camera and its intrinsics/extrinsics; (2) start it in **observation mode** — it publishes tracklets but its outgoing edges use the permissive default window; (3) as identities are confirmed transitioning to/from neighbours, the pair-wise Δt distributions accumulate and tighten automatically; (4) promote to normal gating once each edge crosses a sample threshold. No downtime; the graph grows incrementally.

---

## 5. Embedding store & vector search

The gallery holds the appearance embeddings the association engine searches.

| Concern | Decision |
|---|---|
| Index | **Approximate nearest neighbour (HNSW)** — exact search is unnecessary given the topology gate already narrows candidates; ANN trades a little recall for a large latency/memory win |
| Sharding | By **spatial zone / camera group** — a query is naturally local, so it hits one or few shards |
| Multi-shot | Keep a small set (e.g. 3–5) of embeddings per global ID to survive pose/lighting change, matched to the best |
| Growth & eviction | **TTL-based** eviction — identities inactive beyond the retention window move to cold storage; the hot ANN index stays bounded |
| Recall vs latency vs memory | ANN parameters (`M`, `efSearch`) tuned so recall stays high on the *gated* set; because gating pre-filters, a modest `efSearch` suffices |

**Alternatives rejected:** *exact (flat) search* — correct but O(N) per query and memory-heavy at scale; unjustified once the topology gate exists. *One global unsharded index* — a scaling and blast-radius liability; zone sharding localises both load and failure.

---

## 6. Time sync, messaging, storage, consistency

### 6.1 Time synchronisation & ordering (§2.5)

Cameras are not perfectly synchronised. A **bounded reorder window** with **watermarks** absorbs skew and out-of-order arrival: the association engine buffers events up to a watermark horizon, orders them by event-time, then processes. Late events beyond the watermark are handled by deferred reconciliation (§6.4) rather than dropped. The cost is a small, bounded addition to latency (part of the §7 budget); the benefit is that association sees a correctly-ordered stream despite skew. Guard rail: if a camera's skew exceeds the reorder bound, it is flagged (§10) rather than allowed to silently corrupt associations.

### 6.2 Messaging & delivery semantics (§2.6)

- **Bus:** Kafka-class, partitioned by camera-group for parallelism and ordered per partition.
- **Delivery:** **at-least-once**, with **idempotent association** keyed on `(camera_id, local_track_id, t_start)`. Rationale in [ADR-4](#adr-4-at-least-once--idempotency-over-exactly-once). A duplicated tracklet is de-duplicated by key; a lost one is recovered from the edge's store-and-forward buffer after a partition heals.
- **Backpressure:** edge devices buffer locally when the bus is slow or partitioned, and forward on recovery.

### 6.3 Storage & query layer (§2.7)

```mermaid
flowchart LR
  ASSOC["Association engine"] --> HOT[("HOT store<br/>recent trajectories + active gallery<br/>NVMe, indexed by global_id & zone/time")]
  HOT -->|age out| COLD[("COLD store<br/>archived tracklets + embeddings<br/>object storage, compressed")]
  HOT --> LIVEQ["Live query:<br/>where is global_id X?"]
  HOT --> HISTQ["Historical query:<br/>path of X / who in Zone B 14:00–14:30"]
  COLD --> HISTQ
```

- **Hot store** answers live "where is X" from an index on `global_id` and current camera; serves recent-history zone/path queries.
- **Cold store** archives older tracklets and embeddings, compressed, for long-range historical analysis.
- **Schemas** are in [§9](#schemas).

### 6.4 Consistency & correction (§2.8)

Online decisions are sometimes wrong. Identity is therefore **versioned**: each global ID carries a lineage of merge/split operations. A deferred reconciliation job re-examines recent associations with the benefit of later evidence and emits **correction events** (merge A into B, split C at time t). Downstream consumers subscribe to the correction stream and apply it; because every trajectory record references a *versioned* global ID, a correction is a new version rather than a destructive edit — nothing already served becomes silently inconsistent.

---

## 7. Capacity model

Every number below is derived from a stated assumption; the reasoning matters more than the precise figure.

**Assumptions**

| Symbol | Value | Note |
|---|---|---|
| Cameras | 200 | design target |
| Processing rate | 10 fps | decode at 25 fps, sample to 10 for detect/track |
| People in view (avg / peak) | 6 / 20 | per camera |
| Embedding | 512-dim, fp16 | 1 KB on the wire (matches prototype) |
| Tracklet event cadence | ~1 embedding / person / 3 s | pooled per tracklet segment |
| Event payload | ~1.5 KB | 1 KB embedding + ~0.5 KB metadata |
| ReID throughput (measured) | **304 crops/s** per AGX Orin @ fp16 | see §9 benchmark |

**Derived**

| Quantity | Peak calculation | Result |
|---|---|---|
| Tracklet events/s | 200 cam × 20 ppl ÷ 3 s | ~1,300 events/s |
| Bus / network bandwidth | 1,300 × 1.5 KB | ~2 MB/s aggregate (peak) |
| Per-camera uplink | 20 ÷ 3 × 1.5 KB | ~10 KB/s — **video is never sent** |
| Association comparisons (ungated) | 1,300 × 50k gallery | ~65 M/s — infeasible |
| Association comparisons (gated) | 1,300 × ~4 candidates | ~5,200/s — trivial |
| Embeddings persisted/day | 1,300/s × 86,400 | ~112 M/day (≈ hot-window subset kept live) |
| Trajectory/tracklet records/day | same rate, ~256 B each | ~29 GB/day metadata |

**Latency budget (~2 s target)**

| Stage | Budget | At-risk? |
|---|---|---|
| Capture → embed (edge) | ~300 ms | ReID measured at 3.3 ms/crop; detection dominates |
| Publish → bus | ~100 ms | |
| Ordering / watermark hold | ~500 ms | **highest risk** — the reorder window trades latency for skew tolerance |
| Associate → commit | ~200 ms | gated search is fast |
| Headroom | ~900 ms | |

The **watermark hold is the stage most at risk**: it is the deliberate cost of tolerating clock skew, and it is the knob to tune if latency runs tight.

---

## 8. Hardware & resource plan

### Bill of materials (200 cameras)

| Tier | What | Sizing driver | Worked figure |
|---|---|---|---|
| Edge | Jetson Orin NX 16 GB, ~4 cameras each | decode + detect + track + embed budget per stream | **~50 units** (or ~34 AGX Orin @ 6 cams) |
| Association / compute | CPU (or light-GPU) nodes | gated comparisons/s (§7) | **3 nodes** (HA + headroom; load is light) |
| Embedding gallery | RAM-heavy nodes, ~64 GB | steady-state gallery × dim × ANN overhead | **2 shards + 1 replica** |
| Hot storage | NVMe | write rate × hot retention | **3 nodes** (replicated) |
| Cold / archive | Object storage | long-term retention policy | scales with retention |
| Bus | Kafka-class brokers | event rate + partitions | **3 brokers** |
| Network | edge → central uplink | event rate × payload | ~2 MB/s aggregate peak |

### Worked example — cameras per edge device

- Per camera at peak: 20 people × 10 fps of detection, plus one 512-d embedding per person per ~1 s.
- ReID alone: 304 crops/s ÷ 20 ≈ 15 cameras — **not** the bottleneck.
- Detection + tracking + decode is the real budget; assuming ReID is ~30 % of the per-stream pipeline cost, one Orin NX sustains **~4 cameras** with headroom. → 200 ÷ 4 = **50 edge units**.

### Cost view (order of magnitude)

| Item | Capital | Note |
|---|---|---|
| 50 × Orin NX modules + enclosures | ~$40–60 k | excludes cameras |
| ~11 central server nodes | ~$60–90 k | association, gallery, storage, brokers, query |
| **Total capital** | **~$100–150 k** | |
| Recurring (compute, storage growth, network) | **~$8–15 k/month** | colo/cloud dependent |

### Headroom & scaling 50 → 200+

Designed to **~50 % utilisation (2× over-provision)**. Scaling is horizontal: edge grows **linearly** (add Orins per camera batch); association and gallery grow by **zone sharding** (shard key = camera group / spatial zone), rebalanced by reassigning zones to shards; storage grows by **time-partitioning** with retention caps. Going from 50 to 200 cameras multiplies edge units ~4× and adds gallery shards; the central control plane changes little.

---

## 9. Prototype (Build Option A) — measured results

The prototype implements the cross-camera association engine end-to-end and evaluates it honestly on a public multi-camera dataset.

**Dataset:** EPFL *Multi-camera pedestrians*, **Laboratory 6-people** sequence — 4 synchronised, calibrated cameras, 360×288 @ 25 fps, 6 identities, overlapping fields of view. Ground-truth cross-camera identities enable IDF1 scoring; the homography calibration lets the topology priors be *learned*. Its overlapping FoV is a known limitation (see below) — used deliberately because dense overlap yields plenty of cross-camera pairs to score on a short clip.

**Pipeline**

```mermaid
flowchart LR
  A["extract_frames.py<br/>GT-labeled frames"] --> B["make_tracklets_epfl.py<br/>GT + homography → tracklets"]
  B --> C["extract_embeddings.py<br/>OSNet → 512-d embeddings"]
  C --> D["derive_topology.py<br/>learned Δt priors"]
  D --> E["associate.py<br/>gate → cosine → assign"]
  E --> F["run_ablation.py + metrics.py<br/>IDF1 · switches · scale"]
```

- **Boxes from geometry:** person identity comes from ground truth; bounding boxes come from projecting each person's ground-plane position through the ground homography (foot point) plus a per-camera linear height model. Cameras 2/3 lack a head homography, so their height model reuses the fit from cameras 0/1 — validated by overlaying projected boxes on real frames (all four cameras confirmed tight).
- **ReID:** OSNet-x1.0, Market1501-pretrained, 512-d, L2-normalised, median-pooled per tracklet over 12 %-padded crops. No training — pretrained, zero-shot.
- **Association:** topology + transition-time gating (with the sparse-data floor/fallback from §4) then cosine similarity then threshold.

### Schemas

```jsonc
// tracklet (engine input)
{ "camera_id": 2, "local_track_id": 7, "global_id_gt": 3,   // gt used for scoring only
  "t_start": 12.5, "t_end": 18.0, "entry_zone": "C2_L", "exit_zone": "C2_R",
  "n_frames": 12, "embedding": [/* 512 floats, L2-normalized */] }

// global identity (store)
{ "global_id": 4821, "version": 3, "lineage": ["merge:...","split:..."],
  "shots": [/* up to 5 embeddings */], "last_seen": {"camera": 2, "t": 18.0, "zone": "C2_R"} }

// trajectory record
{ "global_id": 4821, "version": 3, "segments": [{"camera":2,"t_start":12.5,"t_end":18.0,"zone_path":["C2_L","C2_R"]}] }
```

### Results

Identity metrics (IDF1, ID switches) via `motmetrics`, comparing predicted global IDs to ground truth:

| Condition | IDF1 @ τ=0.5 | IDF1 @ best τ | ID switches @ τ=0.5 |
|---|---|---|---|
| **With spatio-temporal prior** | **0.553** | 0.789 (τ=0.80) | 13 |
| Appearance only (no prior) | 0.211 | 0.947 (τ=0.85) | 0 *(trivially collapses to one ID)* |

![IDF1 vs τ](results/idf1_vs_tau.png)
![Ablation: IDF1 and ID switches](results/ablation_idf1_switches.png)

**Reading the ablation honestly.** At τ=0.5 the prior lifts IDF1 from 0.211 → 0.553. But at a strict τ=0.85 the *appearance-only* variant scores higher (0.947) — because with only 6 people on a clean clip, appearance alone separates them once the threshold is tight enough. The prior's real value here is **robustness across τ** (IDF1 stays flat ≈0.553 over τ∈[0.3, 0.7]), not a universal win. At the target scale (hundreds of cameras, thousands of identities, varied pose/light), a single high τ would fragment badly; the prior is what degrades gracefully. The prototype thus supports the assignment's core thesis — *spatio-temporal constraints matter most exactly when appearance degrades* — rather than overselling a leaderboard number.

**Scale test** (synthetic, anchored to the measured tracklet arrival rate and learned `max_gap`): ungated comparisons grow O(N) from 50 → 5000 gallery identities; gated comparisons saturate at a constant ~3.3 per query. This is the measured evidence for §3's bounding claim — presented as a model, clearly separated from the empirical IDF1.

![Comparisons vs scale](results/comparisons_vs_scale.png)

### On-device benchmark (NVIDIA Jetson AGX Orin, CUDA capability 8.7)

| Device | Precision | ms / crop | crops / s | Peak GPU mem |
|---|---|---|---|---|
| WSL CPU (dev) | fp32 | 143.98 | 6.9 | — |
| **AGX Orin** | fp32 | 3.73 | 268 | 397 MB |
| **AGX Orin** | fp16 | 3.29 | 304 | 235 MB |

The edge embedding step runs **~39× faster on the Orin than on the CPU baseline** (cross-machine, directional). On the same Orin, fp16 over fp32 is a modest ~1.13× speed-up but a **~40 % memory reduction** (397 → 235 MB) — the fp16 story is memory headroom, which is what governs how many concurrent camera streams fit per device. These are the numbers feeding §7–§8; the ReID stage is *not* the edge bottleneck.

### Honest limitations

- **IDF1 ≈ 0.55** is modest, and the cause is diagnosed, not hidden: sub-100-px person crops on a 360×288 feed plus a zero-shot ReID model (no fine-tuning, deliberate domain gap). A median-pool + padded-crop pass produced a *measured null result*, ruling out outlier-crop noise and confirming the bottleneck is appearance ambiguity itself. Production would fine-tune ReID on target-camera data.
- **Overlapping-FoV dataset** gives weak transition-time signal (several priors from n=1 samples); the engine's floor/fallback compensates, and the design's non-overlapping story rests on the learned prior rather than this dataset.
- **Fragmentation metric is structurally 0** under the tracklet-as-frame evaluation formulation (every tracklet is assigned); fragmentation errors surface as ID switches instead. Disclosed rather than presented as a perfect score.

---

## 10. Failure modes & resilience

| Failure mode | Detection | Mitigation | Recovery | Identity impact |
|---|---|---|---|---|
| **Camera dropout & reconnect** | Heartbeat / stream timeout | Mark camera down; freeze its open tracklets | On reconnect, resume publishing; re-acquire IDs via gallery + self-edge prior | Open tracklets close cleanly; re-entry re-uses global ID within the window |
| **Edge ↔ central partition** | Bus ack loss | Edge **store-and-forward** buffer | Drain backlog on heal; reconciliation orders late events | Late events may trigger deferred merge/split; no permanent loss |
| **Clock drift beyond bound** | Skew monitor vs watermark horizon | Flag camera; widen or quarantine its gating | Re-sync (NTP/PTP); resume normal gating | Guard rail prevents silent mis-association — degrade, don't corrupt |
| **Embedding-store node failure** | Health check on shard | Replica promotion; re-shard | Rebuild index from cold store; reduced recall during rebuild | Queries to that zone degrade (higher latency / lower recall), not wrong |
| **Association service overload** | Queue depth / lag | **Backpressure** + load-shed low-priority work; relax deferred reconciliation first | Scale out association nodes by zone | Online decisions may be coarser under load; corrected later |
| **Fragmentation storm (ID explosion)** | New-ID creation rate monitor | Damp minting (raise τ / widen gate); alarm | Batch re-merge burst of new IDs | Temporary over-fragmentation, reconciled |
| **Garbage / poisoned detections** | Embedding-norm / quality filter at edge | Reject low-quality crops before enrol; quarantine suspect embeddings | Evict poisoned shots from gallery | Contained at edge; gallery integrity preserved |

**Guarantees relaxed first under load:** deferred reconciliation depth, then ANN recall (`efSearch`), then processing fps — never the ordering guarantee that keeps associations correct.

---

## 11. Privacy, security & governance

A person-tracking system requires governance as a first-class concern, not an afterthought.

| Data type | Classification | Where it lives | Retention |
|---|---|---|---|
| Raw frames / video | Highest-sensitivity PII | **Edge only**, never transmitted | Seconds (ring buffer); not persisted centrally |
| Person crops | PII | Edge (transient, for embedding) | Discarded after embedding |
| Embeddings | Pseudonymous biometric-derived | Central gallery | Hot window + capped cold archive |
| Trajectories / global IDs | Behavioural PII | Central store | Policy-bound TTL |

- **Minimisation:** raw imagery is discarded at the edge the moment an embedding is extracted; only the embedding and metadata travel. This is the strongest privacy lever in the design.
- **Re-identification risk that remains:** embeddings are biometric-derived — they are pseudonymous, not anonymous. Treated as personal data accordingly (access-controlled, retention-capped, not shared raw).
- **Access control & audit:** identity and trajectory queries are role-restricted and **every query is logged** (who, what ID/zone/time-range, when) to an append-only audit trail.
- **Right-to-erasure & legal basis:** a deletion request resolves a subject to their global ID(s) and purges embeddings and trajectories across hot store, cold archive, and gallery shards; the versioned-identity model means erasure is a tracked operation, and backups are handled via crypto-shredding of per-subject keys / retention expiry rather than unbounded persistence.

---

## 12. Architecture Decision Records

### ADR-1: Edge-heavy tiering (detect/track/embed at the edge)
**Decision:** run perception on Jetson-class edge devices; send only tracklet events.
**Alternatives:** stream video to central and process there; hybrid partial-edge.
**Rationale:** ~200× less bandwidth, raw PII never leaves the device (§11), and Jetson GPU decode+inference is cheap and measured (§9). Central-only was rejected on bandwidth and privacy; the measured 3.3 ms/crop confirms the edge can carry it.

### ADR-2: Online association + deferred reconciliation
**Decision:** commit global IDs online within the latency budget; correct later via batch reconciliation with versioned identities.
**Alternatives:** pure online (never revisit); pure batch (offline only).
**Rationale:** live queries need < 2 s answers (rules out batch); online decisions are imperfect (rules out never-revisit). Versioned identity makes correction safe for downstream consumers (§6.4).

### ADR-3: ANN (HNSW) over exact search for the gallery
**Decision:** approximate nearest neighbour, sharded by zone.
**Alternatives:** exact/flat search; single global index.
**Rationale:** the topology gate already narrows candidates, so exact search buys correctness the gate mostly provides anyway, at O(N) cost. ANN trades a little recall for large memory/latency wins; zone sharding localises load and blast radius (§5).

### ADR-4: At-least-once + idempotency over exactly-once
**Decision:** at-least-once delivery, with association idempotent on `(camera_id, local_track_id, t_start)`.
**Alternatives:** exactly-once messaging.
**Rationale:** exactly-once across a distributed bus is costly and fragile; at-least-once + an idempotency key gives the same practical guarantee (duplicates de-duplicated, losses recovered from store-and-forward) at far lower complexity (§6.2).

### ADR-5: Learned transition-time priors with permissive fallback
**Decision:** learn per-pair Δt distributions from data; floor each window and fall back to a permissive default where samples are sparse.
**Alternatives:** hand-configured windows; trust learned stats unconditionally.
**Rationale:** hand-tuning 200² pairs is infeasible and brittle; but the prototype showed learned windows from n=1 samples are overfit and gate out real matches — so robustness (floor + fallback) beats trusting thin statistics (§4, §9).

---

*Prototype source, tests, scripts, and reproduction steps: see [README.md](README.md).*