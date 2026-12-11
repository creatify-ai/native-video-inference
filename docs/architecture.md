# Architecture and the model protocol

The model defines the computation. The framework supplies the mechanisms that
load its tensors, prepare its operators, manage their lifetime and serve requests.
A model migration connects both parts; porting only its forward pass is incomplete.

```mermaid
flowchart TD
    Caller[Caller: request, artifact identities and resource limits] --> Model[Model adapter: components, dependencies and computation]
    Model --> Runtime[Core runtime: preload, preparation, RPC and cancellation]
    Model --> Native[Core native: readers, guarded tensors, uploads and operators]
    Runtime --> Native
    Native --> GPU[CUDA streams and GPU buffers]
```

Dependencies point toward core. Core has no model names, workflow selection or
product recipes. Python transports requests and manages process owners; Rust
and CUDA execute model operations. Activations normally remain in GPU buffers
between operations. CPU submission does not imply an activation round trip to RAM.

## What each layer supplies

| Contract | Model or caller supplies | Framework supplies |
| --- | --- | --- |
| Artifact identity | Checkpoint manifest pin, source roots and admitted profiles | Metadata validation, range bounds and integrity policy |
| Components | Used tensor names, runtime dtypes and dependency groups | Bounded reads, allocation ownership and staged or independent uploads |
| CPU preparation | Tokenization, input preparation and immutable CPU assets | Owned preparation work, error propagation and joining |
| Backend pre-init | Shapes, layouts and the existing operator preparation hooks | Context binding, overlap, verified plan publication and compatible cache reuse |
| Model construction | Views that bind loaded tensors to the model's own tensor wrappers | Loaded device allocations, shapes, offsets and retained leases |
| Execution | Conditioning, model operations, sampler and decoder sequence | CUDA/operator primitives and process/RPC lifetime |
| Residency | Which weights may be evicted and when they are needed again | Bounded pinned storage, copy completion and cancellation mechanisms |
| Validation | Reference outputs, original required weight scope and supported requests | Timing/trace mechanisms and shared audit tools |

The framework does not infer a model graph or discover its dependencies from a
prompt. The adapter declares them. Tensor wrappers remain thin and model-specific;
this protocol does not require a universal Tensor API, autograd or CUDA Graph replay.

## How a cold start loads a model

A cold start ends at the first DiT step. Before it, three kinds of work run at once, and each item
waits only for what it really needs. An interactive version of this section, with every declared
dependency, is in [`profiling/startup-dependencies.html`](profiling/startup-dependencies.html)
([中文](profiling/startup-dependencies.zh-CN.html)), and real container timelines of all three
models are in [`profiling/startup-profile.html`](profiling/startup-profile.html)
([中文](profiling/startup-profile.zh-CN.html)). GitHub shows HTML files as source, so open them in
a browser from a checkout.

### Three kinds of work

| Kind | What it does | Waits for |
| --- | --- | --- |
| **Model preparation** | Starts the native owner process, creates its CUDA context and streams, restores attention plans from a recorded bundle, loads kernel modules, builds model objects over loaded weights, and allocates request-sized scratch | The process for the CPU parts; the CUDA context for GPU state; a component's weights for its constructor |
| **Weight preparation** | Admits the checkpoint manifest, reads tensor bytes into bounded host buffers, checks light guards, copies chunks to the GPU, converts dtypes on the device and confirms each copy | The manifest for reads; the CUDA context and a filled buffer for each copy |
| **Request preparation** | Tokenizes prompts and preprocesses images on the CPU, runs the encoders, assembles conditioning and prepares the DiT's request layout | Request inputs for CPU work; an encoder's weights and plans for its forward; DiT weights for the layout |

These are not three APIs. One declared callback can contain more than one kind; for example, a
native load callback can create the context, start readers and upload weights. The executor
schedules declared callbacks, so splitting work into separate callbacks is what lets it overlap.

### From file to GPU

```mermaid
flowchart LR
    subgraph Host
        Manifest[Checkpoint manifest: tensor ranges, dtypes, guards] --> Readers[Reader pool]
        Readers --> Pool[Bounded buffer pool: 32 MiB chunks]
        Pool --> Guard[First/last-KiB guard]
    end
    subgraph Device
        Context[CUDA context and upload stream] --> Register[Register filled buffers for DMA]
        Register --> Copy[Asynchronous H2D copy per chunk]
        Copy --> Done[Copy event: chunk landed]
        Done --> Views[Dtype conversion and views for the model]
    end
    Guard --> Register
    Done -. buffer returns .-> Pool
```

Readers start before the CUDA context exists, so file reads overlap context creation. Each reader
fills a buffer from a pool whose size is declared up front (`NATIVE_LOAD_BUDGET_MIB`, or a model's
`ReaderBudget`); the whole checkpoint never sits in pinned memory. Once the context is ready, filled
buffers are registered for DMA and copied in 32 MiB chunks on an upload stream, so later reads
overlap earlier copies. A returned `cudaMemcpyAsync` call does not mean the bytes have landed: the
loader waits for each copy's event before it reuses the buffer or hands the tensor to the model.
The [loader policy](fast-cold-start.md#loader-policy-native_load_) lists the settings.

### Wan 2.1

Wan loads one checkpoint in three ordered stages: the VAE (0.5 GB) first so its image encode can
start early, then T5 and CLIP together, then the DiT, which streams in while the encoders run.

```mermaid
flowchart LR
    Readers[Readers and CUDA context] --> VAE[Stage 0: VAE weights]
    VAE --> Encoders[Stage 1: T5 and CLIP weights]
    Encoders --> DiTw[Stage 2: DiT weights]
    Request[Request] --> Backend[request-backend: tokenizer and image on CPU, then attention plans]
    Backend --> VAEm[vae-model]
    VAE --> VAEm
    Backend --> Encm[encoder-models]
    Encoders --> Encm
    VAEm --> Cond[Conditioning: VAE encode, T5, CLIP]
    Encm --> Cond
    Cond --> DiTm[dit-model at first use: DiT and request scratch]
    DiTw --> DiTm
    DiTm --> First[First DiT step]
```

`dit-model` is built at first use, after conditioning, so the encoders' activations are freed
before the DiT's request scratch is allocated. One reader pool serves all stages: 24 readers, 32 MiB
chunks, 4 upload slots, and direct file reads in the Modal example
([Wan architecture](../models/wan2.1/architecture.md#cold-startup)).

### MiniMax H3

Each H3 component is its own native owner process with its own CUDA context and reader pool. The
encoders the request needs and the DiT load in parallel, and a file prefetch reads ahead for Qwen
and the DiT. The video decoder and audio VAE load only when first used, after the input components,
so they are not part of the path to the first DiT step.

```mermaid
flowchart LR
    Request[Request] --> Backend[backend: plan bundle]
    Qwen[Qwen text encoder owner] --> Text[condition-text]
    Backend --> Text
    VEnc[Video encoder owner, with image or video inputs] --> Video[condition-video]
    Backend --> Video
    AEnc[Audio encoder owner, Ref2VA with audio] --> Audio[condition-audio]
    Backend --> Audio
    Text --> Assemble[condition-assemble]
    Video --> Assemble
    Audio --> Assemble
    Request --> Shape[request-shape-layout: CPU structure, then DiT layout]
    Backend --> Shape
    DiT[DiT owner] --> Shape
    Shape --> Layout[request-layout]
    Assemble --> Layout
    DiT --> Layout
    Layout --> First[First DiT step]
```

The CPU part of the request structure does not wait for DiT weights; the GPU layout does. In Ref2VA,
video and audio conditioning share one serial group, so they run one at a time.

| Component | Readers | Host buffer budget |
| --- | ---: | ---: |
| Qwen text encoder | 24 | 1.6 GiB |
| DiT | 24 | 1.6 GiB |
| Video encoder | 6 | 1 GiB |
| Video decoder | 8 | 0.6 GiB |
| Audio VAE, audio encoder | 4 each | 0.4 GiB, 0.5 GiB |

Chunks are 32 MiB with 4 upload slots; the budget is (2 × readers + 4) × 32 MiB, with a floor for
the encoders ([`runtime/startup.py`](../models/minimax_h3_official/runtime/startup.py)).

### LTX 2.5

LTX's five weight groups load independently from one shared reader pool, each with its own uploads.
A group is installed into LTX's tensor cache when it is first used.

```mermaid
flowchart LR
    Readers[Shared reader pool and CUDA context] --> TextW[text: Gemma]
    Readers --> ConnW[connectors]
    Readers --> DiTw[dit]
    Readers --> VAEw[vae]
    Readers --> UpW[upscale]
    Tok[model-tokenizer on CPU] --> IText[install-text]
    TB[text-backend: text processor attention plans] --> IText
    TextW --> IText
    IText --> IConn[install-connectors]
    ConnW --> IConn
    TB --> IConn
    IConn --> Enc[Text encoding and connectors]
    DiTw --> IDiT[install-dit]
    VAEw --> IVAE[install-vae]
    UpW --> IUp[install-upscale]
    Enc --> First[First DiT step]
    IDiT --> First
    IVAE --> First
    IUp --> First
```

Before sampling, the request enters the DiT, VAE and upscaler together, so the first DiT step waits
for all three to install; the DiT, the largest group, usually lands last. The Modal example runs 48
readers with 32 MiB chunks and direct file reads
([LTX architecture](../models/ltx25/architecture.md#what-ltx-declares)).

## The supported startup path

A maintained framework adapter follows this path:

**Select → admit declarations → start independent reads and initialization →
join each component at first use → encode the real inputs → real first DiT →
complete the request and required audit/cache work → cancel and join.**

The adapter declares facts: identities, tensors, resource limits, shapes,
prerequisites and numerical functions. The shared implementation owns scheduling,
read/upload completion, preparation lifetime and cancellation. A new model must
not reimplement these policies with detached threads, a separate reader pool,
manual cache-helper stop signals or an endpoint-specific loader. If a required
optimization is missing, add it to the applicable shared mechanism and validate
its existing adopters before connecting the model.

This is one responsibility contract, with several supported loader forms. It
does not require converting immutable archives into another checkpoint format,
or making a native single-process loader use Python component processes.
Historical and low-level diagnostic utilities are separate from maintained
model entries. They cannot silently satisfy migration acceptance.

| Decision | Required owner and rule |
| --- | --- |
| Which model starts | Service selection chooses one admitted declaration; unrelated model warmup cannot gate it |
| Which tensors load | Model declares the original required scope; framework admits identities and aggregate resource bounds before launching readers |
| When work starts | Framework releases work at declared prerequisites; CPU/context preparation must not wait for all weights |
| When a component is used | The maintained adapter joins its own load and required preparation; a socket or weight-only receipt cannot grant execution readiness |
| When preparation is reused | Execution verifies request geometry and identities, then consumes preparation on its actual owner; a second build is an integration gap |
| When cache read-ahead stops | Shared loader owns the handoff, including later deferred stages; model code does not stop another stage's helper early |
| What may overlap | Model declares real data/order/memory constraints; framework owns bounded work and joins; independent operations still require numerical and memory validation |
| When teardown is complete | Consumers stop before producers or leases retire; prove whole child exit and join workers, then report completion |

Code enforces admission, budgets and the state transitions implemented by each
shared API. Performance cannot be guaranteed by declaration syntax: native
receipts and matched original-request measurements must also prove that the
maintained entry point used the intended path. Keep these two gates separate.
The dated per-model records list paths that still lack acceptance; this contract
does not promote them by documentation alone.

The contract has four rules: the model declares work and dependencies; core
schedules the work; unmet requirements reject execution; normal entry points
consume the same model declaration. Historical comparisons use frozen source.

The complete native executor is Rust
[`declared_startup::DeclaredStartup`](../core_infra/src/declared_startup.rs).
It owns admission, the bounded work queue, dependency release, request scopes,
result state, cancellation and consumer checks. Native models bind numerical
functions with `Bindings`; process-based model adapters use the thin Python
[`DeclaredStartup`](../core_infra/runtime/declared_startup.py) binding to that
same executor. The Python reference implementation exists only in CPU tests.
The model supplies
`Component` and immutable `Preparation` declarations. Each component explicitly
lists required preparation IDs and a load validator. Each required preparation
supplies its consumers, inputs, initialization function and receipt validator.
Admission rejects missing work, mismatched consumers or invalid dependencies
before starting loads. Only exact `True` validation grants readiness.

A preparation may declare a CPU function and the weights required by its GPU
initializer. Core starts CPU preparation beside IO, then releases GPU work after
both prerequisites. A waiting dependency occupies no executor worker. A real
consumer/memory dependency may defer that initializer until use; the same
executor handles it. Models do not start tasks or join loader/preparation futures.

Normal entries call `before_use`, `check_before_use` or `invoke`. A native process
adapter uses Rust `declared_startup_gate::StartupGate` to reach that same gate.
The native server waits on executor notifications rather than a Python polling
loop. Request admission can call a bound host function once to normalize facts;
consumer readiness does not round-trip to a Python checker. An omitted
request, failure, cancellation or rejected receipt cannot become a success or an
implicit fallback. `ready(name)` describes weights only; `preload_ready` also
requires static initialization. Neither establishes request-specific readiness.

Direct actors and already-resident actors are transports of this same policy.
For residents, the existing process-tree owner still retires the actual GPU
process; closing a borrowed RPC port does not cancel CUDA work. A registered
shared component uses core's dependency projection of the full model declaration,
not a handwritten partial startup routine.

A declared aggregate reader-buffer limit is required. CPU/RAM allocation remains
with the caller/endpoint and the acceptance record. If that allocation is also
included as declaration metadata, both values must be explicit and valid; core
does not invent them or infer a full-model memory fit from a buffer budget.

Native CPU-only preparation uses `CpuPreparation`; results declared as required
must pass `finish_validated`. This ownership primitive alone does not supply a
complete model startup graph or detect an omitted registration. A native model
migration must also provide and execute that full required-work contract.

## The startup protocol

The startup contract applies to a standalone model as well as a multi-model endpoint.
The endpoint may select one admitted `startup_model` before a request arrives.
Without that selection, the first real request selects the model. The model
declares the same component plan in either case; the endpoint does not implement
a second loader. The service adapter defines the admitted selection labels and
supported device counts. Core operates on those declarations without adding
model names or deployment-specific selection rules.

Selection starts two independent tracks as early as their declared inputs allow:

* **Weights:** bounded reads, guarded byte ranges, host staging and device upload.
* **Initialization:** CPU assets, the owning GPU context and independent backend
  or layout preparation. Request-dependent work waits for an admitted request
  or a declared profile.

Use a dependency graph to specify prerequisites. Use a separate timeline to show
when work actually runs. Diagram position is not a timing measurement. A component
constructor joins its own prerequisites; it is not an all-model readiness barrier.
GPU upload may overlap later reads after its first chunks and context are ready.

```mermaid
flowchart TD
    S[Endpoint selects one admitted startup model] --> D[Model declares components and dependencies]
    D --> R[Framework starts bounded readers]
    D --> C[Framework starts independent CPU preparation]
    D --> G[Framework creates the owning GPU context]
    R --> U[Guard and upload each component]
    G --> U
    G --> P[Prepare independent backend objects]
    U --> J[Each component joins its own prerequisites]
    P --> J
    C --> E[Encode real request inputs]
    J --> E
    J --> T[DiT weights and request layout ready]
    E --> F[Original native first DiT marker]
    T --> F
```

This graph is a template. Model declarations supply additional real dependencies,
including memory and request-shape constraints. An output decoder must be ready
before its first use, but is not inherently a prerequisite of the first DiT.
Other models' optional host warmup is service policy and cannot gate the selected
model's cold start. Do not invent a dummy request to mark execution preparation
complete. Receipts list request preparation that is still outstanding.

1. **Admit metadata.** Offline preparation records the tensor ranges, dtypes and
   hashes of the original files. The serving caller supplies a trusted declaration.
   A declaration carries paths and identities, not copied weight payloads.
2. **Start independent work.** Start bounded readers and CPU preparation before
   creating the CUDA context. Declare CPU assets and backend pre-init as part of
   the adapter; do not leave them behind a full-weight-load barrier.
3. **Release GPU work on a live context.** Call the applicable `device_ready`
   hook once the owning context is current. Backend preparation and independent
   component uploads can then overlap file reads.
4. **Join at actual dependencies.** An encoder may execute when its own weights
   and preparation are ready. It need not wait for the DiT. Join every component
   required by the original request before its first use.
5. **Execute the real request.** Conditioning supplies the DiT inputs; the sampler
   and decoders produce outputs. Structural preparation and cached backend plans
   do not run a dummy generation or substitute recorded activations.
6. **Complete and retain safely.** A retained-RAM cache must not add a second
   full-file read before first DiT. If the session promises later reloads, finish
   that cache before returning the first request. Audit light-checked weights
   through the service's post-request audit policy.
7. **Cancel and join before teardown.** Stop readers and preparation workers,
   complete or retire outstanding copy ownership, and join workers before their
   CUDA context or host leases can disappear. Stopping a Python proxy alone does
   not establish that native GPU work has stopped.

   A successful signal or a zombie process leader is not proof that its worker
   threads have exited. For a child, a completed `wait`/`waitpid` establishes
   exit; Linux cross-owner cutoff harnesses can bind a pidfd before signalling
   and require its exit event. Keep one bounded teardown deadline, preserve
   the primary error, and fail lifecycle acceptance if consumer exit cannot be
   proved. Force-retiring the explicitly owned test environment is a cleanup
   fallback, not a successful consumer-before-producer receipt.

```mermaid
flowchart LR
    Admission[Trusted metadata] --> Reads[Bounded component reads]
    Admission --> CPU[CPU preparation]
    Admission --> Context[Create CUDA context]
    Context --> Init[Backend pre-init]
    Context --> Upload[Component uploads]
    Reads --> Upload
    CPU --> Condition[Conditioning and reference encoding]
    Init --> Condition
    Upload --> Condition
    Condition --> First[First DiT marker]
    Upload --> First
    First --> Generate[Sampling and decoding]
    Generate --> Done[Complete request]
```

Edges indicate dependencies, not a requirement to serialize all initialization.
Backend hooks must preserve the model's existing operator layouts and numerical
choices. A failed or incompatible plan cache uses the native builder.
This fallback concerns operator cache entries. A supplied plan bundle with an
invalid identity fails admission; do not silently accept untrusted plan bytes.

Declare preparation separately from the tensor list: CPU-only work,
context-bound work that needs no weights, and constructors that need one loaded
component. Do not place the first two behind an all-weights barrier. Join a
constructor at its own dependency. If an adapter deliberately keeps an ordered
stage, explain the ordering or memory constraint. Additional operations needed
at first use must be named and timed instead of hidden under a general ready flag.

Multi-model scheduling is a separate layer. First-request selection must not
wait for unrelated models. Optional host prewarm and optional registration need
separate gates: reads may use a permitted compute window, while registration may
need to wait for idle. Foreground requests pause optional work at bounded chunks
and reuse its completed bytes and guards; they must not wait for a full prewarm.
Core supplies safe pause/takeover mechanisms. The endpoint declares priority and
which compute/idle windows permit them. Single-model adapters need not implement
a multi-model routing policy.

An explicit copy-prefetch command may promise that all declared uploads are
complete before it returns. Joining all copies is then part of that command's
contract, not evidence of an unnecessary inference barrier. Keep that receipt
honest. The normal generation path can still join components at their actual use.

## Two native loading forms, one responsibility boundary

For published checkpoints, `checkpoint::Source { manifest, sha256, roots }`
loads a validated `Declaration`. `runtime.service.checkpoint_environment`
forwards the same fields as `NATIVE_CHECKPOINT_MANIFEST`,
`NATIVE_CHECKPOINT_SHA256` and `NATIVE_CHECKPOINT_ROOTS`. Use the declaration
in the maintained CLI, service or ABI entry point, not just a benchmark wrapper.

`model_load::start_components` gives independent components one bounded reader
pool and separate uploads. `start_staged` preserves an ordered load schedule.
`startup::Preparation` owns CPU work followed by context-bound backend work;
`startup_policy::CpuPreparation` handles CPU-only preparation. Models supply the
tensor lists and hooks; core owns the threads and their cleanup.

H3 also supports its existing prepared raw artifacts and trusted guard manifest.
Its model adapter declares process commands and complete preparation through
`runtime.declared_startup.DeclaredStartup`. Owned and resident ports use that
same executor. CPU metadata overlaps reads; its GPU initializer waits for the
declared weights. Dependent jobs occupy no worker while waiting. This does not
convert H3 artifacts or give service entries a separate scheduling policy.

## Readiness has several meanings

| Boundary | What it establishes | What it does not establish |
| --- | --- | --- |
| Socket ready | Commands can reach a resident owner | Weights are in VRAM |
| Weight-copy complete | The declared tensors have completed their uploads | Every execution workspace or backend object exists |
| Backend prepared | The declared shapes/layouts have compatible execution plans | A generation has run or every component is ready |
| First DiT | Required weights and conditioning reached the request's DiT boundary | Video decoding or the complete request has finished |
| Request complete | The requested outputs and required cache finalization finished | Acceptance of other shapes, models or recipes |

Measure container-user-code-entry-to-first-DiT separately from platform allocation,
image boot and complete-request latency. Capture the start at the first executable
user-module instructions, before framework/model imports and any preload or init.
Include `@enter`, admission and all initialization. Retain the remote module PID,
function-entry stamp and native marker PID to reject a serialized local clock.
This consolidation compares each fixed single-B200 case with its previously
established route-specific cold-start baseline, with no performance regression.
The earlier uniform 8-second optimization target is not this round's gate.
Dual-GPU work is paused; its previous performance remains the baseline. A function-body clock is useful
diagnostic evidence but does not establish this acceptance boundary.

Use the original native stream marker;
do not add a device-wide synchronization to make a timing probe convenient.
Already-pinned RAM-to-VRAM copy timing is a separate measurement from file IO,
registration and dtype conversion. Actual source bytes and dependency work,
rather than parameter-count labels, explain expected startup cost.

A copy receipt must identify its scope and required preparation. In the standard
native adapter, `gpu_prepare_required` declares work included in the admitted
copy/preparation plan; `gpu_prepare_complete` means that declared work completed.
When no preparation was declared, a true completion flag does not mean all model
execution objects are ready. Record the actual prepared components and any
remaining lazy initialization. Do not manufacture readiness by renaming flags.

A preparation future completing only proves that its declared callback returned.
If the callback reports `prepared=false` or defers a shape, retain that scope in
the receipt; do not label it backend-ready. A maintained fast-profile adapter
must validate the native reply and prove execution reused that preparation on
the actual owner. Unknown shapes may take an explicitly reported native fallback,
but that fallback does not establish fast-profile migration acceptance.

Admission distinguishes retained RAM, pinned RAM, VRAM weight payload, prepared
objects and full execution scratch. Shared views and registrations count once
against their physical owner. State whether a worker limit applies to one cohort,
one process or the container; summing per-component pools must not silently raise
the requested resource budget. File-I/O policy also belongs to the selected
loader: the same environment variable need not imply the same cache strategy in
a different adapter.

Host receipts must distinguish actual retained weight storage
(`host_resident_bytes`) from its registered subset (`host_pinned_bytes`), with
`0 <= pinned <= resident <= declared bound`. Count each physical allocation
once, including aligned padding and reader-private or queued retained slabs;
this is weight-storage accounting, not process RSS. An older receipt without
the resident field uses its validated pinned count as the compatibility value.
Status reads metadata only: it must not wait for an idle-registration gate,
register memory, or acquire a payload lease whose final drop could free CUDA
resources on the reporting thread.

A reusable GPU context or a partial RAM receipt does not establish complete
host readiness. Reserve the remaining primary host bound independently of
context readiness, and charge auxiliaries separately. A receipt claiming
registered host readiness requires the declared validated ranges and actual
registrations on every required rank. A CPU-read-complete receipt states its
remaining registration work; execution-object readiness is also separate.
Completed unregistered ranges retained on takeover must be able to resume idle
registration without rereading their payloads. Propagate optional read, pin and
cancellation gates to every worker that performs that preparation, including
secondary-device workers. Scope inherited policy to the relevant load or
command so it cannot leak into later foreground work.

## Real-time model switching

One owner process per GPU set can serve several models and change model from one request to the
next ([README](../README.md#real-time-model-switching)). The cold-start declarations above load a
model from its files. Switching adds a second, smaller set of declarations for a model whose
weights are already in pinned host memory: which components to copy back to the GPU and in what
order, during which part of the previous request, how much memory that request keeps, and what each
model releases.

The scheduler is `ResidentModelService` ([`runtime/resident_service.py`](../core_infra/runtime/resident_service.py)).
It uses `WeightPrefetchBroker` ([`runtime/weight_prefetch.py`](../core_infra/runtime/weight_prefetch.py)),
which allows one speculative copy, for the next queued request only, and the standard native
transport `NativeWeightBackend` ([`runtime/native_weights.py`](../core_infra/runtime/native_weights.py)).
None of them names a model. Each model's declarations are in its registration:
[`switching/h3.py`](../switching/h3.py), [`switching/wan21.py`](../switching/wan21.py) and
[`switching/ltx25.py`](../switching/ltx25.py).

### What a registration declares

```mermaid
flowchart TD
    Reg[Registration, for example switching/wan21.py Wan21] --> Key["model(): ModelKey"]
    Reg --> Warm["startup(): selections warmed into pinned memory"]
    Reg --> Win["windows: phase name → DecodeWindowPolicy"]
    Reg --> Bind["weights(owner, router): NativeWeightBackend.standard(...)"]
    Bind --> Proto[NativeModelProtocol]
    Bind --> Req[WeightRequirements]
    Bind --> Plan["preload_plan: ticket → NativePreloadPlan"]
    Bind --> Flags[Release flags and auxiliary hooks]
    Plan --> Comp["NativePreloadComponent: one per component, per GPU"]
    Win -. its phase names must equal .-> Proto
```

| Declaration | What it answers |
| --- | --- |
| `ModelKey(family, revision, recipe_sha256)` | Which weights a request needs. The service switches when the next request's key differs from the current one. H3's FL2VA and Ref2VA are one family with two recipes. For Wan and LTX the recipe digest covers the backend library, its profiles and the GPU count, so a changed build is a different model. |
| `startup()` | The selections (`Admitted` profiles) whose weights the service reads into pinned host memory when it starts. A switch copies only from that memory. |
| `NativePreloadComponent` | One component's weights on one GPU: its name, copy priority, exact inventory, cold reader policy and role. |
| `NativePreloadPlan` | Every component of one selection, on every GPU. The order in which a switch copies them. |
| `NativeModelProtocol` | The native backend's contract: GPU count, component names, the window phases the model may open, the receipt field that proves its host copy is ready, and whether it can copy a subset of its components. |
| `WeightRequirements` | Byte bounds: device bytes of the weights, pinned host bytes, extra device bytes for a copy before and after the first warm, and an auxiliary component's host and device bytes. The framework turns them into a `CopyPlan` for each request. |
| `DecodeWindowPolicy` | When a running request lets the next model copy, and how much memory it keeps for its own decoder. |
| Release flags | What the framework frees, and when, so the next model has room. |

### `NativePreloadComponent` and `NativePreloadPlan`

A `NativePreloadComponent` describes one component on one GPU:

| Field | Meaning |
| --- | --- |
| `name` | The component, as the native backend names it in its receipts (`dit`, `t5`, `text_encoder`, ...). |
| `priority` | Copy order. Lower copies first; equal priorities have no order between them. |
| `tensor_count`, `payload_bytes` | The exact inventory on this GPU. The host receipt must report the same counts, verified in pinned memory; a copy receipt must report uploaded plus reused tensors equal to them. |
| `manifest_sha256` | The checkpoint manifest or recipe the tensors come from. |
| `reader_policy` | `(workers, chunk bytes, pinned slots, budget bytes)` of the cold loader that filled host memory. Receipts must report the same policy. |
| `roles` | Any of `encoder`, `dit`, `decoder`, `stage_bridge` (LTX's spatial upsampler) and `host_asset`. |
| `scope` | `before_first_dit` (the default, and every current component): a copy must upload all of it. `after_first_dit` and `host_only` components are not checked for upload by a copy. |

Two more fields, `transient_tensor_count` and `transient_payload_bytes`, default to 0; no current
model uses them.

`NativePreloadPlan(components, peers)` holds the first GPU's components and, in `peers`, one tuple
for each further GPU with only what that GPU loads; on two GPUs Wan's second GPU holds only the
DiT. A peer's inventory is declared, never computed by dividing the first GPU's bytes by the GPU
count. The plan is rejected when it is built if:

- two components share a name, or a peer names a component the first GPU does not have;
- no `before_first_dit` component has the `dit` role;
- an encoder needed before the first DiT step does not come before the DiT;
- a decoder-only component does not come after the DiT.

The framework uses the plan in three places:

1. **Host warm.** The `warm` receipt must show every component's inventory verified in pinned
   memory with the declared reader policy.
2. **Choosing what to copy.** When the whole copy does not fit the window and the protocol allows
   component copies, `plan_for_capacity` takes components in priority order, skips those already
   on the GPU, and keeps each one that still fits. The rest load when the request reaches the head
   of the queue. H3 declares Qwen as an auxiliary instead, and its copy carries either Qwen alone
   or the DiT alone.
3. **Checking the copy.** The native backend copies in its own order and reports it as
   `dispatch_order`. A copy whose order contradicts the priorities fails with `native preload
   dispatch violates the declared priority`.

Priorities therefore describe the native backend's copy order; they do not drive it. The plans are
written by hand in the registrations and must match the native backend (for LTX, the prefetch in
[`models/ltx25/request.rs`](../models/ltx25/request.rs)) and the cold-start inventory. A mismatch
fails on the first switch to that model, not when the service starts.

| Model | Copy order (priority) |
| --- | --- |
| H3 | `conditioner` (Qwen) 0, `dit` 1. On two GPUs the second holds only its half of the DiT. |
| Wan 2.1 | `t5`, `clip`, `vae` 0, `dit` 1. On two GPUs the second holds only the DiT. |
| LTX 2.5 | `text_encoder` 0, `dit` 1, `video_vae` 2, `spatial_upsampler` 3. On two GPUs, an I2V profile copies `video_vae` before `dit`, because the VAE encodes the image first. |

### `DecodeWindowPolicy`

The running model declares one policy per window phase:

| Field | Meaning |
| --- | --- |
| `reserve_bytes` | Device memory kept for the running request's decoder. |
| `geometries` | The request shapes (height, width, frames) this reserve was measured for. Other shapes open no window. `None` allows every shape. |
| `unavailable_families` | Next model families this window does not serve. Wan and LTX list themselves. H3 does not: after FL2VA, a Ref2VA request is the same family with other weights. A request for the same `ModelKey` never needs a copy. |
| `reclaimed_weights_only` | The copy may use only the memory this request's released weights freed. The free memory measured before that release stays for the decoder. |
| `source_gpu_complete` | The window opens after the running request's GPU work has finished, for example while it encodes the MP4 on the CPU. |
| `idle_retirement` | The framework retires the running model's idle weights at the window's barrier. Requires `reclaimed_weights_only`. No current model uses it. |

A model opens a window in one of two ways:

- `router.decode_phase_gate(directory, phase, geometry=..., native_retirement=True)` before its
  decoder allocates. The native process stops at this gate after the last DiT use. If the next
  request is for another model this window serves, the native process releases its own weights
  and reports the free memory it had before the release. The framework submits the copy, and the
  decoder resumes beside it without waiting for the copy to finish.
- `router.window(phase, geometry=...)` from the registration's request loop, when the native status
  reaches that phase.

| Window | Model | Opens | Policy |
| --- | --- | --- | --- |
| `h3_vae` | H3 | when the DiT finishes, once the session's decoders are resident | keep 18 GiB; three calibrated shapes |
| `wan21_vae` | Wan 2.1 | gate before the VAE allocates | released weights only |
| `wan21_media` | Wan 2.1 | status `decode_tail` | GPU work complete |
| `ltx_vae` | LTX 2.5 | gate before the VAE allocates | released weights only |
| `ltx_tail` | LTX 2.5 | status `decode_tail` | keep 4 GiB |

When Wan releases its weights at `wan21_vae`, its memory pool keeps enough cached blocks for the
decoder. That amount is measured at run time for each shape
([`models/wan2.1/serving.rs`](../models/wan2.1/serving.rs)), not declared.

### What each model releases

| Declaration | Effect | Models |
| --- | --- | --- |
| `reclaim_during_decode=True` | When a window opens for another model, the framework evicts this model's primary weights. Auxiliaries stay. | H3, Wan 2.1 |
| `native_retirement=True` on a decode gate | The native process releases its own weights at the gate. | Wan 2.1, LTX 2.5 |
| `requires_idle_workspace_release=True` | When this model's request reaches the head of the queue, the owner first frees workspaces the previous request left cached. | all three |
| `requires_idle_auxiliary_release=True` | At its head, this model releases the other models' auxiliaries. When it is the next model, the running model's auxiliary is already released inside the window, once that model's primary weights are gone. | Wan 2.1, LTX 2.5 |
| `on_evict`, `on_activate`, `auxiliary_*` | An auxiliary component with its own host copy and inventory, offloaded and restored separately from the primary weights. A copy can carry the auxiliary alone or leave it for the head. | H3 (Qwen) |

### One switch

1. Request A runs; request B, for another model, is next in the queue.
2. A reaches a declared window. The framework checks that A's policy serves B's model at A's shape.
3. A releases what its flags declare.
4. The copy capacity is the free memory, plus what A can still release, minus the reserve; with
   `reclaimed_weights_only`, it is only what A's release freed. If B's `CopyPlan` fits, B's whole
   plan copies; otherwise the components chosen by priority.
5. B's native backend copies from pinned host memory while A decodes.
6. When B reaches the head of the queue, the framework releases the other models' primary weights,
   frees idle workspaces and auxiliaries as declared, and activates B. Components not yet copied
   load now, and B runs.

When the service starts, it reads every model's declared selections into pinned host memory with
that model's cold loader and reader policy. A model's first request in the process then creates its
execution objects and loads its kernels (2–25 s to the first DiT step on a B200); later switches to
it reuse them and move only weights.

### Cold-start and switching declarations side by side

| | Cold start | Switching |
| --- | --- | --- |
| Moves | Files to the GPU | Pinned host memory to the GPU |
| Declares | A dependency graph: `Component`, `Preparation`, real `after` edges | A flat copy order (`NativePreloadPlan`), a window policy, release flags |
| Includes | Reads, CPU work, GPU initialization, uploads | Uploads only; `gpu_prepare_required` adds the preparation that depends on the copied weights (H3) |
| Runs | When a process loads a model from its files | When a running switching service changes model |

Both name the same components. They are declared separately; keep names, inventories and reader
policies consistent between them.

## Core implementation map

| Path under `core_infra/` | Responsibility |
| --- | --- |
| `src/checkpoint.rs`, `runtime/checkpoint.py` | Trusted in-place checkpoint metadata and offline preparation |
| `src/model_load.rs`, `src/weight_loader.rs` | Bounded readers, light/full guards, device allocations and component uploads |
| `src/startup.rs`, `src/startup_policy.rs` | CPU/context preparation and owned joins |
| `src/device_context.rs`, `src/pinned_weights.rs` | Context identity, pinned leases and copy ownership |
| `runtime/components.py`, `runtime/service.py` | Process declarations, readiness, RPC and lifecycle |
| `runtime/checkpoint_prefetch.py`, `runtime/plans.py` | Optional OS cache helpers and verified backend-plan publication |
| `runtime/resident_service.py`, `runtime/weight_prefetch.py`, `runtime/native_weights.py` | [Real-time model switching](#real-time-model-switching): request queue, decode windows, copy plans and receipt checks |
| `src/execution_start.rs`, `src/startup_trace.rs` | Native execution markers and opt-in traces |
| `kernels/` | Generic native operators and backend plans |

## Retained host work and archive callbacks

Immutable serving archives can use `resident_weights::HostArchive::load_cohort`
and owner-thread preparation callbacks. The framework owns their bounded reads,
trusted guards and retained storage; the model declares component constructors.
This is a separate artifact form from the declared-checkpoint component loader.

Shared readers can retain guarded ranges and reservations for foreground takeover.
Host registration has chunk checkpoints, and H2D copies stay within registration
boundaries while retaining their sources. Optional reads and registration have
separate permission gates. The caller defines compute/idle scheduling; core does
not select models. Existing defaults remain explicit per adapter.

Before `Components::device_ready`, `device_started()` is false and a host-warm
caller can use `finish_host(retained_budget)` to adopt that same CPU read schedule.
The framework drains all component consumers concurrently into immutable aligned
storage, preserving the queued bytes, open files and original integrity checks.
It admits the complete retained payload plus the existing shared reader budget
before allocation. This host-only command makes one bounded CPU copy from each
reusable chunk; it does not reopen or reread checkpoints. `finish_host_unpinned`
does no CUDA work, while `finish_host` registers the finished pages on the calling
owner's current context. Once uploads have started, host takeover is rejected;
callers can inspect the state before consuming their pending load. This does not
change the ordinary cold-inference schedule or its buffer policy.

Each model documents its adapter in an `architecture.md` or `README.md` beside its sources:
[MiniMax H3](../models/minimax_h3_official/README.md), [Wan 2.1](../models/wan2.1/architecture.md)
and [LTX 2.5](../models/ltx25/architecture.md).
