# Async Execution Model

Since CUDA runs fundamentally asynchronously to the GPU, we have to adapt our
architecture to that model. Thus there is a need for an equivalent model on the
CPU side since performance of the high level interface of the library depends
heavily on being able to perform async operations. 

```{plantuml}
@startuml

@startuml
title CUDA Streams, Events, and cuBLAS Relationships

package "CUDA Runtime" {

    class cudaStream_t {
        + cudaStreamCreate(&stream)
        + cudaStreamDestroy(stream)
        + cudaStreamWaitEvent(stream, event)
        + cudaLaunchHostFunc(stream, callback, data)
    }

    class cudaEvent_t {
        + cudaEventCreateWithFlags(&event, flags)
        + cudaEventRecord(event, stream)
        + cudaEventQuery(event)
        + cudaEventSynchronize(event)
    }

    class cudaRuntime {
        + cudaMemcpyAsync(dst, src, size, kind, stream)
        + kernel<<<grid, block, 0, stream>>>(args)
        + cudaDeviceSynchronize()
    }

    cudaRuntime --> cudaStream_t : enqueues work on
    cudaStream_t --> cudaEvent_t : records / waits on
    cudaEvent_t --> cudaStream_t : signals completion to
}

package "cuBLAS Library" {

    class cublasHandle_t {
        + cublasSetStream(handle, stream)
        + cublasGetStream(handle, &stream)
    }

    class cublasRuntime {
        + cublasDgemm(handle, ...)
        + cublasSaxpy(handle, ...)
    }

    cublasHandle_t --> cudaStream_t : associated with
    cublasRuntime --> cublasHandle_t : uses
    cublasRuntime --> cudaEvent_t : interoperates via events
}

cudaStream_t <--> cudaStream_t : inter-stream sync\n(via cudaStreamWaitEvent)

@enduml
```

## CUDA Streams, Events, and cuBLAS Summary (ChatGPT)

### cudaStream_t
Each CUDA stream represents an **ordered queue of asynchronous operations**
(e.g., kernel launches, memory copies, or host callbacks). Operations enqueued
in the same stream are **executed sequentially** in issue order, while
operations in different streams can **run concurrently** if hardware resources
allow.

**Key points:**
- Streams are created and destroyed explicitly (`cudaStreamCreate`,
  `cudaStreamDestroy`).
- You can synchronize between streams using `cudaStreamWaitEvent`.
- The default stream (`0`) is a special case that synchronizes with all others
  unless created with `cudaStreamNonBlocking`.

---

### cudaEvent_t
A CUDA event acts as a **synchronization marker** recorded into a stream. It is
triggered once all preceding operations in that stream complete. Other streams
(or the host) can then **wait** on that event.

**Key points:**
- Created via `cudaEventCreate` or `cudaEventCreateWithFlags`.
- Recorded with `cudaEventRecord(event, stream)`.
- Queried via `cudaEventQuery`.
- Waited on using either `cudaEventSynchronize` (host) or `cudaStreamWaitEvent`
  (device-side inter-stream dependency).

Events allow fine-grained synchronization between asynchronous GPU tasks,
similar to “futures” in CPU task models.

---

### cudaRuntime
The CUDA runtime provides the high-level API to:
- Launch kernels (`kernel<<<... , stream>>>`),
- Initiate asynchronous memory copies (`cudaMemcpyAsync`),
- Perform global synchronization (`cudaDeviceSynchronize`).

All these calls take an optional **stream argument** to specify where the work
is enqueued. The runtime itself doesn’t manage concurrency directly; it
delegates it entirely to the **stream/event infrastructure**.

---

### cublasHandle_t
A cuBLAS handle encapsulates the state for all cuBLAS operations, including:
- The **associated CUDA stream**,
- The math mode (tensor cores, precision rules),
- Workspace and pointer mode settings.

By default, the handle uses the **legacy null stream (0)**, but you can
override this with:
```c
cublasSetStream(handle, stream);
```
After that, all cuBLAS calls via this handle enqueue their work asynchronously
in the given stream.

---

### cuBLAS Runtime Layer
When you call:
```c
cublasDgemm(handle, ...);
```
cuBLAS enqueues one or more kernels into the **stream associated with the
handle** asynchronously. You can:
- Record events after cuBLAS calls,
- Wait for those events in other streams,
- Or synchronize manually using `cudaStreamSynchronize`.

cuBLAS relies entirely on the CUDA stream/event model for ordering and overlap.

---

### Inter-stream Dependencies
Multiple streams can run concurrently but coordinate through events:
- Stream A records an event after completing some work.
- Stream B waits on that event before starting dependent work.

Example:
```c
cudaEventRecord(e, streamA);
cudaStreamWaitEvent(streamB, e, 0);
```
This enables **asynchronous DAG execution** on the GPU, similar to event-driven
task dependencies in CPU frameworks.

---

### Conceptual Summary
| Component        | Role                                                   | Analogy                                        |
|------------------|--------------------------------------------------------|------------------------------------------------|
| `cudaRuntime`    | Submits work (kernels, memcopies)                      | Scheduler                                      |
| `cudaStream_t`   | Ordered queue of asynchronous operations               | Task queue / execution context                 |
| `cudaEvent_t`    | Synchronization primitive between streams or with host | Future / completion token                      |
| `cublasHandle_t` | Library context bound to a specific stream             | Per-thread execution context                   |
| `cublasRuntime`  | Issues high-level math operations                      | Domain-specific async runtime (on top of CUDA) |

---

## Async Execution Model Options for our Library
### Option I: Follow the example of CUBLAS 
The library provides a handle similar to CUBLAS that exposes a `cudaStream_t`
and let's the user record events. Since our library should also work without
CUDA this would mean that we need to re-implement the stream and event logic in
using something like OpenMP tasks, or at least provide a dummy interface that
runs synchronously. Note that this would still allow the user to get maximal
performance in terms of interleaving operations.

### <s>Option II: Manage Multiple Streams for an Execution Graph</s>
If we want maximal performance without user input we would need to manage
multiple streams and run independent operations on them, this has the potential
for deadlocks and will be difficult to implement, especially since we would
also need to implement a similar model on the CPU without CUDA. This would
essentially boil down to a "task" based model in OpenMP. 

What would make this approach so difficult is that we have to figure out what
operations should be run on which stream, on the CPU side OpenMP would take
care of this issue for us.

### <s>Option III: Hide Async Operations from the User</s>
The easiest option would be if we operate on a single `cudaStream_t` that is
inaccessible to the user of the library. This would potentially waste a lot of
performance but has the potential to make the implementation much easier since
we only need to support a synchronous execution model on the CPU.

## Handler
Following option I, wrappers for the CUDAs `cudaEvent_t`, `cudaStream_t` and
`cublasHandle_t` are provided in the `handler.h` file. The semantics of the
version `details::cu::*` is equivalent to the CUDA versions with shared pointer
implementations for `cudaStream_t` and `cudaEvent_t`. If CUDA is disabled the
implementation falls back to the `details::Dummy*` versions that don't do
anything, which as far as I understand is also valid behavior for the CUDA
versions.

| `bfp` type     | CUDA type                                 |
|----------------|-------------------------------------------|
| `bfp::Event`   | wraps `cudaEvent_t`                       |
| `bfp::Stream`  | wraps `cudaStream_t`                      |
| `bfp::Handler` | wraps `cublasHandle_t` and `cudaStream_t` |

