#pragma once

#include <functional>
#include <memory>      // For std::shared_ptr
#include <utility>     // For std::move
#include <type_traits> // For std::remove_pointer_t

#ifdef BFP_CUDA_ENABLED
#include <cuda.h>
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cstdio>  // For error reporting
#include <cstdlib> // For std::abort

// --- CUDA/cuBLAS Error Checking Macros ---
#define BFP_CUDA_CHECK(call)                                                                                \
    do                                                                                                      \
    {                                                                                                       \
        cudaError_t err = (call);                                                                           \
        if (err != cudaSuccess)                                                                             \
        {                                                                                                   \
            fprintf(stderr, "BFP CUDA Error at %s:%d - %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            std::abort();                                                                                   \
        }                                                                                                   \
    } while (0)

#define BFP_CUBLAS_CHECK(call)                                                                      \
    do                                                                                              \
    {                                                                                               \
        cublasStatus_t status = (call);                                                             \
        if (status != CUBLAS_STATUS_SUCCESS)                                                        \
        {                                                                                           \
            fprintf(stderr, "BFP cuBLAS Error at %s:%d - Status %d\n", __FILE__, __LINE__, status); \
            std::abort();                                                                           \
        }                                                                                           \
    } while (0)
// --- End Error Checking ---

#endif

namespace bfp
{
    enum EventStatus
    {
#ifdef BFP_CUDA_ENABLED
        NOT_READY = CUDA_ERROR_NOT_READY,
        SUCCESS = CUDA_SUCCESS
#else
        NOT_READY = 600,
        SUCCESS = 0
#endif
    };

    template<typename E>
    concept EventConcept = requires(E e) {
        { E::createWithFlags(std::declval<unsigned int>()) } -> std::same_as<E>;
        { e.query() } -> std::same_as<EventStatus>;
        { e.wait() } -> std::same_as<void>;
    };

    template<typename S>
    concept StreamConcept = requires(S s) {
        requires EventConcept<typename S::Event>;
        { s.template launchHostFunc<std::function<void()>>(std::declval<std::function<void()>>) } -> std::same_as<void>;
        { s.waitOnEvent(std::declval<typename S::Event>()) } -> std::same_as<void>;
        { s.record(std::declval<typename S::Event>()) } -> std::same_as<void>;
    };

    template<typename H>
    concept HandlerConcept = requires(H h) {
        requires StreamConcept<typename H::Stream>;
        { h.setStream(std::declval<typename H::Stream>()) } -> std::same_as<void>;
        { h.getStream() } -> std::same_as<typename H::Stream>;
    };

    namespace details
    {
        // --- Dummy Implementations (CPU) ---

        class DummyEvent
        {
        public:
            static DummyEvent createWithFlags(unsigned int /*flags*/)
            {
                return DummyEvent{};
            }
            EventStatus query() { return EventStatus::SUCCESS; }
            void wait() { /* Do nothing, synchronous */ }
        };
        static_assert(EventConcept<DummyEvent>);

        class DummyStream
        {
        public:
            using Event = DummyEvent;

            template<typename T> // T is a dummy param to match the concept
            void launchHostFunc(std::function<void()> f)
            {
                f(); // Just execute synchronously
            }
            void waitOnEvent(Event /*e*/) { /* Do nothing */ }
            void record(Event /*e*/) { /* Do nothing */ }
        };
        static_assert(StreamConcept<DummyStream>);

        class DummyHandle
        {
        private:
            DummyStream stream_{};

        public:
            using Stream = DummyStream;

            void setStream(Stream s) { stream_ = std::move(s); }
            Stream getStream() { return stream_; }
        };
        static_assert(HandlerConcept<DummyHandle>);

#ifdef BFP_CUDA_ENABLED
        namespace cu
        {
            // --- CUDA Implementations ---

            class Event
            {
            private:
                // Custom deleter for CUDA event
                struct CudaEventDeleter
                {
                    void operator()(cudaEvent_t e) const
                    {
                        if (e)
                        {
                            BFP_CUDA_CHECK(cudaEventDestroy(e));
                        }
                    }
                };
                using EventPtr = std::shared_ptr<std::remove_pointer_t<cudaEvent_t>>;
                EventPtr event_;

                // Private constructor for shared_ptr
                explicit Event(EventPtr e): event_(std::move(e)) {}
                explicit Event(cudaEvent_t e): event_(e, CudaEventDeleter{}) {}

            public:
                // Default constructor creates a standard event
                Event()
                {
                    cudaEvent_t e;
                    BFP_CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
                    event_ = EventPtr(e, CudaEventDeleter{});
                }

                // Factory as required by concept
                static Event createWithFlags(unsigned int flags)
                {
                    cudaEvent_t e;
                    BFP_CUDA_CHECK(cudaEventCreateWithFlags(&e, flags));
                    return Event(e);
                }

                // Copy/Move are handled by shared_ptr

                EventStatus query() const
                {
                    if (!event_)
                        return EventStatus::SUCCESS; // A null event is "complete"
                    cudaError_t status = cudaEventQuery(event_.get());
                    if (status == cudaErrorNotReady)
                        return EventStatus::NOT_READY;
                    BFP_CUDA_CHECK(status); // Check for other errors
                    return EventStatus::SUCCESS;
                }

                void wait() const
                {
                    if (event_)
                    {
                        BFP_CUDA_CHECK(cudaEventSynchronize(event_.get()));
                    }
                }

                // Conversion to raw CUDA type as required by concept
                operator cudaEvent_t() const { return event_.get(); }
            };
            static_assert(EventConcept<Event>);

            class Stream
            {
            private:
                // Custom deleter for CUDA stream
                struct CudaStreamDeleter
                {
                    void operator()(cudaStream_t s) const
                    {
                        if (s)
                        {
                            BFP_CUDA_CHECK(cudaStreamDestroy(s));
                        }
                    }
                };
                using StreamPtr = std::shared_ptr<std::remove_pointer_t<cudaStream_t>>;
                StreamPtr stream_;

                // Private constructor for shared_ptr
                explicit Stream(StreamPtr s): stream_(std::move(s)) {}
                explicit Stream(cudaStream_t s): stream_(s, CudaStreamDeleter{}) {}

                // C-style callback for cudaLaunchHostFunc
                static void CUDART_CB hostFuncCallback(void* userData)
                {
                    auto* func = static_cast<std::function<void()>*>(userData);
                    (*func)();
                    delete func;
                }

            public:
                using Event = cu::Event;

                // Default constructor creates a new stream
                Stream()
                {
                    cudaStream_t s;
                    BFP_CUDA_CHECK(cudaStreamCreate(&s));
                    stream_ = StreamPtr(s, CudaStreamDeleter{});
                }

                // Copy/Move are handled by shared_ptr

                template<typename Fn> // T is dummy param to match concept
                void launchHostFunc(Fn&& f)
                {
                    // We must heap-allocate the function object to pass it through C-API
                    auto* func_ptr = new std::function<void()>(f);
                    BFP_CUDA_CHECK(cudaLaunchHostFunc(stream_.get(), hostFuncCallback, func_ptr));
                }

                void waitOnEvent(Event e)
                { // Pass by value (copies shared_ptr)
                    BFP_CUDA_CHECK(cudaStreamWaitEvent(stream_.get(), e, 0));
                }

                void record(Event e)
                { // Pass by value
                    BFP_CUDA_CHECK(cudaEventRecord(e, stream_.get()));
                }

                // Conversion to raw CUDA type as required by concept
                operator cudaStream_t() const { return stream_.get(); }
            };
            static_assert(StreamConcept<Stream>);

            class Handle
            {
            private:
                cublasHandle_t cublas_handle_{nullptr};
                Stream stream_{}; // Owns a stream wrapper

                // Helper to sync cublas handle and stream
                void sync_handles()
                {
                    if (cublas_handle_ && stream_)
                    {
                        BFP_CUBLAS_CHECK(cublasSetStream(cublas_handle_, stream_));
                    }
                }

            public:
                using Stream = cu::Stream;

                // Default constructor: user must set handles
                Handle() = default;

                // Convenience constructor
                Handle(cublasHandle_t h, Stream s)
                    : cublas_handle_(h), stream_(std::move(s))
                {
                    sync_handles();
                }

                void setStream(Stream s)
                {
                    stream_ = std::move(s);
                    sync_handles();
                }

                Stream getStream() { return stream_; } // Returns a copy of the wrapper

                cublasHandle_t getCublasHandle() { return cublas_handle_; }

                void setCublasHandle(cublasHandle_t h)
                {
                    cublas_handle_ = h;
                    sync_handles();
                }
            };
            static_assert(HandlerConcept<Handle>);
        }
#endif
    } // namespace details

    // --- Top-Level Type Aliases ---

#ifdef BFP_CUDA_ENABLED
    using Event = details::cu::Event;
    using Stream = details::cu::Stream;
    using Handle = details::cu::Handle;
#else
    // Note: Your original header had a typo, aliasing to DummyHandle.
    // It should be DummyEvent, DummyStream, and DummyHandle.
    using Event = details::DummyEvent;
    using Stream = details::DummyStream;
    using Handle = details::DummyHandle;
#endif

    // Final checks on the top-level aliases
    static_assert(EventConcept<Event>);
    static_assert(StreamConcept<Stream>);
    static_assert(HandlerConcept<Handle>);

} // namespace bfp
