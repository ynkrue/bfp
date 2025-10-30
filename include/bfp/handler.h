#pragma once

#include <functional>
#include <utility>     // For std::move
#include <type_traits> // For std::remove_pointer_t

#if BFP_CUDA_ENABLED
#include <cuda.h>
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <exception> // For error reporting
#include <memory>    // For std::shared_ptr
#endif

namespace bfp
{
    /**
     * Base class for all errors.
     * \details Use the makeError<T> function to create errors
     */
    class Error : public std::exception
    {
    public:
        std::string errorMessage = "Unknown error";

        virtual ~Error() = default;
        const char* what() const noexcept override
        {
            return errorMessage.c_str();
        }
    };

    /**
     * Create an error of type T with a given message
     * \tparam T Type of error to create, must be derived from Error.
     * \tparam Args Types of arguments to pass to the constructor of T.
     * \param message Error message.
     * \param args Arguments to pass to the constructor of T.
     * \return Instance of T with the given message.
     */
    template<typename T, typename... Args>
    T makeError(const std::string& message, Args... args)
        requires(std::is_base_of_v<Error, T>)
    {
        T err(std::forward<Args>(args)...);
        err.errorMessage = message;
        return err;
    }

#if BFP_CUDA_ENABLED
    struct CudaError : public Error
    {
        cudaError_t cuError;
        virtual ~CudaError() = default;
        CudaError(cudaError_t err): cuError(err) {}
    };

    struct CublasError : public Error
    {
        cublasStatus_t cublasStatus;
        virtual ~CublasError() = default;
        CublasError(cublasStatus_t status): cublasStatus(status) {}
    };
#endif
}

#if BFP_CUDA_ENABLED
// --- CUDA/cuBLAS Error Checking Macros ---
#define BFP_CUDA_CHECK(call)                                                                            \
    do                                                                                                  \
    {                                                                                                   \
        cudaError_t err = (call);                                                                       \
        if (err != cudaSuccess)                                                                         \
        {                                                                                               \
            throw bfp::makeError<bfp::CudaError>(                                                       \
                "BFP CUDA Error at " + std::string(__FILE__) + ":" + std::to_string(__LINE__) + " - " + \
                    std::string(cudaGetErrorString(err)),                                               \
                err);                                                                                   \
        }                                                                                               \
    } while (0)

#define BFP_CUBLAS_CHECK(call)                                                                   \
    do                                                                                           \
    {                                                                                            \
        cublasStatus_t status = (call);                                                          \
        if (status != CUBLAS_STATUS_SUCCESS)                                                     \
        {                                                                                        \
            throw bfp::makeError<bfp::CublasError>(                                              \
                "BFP cuBLAS Error at " + std::string(__FILE__) + ":" + std::to_string(__LINE__), \
                status);                                                                         \
        }                                                                                        \
    } while (0)
// --- End Error Checking ---

#endif

namespace bfp
{
    enum EventStatus
    {
#if BFP_CUDA_ENABLED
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
        requires EventConcept<typename S::Event_t>;
        { s.template launchHostFunc<std::function<void()>>(std::declval<std::function<void()>>) } -> std::same_as<void>;
        { s.waitOnEvent(std::declval<typename S::Event_t>()) } -> std::same_as<void>;
        { s.record(std::declval<typename S::Event_t>()) } -> std::same_as<void>;
    };

    template<typename H>
    concept HandlerConcept = requires(H h) {
        requires StreamConcept<typename H::Stream_t>;
        { h.setStream(std::declval<typename H::Stream_t>()) } -> std::same_as<void>;
        { h.getStream() } -> std::same_as<typename H::Stream_t>;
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
            using Event_t = DummyEvent;

            template<typename T> // T is a dummy param to match the concept
            void launchHostFunc(std::function<void()> f)
            {
                f(); // Just execute synchronously
            }
            void waitOnEvent(Event_t /*e*/) { /* Do nothing */ }
            void record(Event_t /*e*/) { /* Do nothing */ }
        };
        static_assert(StreamConcept<DummyStream>);

        class DummyHandle
        {
        private:
            DummyStream stream{};

        public:
            using Stream_t = DummyStream;

            void setStream(Stream_t s) { stream = std::move(s); }
            Stream_t getStream() { return stream; }
        };
        static_assert(HandlerConcept<DummyHandle>);

#if BFP_CUDA_ENABLED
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
                EventPtr event;

                // Private constructor for shared_ptr
                explicit Event(EventPtr e): event(std::move(e)) {}
                explicit Event(cudaEvent_t e): event(e, CudaEventDeleter{}) {}

            public:
                // Default constructor creates a standard event
                Event()
                {
                    cudaEvent_t e;
                    BFP_CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
                    event = EventPtr(e, CudaEventDeleter{});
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
                    if (!event)
                        return EventStatus::SUCCESS; // A null event is "complete"
                    cudaError_t status = cudaEventQuery(event.get());
                    if (status == cudaErrorNotReady)
                        return EventStatus::NOT_READY;
                    BFP_CUDA_CHECK(status); // Check for other errors
                    return EventStatus::SUCCESS;
                }

                void wait() const
                {
                    if (event)
                    {
                        BFP_CUDA_CHECK(cudaEventSynchronize(event.get()));
                    }
                }

                // Conversion to raw CUDA type as required by concept
                operator cudaEvent_t() const { return event.get(); }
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
                StreamPtr stream;

                // Private constructor for shared_ptr
                explicit Stream(StreamPtr s): stream(std::move(s)) {}
                explicit Stream(cudaStream_t s): stream(s, CudaStreamDeleter{}) {}

                // C-style callback for cudaLaunchHostFunc
                static void CUDART_CB hostFuncCallback(void* userData)
                {
                    auto* func = static_cast<std::function<void()>*>(userData);
                    (*func)();
                    delete func;
                }

            public:
                using Event_t = cu::Event;

                // Default constructor creates a new stream
                Stream()
                {
                    cudaStream_t s;
                    BFP_CUDA_CHECK(cudaStreamCreate(&s));
                    stream = StreamPtr(s, CudaStreamDeleter{});
                }

                // Copy/Move are handled by shared_ptr

                template<typename Fn> // T is dummy param to match concept
                void launchHostFunc(Fn&& f)
                {
                    // We must heap-allocate the function object to pass it through C-API
                    auto* func_ptr = new std::function<void()>(f);
                    BFP_CUDA_CHECK(cudaLaunchHostFunc(stream.get(), hostFuncCallback, func_ptr));
                }

                void waitOnEvent(Event_t e)
                { // Pass by value (copies shared_ptr)
                    BFP_CUDA_CHECK(cudaStreamWaitEvent(stream.get(), e, 0));
                }

                void record(Event_t e)
                { // Pass by value
                    BFP_CUDA_CHECK(cudaEventRecord(e, stream.get()));
                }

                // Conversion to raw CUDA type as required by concept
                operator cudaStream_t() const { return stream.get(); }
            };
            static_assert(StreamConcept<Stream>);

            class Handler
            {
            private:
                cublasHandle_t cublas_handle{nullptr};
                Stream stream{}; // Owns a stream wrapper

                // Helper to sync cublas handle and stream
                void sync_handles()
                {
                    if (cublas_handle && stream)
                    {
                        BFP_CUBLAS_CHECK(cublasSetStream(cublas_handle, stream));
                    }
                }

            public:
                using Stream_t = cu::Stream;

                // Default constructor: user must set handles
                Handler() = default;

                // Convenience constructor
                Handler(cublasHandle_t h, Stream_t s)
                    : cublas_handle(h), stream(std::move(s))
                {
                    sync_handles();
                }

                void setStream(Stream_t s)
                {
                    stream = std::move(s);
                    sync_handles();
                }

                Stream_t getStream() { return stream; } // Returns a copy of the wrapper

                cublasHandle_t getCublasHandle() { return cublas_handle; }

                void setCublasHandle(cublasHandle_t h)
                {
                    cublas_handle = h;
                    sync_handles();
                }
            };
            static_assert(HandlerConcept<Handler>);
        }
#endif
    } // namespace details

    // --- Top-Level Type Aliases ---

#if BFP_CUDA_ENABLED
    using Event = details::cu::Event;
    using Stream = details::cu::Stream;
    using Handler = details::cu::Handler;
#else
    using Event = details::DummyEvent;
    using Stream = details::DummyStream;
    using Handler = details::DummyHandle;
#endif

    // Final checks on the top-level aliases
    static_assert(EventConcept<Event>);
    static_assert(StreamConcept<Stream>);
    static_assert(HandlerConcept<Handler>);

} // namespace bfp
