#pragma once

#include <concepts>
#include <exception>
#include <functional>
#include <string>
#include <type_traits>
#include <utility>

#if BFP_CUDA_ENABLED
#include <cuda.h>
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <memory>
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
    /**
     * Wraper for CUDA errors
     */
    struct CudaError : public Error
    {
        cudaError_t cuError;
        virtual ~CudaError() = default;
        CudaError(cudaError_t err): cuError(err) {}
    };

    /**
     * Wraper for CUBLAS errors
     */
    struct CublasError : public Error
    {
        cublasStatus_t cublasStatus;
        virtual ~CublasError() = default;
        CublasError(cublasStatus_t status): cublasStatus(status) {}
    };
#endif
}

#if BFP_CUDA_ENABLED
/**
 * Evaluates `call` and throws a `bfp::CudaError` if the result
 * is not `cudaSuccess`.
 */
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

/**
 * Evaluates `call` and throws a `bfp::CublasError` if the result
 * is not `CUBLAS_STATUS_SUCCESS`.
 */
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
#endif

namespace bfp
{
    /**
     * Wraper for `cudaError_t` status returned by `cudaEventQuery`.
     */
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

    /**
     * Concept for Event types.
     * \details An Event type must provide:
     * - A static factory method `createWithFlags(unsigned int flags)` that returns an instance of the Event.
     * - A method `query()` that returns an `EventStatus`.
     * - A method `wait()` that blocks until the event is complete.
     * this matches the CUDA event interface.
     */
    template<typename E>
    concept EventConcept = requires(E e) {
        { E::createWithFlags(std::declval<unsigned int>()) } -> std::same_as<E>;
        { e.query() } -> std::same_as<EventStatus>;
        { e.wait() } -> std::same_as<void>;
    };

    /**
     * Concept for Stream reference types.
     * \details A StreamRef type must provide:
     * - An associated Event type `Event_t` that satisfies the EventConcept.
     * - A method template `launchHostFunc<Fn>(Fn&& f)` that launches a host function on the stream.
     * - A method `waitOnEvent(Event_t e)` that makes the stream wait on the given event.
     * - A method `record(Event_t e)` that records the event on the stream.
     * this matches the CUDA stream interface, and is designed to hold a reference to a stream (not own it).
     */
    template<typename S>
    concept StreamRefConcept = requires(S s) {
        requires EventConcept<typename S::Event_t>;
        { s.template launchHostFunc<std::function<void()>>(std::declval<std::function<void()>>) } -> std::same_as<void>;
        { s.waitOnEvent(std::declval<typename S::Event_t>()) } -> std::same_as<void>;
        { s.record(std::declval<typename S::Event_t>()) } -> std::same_as<void>;
    };

    /**
     * Concept for Handler types.
     * \details A Handler type must provide:
     * - An associated StreamRef type `StreamRef_t` that satisfies the StreamRefConcept.
     * - A method `setStream(StreamRef_t s)` that sets the stream for the handler.
     * - A method `getStream()` that returns the current stream of the handler.
     * this matches the CUBLAS handle interface (e.g., `cublasHandle_t`), and is
     * designed to hold a reference to a stream and a `cublasHandle_t` (not own them).
     */
    template<typename H>
    concept HandlerConcept = requires(H h) {
        requires StreamRefConcept<typename H::StreamRef_t>;
        { h.setStream(std::declval<typename H::StreamRef_t>()) } -> std::same_as<void>;
        { h.getStream() } -> std::same_as<typename H::StreamRef_t>;
    };

    namespace details
    {
        /**
         * Dummy implementations of Event, StreamRef, and Handler
         * for non-CUDA builds.
         */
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

        /**
         * Dummy implementations of Event, StreamRef, and Handler
         * for non-CUDA builds.
         */
        class DummyStreamRef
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
        static_assert(StreamRefConcept<DummyStreamRef>);

        /**
         * Dummy implementations of Event, StreamRef, and Handler
         * for non-CUDA builds.
         */
        class DummyHandler
        {
        private:
            DummyStreamRef stream{};

        public:
            using StreamRef_t = DummyStreamRef;

            void setStream(StreamRef_t s) { stream = std::move(s); }
            StreamRef_t getStream() { return stream; }
        };
        static_assert(HandlerConcept<DummyHandler>);

#if BFP_CUDA_ENABLED
        namespace cu
        {

            /**
             * CUDA implementation of Event
             * \details This class wraps a `cudaEvent_t` and provides
             * the required interface for the EventConcept. It **owns** the
             * underlying CUDA event and manages its lifetime using a `shared_ptr`.
             */
            class Event
            {
            private:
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
                /**
                 * Default constructor creates an event with default flags
                 */
                Event()
                {
                    cudaEvent_t e;
                    BFP_CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
                    event = EventPtr(e, CudaEventDeleter{});
                }

                /**
                 * Factory method to create an event with specific flags
                 * \param flags CUDA event creation flags
                 * \return Event instance wrapping the created CUDA event
                 */
                static Event createWithFlags(unsigned int flags)
                {
                    cudaEvent_t e;
                    BFP_CUDA_CHECK(cudaEventCreateWithFlags(&e, flags));
                    return Event(e);
                }

                /**
                 * Query the status of the event
                 * \return EventStatus indicating if the event is complete or not
                 */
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

                /**
                 * Wait for the event to complete
                 */
                void wait() const
                {
                    if (event)
                    {
                        BFP_CUDA_CHECK(cudaEventSynchronize(event.get()));
                    }
                }

                /** Conversion to raw CUDA type as required by concept */
                operator cudaEvent_t() const { return event.get(); }
            };
            static_assert(EventConcept<Event>);

            /**
             * CUDA implementation of StreamRef
             * \details This class wraps a `cudaStream_t` and provides
             * the required interface for the StreamRefConcept. It **does not own** the
             * underlying CUDA stream; it is the user's responsibility to manage
             * the stream's lifetime.
             */
            class StreamRef
            {
            private:
                cudaStream_t stream;

                // C-style callback for cudaLaunchHostFunc
                static void CUDART_CB hostFuncCallback(void* userData)
                {
                    auto* func = static_cast<std::function<void()>*>(userData);
                    (*func)();
                    delete func;
                }

            public:
                using Event_t = cu::Event;

                /** Factory method to get CUDAs default stream */
                static StreamRef defaultStream()
                {
                    return StreamRef{0}; // default stream in CUDA
                }

                /** Constructor from existing `cudaStream_t` */
                explicit StreamRef(cudaStream_t s): stream(s) {}

                /**
                 * Launch a host function on the stream, equivalent to
                 * `cudaLaunchHostFunc`.
                 * \tparam Fn Type of the function object
                 * \param f Function object to launch
                 */
                template<typename Fn>
                void launchHostFunc(Fn&& f)
                {
                    // We must heap-allocate the function object to pass it through C-API
                    auto* func_ptr = new std::function<void()>(f);
                    BFP_CUDA_CHECK(cudaLaunchHostFunc(stream, hostFuncCallback, func_ptr));
                }

                /**
                 * Make the stream wait on the given event
                 * \param e Event to wait on. This can be an event from another stream.
                 */
                void waitOnEvent(Event_t e)
                { // Pass by value (copies shared_ptr)
                    BFP_CUDA_CHECK(cudaStreamWaitEvent(stream, e, 0));
                }

                /**
                 * Record the event on the stream, wrapping `cudaEventRecord`.
                 * \param e Event to record
                 */
                void record(Event_t e)
                { // Pass by value
                    BFP_CUDA_CHECK(cudaEventRecord(e, stream));
                }

                /** Conversion to raw CUDA type as required by concept. */
                operator cudaStream_t() const { return stream; }
            };
            static_assert(StreamRefConcept<StreamRef>);

            class Handler
            {
            private:
                cublasHandle_t cublas_handle{nullptr};
                StreamRef stream = StreamRef::defaultStream();

                // Helper to sync cublas handle and stream
                void sync_handles()
                {
                    if (cublas_handle)
                    {
                        BFP_CUBLAS_CHECK(cublasSetStream(cublas_handle, stream));
                    }
                }

            public:
                using StreamRef_t = cu::StreamRef;

                /**
                 * Default constructor
                 * \details Creates a Handler with null cublas handle and CUDAs default stream.
                 */
                Handler() = default;

                /**
                 * Constructor from existing cublas handle and optional stream.
                 * \param h Existing cublas handle
                 * \param s Stream to associate with the handle (default: CUDAs default stream)
                 */
                Handler(cublasHandle_t h, StreamRef_t s = StreamRef_t::defaultStream())
                    : cublas_handle(h), stream(std::move(s))
                {
                    sync_handles();
                }

                /**
                 * Set the stream for the handler, updating the cublas handle accordingly
                 * \param s Stream to set.
                 */
                void setStream(StreamRef_t s)
                {
                    stream = std::move(s);
                    sync_handles();
                }

                /** Get the current stream of the handler. */
                StreamRef_t getStream() { return stream; }

                /** Get the underlying cublas handle. */
                cublasHandle_t getCublasHandle() { return cublas_handle; }

                /**
                 * Set the cublas handle for the handler, updating the stream in the
                 * handle accordingly.
                 * \param h cublas handle
                 */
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
    using Stream = details::cu::StreamRef;
    using Handler = details::cu::Handler;
#else
    using Event = details::DummyEvent;
    using Stream = details::DummyStreamRef;
    using Handler = details::DummyHandler;
#endif

    // Final checks on the top-level aliases
    static_assert(EventConcept<Event>);
    static_assert(StreamRefConcept<Stream>);
    static_assert(HandlerConcept<Handler>);

} // namespace bfp
