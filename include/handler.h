#pragma once

#include <functional>
#ifdef BFP_CUDA_ENABLED
#include <cuda.h>
#include <cublas_v2.h>
#include <cuda_runtime.h>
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
#ifdef BFP_CUDA_ENABLED
        requires std::convertible_to<E, cudaEvent_t>;
#endif
    };

    template<typename S>
    concept StreamConcept = requires(S s) {
        requires EventConcept<typename S::Event>;
        { s.template launchHostFunc<std::function<void()>>(std::declval<std::function<void()>>) } -> std::same_as<void>;
        { s.waitOnEvent(std::declval<typename S::Event>()) } -> std::same_as<void>;
        { s.record(std::declval<typename S::Event>()) } -> std::same_as<void>;
#ifdef BFP_CUDA_ENABLED
        requires std::convertible_to<S, cudaStream_t>;
#endif
    };

    template<typename H>
    concept HandlerConcept = requires(H h) {
        requires StreamConcept<typename H::Stream>;
        { h.setStream(std::declval<typename H::Stream>()) } -> std::same_as<void>;
        { h.getStream() } -> std::same_as<typename H::Stream>;
#ifdef BFP_CUDA_ENABLED
        { h.getCublasHandle() } -> std::same_as<cublasHandle_t>;
        { h.setCublasHandle(std::declval<cublasHandle_t>()) } -> std::same_as<void>;
#endif
    };

    namespace details
    {
        class DummyEvent;
        static_assert(EventConcept<DummyEvent>);

        class DummyStream;
        static_assert(StreamConcept<DummyStream>);

        class DummyHandle;
        static_assert(HandlerConcept<DummyHandle>);

#ifdef BFP_CUDA_ENABLED
        namespace cu
        {
            class Event;
            static_assert(EventConcept<Event>);

            class Stream;
            static_assert(StreamConcept<Stream>);

            class Handle;
            static_assert(HandlerConcept<Handle>);
        }
#endif
    }

#ifdef BFP_CUDA_ENABLED
    using Event = details::cu::Event;
    using Stream = details::cu::Stream;
    using Handle = details::cu::Handle;
#else
    using Event = details::DummyHandle;
    using Stream = details::DummyHandle;
    using Handle = details::DummyHandle;
#endif

    static_assert(EventConcept<Event>);
    static_assert(StreamConcept<Stream>);
    static_assert(HandlerConcept<Handle>);
}
