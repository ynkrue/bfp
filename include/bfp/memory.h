#pragma once

#include "bfp/handler.h"
#include "Scalar/Float8_E4M3.h"
#include <cassert>
#include <cstring>

namespace bfp
{
    enum class MemoryType
    {
        HOST,
#if BFP_CUDA_ENABLED
        DEVICE
#endif
    };

    struct MemoryError : public Error
    {
        virtual ~MemoryError() = default;
    };

    template<typename T>
    class Memory
    {
    public:
        using value_t = T;

        Memory(): pointer(nullptr),
                  size(0),
                  owned(false),
                  type(MemoryType::HOST)
        {
            assertInvariants();
        }

        template<typename S>
            requires(std::convertible_to<S*, T*>)
        Memory(const Memory<S>& other): pointer(other.ptr()),
                                        size(other.capacity()),
                                        owned(other.isOnwer()),
                                        type(other.memType())

        {
            assertInvariants();
        }

        template<typename S>
            requires(std::convertible_to<S*, T*>)
        Memory(Memory<S>&& other): pointer(other.ptr()),
                                   size(other.capacity()),
                                   owned(other.isOnwer()),
                                   type(other.memType())
        {
            assertInvariants();
            other.reset();
        }

        template<typename S>
            requires(std::convertible_to<S*, T*>)
        Memory<T> operator=(const Memory<S>& other)
        {
            this->pointer = other.ptr();
            this->size = other.capacity();
            this->owned = other.isOnwer();
            this->type = other.memType();

            assertInvariants();
            return *this;
        }

        template<typename S>
            requires(std::convertible_to<S*, T*>)
        Memory<T> operator=(Memory<S>&& other)
        {
            this->pointer = other.ptr();
            this->size = other.capacity();
            this->owned = other.isOnwer();
            this->type = other.memType();

            other.reset();

            assertInvariants();
            return *this;
        }

        static Memory<T> wrap(T* ptr, size_t size, bool own, MemoryType memType = MemoryType::HOST)
        {
            Memory<T> mem;
            mem.pointer = ptr;
            mem.size = size;
            mem.owned = own;
            mem.type = memType;

            mem.assertInvariants();
            return mem;
        }

        static Memory<T> null(MemoryType memType = MemoryType::HOST)
        {
            return wrap(nullptr, 0, false, memType);
        }

        static Memory<T> alloc(size_t size, MemoryType memType = MemoryType::HOST)
        {
            switch (memType)
            {
            case MemoryType::HOST:
            {
                T* ptr = (T*)malloc(size * sizeof(T));
                if (!ptr)
                    throw makeError<MemoryError>("malloc failed");
                return wrap(ptr, size, true, memType);
            }
#if BFP_CUDA_ENABLED
            case MemoryType::DEVICE:
            {
                __device__ T* ptr;
                BFP_CUDA_CHECK(cudaMalloc(&ptr, size * sizeof(T)));
                return wrap(ptr, size, true, memType);
            }
#endif
            default:
                std::unreachable();
            }
        }

        static Memory<T> allocAsync(Handler& handler, size_t size, MemoryType memType = MemoryType::HOST)
        {
            switch (memType)
            {
            case MemoryType::HOST:
            {
                T* ptr = (T*)malloc(size * sizeof(T));
                if (!ptr)
                    throw makeError<MemoryError>("malloc failed");
                return wrap(ptr, size, true, memType);
            }
#if BFP_CUDA_ENABLED
            case MemoryType::DEVICE:
            {
                __device__ T* ptr;
                BFP_CUDA_CHECK(cudaMallocAsync(&ptr, size * sizeof(T),
                                               handler.getStream()));
                return wrap(ptr, size, true, memType);
            }
#endif
            default:
                std::unreachable();
            }
        }

        void realloc(size_t newSize)
            requires(!std::is_const_v<T>)
        {
            assertInvariants();
            assert(isOnwer());
            switch (memType())
            {
            case MemoryType::HOST:
            {
                T* newMem = (T*)::realloc(pointer, sizeof(T) * newSize);
                if (!newMem)
                    throw makeError<MemoryError>("realloc failed");
                pointer = newMem;
                break;
            }
#if BFP_CUDA_ENABLED
            case MemoryType::DEVICE:
            {
                __device__ T* newMem;
                BFP_CUDA_CHECK(
                    cudaMalloc(&newMem, sizeof(T) * newSize));
                BFP_CUDA_CHECK(
                    cudaMemcpy(newMem, pointer, capacityBytes(),
                               cudaMemcpyDeviceToDevice));
                BFP_CUDA_CHECK(cudaFree(pointer));
                pointer = newMem;
                break;
            }
#endif
            default:
                std::unreachable();
            }
            this->size = newSize;
        }

        void reallocAsync(Handler& handler, size_t newSize)
            requires(!std::is_const_v<T>)
        {
            assert(newSize > 0 || pointer == nullptr);
            assert(isOnwer());
            switch (memType())
            {
            case MemoryType::HOST:
            {
                T* newMem = (T*)::realloc(pointer, sizeof(T) * newSize);
                if (!newMem)
                    throw makeError<MemoryError>("realloc failed");
                pointer = newMem;
                break;
            }
#if BFP_CUDA_ENABLED
            case MemoryType::DEVICE:
            {
                __device__ T* newMem;
                BFP_CUDA_CHECK(
                    cudaMallocAsync(&newMem, sizeof(T) * newSize,
                                    handler.getStream()));
                BFP_CUDA_CHECK(
                    cudaMemcpyAsync(newMem, pointer, capacityBytes(),
                                    cudaMemcpyDeviceToDevice,
                                    handler.getStream()));
                BFP_CUDA_CHECK(
                    cudaFreeAsync(pointer,
                                  handler.getStream()));
                pointer = newMem;
                break;
            }
            default:
                std::unreachable();
#endif
            }
            this->size = newSize;
        }

        void free()
            requires(!std::is_const_v<T>)
        {
            if (owned)
            {
                switch (memType())
                {
                case MemoryType::HOST:
                    ::free(pointer);
                    break;
#if BFP_CUDA_ENABLED
                case MemoryType::DEVICE:
                    BFP_CUDA_CHECK(
                        cudaFree(pointer));
                    break;
#endif
                default:
                    std::unreachable();
                }
                reset();
            }
        }

        void freeAsync(Handler& handler)
            requires(!std::is_const_v<T>)
        {
            if (owned)
            {
                switch (memType())
                {
                case MemoryType::HOST:
                    ::free(pointer);
                    break;
#if BFP_CUDA_ENABLED
                case MemoryType::DEVICE:
                    BFP_CUDA_CHECK(
                        cudaFreeAsync(pointer, handler.getStream()));
                    break;
#endif
                default:
                    std::unreachable();
                }
                reset();
            }
        }

        void reset()
        {
            pointer = nullptr;
            owned = false;
            size = 0;

            assertInvariants();
        }

        void copyTo(const Memory<T>& mem) const
            requires(!std::is_const_v<T>)
        {
            assert(mem.capacity() >= capacity());
            switch (type)
            {
            case MemoryType::HOST:
                switch (mem.type)
                {
                case MemoryType::HOST:
                    memcpy(mem, pointer, capacityBytes());
                    break;
#if BFP_CUDA_ENABLED
                case MemoryType::DEVICE:
                    BFP_CUDA_CHECK(
                        cudaMemcpy(mem, pointer, capacityBytes(),
                                   cudaMemcpyHostToDevice));
                    break;
#endif
                default:
                    std::unreachable();
                }
                break;
#if BFP_CUDA_ENABLED
            case MemoryType::DEVICE:
                switch (mem.type)
                {
                case MemoryType::HOST:
                    BFP_CUDA_CHECK(
                        cudaMemcpy(mem, pointer, capacityBytes(),
                                   cudaMemcpyDeviceToHost));
                    break;
                case MemoryType::DEVICE:
                    BFP_CUDA_CHECK(
                        cudaMemcpy(mem, pointer, capacityBytes(),
                                   cudaMemcpyDeviceToDevice));
                    break;
                default:
                    std::unreachable();
                }
                break;
#endif
            default:
                std::unreachable();
            }
        }

        void copyToAsync(Handler& handler, const Memory<T>& mem) const
            requires(!std::is_const_v<T>)
        {
            assert(mem.capacity() >= capacity());
            switch (type)
            {
            case MemoryType::HOST:
                switch (mem.type)
                {
#if BFP_CUDA_ENABLED
                case MemoryType::HOST:
                    BFP_CUDA_CHECK(
                        cudaMemcpyAsync(mem, pointer, capacityBytes(),
                                        cudaMemcpyHostToHost,
                                        handler.getStream()));
                    break;
                case MemoryType::DEVICE:
                    BFP_CUDA_CHECK(
                        cudaMemcpyAsync(mem, pointer, capacityBytes(),
                                        cudaMemcpyHostToDevice,
                                        handler.getStream()));
                    break;
#else
                case MemoryType::HOST:
                    memcpy(mem, pointer, capacityBytes());
                    break;
#endif
                default:
                    std::unreachable();
                }
                break;
#if BFP_CUDA_ENABLED
            case MemoryType::DEVICE:
                switch (mem.type)
                {
                case MemoryType::HOST:
                    BFP_CUDA_CHECK(
                        cudaMemcpyAsync(mem, pointer, capacityBytes(),
                                        cudaMemcpyDeviceToHost,
                                        handler.getStream()));
                    break;
                case MemoryType::DEVICE:
                    BFP_CUDA_CHECK(
                        cudaMemcpyAsync(mem, pointer, capacityBytes(),
                                        cudaMemcpyDeviceToDevice,
                                        handler.getStream()));
                    break;
                default:
                    std::unreachable();
                }
                break;
#endif
            default:
                std::unreachable();
            }
        }

        void moveOwnershipTo(Memory<T>& mem)
        {
            assert(isOnwer());
            mem = wrap(pointer, capacity(), true, type);
            this->owned = false;
        }

        Memory<T> dropOwnership()
        {
            Memory<T> mem;
            moveOwnershipTo(mem);
            return mem;
        }

        Memory<T> makeAlias(size_t offset, size_t size) const
        {
            assert(offset + size < capacity());
            return wrap(pointer + offset, size, false, type);
        }

        Memory<const T> makeConstAlias(size_t offset, size_t size) const
        {
            assert(offset + size < capacity());
            return wrap(pointer + offset, size, false, type);
        }

        bool isOnwer() const
        {
            return owned;
        }

        MemoryType memType() const
        {
            return type;
        }

        bool isHostAccessible() const
        {
            switch (memType())
            {
            case MemoryType::HOST:
                return true;
#if BFP_CUDA_ENABLED
            case MemoryType::DEVICE:
                return false;
#endif
            default:
                std::unreachable();
            }
        }

        T& operator[](size_t idx) const
        {
            assert(isHostAccessible());
            return pointer[idx];
        }

        T* ptr() const
        {
            return pointer;
        }

        operator T*() const
        {
            return pointer;
        }

        operator void*() const
            requires(std::convertible_to<T*, void*>)
        {
            return pointer;
        }

        operator const void*() const
            requires(std::convertible_to<T*, const void*>)
        {
            return pointer;
        }

        size_t capacity() const
        {
            return size;
        }

        size_t capacityBytes() const
        {
            return sizeof(T) * size;
        }

    private:
        void assertInvariants() const
        {
            if (pointer != nullptr)
            {
                assert(size > 0);
            }
        }

        T* pointer;
        size_t size;
        bool owned;
        MemoryType type;
    };

    // Declare common types for faster compilation
    extern template class Memory<double>;
    extern template class Memory<float>;
    extern template class Memory<size_t>;
    extern template class Memory<Float8_E4M3>;

    extern template class Memory<const double>;
    extern template class Memory<const float>;
    extern template class Memory<const size_t>;
    extern template class Memory<const Float8_E4M3>;
}
