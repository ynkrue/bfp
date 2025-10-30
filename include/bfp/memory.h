#pragma once

#include "bfp/handler.h"
#include "Scalar/Float8_E4M3.h"
#include <cassert>
#include <cstring>

#if BFP_CUDA_ENABLED
#define BFP_USED_BY_CUDA
#else
#define BFP_USED_BY_CUDA [[maybe_unused]]
#endif

#if defined(__GNUC__) || defined(__clang__)
#define BFP_UNREACHABLE() __builtin_unreachable()
#elif defined(_MSC_VER)
#define BFP_UNREACHABLE() __assume(false)
#else
#define BFP_UNREACHABLE() std::unreachable()
#endif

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
        Memory(Memory<S>&& other) noexcept: pointer(other.ptr()),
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
        Memory<T> operator=(Memory<S>&& other) noexcept
        {
            this->pointer = other.ptr();
            this->size = other.capacity();
            this->owned = other.isOnwer();
            this->type = other.memType();

            other.reset();

            assertInvariants();
            return *this;
        }

        static Memory<T> wrap(T* ptr_, size_t size, bool own, MemoryType memType = MemoryType::HOST)
        {
            Memory<T> mem;
            mem.pointer = ptr_;
            mem.size = size;
            mem.owned = own;
            mem.type = memType;

            mem.assertInvariants();
            return mem;
        }

        static Memory<T> null(MemoryType memType = MemoryType::HOST) noexcept
        {
            return wrap(nullptr, 0, false, memType);
        }

        static Memory<T> alloc(size_t size, MemoryType memType = MemoryType::HOST)
        {
            switch (memType)
            {
            case MemoryType::HOST:
            {
                // due to a bug in GCC it will give you a -Wmaybe-uninitialized
                // warning for the clearly initialized newPtr.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"
                T* newPtr = static_cast<T*>(malloc(size * sizeof(T)));
                if (!newPtr)
                    throw makeError<MemoryError>("malloc failed");
                return Memory<T>::wrap(newPtr, size, true, memType);
#pragma GCC diagnostic pop
            }
#if BFP_CUDA_ENABLED
            case MemoryType::DEVICE:
            {
                __device__ T* newPtr = nullptr;
                BFP_CUDA_CHECK(cudaMalloc(&newPtr, size * sizeof(T)));
                return wrap(newPtr, size, true, memType);
            }
#endif
            default:
                BFP_UNREACHABLE();
            }
        }

        static Memory<T> allocAsync(BFP_USED_BY_CUDA Handler& handler, size_t size, MemoryType memType = MemoryType::HOST)
        {
            switch (memType)
            {
            case MemoryType::HOST:
            {
                // due to a bug in GCC it will give you a -Wmaybe-uninitialized
                // warning for the clearly initialized newPtr.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"
                T* newPtr = static_cast<T*>(malloc(size * sizeof(T)));
                if (!newPtr)
                    throw makeError<MemoryError>("malloc failed");
                return wrap(newPtr, size, true, memType);

#pragma GCC diagnostic pop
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
            }
            BFP_UNREACHABLE();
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
                BFP_UNREACHABLE();
            }
            this->size = newSize;
        }

        void reallocAsync(BFP_USED_BY_CUDA Handler& handler, size_t newSize)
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
#endif
            default:
                BFP_UNREACHABLE();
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
                    BFP_UNREACHABLE();
                }
                reset();
            }
        }

        void freeAsync(BFP_USED_BY_CUDA Handler& handler)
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
                    BFP_UNREACHABLE();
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
                    BFP_UNREACHABLE();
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
                    BFP_UNREACHABLE();
                }
                break;
#endif
            default:
                BFP_UNREACHABLE();
            }
        }

        void copyToAsync(BFP_USED_BY_CUDA Handler& handler, const Memory<T>& mem) const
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
                    BFP_UNREACHABLE();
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
                    BFP_UNREACHABLE();
                }
                break;
#endif
            default:
                BFP_UNREACHABLE();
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

        bool isOnwer() const noexcept
        {
            return owned;
        }

        MemoryType memType() const noexcept
        {
            return type;
        }

        bool isHostAccessible() const noexcept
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
                BFP_UNREACHABLE();
            }
        }

        T& operator[](size_t idx) const
        {
            assert(isHostAccessible());
            return pointer[idx];
        }

        T* ptr() const noexcept
        {
            return pointer;
        }

        operator T*() const noexcept
        {
            return pointer;
        }

        operator void*() const noexcept
            requires(std::convertible_to<T*, void*>)
        {
            return pointer;
        }

        operator const void*() const noexcept
            requires(std::convertible_to<T*, const void*>)
        {
            return pointer;
        }

        size_t capacity() const noexcept
        {
            return size;
        }

        size_t capacityBytes() const noexcept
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

            if (pointer == nullptr)
            {
                assert(size == 0);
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
