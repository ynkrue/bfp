#pragma once

#include "bfp/Handler.h"
#include "bfp/Types.h"
#include "bfp/scalar/Float8_E4M3.h"

#include <cassert>
#include <concepts>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <ostream>
#include <type_traits>
#include <iomanip>

/** Handle -Wunused-parameter warning when CUDA is disabled */
#if BFP_CUDA_ENABLED
#define BFP_USED_BY_CUDA
#else
#define BFP_USED_BY_CUDA [[maybe_unused]]
#endif

/** Indicate unreachable code to the compiler for optimization */
#if defined(__GNUC__) || defined(__clang__)
#define BFP_UNREACHABLE() __builtin_unreachable()
#elif defined(_MSC_VER)
#define BFP_UNREACHABLE() __assume(false)
#else
#define BFP_UNREACHABLE() std::unreachable()
#endif

namespace bfp
{
    /** Memory types supported by `Memory<T>` */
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

    /**
     * \brief A class that provides a unified interface for managing memory
     *      across different memory types (e.g., host and device).
     * \tparam T The type of elements stored in the memory.
     * \details This class provides a C-style interface for memory management,
     *      with support for *user managed* ownership semantics. It allows for
     *      allocation, deallocation, copying, and resizing of memory blocks. It also
     *      supports asynchronous operations when used with a `Handler` for CUDA
     *      streams. A valid `Memory<T>` object always has a capacity of **at least 1**,
     *      if the pointer stored is `nullptr` then the capacity is **always 0**.
     */
    template<typename T>
    class Memory
    {
    public:
        using value_t = T;
        using size_type = bfp::size_t;

        /**
         * Default Constructor
         * \details Creates an empty `Memory<T>` that is not owned with
         *      type `HOST`.
         */
        Memory(): pointer(nullptr),
                  size(0),
                  owned(false),
                  type(MemoryType::HOST)
        {
            assertInvariants();
        }

        /**
         * This constructor doesn't really have a use without introducing errors.
         * Use Memory<T>::makeAlias to create aliasing Memory objects
         */
        Memory(const Memory<T>& other) = delete;

        /**
         * Move Constructor
         * \tparam S The type of elements stored in the other memory.
         * \param other The other `Memory<S>` to move from.
         * \details This constructor creates a new `Memory<T>` object by
         *     transferring ownership of the underlying memory from the `other`
         *     object to the new object. After the move, the `other` object is
         *     reset to the null state with `reset()`.
         */
        template<typename S>
            requires(std::convertible_to<S*, T*>)
        Memory(Memory<S>&& other) noexcept: pointer(other.ptr()),
                                            size(other.capacity()),
                                            owned(other.isOwner()),
                                            type(other.memType())
        {
            assertInvariants();
            other.reset();
        }

        /**
         * This operator doesn't really have a use without introducing errors.\n
         * Use Memory<T>::makeAlias to create aliasing Memory objects
         */
        Memory<T>& operator=(const Memory<T>& other) = delete;

        /**
         * Destructor
         * \throws Assert if the `Memory<T>` is an owner and the memory
         *     is not null, indicating a memory leak, since a free resets
         *     the memory to null.
         */
        ~Memory()
        {
            if (isOwner())
                assert(isNull() && "memory leak, owner didn't free it's memory");
        }

        /**
         * Move Assignment Operator
         * \tparam S The type of elements stored in the other memory.
         * \param other The other `Memory<S>` to move from.
         * \return A reference to the current `Memory<T>` object.
         * \details This operator assigns the current `Memory<T>` object by
         *     transferring ownership of the underlying memory from the `other`
         *     object to the current object. After the move, the `other` object is
         *     reset to the null state with `reset()`.
         * \warning This doesn't free any previously owned memory.
         */
        template<typename S>
            requires(std::convertible_to<S*, T*>)
        Memory<T>& operator=(Memory<S>&& other) noexcept
        {
            assert(!isOwner() && "Move assignment operator does not free previously owned memory");

            this->pointer = other.ptr();
            this->size = other.capacity();
            this->owned = other.isOwner();
            this->type = other.memType();

            other.reset();

            assertInvariants();
            return *this;
        }

        /**
         * \brief Reinterpret the memory as a different type.
         * \tparam S The new type to reinterpret the memory as.
         * \return A `Memory<S>` object that reinterprets the current memory.
         * \throws Assert if the current memory size is not a multiple offset
         *   of the size of the new type `S`.
         * \details This method creates a new `Memory<S>` object that acts as
         *    a reinterpretation of the current `Memory<T>` object. The new object
         *    shares the same underlying memory pointer, size (in bytes) and
         *    memory type as the current object, but treats the memory as if it
         *    were of type `S`. The size of the new memory block is calculated
         *    by dividing the size (in bytes) of the current memory block by
         *    the size of type `S`. The returned `Memory<S>` object does not own
         *    the memory.
         */
        template<typename S>
        Memory<S> reinterpretAlias() const
        {
            assert(capacityBytes() % sizeof(S) == 0);
            S* pointer = reinterpret_cast<S*>(ptr());
            return Memory<S>::wrap(pointer, capacityBytes() / sizeof(S), false, memType());
        }

        /**
         * \brief Reinterpret the memory as a different type, transferring ownership.
         * \tparam S The new type to reinterpret the memory as.
         * \return A `Memory<S>` object that reinterprets the current memory.
         * \throws Assert if the current memory size is not a multiple offset
         *    of the size of the new type `S`, or if the current `Memory<T>` does not own the memory.
         * \details This method creates a new `Memory<S>` object that acts as
         *    a reinterpretation of the current `Memory<T>` object, transferring ownership
         *    of the underlying memory to the new object. The new object shares the same
         *    underlying memory pointer, size (in bytes) and memory type as the current object,
         *    but treats the memory as if it were of type `S`. The size of the new memory block is calculated
         *    by dividing the size (in bytes) of the current memory block by
         *    the size of type `S`. After the operation, the current `Memory<T>` object is reset to the null state
         *    using `reset()`.
         */
        template<typename S>
        Memory<S> reinterpretMove()
        {
            assert(isOwner());
            assert(capacityBytes() % sizeof(S) == 0);

            S* pointer = reinterpret_cast<S*>(ptr());
            Memory<S> newMem = Memory<S>::wrap(pointer, capacityBytes() / sizeof(S), true, memType());

            reset();

            return newMem;
        }

        /**
         * \brief Create a `Memory<T>` that wraps an existing pointer.
         * \param ptr_ The pointer to the existing memory.
         * \param size The number of elements in the memory.
         * \param own Whether the `Memory<T>` should take ownership of the memory.
         * \param memType The type of memory (default is `HOST`).
         * \return A `Memory<T>` object that wraps the existing pointer.
         * \details This static method creates a `Memory<T>` object that wraps
         *     an existing pointer. The `own` parameter determines whether the
         *     `Memory<T>` object takes ownership of the memory, meaning it will
         *     be responsible for freeing it when `free()` is called. If `own` is
         *     set to `false`, the caller is responsible for managing the memory's
         *     lifetime.
         * \warning The inputs should be constistent with the invariants of `Memory<T>`,
         *     i.e. if `ptr_` is `nullptr` then `size` should be `0`, and if `ptr_` is
         *     not `nullptr` then `size` should be greater than `0`.
         */
        static Memory<T> wrap(T* ptr_, size_type size, bool own, MemoryType memType = MemoryType::HOST)
        {
            Memory<T> mem;
            mem.pointer = ptr_;
            mem.size = size;
            mem.owned = own;
            mem.type = memType;

            mem.assertInvariants();
            return mem;
        }

        /**
         * \brief Create a null `Memory<T>` object.
         * \param memType The type of memory (default is `HOST`).
         * \return A null `Memory<T>` object.
         * \details This static method creates a `Memory<T>` object that
         *     represents a null memory block. The pointer is set to `nullptr`,
         *     the size is set to `0`, and the ownership is set to `false`.
         */
        static Memory<T> null(MemoryType memType = MemoryType::HOST) noexcept
        {
            return wrap(nullptr, 0, false, memType);
        }

        /**
         * \brief Allocate a new memory block.
         * \param size The number of elements to allocate.
         * \param memType The type of memory (default is `HOST`).
         * \return A `Memory<T>` object that owns the newly allocated memory.
         * \throws MemoryError if the `malloc` call fails, or a `CudaError` if
         *    CUDA memory allocation fails.
         * \details This static method allocates a new memory block of the
         *    specified size and type. The returned `Memory<T>` object takes
         *    ownership of the allocated memory, meaning it will be responsible
         *    for freeing it when `free()` is called.
         */
        static Memory<T> alloc(size_type size, MemoryType memType = MemoryType::HOST)
        {
            switch (memType)
            {
            case MemoryType::HOST:
            {
                // due to a bug in GCC it will give you a -Wmaybe-uninitialized
                // warning for the clearly initialized newPtr.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"
                const auto bytes = static_cast<std::size_t>(size) * sizeof(T);
                T* newPtr = static_cast<T*>(malloc(bytes));
                if (!newPtr)
                    throw makeError<MemoryError>("malloc failed");
                return Memory<T>::wrap(newPtr, size, true, memType);
#pragma GCC diagnostic pop
            }
#if BFP_CUDA_ENABLED
            case MemoryType::DEVICE:
            {
                T* newPtr = nullptr;
                const auto bytes = static_cast<std::size_t>(size) * sizeof(T);
                BFP_CUDA_CHECK(cudaMalloc(&newPtr, bytes));
                return wrap(newPtr, size, true, memType);
            }
#endif
            default:
                BFP_UNREACHABLE();
            }
        }

        /**
         * \brief Allocate a new memory block asynchronously on the stream
         *   managed by the provided `handler`.
         * \param handler The `Handler` object managing the CUDA stream.
         * \param size The number of elements to allocate.
         * \param memType The type of memory (default is `HOST`).
         * \return A `Memory<T>` object that owns the newly allocated memory.
         * \throws MemoryError if the `malloc` call fails, or a `CudaError` if
         *    CUDA memory allocation fails.
         * \details This static method allocates a new memory block of the
         *    specified size and type asynchronously using the provided `Handler`.
         *    The returned `Memory<T>` object takes ownership of the allocated
         *    memory, meaning it will be responsible for freeing it when `free()`
         *    is called. If the memory type is `DEVICE`, the allocation is performed
         *    on the CUDA stream managed by the `handler`, else it is allocated on the host
         *    using a **synchronous** `malloc` call.
         */
        static Memory<T> allocAsync(BFP_USED_BY_CUDA Handler& handler, size_type size, MemoryType memType = MemoryType::HOST)
        {
            switch (memType)
            {
            case MemoryType::HOST:
            {
                // due to a bug in GCC it will give you a -Wmaybe-uninitialized
                // warning for the clearly initialized newPtr.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"
                const auto bytes = static_cast<std::size_t>(size) * sizeof(T);
                T* newPtr = static_cast<T*>(malloc(bytes));
                if (!newPtr)
                    throw makeError<MemoryError>("malloc failed");
                return wrap(newPtr, size, true, memType);

#pragma GCC diagnostic pop
            }
#if BFP_CUDA_ENABLED
            case MemoryType::DEVICE:
            {
                T* ptr;
                const auto bytes = static_cast<std::size_t>(size) * sizeof(T);
                BFP_CUDA_CHECK(cudaMallocAsync(&ptr, bytes,
                                               handler.getStream()));
                return wrap(ptr, size, true, memType);
            }
#endif
            }
            BFP_UNREACHABLE();
        }

        /**
         * \brief Reallocates a **owned** memory block to a new size.
         * \param newSize The new size of the memory block.
         * \throws MemoryError if the `realloc` call fails, or a `CudaError` if
         *    CUDA memory allocation fails.
         * \details This method reallocates the memory block to the specified
         *    new size. The current object must own the memory block. After
         *    reallocation, the size of the memory block is updated to `newSize`.
         */
        void realloc(size_type newSize)
            requires(!std::is_const_v<T>)
        {
            assertInvariants();
            assert(newSize > 0);
            assert(isOwner());
            switch (memType())
            {
            case MemoryType::HOST:
            {
                const auto bytes = static_cast<std::size_t>(newSize) * sizeof(T);
                T* newMem = static_cast<T*>(::realloc(pointer, bytes));
                if (!newMem)
                    throw makeError<MemoryError>("realloc failed");
                pointer = newMem;
                break;
            }
#if BFP_CUDA_ENABLED
            case MemoryType::DEVICE:
            {
                T* newMem;
                BFP_CUDA_CHECK(
                    cudaMalloc(&newMem, static_cast<std::size_t>(newSize) * sizeof(T)));
                size_t numBytesToCopy = std::min(newSize * sizeof(T), capacityBytes());
                BFP_CUDA_CHECK(
                    cudaMemcpy(newMem, pointer, numBytesToCopy,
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
            assertInvariants();
        }

        /**
         * \brief Reallocate a **owned** block asynchronously on the stream
         *      managed by the provided `handler`.
         * \param handler The `Handler` object managing the CUDA stream.
         * \param newSize The new size of the memory block.
         * \throws MemoryError if the `realloc` call fails, or a `CudaError` if
         *      CUDA memory allocation fails.
         * \details This method reallocates the memory block to the specified
         *      new size asynchronously using the provided `Handler`. The current
         *      object must own the memory block. After reallocation, the size of the
         *      memory block is updated to `newSize`. If the memory type is `DEVICE`,
         *      the reallocation is performed on the CUDA stream managed by the
         *      `handler` using asynchronous CUDA `malloc`, `memcpy`, and `free` calls.
         *      If the memory type is `HOST`, the reallocation is performed using a
         *      **synchronous** `realloc` call.
         */
        void reallocAsync(BFP_USED_BY_CUDA Handler& handler, size_type newSize)
            requires(!std::is_const_v<T>)
        {
            assertInvariants();
            assert(newSize > 0);
            assert(isOwner());
            switch (memType())
            {
            case MemoryType::HOST:
            {
                const auto bytes = static_cast<std::size_t>(newSize) * sizeof(T);
                T* newMem = static_cast<T*>(::realloc(pointer, bytes));
                if (!newMem)
                    throw makeError<MemoryError>("realloc failed");
                pointer = newMem;
                break;
            }
#if BFP_CUDA_ENABLED
            case MemoryType::DEVICE:
            {
                T* newMem;
                BFP_CUDA_CHECK(
                    cudaMallocAsync(&newMem, static_cast<std::size_t>(newSize) * sizeof(T),
                                    handler.getStream()));
                size_t numBytesToCopy = std::min(newSize * sizeof(T), capacityBytes());
                BFP_CUDA_CHECK(
                    cudaMemcpyAsync(newMem, pointer, numBytesToCopy,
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
            assertInvariants();
        }

        /**
         * \brief Free the memory block if owned, else do nothing.
         * \details This method frees the memory block if the current object
         *     owns it. After freeing, the object is reset to the null state
         *     using `reset()`.
         */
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
            }
            reset();
        }

        /**
         * \brief Free the memory block asynchronously on the stream
         *      managed by the provided `handler`, if owned else do nothing.
         *  \param handler The `Handler` object managing the CUDA stream.
         *  \details This method frees the memory block asynchronously using
         *      the provided `Handler` if the current object owns it. After freeing,
         *      the object is reset to the null state using `reset()`. If the memory
         *      type is `DEVICE`, the free operation is performed on the CUDA stream
         *      managed by the `handler`. If the memory type is `HOST`, the free operation
         *      is performed using a **synchronous** `free` call.
         */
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

        /** \brief Reset the `Memory<T>` object to the null state. */
        void reset()
        {
            pointer = nullptr;
            owned = false;
            size = 0;

            assertInvariants();
        }

        /**
         * \brief Copy the memory block to another `Memory<T>`.
         * \param mem The destination `Memory<T>` to copy to (may have different type).
         * \throws Assert if the destination memory does not have enough capacity, `CudaError` if
         *    CUDA memory copy fails.
         * \details This method **plainly copies** (by memcpy) the contents of the current memory block
         *    to the specified destination `Memory<T>`. The destination memory **must have**
         *    enough capacity to hold the data being copied. The copy operation handles
         *    different memory types (e.g., host to device, device to host, device to device)
         *    appropriately using the correct CUDA memory copy functions when necessary.
         */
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

        /**
         * \brief Copy the memory block to another `Memory<T>` asynchronously
         *      on the stream managed by the provided `handler`.
         * \param handler The `Handler` object managing the CUDA stream.
         * \param mem The destination `Memory<T>` to copy to (may have different type).
         * \throws Assert if the destination memory does not have enough capacity, `CudaError` if
         *    CUDA memory copy fails.
         * \details This method **plainly copies** (by memcpy) the contents of the current memory block
         *    to the specified destination `Memory<T>` asynchronously using the provided `Handler`.
         *    The destination memory **must have** enough capacity to hold the data being copied.
         *    The copy operation handles different memory types (e.g., host to device, device to host,
         *    device to device) appropriately using the correct CUDA memory copy functions when necessary.
         *    Even for host to host copies, the operation is performed asynchronously on the CUDA stream
         *    managed by the `handler` **if CUDA is enabled**, otherwise a synchronous `memcpy` is used.
         */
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

        /**
         * \brief Transfer ownership of the memory to another `Memory<T>`.
         * \param mem The destination `Memory<T>` to transfer ownership to.
         * \throws Assert if the current `Memory<T>` does not own the memory.
         * \details This method transfers ownership of the underlying memory
         *   from the current `Memory<T>` object to the specified `mem` object.
         *   After the transfer, the current object no longer owns the memory,
         *   but still references it.
         * \warning The caller must ensure that the `mem` object does not already
         *   own another memory block to avoid memory leaks.
         */
        void moveOwnershipTo(Memory<T>& mem)
        {
            assert(isOwner());
            assert(mem.isOwner() == false);
            mem = wrap(pointer, capacity(), true, type);
            this->owned = false;
        }

        /**
         * \brief Drop ownership of the memory and return a new `Memory<T>`.
         * \return A new `Memory<T>` object that takes ownership of the memory.
         * \throws Assert if the current `Memory<T>` does not own the memory.
         * \details This method creates a new `Memory<T>` object that takes
         *   ownership of the underlying memory from the current object. After
         *   the operation, the current object no longer owns the memory, but
         *   still references it.
         */
        [[nodiscard]]
        Memory<T> dropOwnership()
        {
            Memory<T> mem;
            moveOwnershipTo(mem);
            return mem;
        }

        /**
         * \brief Create an alias `Memory<T>` that references a sub-region
         *      of the current memory block.
         * \param offset The offset (in elements) from the start of the current memory block.
         * \param size The size (in elements) of the alias memory block. If set to -1uz,
         *      the alias will extend to the end of the current memory block.
         * \return A new `Memory<T>` object that references the specified sub-region.
         * \throws Assert if the specified offset and size exceed the bounds of
         *      the current memory block.
         * \details This method creates a new `Memory<T>` object that references
         *      a sub-region of the current memory block, starting from the specified
         *      offset and extending for the specified size. The new object does not
         *      own the memory.
         */
        Memory<T> makeAlias(size_type offset = 0,
                            size_type size = std::numeric_limits<size_type>::max()) const
        {
            if (size == std::numeric_limits<size_type>::max())
            {
                size = capacity() - offset;
            }
            assert(offset + size <= capacity());
            return wrap(pointer + offset, size, false, type);
        }

        /** \brief Check if the current `Memory<T>` owns the memory. */
        bool isOwner() const noexcept
        {
            return owned;
        }

        /** \brief Get the type of memory. */
        MemoryType memType() const noexcept
        {
            return type;
        }

        /** \brief Check if the memory is accessible from the host. */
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

        /**
         * \brief Indexing operator to access elements in the memory.
         * \throws Assert if the memory is not host accessible from
         *   the host, or if the index is out of bounds.
         */
        T& operator[](size_type idx) const
        {
            assert(isHostAccessible());
            assert(idx < size);
            return pointer[idx];
        }

        /** \brief Get the raw pointer to the memory. */
        T* ptr() const noexcept
        {
            return pointer;
        }

        /** \brief Implicit conversion to raw pointer. */
        template<typename S>
            requires(std::convertible_to<T*, S*>)
        operator S*() const noexcept
        {
            return pointer;
        }

        /** \brief Get the capacity (in elements) of the memory block. */
        size_type capacity() const noexcept
        {
            return size;
        }

        /** \brief Get the capacity (in bytes) of the memory block. */
        std::size_t capacityBytes() const noexcept
        {
            return sizeof(T) * static_cast<std::size_t>(size);
        }

        bool isNull() const noexcept
        {
            return ptr() == nullptr;
        }

        void hexDump(std::ostream& os) const
        {
            assert(isHostAccessible());
            const unsigned char* bytePtr = reinterpret_cast<const unsigned char*>(pointer);
            std::size_t totalBytes = capacityBytes();

            for (std::size_t i = 0; i < totalBytes; ++i)
            {
                if (i % 16 == 0)
                {
                    os << std::hex << std::setw(8) << std::setfill('0') << i << ": ";
                }

                os << std::hex << std::setw(2) << std::setfill('0')
                   << static_cast<int>(bytePtr[i]) << " ";

                if ((i + 1) % 16 == 0 || i + 1 == totalBytes)
                {
                    os << std::endl;
                }
            }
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

            if constexpr (std::is_const_v<T>)
            {
                assert(!isOwner());
            }
        }

        T* pointer;
        size_type size;
        bool owned;
        MemoryType type;
    };

    // Declare common types for faster compilation
    extern template class Memory<double>;
    extern template class Memory<float>;
    extern template class Memory<bfp::size_t>;
    extern template class Memory<bfp::Float8_E4M3>;

    extern template class Memory<const double>;
    extern template class Memory<const float>;
    extern template class Memory<const bfp::size_t>;
    extern template class Memory<const bfp::Float8_E4M3>;
}
