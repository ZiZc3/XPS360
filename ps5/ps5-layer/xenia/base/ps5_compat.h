/**
 ******************************************************************************
 * XPS360 - Xbox 360 emulator for PS5, built on Xenia Edge                     *
 ******************************************************************************
 * Force-included into every C++ file of the PS5 build.                       *
 *                                                                            *
 * The payload SDK ships libc++ 18.1. Edge uses C++20's std::atomic_ref,      *
 * which libc++ only has from 19. This is the standard interface on the      *
 * compiler's __atomic builtins, for integer and pointer types, and only      *
 * when the library doesn't provide it.                                       *
 ******************************************************************************
 */
#ifndef XPS360_PS5_COMPAT_H_
#define XPS360_PS5_COMPAT_H_

#if defined(__cplusplus) && defined(__PROSPERO__)

#include <atomic>
#include <cstddef>
#include <type_traits>

#if !defined(__cpp_lib_atomic_ref)
namespace std {

template <class T>
class atomic_ref {
  static_assert(is_trivially_copyable_v<T>, "atomic_ref needs a trivially copyable type");

 public:
  using value_type = T;
  using difference_type = conditional_t<is_pointer_v<T>, ptrdiff_t, T>;
  static constexpr size_t required_alignment = alignof(T) < sizeof(T) ? sizeof(T) : alignof(T);
  static constexpr bool is_always_lock_free = __atomic_always_lock_free(sizeof(T), nullptr);

  explicit atomic_ref(T& obj) noexcept : p_(&obj) {}
  atomic_ref(const atomic_ref&) noexcept = default;
  atomic_ref& operator=(const atomic_ref&) = delete;

  bool is_lock_free() const noexcept { return __atomic_is_lock_free(sizeof(T), p_); }

  void store(T v, memory_order o = memory_order_seq_cst) const noexcept {
    __atomic_store(p_, &v, int(o));
  }
  T operator=(T v) const noexcept {
    store(v);
    return v;
  }
  T load(memory_order o = memory_order_seq_cst) const noexcept {
    T r;
    __atomic_load(p_, &r, int(o));
    return r;
  }
  operator T() const noexcept { return load(); }
  T exchange(T v, memory_order o = memory_order_seq_cst) const noexcept {
    T r;
    __atomic_exchange(p_, &v, &r, int(o));
    return r;
  }
  bool compare_exchange_weak(T& e, T d, memory_order s, memory_order f) const noexcept {
    return __atomic_compare_exchange(p_, &e, &d, true, int(s), int(f));
  }
  bool compare_exchange_strong(T& e, T d, memory_order s, memory_order f) const noexcept {
    return __atomic_compare_exchange(p_, &e, &d, false, int(s), int(f));
  }
  bool compare_exchange_weak(T& e, T d, memory_order o = memory_order_seq_cst) const noexcept {
    return compare_exchange_weak(e, d, o, FailOrder(o));
  }
  bool compare_exchange_strong(T& e, T d, memory_order o = memory_order_seq_cst) const noexcept {
    return compare_exchange_strong(e, d, o, FailOrder(o));
  }

  // Integer and pointer arithmetic.
  template <class U = T, enable_if_t<is_integral_v<U> || is_pointer_v<U>, int> = 0>
  T fetch_add(difference_type v, memory_order o = memory_order_seq_cst) const noexcept {
    return __atomic_fetch_add(p_, Scale(v), int(o));
  }
  template <class U = T, enable_if_t<is_integral_v<U> || is_pointer_v<U>, int> = 0>
  T fetch_sub(difference_type v, memory_order o = memory_order_seq_cst) const noexcept {
    return __atomic_fetch_sub(p_, Scale(v), int(o));
  }
  template <class U = T, enable_if_t<is_integral_v<U>, int> = 0>
  T fetch_and(T v, memory_order o = memory_order_seq_cst) const noexcept {
    return __atomic_fetch_and(p_, v, int(o));
  }
  template <class U = T, enable_if_t<is_integral_v<U>, int> = 0>
  T fetch_or(T v, memory_order o = memory_order_seq_cst) const noexcept {
    return __atomic_fetch_or(p_, v, int(o));
  }
  template <class U = T, enable_if_t<is_integral_v<U>, int> = 0>
  T fetch_xor(T v, memory_order o = memory_order_seq_cst) const noexcept {
    return __atomic_fetch_xor(p_, v, int(o));
  }
  template <class U = T, enable_if_t<is_integral_v<U> || is_pointer_v<U>, int> = 0>
  T operator++() const noexcept { return fetch_add(1) + 1; }
  template <class U = T, enable_if_t<is_integral_v<U> || is_pointer_v<U>, int> = 0>
  T operator--() const noexcept { return fetch_sub(1) - 1; }
  template <class U = T, enable_if_t<is_integral_v<U> || is_pointer_v<U>, int> = 0>
  T operator+=(difference_type v) const noexcept { return fetch_add(v) + v; }
  template <class U = T, enable_if_t<is_integral_v<U> || is_pointer_v<U>, int> = 0>
  T operator-=(difference_type v) const noexcept { return fetch_sub(v) - v; }
  template <class U = T, enable_if_t<is_integral_v<U>, int> = 0>
  T operator|=(T v) const noexcept { return fetch_or(v) | v; }
  template <class U = T, enable_if_t<is_integral_v<U>, int> = 0>
  T operator&=(T v) const noexcept { return fetch_and(v) & v; }
  template <class U = T, enable_if_t<is_integral_v<U>, int> = 0>
  T operator^=(T v) const noexcept { return fetch_xor(v) ^ v; }

  // C++20 wait/notify: a spin with a pause; Edge uses them only on short waits.
  void wait(T old, memory_order o = memory_order_seq_cst) const noexcept {
    while (load(o) == old) __builtin_ia32_pause();
  }
  void notify_one() const noexcept {}
  void notify_all() const noexcept {}

 private:
  static constexpr memory_order FailOrder(memory_order o) {
    return o == memory_order_acq_rel ? memory_order_acquire
           : o == memory_order_release ? memory_order_relaxed
                                       : o;
  }
  static auto Scale(difference_type v) {
    if constexpr (is_pointer_v<T>) {
      return v * ptrdiff_t(sizeof(remove_pointer_t<T>));
    } else {
      return v;
    }
  }
  T* p_;
};

}  // namespace std
#endif  // !__cpp_lib_atomic_ref

#endif  // __cplusplus && __PROSPERO__
#endif  // XPS360_PS5_COMPAT_H_
