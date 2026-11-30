// XPS360 Direct translator - bump arena for per-translation scratch data.
// One arena per translator object (one per worker thread); Reset() keeps the
// first block, so steady-state translation does not touch the heap.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <new>
#include <utility>

namespace dt {

class Arena {
 public:
  explicit Arena(size_t block = 64 * 1024) : block_(block) {}
  ~Arena() { FreeAll(); }
  Arena(const Arena&) = delete;
  Arena& operator=(const Arena&) = delete;

  void* Alloc(size_t n, size_t align = 8) {
    uintptr_t p = (cur_ + align - 1) & ~uintptr_t(align - 1);
    if (!head_ || p + n > end_) {
      Grow(n + align);
      p = (cur_ + align - 1) & ~uintptr_t(align - 1);
    }
    cur_ = p + n;
    return reinterpret_cast<void*>(p);
  }
  template <typename T>
  T* New(size_t count = 1) {
    T* p = static_cast<T*>(Alloc(sizeof(T) * count, alignof(T)));
    for (size_t i = 0; i < count; ++i) new (p + i) T();
    return p;
  }
  // Frees all blocks but the first.
  void Reset() {
    if (!head_) return;
    Block* b = head_->next;
    while (b) {
      Block* n = b->next;
      std::free(b);
      b = n;
    }
    head_->next = nullptr;
    cur_ = reinterpret_cast<uintptr_t>(head_ + 1);
    end_ = cur_ + head_->size;
    tail_ = head_;
  }

 private:
  struct Block {
    Block* next;
    size_t size;
  };
  void Grow(size_t need) {
    size_t sz = need > block_ ? need : block_;
    Block* b = static_cast<Block*>(std::malloc(sizeof(Block) + sz));
    if (!b) throw std::bad_alloc();
    b->next = nullptr;
    b->size = sz;
    if (tail_) tail_->next = b; else head_ = b;
    tail_ = b;
    cur_ = reinterpret_cast<uintptr_t>(b + 1);
    end_ = cur_ + sz;
  }
  void FreeAll() {
    Block* b = head_;
    while (b) {
      Block* n = b->next;
      std::free(b);
      b = n;
    }
    head_ = tail_ = nullptr;
  }
  size_t block_;
  Block* head_ = nullptr;
  Block* tail_ = nullptr;
  uintptr_t cur_ = 0, end_ = 0;
};

// Small growable array in an arena (old storage is left in the arena).
template <typename T>
class ArenaVec {
 public:
  explicit ArenaVec(Arena* a = nullptr) : a_(a) {}
  void Bind(Arena* a) { a_ = a; d_ = nullptr; n_ = cap_ = 0; }
  void push_back(const T& v) {
    if (n_ == cap_) {
      size_t nc = cap_ ? cap_ * 2 : 16;
      T* nd = static_cast<T*>(a_->Alloc(sizeof(T) * nc, alignof(T)));
      for (size_t i = 0; i < n_; ++i) new (nd + i) T(std::move(d_[i]));
      d_ = nd;
      cap_ = nc;
    }
    new (d_ + n_++) T(v);
  }
  T& operator[](size_t i) { return d_[i]; }
  const T& operator[](size_t i) const { return d_[i]; }
  size_t size() const { return n_; }
  bool empty() const { return !n_; }
  T& back() { return d_[n_ - 1]; }
  void pop_back() { --n_; }
  void clear() { n_ = 0; }
  T* begin() { return d_; }
  T* end() { return d_ + n_; }

 private:
  Arena* a_;
  T* d_ = nullptr;
  size_t n_ = 0, cap_ = 0;
};

}  // namespace dt
