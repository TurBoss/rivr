// rivr - ES6-subset JavaScript VM + RIR SSA JIT using librivr.a
// Copyright (C) 2026 René Rebe <rene@exactco.de>
// SPDX-License-Identifier: GPL-2.0-only
#include "codegen/jit.h"
#include "codegen/target.h"
#include "comp/compile.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <csetjmp>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <vector>

// --- NaN-boxed 64-bit JSVal, GC Slab Allocator & Hidden Classes (Shapes) ---

using JSVal = uint64_t;
static constexpr JSVal TAG_MASK = 0xffff000000000000ULL, PTR_MASK = 0x0000ffffffffffffULL;
static constexpr JSVal TAG_PRIM = 0xfff9000000000000ULL, TAG_OBJ = 0xfffa000000000000ULL;
static constexpr JSVal TAG_ARR = 0xfffb000000000000ULL, TAG_TYPED = 0xfffc000000000000ULL;
static constexpr JSVal TAG_STR = 0xfffd000000000000ULL, TAG_FUNC = 0xfffe000000000000ULL;
static constexpr JSVal TAG_UPVAL = 0xffff000000000000ULL;  // internal boxed cell in captured locals
static constexpr JSVal JS_UNDEF = TAG_PRIM, JS_NULL = TAG_PRIM | 1, JS_FALSE = TAG_PRIM | 2, JS_BIGINT_ZERO = TAG_PRIM | 3, JS_TRUE = TAG_PRIM | 4, JS_RET_SENTINEL = TAG_PRIM | 5;
static constexpr JSVal TAG_SYM_PREFIX = TAG_PRIM | (1ULL << 46), SYM_MASK = 0xffffc00000000000ULL;
static constexpr JSVal TAG_BIGINT_PREFIX = TAG_PRIM | (1ULL << 47), BIGINT_MASK = 0xffff800000000000ULL, BIGINT_PTR_MASK = 0x00007fffffffffffULL;

static inline bool isNum(JSVal v) { return v < TAG_PRIM; }
static inline bool isTag(JSVal v, JSVal tag) { return (v & TAG_MASK) == tag; }
static inline bool isNullish(JSVal v) { return v == JS_UNDEF || v == JS_NULL; }
static inline bool isSym(JSVal v) { return (v & SYM_MASK) == TAG_SYM_PREFIX; }
static inline JSVal fromSym(u32 id) { return TAG_SYM_PREFIX | (uint64_t)id; }
static inline u32 asSym(JSVal v) { return (u32)(v & 0xffffffffULL); }
static inline bool isBigIntPtr(JSVal v) { return (v & BIGINT_MASK) == TAG_BIGINT_PREFIX; }
static inline bool isBigInt(JSVal v) { return v == JS_BIGINT_ZERO || isBigIntPtr(v); }
static inline bool isObjectLike(JSVal v) { return isTag(v, TAG_OBJ) || isTag(v, TAG_ARR) || isTag(v, TAG_TYPED) || isTag(v, TAG_FUNC); }
static inline JSVal fromNum(double d) {
  JSVal u = 0;
  memcpy(&u, &d, 8);
  return u >= TAG_PRIM ? 0x7ff8000000000000ULL : u;
}
static inline double asNum(JSVal v) {
  double d = 0.0;
  memcpy(&d, &v, 8);
  return d;
}
static inline JSVal fromPtr(JSVal tag, void* p) { return tag | ((uintptr_t)p & PTR_MASK); }
template <class T>
static inline T* asPtr(JSVal v) { return (T*)(uintptr_t)(v & PTR_MASK); }
static inline i64 f64Bits(double d) {
  i64 b = 0;
  memcpy(&b, &d, 8);
  return b;
}

static constexpr u32 GC_LIVE = 1, GC_MARK = 2, GC_PIN = 4, OBJ_PROTO = 8, OBJ_HAS_ACC = 16, OBJ_NATIVE = 32;
static constexpr u32 OBJ_FROZEN = 64, OBJ_PROXY = 128, OBJ_HAS_META = 256;
static constexpr u32 OBJ_SLOW_SET = OBJ_PROTO | OBJ_HAS_ACC | OBJ_FROZEN | OBJ_PROXY | OBJ_HAS_META;
static constexpr u32 INLINE_SLOTS = 8;
enum TypedKind : u32 {
  TA_F64 = 0,
  TA_I32 = 1,
  TA_U8 = 2,
  TA_F32 = 3,
  TA_U32 = 4,
  TA_I16 = 5,
  TA_U16 = 6,
  TA_I8 = 7
};
static inline u32 taElemSize(u32 k) {
  return k == TA_F64 ? 8 : (k == TA_I32 || k == TA_F32 || k == TA_U32) ? 4
                       : (k == TA_I16 || k == TA_U16)                  ? 2
                                                                       : 1;
}

struct JSRuntime;
struct JSProto;
struct JSObject;
struct Upval;
struct JSClosure;
using JSNativeFn = JSVal (*)(JSRuntime*, JSVal, const JSVal*, u32);
using JitEntryFn = JSVal (*)(JSRuntime*, JSClosure*, JSVal, const JSVal*, u64);
using JitOsrFn = JSVal (*)(JSRuntime*, JSClosure*, JSVal, JSVal*);

struct GcFrame {
  GcFrame* prev;
  JSVal* roots;
  u64 nroots;
};
static_assert(std::is_standard_layout_v<GcFrame>, "GcFrame must be standard layout");

struct Shape {
  u32 id = 0, nslots = 0;
  u64 nonNumMask = 0;
  std::unordered_map<u32, u32> propSlot, trans;
  std::vector<u32> propOrder;
};

struct JSObject {
  u32 shapeId;
  u32 cap;
  JSVal* slots;
  union {
    JSObject* proto;
    JSObject* nextFree;
  };
  u32 flags;
  JSVal inlineSlots[INLINE_SLOTS];
};
static_assert(std::is_standard_layout_v<JSObject>, "JSObject must be standard layout");

struct JSArray {
  JSVal* data;
  u32 len;
  u32 cap;
  u32 flags;
  JSArray* nextFree;
};
static_assert(std::is_standard_layout_v<JSArray>, "JSArray must be standard layout");

struct JSTypedArray {
  u32 kind;
  u32 len;
  void* data;
  JSTypedArray* backing;
  u32 flags;
  JSTypedArray* nextFree;
  JSObject* bufferObj;
  u32 byteOffset;
};
static_assert(std::is_standard_layout_v<JSTypedArray>, "JSTypedArray must be standard layout");

struct JSBigInt {
  uint32_t* limbs;
  u32 len;
  u32 neg;
  u32 flags;
  JSBigInt* nextFree;
};
static_assert(std::is_standard_layout_v<JSBigInt>, "JSBigInt must be standard layout");
static inline JSVal fromBigIntPtr(JSBigInt* b) { return TAG_BIGINT_PREFIX | ((uintptr_t)b & BIGINT_PTR_MASK); }
static inline JSBigInt* asBigIntPtr(JSVal v) { return (JSBigInt*)(uintptr_t)(v & BIGINT_PTR_MASK); }

struct JSString {
  char* data;
  u32 len;
  u32 hash;
  u32 flags;
  JSString* nextFree;
};
static_assert(std::is_standard_layout_v<JSString>, "JSString must be standard layout");

struct Upval {
  JSVal val;
  u32 flags;
  Upval* nextFree;
};
static_assert(std::is_standard_layout_v<Upval>, "Upval must be standard layout");

struct JSClosure {
  JSProto* proto;
  JSNativeFn native;
  Upval** upvals;
  u32 nupvals;
  u32 flags;
  JSObject* props;
  JSVal superCtor;
  JSObject* superProto;
  JSClosure* nextFree;
};
static_assert(std::is_standard_layout_v<JSClosure>, "JSClosure must be standard layout");

template <class T, size_t CHUNK = 4096>
struct SlabPool {
  std::vector<T*> chunks;
  std::vector<uint8_t> chunkEmpty;
  std::vector<size_t> emptyChunks;
  T* freeList = nullptr;
  size_t live = 0;

  ~SlabPool() {
    for (T* c : chunks)
      std::free(c);
  }
  T* allocChunk() {
    if (!emptyChunks.empty()) {
      size_t idx = emptyChunks.back();
      emptyChunks.pop_back();
      chunkEmpty[idx] = 0;
      return chunks[idx];
    }
    T* mem = (T*)std::calloc(CHUNK, sizeof(T));
    chunks.push_back(mem);
    chunkEmpty.push_back(0);
    return mem;
  }
  T* alloc() {
    if (!freeList) {
      T* mem = allocChunk();
      for (size_t i = 0; i + 1 < CHUNK; i++)
        mem[i].nextFree = &mem[i + 1];
      mem[CHUNK - 1].nextFree = nullptr;
      freeList = mem;
    }
    T* o = freeList;
    freeList = o->nextFree;
    o->nextFree = nullptr;
    live++;
    return o;
  }
};

static inline uint32_t hashBytes(const char* s, u32 n) {
  uint32_t h = 2166136261u;
  for (u32 i = 0; i < n; i++)
    h = (h ^ (uint8_t)s[i]) * 16777619u;
  return h;
}
static inline std::string_view strView(const JSString* s) { return std::string_view(s->data ? s->data : "", s->len); }

static inline double strToNum(std::string_view sv) {
  size_t b = 0, e = sv.size();
  while (b < e && (sv[b] == ' ' || sv[b] == '\t' || sv[b] == '\n' || sv[b] == '\r'))
    b++;
  while (e > b && (sv[e - 1] == ' ' || sv[e - 1] == '\t' || sv[e - 1] == '\n' || sv[e - 1] == '\r'))
    e--;
  if (b == e)
    return 0.0;
  std::string tmp(sv.substr(b, e - b));
  if (tmp == "Infinity" || tmp == "+Infinity")
    return INFINITY;
  if (tmp == "-Infinity")
    return -INFINITY;
  char* end = nullptr;
  double d = (tmp.size() > 2 && tmp[0] == '0' && (tmp[1] == 'x' || tmp[1] == 'X'))
                 ? (double)std::strtoull(tmp.c_str(), &end, 16)
                 : std::strtod(tmp.c_str(), &end);
  return (end && *end == '\0') ? d : std::nan("");
}

static inline double toNumber(JSVal v) {
  if (isNum(v))
    return asNum(v);
  if (v == JS_TRUE)
    return 1.0;
  if (v == JS_FALSE || v == JS_NULL)
    return 0.0;
  if (isTag(v, TAG_STR))
    return strToNum(strView(asPtr<JSString>(v)));
  return std::nan("");
}
static inline int32_t toInt32(JSVal v) {
  double d = toNumber(v);
  if (!std::isfinite(d) || d == 0.0)
    return 0;
  double t = std::fmod(std::trunc(d), 4294967296.0);
  return (int32_t)(uint32_t)(t < 0.0 ? t + 4294967296.0 : t);
}
static inline bool isTruthy(JSVal v) {
  if (v == JS_UNDEF || v == JS_NULL || v == JS_FALSE || v == JS_BIGINT_ZERO)
    return false;
  if (isNum(v)) {
    double d = asNum(v);
    return d != 0.0 && !std::isnan(d);
  }
  return isTag(v, TAG_STR) ? asPtr<JSString>(v)->len != 0 : true;
}

// --- Arbitrary-Precision BigInt Arithmetic ---

struct BigNum {
  bool neg = false;
  std::vector<uint32_t> limbs;  // little-endian base 2^32

  void norm() {
    while (!limbs.empty() && limbs.back() == 0)
      limbs.pop_back();
    if (limbs.empty())
      neg = false;
  }
  bool isZero() const { return limbs.empty(); }
};

static inline int bnUCmp(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b) {
  if (a.size() != b.size())
    return a.size() < b.size() ? -1 : 1;
  for (size_t i = a.size(); i-- > 0;)
    if (a[i] != b[i])
      return a[i] < b[i] ? -1 : 1;
  return 0;
}
static inline std::vector<uint32_t> bnUAdd(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b) {
  size_t n = std::max(a.size(), b.size());
  std::vector<uint32_t> r(n, 0);
  uint64_t c = 0;
  for (size_t i = 0; i < n; i++) {
    uint64_t s = c + (i < a.size() ? a[i] : 0) + (i < b.size() ? b[i] : 0);
    r[i] = (uint32_t)s;
    c = s >> 32;
  }
  if (c)
    r.push_back((uint32_t)c);
  return r;
}
static inline std::vector<uint32_t> bnUSub(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b) {
  std::vector<uint32_t> r(a.size(), 0);
  int64_t br = 0;
  for (size_t i = 0; i < a.size(); i++) {
    int64_t d = (int64_t)a[i] - (i < b.size() ? (int64_t)b[i] : 0) - br;
    if (d < 0) {
      d += 1LL << 32;
      br = 1;
    } else
      br = 0;
    r[i] = (uint32_t)d;
  }
  while (!r.empty() && r.back() == 0)
    r.pop_back();
  return r;
}
static inline std::vector<uint32_t> bnUMul(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b) {
  if (a.empty() || b.empty())
    return {};
  std::vector<uint32_t> r(a.size() + b.size(), 0);
  for (size_t i = 0; i < a.size(); i++) {
    uint64_t c = 0, ai = a[i];
    for (size_t j = 0; j < b.size(); j++) {
      uint64_t p = ai * b[j] + r[i + j] + c;
      r[i + j] = (uint32_t)p;
      c = p >> 32;
    }
    r[i + b.size()] = (uint32_t)c;
  }
  while (!r.empty() && r.back() == 0)
    r.pop_back();
  return r;
}
static inline uint32_t bnUDivModU32(std::vector<uint32_t>& a, uint32_t d) {
  uint64_t rem = 0;
  for (size_t i = a.size(); i-- > 0;) {
    uint64_t cur = (rem << 32) | a[i];
    a[i] = (uint32_t)(cur / d);
    rem = cur % d;
  }
  while (!a.empty() && a.back() == 0)
    a.pop_back();
  return (uint32_t)rem;
}
static inline void bnUDivMod(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b,
                             std::vector<uint32_t>& q, std::vector<uint32_t>& r) {
  q.clear();
  r.clear();
  if (bnUCmp(a, b) < 0) {
    r = a;
    return;
  }
  if (b.size() == 1) {
    q = a;
    uint32_t rem = bnUDivModU32(q, b[0]);
    if (rem)
      r.push_back(rem);
    return;
  }
  size_t totalBits = (a.size() - 1) * 32 + (32 - (size_t)__builtin_clz(a.back()));
  q.assign(a.size(), 0);
  for (size_t bi = totalBits; bi-- > 0;) {
    // r = (r << 1) | bit(a, bi)
    uint32_t carry = (a[bi >> 5] >> (bi & 31)) & 1u;
    for (size_t i = 0; i < r.size(); i++) {
      uint32_t nc = r[i] >> 31;
      r[i] = (r[i] << 1) | carry;
      carry = nc;
    }
    if (carry)
      r.push_back(carry);
    if (bnUCmp(r, b) >= 0) {
      r = bnUSub(r, b);
      q[bi >> 5] |= 1u << (bi & 31);
    }
  }
  while (!q.empty() && q.back() == 0)
    q.pop_back();
}
static inline BigNum bnFromVal(JSVal v) {
  BigNum b;
  if (isBigIntPtr(v)) {
    JSBigInt* p = asBigIntPtr(v);
    b.neg = p->neg != 0;
    b.limbs.assign(p->limbs, p->limbs + p->len);
    b.norm();
  }
  return b;
}
static inline BigNum bnFromI64(int64_t x) {
  BigNum b;
  if (x == 0)
    return b;
  uint64_t u = x < 0 ? (uint64_t)(-(x + 1)) + 1ULL : (uint64_t)x;
  b.neg = x < 0;
  b.limbs.push_back((uint32_t)u);
  if (u >> 32)
    b.limbs.push_back((uint32_t)(u >> 32));
  return b;
}
static inline BigNum bnFromU64(uint64_t u) {
  BigNum b;
  if (!u)
    return b;
  b.limbs.push_back((uint32_t)u);
  if (u >> 32)
    b.limbs.push_back((uint32_t)(u >> 32));
  return b;
}
static inline bool bnFromStr(std::string_view sv, BigNum& out) {
  size_t b = 0, e = sv.size();
  while (b < e && (unsigned char)sv[b] <= ' ')
    b++;
  while (e > b && (unsigned char)sv[e - 1] <= ' ')
    e--;
  out = BigNum{};
  if (b == e)
    return true;
  bool neg = false;
  if (sv[b] == '+' || sv[b] == '-') {
    neg = (sv[b] == '-');
    b++;
  }
  if (b == e)
    return false;
  u32 radix = 10;
  if (b + 1 < e && sv[b] == '0' && (sv[b + 1] == 'x' || sv[b + 1] == 'X')) {
    radix = 16;
    b += 2;
  } else if (b + 1 < e && sv[b] == '0' && (sv[b + 1] == 'b' || sv[b + 1] == 'B')) {
    radix = 2;
    b += 2;
  } else if (b + 1 < e && sv[b] == '0' && (sv[b + 1] == 'o' || sv[b + 1] == 'O')) {
    radix = 8;
    b += 2;
  }
  if (b == e)
    return false;
  for (size_t i = b; i < e; i++) {
    char c = sv[i];
    if (c == '_')
      continue;
    u32 d = (c >= '0' && c <= '9') ? (u32)(c - '0') : (c >= 'a' && c <= 'z') ? (u32)(c - 'a' + 10)
                                                  : (c >= 'A' && c <= 'Z')   ? (u32)(c - 'A' + 10)
                                                                             : 99u;
    if (d >= radix)
      return false;
    uint64_t carry = d;
    for (uint32_t& lm : out.limbs) {
      uint64_t v = (uint64_t)lm * radix + carry;
      lm = (uint32_t)v;
      carry = v >> 32;
    }
    if (carry)
      out.limbs.push_back((uint32_t)carry);
  }
  out.neg = neg;
  out.norm();
  return true;
}
static inline std::string bnToStr(const BigNum& b, int radix = 10) {
  if (b.isZero())
    return "0";
  static const char* dig = "0123456789abcdefghijklmnopqrstuvwxyz";
  std::vector<uint32_t> tmp = b.limbs;
  std::string out;
  while (!tmp.empty()) {
    uint32_t rem = bnUDivModU32(tmp, (uint32_t)radix);
    out.push_back(dig[rem]);
  }
  if (b.neg)
    out.push_back('-');
  std::reverse(out.begin(), out.end());
  return out;
}
static inline int bnCmp(const BigNum& a, const BigNum& b) {
  if (a.neg != b.neg)
    return a.neg ? -1 : 1;
  int c = bnUCmp(a.limbs, b.limbs);
  return a.neg ? -c : c;
}
static inline BigNum bnNeg(BigNum a) {
  if (!a.isZero())
    a.neg = !a.neg;
  return a;
}
static inline BigNum bnAdd(const BigNum& a, const BigNum& b) {
  BigNum r;
  if (a.neg == b.neg) {
    r.neg = a.neg;
    r.limbs = bnUAdd(a.limbs, b.limbs);
  } else {
    int c = bnUCmp(a.limbs, b.limbs);
    if (c == 0)
      return r;
    if (c > 0) {
      r.neg = a.neg;
      r.limbs = bnUSub(a.limbs, b.limbs);
    } else {
      r.neg = b.neg;
      r.limbs = bnUSub(b.limbs, a.limbs);
    }
  }
  r.norm();
  return r;
}
static inline BigNum bnSub(const BigNum& a, const BigNum& b) { return bnAdd(a, bnNeg(b)); }
static inline BigNum bnMul(const BigNum& a, const BigNum& b) {
  BigNum r;
  r.limbs = bnUMul(a.limbs, b.limbs);
  r.neg = a.neg != b.neg;
  r.norm();
  return r;
}
static inline BigNum bnBitNot(const BigNum& a) { return bnNeg(bnAdd(a, bnFromI64(1))); }
static inline std::vector<uint32_t> bnToTwos(const BigNum& a, size_t n, uint32_t& signExt) {
  std::vector<uint32_t> r(n, 0);
  for (size_t i = 0; i < std::min(n, a.limbs.size()); i++)
    r[i] = a.limbs[i];
  if (!a.neg) {
    signExt = 0;
    return r;
  }
  signExt = ~0u;
  uint64_t c = 1;
  for (size_t i = 0; i < n; i++) {
    uint64_t v = (uint64_t)(~r[i]) + c;
    r[i] = (uint32_t)v;
    c = v >> 32;
  }
  return r;
}
static inline BigNum bnBitwise(const BigNum& a, const BigNum& b, int op) {
  size_t n = std::max(a.limbs.size(), b.limbs.size()) + 1;
  uint32_t sa = 0, sb = 0;
  auto ta = bnToTwos(a, n, sa), tb = bnToTwos(b, n, sb);
  std::vector<uint32_t> tr(n, 0);
  uint32_t sr = (op == 0) ? (sa & sb) : (op == 1) ? (sa | sb)
                                                  : (sa ^ sb);
  for (size_t i = 0; i < n; i++)
    tr[i] = (op == 0) ? (ta[i] & tb[i]) : (op == 1) ? (ta[i] | tb[i])
                                                    : (ta[i] ^ tb[i]);
  BigNum r;
  if (sr) {
    r.neg = true;
    uint64_t c = 1;
    for (size_t i = 0; i < n; i++) {
      uint64_t v = (uint64_t)(~tr[i]) + c;
      tr[i] = (uint32_t)v;
      c = v >> 32;
    }
  }
  r.limbs = std::move(tr);
  r.norm();
  return r;
}
static inline BigNum bnShlU(const BigNum& a, uint64_t bits) {
  if (a.isZero() || bits == 0)
    return a;
  size_t wsh = (size_t)(bits >> 5), bsh = (size_t)(bits & 31);
  BigNum r;
  r.neg = a.neg;
  r.limbs.assign(wsh + a.limbs.size() + 1, 0);
  uint32_t carry = 0;
  for (size_t i = 0; i < a.limbs.size(); i++) {
    uint64_t v = ((uint64_t)a.limbs[i] << bsh) | carry;
    r.limbs[wsh + i] = (uint32_t)v;
    carry = (uint32_t)(v >> 32);
  }
  r.limbs[wsh + a.limbs.size()] = carry;
  r.norm();
  return r;
}
static inline BigNum bnShrU(const BigNum& a, uint64_t bits) {
  if (a.isZero() || bits == 0)
    return a;
  if (a.neg)
    return bnBitNot(bnShrU(bnBitNot(a), bits));
  size_t wsh = (size_t)(bits >> 5), bsh = (size_t)(bits & 31);
  if (wsh >= a.limbs.size())
    return BigNum{};
  BigNum r;
  size_t n = a.limbs.size() - wsh;
  r.limbs.assign(n, 0);
  for (size_t i = 0; i < n; i++) {
    uint32_t lo = a.limbs[wsh + i] >> bsh;
    uint32_t hi = (bsh && wsh + i + 1 < a.limbs.size()) ? (a.limbs[wsh + i + 1] << (32 - bsh)) : 0;
    r.limbs[i] = lo | hi;
  }
  r.norm();
  return r;
}
static inline BigNum bnPow(BigNum base, uint64_t exp) {
  BigNum res = bnFromI64(1);
  while (exp > 0) {
    if (exp & 1)
      res = bnMul(res, base);
    exp >>= 1;
    if (exp)
      base = bnMul(base, base);
  }
  return res;
}
static inline int bnCmpDouble(const BigNum& a, double d) {
  if (std::isinf(d))
    return d > 0 ? -1 : 1;
  if (d == 0.0)
    return a.isZero() ? 0 : (a.neg ? -1 : 1);
  bool dneg = d < 0;
  if (a.neg != dneg)
    return a.neg ? -1 : 1;
  double ad = std::fabs(d);
  double fl = std::floor(ad);
  int exp = 0;
  double mant = std::frexp(fl, &exp);
  BigNum df;
  if (fl > 0.0) {
    uint64_t m53 = (uint64_t)std::ldexp(mant, 53);
    df = bnFromU64(m53);
    if (exp > 53)
      df = bnShlU(df, (uint64_t)(exp - 53));
    else if (exp < 53)
      df = bnShrU(df, (uint64_t)(53 - exp));
  }
  int c = bnUCmp(a.limbs, df.limbs);
  if (c == 0 && ad != fl)
    c = -1;  // |a| == floor(|d|) < |d|
  return dneg ? -c : c;
}

// --- Bytecode ISA & Polymorphic Inline Caches ---

enum BinSub : u32 {
  B_ADD,
  B_SUB,
  B_MUL,
  B_DIV,
  B_MOD,
  B_POW,
  B_OR,
  B_XOR,
  B_AND,
  B_SHL,
  B_SHR,
  B_USHR,
  B_EQ,
  B_NE,
  B_SEQ,
  B_SNE,
  B_LT,
  B_LE,
  B_GT,
  B_GE,
  B_INSTANCEOF,
  B_IN
};
enum UnSub : u32 { U_NEG,
                   U_POS,
                   U_BNOT,
                   U_NOT,
                   U_TYPEOF,
                   U_VOID };
enum MathSub : u32 { M_SQRT,
                     M_ABS,
                     M_FLOOR,
                     M_CEIL,
                     M_CLZ32,
                     M_MIN,
                     M_MAX,
                     M_IMUL };
enum class BcOp : u8 {
  PushNum,
  PushVal,
  PushThis,
  Pop,
  Dup,
  Dup2,
  Swap,
  LoadLocal,
  StoreLocal,
  AllocUpval,
  LoadCell,
  StoreCell,
  LoadUpval,
  StoreUpval,
  LoadGlobal,
  StoreGlobal,
  BinOp,
  UnOp,
  Jmp,
  JmpFalse,
  JmpTrue,
  JmpNotNullish,
  PushTry,
  PopTry,
  Throw,
  GetThrown,
  NewObj,
  NewArr,
  NewTyped,
  Closure,
  SetClassProto,
  GetProp,
  SetProp,
  DelProp,
  GetElem,
  SetElem,
  DelElem,
  GetSuperProp,
  CallVal,
  CallMethod,
  Construct,
  CallSuper,
  CallSpread,
  CollectRest,
  ArrPush,
  Math,
  GetKeys,
  IterStart,
  IterLen,
  SliceRest,
  ObjRest,
  CopyProps,
  DefAccessor,
  NewRegex,
  ToStr,
  Concat,
  Await,
  Yield,
  GetIter,
  Ret
};

struct BcInst {
  BcOp op;
  u32 imm = 0, aux = 0;
};

static constexpr u32 IC_UNINIT = ~0u, IC_MEGA = ~1u, EK_ARR = 8;
static constexpr u32 MAX_PIC = 4;

enum PropKind : u8 { PK_NONE = 0,
                     PK_OWN = 1,
                     PK_PROTO = 2,
                     PK_TRANS = 3 };
struct PropICEntry {
  u32 shapeId = IC_UNINIT;
  u32 newShapeId = IC_UNINIT;
  u32 slot = 0;
  JSObject* proto = nullptr;
  u64 epoch = 0;
  JSVal cachedVal = JS_UNDEF;
  u8 kind = PK_NONE;
  bool allNum = true;
};
struct PropIC {
  u32 propId = 0;
  u8 count = 0;
  bool mega = false;
  PropICEntry entries[MAX_PIC];
};
struct ElemIC {
  u32 kind = IC_UNINIT;
};
struct CallIC {
  u8 count = 0;
  bool mega = false;
  JSVal targets[MAX_PIC] = {0, 0, 0, 0};
};
struct UpvalDesc {
  bool inLocal = false;
  u32 idx = 0;
};
struct ForLoopHint {
  u32 headerPc = 0, bodyPc = 0, stepPc = 0, endPc = 0;
  u32 ivLocal = 0, boundLocal = UINT32_MAX, stepLocal = UINT32_MAX;
  bool isLe = false;
  i32 stepConst = 1;
  double boundConst = 0.0;
};

struct JSProto {
  std::string name;
  u32 id = 0, nparams = 0, nlocals = 0, callCount = 0, closureCount = 0;
  bool isArrow = false, isCtor = false, hasRest = false, hasTry = false, hasLoops = false;
  bool isAsync = false, isGen = false;
  bool jitTried = false;
  JSClosure* singleClosure = nullptr;
  std::vector<BcInst> code;
  std::vector<double> nums;
  std::vector<JSVal> vals;
  std::vector<std::vector<u32>> objLits;
  std::vector<std::pair<std::string, std::string>> regexLits;
  std::vector<UpvalDesc> upvalDescs;
  std::vector<JSProto*> subProtos;
  std::vector<PropIC> propICs;
  std::vector<ElemIC> elemICs;
  std::vector<CallIC> callICs;
  std::vector<ForLoopHint> loops;
  std::unordered_map<u32, u32> backedgeHits;
  u64 totalBackedges = 0;
  std::unordered_map<u32, JitOsrFn> osrEntries;
  std::unordered_set<u32> osrTried;
  u32 osrThresh = 0;
  JitEntryFn jitEntry = nullptr;
  void* jitFast = nullptr;
  bool jitFastFixed = false;
  bool jitCanAlloc = true;
};

struct JitBundle {
  JitImage img;
  Obj obj;
};
struct ErrFrame {
  jmp_buf env;
  ErrFrame* prev = nullptr;
  GcFrame* savedGcTop = nullptr;
  size_t savedVTop = 0;
  u32 catchPc = 0;
  JSProto* proto = nullptr;
};

struct Accessor {
  JSVal getter = JS_UNDEF, setter = JS_UNDEF;
};

static inline uint32_t jsValHash(JSVal v) {
  if (isTag(v, TAG_STR))
    return asPtr<JSString>(v)->hash ^ 0x9e3779b9u;
  if (isBigInt(v)) {
    if (v == JS_BIGINT_ZERO)
      return 0x517cc1b7u;
    JSBigInt* b = asBigIntPtr(v);
    uint32_t h = b->neg ? 0x811c9dc5u : 0x27d4eb2du;
    for (u32 i = 0; i < b->len; i++)
      h = (h ^ b->limbs[i]) * 16777619u;
    return h;
  }
  if (isNum(v)) {
    double d = asNum(v);
    if (d == 0.0)
      v = 0;
    else if (std::isnan(d))
      v = 0x7ff8000000000000ULL;
  }
  uint64_t x = v * 0x9e3779b97f4a7c15ULL;
  return (uint32_t)(x ^ (x >> 32));
}
static inline bool jsSameValueZero(JSVal a, JSVal b) {
  if (a == b)
    return true;
  if (isNum(a) && isNum(b)) {
    double da = asNum(a), db = asNum(b);
    return da == db || (std::isnan(da) && std::isnan(db));
  }
  if (isTag(a, TAG_STR) && isTag(b, TAG_STR)) {
    JSString *sa = asPtr<JSString>(a), *sb = asPtr<JSString>(b);
    return sa->hash == sb->hash && sa->len == sb->len &&
           (sa->len == 0 || memcmp(sa->data, sb->data, sa->len) == 0);
  }
  if (isBigInt(a) && isBigInt(b)) {
    if (a == JS_BIGINT_ZERO || b == JS_BIGINT_ZERO)
      return a == b;
    JSBigInt *ba = asBigIntPtr(a), *bb = asBigIntPtr(b);
    return ba->neg == bb->neg && ba->len == bb->len &&
           (ba->len == 0 || memcmp(ba->limbs, bb->limbs, ba->len * sizeof(uint32_t)) == 0);
  }
  return false;
}
struct JSMap {
  static constexpr u32 B_EMPTY = 0, B_TOMB = ~0u;
  std::vector<std::pair<JSVal, JSVal>> entries;
  std::vector<uint8_t> alive;
  std::vector<u32> buckets;
  u32 count = 0, used = 0;

  void rehash(size_t ncap) {
    buckets.assign(ncap, B_EMPTY);
    size_t mask = ncap - 1;
    used = 0;
    for (size_t i = 0; i < entries.size(); i++) {
      if (!alive[i])
        continue;
      size_t slot = jsValHash(entries[i].first) & mask;
      while (buckets[slot] != B_EMPTY)
        slot = (slot + 1) & mask;
      buckets[slot] = (u32)(i + 1);
      used++;
    }
  }
  int64_t findIdx(JSVal k) const {
    if (buckets.empty())
      return -1;
    size_t mask = buckets.size() - 1;
    size_t slot = jsValHash(k) & mask;
    for (;;) {
      u32 b = buckets[slot];
      if (b == B_EMPTY)
        return -1;
      if (b != B_TOMB && jsSameValueZero(entries[b - 1].first, k))
        return (int64_t)(b - 1);
      slot = (slot + 1) & mask;
    }
  }
  void set(JSVal k, JSVal v) {
    if (buckets.empty())
      rehash(16);
    else if ((used + 1) * 4 >= buckets.size() * 3)
      rehash(count * 4 >= buckets.size() ? buckets.size() * 2 : buckets.size());
    size_t mask = buckets.size() - 1;
    size_t slot = jsValHash(k) & mask, firstTomb = SIZE_MAX;
    for (;;) {
      u32 b = buckets[slot];
      if (b == B_EMPTY) {
        size_t dst = firstTomb != SIZE_MAX ? firstTomb : slot;
        if (firstTomb == SIZE_MAX)
          used++;
        buckets[dst] = (u32)(entries.size() + 1);
        entries.push_back({k, v});
        alive.push_back(1);
        count++;
        return;
      }
      if (b == B_TOMB) {
        if (firstTomb == SIZE_MAX)
          firstTomb = slot;
      } else if (jsSameValueZero(entries[b - 1].first, k)) {
        entries[b - 1].second = v;
        return;
      }
      slot = (slot + 1) & mask;
    }
  }
  bool erase(JSVal k) {
    if (buckets.empty())
      return false;
    size_t mask = buckets.size() - 1;
    size_t slot = jsValHash(k) & mask;
    for (;;) {
      u32 b = buckets[slot];
      if (b == B_EMPTY)
        return false;
      if (b != B_TOMB && jsSameValueZero(entries[b - 1].first, k)) {
        alive[b - 1] = 0;
        entries[b - 1] = {JS_UNDEF, JS_UNDEF};
        buckets[slot] = B_TOMB;
        count--;
        return true;
      }
      slot = (slot + 1) & mask;
    }
  }
  void clear() {
    entries.clear();
    alive.clear();
    buckets.clear();
    count = used = 0;
  }
};
struct JSSet {
  static constexpr u32 B_EMPTY = 0, B_TOMB = ~0u;
  std::vector<JSVal> entries;
  std::vector<uint8_t> alive;
  std::vector<u32> buckets;
  u32 count = 0, used = 0;

  void rehash(size_t ncap) {
    buckets.assign(ncap, B_EMPTY);
    size_t mask = ncap - 1;
    used = 0;
    for (size_t i = 0; i < entries.size(); i++) {
      if (!alive[i])
        continue;
      size_t slot = jsValHash(entries[i]) & mask;
      while (buckets[slot] != B_EMPTY)
        slot = (slot + 1) & mask;
      buckets[slot] = (u32)(i + 1);
      used++;
    }
  }
  bool has(JSVal k) const {
    if (buckets.empty())
      return false;
    size_t mask = buckets.size() - 1;
    size_t slot = jsValHash(k) & mask;
    for (;;) {
      u32 b = buckets[slot];
      if (b == B_EMPTY)
        return false;
      if (b != B_TOMB && jsSameValueZero(entries[b - 1], k))
        return true;
      slot = (slot + 1) & mask;
    }
  }
  void add(JSVal k) {
    if (buckets.empty())
      rehash(16);
    else if ((used + 1) * 4 >= buckets.size() * 3)
      rehash(count * 4 >= buckets.size() ? buckets.size() * 2 : buckets.size());
    size_t mask = buckets.size() - 1;
    size_t slot = jsValHash(k) & mask, firstTomb = SIZE_MAX;
    for (;;) {
      u32 b = buckets[slot];
      if (b == B_EMPTY) {
        size_t dst = firstTomb != SIZE_MAX ? firstTomb : slot;
        if (firstTomb == SIZE_MAX)
          used++;
        buckets[dst] = (u32)(entries.size() + 1);
        entries.push_back(k);
        alive.push_back(1);
        count++;
        return;
      }
      if (b == B_TOMB) {
        if (firstTomb == SIZE_MAX)
          firstTomb = slot;
      } else if (jsSameValueZero(entries[b - 1], k)) {
        return;
      }
      slot = (slot + 1) & mask;
    }
  }
  bool erase(JSVal k) {
    if (buckets.empty())
      return false;
    size_t mask = buckets.size() - 1;
    size_t slot = jsValHash(k) & mask;
    for (;;) {
      u32 b = buckets[slot];
      if (b == B_EMPTY)
        return false;
      if (b != B_TOMB && jsSameValueZero(entries[b - 1], k)) {
        alive[b - 1] = 0;
        entries[b - 1] = JS_UNDEF;
        buckets[slot] = B_TOMB;
        count--;
        return true;
      }
      slot = (slot + 1) & mask;
    }
  }
  void clear() {
    entries.clear();
    alive.clear();
    buckets.clear();
    count = used = 0;
  }
};
struct JSRegExp {
  std::string pattern, flags;
  bool global = false, icase = false, multiline = false;
  u32 lastIndex = 0;
};
struct JSSymbol {
  std::string desc;
  bool hasDesc = false;
  u32 propId = 0;
};
struct PropMeta {
  bool writable = true, enumerable = true, configurable = true;
};
struct JSWeakMap {
  std::unordered_map<JSVal, JSVal> entries;
};
struct JSWeakSet {
  std::unordered_set<JSVal> entries;
};
struct JSArrayBuffer {
  uint8_t* data = nullptr;
  u32 byteLen = 0;
};
struct JSDataView {
  JSObject* bufferObj = nullptr;
  u32 byteOffset = 0, byteLen = 0;
};
struct JSProxy {
  JSVal target = JS_UNDEF, handler = JS_UNDEF;
};
struct JSPromise {
  enum State : u8 { P_PENDING = 0,
                    P_FULFILLED = 1,
                    P_REJECTED = 2 };
  struct Reaction {
    JSObject* child = nullptr;
    JSVal onFulfilled = JS_UNDEF, onRejected = JS_UNDEF;
  };
  State state = P_PENDING;
  JSVal result = JS_UNDEF;
  std::vector<Reaction> reactions;
};
enum ResumeKind : u8 { RESUME_NEXT = 0,
                       RESUME_THROW = 1,
                       RESUME_RETURN = 2 };
struct JSGenObj {
  enum State : u8 { GEN_SUSPENDED_START = 0,
                    GEN_EXECUTING = 1,
                    GEN_SUSPENDED_YIELD = 2,
                    GEN_COMPLETED = 3 };
  struct TryEntry {
    u32 catchPc = 0;
    size_t stackDepth = 0;
    bool isFinallyOnly = false;
  };
  JSClosure* cl = nullptr;
  JSVal thisVal = JS_UNDEF;
  JSVal returnVal = JS_UNDEF;
  JSObject* promiseObj = nullptr;
  u32 pc = 0;
  State state = GEN_SUSPENDED_START;
  bool isAsync = false;
  std::vector<JSVal> locals, stack, restArgs;
  std::vector<TryEntry> tryStack;
};
struct Microtask {
  u8 kind = 0;  // 0=callback, 1=promise reaction, 2=thenable
  u8 state = 0;
  JSVal fn = JS_UNDEF, arg = JS_UNDEF, onFulfilled = JS_UNDEF, onRejected = JS_UNDEF;
  JSObject* child = nullptr;
};
struct JSTimer {
  u32 id = 0;
  u64 seq = 0;
  double fireAtMs = 0.0;
  JSVal fn = JS_UNDEF;
  std::vector<JSVal> args;
  bool cancelled = false;
};

struct JSRuntime {
  SlabPool<JSObject, 4096> objPool;
  SlabPool<JSArray, 2048> arrPool;
  SlabPool<JSTypedArray, 1024> taPool;
  SlabPool<JSString, 2048> strPool;
  SlabPool<JSClosure, 1024> clPool;
  SlabPool<Upval, 1024> uvPool;
  SlabPool<JSBigInt, 1024> biPool;

  std::vector<Shape> shapes;
  std::unordered_map<std::string, u32> propIds, globalIds;
  std::vector<std::string> propNames;
  std::vector<JSString*> propStrs;
  std::vector<uint8_t> propIsSym;
  std::vector<u32> propSymId;
  std::vector<JSSymbol> symbols;
  std::unordered_map<std::string, u32> symRegistry;
  std::unordered_map<u32, std::string> symKeyById;
  std::deque<JSVal> globals;
  std::vector<uint8_t> globalConst;  // 0=mutable/unset, 1=top-level const, 2=reassigned
  bool hasEval = false;
  JSObject* objBump = nullptr;
  JSObject* objEnd = nullptr;
  std::vector<std::unique_ptr<JSProto>> protos;
  std::vector<std::unique_ptr<JitBundle>> jitBundles;
  std::unordered_map<JSObject*, std::unordered_map<u32, Accessor>> accessors;
  std::unordered_map<JSObject*, std::unordered_map<u32, PropMeta>> propMeta;
  std::unordered_map<JSObject*, JSMap> maps;
  std::unordered_map<JSObject*, JSSet> sets;
  std::unordered_map<JSObject*, JSRegExp> regexps;
  std::unordered_map<JSObject*, JSWeakMap> weakMaps;
  std::unordered_map<JSObject*, JSWeakSet> weakSets;
  std::unordered_map<JSObject*, JSArrayBuffer> arrayBuffers;
  std::unordered_map<JSObject*, JSDataView> dataViews;
  std::unordered_map<JSObject*, JSProxy> proxies;
  std::unordered_map<JSObject*, JSPromise> promises;
  std::unordered_map<JSObject*, JSGenObj> gens;

  // Builtin prototypes & singletons
  JSObject *objProto = nullptr, *arrProto = nullptr, *taProto = nullptr;
  JSObject *strProto = nullptr, *numProto = nullptr, *fnProto = nullptr;
  JSObject *mapProto = nullptr, *setProto = nullptr, *reProto = nullptr;
  JSObject *promiseProto = nullptr, *genProto = nullptr, *symProto = nullptr, *bigIntProto = nullptr;
  JSObject *weakMapProto = nullptr, *weakSetProto = nullptr, *abProto = nullptr, *dvProto = nullptr;
  JSClosure *arrayCtor = nullptr, *f64Ctor = nullptr, *i32Ctor = nullptr, *u8Ctor = nullptr;
  JSClosure *f32Ctor = nullptr, *u32Ctor = nullptr, *i16Ctor = nullptr, *u16Ctor = nullptr, *i8Ctor = nullptr;
  JSClosure *objectCtor = nullptr, *stringCtor = nullptr, *numberCtor = nullptr, *errorCtor = nullptr;
  JSClosure *typeErrorCtor = nullptr, *rangeErrorCtor = nullptr, *syntaxErrorCtor = nullptr;
  JSClosure *mapCtor = nullptr, *setCtor = nullptr, *reCtor = nullptr;
  JSClosure *promiseCtor = nullptr, *symCtor = nullptr, *bigIntCtor = nullptr;
  JSClosure *weakMapCtor = nullptr, *weakSetCtor = nullptr, *abCtor = nullptr, *dvCtor = nullptr;
  JSClosure *proxyCtor = nullptr, *fnCtor = nullptr;
  JSVal mathVal = JS_UNDEF, jsonVal = JS_UNDEF, consoleVal = JS_UNDEF, perfVal = JS_UNDEF, dateVal = JS_UNDEF;
  JSVal processVal = JS_UNDEF, scriptArgsVal = JS_UNDEF, reflectVal = JS_UNDEF;
  JSVal requireVal = JS_UNDEF, moduleVal = JS_UNDEF, exportsVal = JS_UNDEF;
  JSObject* requireCacheObj = nullptr;
  u32 proxyShapeId = 0;

  // Common property & symbol ids
  u32 propLength = 0, propByteLength = 0, propByteOffset = 0, propBuffer = 0;
  u32 propPrototype = 0, propConstructor = 0, propProto = 0, propMessage = 0, propName = 0;
  u32 propValue = 0, propDone = 0, propNext = 0, propThen = 0, propDefault = 0, propEsModule = 0;
  u32 propGet = 0, propSet = 0, propHas = 0, propDeleteProperty = 0, propApply = 0, propConstruct = 0, propOwnKeys = 0;
  u32 symIterator = 0, symToPrimitive = 0, symToStringTag = 0;
  u32 propSymIterator = 0, propSymToPrimitive = 0, propSymToStringTag = 0;

  // Event loop & native closure context
  std::deque<Microtask> microtasks;
  std::vector<JSTimer> timers;
  u32 nextTimerId = 1;
  u64 nextTimerSeq = 1;
  JSClosure* curNativeCl = nullptr;
  bool hasAnyBigInt = false;
  std::string currentDir = ".";

  // GC & VM state
  GcFrame* gcTop = nullptr;
  std::vector<JSVal> vstack;
  size_t vtop = 0;
  size_t allocSinceGC = 0, gcThreshold = 131072, gcRuns = 0;
  u64 protoEpoch = 1, numFieldEpoch = 1;
  bool gcEnabled = true;

  // Exception state
  ErrFrame* errTop = nullptr;
  JSVal thrownVal = JS_UNDEF;
  bool hasUncaught = false;

  // JIT / CLI state
  bool jitEnabled = true, verifyIr = false, dumpIr = false, quiet = false, stats = false;
  double jitCompileMs = 0.0;
  size_t jitCompiles = 0;
  u64 icSlowHits = 0;
  std::chrono::steady_clock::time_point startTime;

  JSRuntime() : startTime(std::chrono::steady_clock::now()) {
    vstack.resize(65536, JS_UNDEF);
    shapes.push_back(Shape{});
    Shape psh;
    psh.id = 1;
    shapes.push_back(std::move(psh));
    proxyShapeId = 1;
    propLength = internProp("length");
    propByteLength = internProp("byteLength");
    propByteOffset = internProp("byteOffset");
    propBuffer = internProp("buffer");
    propPrototype = internProp("prototype");
    propConstructor = internProp("constructor");
    propProto = internProp("__proto__");
    propMessage = internProp("message");
    propName = internProp("name");
    propValue = internProp("value");
    propDone = internProp("done");
    propNext = internProp("next");
    propThen = internProp("then");
    propDefault = internProp("default");
    propEsModule = internProp("__esModule");
    propGet = internProp("get");
    propSet = internProp("set");
    propHas = internProp("has");
    propDeleteProperty = internProp("deleteProperty");
    propApply = internProp("apply");
    propConstruct = internProp("construct");
    propOwnKeys = internProp("ownKeys");
    initBuiltins();
  }

  ~JSRuntime() {
    for (auto& kv : arrayBuffers)
      std::free(kv.second.data);
    for (JSObject* c : objPool.chunks)
      for (size_t i = 0; i < 4096; i++)
        if ((c[i].flags & GC_LIVE) && c[i].slots && c[i].slots != c[i].inlineSlots)
          delete[] c[i].slots;
    for (JSArray* c : arrPool.chunks)
      for (size_t i = 0; i < 2048; i++)
        if ((c[i].flags & GC_LIVE) && c[i].data)
          std::free(c[i].data);
    for (JSTypedArray* c : taPool.chunks)
      for (size_t i = 0; i < 1024; i++)
        if ((c[i].flags & GC_LIVE) && c[i].data && !c[i].backing && !c[i].bufferObj)
          std::free(c[i].data);
    for (JSString* c : strPool.chunks)
      for (size_t i = 0; i < 2048; i++)
        if ((c[i].flags & GC_LIVE) && c[i].data)
          std::free(c[i].data);
    for (JSClosure* c : clPool.chunks)
      for (size_t i = 0; i < 1024; i++)
        if ((c[i].flags & GC_LIVE) && c[i].upvals)
          std::free(c[i].upvals);
    for (JSBigInt* c : biPool.chunks)
      for (size_t i = 0; i < 1024; i++)
        if ((c[i].flags & GC_LIVE) && c[i].limbs)
          std::free(c[i].limbs);
  }

  // --- GC Mark & Sweep (with Ephemeron WeakMap/WeakSet Support) ---
  void markBigInt(JSBigInt* b) {
    if (b)
      b->flags |= GC_MARK;
  }
  bool isValMarked(JSVal v) const {
    if (isNum(v) || isTag(v, TAG_PRIM))
      return true;
    JSVal t = v & TAG_MASK;
    if (t == TAG_OBJ)
      return (asPtr<JSObject>(v)->flags & (GC_MARK | GC_PIN)) != 0;
    if (t == TAG_ARR)
      return (asPtr<JSArray>(v)->flags & (GC_MARK | GC_PIN)) != 0;
    if (t == TAG_TYPED)
      return (asPtr<JSTypedArray>(v)->flags & (GC_MARK | GC_PIN)) != 0;
    if (t == TAG_STR)
      return (asPtr<JSString>(v)->flags & (GC_MARK | GC_PIN)) != 0;
    if (t == TAG_FUNC)
      return (asPtr<JSClosure>(v)->flags & (GC_MARK | GC_PIN)) != 0;
    if (t == TAG_UPVAL)
      return (asPtr<Upval>(v)->flags & (GC_MARK | GC_PIN)) != 0;
    return true;
  }
  void markObj(JSObject* o) {
    while (o && !(o->flags & GC_MARK)) {
      o->flags |= GC_MARK;
      if (o->proto && !(o->proto->flags & (GC_MARK | GC_PIN)))
        markObj(o->proto);
      u32 n = shapes[o->shapeId].nslots;
      JSVal* sl = o->slots;
      JSObject* tail = nullptr;
      for (u32 i = 0; i < n; i++) {
        JSVal v = sl[i];
        if (v >= TAG_OBJ) {
          if ((v & TAG_MASK) == TAG_OBJ) {
            JSObject* ch = asPtr<JSObject>(v);
            if (!(ch->flags & GC_MARK)) {
              if (tail)
                markObj(tail);
              tail = ch;
            }
          } else {
            markVal(v);
          }
        } else if (isBigIntPtr(v)) {
          markBigInt(asBigIntPtr(v));
        }
      }
      if (o->flags & (OBJ_HAS_ACC | OBJ_NATIVE)) {
        if (o->flags & OBJ_HAS_ACC) {
          auto it = accessors.find(o);
          if (it != accessors.end())
            for (auto& kv : it->second) {
              markVal(kv.second.getter);
              markVal(kv.second.setter);
            }
        }
        if (o->flags & OBJ_NATIVE) {
          if (auto it = maps.find(o); it != maps.end()) {
            for (size_t i = 0; i < it->second.entries.size(); i++)
              if (it->second.alive[i]) {
                markVal(it->second.entries[i].first);
                markVal(it->second.entries[i].second);
              }
          } else if (auto sit = sets.find(o); sit != sets.end()) {
            for (size_t i = 0; i < sit->second.entries.size(); i++)
              if (sit->second.alive[i])
                markVal(sit->second.entries[i]);
          } else if (auto dit = dataViews.find(o); dit != dataViews.end()) {
            markObj(dit->second.bufferObj);
          } else if (auto pit = proxies.find(o); pit != proxies.end()) {
            markVal(pit->second.target);
            markVal(pit->second.handler);
          } else if (auto prit = promises.find(o); prit != promises.end()) {
            markVal(prit->second.result);
            for (const auto& rc : prit->second.reactions) {
              markObj(rc.child);
              markVal(rc.onFulfilled);
              markVal(rc.onRejected);
            }
          } else if (auto git = gens.find(o); git != gens.end()) {
            const JSGenObj& g = git->second;
            markClosure(g.cl);
            markVal(g.thisVal);
            markVal(g.returnVal);
            markObj(g.promiseObj);
            for (JSVal v : g.locals)
              markVal(v);
            for (JSVal v : g.stack)
              markVal(v);
            for (JSVal v : g.restArgs)
              markVal(v);
          }
        }
      }
      o = tail;
    }
  }
  void markArr(JSArray* a) {
    if (!a || (a->flags & GC_MARK))
      return;
    a->flags |= GC_MARK;
    for (u32 i = 0; i < a->len; i++)
      markVal(a->data[i]);
  }
  void markTyped(JSTypedArray* t) {
    if (!t || (t->flags & GC_MARK))
      return;
    t->flags |= GC_MARK;
    if (t->backing)
      markTyped(t->backing);
    if (t->bufferObj)
      markObj(t->bufferObj);
  }
  void markStr(JSString* s) {
    if (s)
      s->flags |= GC_MARK;
  }
  void markUpval(Upval* u) {
    if (!u || (u->flags & GC_MARK))
      return;
    u->flags |= GC_MARK;
    markVal(u->val);
  }
  void markClosure(JSClosure* c) {
    if (!c || (c->flags & GC_MARK))
      return;
    c->flags |= GC_MARK;
    if (c->props)
      markObj(c->props);
    if (c->superProto)
      markObj(c->superProto);
    markVal(c->superCtor);
    for (u32 i = 0; i < c->nupvals; i++)
      markUpval(c->upvals[i]);
  }
  void markVal(JSVal v) {
    if (isNum(v))
      return;
    if (isTag(v, TAG_PRIM)) {
      if (isBigIntPtr(v))
        markBigInt(asBigIntPtr(v));
      return;
    }
    JSVal t = v & TAG_MASK;
    if (t == TAG_OBJ)
      markObj(asPtr<JSObject>(v));
    else if (t == TAG_ARR)
      markArr(asPtr<JSArray>(v));
    else if (t == TAG_TYPED)
      markTyped(asPtr<JSTypedArray>(v));
    else if (t == TAG_STR)
      markStr(asPtr<JSString>(v));
    else if (t == TAG_FUNC)
      markClosure(asPtr<JSClosure>(v));
    else if (t == TAG_UPVAL)
      markUpval(asPtr<Upval>(v));
  }

  void collectGC() {
    gcRuns++;
    // Mark all roots
    for (JSVal v : globals)
      markVal(v);
    for (size_t i = 0; i < vtop; i++)
      markVal(vstack[i]);
    for (GcFrame* f = gcTop; f; f = f->prev)
      for (u64 i = 0; i < f->nroots; i++)
        markVal(f->roots[i]);
    for (JSString* s : propStrs)
      markStr(s);
    markObj(objProto);
    markObj(arrProto);
    markObj(taProto);
    markObj(strProto);
    markObj(numProto);
    markObj(fnProto);
    markObj(mapProto);
    markObj(setProto);
    markObj(reProto);
    markObj(promiseProto);
    markObj(genProto);
    markObj(symProto);
    markObj(bigIntProto);
    markObj(weakMapProto);
    markObj(weakSetProto);
    markObj(abProto);
    markObj(dvProto);
    markObj(requireCacheObj);
    markClosure(arrayCtor);
    markClosure(f64Ctor);
    markClosure(i32Ctor);
    markClosure(u8Ctor);
    markClosure(f32Ctor);
    markClosure(u32Ctor);
    markClosure(i16Ctor);
    markClosure(u16Ctor);
    markClosure(i8Ctor);
    markClosure(objectCtor);
    markClosure(stringCtor);
    markClosure(numberCtor);
    markClosure(errorCtor);
    markClosure(typeErrorCtor);
    markClosure(rangeErrorCtor);
    markClosure(syntaxErrorCtor);
    markClosure(mapCtor);
    markClosure(setCtor);
    markClosure(reCtor);
    markClosure(promiseCtor);
    markClosure(symCtor);
    markClosure(bigIntCtor);
    markClosure(weakMapCtor);
    markClosure(weakSetCtor);
    markClosure(abCtor);
    markClosure(dvCtor);
    markClosure(proxyCtor);
    markClosure(fnCtor);
    markClosure(curNativeCl);
    markVal(mathVal);
    markVal(jsonVal);
    markVal(consoleVal);
    markVal(perfVal);
    markVal(dateVal);
    markVal(processVal);
    markVal(scriptArgsVal);
    markVal(reflectVal);
    markVal(requireVal);
    markVal(moduleVal);
    markVal(exportsVal);
    markVal(thrownVal);
    for (const auto& mt : microtasks) {
      markVal(mt.fn);
      markVal(mt.arg);
      markVal(mt.onFulfilled);
      markVal(mt.onRejected);
      markObj(mt.child);
    }
    for (const auto& tm : timers) {
      if (!tm.cancelled) {
        markVal(tm.fn);
        for (JSVal a : tm.args)
          markVal(a);
      }
    }
    for (auto& p : protos) {
      if (p->singleClosure)
        markClosure(p->singleClosure);
      for (JSVal v : p->vals)
        markVal(v);
      for (const PropIC& ic : p->propICs)
        for (u8 i = 0; i < ic.count; i++) {
          if (ic.entries[i].proto)
            markObj(ic.entries[i].proto);
          markVal(ic.entries[i].cachedVal);
        }
      for (const CallIC& ic : p->callICs)
        for (u8 i = 0; i < ic.count; i++)
          markVal(ic.targets[i]);
    }

    // Ephemeron fixed-point marking for live WeakMaps (Hayes 1997):
    // if both WeakMap and a key are reachable, mark its associated value!
    if (!weakMaps.empty()) {
      for (bool chg = true; chg;) {
        chg = false;
        for (auto& kv : weakMaps) {
          if (!(kv.first->flags & (GC_MARK | GC_PIN)))
            continue;
          for (const auto& e : kv.second.entries) {
            if (isValMarked(e.first) && !isValMarked(e.second)) {
              markVal(e.second);
              chg = true;
            }
          }
        }
      }
    }
    // Prune unmarked weak keys before sweep!
    for (auto& kv : weakMaps) {
      if (!(kv.first->flags & (GC_MARK | GC_PIN)))
        continue;
      auto& mp = kv.second.entries;
      for (auto it = mp.begin(); it != mp.end();)
        if (!isValMarked(it->first))
          it = mp.erase(it);
        else
          ++it;
    }
    for (auto& kv : weakSets) {
      if (!(kv.first->flags & (GC_MARK | GC_PIN)))
        continue;
      auto& st = kv.second.entries;
      for (auto it = st.begin(); it != st.end();)
        if (!isValMarked(*it))
          it = st.erase(it);
        else
          ++it;
    }

    // Sweep pools (reclaim completely-dead object slabs directly for bump-pointer refill!)
    objBump = objEnd = nullptr;
    objPool.freeList = nullptr;
    size_t objLive = 0;
    for (size_t ci = 0; ci < objPool.chunks.size(); ci++) {
      if (objPool.chunkEmpty[ci])
        continue;
      JSObject* c = objPool.chunks[ci];
      size_t chunkLive = 0;
      for (size_t i = 0; i < 4096; i++) {
        JSObject& o = c[i];
        u32 fl = o.flags;
        if (!(fl & GC_LIVE))
          continue;
        if (fl & (GC_MARK | GC_PIN)) {
          o.flags = fl & ~GC_MARK;
          chunkLive++;
        } else {
          if (fl & (OBJ_HAS_ACC | OBJ_HAS_META | OBJ_NATIVE)) {
            if (fl & OBJ_HAS_ACC)
              accessors.erase(&o);
            if (fl & OBJ_HAS_META)
              propMeta.erase(&o);
            if (fl & OBJ_NATIVE) {
              maps.erase(&o);
              sets.erase(&o);
              regexps.erase(&o);
              weakMaps.erase(&o);
              weakSets.erase(&o);
              if (auto abit = arrayBuffers.find(&o); abit != arrayBuffers.end()) {
                std::free(abit->second.data);
                arrayBuffers.erase(abit);
              }
              dataViews.erase(&o);
              proxies.erase(&o);
              promises.erase(&o);
              gens.erase(&o);
            }
          }
          if (o.slots && o.slots != o.inlineSlots)
            delete[] o.slots;
          o.slots = nullptr;
          o.flags = 0;
        }
      }
      objLive += chunkLive;
      if (chunkLive == 0) {
        objPool.chunkEmpty[ci] = 1;
        objPool.emptyChunks.push_back(ci);
      } else {
        for (size_t i = 0; i < 4096; i++) {
          if (!(c[i].flags & GC_LIVE)) {
            c[i].nextFree = objPool.freeList;
            objPool.freeList = &c[i];
          }
        }
      }
    }
    objPool.live = objLive;
    for (JSArray* c : arrPool.chunks)
      for (size_t i = 0; i < 2048; i++) {
        JSArray& a = c[i];
        if (!(a.flags & GC_LIVE))
          continue;
        if (a.flags & (GC_MARK | GC_PIN))
          a.flags &= ~GC_MARK;
        else {
          std::free(a.data);
          a.data = nullptr;
          a.len = a.cap = 0;
          a.flags = 0;
          a.nextFree = arrPool.freeList;
          arrPool.freeList = &a;
          arrPool.live--;
        }
      }
    for (JSTypedArray* c : taPool.chunks)
      for (size_t i = 0; i < 1024; i++) {
        JSTypedArray& t = c[i];
        if (!(t.flags & GC_LIVE))
          continue;
        if (t.flags & (GC_MARK | GC_PIN))
          t.flags &= ~GC_MARK;
        else {
          if (t.data && !t.backing && !t.bufferObj)
            std::free(t.data);
          t.data = nullptr;
          t.backing = nullptr;
          t.bufferObj = nullptr;
          t.len = 0;
          t.byteOffset = 0;
          t.flags = 0;
          t.nextFree = taPool.freeList;
          taPool.freeList = &t;
          taPool.live--;
        }
      }
    for (JSString* c : strPool.chunks)
      for (size_t i = 0; i < 2048; i++) {
        JSString& s = c[i];
        if (!(s.flags & GC_LIVE))
          continue;
        if (s.flags & (GC_MARK | GC_PIN))
          s.flags &= ~GC_MARK;
        else {
          std::free(s.data);
          s.data = nullptr;
          s.len = 0;
          s.flags = 0;
          s.nextFree = strPool.freeList;
          strPool.freeList = &s;
          strPool.live--;
        }
      }
    for (JSClosure* c : clPool.chunks)
      for (size_t i = 0; i < 1024; i++) {
        JSClosure& cl = c[i];
        if (!(cl.flags & GC_LIVE))
          continue;
        if (cl.flags & (GC_MARK | GC_PIN))
          cl.flags &= ~GC_MARK;
        else {
          std::free(cl.upvals);
          cl.upvals = nullptr;
          cl.props = nullptr;
          cl.superProto = nullptr;
          cl.flags = 0;
          cl.nextFree = clPool.freeList;
          clPool.freeList = &cl;
          clPool.live--;
        }
      }
    for (Upval* c : uvPool.chunks)
      for (size_t i = 0; i < 1024; i++) {
        Upval& u = c[i];
        if (!(u.flags & GC_LIVE))
          continue;
        if (u.flags & (GC_MARK | GC_PIN))
          u.flags &= ~GC_MARK;
        else {
          u.val = JS_UNDEF;
          u.flags = 0;
          u.nextFree = uvPool.freeList;
          uvPool.freeList = &u;
          uvPool.live--;
        }
      }
    for (JSBigInt* c : biPool.chunks)
      for (size_t i = 0; i < 1024; i++) {
        JSBigInt& b = c[i];
        if (!(b.flags & GC_LIVE))
          continue;
        if (b.flags & (GC_MARK | GC_PIN))
          b.flags &= ~GC_MARK;
        else {
          std::free(b.limbs);
          b.limbs = nullptr;
          b.len = b.neg = b.flags = 0;
          b.nextFree = biPool.freeList;
          biPool.freeList = &b;
          biPool.live--;
        }
      }
    allocSinceGC = 0;
    size_t liveAll = objPool.live + arrPool.live + taPool.live + strPool.live + clPool.live + uvPool.live + biPool.live;
    gcThreshold = std::max<size_t>(131072, liveAll * 2);
  }

  inline void maybeGC() {
    if (gcEnabled && allocSinceGC >= gcThreshold)
      collectGC();
  }

  // --- Interning, Symbols, BigInts, Shapes & Object Allocation ---
  u32 internProp(const std::string& s) {
    auto [it, ins] = propIds.emplace(s, (u32)propNames.size());
    if (ins) {
      propNames.push_back(s);
      JSString* js = newStringRaw(s.data(), (u32)s.size(), true);
      propStrs.push_back(js);
      propIsSym.push_back(0);
      propSymId.push_back(0);
    }
    return it->second;
  }
  u32 newSymbol(std::string desc, bool hasDesc) {
    u32 id = (u32)symbols.size();
    u32 pid = (u32)propNames.size();
    propNames.push_back(desc);
    propStrs.push_back(newStringRaw(desc.data(), (u32)desc.size(), true));
    propIsSym.push_back(1);
    propSymId.push_back(id);
    symbols.push_back(JSSymbol{std::move(desc), hasDesc, pid});
    return id;
  }
  u32 propKeyId(JSVal k) {
    if (isSym(k))
      return symbols[asSym(k)].propId;
    return internProp(toString(k));
  }
  JSVal propKeyToVal(u32 pid) {
    if (pid < propIsSym.size() && propIsSym[pid])
      return fromSym(propSymId[pid]);
    return fromPtr(TAG_STR, propStrs[pid]);
  }
  JSVal newBigInt(const BigNum& bn, bool pin = false) {
    hasAnyBigInt = true;
    if (bn.isZero())
      return JS_BIGINT_ZERO;
    allocSinceGC++;
    JSBigInt* b = biPool.alloc();
    b->len = (u32)bn.limbs.size();
    b->limbs = (uint32_t*)std::malloc(b->len * sizeof(uint32_t));
    memcpy(b->limbs, bn.limbs.data(), b->len * sizeof(uint32_t));
    b->neg = bn.neg ? 1u : 0u;
    b->flags = GC_LIVE | (pin ? GC_PIN : 0u);
    return fromBigIntPtr(b);
  }
  JSObject* newArrayBuffer(u32 byteLen) {
    JSObject* o = newObject(0, abProto);
    o->flags |= OBJ_NATIVE;
    uint8_t* data = (uint8_t*)std::calloc(byteLen ? byteLen : 1, 1);
    arrayBuffers[o] = JSArrayBuffer{data, byteLen};
    return o;
  }
  JSObject* getTypedBuffer(JSTypedArray* t) {
    if (t->bufferObj)
      return t->bufferObj;
    if (t->backing) {
      t->bufferObj = getTypedBuffer(t->backing);
      return t->bufferObj;
    }
    JSObject* ab = newObject(0, abProto);
    ab->flags |= OBJ_NATIVE;
    arrayBuffers[ab] = JSArrayBuffer{(uint8_t*)t->data, t->len * taElemSize(t->kind)};
    t->bufferObj = ab;
    return ab;
  }
  u32 internGlobal(const std::string& s) {
    auto [it, ins] = globalIds.emplace(s, (u32)globals.size());
    if (ins) {
      globals.push_back(JS_UNDEF);
      globalConst.push_back(0);
    }
    return it->second;
  }
  void markShapeNonNum(u32 sid, u64 bits) {
    if (!bits)
      return;
    std::vector<u32> wl = {sid};
    bool bumped = false;
    while (!wl.empty()) {
      u32 cur = wl.back();
      wl.pop_back();
      Shape& sh = shapes[cur];
      if ((sh.nonNumMask & bits) == bits)
        continue;
      sh.nonNumMask |= bits;
      bumped = true;
      for (auto& kv : sh.trans)
        wl.push_back(kv.second);
    }
    if (bumped)
      numFieldEpoch++;
  }
  inline void noteShapeWrite(u32 sid, u32 slot, JSVal v) {
    if (!isNum(v) && slot < 64) {
      u64 bit = 1ULL << slot;
      if (!(shapes[sid].nonNumMask & bit))
        markShapeNonNum(sid, bit);
    }
  }
  u32 transitionShape(u32 sid, u32 pid) {
    auto it = shapes[sid].trans.find(pid);
    if (it != shapes[sid].trans.end()) {
      u32 nsid = it->second;
      u64 inherited = shapes[sid].nonNumMask;
      if ((shapes[nsid].nonNumMask & inherited) != inherited)
        markShapeNonNum(nsid, inherited);
      return nsid;
    }
    Shape ns = shapes[sid];
    ns.id = (u32)shapes.size();
    ns.trans.clear();
    ns.propSlot[pid] = ns.nslots++;
    ns.propOrder.push_back(pid);
    shapes[sid].trans[pid] = ns.id;
    shapes.push_back(std::move(ns));
    return (u32)shapes.size() - 1;
  }
  void markProtoChain(JSObject* p) {
    while (p && !(p->flags & OBJ_PROTO)) {
      p->flags |= OBJ_PROTO;
      p = p->proto;
    }
  }
  void refillObjBump() {
    maybeGC();
    JSObject* mem = objPool.allocChunk();
    objBump = mem;
    objEnd = mem + 4096;
    allocSinceGC += 4096;
  }
  JSObject* newObject(u32 sid = 0, JSObject* proto = nullptr) {
    JSObject* o = nullptr;
    if (objBump < objEnd) {
      o = objBump++;
    } else if (objPool.freeList) {
      allocSinceGC++;
      o = objPool.alloc();
    } else {
      refillObjBump();
      o = objBump++;
    }
    o->shapeId = sid;
    u32 need = shapes[sid].nslots;
    if (need <= INLINE_SLOTS) {
      o->cap = INLINE_SLOTS;
      o->slots = o->inlineSlots;
      for (u32 i = 0; i < need; i++)
        o->inlineSlots[i] = JS_UNDEF;
    } else {
      o->cap = need;
      o->slots = new JSVal[need];
      std::fill(o->slots, o->slots + need, JS_UNDEF);
    }
    o->proto = proto ? proto : objProto;
    o->flags = GC_LIVE;
    return o;
  }
  JSArray* newArray(u32 n = 0) {
    allocSinceGC++;
    JSArray* a = arrPool.alloc();
    u32 cap = n > 4 ? n : 4;
    a->data = (JSVal*)std::malloc(cap * sizeof(JSVal));
    for (u32 i = 0; i < n; i++)
      a->data[i] = JS_UNDEF;
    a->len = n;
    a->cap = cap;
    a->flags = GC_LIVE;
    return a;
  }
  void arrEnsure(JSArray* a, u32 need) {
    if (need <= a->cap)
      return;
    u32 ncap = std::max(a->cap ? a->cap * 2 : 4u, need);
    a->data = (JSVal*)std::realloc(a->data, ncap * sizeof(JSVal));
    a->cap = ncap;
  }
  JSTypedArray* newTypedArray(u32 k, u32 len) {
    allocSinceGC++;
    JSTypedArray* t = taPool.alloc();
    t->kind = k;
    t->len = len;
    t->data = std::calloc(len ? len : 1, taElemSize(k));
    t->backing = nullptr;
    t->flags = GC_LIVE;
    t->bufferObj = nullptr;
    t->byteOffset = 0;
    return t;
  }
  JSTypedArray* newTypedFromBuffer(u32 k, JSObject* abObj, u32 byteOff, u32 len) {
    allocSinceGC++;
    JSTypedArray* t = taPool.alloc();
    t->kind = k;
    t->len = len;
    t->data = arrayBuffers[abObj].data + byteOff;
    t->backing = nullptr;
    t->flags = GC_LIVE;
    t->bufferObj = abObj;
    t->byteOffset = byteOff;
    return t;
  }
  JSTypedArray* newTypedView(JSTypedArray* base, u32 off, u32 len) {
    allocSinceGC++;
    JSTypedArray* t = taPool.alloc();
    t->kind = base->kind;
    t->len = len;
    t->data = (char*)base->data + (size_t)off * taElemSize(base->kind);
    t->backing = base->backing ? base->backing : base;
    t->flags = GC_LIVE;
    t->bufferObj = base->bufferObj;
    t->byteOffset = base->byteOffset + off * taElemSize(base->kind);
    return t;
  }
  JSString* newStringRaw(const char* p, u32 len, bool pin = false) {
    allocSinceGC++;
    JSString* s = strPool.alloc();
    s->data = (char*)std::malloc((size_t)len + 1);
    if (len)
      memcpy(s->data, p, len);
    s->data[len] = '\0';
    s->len = len;
    s->hash = hashBytes(s->data, len);
    s->flags = GC_LIVE | (pin ? GC_PIN : 0);
    return s;
  }
  JSString* newString(std::string_view sv, bool pin = false) { return newStringRaw(sv.data(), (u32)sv.size(), pin); }
  Upval* newUpval(JSVal init = JS_UNDEF) {
    allocSinceGC++;
    Upval* u = uvPool.alloc();
    u->val = init;
    u->flags = GC_LIVE;
    return u;
  }
  JSClosure* newClosure(JSProto* p, JSNativeFn nat = nullptr, u32 nup = 0) {
    allocSinceGC++;
    JSClosure* cl = clPool.alloc();
    cl->proto = p;
    cl->native = nat;
    cl->nupvals = nup;
    cl->upvals = nup ? (Upval**)std::calloc(nup, sizeof(Upval*)) : nullptr;
    cl->flags = GC_LIVE;
    cl->props = nullptr;
    cl->superCtor = JS_UNDEF;
    cl->superProto = nullptr;
    if (p) {
      p->closureCount++;
      p->singleClosure = (p->closureCount == 1) ? cl : nullptr;
    }
    return cl;
  }

  // --- IC Recording ---
  static void recPropOwn(PropIC* ic, u32 sid, u32 slot, JSVal val) {
    if (!ic || ic->mega)
      return;
    for (u8 i = 0; i < ic->count; i++)
      if (ic->entries[i].kind == PK_OWN && ic->entries[i].shapeId == sid) {
        ic->entries[i].slot = slot;
        if (!isNum(val))
          ic->entries[i].allNum = false;
        return;
      }
    if (ic->count >= MAX_PIC) {
      ic->mega = true;
      return;
    }
    PropICEntry& e = ic->entries[ic->count++];
    e.kind = PK_OWN;
    e.shapeId = sid;
    e.slot = slot;
    e.proto = nullptr;
    e.allNum = isNum(val);
  }
  void recPropProto(PropIC* ic, u32 sid, JSObject* proto, JSVal val) {
    if (!ic || ic->mega)
      return;
    for (u8 i = 0; i < ic->count; i++)
      if (ic->entries[i].kind == PK_PROTO && ic->entries[i].shapeId == sid && ic->entries[i].proto == proto) {
        ic->entries[i].epoch = protoEpoch;
        ic->entries[i].cachedVal = val;
        return;
      }
    if (ic->count >= MAX_PIC) {
      ic->mega = true;
      return;
    }
    PropICEntry& e = ic->entries[ic->count++];
    e.kind = PK_PROTO;
    e.shapeId = sid;
    e.proto = proto;
    e.epoch = protoEpoch;
    e.cachedVal = val;
  }
  static void recPropTrans(PropIC* ic, u32 fromSid, u32 toSid, u32 slot) {
    if (!ic || ic->mega)
      return;
    for (u8 i = 0; i < ic->count; i++)
      if (ic->entries[i].kind == PK_TRANS && ic->entries[i].shapeId == fromSid)
        return;
    if (ic->count >= MAX_PIC) {
      ic->mega = true;
      return;
    }
    PropICEntry& e = ic->entries[ic->count++];
    e.kind = PK_TRANS;
    e.shapeId = fromSid;
    e.newShapeId = toSid;
    e.slot = slot;
  }
  static void recElem(ElemIC* ic, u32 k) {
    if (!ic)
      return;
    if (ic->kind == IC_UNINIT)
      ic->kind = k;
    else if (ic->kind != k)
      ic->kind = IC_MEGA;
  }
  static void recCall(CallIC* ic, JSVal callee) {
    if (!ic || ic->mega || !isTag(callee, TAG_FUNC))
      return;
    for (u8 i = 0; i < ic->count; i++)
      if (ic->targets[i] == callee)
        return;
    if (ic->count >= MAX_PIC) {
      ic->mega = true;
      return;
    }
    ic->targets[ic->count++] = callee;
  }

  void defineAccessor(JSObject* o, u32 pid, JSVal fn, bool isSet) {
    o->flags |= OBJ_HAS_ACC;
    if (!(o->flags & OBJ_HAS_ACC)) {
      o->flags |= OBJ_HAS_ACC;
      Shape ns = shapes[o->shapeId];
      ns.trans.clear();
      u32 nsid = (u32)shapes.size();
      ns.id = nsid;
      shapes.push_back(std::move(ns));
      o->shapeId = nsid;
    }
    auto it = shapes[o->shapeId].propSlot.find(pid);
    if (it != shapes[o->shapeId].propSlot.end()) {
      shapes[o->shapeId].propSlot.erase(it);
      auto& ord = shapes[o->shapeId].propOrder;
      ord.erase(std::remove(ord.begin(), ord.end(), pid), ord.end());
    }
    if (o->flags & OBJ_PROTO)
      protoEpoch++;
    Accessor& acc = accessors[o][pid];
    if (isSet)
      acc.setter = fn;
    else
      acc.getter = fn;
  }

  // --- Property, Proxy, BigInt & Element Operations ---
  JSVal newErrorObj(const char* name, const std::string& msg) {
    JSObject* o = newObject(0, objProto);
    JSVal ov = fromPtr(TAG_OBJ, o);
    GcFrame gf{gcTop, &ov, 1};
    gcTop = &gf;
    setObjProp(o, propName, fromPtr(TAG_STR, newString(name)));
    setObjProp(o, propMessage, fromPtr(TAG_STR, newString(msg)));
    gcTop = gf.prev;
    return ov;
  }
  [[noreturn]] void throwTypeError(const std::string& msg) { throwVal(newErrorObj("TypeError", msg)); }
  [[noreturn]] void throwRangeError(const std::string& msg) { throwVal(newErrorObj("RangeError", msg)); }
  [[noreturn]] void throwSyntaxError(const std::string& msg) { throwVal(newErrorObj("SyntaxError", msg)); }

  bool isPropEnumerable(JSObject* o, u32 pid) {
    if (!(o->flags & OBJ_HAS_META))
      return true;
    auto it = propMeta.find(o);
    if (it == propMeta.end())
      return true;
    auto pit = it->second.find(pid);
    return pit == it->second.end() ? true : pit->second.enumerable;
  }
  bool isPropWritable(JSObject* o, u32 pid) {
    if (o->flags & OBJ_FROZEN)
      return false;
    if (!(o->flags & OBJ_HAS_META))
      return true;
    auto it = propMeta.find(o);
    if (it == propMeta.end())
      return true;
    auto pit = it->second.find(pid);
    return pit == it->second.end() ? true : pit->second.writable;
  }
  bool isPropConfigurable(JSObject* o, u32 pid) {
    if (o->flags & OBJ_FROZEN)
      return false;
    if (!(o->flags & OBJ_HAS_META))
      return true;
    auto it = propMeta.find(o);
    if (it == propMeta.end())
      return true;
    auto pit = it->second.find(pid);
    return pit == it->second.end() ? true : pit->second.configurable;
  }

  JSVal proxyGet(JSObject* pObj, JSVal keyVal, JSVal receiver) {
    auto it = proxies.find(pObj);
    if (it == proxies.end())
      return JS_UNDEF;
    JSVal target = it->second.target, handler = it->second.handler;
    JSVal trap = getProp(handler, propGet);
    if (isTag(trap, TAG_FUNC)) {
      JSVal a[3] = {target, keyVal, receiver};
      return call(trap, handler, a, 3);
    }
    return isSym(keyVal) ? getProp(target, propKeyId(keyVal)) : getElem(target, keyVal);
  }
  bool proxySet(JSObject* pObj, JSVal keyVal, JSVal val, JSVal receiver) {
    auto it = proxies.find(pObj);
    if (it == proxies.end())
      return false;
    JSVal target = it->second.target, handler = it->second.handler;
    JSVal trap = getProp(handler, propSet);
    if (isTag(trap, TAG_FUNC)) {
      JSVal a[4] = {target, keyVal, val, receiver};
      return isTruthy(call(trap, handler, a, 4));
    }
    if (isSym(keyVal))
      return setPropBool(target, propKeyId(keyVal), val);
    setElem(target, keyVal, val);
    return true;
  }
  bool proxyHas(JSObject* pObj, JSVal keyVal) {
    auto it = proxies.find(pObj);
    if (it == proxies.end())
      return false;
    JSVal target = it->second.target, handler = it->second.handler;
    JSVal trap = getProp(handler, propHas);
    if (isTag(trap, TAG_FUNC)) {
      JSVal a[2] = {target, keyVal};
      return isTruthy(call(trap, handler, a, 2));
    }
    return evalBin(B_IN, keyVal, target) == JS_TRUE;
  }
  bool proxyDelete(JSObject* pObj, JSVal keyVal) {
    auto it = proxies.find(pObj);
    if (it == proxies.end())
      return false;
    JSVal target = it->second.target, handler = it->second.handler;
    JSVal trap = getProp(handler, propDeleteProperty);
    if (isTag(trap, TAG_FUNC)) {
      JSVal a[2] = {target, keyVal};
      return isTruthy(call(trap, handler, a, 2));
    }
    return delElem(target, keyVal) == JS_TRUE;
  }
  JSVal proxyApply(JSObject* pObj, JSVal thisVal, const JSVal* args, u32 argc) {
    auto it = proxies.find(pObj);
    if (it == proxies.end())
      return JS_UNDEF;
    JSVal target = it->second.target, handler = it->second.handler;
    JSVal trap = getProp(handler, propApply);
    if (isTag(trap, TAG_FUNC)) {
      JSArray* arr = newArray(argc);
      for (u32 i = 0; i < argc; i++)
        arr->data[i] = args[i];
      JSVal a[3] = {target, thisVal, fromPtr(TAG_ARR, arr)};
      return call(trap, handler, a, 3);
    }
    return call(target, thisVal, args, argc);
  }
  JSVal proxyConstruct(JSObject* pObj, const JSVal* args, u32 argc, JSVal newTarget) {
    auto it = proxies.find(pObj);
    if (it == proxies.end())
      return JS_UNDEF;
    JSVal target = it->second.target, handler = it->second.handler;
    JSVal trap = getProp(handler, propConstruct);
    if (isTag(trap, TAG_FUNC)) {
      JSArray* arr = newArray(argc);
      for (u32 i = 0; i < argc; i++)
        arr->data[i] = args[i];
      JSVal a[3] = {target, fromPtr(TAG_ARR, arr), newTarget};
      return call(trap, handler, a, 3);
    }
    return construct(target, args, argc);
  }

  JSVal getObjProp(JSObject* o, u32 pid, PropIC* ic = nullptr, JSVal receiver = 0) {
    if (o->flags & OBJ_PROXY) {
      if (ic)
        ic->mega = true;
      return proxyGet(o, propKeyToVal(pid), receiver ? receiver : fromPtr(TAG_OBJ, o));
    }
    if (pid == propProto)
      return o->proto ? fromPtr(TAG_OBJ, o->proto) : JS_NULL;
    if (ic && !ic->mega && !(o->flags & OBJ_HAS_ACC) && receiver == 0) {
      for (u8 i = 0; i < ic->count; i++) {
        PropICEntry& e = ic->entries[i];
        if (e.kind == PK_OWN && e.shapeId == o->shapeId) {
          JSVal v = o->slots[e.slot];
          if (!isNum(v))
            e.allNum = false;
          return v;
        }
        if (e.kind == PK_PROTO && e.shapeId == o->shapeId && e.proto == o->proto && e.epoch == protoEpoch)
          return e.cachedVal;
      }
    }
    JSVal rec = receiver ? receiver : fromPtr(TAG_OBJ, o);
    if (o->flags & OBJ_HAS_ACC) {
      auto ait = accessors.find(o);
      if (ait != accessors.end()) {
        auto pit = ait->second.find(pid);
        if (pit != ait->second.end()) {
          if (ic)
            ic->mega = true;
          return isTag(pit->second.getter, TAG_FUNC) ? call(pit->second.getter, rec, nullptr, 0) : JS_UNDEF;
        }
      }
    }
    auto it = shapes[o->shapeId].propSlot.find(pid);
    if (it != shapes[o->shapeId].propSlot.end()) {
      JSVal v = o->slots[it->second];
      if (!(o->flags & OBJ_HAS_ACC) && receiver == 0)
        recPropOwn(ic, o->shapeId, it->second, v);
      return v;
    }
    JSObject* p = o->proto;
    while (p) {
      if (p->flags & OBJ_PROXY)
        return proxyGet(p, propKeyToVal(pid), rec);
      if (p->flags & OBJ_HAS_ACC) {
        auto ait = accessors.find(p);
        if (ait != accessors.end()) {
          auto pit = ait->second.find(pid);
          if (pit != ait->second.end()) {
            if (ic)
              ic->mega = true;
            return isTag(pit->second.getter, TAG_FUNC) ? call(pit->second.getter, rec, nullptr, 0) : JS_UNDEF;
          }
        }
      }
      auto pit = shapes[p->shapeId].propSlot.find(pid);
      if (pit != shapes[p->shapeId].propSlot.end()) {
        JSVal v = p->slots[pit->second];
        markProtoChain(o->proto);
        if (receiver == 0)
          recPropProto(ic, o->shapeId, o->proto, v);
        return v;
      }
      p = p->proto;
    }
    markProtoChain(o->proto);
    if (receiver == 0)
      recPropProto(ic, o->shapeId, o->proto, JS_UNDEF);
    return JS_UNDEF;
  }

  JSVal getProp(JSVal objVal, u32 pid, PropIC* ic = nullptr) {
    if (isTag(objVal, TAG_OBJ))
      return getObjProp(asPtr<JSObject>(objVal), pid, ic);
    if (isTag(objVal, TAG_ARR)) {
      if (pid == propLength)
        return fromNum((double)asPtr<JSArray>(objVal)->len);
      return arrProto ? getObjProp(arrProto, pid, nullptr, objVal) : JS_UNDEF;
    }
    if (isTag(objVal, TAG_TYPED)) {
      JSTypedArray* t = asPtr<JSTypedArray>(objVal);
      if (pid == propLength)
        return fromNum((double)t->len);
      if (pid == propByteLength)
        return fromNum((double)t->len * taElemSize(t->kind));
      if (pid == propByteOffset)
        return fromNum((double)t->byteOffset);
      if (pid == propBuffer)
        return fromPtr(TAG_OBJ, getTypedBuffer(t));
      return taProto ? getObjProp(taProto, pid, nullptr, objVal) : JS_UNDEF;
    }
    if (isTag(objVal, TAG_STR)) {
      if (pid == propLength)
        return fromNum((double)asPtr<JSString>(objVal)->len);
      return strProto ? getObjProp(strProto, pid, nullptr, objVal) : JS_UNDEF;
    }
    if (isNum(objVal))
      return numProto ? getObjProp(numProto, pid, nullptr, objVal) : JS_UNDEF;
    if (isSym(objVal))
      return symProto ? getObjProp(symProto, pid, nullptr, objVal) : JS_UNDEF;
    if (isBigInt(objVal))
      return bigIntProto ? getObjProp(bigIntProto, pid, nullptr, objVal) : JS_UNDEF;
    if (isTag(objVal, TAG_FUNC)) {
      JSClosure* cl = asPtr<JSClosure>(objVal);
      if (cl->props) {
        JSVal v = getObjProp(cl->props, pid);
        if (v != JS_UNDEF)
          return v;
      }
      return fnProto ? getObjProp(fnProto, pid, nullptr, objVal) : JS_UNDEF;
    }
    return JS_UNDEF;
  }

  bool setObjPropBool(JSObject* o, u32 pid, JSVal val, PropIC* ic = nullptr, JSVal receiver = 0) {
    if (o->flags & OBJ_PROXY) {
      if (ic)
        ic->mega = true;
      return proxySet(o, propKeyToVal(pid), val, receiver ? receiver : fromPtr(TAG_OBJ, o));
    }
    if (pid == propProto) {
      if (o->flags & OBJ_FROZEN)
        return false;
      o->proto = isTag(val, TAG_OBJ) ? asPtr<JSObject>(val) : nullptr;
      if (o->proto)
        markProtoChain(o->proto);
      protoEpoch++;
      return true;
    }
    JSVal rec = receiver ? receiver : fromPtr(TAG_OBJ, o);
    for (JSObject* p = o; p; p = p->proto) {
      if (p->flags & OBJ_HAS_ACC) {
        auto ait = accessors.find(p);
        if (ait != accessors.end()) {
          auto pit = ait->second.find(pid);
          if (pit != ait->second.end()) {
            if (ic)
              ic->mega = true;
            if (isTag(pit->second.setter, TAG_FUNC)) {
              call(pit->second.setter, rec, &val, 1);
              return true;
            }
            return false;
          }
        }
      }
    }
    if (o->flags & OBJ_FROZEN) {
      if (ic)
        ic->mega = true;
      return false;
    }
    if (o->flags & OBJ_HAS_META) {
      if (!isPropWritable(o, pid)) {
        if (ic)
          ic->mega = true;
        return false;
      }
    }
    if (o->flags & OBJ_PROTO) {
      protoEpoch++;
      if (isTag(val, TAG_FUNC) && !asPtr<JSClosure>(val)->superProto)
        asPtr<JSClosure>(val)->superProto = o->proto;
    }
    auto it = shapes[o->shapeId].propSlot.find(pid);
    if (it != shapes[o->shapeId].propSlot.end()) {
      o->slots[it->second] = val;
      noteShapeWrite(o->shapeId, it->second, val);
      if (!(o->flags & OBJ_SLOW_SET))
        recPropOwn(ic, o->shapeId, it->second, val);
      return true;
    }
    u32 oldSid = o->shapeId;
    u32 nsid = transitionShape(oldSid, pid);
    u32 slot = shapes[nsid].propSlot[pid];
    if (slot >= o->cap) {
      u32 ncap = std::max(o->cap * 2, slot + 1);
      JSVal* ns = new JSVal[ncap];
      memcpy(ns, o->slots, o->cap * sizeof(JSVal));
      std::fill(ns + o->cap, ns + ncap, JS_UNDEF);
      if (o->slots != o->inlineSlots)
        delete[] o->slots;
      o->slots = ns;
      o->cap = ncap;
    }
    o->shapeId = nsid;
    o->slots[slot] = val;
    noteShapeWrite(nsid, slot, val);
    if (!(o->flags & OBJ_SLOW_SET))
      recPropTrans(ic, oldSid, nsid, slot);
    return true;
  }

  void setObjProp(JSObject* o, u32 pid, JSVal val, PropIC* ic = nullptr) {
    setObjPropBool(o, pid, val, ic);
  }

  bool setPropBool(JSVal objVal, u32 pid, JSVal val, PropIC* ic = nullptr) {
    if (isTag(objVal, TAG_OBJ))
      return setObjPropBool(asPtr<JSObject>(objVal), pid, val, ic);
    if (isTag(objVal, TAG_ARR) && pid == propLength) {
      JSArray* a = asPtr<JSArray>(objVal);
      u32 nlen = (u32)std::max<int64_t>(0, (int64_t)toNumber(val));
      if (nlen > a->len) {
        arrEnsure(a, nlen);
        for (u32 i = a->len; i < nlen; i++)
          a->data[i] = JS_UNDEF;
      }
      a->len = nlen;
      return true;
    }
    if (isTag(objVal, TAG_FUNC)) {
      JSClosure* cl = asPtr<JSClosure>(objVal);
      if (!cl->props)
        cl->props = newObject(0, fnProto);
      return setObjPropBool(cl->props, pid, val);
    }
    return false;
  }

  void setProp(JSVal objVal, u32 pid, JSVal val, PropIC* ic = nullptr) {
    setPropBool(objVal, pid, val, ic);
  }

  JSVal delProp(JSVal objVal, u32 pid) {
    if (!isTag(objVal, TAG_OBJ))
      return JS_TRUE;
    JSObject* o = asPtr<JSObject>(objVal);
    if (o->flags & OBJ_PROXY)
      return proxyDelete(o, propKeyToVal(pid)) ? JS_TRUE : JS_FALSE;
    if ((o->flags & OBJ_HAS_ACC) && accessors.count(o) && accessors[o].count(pid)) {
      if (!isPropConfigurable(o, pid))
        return JS_FALSE;
      accessors[o].erase(pid);
      if (o->flags & OBJ_HAS_META)
        propMeta[o].erase(pid);
      if (o->flags & OBJ_PROTO)
        protoEpoch++;
      return JS_TRUE;
    }
    if (!shapes[o->shapeId].propSlot.count(pid))
      return JS_TRUE;
    if (!isPropConfigurable(o, pid))
      return JS_FALSE;
    if (o->flags & OBJ_PROTO)
      protoEpoch++;
    std::vector<std::pair<u32, JSVal>> keep;
    for (u32 p : shapes[o->shapeId].propOrder)
      if (p != pid)
        keep.push_back({p, o->slots[shapes[o->shapeId].propSlot[p]]});
    u32 sid = 0;
    for (auto& kv : keep)
      sid = transitionShape(sid, kv.first);
    o->shapeId = sid;
    if (keep.size() <= INLINE_SLOTS && o->slots != o->inlineSlots) {
      delete[] o->slots;
      o->slots = o->inlineSlots;
      o->cap = INLINE_SLOTS;
    }
    for (size_t i = 0; i < keep.size(); i++) {
      o->slots[i] = keep[i].second;
      noteShapeWrite(sid, (u32)i, keep[i].second);
    }
    for (u32 i = (u32)keep.size(); i < o->cap; i++)
      o->slots[i] = JS_UNDEF;
    if (o->flags & OBJ_HAS_META)
      propMeta[o].erase(pid);
    return JS_TRUE;
  }

  JSVal getElem(JSVal objVal, JSVal idxVal, ElemIC* ic = nullptr) {
    if (isTag(objVal, TAG_TYPED)) {
      JSTypedArray* t = asPtr<JSTypedArray>(objVal);
      if (isSym(idxVal))
        return getProp(objVal, propKeyId(idxVal));
      recElem(ic, t->kind);
      int64_t i = (int64_t)toNumber(idxVal);
      if (i < 0 || (uint64_t)i >= t->len)
        return JS_UNDEF;
      switch (t->kind) {
      case TA_F64: return fromNum(((double*)t->data)[i]);
      case TA_I32: return fromNum((double)((int32_t*)t->data)[i]);
      case TA_U8: return fromNum((double)((uint8_t*)t->data)[i]);
      case TA_F32: return fromNum((double)((float*)t->data)[i]);
      case TA_U32: return fromNum((double)((uint32_t*)t->data)[i]);
      case TA_I16: return fromNum((double)((int16_t*)t->data)[i]);
      case TA_U16: return fromNum((double)((uint16_t*)t->data)[i]);
      default: return fromNum((double)((int8_t*)t->data)[i]);
      }
    }
    if (isTag(objVal, TAG_ARR)) {
      JSArray* a = asPtr<JSArray>(objVal);
      if (isSym(idxVal))
        return getProp(objVal, propKeyId(idxVal));
      recElem(ic, EK_ARR);
      if (isTag(idxVal, TAG_STR)) {
        std::string_view sv = strView(asPtr<JSString>(idxVal));
        if (sv == "length")
          return fromNum((double)a->len);
      }
      double d = toNumber(idxVal);
      int64_t i = (int64_t)d;
      return (i >= 0 && (double)i == d && (uint64_t)i < a->len) ? a->data[(size_t)i] : JS_UNDEF;
    }
    if (isTag(objVal, TAG_STR)) {
      if (isSym(idxVal))
        return getProp(objVal, propKeyId(idxVal));
      JSString* s = asPtr<JSString>(objVal);
      int64_t i = (int64_t)toNumber(idxVal);
      if (i < 0 || (uint64_t)i >= s->len)
        return JS_UNDEF;
      return fromPtr(TAG_STR, newStringRaw(s->data + i, 1));
    }
    if (isTag(objVal, TAG_OBJ)) {
      JSObject* o = asPtr<JSObject>(objVal);
      if (o->flags & OBJ_PROXY)
        return proxyGet(o, isSym(idxVal) ? idxVal : fromPtr(TAG_STR, newString(toString(idxVal))), objVal);
      return getObjProp(o, propKeyId(idxVal));
    }
    if (isTag(objVal, TAG_FUNC))
      return getProp(objVal, propKeyId(idxVal));
    return JS_UNDEF;
  }

  void setElem(JSVal objVal, JSVal idxVal, JSVal val, ElemIC* ic = nullptr) {
    if (isTag(objVal, TAG_TYPED)) {
      JSTypedArray* t = asPtr<JSTypedArray>(objVal);
      recElem(ic, t->kind);
      int64_t i = (int64_t)toNumber(idxVal);
      if (i < 0 || (uint64_t)i >= t->len)
        return;
      switch (t->kind) {
      case TA_F64: ((double*)t->data)[i] = toNumber(val); break;
      case TA_I32: ((int32_t*)t->data)[i] = toInt32(val); break;
      case TA_U8: ((uint8_t*)t->data)[i] = (uint8_t)(toInt32(val) & 0xff); break;
      case TA_F32: ((float*)t->data)[i] = (float)toNumber(val); break;
      case TA_U32: ((uint32_t*)t->data)[i] = (uint32_t)toInt32(val); break;
      case TA_I16: ((int16_t*)t->data)[i] = (int16_t)toInt32(val); break;
      case TA_U16: ((uint16_t*)t->data)[i] = (uint16_t)toInt32(val); break;
      default: ((int8_t*)t->data)[i] = (int8_t)toInt32(val); break;
      }
    } else if (isTag(objVal, TAG_ARR)) {
      JSArray* a = asPtr<JSArray>(objVal);
      recElem(ic, EK_ARR);
      int64_t i = (int64_t)toNumber(idxVal);
      if (i < 0)
        return;
      if ((uint64_t)i >= a->len) {
        arrEnsure(a, (u32)i + 1);
        for (u32 k = a->len; k < (u32)i; k++)
          a->data[k] = JS_UNDEF;
        a->len = (u32)i + 1;
      }
      a->data[(size_t)i] = val;
    } else if (isTag(objVal, TAG_OBJ)) {
      JSObject* o = asPtr<JSObject>(objVal);
      if (o->flags & OBJ_PROXY) {
        proxySet(o, isSym(idxVal) ? idxVal : fromPtr(TAG_STR, newString(toString(idxVal))), val, objVal);
        return;
      }
      setObjProp(o, propKeyId(idxVal), val);
    } else if (isTag(objVal, TAG_FUNC)) {
      setProp(objVal, propKeyId(idxVal), val);
    }
  }

  JSVal delElem(JSVal objVal, JSVal idxVal) {
    if (isTag(objVal, TAG_ARR)) {
      JSArray* a = asPtr<JSArray>(objVal);
      int64_t i = (int64_t)toNumber(idxVal);
      if (i >= 0 && (uint64_t)i < a->len)
        a->data[i] = JS_UNDEF;
      return JS_TRUE;
    }
    if (isTag(objVal, TAG_OBJ)) {
      JSObject* o = asPtr<JSObject>(objVal);
      if (o->flags & OBJ_PROXY)
        return proxyDelete(o, isSym(idxVal) ? idxVal : fromPtr(TAG_STR, newString(toString(idxVal)))) ? JS_TRUE : JS_FALSE;
      return delProp(objVal, propKeyId(idxVal));
    }
    return JS_TRUE;
  }

  JSVal toPrimitive(JSVal v, const char* hint) {
    if (!isTag(v, TAG_OBJ))
      return v;
    JSVal fn = getObjProp(asPtr<JSObject>(v), propSymToPrimitive);
    if (isTag(fn, TAG_FUNC)) {
      JSVal h = fromPtr(TAG_STR, newString(hint));
      return call(fn, v, &h, 1);
    }
    return v;
  }
  double toNumberVal(JSVal v) {
    if (isTag(v, TAG_OBJ))
      v = toPrimitive(v, "number");
    if (isBigInt(v) || isSym(v))
      throwTypeError("Cannot convert BigInt or Symbol to a number");
    return toNumber(v);
  }

  std::string toString(JSVal v) {
    if (isNum(v)) {
      double d = asNum(v);
      if (std::isnan(d))
        return "NaN";
      if (std::isinf(d))
        return d < 0 ? "-Infinity" : "Infinity";
      if (d == 0.0)
        return "0";
      if (d >= -9007199254740992.0 && d <= 9007199254740992.0) {
        int64_t iv = (int64_t)d;
        if ((double)iv == d)
          return std::to_string(iv);
      }
      char buf[64];
      snprintf(buf, sizeof buf, "%.15g", d);
      return buf;
    }
    if (isTag(v, TAG_STR))
      return std::string(strView(asPtr<JSString>(v)));
    if (v == JS_UNDEF)
      return "undefined";
    if (v == JS_NULL)
      return "null";
    if (v == JS_TRUE)
      return "true";
    if (v == JS_FALSE)
      return "false";
    if (isBigInt(v))
      return bnToStr(bnFromVal(v), 10);
    if (isSym(v)) {
      const JSSymbol& s = symbols[asSym(v)];
      return "Symbol(" + (s.hasDesc ? s.desc : std::string()) + ")";
    }
    if (isTag(v, TAG_ARR)) {
      JSArray* a = asPtr<JSArray>(v);
      std::string out;
      for (u32 i = 0; i < a->len; i++) {
        if (i)
          out.push_back(',');
        if (!isNullish(a->data[i]))
          out += toString(a->data[i]);
      }
      return out;
    }
    if (isTag(v, TAG_OBJ)) {
      JSObject* o = asPtr<JSObject>(v);
      JSVal prim = toPrimitive(v, "string");
      if (prim != v)
        return toString(prim);
      JSVal nm = getObjProp(o, propName);
      JSVal ms = getObjProp(o, propMessage);
      if (isTag(nm, TAG_STR) && isTag(ms, TAG_STR))
        return std::string(strView(asPtr<JSString>(nm))) + ": " + std::string(strView(asPtr<JSString>(ms)));
      JSVal tag = getObjProp(o, propSymToStringTag);
      if (isTag(tag, TAG_STR))
        return "[object " + std::string(strView(asPtr<JSString>(tag))) + "]";
      return "[object Object]";
    }
    return isTag(v, TAG_TYPED) ? "[object TypedArray]" : "[Function]";
  }

  bool isInstanceOf(JSVal lhs, JSVal rhs) {
    if (!isTag(rhs, TAG_FUNC))
      return false;
    JSClosure* ctor = asPtr<JSClosure>(rhs);
    if (ctor == arrayCtor)
      return isTag(lhs, TAG_ARR);
    if (ctor == fnCtor)
      return isTag(lhs, TAG_FUNC);
    if (ctor == f64Ctor)
      return isTag(lhs, TAG_TYPED) && asPtr<JSTypedArray>(lhs)->kind == TA_F64;
    if (ctor == i32Ctor)
      return isTag(lhs, TAG_TYPED) && asPtr<JSTypedArray>(lhs)->kind == TA_I32;
    if (ctor == u8Ctor)
      return isTag(lhs, TAG_TYPED) && asPtr<JSTypedArray>(lhs)->kind == TA_U8;
    if (ctor == f32Ctor)
      return isTag(lhs, TAG_TYPED) && asPtr<JSTypedArray>(lhs)->kind == TA_F32;
    if (ctor == u32Ctor)
      return isTag(lhs, TAG_TYPED) && asPtr<JSTypedArray>(lhs)->kind == TA_U32;
    if (ctor == i16Ctor)
      return isTag(lhs, TAG_TYPED) && asPtr<JSTypedArray>(lhs)->kind == TA_I16;
    if (ctor == u16Ctor)
      return isTag(lhs, TAG_TYPED) && asPtr<JSTypedArray>(lhs)->kind == TA_U16;
    if (ctor == i8Ctor)
      return isTag(lhs, TAG_TYPED) && asPtr<JSTypedArray>(lhs)->kind == TA_I8;
    if (ctor == objectCtor)
      return isObjectLike(lhs);
    if (!isTag(lhs, TAG_OBJ) || !ctor->props)
      return false;
    JSVal cp = getObjProp(ctor->props, propPrototype);
    if (!isTag(cp, TAG_OBJ))
      return false;
    JSObject* target = asPtr<JSObject>(cp);
    for (JSObject* p = asPtr<JSObject>(lhs)->proto; p; p = p->proto)
      if (p == target)
        return true;
    return false;
  }

  JSVal evalBigIntBin(u32 sub, JSVal a, JSVal b) {
    BigNum x = bnFromVal(a), y = bnFromVal(b);
    if (sub == B_ADD)
      return newBigInt(bnAdd(x, y));
    if (sub == B_SUB)
      return newBigInt(bnSub(x, y));
    if (sub == B_MUL)
      return newBigInt(bnMul(x, y));
    if (sub == B_DIV || sub == B_MOD) {
      if (y.isZero())
        throwRangeError("Division by zero");
      std::vector<uint32_t> q, r;
      bnUDivMod(x.limbs, y.limbs, q, r);
      BigNum res;
      if (sub == B_DIV) {
        res.limbs = std::move(q);
        res.neg = (x.neg != y.neg);
      } else {
        res.limbs = std::move(r);
        res.neg = x.neg;
      }
      res.norm();
      return newBigInt(res);
    }
    if (sub == B_POW) {
      if (y.neg)
        throwRangeError("Exponent must be positive");
      uint64_t exp = 0;
      if (!y.limbs.empty())
        exp = y.limbs[0] | (y.limbs.size() > 1 ? ((uint64_t)y.limbs[1] << 32) : 0ULL);
      return newBigInt(bnPow(x, exp));
    }
    if (sub == B_AND)
      return newBigInt(bnBitwise(x, y, 0));
    if (sub == B_OR)
      return newBigInt(bnBitwise(x, y, 1));
    if (sub == B_XOR)
      return newBigInt(bnBitwise(x, y, 2));
    if (sub == B_SHL || sub == B_SHR) {
      uint64_t sh = 0;
      if (!y.limbs.empty())
        sh = y.limbs[0] | (y.limbs.size() > 1 ? ((uint64_t)y.limbs[1] << 32) : 0ULL);
      bool left = (sub == B_SHL) ^ y.neg;
      return newBigInt(left ? bnShlU(x, sh) : bnShrU(x, sh));
    }
    if (sub == B_USHR)
      throwTypeError("BigInts have no unsigned right shift, use >> instead");
    int c = bnCmp(x, y);
    bool r = sub == B_LT ? c < 0 : sub == B_LE ? c <= 0
                               : sub == B_GT   ? c > 0
                                               : c >= 0;
    return r ? JS_TRUE : JS_FALSE;
  }

  JSVal evalUn(u32 sub, JSVal v) {
    if (sub == U_NOT)
      return isTruthy(v) ? JS_FALSE : JS_TRUE;
    if (sub == U_TYPEOF)
      return evalTypeof(v);
    if (sub == U_VOID)
      return JS_UNDEF;
    if (isBigInt(v)) {
      if (sub == U_NEG)
        return newBigInt(bnNeg(bnFromVal(v)));
      if (sub == U_BNOT)
        return newBigInt(bnBitNot(bnFromVal(v)));
      throwTypeError("Cannot convert a BigInt value to a number");
    }
    if (sub == U_NEG)
      return fromNum(-toNumberVal(v));
    if (sub == U_POS)
      return fromNum(toNumberVal(v));
    return fromNum((double)(~toInt32(fromNum(toNumberVal(v)))));
  }

  JSVal evalBin(u32 sub, JSVal a, JSVal b) {
    if (isNum(a) && isNum(b)) {
      double x = asNum(a), y = asNum(b);
      if (sub <= B_POW)
        return fromNum(sub == B_ADD ? x + y : sub == B_SUB ? x - y
                                          : sub == B_MUL   ? x * y
                                          : sub == B_DIV   ? x / y
                                          : sub == B_MOD   ? std::fmod(x, y)
                                                           : std::pow(x, y));
      if (sub <= B_USHR) {
        int32_t xi = toInt32(a), yi = toInt32(b);
        if (sub == B_USHR)
          return fromNum((double)((uint32_t)xi >> (yi & 31)));
        return fromNum((double)(sub == B_OR ? (xi | yi) : sub == B_XOR ? (xi ^ yi)
                                                      : sub == B_AND   ? (xi & yi)
                                                      : sub == B_SHL   ? (xi << (yi & 31))
                                                                       : (xi >> (yi & 31))));
      }
      if (sub <= B_GE) {
        bool r = (sub == B_EQ || sub == B_SEQ)   ? (x == y)
                 : (sub == B_NE || sub == B_SNE) ? (x != y)
                 : (sub == B_LT)                 ? (x < y)
                 : (sub == B_LE)                 ? (x <= y)
                 : (sub == B_GT)                 ? (x > y)
                                                 : (x >= y);
        return r ? JS_TRUE : JS_FALSE;
      }
    }
    if (sub == B_ADD) {
      if (isTag(a, TAG_OBJ))
        a = toPrimitive(a, "default");
      if (isTag(b, TAG_OBJ))
        b = toPrimitive(b, "default");
      if (isTag(a, TAG_STR) || isTag(b, TAG_STR)) {
        std::string s = toString(a) + toString(b);
        return fromPtr(TAG_STR, newString(s));
      }
    }
    if (sub == B_SEQ || sub == B_SNE) {
      bool eq = (isNum(a) && isNum(b))                     ? (asNum(a) == asNum(b))
                : (isTag(a, TAG_STR) && isTag(b, TAG_STR)) ? (strView(asPtr<JSString>(a)) == strView(asPtr<JSString>(b)))
                : (isBigInt(a) && isBigInt(b))             ? (bnCmp(bnFromVal(a), bnFromVal(b)) == 0)
                                                           : (a == b);
      return (eq ^ (sub == B_SNE)) ? JS_TRUE : JS_FALSE;
    }
    if (sub == B_EQ || sub == B_NE) {
      bool eq = false;
      if ((a == JS_NULL && b == JS_UNDEF) || (a == JS_UNDEF && b == JS_NULL))
        eq = true;
      else if (isBigInt(a) && isBigInt(b))
        eq = (bnCmp(bnFromVal(a), bnFromVal(b)) == 0);
      else if (isBigInt(a) && isNum(b)) {
        double d = asNum(b);
        eq = !std::isnan(d) && bnCmpDouble(bnFromVal(a), d) == 0;
      } else if (isNum(a) && isBigInt(b)) {
        double d = asNum(a);
        eq = !std::isnan(d) && bnCmpDouble(bnFromVal(b), d) == 0;
      } else if (isBigInt(a) && isTag(b, TAG_STR)) {
        BigNum pb;
        eq = bnFromStr(strView(asPtr<JSString>(b)), pb) && bnCmp(bnFromVal(a), pb) == 0;
      } else if (isTag(a, TAG_STR) && isBigInt(b)) {
        BigNum pa;
        eq = bnFromStr(strView(asPtr<JSString>(a)), pa) && bnCmp(pa, bnFromVal(b)) == 0;
      } else if (isNum(a) || isNum(b) || a == JS_TRUE || a == JS_FALSE || b == JS_TRUE || b == JS_FALSE) {
        eq = (a == JS_UNDEF || a == JS_NULL || b == JS_UNDEF || b == JS_NULL) ? false : (toNumberVal(a) == toNumberVal(b));
      } else {
        eq = (evalBin(B_SEQ, a, b) == JS_TRUE);
      }
      return (eq ^ (sub == B_NE)) ? JS_TRUE : JS_FALSE;
    }
    if (sub == B_INSTANCEOF)
      return isInstanceOf(a, b) ? JS_TRUE : JS_FALSE;
    if (sub == B_IN) {
      if (isTag(b, TAG_OBJ)) {
        JSObject* o = asPtr<JSObject>(b);
        if (o->flags & OBJ_PROXY)
          return proxyHas(o, isSym(a) ? a : fromPtr(TAG_STR, newString(toString(a)))) ? JS_TRUE : JS_FALSE;
        u32 pid = propKeyId(a);
        for (JSObject* p = o; p; p = p->proto) {
          if (p->flags & OBJ_PROXY)
            return proxyHas(p, propKeyToVal(pid)) ? JS_TRUE : JS_FALSE;
          if (shapes[p->shapeId].propSlot.count(pid))
            return JS_TRUE;
          if ((p->flags & OBJ_HAS_ACC) && accessors.count(p) && accessors[p].count(pid))
            return JS_TRUE;
        }
        return JS_FALSE;
      }
      if (isTag(b, TAG_ARR)) {
        int64_t i = (int64_t)toNumber(a);
        return (i >= 0 && (uint64_t)i < asPtr<JSArray>(b)->len) ? JS_TRUE : JS_FALSE;
      }
      return JS_FALSE;
    }
    if (isBigInt(a) || isBigInt(b)) {
      if (sub <= B_USHR) {
        if (!isBigInt(a) || !isBigInt(b))
          throwTypeError("Cannot mix BigInt and other types, use explicit conversions");
        return evalBigIntBin(sub, a, b);
      }
      // Relational comparisons (< <= > >=) between BigInt and BigInt/Number
      if (isBigInt(a) && isBigInt(b))
        return evalBigIntBin(sub, a, b);
      double d = isBigInt(a) ? toNumberVal(b) : toNumberVal(a);
      if (std::isnan(d))
        return JS_FALSE;
      int c = isBigInt(a) ? bnCmpDouble(bnFromVal(a), d) : -bnCmpDouble(bnFromVal(b), d);
      bool r = sub == B_LT ? c < 0 : sub == B_LE ? c <= 0
                                 : sub == B_GT   ? c > 0
                                                 : c >= 0;
      return r ? JS_TRUE : JS_FALSE;
    }
    if (sub <= B_POW) {
      double x = toNumberVal(a), y = toNumberVal(b);
      return fromNum(sub == B_ADD ? x + y : sub == B_SUB ? x - y
                                        : sub == B_MUL   ? x * y
                                        : sub == B_DIV   ? x / y
                                        : sub == B_MOD   ? std::fmod(x, y)
                                                         : std::pow(x, y));
    }
    if (sub <= B_USHR) {
      int32_t x = toInt32(fromNum(toNumberVal(a))), y = toInt32(fromNum(toNumberVal(b)));
      if (sub == B_USHR)
        return fromNum((double)((uint32_t)x >> (y & 31)));
      return fromNum((double)(sub == B_OR ? (x | y) : sub == B_XOR ? (x ^ y)
                                                  : sub == B_AND   ? (x & y)
                                                  : sub == B_SHL   ? (x << (y & 31))
                                                                   : (x >> (y & 31))));
    }
    if (isTag(a, TAG_OBJ))
      a = toPrimitive(a, "number");
    if (isTag(b, TAG_OBJ))
      b = toPrimitive(b, "number");
    if (isTag(a, TAG_STR) && isTag(b, TAG_STR)) {
      auto sa = strView(asPtr<JSString>(a)), sb = strView(asPtr<JSString>(b));
      bool r = sub == B_LT ? sa < sb : sub == B_LE ? sa <= sb
                                   : sub == B_GT   ? sa > sb
                                                   : sa >= sb;
      return r ? JS_TRUE : JS_FALSE;
    }
    double x = toNumberVal(a), y = toNumberVal(b);
    bool r = sub == B_LT ? x < y : sub == B_LE ? x <= y
                               : sub == B_GT   ? x > y
                                               : x >= y;
    return r ? JS_TRUE : JS_FALSE;
  }

  JSVal evalTypeof(JSVal v) {
    const char* s = nullptr;
    if (isNum(v))
      s = "number";
    else if (v == JS_UNDEF)
      s = "undefined";
    else if (v == JS_TRUE || v == JS_FALSE)
      s = "boolean";
    else if (isSym(v))
      s = "symbol";
    else if (isBigInt(v))
      s = "bigint";
    else if (isTag(v, TAG_STR))
      s = "string";
    else if (isTag(v, TAG_FUNC))
      s = "function";
    else if (isTag(v, TAG_OBJ) && (asPtr<JSObject>(v)->flags & OBJ_PROXY)) {
      JSVal t = proxies[asPtr<JSObject>(v)].target;
      while (isTag(t, TAG_OBJ) && (asPtr<JSObject>(t)->flags & OBJ_PROXY))
        t = proxies[asPtr<JSObject>(t)].target;
      s = isTag(t, TAG_FUNC) ? "function" : "object";
    } else
      s = "object";
    return fromPtr(TAG_STR, newString(s));
  }

  [[noreturn]] void throwVal(JSVal v) {
    thrownVal = v;
    if (errTop) {
      gcTop = errTop->savedGcTop;
      vtop = errTop->savedVTop;
      longjmp(errTop->env, 1);
    }
    fprintf(stderr, "Uncaught %s\n", toString(v).c_str());
    exit(1);
  }

  void initBuiltins();
  void setCliArgs(const char* prog, int argc, char** argv, int fileIdx);
  JSVal call(JSVal callee, JSVal thisVal, const JSVal* args, u32 argc);
  JSVal construct(JSVal ctorVal, const JSVal* args, u32 argc);
  JSVal runFunc(JSClosure* cl, JSVal thisVal, const JSVal* args, u32 argc);
  bool jitCompileBatch(JSProto* root, u32 osrPc = UINT32_MAX);

  // Promises, Generators, Event Loop, Eval, Modules
  JSObject* newPromise();
  void resolvePromise(JSObject* pObj, JSVal val);
  void rejectPromise(JSObject* pObj, JSVal reason);
  JSVal promiseThen(JSObject* pObj, JSVal onFulfilled, JSVal onRejected);
  void enqueueMicrotask(const Microtask& mt);
  void drainMicrotasks();
  void runEventLoop();
  JSVal makeIterResult(JSVal val, bool done);
  JSVal stepGen(JSObject* genObj, ResumeKind kind, JSVal arg);
  void stepAsync(JSObject* asyncObj, ResumeKind kind, JSVal arg);
  JSVal makeArrayIter(JSVal src);
  JSVal getIterator(JSVal iterable);
  std::vector<JSVal> iterableToVec(JSVal iterable);
  JSVal evalSource(std::string_view src, bool returnLastExpr);
  JSVal requireModule(std::string_view reqPath);
};

// --- Standard Builtins ---

static double jsRound(double x) {
  if (!std::isfinite(x) || x == 0.0)
    return x;
  if (x >= -0.5 && x < 0.0)
    return -0.0;
  return std::floor(x + 0.5);
}

static JSVal natMathSqrt(JSRuntime*, JSVal, const JSVal* a, u32 n) { return fromNum(n ? std::sqrt(toNumber(a[0])) : std::nan("")); }
static JSVal natMathAbs(JSRuntime*, JSVal, const JSVal* a, u32 n) { return fromNum(n ? std::fabs(toNumber(a[0])) : std::nan("")); }
static JSVal natMathFloor(JSRuntime*, JSVal, const JSVal* a, u32 n) { return fromNum(n ? std::floor(toNumber(a[0])) : std::nan("")); }
static JSVal natMathCeil(JSRuntime*, JSVal, const JSVal* a, u32 n) { return fromNum(n ? std::ceil(toNumber(a[0])) : std::nan("")); }
static JSVal natMathRound(JSRuntime*, JSVal, const JSVal* a, u32 n) { return fromNum(n ? jsRound(toNumber(a[0])) : std::nan("")); }
static JSVal natMathTrunc(JSRuntime*, JSVal, const JSVal* a, u32 n) { return fromNum(n ? std::trunc(toNumber(a[0])) : std::nan("")); }
static JSVal natMathSin(JSRuntime*, JSVal, const JSVal* a, u32 n) { return fromNum(n ? std::sin(toNumber(a[0])) : std::nan("")); }
static JSVal natMathCos(JSRuntime*, JSVal, const JSVal* a, u32 n) { return fromNum(n ? std::cos(toNumber(a[0])) : std::nan("")); }
static JSVal natMathTan(JSRuntime*, JSVal, const JSVal* a, u32 n) { return fromNum(n ? std::tan(toNumber(a[0])) : std::nan("")); }
static JSVal natMathExp(JSRuntime*, JSVal, const JSVal* a, u32 n) { return fromNum(n ? std::exp(toNumber(a[0])) : std::nan("")); }
static JSVal natMathLog(JSRuntime*, JSVal, const JSVal* a, u32 n) { return fromNum(n ? std::log(toNumber(a[0])) : std::nan("")); }
static JSVal natMathPow(JSRuntime*, JSVal, const JSVal* a, u32 n) { return fromNum(n >= 2 ? std::pow(toNumber(a[0]), toNumber(a[1])) : std::nan("")); }
static JSVal natMathImul(JSRuntime*, JSVal, const JSVal* a, u32 n) {
  int32_t x = n > 0 ? toInt32(a[0]) : 0, y = n > 1 ? toInt32(a[1]) : 0;
  return fromNum((double)(int32_t)((uint32_t)x * (uint32_t)y));
}
static JSVal natMathClz32(JSRuntime*, JSVal, const JSVal* a, u32 n) {
  uint32_t x = n > 0 ? (uint32_t)toInt32(a[0]) : 0u;
  return fromNum((double)(x == 0 ? 32 : __builtin_clz(x)));
}
static JSVal natMathSign(JSRuntime*, JSVal, const JSVal* a, u32 n) {
  double x = n > 0 ? toNumber(a[0]) : std::nan("");
  return fromNum(std::isnan(x) || x == 0.0 ? x : (x > 0.0 ? 1.0 : -1.0));
}
static JSVal natMathMin(JSRuntime*, JSVal, const JSVal* a, u32 n) {
  double r = INFINITY;
  for (u32 i = 0; i < n; i++) {
    double x = toNumber(a[i]);
    if (std::isnan(x))
      return fromNum(std::nan(""));
    if (x < r || (x == 0.0 && r == 0.0 && std::signbit(x)))
      r = x;
  }
  return fromNum(r);
}
static JSVal natMathMax(JSRuntime*, JSVal, const JSVal* a, u32 n) {
  double r = -INFINITY;
  for (u32 i = 0; i < n; i++) {
    double x = toNumber(a[i]);
    if (std::isnan(x))
      return fromNum(std::nan(""));
    if (x > r || (x == 0.0 && r == 0.0 && !std::signbit(x)))
      r = x;
  }
  return fromNum(r);
}
static JSVal natMathRandom(JSRuntime*, JSVal, const JSVal*, u32) {
  static uint64_t s = 88172645463325252ULL;
  s ^= s << 13;
  s ^= s >> 7;
  s ^= s << 17;
  return fromNum((double)(s >> 11) * (1.0 / 9007199254740992.0));
}

// Array builtins
static JSVal natArrayCtor(JSRuntime* rt, JSVal, const JSVal* a, u32 n) {
  if (n == 1 && isNum(a[0])) {
    u32 len = (u32)std::max<int64_t>(0, (int64_t)asNum(a[0]));
    return fromPtr(TAG_ARR, rt->newArray(len));
  }
  JSArray* arr = rt->newArray(n);
  for (u32 i = 0; i < n; i++)
    arr->data[i] = a[i];
  return fromPtr(TAG_ARR, arr);
}
static JSVal natArrayIsArray(JSRuntime*, JSVal, const JSVal* a, u32 n) {
  return (n > 0 && isTag(a[0], TAG_ARR)) ? JS_TRUE : JS_FALSE;
}
static JSVal natArrPush(JSRuntime* rt, JSVal th, const JSVal* a, u32 n) {
  if (!isTag(th, TAG_ARR))
    return JS_UNDEF;
  JSArray* arr = asPtr<JSArray>(th);
  rt->arrEnsure(arr, arr->len + n);
  for (u32 i = 0; i < n; i++)
    arr->data[arr->len++] = a[i];
  return fromNum((double)arr->len);
}
static JSVal natArrPop(JSRuntime*, JSVal th, const JSVal*, u32) {
  if (!isTag(th, TAG_ARR))
    return JS_UNDEF;
  JSArray* arr = asPtr<JSArray>(th);
  return arr->len ? arr->data[--arr->len] : JS_UNDEF;
}
static JSVal natArrShift(JSRuntime*, JSVal th, const JSVal*, u32) {
  if (!isTag(th, TAG_ARR))
    return JS_UNDEF;
  JSArray* arr = asPtr<JSArray>(th);
  if (!arr->len)
    return JS_UNDEF;
  JSVal r = arr->data[0];
  if (arr->len > 1)
    memmove(arr->data, arr->data + 1, (arr->len - 1) * sizeof(JSVal));
  arr->len--;
  return r;
}
static JSVal natArrUnshift(JSRuntime* rt, JSVal th, const JSVal* a, u32 n) {
  if (!isTag(th, TAG_ARR))
    return JS_UNDEF;
  JSArray* arr = asPtr<JSArray>(th);
  rt->arrEnsure(arr, arr->len + n);
  if (arr->len && n)
    memmove(arr->data + n, arr->data, arr->len * sizeof(JSVal));
  for (u32 i = 0; i < n; i++)
    arr->data[i] = a[i];
  arr->len += n;
  return fromNum((double)arr->len);
}
static int64_t clampIdx(int64_t idx, int64_t len) {
  if (idx < 0)
    idx += len;
  return idx < 0 ? 0 : (idx > len ? len : idx);
}
static JSVal natArrFill(JSRuntime*, JSVal th, const JSVal* a, u32 n) {
  if (!isTag(th, TAG_ARR))
    return th;
  JSArray* arr = asPtr<JSArray>(th);
  JSVal val = n > 0 ? a[0] : JS_UNDEF;
  int64_t len = arr->len;
  int64_t s = n > 1 && a[1] != JS_UNDEF ? clampIdx((int64_t)toNumber(a[1]), len) : 0;
  int64_t e = n > 2 && a[2] != JS_UNDEF ? clampIdx((int64_t)toNumber(a[2]), len) : len;
  for (int64_t i = s; i < e; i++)
    arr->data[i] = val;
  return th;
}
static JSVal natArrSlice(JSRuntime* rt, JSVal th, const JSVal* a, u32 n) {
  if (!isTag(th, TAG_ARR))
    return fromPtr(TAG_ARR, rt->newArray(0));
  JSArray* arr = asPtr<JSArray>(th);
  int64_t len = arr->len;
  int64_t s = n > 0 && a[0] != JS_UNDEF ? clampIdx((int64_t)toNumber(a[0]), len) : 0;
  int64_t e = n > 1 && a[1] != JS_UNDEF ? clampIdx((int64_t)toNumber(a[1]), len) : len;
  u32 cnt = e > s ? (u32)(e - s) : 0;
  JSArray* res = rt->newArray(cnt);
  for (u32 i = 0; i < cnt; i++)
    res->data[i] = arr->data[s + i];
  return fromPtr(TAG_ARR, res);
}
static JSVal natArrJoin(JSRuntime* rt, JSVal th, const JSVal* a, u32 n) {
  if (!isTag(th, TAG_ARR))
    return fromPtr(TAG_STR, rt->newString(""));
  JSArray* arr = asPtr<JSArray>(th);
  std::string sep = (n > 0 && a[0] != JS_UNDEF) ? rt->toString(a[0]) : ",";
  std::string out;
  for (u32 i = 0; i < arr->len; i++) {
    if (i)
      out += sep;
    if (!isNullish(arr->data[i]))
      out += rt->toString(arr->data[i]);
  }
  return fromPtr(TAG_STR, rt->newString(out));
}
static JSVal natArrSort(JSRuntime* rt, JSVal th, const JSVal* a, u32 n) {
  if (!isTag(th, TAG_ARR))
    return th;
  JSArray* arr = asPtr<JSArray>(th);
  JSVal cmp = n > 0 ? a[0] : JS_UNDEF;
  JSVal roots[2] = {th, cmp};
  GcFrame gf{rt->gcTop, roots, 2};
  rt->gcTop = &gf;
  if (isTag(cmp, TAG_FUNC))
    std::stable_sort(arr->data, arr->data + arr->len, [&](JSVal x, JSVal y) {
      JSVal ca[2] = {x, y};
      return toNumber(rt->call(cmp, JS_UNDEF, ca, 2)) < 0.0;
    });
  else
    std::stable_sort(arr->data, arr->data + arr->len, [&](JSVal x, JSVal y) {
      return rt->toString(x) < rt->toString(y);
    });
  rt->gcTop = gf.prev;
  return th;
}
static JSVal natArrMap(JSRuntime* rt, JSVal th, const JSVal* a, u32 n) {
  if (!isTag(th, TAG_ARR) || n < 1 || !isTag(a[0], TAG_FUNC))
    return fromPtr(TAG_ARR, rt->newArray(0));
  JSArray* arr = asPtr<JSArray>(th);
  u32 len = arr->len;
  JSArray* out = rt->newArray(len);
  JSVal roots[3] = {th, a[0], fromPtr(TAG_ARR, out)};
  GcFrame gf{rt->gcTop, roots, 3};
  rt->gcTop = &gf;
  for (u32 i = 0; i < len; i++) {
    JSVal ca[3] = {arr->data[i], fromNum((double)i), th};
    out->data[i] = rt->call(a[0], JS_UNDEF, ca, 3);
  }
  rt->gcTop = gf.prev;
  return fromPtr(TAG_ARR, out);
}
static JSVal natArrFilter(JSRuntime* rt, JSVal th, const JSVal* a, u32 n) {
  if (!isTag(th, TAG_ARR) || n < 1 || !isTag(a[0], TAG_FUNC))
    return fromPtr(TAG_ARR, rt->newArray(0));
  JSArray* arr = asPtr<JSArray>(th);
  u32 len = arr->len;
  JSArray* out = rt->newArray(0);
  JSVal roots[3] = {th, a[0], fromPtr(TAG_ARR, out)};
  GcFrame gf{rt->gcTop, roots, 3};
  rt->gcTop = &gf;
  for (u32 i = 0; i < len; i++) {
    JSVal el = arr->data[i];
    JSVal ca[3] = {el, fromNum((double)i), th};
    if (isTruthy(rt->call(a[0], JS_UNDEF, ca, 3))) {
      rt->arrEnsure(out, out->len + 1);
      out->data[out->len++] = el;
    }
  }
  rt->gcTop = gf.prev;
  return fromPtr(TAG_ARR, out);
}
static JSVal natArrReduce(JSRuntime* rt, JSVal th, const JSVal* a, u32 n) {
  if (!isTag(th, TAG_ARR) || n < 1 || !isTag(a[0], TAG_FUNC))
    return JS_UNDEF;
  JSArray* arr = asPtr<JSArray>(th);
  u32 i = 0;
  JSVal acc = JS_UNDEF;
  if (n >= 2)
    acc = a[1];
  else if (arr->len > 0)
    acc = arr->data[i++];
  JSVal roots[3] = {th, a[0], acc};
  GcFrame gf{rt->gcTop, roots, 3};
  rt->gcTop = &gf;
  for (; i < arr->len; i++) {
    JSVal ca[4] = {roots[2], arr->data[i], fromNum((double)i), th};
    roots[2] = rt->call(a[0], JS_UNDEF, ca, 4);
  }
  rt->gcTop = gf.prev;
  return roots[2];
}
static JSVal natArrForEach(JSRuntime* rt, JSVal th, const JSVal* a, u32 n) {
  if (!isTag(th, TAG_ARR) || n < 1 || !isTag(a[0], TAG_FUNC))
    return JS_UNDEF;
  JSArray* arr = asPtr<JSArray>(th);
  JSVal roots[2] = {th, a[0]};
  GcFrame gf{rt->gcTop, roots, 2};
  rt->gcTop = &gf;
  for (u32 i = 0; i < arr->len; i++) {
    JSVal ca[3] = {arr->data[i], fromNum((double)i), th};
    rt->call(a[0], JS_UNDEF, ca, 3);
  }
  rt->gcTop = gf.prev;
  return JS_UNDEF;
}
static JSVal natArrIndexOf(JSRuntime* rt, JSVal th, const JSVal* a, u32 n) {
  if (!isTag(th, TAG_ARR) || n < 1)
    return fromNum(-1.0);
  JSArray* arr = asPtr<JSArray>(th);
  int64_t s = n > 1 ? clampIdx((int64_t)toNumber(a[1]), arr->len) : 0;
  for (u32 i = (u32)s; i < arr->len; i++)
    if (rt->evalBin(B_SEQ, arr->data[i], a[0]) == JS_TRUE)
      return fromNum((double)i);
  return fromNum(-1.0);
}
static JSVal natArrIncludes(JSRuntime* rt, JSVal th, const JSVal* a, u32 n) {
  return asNum(natArrIndexOf(rt, th, a, n)) >= 0.0 ? JS_TRUE : JS_FALSE;
}
static JSVal natArrReverse(JSRuntime*, JSVal th, const JSVal*, u32) {
  if (!isTag(th, TAG_ARR))
    return th;
  JSArray* arr = asPtr<JSArray>(th);
  for (u32 i = 0; i < arr->len / 2; i++)
    std::swap(arr->data[i], arr->data[arr->len - 1 - i]);
  return th;
}
static JSVal natArrConcat(JSRuntime* rt, JSVal th, const JSVal* a, u32 n) {
  JSArray* out = rt->newArray(0);
  auto appendVal = [&](JSVal v) {
    if (isTag(v, TAG_ARR)) {
      JSArray* src = asPtr<JSArray>(v);
      rt->arrEnsure(out, out->len + src->len);
      for (u32 i = 0; i < src->len; i++)
        out->data[out->len++] = src->data[i];
    } else {
      rt->arrEnsure(out, out->len + 1);
      out->data[out->len++] = v;
    }
  };
  appendVal(th);
  for (u32 i = 0; i < n; i++)
    appendVal(a[i]);
  return fromPtr(TAG_ARR, out);
}

// TypedArray builtins
static JSVal makeTypedFromArgs(JSRuntime* rt, u32 kind, const JSVal* a, u32 n) {
  if (n == 0)
    return fromPtr(TAG_TYPED, rt->newTypedArray(kind, 0));
  if (isTag(a[0], TAG_OBJ) && rt->arrayBuffers.count(asPtr<JSObject>(a[0]))) {
    JSObject* abObj = asPtr<JSObject>(a[0]);
    const JSArrayBuffer& ab = rt->arrayBuffers[abObj];
    u32 esz = taElemSize(kind);
    u32 boff = (n > 1 && a[1] != JS_UNDEF) ? (u32)std::max<int64_t>(0, (int64_t)toNumber(a[1])) : 0u;
    if (boff > ab.byteLen || (boff % esz) != 0)
      rt->throwRangeError("Invalid TypedArray byteOffset");
    u32 len = (n > 2 && a[2] != JS_UNDEF) ? (u32)std::max<int64_t>(0, (int64_t)toNumber(a[2])) : ((ab.byteLen - boff) / esz);
    if ((uint64_t)boff + (uint64_t)len * esz > ab.byteLen)
      rt->throwRangeError("Invalid TypedArray length");
    return fromPtr(TAG_TYPED, rt->newTypedFromBuffer(kind, abObj, boff, len));
  }
  if (isTag(a[0], TAG_ARR)) {
    JSArray* src = asPtr<JSArray>(a[0]);
    JSTypedArray* t = rt->newTypedArray(kind, src->len);
    JSVal tv = fromPtr(TAG_TYPED, t);
    for (u32 i = 0; i < src->len; i++)
      rt->setElem(tv, fromNum((double)i), src->data[i]);
    return tv;
  }
  if (isTag(a[0], TAG_TYPED)) {
    JSTypedArray* src = asPtr<JSTypedArray>(a[0]);
    JSTypedArray* t = rt->newTypedArray(kind, src->len);
    JSVal tv = fromPtr(TAG_TYPED, t);
    for (u32 i = 0; i < src->len; i++)
      rt->setElem(tv, fromNum((double)i), rt->getElem(a[0], fromNum((double)i)));
    return tv;
  }
  u32 len = (u32)std::max<int64_t>(0, (int64_t)toNumber(a[0]));
  return fromPtr(TAG_TYPED, rt->newTypedArray(kind, len));
}
static JSVal natF64Ctor(JSRuntime* rt, JSVal, const JSVal* a, u32 n) { return makeTypedFromArgs(rt, TA_F64, a, n); }
static JSVal natI32Ctor(JSRuntime* rt, JSVal, const JSVal* a, u32 n) { return makeTypedFromArgs(rt, TA_I32, a, n); }
static JSVal natU8Ctor(JSRuntime* rt, JSVal, const JSVal* a, u32 n) { return makeTypedFromArgs(rt, TA_U8, a, n); }
static JSVal natF32Ctor(JSRuntime* rt, JSVal, const JSVal* a, u32 n) { return makeTypedFromArgs(rt, TA_F32, a, n); }
static JSVal natU32Ctor(JSRuntime* rt, JSVal, const JSVal* a, u32 n) { return makeTypedFromArgs(rt, TA_U32, a, n); }
static JSVal natI16Ctor(JSRuntime* rt, JSVal, const JSVal* a, u32 n) { return makeTypedFromArgs(rt, TA_I16, a, n); }
static JSVal natU16Ctor(JSRuntime* rt, JSVal, const JSVal* a, u32 n) { return makeTypedFromArgs(rt, TA_U16, a, n); }
static JSVal natI8Ctor(JSRuntime* rt, JSVal, const JSVal* a, u32 n) { return makeTypedFromArgs(rt, TA_I8, a, n); }
static JSVal natTaFill(JSRuntime*, JSVal th, const JSVal* a, u32 n) {
  if (!isTag(th, TAG_TYPED))
    return th;
  JSTypedArray* t = asPtr<JSTypedArray>(th);
  double dv = n > 0 ? toNumber(a[0]) : std::nan("");
  int32_t iv = n > 0 ? toInt32(a[0]) : 0;
  int64_t len = t->len;
  int64_t s = n > 1 && a[1] != JS_UNDEF ? clampIdx((int64_t)toNumber(a[1]), len) : 0;
  int64_t e = n > 2 && a[2] != JS_UNDEF ? clampIdx((int64_t)toNumber(a[2]), len) : len;
  switch (t->kind) {
  case TA_F64:
    for (int64_t i = s; i < e; i++)
      ((double*)t->data)[i] = dv;
    break;
  case TA_I32:
    for (int64_t i = s; i < e; i++)
      ((int32_t*)t->data)[i] = iv;
    break;
  case TA_U8:
    if (e > s)
      memset((uint8_t*)t->data + s, (uint8_t)(iv & 0xff), (size_t)(e - s));
    break;
  case TA_F32:
    for (int64_t i = s; i < e; i++)
      ((float*)t->data)[i] = (float)dv;
    break;
  case TA_U32:
    for (int64_t i = s; i < e; i++)
      ((uint32_t*)t->data)[i] = (uint32_t)iv;
    break;
  case TA_I16:
    for (int64_t i = s; i < e; i++)
      ((int16_t*)t->data)[i] = (int16_t)iv;
    break;
  case TA_U16:
    for (int64_t i = s; i < e; i++)
      ((uint16_t*)t->data)[i] = (uint16_t)iv;
    break;
  default:
    if (e > s)
      memset((int8_t*)t->data + s, (uint8_t)(iv & 0xff), (size_t)(e - s));
    break;
  }
  return th;
}
static JSVal natTaSubarray(JSRuntime* rt, JSVal th, const JSVal* a, u32 n) {
  if (!isTag(th, TAG_TYPED))
    return JS_UNDEF;
  JSTypedArray* t = asPtr<JSTypedArray>(th);
  int64_t len = t->len;
  int64_t s = n > 0 && a[0] != JS_UNDEF ? clampIdx((int64_t)toNumber(a[0]), len) : 0;
  int64_t e = n > 1 && a[1] != JS_UNDEF ? clampIdx((int64_t)toNumber(a[1]), len) : len;
  u32 cnt = e > s ? (u32)(e - s) : 0;
  return fromPtr(TAG_TYPED, rt->newTypedView(t, (u32)s, cnt));
}
static JSVal natTaSet(JSRuntime* rt, JSVal th, const JSVal* a, u32 n) {
  if (!isTag(th, TAG_TYPED) || n < 1)
    return JS_UNDEF;
  u32 off = n > 1 ? (u32)std::max<int64_t>(0, (int64_t)toNumber(a[1])) : 0;
  if (isTag(a[0], TAG_ARR)) {
    JSArray* src = asPtr<JSArray>(a[0]);
    for (u32 i = 0; i < src->len; i++)
      rt->setElem(th, fromNum((double)(off + i)), src->data[i]);
  } else if (isTag(a[0], TAG_TYPED)) {
    JSTypedArray* src = asPtr<JSTypedArray>(a[0]);
    for (u32 i = 0; i < src->len; i++)
      rt->setElem(th, fromNum((double)(off + i)), rt->getElem(a[0], fromNum((double)i)));
  }
  return JS_UNDEF;
}

// String builtins
static JSVal natStringCtor(JSRuntime* rt, JSVal, const JSVal* a, u32 n) {
  return fromPtr(TAG_STR, rt->newString(n > 0 ? rt->toString(a[0]) : ""));
}
static JSVal natStringFromCharCode(JSRuntime* rt, JSVal, const JSVal* a, u32 n) {
  std::string out;
  out.reserve(n);
  for (u32 i = 0; i < n; i++)
    out.push_back((char)(toInt32(a[i]) & 0xff));
  return fromPtr(TAG_STR, rt->newString(out));
}
static JSVal natStrCharCodeAt(JSRuntime* rt, JSVal th, const JSVal* a, u32 n) {
  std::string s = rt->toString(th);
  int64_t i = n > 0 ? (int64_t)toNumber(a[0]) : 0;
  return (i >= 0 && (size_t)i < s.size()) ? fromNum((double)(uint8_t)s[(size_t)i]) : fromNum(std::nan(""));
}
static JSVal natStrCharAt(JSRuntime* rt, JSVal th, const JSVal* a, u32 n) {
  std::string s = rt->toString(th);
  int64_t i = n > 0 ? (int64_t)toNumber(a[0]) : 0;
  if (i < 0 || (size_t)i >= s.size())
    return fromPtr(TAG_STR, rt->newString(""));
  return fromPtr(TAG_STR, rt->newStringRaw(s.data() + i, 1));
}
static JSVal natStrSlice(JSRuntime* rt, JSVal th, const JSVal* a, u32 n) {
  std::string s = rt->toString(th);
  int64_t len = (int64_t)s.size();
  int64_t st = n > 0 && a[0] != JS_UNDEF ? clampIdx((int64_t)toNumber(a[0]), len) : 0;
  int64_t en = n > 1 && a[1] != JS_UNDEF ? clampIdx((int64_t)toNumber(a[1]), len) : len;
  return fromPtr(TAG_STR, rt->newString(en > st ? s.substr((size_t)st, (size_t)(en - st)) : ""));
}
static JSVal natStrSubstring(JSRuntime* rt, JSVal th, const JSVal* a, u32 n) {
  std::string s = rt->toString(th);
  int64_t len = (int64_t)s.size();
  auto clamp0 = [&](int64_t x) { return x < 0 ? 0 : (x > len ? len : x); };
  int64_t st = n > 0 && a[0] != JS_UNDEF ? clamp0((int64_t)toNumber(a[0])) : 0;
  int64_t en = n > 1 && a[1] != JS_UNDEF ? clamp0((int64_t)toNumber(a[1])) : len;
  if (st > en)
    std::swap(st, en);
  return fromPtr(TAG_STR, rt->newString(s.substr((size_t)st, (size_t)(en - st))));
}
static JSVal natStrIndexOf(JSRuntime* rt, JSVal th, const JSVal* a, u32 n) {
  std::string s = rt->toString(th), sub = n > 0 ? rt->toString(a[0]) : "undefined";
  int64_t pos = n > 1 ? std::max<int64_t>(0, (int64_t)toNumber(a[1])) : 0;
  if ((size_t)pos > s.size())
    return fromNum(sub.empty() ? (double)s.size() : -1.0);
  size_t f = s.find(sub, (size_t)pos);
  return fromNum(f == std::string::npos ? -1.0 : (double)f);
}
struct ReMatch {
  bool ok = false;
  size_t start = 0, end = 0;
  std::vector<std::pair<int, int>> groups;
};
static ReMatch runRegExp(const JSRegExp& re, std::string_view s, size_t from);

static JSVal natStrSplit(JSRuntime* rt, JSVal th, const JSVal* a, u32 n) {
  std::string s = rt->toString(th);
  JSArray* out = rt->newArray(0);
  JSVal outV = fromPtr(TAG_ARR, out);
  GcFrame gf{rt->gcTop, &outV, 1};
  rt->gcTop = &gf;
  auto pushStr = [&](std::string_view sv) {
    JSVal svVal = fromPtr(TAG_STR, rt->newString(sv));
    rt->arrEnsure(out, out->len + 1);
    out->data[out->len++] = svVal;
  };
  if (n == 0 || a[0] == JS_UNDEF) {
    pushStr(s);
  } else if (isTag(a[0], TAG_OBJ) && rt->regexps.count(asPtr<JSObject>(a[0]))) {
    JSRegExp re = rt->regexps[asPtr<JSObject>(a[0])];
    size_t pos = 0;
    while (pos <= s.size()) {
      ReMatch m = runRegExp(re, s, pos);
      if (!m.ok) {
        pushStr(std::string_view(s.data() + pos, s.size() - pos));
        break;
      }
      pushStr(std::string_view(s.data() + pos, m.start - pos));
      pos = m.end > pos ? m.end : pos + 1;
      if (pos > s.size())
        break;
    }
  } else {
    std::string sep = rt->toString(a[0]);
    if (sep.empty()) {
      for (size_t i = 0; i < s.size(); i++)
        pushStr(std::string_view(s.data() + i, 1));
    } else {
      size_t pos = 0;
      for (;;) {
        size_t f = s.find(sep, pos);
        if (f == std::string::npos) {
          pushStr(std::string_view(s.data() + pos, s.size() - pos));
          break;
        }
        pushStr(std::string_view(s.data() + pos, f - pos));
        pos = f + sep.size();
      }
    }
  }
  rt->gcTop = gf.prev;
  return outV;
}
static JSVal natStrRepeat(JSRuntime* rt, JSVal th, const JSVal* a, u32 n) {
  std::string s = rt->toString(th);
  int64_t cnt = n > 0 ? (int64_t)toNumber(a[0]) : 0;
  if (cnt <= 0 || s.empty())
    return fromPtr(TAG_STR, rt->newString(""));
  std::string out;
  out.reserve(s.size() * (size_t)cnt);
  for (int64_t i = 0; i < cnt; i++)
    out += s;
  return fromPtr(TAG_STR, rt->newString(out));
}
static JSVal natStrToUpper(JSRuntime* rt, JSVal th, const JSVal*, u32) {
  std::string s = rt->toString(th);
  for (char& c : s)
    if (c >= 'a' && c <= 'z')
      c = (char)(c - 32);
  return fromPtr(TAG_STR, rt->newString(s));
}
static JSVal natStrToLower(JSRuntime* rt, JSVal th, const JSVal*, u32) {
  std::string s = rt->toString(th);
  for (char& c : s)
    if (c >= 'A' && c <= 'Z')
      c = (char)(c + 32);
  return fromPtr(TAG_STR, rt->newString(s));
}
static JSVal natStrTrim(JSRuntime* rt, JSVal th, const JSVal*, u32) {
  std::string s = rt->toString(th);
  size_t b = 0, e = s.size();
  while (b < e && (unsigned char)s[b] <= ' ')
    b++;
  while (e > b && (unsigned char)s[e - 1] <= ' ')
    e--;
  return fromPtr(TAG_STR, rt->newString(s.substr(b, e - b)));
}
static JSVal natStrStartsWith(JSRuntime* rt, JSVal th, const JSVal* a, u32 n) {
  std::string s = rt->toString(th), p = n > 0 ? rt->toString(a[0]) : "undefined";
  return s.size() >= p.size() && s.compare(0, p.size(), p) == 0 ? JS_TRUE : JS_FALSE;
}
static JSVal natStrEndsWith(JSRuntime* rt, JSVal th, const JSVal* a, u32 n) {
  std::string s = rt->toString(th), p = n > 0 ? rt->toString(a[0]) : "undefined";
  return s.size() >= p.size() && s.compare(s.size() - p.size(), p.size(), p) == 0 ? JS_TRUE : JS_FALSE;
}
static JSVal natStrIncludes(JSRuntime* rt, JSVal th, const JSVal* a, u32 n) {
  std::string s = rt->toString(th), p = n > 0 ? rt->toString(a[0]) : "undefined";
  return s.find(p) != std::string::npos ? JS_TRUE : JS_FALSE;
}
static JSVal natStrPadStart(JSRuntime* rt, JSVal th, const JSVal* a, u32 n) {
  std::string s = rt->toString(th);
  int64_t target = n > 0 ? (int64_t)toNumber(a[0]) : 0;
  if ((int64_t)s.size() >= target)
    return fromPtr(TAG_STR, rt->newString(s));
  std::string pad = (n > 1 && a[1] != JS_UNDEF) ? rt->toString(a[1]) : " ";
  if (pad.empty())
    return fromPtr(TAG_STR, rt->newString(s));
  std::string pre;
  size_t need = (size_t)target - s.size();
  while (pre.size() < need)
    pre += pad;
  pre.resize(need);
  return fromPtr(TAG_STR, rt->newString(pre + s));
}

// Number & Global builtins
static JSVal natNumberCtor(JSRuntime*, JSVal, const JSVal* a, u32 n) { return fromNum(n > 0 ? toNumber(a[0]) : 0.0); }
static JSVal natNumToFixed(JSRuntime* rt, JSVal th, const JSVal* a, u32 n) {
  double d = toNumber(th);
  if (std::isnan(d))
    return fromPtr(TAG_STR, rt->newString("NaN"));
  if (std::isinf(d))
    return fromPtr(TAG_STR, rt->newString(d < 0 ? "-Infinity" : "Infinity"));
  int digs = n > 0 && a[0] != JS_UNDEF ? std::clamp((int)toInt32(a[0]), 0, 20) : 0;
  char buf[128];
  snprintf(buf, sizeof buf, "%.*f", digs, d);
  return fromPtr(TAG_STR, rt->newString(buf));
}
static JSVal natNumToString(JSRuntime* rt, JSVal th, const JSVal* a, u32 n) {
  int radix = n > 0 && a[0] != JS_UNDEF ? (int)toInt32(a[0]) : 10;
  if (radix == 10 || !isNum(th))
    return fromPtr(TAG_STR, rt->newString(rt->toString(th)));
  double d = asNum(th);
  if (!std::isfinite(d) || radix < 2 || radix > 36)
    return fromPtr(TAG_STR, rt->newString(rt->toString(th)));
  bool neg = d < 0;
  uint64_t u = (uint64_t)(neg ? -d : d);
  if (u == 0)
    return fromPtr(TAG_STR, rt->newString("0"));
  static const char* dig = "0123456789abcdefghijklmnopqrstuvwxyz";
  std::string s;
  while (u) {
    s.push_back(dig[u % (uint64_t)radix]);
    u /= (uint64_t)radix;
  }
  if (neg)
    s.push_back('-');
  std::reverse(s.begin(), s.end());
  return fromPtr(TAG_STR, rt->newString(s));
}
static JSVal natParseInt(JSRuntime* rt, JSVal, const JSVal* a, u32 n) {
  if (n == 0)
    return fromNum(std::nan(""));
  std::string s = rt->toString(a[0]);
  size_t i = 0;
  while (i < s.size() && (unsigned char)s[i] <= ' ')
    i++;
  bool neg = false;
  if (i < s.size() && (s[i] == '-' || s[i] == '+'))
    neg = (s[i++] == '-');
  int radix = n > 1 && a[1] != JS_UNDEF ? (int)toInt32(a[1]) : 0;
  if (radix == 0)
    if (i + 1 < s.size() && s[i] == '0' && (s[i + 1] == 'x' || s[i + 1] == 'X')) {
      radix = 16;
      i += 2;
    } else
      radix = 10;
  else if (radix == 16 && i + 1 < s.size() && s[i] == '0' && (s[i + 1] == 'x' || s[i + 1] == 'X'))
    i += 2;
  if (radix < 2 || radix > 36)
    return fromNum(std::nan(""));
  double val = 0.0;
  bool any = false;
  for (; i < s.size(); i++) {
    char c = s[i];
    int d = (c >= '0' && c <= '9') ? (c - '0') : (c >= 'a' && c <= 'z') ? (c - 'a' + 10)
                                             : (c >= 'A' && c <= 'Z')   ? (c - 'A' + 10)
                                                                        : 99;
    if (d >= radix)
      break;
    val = val * radix + d;
    any = true;
  }
  return fromNum(any ? (neg ? -val : val) : std::nan(""));
}
static JSVal natParseFloat(JSRuntime* rt, JSVal, const JSVal* a, u32 n) {
  if (n == 0)
    return fromNum(std::nan(""));
  std::string s = rt->toString(a[0]);
  const char* p = s.c_str();
  while (*p && (unsigned char)*p <= ' ')
    p++;
  char* end = nullptr;
  double d = std::strtod(p, &end);
  return fromNum(end == p ? std::nan("") : d);
}
static JSVal natIsNaN(JSRuntime*, JSVal, const JSVal* a, u32 n) {
  return (n == 0 || std::isnan(toNumber(a[0]))) ? JS_TRUE : JS_FALSE;
}
static JSVal natIsFinite(JSRuntime*, JSVal, const JSVal* a, u32 n) {
  return (n > 0 && std::isfinite(toNumber(a[0]))) ? JS_TRUE : JS_FALSE;
}
static JSVal natNumIsNaN(JSRuntime*, JSVal, const JSVal* a, u32 n) {
  return (n > 0 && isNum(a[0]) && std::isnan(asNum(a[0]))) ? JS_TRUE : JS_FALSE;
}
static JSVal natNumIsFinite(JSRuntime*, JSVal, const JSVal* a, u32 n) {
  return (n > 0 && isNum(a[0]) && std::isfinite(asNum(a[0]))) ? JS_TRUE : JS_FALSE;
}
static JSVal natNumIsInt(JSRuntime*, JSVal, const JSVal* a, u32 n) {
  if (n == 0 || !isNum(a[0]))
    return JS_FALSE;
  double d = asNum(a[0]);
  return (std::isfinite(d) && std::trunc(d) == d) ? JS_TRUE : JS_FALSE;
}
static JSVal natBooleanCtor(JSRuntime*, JSVal, const JSVal* a, u32 n) {
  return (n > 0 && isTruthy(a[0])) ? JS_TRUE : JS_FALSE;
}

// Object, Error, Function, console, Date, performance builtins
static JSVal natObjectCtor(JSRuntime* rt, JSVal, const JSVal* a, u32 n) {
  if (n > 0 && (isTag(a[0], TAG_OBJ) || isTag(a[0], TAG_ARR) || isTag(a[0], TAG_TYPED) || isTag(a[0], TAG_FUNC)))
    return a[0];
  return fromPtr(TAG_OBJ, rt->newObject(0, rt->objProto));
}
static JSVal natObjectKeys(JSRuntime* rt, JSVal, const JSVal* a, u32 n) {
  JSArray* out = rt->newArray(0);
  if (n == 0)
    return fromPtr(TAG_ARR, out);
  if (isTag(a[0], TAG_OBJ)) {
    JSObject* o = asPtr<JSObject>(a[0]);
    if (o->flags & OBJ_PROXY) {
      JSVal target = rt->proxies[o].target;
      return natObjectKeys(rt, JS_UNDEF, &target, 1);
    }
    const auto& ord = rt->shapes[o->shapeId].propOrder;
    rt->arrEnsure(out, (u32)ord.size());
    for (u32 pid : ord)
      if (!rt->propIsSym[pid] && rt->isPropEnumerable(o, pid))
        out->data[out->len++] = fromPtr(TAG_STR, rt->propStrs[pid]);
    if (o->flags & OBJ_HAS_ACC) {
      auto ait = rt->accessors.find(o);
      if (ait != rt->accessors.end())
        for (const auto& kv : ait->second)
          if (!rt->propIsSym[kv.first] && rt->isPropEnumerable(o, kv.first)) {
            rt->arrEnsure(out, out->len + 1);
            out->data[out->len++] = fromPtr(TAG_STR, rt->propStrs[kv.first]);
          }
    }
  } else if (isTag(a[0], TAG_ARR)) {
    JSArray* arr = asPtr<JSArray>(a[0]);
    JSVal outV = fromPtr(TAG_ARR, out);
    GcFrame gf{rt->gcTop, &outV, 1};
    rt->gcTop = &gf;
    rt->arrEnsure(out, arr->len);
    for (u32 i = 0; i < arr->len; i++)
      out->data[out->len++] = fromPtr(TAG_STR, rt->newString(std::to_string(i)));
    rt->gcTop = gf.prev;
  }
  return fromPtr(TAG_ARR, out);
}
static JSVal natObjectCreate(JSRuntime* rt, JSVal, const JSVal* a, u32 n) {
  JSObject* p = (n > 0 && isTag(a[0], TAG_OBJ)) ? asPtr<JSObject>(a[0]) : nullptr;
  if (p)
    rt->markProtoChain(p);
  JSObject* o = rt->newObject(0, p);
  if (n > 0 && a[0] == JS_NULL)
    o->proto = nullptr;
  return fromPtr(TAG_OBJ, o);
}
static JSVal natObjectAssign(JSRuntime* rt, JSVal, const JSVal* a, u32 n) {
  if (n == 0 || !isTag(a[0], TAG_OBJ))
    return n > 0 ? a[0] : JS_UNDEF;
  JSObject* dst = asPtr<JSObject>(a[0]);
  for (u32 i = 1; i < n; i++) {
    if (!isTag(a[i], TAG_OBJ))
      continue;
    JSObject* src = asPtr<JSObject>(a[i]);
    const auto& ord = rt->shapes[src->shapeId].propOrder;
    for (u32 pid : ord)
      if (rt->isPropEnumerable(src, pid))
        rt->setObjProp(dst, pid, src->slots[rt->shapes[src->shapeId].propSlot[pid]]);
  }
  return a[0];
}
static JSVal natObjHasOwn(JSRuntime* rt, JSVal th, const JSVal* a, u32 n) {
  if (!isTag(th, TAG_OBJ) || n == 0)
    return JS_FALSE;
  JSObject* o = asPtr<JSObject>(th);
  u32 pid = rt->propKeyId(a[0]);
  if (rt->shapes[o->shapeId].propSlot.count(pid))
    return JS_TRUE;
  if ((o->flags & OBJ_HAS_ACC) && rt->accessors.count(o) && rt->accessors[o].count(pid))
    return JS_TRUE;
  return JS_FALSE;
}
static JSVal natObjToString(JSRuntime* rt, JSVal th, const JSVal*, u32) {
  if (th == JS_UNDEF)
    return fromPtr(TAG_STR, rt->newString("[object Undefined]"));
  if (th == JS_NULL)
    return fromPtr(TAG_STR, rt->newString("[object Null]"));
  if (isTag(th, TAG_OBJ)) {
    JSVal tag = rt->getObjProp(asPtr<JSObject>(th), rt->propSymToStringTag);
    if (isTag(tag, TAG_STR))
      return fromPtr(TAG_STR, rt->newString("[object " + std::string(strView(asPtr<JSString>(tag))) + "]"));
    return fromPtr(TAG_STR, rt->newString("[object Object]"));
  }
  if (isTag(th, TAG_ARR))
    return fromPtr(TAG_STR, rt->newString("[object Array]"));
  if (isTag(th, TAG_STR))
    return fromPtr(TAG_STR, rt->newString("[object String]"));
  if (isNum(th))
    return fromPtr(TAG_STR, rt->newString("[object Number]"));
  if (th == JS_TRUE || th == JS_FALSE)
    return fromPtr(TAG_STR, rt->newString("[object Boolean]"));
  if (isTag(th, TAG_FUNC))
    return fromPtr(TAG_STR, rt->newString("[object Function]"));
  if (isSym(th))
    return fromPtr(TAG_STR, rt->newString("[object Symbol]"));
  if (isBigInt(th))
    return fromPtr(TAG_STR, rt->newString("[object BigInt]"));
  return fromPtr(TAG_STR, rt->newString("[object Object]"));
}
static JSVal makeNamedError(JSRuntime* rt, JSVal th, const char* nm, const JSVal* a, u32 n) {
  JSObject* o = isTag(th, TAG_OBJ) ? asPtr<JSObject>(th) : rt->newObject(0, rt->objProto);
  JSVal ov = fromPtr(TAG_OBJ, o);
  GcFrame gf{rt->gcTop, &ov, 1};
  rt->gcTop = &gf;
  rt->setObjProp(o, rt->propName, fromPtr(TAG_STR, rt->newString(nm)));
  rt->setObjProp(o, rt->propMessage, fromPtr(TAG_STR, rt->newString(n > 0 && a[0] != JS_UNDEF ? rt->toString(a[0]) : "")));
  rt->gcTop = gf.prev;
  return ov;
}
static JSVal natErrorCtor(JSRuntime* rt, JSVal th, const JSVal* a, u32 n) { return makeNamedError(rt, th, "Error", a, n); }
static JSVal natTypeErrorCtor(JSRuntime* rt, JSVal th, const JSVal* a, u32 n) { return makeNamedError(rt, th, "TypeError", a, n); }
static JSVal natRangeErrorCtor(JSRuntime* rt, JSVal th, const JSVal* a, u32 n) { return makeNamedError(rt, th, "RangeError", a, n); }
static JSVal natSyntaxErrorCtor(JSRuntime* rt, JSVal th, const JSVal* a, u32 n) { return makeNamedError(rt, th, "SyntaxError", a, n); }
static JSVal natFnCall(JSRuntime* rt, JSVal th, const JSVal* a, u32 n) {
  JSVal thisArg = n > 0 ? a[0] : JS_UNDEF;
  return rt->call(th, thisArg, n > 1 ? a + 1 : nullptr, n > 1 ? n - 1 : 0);
}
static JSVal natFnApply(JSRuntime* rt, JSVal th, const JSVal* a, u32 n) {
  JSVal thisArg = n > 0 ? a[0] : JS_UNDEF;
  if (n > 1 && isTag(a[1], TAG_ARR)) {
    JSArray* arr = asPtr<JSArray>(a[1]);
    return rt->call(th, thisArg, arr->data, arr->len);
  }
  return rt->call(th, thisArg, nullptr, 0);
}
static JSVal natBoundFn(JSRuntime* rt, JSVal, const JSVal* a, u32 n) {
  JSClosure* cl = rt->curNativeCl;
  JSVal target = cl->upvals[0]->val;
  JSVal boundThis = cl->upvals[1]->val;
  JSArray* pre = asPtr<JSArray>(cl->upvals[2]->val);
  std::vector<JSVal> all;
  all.reserve(pre->len + n);
  for (u32 i = 0; i < pre->len; i++)
    all.push_back(pre->data[i]);
  for (u32 i = 0; i < n; i++)
    all.push_back(a[i]);
  return rt->call(target, boundThis, all.empty() ? nullptr : all.data(), (u32)all.size());
}
static JSVal natFnBind(JSRuntime* rt, JSVal th, const JSVal* a, u32 n) {
  JSVal boundThis = n > 0 ? a[0] : JS_UNDEF;
  JSArray* pre = rt->newArray(n > 1 ? n - 1 : 0);
  for (u32 i = 1; i < n; i++)
    pre->data[i - 1] = a[i];
  JSClosure* b = rt->newClosure(nullptr, natBoundFn, 3);
  b->upvals[0] = rt->newUpval(th);
  b->upvals[1] = rt->newUpval(boundThis);
  b->upvals[2] = rt->newUpval(fromPtr(TAG_ARR, pre));
  return fromPtr(TAG_FUNC, b);
}
static JSVal natConsoleLog(JSRuntime* rt, JSVal, const JSVal* a, u32 n) {
  if (rt->quiet)
    return JS_UNDEF;
  for (u32 i = 0; i < n; i++) {
    if (i)
      fputc(' ', stdout);
    std::string s = rt->toString(a[i]);
    fwrite(s.data(), 1, s.size(), stdout);
  }
  fputc('\n', stdout);
  return JS_UNDEF;
}
static JSVal natDateNow(JSRuntime*, JSVal, const JSVal*, u32) {
  auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch()).count();
  return fromNum((double)ms);
}
static JSVal natPerfNow(JSRuntime* rt, JSVal, const JSVal*, u32) {
  double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - rt->startTime).count();
  return fromNum(ms);
}

// --- Compact Backtracking RegExp Engine ---

struct ReNode {
  enum Kind : u8 { Seq,
                   Alt,
                   Rep,
                   Group,
                   Lit,
                   Dot,
                   Bol,
                   Eol,
                   WordB,
                   Class,
                   Short } kind = Seq;
  bool neg = false, lazy = false;
  char ch = 0;
  u32 minR = 1, maxR = 1, grpIdx = 0;
  std::vector<std::pair<unsigned char, unsigned char>> ranges;
  std::vector<ReNode*> kids;
};

struct ReEngine {
  std::string_view pat;
  size_t pos = 0;
  u32 ngroups = 0;
  bool icase = false, multiline = false;
  std::vector<std::unique_ptr<ReNode>> pool;

  ReNode* mk(ReNode::Kind k) {
    pool.push_back(std::make_unique<ReNode>());
    ReNode* n = pool.back().get();
    n->kind = k;
    return n;
  }
  static unsigned char low(unsigned char c) { return (c >= 'A' && c <= 'Z') ? (unsigned char)(c + 32) : c; }
  static bool isWord(unsigned char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_'; }
  static bool isSpace(unsigned char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v'; }
  static bool isDigit(unsigned char c) { return c >= '0' && c <= '9'; }

  ReNode* parseAlt() {
    ReNode* first = parseSeq();
    if (pos >= pat.size() || pat[pos] != '|')
      return first;
    ReNode* a = mk(ReNode::Alt);
    a->kids.push_back(first);
    while (pos < pat.size() && pat[pos] == '|') {
      pos++;
      a->kids.push_back(parseSeq());
    }
    return a;
  }
  ReNode* parseSeq() {
    ReNode* seq = mk(ReNode::Seq);
    while (pos < pat.size() && pat[pos] != '|' && pat[pos] != ')')
      seq->kids.push_back(parseQuant());
    return seq->kids.size() == 1 ? seq->kids[0] : seq;
  }
  ReNode* parseQuant() {
    ReNode* atom = parseAtom();
    if (pos < pat.size() && (pat[pos] == '*' || pat[pos] == '+' || pat[pos] == '?' || pat[pos] == '{')) {
      u32 lo = 0, hi = UINT32_MAX;
      size_t save = pos;
      bool valid = true;
      if (pat[pos] == '*') {
        pos++;
      } else if (pat[pos] == '+') {
        lo = 1;
        pos++;
      } else if (pat[pos] == '?') {
        hi = 1;
        pos++;
      } else {
        pos++;
        u32 v = 0;
        bool hasD = false;
        while (pos < pat.size() && isDigit((unsigned char)pat[pos])) {
          v = v * 10 + (u32)(pat[pos++] - '0');
          hasD = true;
        }
        if (!hasD)
          valid = false;
        lo = v;
        if (valid && pos < pat.size() && pat[pos] == ',') {
          pos++;
          if (pos < pat.size() && pat[pos] == '}') {
            hi = UINT32_MAX;
            pos++;
          } else {
            u32 v2 = 0;
            bool hasD2 = false;
            while (pos < pat.size() && isDigit((unsigned char)pat[pos])) {
              v2 = v2 * 10 + (u32)(pat[pos++] - '0');
              hasD2 = true;
            }
            if (!hasD2 || pos >= pat.size() || pat[pos] != '}')
              valid = false;
            else {
              hi = v2;
              pos++;
            }
          }
        } else if (valid && pos < pat.size() && pat[pos] == '}') {
          hi = lo;
          pos++;
        } else
          valid = false;
        if (!valid)
          pos = save;
      }
      if (valid) {
        ReNode* r = mk(ReNode::Rep);
        r->minR = lo;
        r->maxR = hi;
        if (pos < pat.size() && pat[pos] == '?') {
          r->lazy = true;
          pos++;
        }
        r->kids.push_back(atom);
        return r;
      }
    }
    return atom;
  }
  char readClassChar() {
    if (pat[pos] == '\\' && pos + 1 < pat.size()) {
      pos++;
      char e = pat[pos++];
      return e == 'n' ? '\n' : e == 't' ? '\t'
                           : e == 'r'   ? '\r'
                                        : e;
    }
    return pat[pos++];
  }
  ReNode* parseAtom() {
    char c = pat[pos++];
    if (c == '^')
      return mk(ReNode::Bol);
    if (c == '$')
      return mk(ReNode::Eol);
    if (c == '.')
      return mk(ReNode::Dot);
    if (c == '(') {
      bool cap = true;
      if (pos + 1 < pat.size() && pat[pos] == '?' && pat[pos + 1] == ':') {
        cap = false;
        pos += 2;
      }
      u32 gi = cap ? ++ngroups : 0;
      ReNode* inner = parseAlt();
      if (pos < pat.size() && pat[pos] == ')')
        pos++;
      if (!cap)
        return inner;
      ReNode* g = mk(ReNode::Group);
      g->grpIdx = gi;
      g->kids.push_back(inner);
      return g;
    }
    if (c == '[') {
      ReNode* cl = mk(ReNode::Class);
      if (pos < pat.size() && pat[pos] == '^') {
        cl->neg = true;
        pos++;
      }
      while (pos < pat.size() && pat[pos] != ']') {
        if (pat[pos] == '\\' && pos + 1 < pat.size() &&
            (pat[pos + 1] == 'd' || pat[pos + 1] == 'w' || pat[pos + 1] == 's')) {
          char sc = pat[pos + 1];
          pos += 2;
          if (sc == 'd')
            cl->ranges.push_back({'0', '9'});
          else if (sc == 'w') {
            cl->ranges.push_back({'a', 'z'});
            cl->ranges.push_back({'A', 'Z'});
            cl->ranges.push_back({'0', '9'});
            cl->ranges.push_back({'_', '_'});
          } else {
            cl->ranges.push_back({' ', ' '});
            cl->ranges.push_back({'\t', '\r'});
          }
        } else {
          unsigned char lo = (unsigned char)readClassChar();
          if (pos + 1 < pat.size() && pat[pos] == '-' && pat[pos + 1] != ']') {
            pos++;
            unsigned char hi = (unsigned char)readClassChar();
            cl->ranges.push_back({lo, hi});
          } else
            cl->ranges.push_back({lo, lo});
        }
      }
      if (pos < pat.size() && pat[pos] == ']')
        pos++;
      return cl;
    }
    if (c == '\\' && pos < pat.size()) {
      char e = pat[pos++];
      if (e == 'b' || e == 'B') {
        ReNode* n = mk(ReNode::WordB);
        n->neg = (e == 'B');
        return n;
      }
      if (e == 'd' || e == 'D' || e == 'w' || e == 'W' || e == 's' || e == 'S') {
        ReNode* n = mk(ReNode::Short);
        n->ch = e;
        return n;
      }
      ReNode* l = mk(ReNode::Lit);
      l->ch = e == 'n' ? '\n' : e == 't' ? '\t'
                            : e == 'r'   ? '\r'
                                         : e;
      return l;
    }
    ReNode* l = mk(ReNode::Lit);
    l->ch = c;
    return l;
  }

  bool matchChar(const ReNode* n, unsigned char ch) const {
    if (n->kind == ReNode::Lit)
      return icase ? (low(ch) == low((unsigned char)n->ch)) : (ch == (unsigned char)n->ch);
    if (n->kind == ReNode::Dot)
      return ch != '\n' && ch != '\r';
    if (n->kind == ReNode::Short) {
      bool r = (n->ch == 'd' || n->ch == 'D')   ? isDigit(ch)
               : (n->ch == 'w' || n->ch == 'W') ? isWord(ch)
                                                : isSpace(ch);
      return (n->ch >= 'A' && n->ch <= 'Z') ? !r : r;
    }
    if (n->kind == ReNode::Class) {
      bool hit = false;
      unsigned char cl = icase ? low(ch) : ch;
      for (auto [lo, hi] : n->ranges) {
        if (icase) {
          for (unsigned int x = lo; x <= hi; x++)
            if (low((unsigned char)x) == cl) {
              hit = true;
              break;
            }
        } else if (ch >= lo && ch <= hi)
          hit = true;
        if (hit)
          break;
      }
      return n->neg ? !hit : hit;
    }
    return false;
  }

  // Continuation-based backtracking matcher over node sequence
  struct Step {
    const ReNode* node;
    u32 idx;
  };
  bool exec(std::string_view s, size_t sp, const std::vector<const ReNode*>& seq, size_t si,
            std::vector<std::pair<int, int>>& grps, size_t& outEnd, int& budget) const {
    if (--budget <= 0)
      return false;
    while (si < seq.size()) {
      const ReNode* n = seq[si++];
      switch (n->kind) {
      case ReNode::Seq: {
        std::vector<const ReNode*> sub(n->kids.begin(), n->kids.end());
        sub.insert(sub.end(), seq.begin() + (ptrdiff_t)si, seq.end());
        return exec(s, sp, sub, 0, grps, outEnd, budget);
      }
      case ReNode::Alt: {
        for (const ReNode* alt : n->kids) {
          auto saved = grps;
          std::vector<const ReNode*> sub = {alt};
          sub.insert(sub.end(), seq.begin() + (ptrdiff_t)si, seq.end());
          if (exec(s, sp, sub, 0, grps, outEnd, budget))
            return true;
          grps = std::move(saved);
        }
        return false;
      }
      case ReNode::Group: {
        if (n->neg) {
          grps[n->grpIdx].second = (int)sp;
          break;
        }
        int prevS = grps[n->grpIdx].first, prevE = grps[n->grpIdx].second;
        grps[n->grpIdx].first = (int)sp;
        ReNode closeNode;
        closeNode.kind = ReNode::Group;
        closeNode.grpIdx = n->grpIdx;
        closeNode.neg = true;  // close marker
        std::vector<const ReNode*> sub = {n->kids[0], &closeNode};
        sub.insert(sub.end(), seq.begin() + (ptrdiff_t)si, seq.end());
        if (exec(s, sp, sub, 0, grps, outEnd, budget))
          return true;
        grps[n->grpIdx] = {prevS, prevE};
        return false;
      }
      case ReNode::Rep: {
        return execRep(s, sp, n, 0, seq, si, grps, outEnd, budget);
      }
      case ReNode::Bol:
        if (!(sp == 0 || (multiline && sp > 0 && s[sp - 1] == '\n')))
          return false;
        break;
      case ReNode::Eol:
        if (!(sp == s.size() || (multiline && s[sp] == '\n')))
          return false;
        break;
      case ReNode::WordB: {
        bool l = sp > 0 && isWord((unsigned char)s[sp - 1]);
        bool r = sp < s.size() && isWord((unsigned char)s[sp]);
        if ((l != r) == n->neg)
          return false;
        break;
      }
      default:
        if (sp >= s.size() || !matchChar(n, (unsigned char)s[sp]))
          return false;
        sp++;
        break;
      }
    }
    outEnd = sp;
    return true;
  }

  bool execRep(std::string_view s, size_t sp, const ReNode* r, u32 cnt,
               const std::vector<const ReNode*>& rest, size_t ri,
               std::vector<std::pair<int, int>>& grps, size_t& outEnd, int& budget) const {
    if (--budget <= 0)
      return false;
    auto tryMore = [&]() -> bool {
      if (cnt >= r->maxR)
        return false;
      const ReNode* atom = r->kids[0];
      // Fast path for single-char atom
      if (atom->kind >= ReNode::Lit) {
        if (sp >= s.size() || !matchChar(atom, (unsigned char)s[sp]))
          return false;
        return execRep(s, sp + 1, r, cnt + 1, rest, ri, grps, outEnd, budget);
      }
      auto saved = grps;
      size_t mid = sp;
      std::vector<const ReNode*> one = {atom};
      if (!exec(s, sp, one, 0, grps, mid, budget)) {
        grps = std::move(saved);
        return false;
      }
      if (mid == sp && cnt >= r->minR)
        return false;
      if (execRep(s, mid, r, cnt + 1, rest, ri, grps, outEnd, budget))
        return true;
      grps = std::move(saved);
      return false;
    };
    if (cnt < r->minR)
      return tryMore();
    if (r->lazy) {
      auto saved = grps;
      if (exec(s, sp, rest, ri, grps, outEnd, budget))
        return true;
      grps = std::move(saved);
      return tryMore();
    }
    if (tryMore())
      return true;
    return exec(s, sp, rest, ri, grps, outEnd, budget);
  }

  ReMatch search(std::string_view s, size_t from) {
    ReNode* root = parseAlt();
    std::vector<const ReNode*> top = {root};
    for (size_t i = from; i <= s.size(); i++) {
      std::vector<std::pair<int, int>> grps(ngroups + 1, {-1, -1});
      size_t endP = i;
      int budget = 200000;
      if (exec(s, i, top, 0, grps, endP, budget)) {
        grps[0] = {(int)i, (int)endP};
        return ReMatch{true, i, endP, std::move(grps)};
      }
    }
    return ReMatch{};
  }
};

static JSVal makeRegExpObj(JSRuntime* rt, std::string pat, std::string flags) {
  JSObject* o = rt->newObject(0, rt->reProto);
  o->flags |= OBJ_NATIVE;
  JSRegExp re;
  re.pattern = std::move(pat);
  re.flags = std::move(flags);
  for (char c : re.flags)
    if (c == 'g')
      re.global = true;
    else if (c == 'i')
      re.icase = true;
    else if (c == 'm')
      re.multiline = true;
  rt->regexps[o] = std::move(re);
  return fromPtr(TAG_OBJ, o);
}

static ReMatch runRegExp(const JSRegExp& re, std::string_view s, size_t from) {
  ReEngine eng;
  eng.pat = re.pattern;
  eng.icase = re.icase;
  eng.multiline = re.multiline;
  return eng.search(s, from);
}

static JSVal natRegExpCtor(JSRuntime* rt, JSVal, const JSVal* a, u32 n) {
  std::string pat = (n > 0 && a[0] != JS_UNDEF) ? rt->toString(a[0]) : "";
  std::string fl = (n > 1 && a[1] != JS_UNDEF) ? rt->toString(a[1]) : "";
  if (n > 0 && isTag(a[0], TAG_OBJ)) {
    auto it = rt->regexps.find(asPtr<JSObject>(a[0]));
    if (it != rt->regexps.end()) {
      pat = it->second.pattern;
      if (n < 2 || a[1] == JS_UNDEF)
        fl = it->second.flags;
    }
  }
  return makeRegExpObj(rt, std::move(pat), std::move(fl));
}
static JSVal natReTest(JSRuntime* rt, JSVal th, const JSVal* a, u32 n) {
  if (!isTag(th, TAG_OBJ))
    return JS_FALSE;
  auto it = rt->regexps.find(asPtr<JSObject>(th));
  if (it == rt->regexps.end())
    return JS_FALSE;
  JSRegExp& re = it->second;
  std::string s = n > 0 ? rt->toString(a[0]) : "undefined";
  size_t from = re.global ? re.lastIndex : 0;
  if (from > s.size()) {
    re.lastIndex = 0;
    return JS_FALSE;
  }
  ReMatch m = runRegExp(re, s, from);
  if (re.global)
    re.lastIndex = m.ok ? (u32)m.end : 0;
  return m.ok ? JS_TRUE : JS_FALSE;
}
static JSVal natReExec(JSRuntime* rt, JSVal th, const JSVal* a, u32 n) {
  if (!isTag(th, TAG_OBJ))
    return JS_NULL;
  auto it = rt->regexps.find(asPtr<JSObject>(th));
  if (it == rt->regexps.end())
    return JS_NULL;
  JSRegExp& re = it->second;
  std::string s = n > 0 ? rt->toString(a[0]) : "undefined";
  size_t from = re.global ? re.lastIndex : 0;
  if (from > s.size()) {
    re.lastIndex = 0;
    return JS_NULL;
  }
  ReMatch m = runRegExp(re, s, from);
  if (!m.ok) {
    if (re.global)
      re.lastIndex = 0;
    return JS_NULL;
  }
  if (re.global)
    re.lastIndex = (u32)m.end;
  JSArray* arr = rt->newArray((u32)m.groups.size());
  JSVal av = fromPtr(TAG_ARR, arr);
  GcFrame gf{rt->gcTop, &av, 1};
  rt->gcTop = &gf;
  for (size_t i = 0; i < m.groups.size(); i++) {
    auto [gs, ge] = m.groups[i];
    arr->data[i] = gs >= 0 ? fromPtr(TAG_STR, rt->newString(s.substr((size_t)gs, (size_t)(ge - gs)))) : JS_UNDEF;
  }
  rt->gcTop = gf.prev;
  return av;
}
static JSVal natReGetSource(JSRuntime* rt, JSVal th, const JSVal*, u32) {
  auto it = isTag(th, TAG_OBJ) ? rt->regexps.find(asPtr<JSObject>(th)) : rt->regexps.end();
  return fromPtr(TAG_STR, rt->newString(it != rt->regexps.end() ? it->second.pattern : ""));
}
static JSVal natReGetFlags(JSRuntime* rt, JSVal th, const JSVal*, u32) {
  auto it = isTag(th, TAG_OBJ) ? rt->regexps.find(asPtr<JSObject>(th)) : rt->regexps.end();
  return fromPtr(TAG_STR, rt->newString(it != rt->regexps.end() ? it->second.flags : ""));
}
static JSVal natReGetLastIndex(JSRuntime* rt, JSVal th, const JSVal*, u32) {
  auto it = isTag(th, TAG_OBJ) ? rt->regexps.find(asPtr<JSObject>(th)) : rt->regexps.end();
  return fromNum(it != rt->regexps.end() ? (double)it->second.lastIndex : 0.0);
}
static JSVal natReSetLastIndex(JSRuntime* rt, JSVal th, const JSVal* a, u32 n) {
  auto it = isTag(th, TAG_OBJ) ? rt->regexps.find(asPtr<JSObject>(th)) : rt->regexps.end();
  if (it != rt->regexps.end() && n > 0)
    it->second.lastIndex = (u32)std::max<int64_t>(0, (int64_t)toNumber(a[0]));
  return JS_UNDEF;
}

static JSVal natStrMatch(JSRuntime* rt, JSVal th, const JSVal* a, u32 n) {
  std::string s = rt->toString(th);
  JSRegExp tmp;
  JSRegExp* re = nullptr;
  if (n > 0 && isTag(a[0], TAG_OBJ) && rt->regexps.count(asPtr<JSObject>(a[0])))
    re = &rt->regexps[asPtr<JSObject>(a[0])];
  else {
    tmp.pattern = (n > 0 && a[0] != JS_UNDEF) ? rt->toString(a[0]) : "";
    re = &tmp;
  }
  if (!re->global) {
    ReMatch m = runRegExp(*re, s, 0);
    if (!m.ok)
      return JS_NULL;
    JSArray* arr = rt->newArray((u32)m.groups.size());
    JSVal av = fromPtr(TAG_ARR, arr);
    GcFrame gf{rt->gcTop, &av, 1};
    rt->gcTop = &gf;
    for (size_t i = 0; i < m.groups.size(); i++) {
      auto [gs, ge] = m.groups[i];
      arr->data[i] = gs >= 0 ? fromPtr(TAG_STR, rt->newString(s.substr((size_t)gs, (size_t)(ge - gs)))) : JS_UNDEF;
    }
    rt->gcTop = gf.prev;
    return av;
  }
  JSArray* out = rt->newArray(0);
  JSVal ov = fromPtr(TAG_ARR, out);
  GcFrame gf{rt->gcTop, &ov, 1};
  rt->gcTop = &gf;
  size_t pos = 0;
  while (pos <= s.size()) {
    ReMatch m = runRegExp(*re, s, pos);
    if (!m.ok)
      break;
    JSVal mv = fromPtr(TAG_STR, rt->newString(s.substr(m.start, m.end - m.start)));
    rt->arrEnsure(out, out->len + 1);
    out->data[out->len++] = mv;
    pos = m.end > pos ? m.end : pos + 1;
  }
  re->lastIndex = 0;
  rt->gcTop = gf.prev;
  return out->len ? ov : JS_NULL;
}

static std::string expandRepl(std::string_view repl, std::string_view src, const ReMatch& m) {
  std::string out;
  for (size_t i = 0; i < repl.size(); i++) {
    if (repl[i] == '$' && i + 1 < repl.size()) {
      char c = repl[i + 1];
      if (c == '$') {
        out.push_back('$');
        i++;
      } else if (c == '&') {
        out.append(src.substr(m.start, m.end - m.start));
        i++;
      } else if (c >= '1' && c <= '9') {
        size_t gi = (size_t)(c - '0');
        if (gi < m.groups.size() && m.groups[gi].first >= 0)
          out.append(src.substr((size_t)m.groups[gi].first, (size_t)(m.groups[gi].second - m.groups[gi].first)));
        i++;
      } else
        out.push_back('$');
    } else
      out.push_back(repl[i]);
  }
  return out;
}

static JSVal natStrReplace(JSRuntime* rt, JSVal th, const JSVal* a, u32 n) {
  std::string s = rt->toString(th);
  if (n < 2)
    return fromPtr(TAG_STR, rt->newString(s));
  bool isFn = isTag(a[1], TAG_FUNC);
  std::string replStr = isFn ? "" : rt->toString(a[1]);
  auto callRepl = [&](const ReMatch& m) -> std::string {
    if (!isFn)
      return expandRepl(replStr, s, m);
    std::vector<JSVal> ca;
    for (auto [gs, ge] : m.groups)
      ca.push_back(gs >= 0 ? fromPtr(TAG_STR, rt->newString(s.substr((size_t)gs, (size_t)(ge - gs)))) : JS_UNDEF);
    ca.push_back(fromNum((double)m.start));
    ca.push_back(th);
    GcFrame gf{rt->gcTop, ca.data(), ca.size()};
    rt->gcTop = &gf;
    JSVal r = rt->call(a[1], JS_UNDEF, ca.data(), (u32)ca.size());
    rt->gcTop = gf.prev;
    return rt->toString(r);
  };
  if (isTag(a[0], TAG_OBJ) && rt->regexps.count(asPtr<JSObject>(a[0]))) {
    JSRegExp re = rt->regexps[asPtr<JSObject>(a[0])];
    std::string out;
    size_t pos = 0;
    for (;;) {
      ReMatch m = runRegExp(re, s, pos);
      if (!m.ok) {
        out.append(s, pos, s.size() - pos);
        break;
      }
      out.append(s, pos, m.start - pos);
      out += callRepl(m);
      pos = m.end;
      if (!re.global) {
        out.append(s, pos, s.size() - pos);
        break;
      }
      if (m.end == m.start) {
        if (pos < s.size())
          out.push_back(s[pos++]);
        else
          break;
      }
    }
    return fromPtr(TAG_STR, rt->newString(out));
  }
  std::string pat = rt->toString(a[0]);
  size_t f = s.find(pat);
  if (f == std::string::npos)
    return fromPtr(TAG_STR, rt->newString(s));
  ReMatch m{true, f, f + pat.size(), {{(int)f, (int)(f + pat.size())}}};
  std::string out = s.substr(0, f) + callRepl(m) + s.substr(f + pat.size());
  return fromPtr(TAG_STR, rt->newString(out));
}

// --- JSON.parse & JSON.stringify ---

static inline void appendInt64(int64_t x, std::string& out) {
  char buf[24];
  char* p = buf + sizeof(buf);
  uint64_t u = x < 0 ? (uint64_t)(-(x + 1)) + 1ULL : (uint64_t)x;
  do {
    *--p = (char)('0' + (u % 10));
    u /= 10;
  } while (u);
  if (x < 0)
    *--p = '-';
  out.append(p, (size_t)(buf + sizeof(buf) - p));
}

struct JsonParser {
  JSRuntime& rt;
  std::string_view s;
  size_t pos = 0;
  // Small direct-mapped property-name intern cache avoiding std::string allocations for repeated keys
  static constexpr size_t KCACHE = 256;
  struct KEnt {
    uint32_t hash = 0;
    u32 pid = ~0u;
    const char* name = nullptr;
    u32 len = 0;
  };
  KEnt kcache[KCACHE];

  inline u32 internKeyView(std::string_view sv) {
    uint32_t h = hashBytes(sv.data(), (u32)sv.size());
    KEnt& e = kcache[h & (KCACHE - 1)];
    if (e.pid != ~0u && e.hash == h && e.len == sv.size() && (e.len == 0 || memcmp(e.name, sv.data(), e.len) == 0))
      return e.pid;
    u32 pid = rt.internProp(std::string(sv));
    e = KEnt{h, pid, rt.propNames[pid].data(), (u32)rt.propNames[pid].size()};
    return pid;
  }
  inline void skipWs() {
    const char* d = s.data();
    size_t n = s.size();
    while (pos < n && (unsigned char)d[pos] <= ' ' && (d[pos] == ' ' || d[pos] == '\t' || d[pos] == '\n' || d[pos] == '\r'))
      pos++;
  }
  bool tryParseSimpleStr(std::string_view& out) {
    const char* d = s.data();
    size_t n = s.size(), p = pos + 1;
    while (p < n) {
      char c = d[p];
      if (c == '"') {
        out = std::string_view(d + pos + 1, p - pos - 1);
        pos = p + 1;
        return true;
      }
      if (c == '\\')
        return false;
      p++;
    }
    return false;
  }
  std::string parseRawStr() {
    pos++;  // skip '"'
    std::string out;
    while (pos < s.size() && s[pos] != '"') {
      if (s[pos] == '\\' && pos + 1 < s.size()) {
        pos++;
        char e = s[pos++];
        if (e == 'n')
          out.push_back('\n');
        else if (e == 't')
          out.push_back('\t');
        else if (e == 'r')
          out.push_back('\r');
        else if (e == 'b')
          out.push_back('\b');
        else if (e == 'f')
          out.push_back('\f');
        else if (e == 'u' && pos + 4 <= s.size()) {
          unsigned int cp = (unsigned int)strtoul(std::string(s.substr(pos, 4)).c_str(), nullptr, 16);
          pos += 4;
          if (cp < 0x80)
            out.push_back((char)cp);
          else if (cp < 0x800) {
            out.push_back((char)(0xc0 | (cp >> 6)));
            out.push_back((char)(0x80 | (cp & 0x3f)));
          } else {
            out.push_back((char)(0xe0 | (cp >> 12)));
            out.push_back((char)(0x80 | ((cp >> 6) & 0x3f)));
            out.push_back((char)(0x80 | (cp & 0x3f)));
          }
        } else
          out.push_back(e);
      } else
        out.push_back(s[pos++]);
    }
    if (pos < s.size())
      pos++;
    return out;
  }
  JSVal parseVal() {
    skipWs();
    if (pos >= s.size())
      rt.throwVal(fromPtr(TAG_STR, rt.newString("SyntaxError: unexpected end of JSON")));
    char c = s[pos];
    if (c == '"') {
      std::string_view sv;
      if (tryParseSimpleStr(sv))
        return fromPtr(TAG_STR, rt.newString(sv));
      return fromPtr(TAG_STR, rt.newString(parseRawStr()));
    }
    if (c == '{') {
      pos++;
      JSObject* o = rt.newObject(0, rt.objProto);
      JSVal ov = fromPtr(TAG_OBJ, o);
      GcFrame gf{rt.gcTop, &ov, 1};
      rt.gcTop = &gf;
      skipWs();
      if (pos < s.size() && s[pos] == '}') {
        pos++;
        rt.gcTop = gf.prev;
        return ov;
      }
      u32 sid = 0;
      for (;;) {
        skipWs();
        if (pos >= s.size() || s[pos] != '"')
          rt.throwVal(fromPtr(TAG_STR, rt.newString("SyntaxError: expected JSON key")));
        std::string_view ksv;
        u32 pid = tryParseSimpleStr(ksv) ? internKeyView(ksv) : rt.internProp(parseRawStr());
        skipWs();
        if (pos >= s.size() || s[pos++] != ':')
          rt.throwVal(fromPtr(TAG_STR, rt.newString("SyntaxError: expected ':'")));
        JSVal v = parseVal();
        // Fast direct inline-slot transition when key is new and fits in INLINE_SLOTS
        const Shape& sh = rt.shapes[sid];
        auto tit = sh.trans.find(pid);
        if (tit != sh.trans.end() && rt.shapes[tit->second].nslots <= INLINE_SLOTS) {
          u32 nsid = tit->second;
          u32 slot = rt.shapes[nsid].nslots - 1;
          o->shapeId = sid = nsid;
          o->inlineSlots[slot] = v;
          rt.noteShapeWrite(nsid, slot, v);
        } else {
          rt.setObjProp(o, pid, v);
          sid = o->shapeId;
        }
        skipWs();
        if (pos < s.size() && s[pos] == ',') {
          pos++;
          continue;
        }
        if (pos < s.size() && s[pos] == '}') {
          pos++;
          break;
        }
        rt.throwVal(fromPtr(TAG_STR, rt.newString("SyntaxError: expected '}'")));
      }
      rt.gcTop = gf.prev;
      return ov;
    }
    if (c == '[') {
      pos++;
      JSArray* a = rt.newArray(0);
      JSVal av = fromPtr(TAG_ARR, a);
      GcFrame gf{rt.gcTop, &av, 1};
      rt.gcTop = &gf;
      skipWs();
      if (pos < s.size() && s[pos] == ']') {
        pos++;
        rt.gcTop = gf.prev;
        return av;
      }
      for (;;) {
        JSVal v = parseVal();
        if (a->len >= a->cap)
          rt.arrEnsure(a, a->len + 1);
        a->data[a->len++] = v;
        skipWs();
        if (pos < s.size() && s[pos] == ',') {
          pos++;
          continue;
        }
        if (pos < s.size() && s[pos] == ']') {
          pos++;
          break;
        }
        rt.throwVal(fromPtr(TAG_STR, rt.newString("SyntaxError: expected ']'")));
      }
      rt.gcTop = gf.prev;
      return av;
    }
    if (c == 't' && s.compare(pos, 4, "true") == 0) {
      pos += 4;
      return JS_TRUE;
    }
    if (c == 'f' && s.compare(pos, 5, "false") == 0) {
      pos += 5;
      return JS_FALSE;
    }
    if (c == 'n' && s.compare(pos, 4, "null") == 0) {
      pos += 4;
      return JS_NULL;
    }
    // Fast integer path before falling back to std::strtod
    const char* d = s.data();
    size_t n = s.size(), p = pos;
    bool neg = false;
    if (d[p] == '-') {
      neg = true;
      p++;
    }
    if (p < n && d[p] >= '0' && d[p] <= '9') {
      int64_t val = 0;
      size_t startD = p;
      while (p < n && d[p] >= '0' && d[p] <= '9' && (p - startD) < 15) {
        val = val * 10 + (d[p] - '0');
        p++;
      }
      if (p == n || (d[p] != '.' && d[p] != 'e' && d[p] != 'E' && (d[p] < '0' || d[p] > '9'))) {
        pos = p;
        return fromNum(neg ? -(double)val : (double)val);
      }
    }
    const char* beg = s.data() + pos;
    char* end = nullptr;
    double dv = std::strtod(beg, &end);
    if (end == beg)
      rt.throwVal(fromPtr(TAG_STR, rt.newString("SyntaxError: unexpected JSON token")));
    pos = (size_t)(end - s.data());
    return fromNum(dv);
  }
};

static inline void jsonEscapeStr(std::string_view s, std::string& out) {
  const char* p = s.data();
  size_t n = s.size();
  size_t i = 0;
  for (; i < n; i++) {
    unsigned char c = (unsigned char)p[i];
    if (c < 0x20 || c == '"' || c == '\\')
      break;
  }
  out.push_back('"');
  if (i == n) {
    out.append(p, n);
    out.push_back('"');
    return;
  }
  if (i > 0)
    out.append(p, i);
  for (; i < n; i++) {
    unsigned char c = (unsigned char)p[i];
    if (c == '"')
      out += "\\\"";
    else if (c == '\\')
      out += "\\\\";
    else if (c == '\b')
      out += "\\b";
    else if (c == '\f')
      out += "\\f";
    else if (c == '\n')
      out += "\\n";
    else if (c == '\r')
      out += "\\r";
    else if (c == '\t')
      out += "\\t";
    else if (c < 0x20) {
      char buf[8];
      snprintf(buf, sizeof buf, "\\u%04x", c);
      out += buf;
    } else
      out.push_back((char)c);
  }
  out.push_back('"');
}

static bool jsonStringifyVal(JSRuntime* rt, JSVal v, std::string& out) {
  if (v == JS_UNDEF || isTag(v, TAG_FUNC))
    return false;
  if (v == JS_NULL) {
    out.append("null", 4);
    return true;
  }
  if (v == JS_TRUE) {
    out.append("true", 4);
    return true;
  }
  if (v == JS_FALSE) {
    out.append("false", 5);
    return true;
  }
  if (isNum(v)) {
    double d = asNum(v);
    if (!std::isfinite(d))
      out.append("null", 4);
    else if (d >= -9007199254740991.0 && d <= 9007199254740991.0 && d == (double)(int64_t)d)
      appendInt64((int64_t)d, out);
    else
      out += rt->toString(v);
    return true;
  }
  if (isTag(v, TAG_STR)) {
    jsonEscapeStr(strView(asPtr<JSString>(v)), out);
    return true;
  }
  if (isTag(v, TAG_ARR)) {
    JSArray* a = asPtr<JSArray>(v);
    out.push_back('[');
    for (u32 i = 0; i < a->len; i++) {
      if (i)
        out.push_back(',');
      if (!jsonStringifyVal(rt, a->data[i], out))
        out.append("null", 4);
    }
    out.push_back(']');
    return true;
  }
  if (isTag(v, TAG_OBJ)) {
    JSObject* o = asPtr<JSObject>(v);
    out.push_back('{');
    bool first = true;
    const auto& ord = rt->shapes[o->shapeId].propOrder;
    bool hasMeta = (o->flags & OBJ_HAS_META) != 0;
    JSVal* sl = o->slots;
    for (size_t idx = 0; idx < ord.size(); idx++) {
      u32 pid = ord[idx];
      if (rt->propIsSym[pid] || (hasMeta && !rt->isPropEnumerable(o, pid)))
        continue;
      JSVal pv = sl[idx];
      if (pv == JS_UNDEF || isTag(pv, TAG_FUNC) || isSym(pv))
        continue;
      if (!first)
        out.push_back(',');
      first = false;
      jsonEscapeStr(rt->propNames[pid], out);
      out.push_back(':');
      jsonStringifyVal(rt, pv, out);
    }
    out.push_back('}');
    return true;
  }
  out.append("null", 4);
  return true;
}

static JSVal natJsonParse(JSRuntime* rt, JSVal, const JSVal* a, u32 n) {
  if (n == 0)
    rt->throwVal(fromPtr(TAG_STR, rt->newString("SyntaxError: unexpected end of JSON")));
  rt->maybeGC();
  if (isTag(a[0], TAG_STR)) {
    JSString* js = asPtr<JSString>(a[0]);
    JSVal root = a[0];
    GcFrame gf{rt->gcTop, &root, 1};
    rt->gcTop = &gf;
    JsonParser jp{*rt, strView(js), 0, {}};
    JSVal res = jp.parseVal();
    rt->gcTop = gf.prev;
    return res;
  }
  std::string s = rt->toString(a[0]);
  JsonParser jp{*rt, s, 0, {}};
  return jp.parseVal();
}
static JSVal natJsonStringify(JSRuntime* rt, JSVal, const JSVal* a, u32 n) {
  if (n == 0)
    return JS_UNDEF;
  rt->maybeGC();
  std::string out;
  out.reserve(4096);
  if (!jsonStringifyVal(rt, a[0], out))
    return JS_UNDEF;
  return fromPtr(TAG_STR, rt->newString(out));
}

// --- Map & Set Builtins ---

static JSVal natMapCtor(JSRuntime* rt, JSVal, const JSVal* a, u32 n) {
  rt->maybeGC();
  JSObject* o = rt->newObject(0, rt->mapProto);
  o->flags |= OBJ_NATIVE;
  JSMap& m = rt->maps[o];
  JSVal mv = fromPtr(TAG_OBJ, o);
  if (n > 0 && isTag(a[0], TAG_ARR)) {
    JSArray* init = asPtr<JSArray>(a[0]);
    for (u32 i = 0; i < init->len; i++) {
      if (isTag(init->data[i], TAG_ARR)) {
        JSArray* pair = asPtr<JSArray>(init->data[i]);
        JSVal k = pair->len > 0 ? pair->data[0] : JS_UNDEF;
        JSVal v = pair->len > 1 ? pair->data[1] : JS_UNDEF;
        m.set(k, v);
      }
    }
  }
  return mv;
}
static JSVal natMapSet(JSRuntime* rt, JSVal th, const JSVal* a, u32 n) {
  if (!isTag(th, TAG_OBJ))
    return th;
  auto it = rt->maps.find(asPtr<JSObject>(th));
  if (it == rt->maps.end())
    return th;
  it->second.set(n > 0 ? a[0] : JS_UNDEF, n > 1 ? a[1] : JS_UNDEF);
  return th;
}
static JSVal natMapGet(JSRuntime* rt, JSVal th, const JSVal* a, u32 n) {
  if (!isTag(th, TAG_OBJ))
    return JS_UNDEF;
  auto it = rt->maps.find(asPtr<JSObject>(th));
  if (it == rt->maps.end())
    return JS_UNDEF;
  int64_t idx = it->second.findIdx(n > 0 ? a[0] : JS_UNDEF);
  return idx >= 0 ? it->second.entries[(size_t)idx].second : JS_UNDEF;
}
static JSVal natMapHas(JSRuntime* rt, JSVal th, const JSVal* a, u32 n) {
  if (!isTag(th, TAG_OBJ))
    return JS_FALSE;
  auto it = rt->maps.find(asPtr<JSObject>(th));
  if (it == rt->maps.end())
    return JS_FALSE;
  return it->second.findIdx(n > 0 ? a[0] : JS_UNDEF) >= 0 ? JS_TRUE : JS_FALSE;
}
static JSVal natMapDelete(JSRuntime* rt, JSVal th, const JSVal* a, u32 n) {
  if (!isTag(th, TAG_OBJ))
    return JS_FALSE;
  auto it = rt->maps.find(asPtr<JSObject>(th));
  if (it == rt->maps.end())
    return JS_FALSE;
  return it->second.erase(n > 0 ? a[0] : JS_UNDEF) ? JS_TRUE : JS_FALSE;
}
static JSVal natMapClear(JSRuntime* rt, JSVal th, const JSVal*, u32) {
  if (isTag(th, TAG_OBJ)) {
    auto it = rt->maps.find(asPtr<JSObject>(th));
    if (it != rt->maps.end())
      it->second.clear();
  }
  return JS_UNDEF;
}
static JSVal natMapSize(JSRuntime* rt, JSVal th, const JSVal*, u32) {
  auto it = isTag(th, TAG_OBJ) ? rt->maps.find(asPtr<JSObject>(th)) : rt->maps.end();
  return fromNum(it != rt->maps.end() ? (double)it->second.count : 0.0);
}
static JSVal natMapEntries(JSRuntime* rt, JSVal th, const JSVal*, u32) {
  JSArray* out = rt->newArray(0);
  JSVal ov = fromPtr(TAG_ARR, out);
  JSVal roots[2] = {th, ov};
  GcFrame gf{rt->gcTop, roots, 2};
  rt->gcTop = &gf;
  auto it = isTag(th, TAG_OBJ) ? rt->maps.find(asPtr<JSObject>(th)) : rt->maps.end();
  if (it != rt->maps.end()) {
    rt->arrEnsure(out, it->second.count);
    for (size_t i = 0; i < it->second.entries.size(); i++) {
      if (!it->second.alive[i])
        continue;
      JSArray* pair = rt->newArray(2);
      pair->data[0] = it->second.entries[i].first;
      pair->data[1] = it->second.entries[i].second;
      out->data[out->len++] = fromPtr(TAG_ARR, pair);
    }
  }
  rt->gcTop = gf.prev;
  return ov;
}
static JSVal natMapKeys(JSRuntime* rt, JSVal th, const JSVal*, u32) {
  JSArray* out = rt->newArray(0);
  auto it = isTag(th, TAG_OBJ) ? rt->maps.find(asPtr<JSObject>(th)) : rt->maps.end();
  if (it != rt->maps.end()) {
    rt->arrEnsure(out, it->second.count);
    for (size_t i = 0; i < it->second.entries.size(); i++)
      if (it->second.alive[i])
        out->data[out->len++] = it->second.entries[i].first;
  }
  return fromPtr(TAG_ARR, out);
}
static JSVal natMapValues(JSRuntime* rt, JSVal th, const JSVal*, u32) {
  JSArray* out = rt->newArray(0);
  auto it = isTag(th, TAG_OBJ) ? rt->maps.find(asPtr<JSObject>(th)) : rt->maps.end();
  if (it != rt->maps.end()) {
    rt->arrEnsure(out, it->second.count);
    for (size_t i = 0; i < it->second.entries.size(); i++)
      if (it->second.alive[i])
        out->data[out->len++] = it->second.entries[i].second;
  }
  return fromPtr(TAG_ARR, out);
}

static JSVal natSetCtor(JSRuntime* rt, JSVal, const JSVal* a, u32 n) {
  rt->maybeGC();
  JSObject* o = rt->newObject(0, rt->setProto);
  o->flags |= OBJ_NATIVE;
  JSSet& s = rt->sets[o];
  if (n > 0 && isTag(a[0], TAG_ARR)) {
    JSArray* init = asPtr<JSArray>(a[0]);
    for (u32 i = 0; i < init->len; i++)
      s.add(init->data[i]);
  }
  return fromPtr(TAG_OBJ, o);
}
static JSVal natSetAdd(JSRuntime* rt, JSVal th, const JSVal* a, u32 n) {
  if (!isTag(th, TAG_OBJ))
    return th;
  auto it = rt->sets.find(asPtr<JSObject>(th));
  if (it == rt->sets.end())
    return th;
  it->second.add(n > 0 ? a[0] : JS_UNDEF);
  return th;
}
static JSVal natSetHas(JSRuntime* rt, JSVal th, const JSVal* a, u32 n) {
  if (!isTag(th, TAG_OBJ))
    return JS_FALSE;
  auto it = rt->sets.find(asPtr<JSObject>(th));
  if (it == rt->sets.end())
    return JS_FALSE;
  return it->second.has(n > 0 ? a[0] : JS_UNDEF) ? JS_TRUE : JS_FALSE;
}
static JSVal natSetDelete(JSRuntime* rt, JSVal th, const JSVal* a, u32 n) {
  if (!isTag(th, TAG_OBJ))
    return JS_FALSE;
  auto it = rt->sets.find(asPtr<JSObject>(th));
  if (it == rt->sets.end())
    return JS_FALSE;
  return it->second.erase(n > 0 ? a[0] : JS_UNDEF) ? JS_TRUE : JS_FALSE;
}
static JSVal natSetClear(JSRuntime* rt, JSVal th, const JSVal*, u32) {
  if (isTag(th, TAG_OBJ)) {
    auto it = rt->sets.find(asPtr<JSObject>(th));
    if (it != rt->sets.end())
      it->second.clear();
  }
  return JS_UNDEF;
}
static JSVal natSetSize(JSRuntime* rt, JSVal th, const JSVal*, u32) {
  auto it = isTag(th, TAG_OBJ) ? rt->sets.find(asPtr<JSObject>(th)) : rt->sets.end();
  return fromNum(it != rt->sets.end() ? (double)it->second.count : 0.0);
}
static JSVal natSetValues(JSRuntime* rt, JSVal th, const JSVal*, u32) {
  JSArray* out = rt->newArray(0);
  auto it = isTag(th, TAG_OBJ) ? rt->sets.find(asPtr<JSObject>(th)) : rt->sets.end();
  if (it != rt->sets.end()) {
    rt->arrEnsure(out, it->second.count);
    for (size_t i = 0; i < it->second.entries.size(); i++)
      if (it->second.alive[i])
        out->data[out->len++] = it->second.entries[i];
  }
  return fromPtr(TAG_ARR, out);
}

// --- Object.values / Object.entries / Object.fromEntries / Array.from ---

static JSVal natObjectValues(JSRuntime* rt, JSVal, const JSVal* a, u32 n) {
  JSArray* out = rt->newArray(0);
  if (n == 0)
    return fromPtr(TAG_ARR, out);
  if (isTag(a[0], TAG_OBJ)) {
    JSObject* o = asPtr<JSObject>(a[0]);
    const auto& ord = rt->shapes[o->shapeId].propOrder;
    rt->arrEnsure(out, (u32)ord.size());
    for (u32 pid : ord)
      if (!rt->propIsSym[pid] && rt->isPropEnumerable(o, pid))
        out->data[out->len++] = o->slots[rt->shapes[o->shapeId].propSlot[pid]];
  } else if (isTag(a[0], TAG_ARR)) {
    JSArray* arr = asPtr<JSArray>(a[0]);
    rt->arrEnsure(out, arr->len);
    for (u32 i = 0; i < arr->len; i++)
      out->data[out->len++] = arr->data[i];
  }
  return fromPtr(TAG_ARR, out);
}
static JSVal natObjectEntries(JSRuntime* rt, JSVal, const JSVal* a, u32 n) {
  JSArray* out = rt->newArray(0);
  JSVal ov = fromPtr(TAG_ARR, out);
  JSVal roots[2] = {n > 0 ? a[0] : JS_UNDEF, ov};
  GcFrame gf{rt->gcTop, roots, 2};
  rt->gcTop = &gf;
  if (n > 0 && isTag(a[0], TAG_OBJ)) {
    JSObject* o = asPtr<JSObject>(a[0]);
    const auto& ord = rt->shapes[o->shapeId].propOrder;
    rt->arrEnsure(out, (u32)ord.size());
    for (u32 pid : ord) {
      if (rt->propIsSym[pid] || !rt->isPropEnumerable(o, pid))
        continue;
      JSArray* pair = rt->newArray(2);
      pair->data[0] = fromPtr(TAG_STR, rt->propStrs[pid]);
      pair->data[1] = o->slots[rt->shapes[o->shapeId].propSlot[pid]];
      out->data[out->len++] = fromPtr(TAG_ARR, pair);
    }
  }
  rt->gcTop = gf.prev;
  return ov;
}
static JSVal natObjectFromEntries(JSRuntime* rt, JSVal, const JSVal* a, u32 n) {
  JSObject* o = rt->newObject(0, rt->objProto);
  JSVal ov = fromPtr(TAG_OBJ, o);
  JSVal roots[2] = {n > 0 ? a[0] : JS_UNDEF, ov};
  GcFrame gf{rt->gcTop, roots, 2};
  rt->gcTop = &gf;
  if (n > 0) {
    auto items = rt->iterableToVec(a[0]);
    for (JSVal it : items) {
      if (isTag(it, TAG_ARR)) {
        JSArray* p = asPtr<JSArray>(it);
        JSVal k = p->len > 0 ? p->data[0] : JS_UNDEF;
        JSVal v = p->len > 1 ? p->data[1] : JS_UNDEF;
        rt->setObjProp(o, rt->propKeyId(k), v);
      }
    }
  }
  rt->gcTop = gf.prev;
  return ov;
}
static JSVal natArrayFrom(JSRuntime* rt, JSVal, const JSVal* a, u32 n) {
  JSArray* out = rt->newArray(0);
  if (n == 0)
    return fromPtr(TAG_ARR, out);
  JSVal src = a[0], mapFn = (n > 1 && isTag(a[1], TAG_FUNC)) ? a[1] : JS_UNDEF;
  JSVal ov = fromPtr(TAG_ARR, out);
  JSVal roots[3] = {src, mapFn, ov};
  GcFrame gf{rt->gcTop, roots, 3};
  rt->gcTop = &gf;
  auto pushItem = [&](JSVal v, u32 idx) {
    if (mapFn != JS_UNDEF) {
      JSVal ca[2] = {v, fromNum((double)idx)};
      v = rt->call(mapFn, JS_UNDEF, ca, 2);
    }
    rt->arrEnsure(out, out->len + 1);
    out->data[out->len++] = v;
  };
  if (isTag(src, TAG_ARR)) {
    JSArray* arr = asPtr<JSArray>(src);
    for (u32 i = 0; i < arr->len; i++)
      pushItem(arr->data[i], i);
  } else if (isTag(src, TAG_TYPED)) {
    JSTypedArray* t = asPtr<JSTypedArray>(src);
    for (u32 i = 0; i < t->len; i++)
      pushItem(rt->getElem(src, fromNum((double)i)), i);
  } else if (isTag(src, TAG_STR)) {
    JSString* s = asPtr<JSString>(src);
    for (u32 i = 0; i < s->len; i++)
      pushItem(fromPtr(TAG_STR, rt->newStringRaw(s->data + i, 1)), i);
  } else if (isTag(src, TAG_OBJ) && rt->sets.count(asPtr<JSObject>(src))) {
    JSVal vals = natSetValues(rt, src, nullptr, 0);
    JSArray* sa = asPtr<JSArray>(vals);
    for (u32 i = 0; i < sa->len; i++)
      pushItem(sa->data[i], i);
  } else if (isTag(src, TAG_OBJ) && rt->maps.count(asPtr<JSObject>(src))) {
    JSVal ents = natMapEntries(rt, src, nullptr, 0);
    JSArray* ma = asPtr<JSArray>(ents);
    for (u32 i = 0; i < ma->len; i++)
      pushItem(ma->data[i], i);
  } else if (isTag(src, TAG_OBJ)) {
    JSVal iterFn = rt->getObjProp(asPtr<JSObject>(src), rt->propSymIterator);
    if (isTag(iterFn, TAG_FUNC)) {
      auto items = rt->iterableToVec(src);
      for (u32 i = 0; i < (u32)items.size(); i++)
        pushItem(items[i], i);
    } else {
      u32 len = (u32)std::max<int64_t>(0, (int64_t)toNumber(rt->getProp(src, rt->propLength)));
      for (u32 i = 0; i < len; i++)
        pushItem(rt->getElem(src, fromNum((double)i)), i);
    }
  }
  rt->gcTop = gf.prev;
  return ov;
}

// --- Object Meta-API, Symbol, BigInt, WeakMap/WeakSet, ArrayBuffer/DataView, Proxy/Reflect ---

static double jsNowMs() {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static JSVal natObjectDefineProperty(JSRuntime* rt, JSVal, const JSVal* a, u32 n) {
  if (n < 3 || (!isTag(a[0], TAG_OBJ) && !isTag(a[0], TAG_FUNC)) || !isTag(a[2], TAG_OBJ))
    rt->throwTypeError("Object.defineProperty requires an object and descriptor");
  JSObject* o = nullptr;
  if (isTag(a[0], TAG_OBJ))
    o = asPtr<JSObject>(a[0]);
  else {
    JSClosure* cl = asPtr<JSClosure>(a[0]);
    if (!cl->props)
      cl->props = rt->newObject(0, rt->fnProto);
    o = cl->props;
  }
  if (o->flags & OBJ_FROZEN)
    rt->throwTypeError("Cannot define property on frozen object");
  u32 pid = rt->propKeyId(a[1]);
  JSObject* desc = asPtr<JSObject>(a[2]);
  auto hasKey = [&](const char* k) {
    u32 kp = rt->internProp(k);
    return rt->shapes[desc->shapeId].propSlot.count(kp) != 0 ||
           ((desc->flags & OBJ_HAS_ACC) && rt->accessors.count(desc) && rt->accessors[desc].count(kp));
  };
  bool exists = rt->shapes[o->shapeId].propSlot.count(pid) != 0 ||
                ((o->flags & OBJ_HAS_ACC) && rt->accessors.count(o) && rt->accessors[o].count(pid));
  if (exists && !rt->isPropConfigurable(o, pid))
    rt->throwTypeError("Cannot redefine non-configurable property");
  bool isAcc = hasKey("get") || hasKey("set");
  PropMeta pm;
  if (exists && (o->flags & OBJ_HAS_META) && rt->propMeta.count(o) && rt->propMeta[o].count(pid))
    pm = rt->propMeta[o][pid];
  else if (!exists)
    pm = PropMeta{false, false, false};
  if (hasKey("enumerable"))
    pm.enumerable = isTruthy(rt->getObjProp(desc, rt->internProp("enumerable")));
  if (hasKey("configurable"))
    pm.configurable = isTruthy(rt->getObjProp(desc, rt->internProp("configurable")));
  if (isAcc) {
    JSVal g = hasKey("get") ? rt->getObjProp(desc, rt->internProp("get")) : JS_UNDEF;
    JSVal s = hasKey("set") ? rt->getObjProp(desc, rt->internProp("set")) : JS_UNDEF;
    if (hasKey("get"))
      rt->defineAccessor(o, pid, g, false);
    if (hasKey("set"))
      rt->defineAccessor(o, pid, s, true);
  } else {
    if (hasKey("writable"))
      pm.writable = isTruthy(rt->getObjProp(desc, rt->internProp("writable")));
    JSVal val = hasKey("value") ? rt->getObjProp(desc, rt->internProp("value"))
                                : (exists ? rt->getObjProp(o, pid) : JS_UNDEF);
    // Bypass writable check during defineProperty itself
    u32 savedFlags = o->flags;
    o->flags &= ~(OBJ_HAS_META | OBJ_FROZEN);
    rt->setObjProp(o, pid, val);
    o->flags = savedFlags;
  }
  o->flags |= OBJ_HAS_META;
  rt->propMeta[o][pid] = pm;
  if (o->flags & OBJ_PROTO)
    rt->protoEpoch++;
  return a[0];
}

static JSVal natObjectGetOwnPropDesc(JSRuntime* rt, JSVal, const JSVal* a, u32 n) {
  if (n < 2 || (!isTag(a[0], TAG_OBJ) && !isTag(a[0], TAG_FUNC)))
    return JS_UNDEF;
  JSObject* o = isTag(a[0], TAG_OBJ) ? asPtr<JSObject>(a[0]) : asPtr<JSClosure>(a[0])->props;
  if (!o)
    return JS_UNDEF;
  u32 pid = rt->propKeyId(a[1]);
  bool isData = rt->shapes[o->shapeId].propSlot.count(pid) != 0;
  bool isAcc = (o->flags & OBJ_HAS_ACC) && rt->accessors.count(o) && rt->accessors[o].count(pid);
  if (!isData && !isAcc)
    return JS_UNDEF;
  PropMeta pm;
  if ((o->flags & OBJ_HAS_META) && rt->propMeta.count(o) && rt->propMeta[o].count(pid))
    pm = rt->propMeta[o][pid];
  if (o->flags & OBJ_FROZEN) {
    pm.writable = false;
    pm.configurable = false;
  }
  JSObject* d = rt->newObject(0, rt->objProto);
  JSVal dv = fromPtr(TAG_OBJ, d);
  GcFrame gf{rt->gcTop, &dv, 1};
  rt->gcTop = &gf;
  if (isAcc) {
    const Accessor& acc = rt->accessors[o][pid];
    rt->setObjProp(d, rt->propGet, acc.getter);
    rt->setObjProp(d, rt->propSet, acc.setter);
  } else {
    rt->setObjProp(d, rt->propValue, o->slots[rt->shapes[o->shapeId].propSlot[pid]]);
    rt->setObjProp(d, rt->internProp("writable"), pm.writable ? JS_TRUE : JS_FALSE);
  }
  rt->setObjProp(d, rt->internProp("enumerable"), pm.enumerable ? JS_TRUE : JS_FALSE);
  rt->setObjProp(d, rt->internProp("configurable"), pm.configurable ? JS_TRUE : JS_FALSE);
  rt->gcTop = gf.prev;
  return dv;
}

static JSVal natObjectGetOwnPropSyms(JSRuntime* rt, JSVal, const JSVal* a, u32 n) {
  JSArray* out = rt->newArray(0);
  if (n > 0 && isTag(a[0], TAG_OBJ)) {
    JSObject* o = asPtr<JSObject>(a[0]);
    for (u32 pid : rt->shapes[o->shapeId].propOrder)
      if (rt->propIsSym[pid]) {
        rt->arrEnsure(out, out->len + 1);
        out->data[out->len++] = fromSym(rt->propSymId[pid]);
      }
  }
  return fromPtr(TAG_ARR, out);
}

static JSVal natObjectFreeze(JSRuntime* rt, JSVal, const JSVal* a, u32 n) {
  if (n == 0 || !isTag(a[0], TAG_OBJ))
    return n > 0 ? a[0] : JS_UNDEF;
  JSObject* o = asPtr<JSObject>(a[0]);
  o->flags |= OBJ_FROZEN;
  if (o->flags & OBJ_PROTO)
    rt->protoEpoch++;
  return a[0];
}
static JSVal natObjectIsFrozen(JSRuntime*, JSVal, const JSVal* a, u32 n) {
  if (n == 0 || !isTag(a[0], TAG_OBJ))
    return JS_TRUE;
  return (asPtr<JSObject>(a[0])->flags & OBJ_FROZEN) ? JS_TRUE : JS_FALSE;
}
static JSVal natObjectGetProto(JSRuntime* rt, JSVal, const JSVal* a, u32 n) {
  if (n == 0)
    return JS_NULL;
  JSVal v = a[0];
  if (isTag(v, TAG_OBJ)) {
    JSObject* p = asPtr<JSObject>(v)->proto;
    return p ? fromPtr(TAG_OBJ, p) : JS_NULL;
  }
  if (isTag(v, TAG_ARR))
    return fromPtr(TAG_OBJ, rt->arrProto);
  if (isTag(v, TAG_TYPED))
    return fromPtr(TAG_OBJ, rt->taProto);
  if (isTag(v, TAG_STR))
    return fromPtr(TAG_OBJ, rt->strProto);
  if (isTag(v, TAG_FUNC))
    return fromPtr(TAG_OBJ, rt->fnProto);
  if (isNum(v))
    return fromPtr(TAG_OBJ, rt->numProto);
  if (isSym(v))
    return fromPtr(TAG_OBJ, rt->symProto);
  if (isBigInt(v))
    return fromPtr(TAG_OBJ, rt->bigIntProto);
  return JS_NULL;
}
static JSVal natObjectSetProto(JSRuntime* rt, JSVal, const JSVal* a, u32 n) {
  if (n < 2 || !isTag(a[0], TAG_OBJ))
    return n > 0 ? a[0] : JS_UNDEF;
  JSObject* o = asPtr<JSObject>(a[0]);
  if (o->flags & OBJ_FROZEN)
    rt->throwTypeError("Cannot set prototype of frozen object");
  o->proto = isTag(a[1], TAG_OBJ) ? asPtr<JSObject>(a[1]) : nullptr;
  if (o->proto)
    rt->markProtoChain(o->proto);
  rt->protoEpoch++;
  return a[0];
}
static JSVal natObjectIs(JSRuntime* rt, JSVal, const JSVal* a, u32 n) {
  JSVal x = n > 0 ? a[0] : JS_UNDEF, y = n > 1 ? a[1] : JS_UNDEF;
  if (isNum(x) && isNum(y)) {
    double dx = asNum(x), dy = asNum(y);
    if (std::isnan(dx) && std::isnan(dy))
      return JS_TRUE;
    if (dx == 0.0 && dy == 0.0)
      return f64Bits(dx) == f64Bits(dy) ? JS_TRUE : JS_FALSE;
    return dx == dy ? JS_TRUE : JS_FALSE;
  }
  return rt->evalBin(B_SEQ, x, y);
}

// --- Symbol Builtins ---
static JSVal natSymCtor(JSRuntime* rt, JSVal, const JSVal* a, u32 n) {
  bool hasDesc = n > 0 && a[0] != JS_UNDEF;
  std::string desc = hasDesc ? rt->toString(a[0]) : "";
  return fromSym(rt->newSymbol(std::move(desc), hasDesc));
}
static JSVal natSymFor(JSRuntime* rt, JSVal, const JSVal* a, u32 n) {
  std::string key = n > 0 ? rt->toString(a[0]) : "undefined";
  auto it = rt->symRegistry.find(key);
  if (it != rt->symRegistry.end())
    return fromSym(it->second);
  u32 id = rt->newSymbol(key, true);
  rt->symRegistry[key] = id;
  rt->symKeyById[id] = key;
  return fromSym(id);
}
static JSVal natSymKeyFor(JSRuntime* rt, JSVal, const JSVal* a, u32 n) {
  if (n == 0 || !isSym(a[0]))
    rt->throwTypeError("Symbol.keyFor requires a symbol");
  auto it = rt->symKeyById.find(asSym(a[0]));
  return it != rt->symKeyById.end() ? fromPtr(TAG_STR, rt->newString(it->second)) : JS_UNDEF;
}
static JSVal natSymToString(JSRuntime* rt, JSVal th, const JSVal*, u32) {
  return fromPtr(TAG_STR, rt->newString(rt->toString(th)));
}
static JSVal natSymValueOf(JSRuntime*, JSVal th, const JSVal*, u32) { return th; }
static JSVal natSymDescription(JSRuntime* rt, JSVal th, const JSVal*, u32) {
  if (!isSym(th))
    return JS_UNDEF;
  const JSSymbol& s = rt->symbols[asSym(th)];
  return s.hasDesc ? fromPtr(TAG_STR, rt->newString(s.desc)) : JS_UNDEF;
}

// --- BigInt Builtins ---
static JSVal natBigIntCtor(JSRuntime* rt, JSVal, const JSVal* a, u32 n) {
  rt->hasAnyBigInt = true;
  if (n == 0)
    rt->throwTypeError("Cannot convert undefined to a BigInt");
  JSVal v = a[0];
  if (isTag(v, TAG_OBJ))
    v = rt->toPrimitive(v, "number");
  if (isBigInt(v))
    return v;
  if (v == JS_TRUE)
    return rt->newBigInt(bnFromI64(1));
  if (v == JS_FALSE)
    return JS_BIGINT_ZERO;
  if (isNum(v)) {
    double d = asNum(v);
    if (!std::isfinite(d) || std::trunc(d) != d)
      rt->throwRangeError("The number cannot be converted to a BigInt because it is not an integer");
    if (d == 0.0)
      return JS_BIGINT_ZERO;
    bool neg = d < 0;
    double ad = std::fabs(d);
    int exp = 0;
    double mant = std::frexp(ad, &exp);
    uint64_t m53 = (uint64_t)std::ldexp(mant, 53);
    BigNum bn = bnFromU64(m53);
    if (exp > 53)
      bn = bnShlU(bn, (uint64_t)(exp - 53));
    else if (exp < 53)
      bn = bnShrU(bn, (uint64_t)(53 - exp));
    bn.neg = neg;
    bn.norm();
    return rt->newBigInt(bn);
  }
  if (isTag(v, TAG_STR)) {
    BigNum bn;
    if (!bnFromStr(strView(asPtr<JSString>(v)), bn))
      rt->throwSyntaxError("Cannot convert string to a BigInt");
    return rt->newBigInt(bn);
  }
  rt->throwTypeError("Cannot convert value to a BigInt");
}
static JSVal natBigIntToString(JSRuntime* rt, JSVal th, const JSVal* a, u32 n) {
  int radix = (n > 0 && a[0] != JS_UNDEF) ? (int)toInt32(a[0]) : 10;
  if (radix < 2 || radix > 36)
    rt->throwRangeError("toString() radix must be between 2 and 36");
  return fromPtr(TAG_STR, rt->newString(bnToStr(bnFromVal(th), radix)));
}
static JSVal natBigIntValueOf(JSRuntime*, JSVal th, const JSVal*, u32) { return th; }

// --- WeakMap & WeakSet Builtins ---
static JSVal natWeakMapCtor(JSRuntime* rt, JSVal, const JSVal* a, u32 n) {
  rt->maybeGC();
  JSObject* o = rt->newObject(0, rt->weakMapProto);
  o->flags |= OBJ_NATIVE;
  auto& wm = rt->weakMaps[o];
  JSVal ov = fromPtr(TAG_OBJ, o);
  GcFrame gf{rt->gcTop, &ov, 1};
  rt->gcTop = &gf;
  if (n > 0 && !isNullish(a[0])) {
    for (JSVal item : rt->iterableToVec(a[0])) {
      if (isTag(item, TAG_ARR)) {
        JSArray* p = asPtr<JSArray>(item);
        JSVal k = p->len > 0 ? p->data[0] : JS_UNDEF;
        JSVal v = p->len > 1 ? p->data[1] : JS_UNDEF;
        if (!isObjectLike(k))
          rt->throwTypeError("Invalid value used as weak map key");
        wm.entries[k] = v;
      }
    }
  }
  rt->gcTop = gf.prev;
  return ov;
}
static JSVal natWeakMapSet(JSRuntime* rt, JSVal th, const JSVal* a, u32 n) {
  if (!isTag(th, TAG_OBJ) || !rt->weakMaps.count(asPtr<JSObject>(th)))
    return th;
  JSVal k = n > 0 ? a[0] : JS_UNDEF, v = n > 1 ? a[1] : JS_UNDEF;
  if (!isObjectLike(k))
    rt->throwTypeError("Invalid value used as weak map key");
  rt->weakMaps[asPtr<JSObject>(th)].entries[k] = v;
  return th;
}
static JSVal natWeakMapGet(JSRuntime* rt, JSVal th, const JSVal* a, u32 n) {
  if (!isTag(th, TAG_OBJ) || n == 0 || !isObjectLike(a[0]))
    return JS_UNDEF;
  auto it = rt->weakMaps.find(asPtr<JSObject>(th));
  if (it == rt->weakMaps.end())
    return JS_UNDEF;
  auto fit = it->second.entries.find(a[0]);
  return fit != it->second.entries.end() ? fit->second : JS_UNDEF;
}
static JSVal natWeakMapHas(JSRuntime* rt, JSVal th, const JSVal* a, u32 n) {
  if (!isTag(th, TAG_OBJ) || n == 0 || !isObjectLike(a[0]))
    return JS_FALSE;
  auto it = rt->weakMaps.find(asPtr<JSObject>(th));
  return (it != rt->weakMaps.end() && it->second.entries.count(a[0])) ? JS_TRUE : JS_FALSE;
}
static JSVal natWeakMapDelete(JSRuntime* rt, JSVal th, const JSVal* a, u32 n) {
  if (!isTag(th, TAG_OBJ) || n == 0 || !isObjectLike(a[0]))
    return JS_FALSE;
  auto it = rt->weakMaps.find(asPtr<JSObject>(th));
  if (it == rt->weakMaps.end())
    return JS_FALSE;
  return it->second.entries.erase(a[0]) ? JS_TRUE : JS_FALSE;
}
static JSVal natWeakSetCtor(JSRuntime* rt, JSVal, const JSVal* a, u32 n) {
  rt->maybeGC();
  JSObject* o = rt->newObject(0, rt->weakSetProto);
  o->flags |= OBJ_NATIVE;
  auto& ws = rt->weakSets[o];
  JSVal ov = fromPtr(TAG_OBJ, o);
  GcFrame gf{rt->gcTop, &ov, 1};
  rt->gcTop = &gf;
  if (n > 0 && !isNullish(a[0])) {
    for (JSVal k : rt->iterableToVec(a[0])) {
      if (!isObjectLike(k))
        rt->throwTypeError("Invalid value used in weak set");
      ws.entries.insert(k);
    }
  }
  rt->gcTop = gf.prev;
  return ov;
}
static JSVal natWeakSetAdd(JSRuntime* rt, JSVal th, const JSVal* a, u32 n) {
  if (!isTag(th, TAG_OBJ) || !rt->weakSets.count(asPtr<JSObject>(th)))
    return th;
  JSVal k = n > 0 ? a[0] : JS_UNDEF;
  if (!isObjectLike(k))
    rt->throwTypeError("Invalid value used in weak set");
  rt->weakSets[asPtr<JSObject>(th)].entries.insert(k);
  return th;
}
static JSVal natWeakSetHas(JSRuntime* rt, JSVal th, const JSVal* a, u32 n) {
  if (!isTag(th, TAG_OBJ) || n == 0 || !isObjectLike(a[0]))
    return JS_FALSE;
  auto it = rt->weakSets.find(asPtr<JSObject>(th));
  return (it != rt->weakSets.end() && it->second.entries.count(a[0])) ? JS_TRUE : JS_FALSE;
}
static JSVal natWeakSetDelete(JSRuntime* rt, JSVal th, const JSVal* a, u32 n) {
  if (!isTag(th, TAG_OBJ) || n == 0 || !isObjectLike(a[0]))
    return JS_FALSE;
  auto it = rt->weakSets.find(asPtr<JSObject>(th));
  if (it == rt->weakSets.end())
    return JS_FALSE;
  return it->second.entries.erase(a[0]) ? JS_TRUE : JS_FALSE;
}

// --- ArrayBuffer & DataView Builtins ---
static JSVal natAbCtor(JSRuntime* rt, JSVal, const JSVal* a, u32 n) {
  rt->maybeGC();
  int64_t len = n > 0 ? (int64_t)toNumber(a[0]) : 0;
  if (len < 0)
    rt->throwRangeError("Invalid ArrayBuffer length");
  return fromPtr(TAG_OBJ, rt->newArrayBuffer((u32)len));
}
static JSVal natAbIsView(JSRuntime* rt, JSVal, const JSVal* a, u32 n) {
  if (n == 0)
    return JS_FALSE;
  if (isTag(a[0], TAG_TYPED))
    return JS_TRUE;
  if (isTag(a[0], TAG_OBJ) && rt->dataViews.count(asPtr<JSObject>(a[0])))
    return JS_TRUE;
  return JS_FALSE;
}
static JSVal natAbByteLength(JSRuntime* rt, JSVal th, const JSVal*, u32) {
  auto it = isTag(th, TAG_OBJ) ? rt->arrayBuffers.find(asPtr<JSObject>(th)) : rt->arrayBuffers.end();
  return fromNum(it != rt->arrayBuffers.end() ? (double)it->second.byteLen : 0.0);
}
static JSVal natAbSlice(JSRuntime* rt, JSVal th, const JSVal* a, u32 n) {
  if (!isTag(th, TAG_OBJ) || !rt->arrayBuffers.count(asPtr<JSObject>(th)))
    rt->throwTypeError("Not an ArrayBuffer");
  const JSArrayBuffer& ab = rt->arrayBuffers[asPtr<JSObject>(th)];
  int64_t len = ab.byteLen;
  int64_t s = (n > 0 && a[0] != JS_UNDEF) ? clampIdx((int64_t)toNumber(a[0]), len) : 0;
  int64_t e = (n > 1 && a[1] != JS_UNDEF) ? clampIdx((int64_t)toNumber(a[1]), len) : len;
  u32 cnt = e > s ? (u32)(e - s) : 0;
  JSObject* out = rt->newArrayBuffer(cnt);
  if (cnt)
    memcpy(rt->arrayBuffers[out].data, ab.data + s, cnt);
  return fromPtr(TAG_OBJ, out);
}
static JSVal natDvCtor(JSRuntime* rt, JSVal, const JSVal* a, u32 n) {
  if (n == 0 || !isTag(a[0], TAG_OBJ) || !rt->arrayBuffers.count(asPtr<JSObject>(a[0])))
    rt->throwTypeError("First argument to DataView constructor must be an ArrayBuffer");
  JSObject* bufObj = asPtr<JSObject>(a[0]);
  const JSArrayBuffer& ab = rt->arrayBuffers[bufObj];
  int64_t boff = (n > 1 && a[1] != JS_UNDEF) ? (int64_t)toNumber(a[1]) : 0;
  if (boff < 0 || (uint64_t)boff > ab.byteLen)
    rt->throwRangeError("Start offset is outside the bounds of the buffer");
  int64_t blen = (n > 2 && a[2] != JS_UNDEF) ? (int64_t)toNumber(a[2]) : ((int64_t)ab.byteLen - boff);
  if (blen < 0 || (uint64_t)(boff + blen) > ab.byteLen)
    rt->throwRangeError("Invalid DataView length");
  JSObject* dv = rt->newObject(0, rt->dvProto);
  dv->flags |= OBJ_NATIVE;
  rt->dataViews[dv] = JSDataView{bufObj, (u32)boff, (u32)blen};
  return fromPtr(TAG_OBJ, dv);
}
static JSVal natDvBuffer(JSRuntime* rt, JSVal th, const JSVal*, u32) {
  auto it = isTag(th, TAG_OBJ) ? rt->dataViews.find(asPtr<JSObject>(th)) : rt->dataViews.end();
  return it != rt->dataViews.end() ? fromPtr(TAG_OBJ, it->second.bufferObj) : JS_UNDEF;
}
static JSVal natDvByteOffset(JSRuntime* rt, JSVal th, const JSVal*, u32) {
  auto it = isTag(th, TAG_OBJ) ? rt->dataViews.find(asPtr<JSObject>(th)) : rt->dataViews.end();
  return fromNum(it != rt->dataViews.end() ? (double)it->second.byteOffset : 0.0);
}
static JSVal natDvByteLength(JSRuntime* rt, JSVal th, const JSVal*, u32) {
  auto it = isTag(th, TAG_OBJ) ? rt->dataViews.find(asPtr<JSObject>(th)) : rt->dataViews.end();
  return fromNum(it != rt->dataViews.end() ? (double)it->second.byteLen : 0.0);
}
static inline bool hostIsLittleEndian() {
  uint16_t x = 1;
  return *(uint8_t*)&x == 1;
}
template <class T>
static JSVal dvGetImpl(JSRuntime* rt, JSVal th, const JSVal* a, u32 n) {
  auto it = isTag(th, TAG_OBJ) ? rt->dataViews.find(asPtr<JSObject>(th)) : rt->dataViews.end();
  if (it == rt->dataViews.end())
    rt->throwTypeError("Not a DataView");
  int64_t off = n > 0 ? (int64_t)toNumber(a[0]) : 0;
  bool le = (n > 1) && isTruthy(a[1]);
  if (off < 0 || (uint64_t)off + sizeof(T) > it->second.byteLen)
    rt->throwRangeError("Offset is outside the bounds of the DataView");
  uint8_t buf[8];
  memcpy(buf, rt->arrayBuffers[it->second.bufferObj].data + it->second.byteOffset + off, sizeof(T));
  if (sizeof(T) > 1 && le != hostIsLittleEndian())
    std::reverse(buf, buf + sizeof(T));
  T v{};
  memcpy(&v, buf, sizeof(T));
  return fromNum((double)v);
}
template <class T>
static JSVal dvSetImpl(JSRuntime* rt, JSVal th, const JSVal* a, u32 n) {
  auto it = isTag(th, TAG_OBJ) ? rt->dataViews.find(asPtr<JSObject>(th)) : rt->dataViews.end();
  if (it == rt->dataViews.end())
    rt->throwTypeError("Not a DataView");
  int64_t off = n > 0 ? (int64_t)toNumber(a[0]) : 0;
  double num = n > 1 ? toNumber(a[1]) : std::nan("");
  bool le = (n > 2) && isTruthy(a[2]);
  if (off < 0 || (uint64_t)off + sizeof(T) > it->second.byteLen)
    rt->throwRangeError("Offset is outside the bounds of the DataView");
  T v{};
  if constexpr (std::is_floating_point_v<T>)
    v = (T)num;
  else
    v = (T)toInt32(fromNum(num));
  uint8_t buf[8];
  memcpy(buf, &v, sizeof(T));
  if (sizeof(T) > 1 && le != hostIsLittleEndian())
    std::reverse(buf, buf + sizeof(T));
  memcpy(rt->arrayBuffers[it->second.bufferObj].data + it->second.byteOffset + off, buf, sizeof(T));
  return JS_UNDEF;
}

// --- Proxy & Reflect Builtins ---
static JSVal natProxyCtor(JSRuntime* rt, JSVal, const JSVal* a, u32 n) {
  if (n < 2 || !isObjectLike(a[0]) || !isObjectLike(a[1]))
    rt->throwTypeError("Cannot create proxy with a non-object as target or handler");
  JSObject* p = rt->newObject(rt->proxyShapeId, nullptr);
  p->flags |= OBJ_NATIVE | OBJ_PROXY;
  rt->proxies[p] = JSProxy{a[0], a[1]};
  return fromPtr(TAG_OBJ, p);
}
static JSVal natReflectGet(JSRuntime* rt, JSVal, const JSVal* a, u32 n) {
  if (n < 2 || !isObjectLike(a[0]))
    rt->throwTypeError("Reflect.get called on non-object");
  JSVal rec = n > 2 ? a[2] : a[0];
  if (isTag(a[0], TAG_OBJ)) {
    JSObject* o = asPtr<JSObject>(a[0]);
    if (o->flags & OBJ_PROXY)
      return rt->proxyGet(o, isSym(a[1]) ? a[1] : fromPtr(TAG_STR, rt->newString(rt->toString(a[1]))), rec);
    return rt->getObjProp(o, rt->propKeyId(a[1]), nullptr, rec);
  }
  return rt->getElem(a[0], a[1]);
}
static JSVal natReflectSet(JSRuntime* rt, JSVal, const JSVal* a, u32 n) {
  if (n < 2 || !isObjectLike(a[0]))
    rt->throwTypeError("Reflect.set called on non-object");
  JSVal val = n > 2 ? a[2] : JS_UNDEF, rec = n > 3 ? a[3] : a[0];
  if (isTag(a[0], TAG_OBJ)) {
    JSObject* o = asPtr<JSObject>(a[0]);
    if (o->flags & OBJ_PROXY)
      return rt->proxySet(o, isSym(a[1]) ? a[1] : fromPtr(TAG_STR, rt->newString(rt->toString(a[1]))), val, rec) ? JS_TRUE : JS_FALSE;
    return rt->setObjPropBool(o, rt->propKeyId(a[1]), val, nullptr, rec) ? JS_TRUE : JS_FALSE;
  }
  rt->setElem(a[0], a[1], val);
  return JS_TRUE;
}
static JSVal natReflectHas(JSRuntime* rt, JSVal, const JSVal* a, u32 n) {
  if (n < 2 || !isObjectLike(a[0]))
    rt->throwTypeError("Reflect.has called on non-object");
  return rt->evalBin(B_IN, a[1], a[0]);
}
static JSVal natReflectDel(JSRuntime* rt, JSVal, const JSVal* a, u32 n) {
  if (n < 2 || !isObjectLike(a[0]))
    rt->throwTypeError("Reflect.deleteProperty called on non-object");
  return rt->delElem(a[0], a[1]);
}
static JSVal natReflectApply(JSRuntime* rt, JSVal, const JSVal* a, u32 n) {
  if (n < 3)
    rt->throwTypeError("Reflect.apply requires 3 arguments");
  JSVal target = a[0], thisArg = a[1];
  std::vector<JSVal> args;
  if (isTag(a[2], TAG_ARR)) {
    JSArray* arr = asPtr<JSArray>(a[2]);
    args.assign(arr->data, arr->data + arr->len);
  } else {
    u32 len = (u32)std::max<int64_t>(0, (int64_t)toNumber(rt->getProp(a[2], rt->propLength)));
    for (u32 i = 0; i < len; i++)
      args.push_back(rt->getElem(a[2], fromNum((double)i)));
  }
  return rt->call(target, thisArg, args.empty() ? nullptr : args.data(), (u32)args.size());
}
static JSVal natReflectConstruct(JSRuntime* rt, JSVal, const JSVal* a, u32 n) {
  if (n < 2)
    rt->throwTypeError("Reflect.construct requires at least 2 arguments");
  std::vector<JSVal> args;
  if (isTag(a[1], TAG_ARR)) {
    JSArray* arr = asPtr<JSArray>(a[1]);
    args.assign(arr->data, arr->data + arr->len);
  }
  return rt->construct(a[0], args.empty() ? nullptr : args.data(), (u32)args.size());
}
static JSVal natReflectOwnKeys(JSRuntime* rt, JSVal, const JSVal* a, u32 n) {
  if (n == 0 || !isObjectLike(a[0]))
    rt->throwTypeError("Reflect.ownKeys called on non-object");
  JSArray* out = rt->newArray(0);
  JSVal ov = fromPtr(TAG_ARR, out);
  GcFrame gf{rt->gcTop, &ov, 1};
  rt->gcTop = &gf;
  if (isTag(a[0], TAG_OBJ)) {
    JSObject* o = asPtr<JSObject>(a[0]);
    if (o->flags & OBJ_PROXY) {
      JSVal trap = rt->getProp(rt->proxies[o].handler, rt->propOwnKeys);
      if (isTag(trap, TAG_FUNC)) {
        JSVal t = rt->proxies[o].target;
        JSVal r = rt->call(trap, rt->proxies[o].handler, &t, 1);
        rt->gcTop = gf.prev;
        return r;
      }
      JSVal t = rt->proxies[o].target;
      rt->gcTop = gf.prev;
      return natReflectOwnKeys(rt, JS_UNDEF, &t, 1);
    }
    // String keys first, then symbol keys (ES spec OwnPropertyKeys order!)
    for (u32 pid : rt->shapes[o->shapeId].propOrder)
      if (!rt->propIsSym[pid]) {
        rt->arrEnsure(out, out->len + 1);
        out->data[out->len++] = fromPtr(TAG_STR, rt->propStrs[pid]);
      }
    if (o->flags & OBJ_HAS_ACC) {
      auto ait = rt->accessors.find(o);
      if (ait != rt->accessors.end())
        for (const auto& kv : ait->second)
          if (!rt->propIsSym[kv.first]) {
            rt->arrEnsure(out, out->len + 1);
            out->data[out->len++] = fromPtr(TAG_STR, rt->propStrs[kv.first]);
          }
    }
    for (u32 pid : rt->shapes[o->shapeId].propOrder)
      if (rt->propIsSym[pid]) {
        rt->arrEnsure(out, out->len + 1);
        out->data[out->len++] = fromSym(rt->propSymId[pid]);
      }
    if (o->flags & OBJ_HAS_ACC) {
      auto ait = rt->accessors.find(o);
      if (ait != rt->accessors.end())
        for (const auto& kv : ait->second)
          if (rt->propIsSym[kv.first]) {
            rt->arrEnsure(out, out->len + 1);
            out->data[out->len++] = fromSym(rt->propSymId[kv.first]);
          }
    }
  } else if (isTag(a[0], TAG_ARR)) {
    JSArray* arr = asPtr<JSArray>(a[0]);
    rt->arrEnsure(out, arr->len + 1);
    for (u32 i = 0; i < arr->len; i++)
      out->data[out->len++] = fromPtr(TAG_STR, rt->newString(std::to_string(i)));
    out->data[out->len++] = fromPtr(TAG_STR, rt->propStrs[rt->propLength]);
  }
  rt->gcTop = gf.prev;
  return ov;
}

// --- Builtin Iterators & Generator Prototype ---

JSVal JSRuntime::makeIterResult(JSVal val, bool done) {
  JSVal r = val;
  GcFrame gf{gcTop, &r, 1};
  gcTop = &gf;
  JSObject* o = newObject(0, objProto);
  JSVal ov = fromPtr(TAG_OBJ, o);
  JSVal roots[2] = {r, ov};
  GcFrame gf2{gcTop, roots, 2};
  gcTop = &gf2;
  setObjProp(o, propValue, r);
  setObjProp(o, propDone, done ? JS_TRUE : JS_FALSE);
  gcTop = gf.prev;
  return ov;
}

static JSVal natSeqIterNext(JSRuntime* rt, JSVal, const JSVal*, u32) {
  JSClosure* cl = rt->curNativeCl;
  JSVal src = cl->upvals[0]->val;
  u32 idx = (u32)asNum(cl->upvals[1]->val);
  u32 len = isTag(src, TAG_ARR)     ? asPtr<JSArray>(src)->len
            : isTag(src, TAG_TYPED) ? asPtr<JSTypedArray>(src)->len
            : isTag(src, TAG_STR)   ? asPtr<JSString>(src)->len
                                    : 0u;
  if (idx >= len)
    return rt->makeIterResult(JS_UNDEF, true);
  cl->upvals[1]->val = fromNum((double)(idx + 1));
  return rt->makeIterResult(rt->getElem(src, fromNum((double)idx)), false);
}
static JSVal natSelfIter(JSRuntime*, JSVal th, const JSVal*, u32) { return th; }

JSVal JSRuntime::makeArrayIter(JSVal src) {
  JSVal roots[1] = {src};
  GcFrame gf{gcTop, roots, 1};
  gcTop = &gf;
  JSObject* it = newObject(0, objProto);
  JSVal iv = fromPtr(TAG_OBJ, it);
  JSVal r2[2] = {src, iv};
  GcFrame gf2{gcTop, r2, 2};
  gcTop = &gf2;
  JSClosure* nxt = newClosure(nullptr, natSeqIterNext, 2);
  nxt->upvals[0] = newUpval(src);
  nxt->upvals[1] = newUpval(fromNum(0.0));
  setObjProp(it, propNext, fromPtr(TAG_FUNC, nxt));
  setObjProp(it, propSymIterator, fromPtr(TAG_FUNC, newClosure(nullptr, natSelfIter)));
  gcTop = gf.prev;
  return iv;
}

JSVal JSRuntime::getIterator(JSVal iterable) {
  if (isTag(iterable, TAG_OBJ)) {
    JSObject* o = asPtr<JSObject>(iterable);
    if (gens.count(o))
      return iterable;
    JSVal fn = getObjProp(o, propSymIterator);
    if (isTag(fn, TAG_FUNC))
      return call(fn, iterable, nullptr, 0);
  }
  if (isTag(iterable, TAG_ARR) || isTag(iterable, TAG_TYPED) || isTag(iterable, TAG_STR))
    return makeArrayIter(iterable);
  throwTypeError("Value is not iterable");
}

std::vector<JSVal> JSRuntime::iterableToVec(JSVal iterable) {
  std::vector<JSVal> out;
  if (isTag(iterable, TAG_ARR)) {
    JSArray* a = asPtr<JSArray>(iterable);
    out.assign(a->data, a->data + a->len);
    return out;
  }
  if (isTag(iterable, TAG_TYPED)) {
    JSTypedArray* t = asPtr<JSTypedArray>(iterable);
    for (u32 i = 0; i < t->len; i++)
      out.push_back(getElem(iterable, fromNum((double)i)));
    return out;
  }
  if (isTag(iterable, TAG_STR)) {
    JSString* s = asPtr<JSString>(iterable);
    for (u32 i = 0; i < s->len; i++)
      out.push_back(fromPtr(TAG_STR, newStringRaw(s->data + i, 1)));
    return out;
  }
  if (isTag(iterable, TAG_OBJ)) {
    JSObject* o = asPtr<JSObject>(iterable);
    if (maps.count(o)) {
      JSVal ents = natMapEntries(this, iterable, nullptr, 0);
      JSArray* a = asPtr<JSArray>(ents);
      out.assign(a->data, a->data + a->len);
      return out;
    }
    if (sets.count(o)) {
      JSVal vals = natSetValues(this, iterable, nullptr, 0);
      JSArray* a = asPtr<JSArray>(vals);
      out.assign(a->data, a->data + a->len);
      return out;
    }
    JSVal iter = getIterator(iterable);
    JSVal roots[1] = {iter};
    GcFrame gf{gcTop, roots, 1};
    gcTop = &gf;
    JSVal nextFn = getProp(iter, propNext);
    for (;;) {
      JSVal step = call(nextFn, iter, nullptr, 0);
      if (isTruthy(getProp(step, propDone)))
        break;
      out.push_back(getProp(step, propValue));
    }
    gcTop = gf.prev;
    return out;
  }
  return out;
}

static JSVal natArrIter(JSRuntime* rt, JSVal th, const JSVal*, u32) { return rt->makeArrayIter(th); }
static JSVal natMapIter(JSRuntime* rt, JSVal th, const JSVal*, u32) { return rt->makeArrayIter(natMapEntries(rt, th, nullptr, 0)); }
static JSVal natSetIter(JSRuntime* rt, JSVal th, const JSVal*, u32) { return rt->makeArrayIter(natSetValues(rt, th, nullptr, 0)); }

static JSVal natGenNext(JSRuntime* rt, JSVal th, const JSVal* a, u32 n) {
  if (!isTag(th, TAG_OBJ) || !rt->gens.count(asPtr<JSObject>(th)))
    rt->throwTypeError("Not a generator");
  return rt->stepGen(asPtr<JSObject>(th), RESUME_NEXT, n > 0 ? a[0] : JS_UNDEF);
}
static JSVal natGenReturn(JSRuntime* rt, JSVal th, const JSVal* a, u32 n) {
  if (!isTag(th, TAG_OBJ) || !rt->gens.count(asPtr<JSObject>(th)))
    rt->throwTypeError("Not a generator");
  return rt->stepGen(asPtr<JSObject>(th), RESUME_RETURN, n > 0 ? a[0] : JS_UNDEF);
}
static JSVal natGenThrow(JSRuntime* rt, JSVal th, const JSVal* a, u32 n) {
  if (!isTag(th, TAG_OBJ) || !rt->gens.count(asPtr<JSObject>(th)))
    rt->throwTypeError("Not a generator");
  return rt->stepGen(asPtr<JSObject>(th), RESUME_THROW, n > 0 ? a[0] : JS_UNDEF);
}

// --- Promise, Microtask Queue & Timers ---

static JSVal natPromiseResolveFn(JSRuntime* rt, JSVal, const JSVal* a, u32 n) {
  JSClosure* cl = rt->curNativeCl;
  if (cl->upvals[1]->val == JS_TRUE)
    return JS_UNDEF;
  cl->upvals[1]->val = JS_TRUE;
  rt->resolvePromise(asPtr<JSObject>(cl->upvals[0]->val), n > 0 ? a[0] : JS_UNDEF);
  return JS_UNDEF;
}
static JSVal natPromiseRejectFn(JSRuntime* rt, JSVal, const JSVal* a, u32 n) {
  JSClosure* cl = rt->curNativeCl;
  if (cl->upvals[1]->val == JS_TRUE)
    return JS_UNDEF;
  cl->upvals[1]->val = JS_TRUE;
  rt->rejectPromise(asPtr<JSObject>(cl->upvals[0]->val), n > 0 ? a[0] : JS_UNDEF);
  return JS_UNDEF;
}

static std::pair<JSVal, JSVal> makeResolveRejectPair(JSRuntime* rt, JSObject* pObj) {
  Upval* settled = rt->newUpval(JS_FALSE);
  Upval* pUv = rt->newUpval(fromPtr(TAG_OBJ, pObj));
  JSClosure* resCl = rt->newClosure(nullptr, natPromiseResolveFn, 2);
  resCl->upvals[0] = pUv;
  resCl->upvals[1] = settled;
  JSClosure* rejCl = rt->newClosure(nullptr, natPromiseRejectFn, 2);
  rejCl->upvals[0] = pUv;
  rejCl->upvals[1] = settled;
  return {fromPtr(TAG_FUNC, resCl), fromPtr(TAG_FUNC, rejCl)};
}

JSObject* JSRuntime::newPromise() {
  maybeGC();
  JSObject* o = newObject(0, promiseProto);
  o->flags |= OBJ_NATIVE;
  promises[o] = JSPromise{};
  return o;
}

void JSRuntime::enqueueMicrotask(const Microtask& mt) {
  microtasks.push_back(mt);
}

void JSRuntime::resolvePromise(JSObject* pObj, JSVal val) {
  auto it = promises.find(pObj);
  if (it == promises.end() || it->second.state != JSPromise::P_PENDING)
    return;
  if (val == fromPtr(TAG_OBJ, pObj)) {
    rejectPromise(pObj, newErrorObj("TypeError", "Chaining cycle detected for promise"));
    return;
  }
  if (isTag(val, TAG_OBJ) && promises.count(asPtr<JSObject>(val))) {
    auto [resFn, rejFn] = makeResolveRejectPair(this, pObj);
    promiseThen(asPtr<JSObject>(val), resFn, rejFn);
    return;
  }
  if (isTag(val, TAG_OBJ) || isTag(val, TAG_FUNC)) {
    JSVal thenFn = getProp(val, propThen);
    if (isTag(thenFn, TAG_FUNC)) {
      auto [resFn, rejFn] = makeResolveRejectPair(this, pObj);
      Microtask mt;
      mt.kind = 2;
      mt.fn = thenFn;
      mt.arg = val;
      mt.onFulfilled = resFn;
      mt.onRejected = rejFn;
      enqueueMicrotask(mt);
      return;
    }
  }
  it = promises.find(pObj);
  if (it == promises.end() || it->second.state != JSPromise::P_PENDING)
    return;
  it->second.state = JSPromise::P_FULFILLED;
  it->second.result = val;
  auto reacts = std::move(it->second.reactions);
  it->second.reactions.clear();
  for (const auto& rc : reacts) {
    Microtask mt;
    mt.kind = 1;
    mt.state = JSPromise::P_FULFILLED;
    mt.arg = val;
    mt.child = rc.child;
    mt.onFulfilled = rc.onFulfilled;
    mt.onRejected = rc.onRejected;
    enqueueMicrotask(mt);
  }
}

void JSRuntime::rejectPromise(JSObject* pObj, JSVal reason) {
  auto it = promises.find(pObj);
  if (it == promises.end() || it->second.state != JSPromise::P_PENDING)
    return;
  it->second.state = JSPromise::P_REJECTED;
  it->second.result = reason;
  auto reacts = std::move(it->second.reactions);
  it->second.reactions.clear();
  for (const auto& rc : reacts) {
    Microtask mt;
    mt.kind = 1;
    mt.state = JSPromise::P_REJECTED;
    mt.arg = reason;
    mt.child = rc.child;
    mt.onFulfilled = rc.onFulfilled;
    mt.onRejected = rc.onRejected;
    enqueueMicrotask(mt);
  }
}

JSVal JSRuntime::promiseThen(JSObject* pObj, JSVal onFulfilled, JSVal onRejected) {
  JSVal roots[3] = {fromPtr(TAG_OBJ, pObj), onFulfilled, onRejected};
  GcFrame gf{gcTop, roots, 3};
  gcTop = &gf;
  JSObject* child = newPromise();
  JSVal fFn = isTag(onFulfilled, TAG_FUNC) ? onFulfilled : JS_UNDEF;
  JSVal rFn = isTag(onRejected, TAG_FUNC) ? onRejected : JS_UNDEF;
  auto it = promises.find(pObj);
  if (it != promises.end()) {
    if (it->second.state == JSPromise::P_PENDING) {
      it->second.reactions.push_back(JSPromise::Reaction{child, fFn, rFn});
    } else {
      Microtask mt;
      mt.kind = 1;
      mt.state = it->second.state;
      mt.arg = it->second.result;
      mt.child = child;
      mt.onFulfilled = fFn;
      mt.onRejected = rFn;
      enqueueMicrotask(mt);
    }
  }
  gcTop = gf.prev;
  return fromPtr(TAG_OBJ, child);
}

void JSRuntime::drainMicrotasks() {
  while (!microtasks.empty()) {
    Microtask mt = microtasks.front();
    microtasks.pop_front();
    JSVal roots[5] = {mt.fn, mt.arg, mt.onFulfilled, mt.onRejected, mt.child ? fromPtr(TAG_OBJ, mt.child) : JS_UNDEF};
    GcFrame gf{gcTop, roots, 5};
    gcTop = &gf;
    if (mt.kind == 0) {
      call(mt.fn, JS_UNDEF, nullptr, 0);
    } else if (mt.kind == 1) {
      JSVal handler = (mt.state == JSPromise::P_FULFILLED) ? mt.onFulfilled : mt.onRejected;
      if (handler == JS_UNDEF) {
        if (mt.state == JSPromise::P_FULFILLED)
          resolvePromise(mt.child, mt.arg);
        else
          rejectPromise(mt.child, mt.arg);
      } else {
        ErrFrame ef;
        ef.prev = errTop;
        ef.savedGcTop = gcTop;
        ef.savedVTop = vtop;
        errTop = &ef;
        if (setjmp(ef.env) == 0) {
          JSVal r = call(handler, JS_UNDEF, &mt.arg, 1);
          errTop = ef.prev;
          resolvePromise(mt.child, r);
        } else {
          errTop = ef.prev;
          rejectPromise(mt.child, thrownVal);
        }
      }
    } else if (mt.kind == 2) {
      ErrFrame ef;
      ef.prev = errTop;
      ef.savedGcTop = gcTop;
      ef.savedVTop = vtop;
      errTop = &ef;
      if (setjmp(ef.env) == 0) {
        JSVal a[2] = {mt.onFulfilled, mt.onRejected};
        call(mt.fn, mt.arg, a, 2);
        errTop = ef.prev;
      } else {
        errTop = ef.prev;
        JSVal err = thrownVal;
        call(mt.onRejected, JS_UNDEF, &err, 1);
      }
    }
    gcTop = gf.prev;
  }
}

void JSRuntime::runEventLoop() {
  drainMicrotasks();
  while (!timers.empty()) {
    // Drop cancelled timers and find next earliest timer
    size_t best = SIZE_MAX;
    for (size_t i = 0; i < timers.size(); i++) {
      if (timers[i].cancelled)
        continue;
      if (best == SIZE_MAX || timers[i].fireAtMs < timers[best].fireAtMs ||
          (timers[i].fireAtMs == timers[best].fireAtMs && timers[i].seq < timers[best].seq))
        best = i;
    }
    if (best == SIZE_MAX) {
      timers.clear();
      break;
    }
    JSTimer tm = std::move(timers[best]);
    timers.erase(timers.begin() + (ptrdiff_t)best);
    double waitMs = tm.fireAtMs - jsNowMs();
    if (waitMs > 0.0)
      std::this_thread::sleep_for(std::chrono::microseconds((int64_t)(waitMs * 1000.0)));
    std::vector<JSVal> roots;
    roots.push_back(tm.fn);
    roots.insert(roots.end(), tm.args.begin(), tm.args.end());
    GcFrame gf{gcTop, roots.data(), roots.size()};
    gcTop = &gf;
    call(tm.fn, JS_UNDEF, tm.args.empty() ? nullptr : tm.args.data(), (u32)tm.args.size());
    gcTop = gf.prev;
    drainMicrotasks();
  }
}

static JSVal natPromiseCtor(JSRuntime* rt, JSVal, const JSVal* a, u32 n) {
  if (n == 0 || !isTag(a[0], TAG_FUNC))
    rt->throwTypeError("Promise resolver is not a function");
  JSObject* p = rt->newPromise();
  JSVal pv = fromPtr(TAG_OBJ, p);
  JSVal roots[2] = {pv, a[0]};
  GcFrame gf{rt->gcTop, roots, 2};
  rt->gcTop = &gf;
  auto [resFn, rejFn] = makeResolveRejectPair(rt, p);
  ErrFrame ef;
  ef.prev = rt->errTop;
  ef.savedGcTop = rt->gcTop;
  ef.savedVTop = rt->vtop;
  rt->errTop = &ef;
  if (setjmp(ef.env) == 0) {
    JSVal ea[2] = {resFn, rejFn};
    rt->call(a[0], JS_UNDEF, ea, 2);
    rt->errTop = ef.prev;
  } else {
    rt->errTop = ef.prev;
    rt->rejectPromise(p, rt->thrownVal);
  }
  rt->gcTop = gf.prev;
  return pv;
}
static JSVal natPromiseThen(JSRuntime* rt, JSVal th, const JSVal* a, u32 n) {
  if (!isTag(th, TAG_OBJ) || !rt->promises.count(asPtr<JSObject>(th)))
    rt->throwTypeError("Promise.prototype.then called on non-Promise");
  return rt->promiseThen(asPtr<JSObject>(th), n > 0 ? a[0] : JS_UNDEF, n > 1 ? a[1] : JS_UNDEF);
}
static JSVal natPromiseCatch(JSRuntime* rt, JSVal th, const JSVal* a, u32 n) {
  if (!isTag(th, TAG_OBJ) || !rt->promises.count(asPtr<JSObject>(th)))
    rt->throwTypeError("Promise.prototype.catch called on non-Promise");
  return rt->promiseThen(asPtr<JSObject>(th), JS_UNDEF, n > 0 ? a[0] : JS_UNDEF);
}
static JSVal natPromiseResolve(JSRuntime* rt, JSVal, const JSVal* a, u32 n) {
  JSVal v = n > 0 ? a[0] : JS_UNDEF;
  if (isTag(v, TAG_OBJ) && rt->promises.count(asPtr<JSObject>(v)))
    return v;
  JSObject* p = rt->newPromise();
  rt->resolvePromise(p, v);
  return fromPtr(TAG_OBJ, p);
}
static JSVal natPromiseReject(JSRuntime* rt, JSVal, const JSVal* a, u32 n) {
  JSObject* p = rt->newPromise();
  rt->rejectPromise(p, n > 0 ? a[0] : JS_UNDEF);
  return fromPtr(TAG_OBJ, p);
}
static JSVal natFinReturnVal(JSRuntime* rt, JSVal, const JSVal*, u32) {
  return rt->curNativeCl->upvals[0]->val;
}
static JSVal natFinThrowErr(JSRuntime* rt, JSVal, const JSVal*, u32) {
  rt->throwVal(rt->curNativeCl->upvals[0]->val);
}
static JSVal natFinOnFulfilled(JSRuntime* rt, JSVal, const JSVal* a, u32 n) {
  JSVal onFin = rt->curNativeCl->upvals[0]->val;
  JSVal val = n > 0 ? a[0] : JS_UNDEF;
  JSVal finRes = rt->call(onFin, JS_UNDEF, nullptr, 0);
  JSVal pr = natPromiseResolve(rt, JS_UNDEF, &finRes, 1);
  JSClosure* retCl = rt->newClosure(nullptr, natFinReturnVal, 1);
  retCl->upvals[0] = rt->newUpval(val);
  return rt->promiseThen(asPtr<JSObject>(pr), fromPtr(TAG_FUNC, retCl), JS_UNDEF);
}
static JSVal natFinOnRejected(JSRuntime* rt, JSVal, const JSVal* a, u32 n) {
  JSVal onFin = rt->curNativeCl->upvals[0]->val;
  JSVal err = n > 0 ? a[0] : JS_UNDEF;
  JSVal finRes = rt->call(onFin, JS_UNDEF, nullptr, 0);
  JSVal pr = natPromiseResolve(rt, JS_UNDEF, &finRes, 1);
  JSClosure* thrCl = rt->newClosure(nullptr, natFinThrowErr, 1);
  thrCl->upvals[0] = rt->newUpval(err);
  return rt->promiseThen(asPtr<JSObject>(pr), fromPtr(TAG_FUNC, thrCl), JS_UNDEF);
}
static JSVal natPromiseFinally(JSRuntime* rt, JSVal th, const JSVal* a, u32 n) {
  if (!isTag(th, TAG_OBJ) || !rt->promises.count(asPtr<JSObject>(th)))
    rt->throwTypeError("Promise.prototype.finally called on non-Promise");
  JSVal fn = n > 0 ? a[0] : JS_UNDEF;
  if (!isTag(fn, TAG_FUNC))
    return rt->promiseThen(asPtr<JSObject>(th), fn, fn);
  JSClosure* onF = rt->newClosure(nullptr, natFinOnFulfilled, 1);
  onF->upvals[0] = rt->newUpval(fn);
  JSClosure* onR = rt->newClosure(nullptr, natFinOnRejected, 1);
  onR->upvals[0] = rt->newUpval(fn);
  return rt->promiseThen(asPtr<JSObject>(th), fromPtr(TAG_FUNC, onF), fromPtr(TAG_FUNC, onR));
}

static JSVal natPromiseAllStep(JSRuntime* rt, JSVal, const JSVal* a, u32 n) {
  JSClosure* cl = rt->curNativeCl;
  JSArray* res = asPtr<JSArray>(cl->upvals[0]->val);
  u32 idx = (u32)asNum(cl->upvals[1]->val);
  res->data[idx] = n > 0 ? a[0] : JS_UNDEF;
  double rem = asNum(cl->upvals[2]->val) - 1.0;
  cl->upvals[2]->val = fromNum(rem);
  if (rem == 0.0)
    rt->resolvePromise(asPtr<JSObject>(cl->upvals[3]->val), cl->upvals[0]->val);
  return JS_UNDEF;
}
static JSVal natPromiseAll(JSRuntime* rt, JSVal, const JSVal* a, u32 n) {
  JSObject* out = rt->newPromise();
  JSVal ov = fromPtr(TAG_OBJ, out);
  GcFrame gf{rt->gcTop, &ov, 1};
  rt->gcTop = &gf;
  auto items = n > 0 ? rt->iterableToVec(a[0]) : std::vector<JSVal>{};
  JSArray* res = rt->newArray((u32)items.size());
  if (items.empty()) {
    rt->resolvePromise(out, fromPtr(TAG_ARR, res));
    rt->gcTop = gf.prev;
    return ov;
  }
  Upval* resUv = rt->newUpval(fromPtr(TAG_ARR, res));
  Upval* remUv = rt->newUpval(fromNum((double)items.size()));
  Upval* outUv = rt->newUpval(ov);
  auto [_, rejFn] = makeResolveRejectPair(rt, out);
  (void)_;
  for (u32 i = 0; i < (u32)items.size(); i++) {
    JSVal p = natPromiseResolve(rt, JS_UNDEF, &items[i], 1);
    JSClosure* step = rt->newClosure(nullptr, natPromiseAllStep, 4);
    step->upvals[0] = resUv;
    step->upvals[1] = rt->newUpval(fromNum((double)i));
    step->upvals[2] = remUv;
    step->upvals[3] = outUv;
    rt->promiseThen(asPtr<JSObject>(p), fromPtr(TAG_FUNC, step), rejFn);
  }
  rt->gcTop = gf.prev;
  return ov;
}
static JSVal natPromiseRace(JSRuntime* rt, JSVal, const JSVal* a, u32 n) {
  JSObject* out = rt->newPromise();
  JSVal ov = fromPtr(TAG_OBJ, out);
  GcFrame gf{rt->gcTop, &ov, 1};
  rt->gcTop = &gf;
  auto items = n > 0 ? rt->iterableToVec(a[0]) : std::vector<JSVal>{};
  auto [resFn, rejFn] = makeResolveRejectPair(rt, out);
  for (JSVal it : items) {
    JSVal p = natPromiseResolve(rt, JS_UNDEF, &it, 1);
    rt->promiseThen(asPtr<JSObject>(p), resFn, rejFn);
  }
  rt->gcTop = gf.prev;
  return ov;
}
static JSVal natPromiseSettledStep(JSRuntime* rt, JSVal, const JSVal* a, u32 n) {
  JSClosure* cl = rt->curNativeCl;
  JSArray* res = asPtr<JSArray>(cl->upvals[0]->val);
  u32 idx = (u32)asNum(cl->upvals[1]->val);
  bool ok = cl->upvals[4]->val == JS_TRUE;
  JSObject* entry = rt->newObject(0, rt->objProto);
  rt->setObjProp(entry, rt->internProp("status"), fromPtr(TAG_STR, rt->newString(ok ? "fulfilled" : "rejected")));
  rt->setObjProp(entry, rt->internProp(ok ? "value" : "reason"), n > 0 ? a[0] : JS_UNDEF);
  res->data[idx] = fromPtr(TAG_OBJ, entry);
  double rem = asNum(cl->upvals[2]->val) - 1.0;
  cl->upvals[2]->val = fromNum(rem);
  if (rem == 0.0)
    rt->resolvePromise(asPtr<JSObject>(cl->upvals[3]->val), cl->upvals[0]->val);
  return JS_UNDEF;
}
static JSVal natPromiseAllSettled(JSRuntime* rt, JSVal, const JSVal* a, u32 n) {
  JSObject* out = rt->newPromise();
  JSVal ov = fromPtr(TAG_OBJ, out);
  GcFrame gf{rt->gcTop, &ov, 1};
  rt->gcTop = &gf;
  auto items = n > 0 ? rt->iterableToVec(a[0]) : std::vector<JSVal>{};
  JSArray* res = rt->newArray((u32)items.size());
  if (items.empty()) {
    rt->resolvePromise(out, fromPtr(TAG_ARR, res));
    rt->gcTop = gf.prev;
    return ov;
  }
  Upval* resUv = rt->newUpval(fromPtr(TAG_ARR, res));
  Upval* remUv = rt->newUpval(fromNum((double)items.size()));
  Upval* outUv = rt->newUpval(ov);
  for (u32 i = 0; i < (u32)items.size(); i++) {
    JSVal p = natPromiseResolve(rt, JS_UNDEF, &items[i], 1);
    JSClosure* onF = rt->newClosure(nullptr, natPromiseSettledStep, 5);
    onF->upvals[0] = resUv;
    onF->upvals[1] = rt->newUpval(fromNum((double)i));
    onF->upvals[2] = remUv;
    onF->upvals[3] = outUv;
    onF->upvals[4] = rt->newUpval(JS_TRUE);
    JSClosure* onR = rt->newClosure(nullptr, natPromiseSettledStep, 5);
    onR->upvals[0] = resUv;
    onR->upvals[1] = rt->newUpval(fromNum((double)i));
    onR->upvals[2] = remUv;
    onR->upvals[3] = outUv;
    onR->upvals[4] = rt->newUpval(JS_FALSE);
    rt->promiseThen(asPtr<JSObject>(p), fromPtr(TAG_FUNC, onF), fromPtr(TAG_FUNC, onR));
  }
  rt->gcTop = gf.prev;
  return ov;
}
static JSVal natPromiseAnyRejectStep(JSRuntime* rt, JSVal, const JSVal* a, u32 n) {
  JSClosure* cl = rt->curNativeCl;
  JSArray* errs = asPtr<JSArray>(cl->upvals[0]->val);
  u32 idx = (u32)asNum(cl->upvals[1]->val);
  errs->data[idx] = n > 0 ? a[0] : JS_UNDEF;
  double rem = asNum(cl->upvals[2]->val) - 1.0;
  cl->upvals[2]->val = fromNum(rem);
  if (rem == 0.0) {
    JSVal agg = rt->newErrorObj("AggregateError", "All promises were rejected");
    rt->setObjProp(asPtr<JSObject>(agg), rt->internProp("errors"), cl->upvals[0]->val);
    rt->rejectPromise(asPtr<JSObject>(cl->upvals[3]->val), agg);
  }
  return JS_UNDEF;
}
static JSVal natPromiseAny(JSRuntime* rt, JSVal, const JSVal* a, u32 n) {
  JSObject* out = rt->newPromise();
  JSVal ov = fromPtr(TAG_OBJ, out);
  GcFrame gf{rt->gcTop, &ov, 1};
  rt->gcTop = &gf;
  auto items = n > 0 ? rt->iterableToVec(a[0]) : std::vector<JSVal>{};
  if (items.empty()) {
    JSVal agg = rt->newErrorObj("AggregateError", "All promises were rejected");
    rt->setObjProp(asPtr<JSObject>(agg), rt->internProp("errors"), fromPtr(TAG_ARR, rt->newArray(0)));
    rt->rejectPromise(out, agg);
    rt->gcTop = gf.prev;
    return ov;
  }
  JSArray* errs = rt->newArray((u32)items.size());
  Upval* errsUv = rt->newUpval(fromPtr(TAG_ARR, errs));
  Upval* remUv = rt->newUpval(fromNum((double)items.size()));
  Upval* outUv = rt->newUpval(ov);
  auto [resFn, _] = makeResolveRejectPair(rt, out);
  (void)_;
  for (u32 i = 0; i < (u32)items.size(); i++) {
    JSVal p = natPromiseResolve(rt, JS_UNDEF, &items[i], 1);
    JSClosure* onR = rt->newClosure(nullptr, natPromiseAnyRejectStep, 4);
    onR->upvals[0] = errsUv;
    onR->upvals[1] = rt->newUpval(fromNum((double)i));
    onR->upvals[2] = remUv;
    onR->upvals[3] = outUv;
    rt->promiseThen(asPtr<JSObject>(p), resFn, fromPtr(TAG_FUNC, onR));
  }
  rt->gcTop = gf.prev;
  return ov;
}

static JSVal natQueueMicrotask(JSRuntime* rt, JSVal, const JSVal* a, u32 n) {
  if (n == 0 || !isTag(a[0], TAG_FUNC))
    rt->throwTypeError("queueMicrotask requires a function");
  Microtask mt;
  mt.kind = 0;
  mt.fn = a[0];
  rt->enqueueMicrotask(mt);
  return JS_UNDEF;
}
static JSVal natSetTimeout(JSRuntime* rt, JSVal, const JSVal* a, u32 n) {
  if (n == 0 || !isTag(a[0], TAG_FUNC))
    rt->throwTypeError("setTimeout requires a callback function");
  double d = n > 1 ? toNumber(a[1]) : 0.0;
  if (!std::isfinite(d) || d < 0.0)
    d = 0.0;
  JSTimer tm;
  tm.id = rt->nextTimerId++;
  tm.seq = rt->nextTimerSeq++;
  tm.fireAtMs = jsNowMs() + d;
  tm.fn = a[0];
  for (u32 i = 2; i < n; i++)
    tm.args.push_back(a[i]);
  rt->timers.push_back(std::move(tm));
  return fromNum((double)tm.id);
}
static JSVal natClearTimeout(JSRuntime* rt, JSVal, const JSVal* a, u32 n) {
  if (n == 0)
    return JS_UNDEF;
  u32 id = (u32)std::max<int64_t>(0, (int64_t)toNumber(a[0]));
  for (auto& tm : rt->timers)
    if (tm.id == id) {
      tm.cancelled = true;
      break;
    }
  return JS_UNDEF;
}

// --- eval, new Function & CommonJS require ---
static JSVal natEval(JSRuntime* rt, JSVal, const JSVal* a, u32 n) {
  rt->hasEval = true;
  if (n == 0)
    return JS_UNDEF;
  if (!isTag(a[0], TAG_STR))
    return a[0];
  return rt->evalSource(strView(asPtr<JSString>(a[0])), true);
}
static JSVal natFunctionCtor(JSRuntime* rt, JSVal, const JSVal* a, u32 n) {
  std::string params, body;
  if (n > 0) {
    body = rt->toString(a[n - 1]);
    for (u32 i = 0; i + 1 < n; i++) {
      if (i)
        params += ", ";
      params += rt->toString(a[i]);
    }
  }
  std::string src = "(function anonymous(" + params + ") {\n" + body + "\n})";
  return rt->evalSource(src, true);
}
static JSVal natRequire(JSRuntime* rt, JSVal, const JSVal* a, u32 n) {
  if (n == 0)
    rt->throwTypeError("require() expects a module path");
  return rt->requireModule(rt->toString(a[0]));
}

void JSRuntime::initBuiltins() {
  gcEnabled = false;
  objProto = newObject(0, nullptr);
  objProto->proto = nullptr;
  objProto->flags |= OBJ_PROTO;
  arrProto = newObject(0, objProto);
  arrProto->flags |= OBJ_PROTO;
  taProto = newObject(0, objProto);
  taProto->flags |= OBJ_PROTO;
  strProto = newObject(0, objProto);
  strProto->flags |= OBJ_PROTO;
  numProto = newObject(0, objProto);
  numProto->flags |= OBJ_PROTO;
  fnProto = newObject(0, objProto);
  fnProto->flags |= OBJ_PROTO;
  mapProto = newObject(0, objProto);
  mapProto->flags |= OBJ_PROTO;
  setProto = newObject(0, objProto);
  setProto->flags |= OBJ_PROTO;
  reProto = newObject(0, objProto);
  reProto->flags |= OBJ_PROTO;
  promiseProto = newObject(0, objProto);
  promiseProto->flags |= OBJ_PROTO;
  genProto = newObject(0, objProto);
  genProto->flags |= OBJ_PROTO;
  symProto = newObject(0, objProto);
  symProto->flags |= OBJ_PROTO;
  bigIntProto = newObject(0, objProto);
  bigIntProto->flags |= OBJ_PROTO;
  weakMapProto = newObject(0, objProto);
  weakMapProto->flags |= OBJ_PROTO;
  weakSetProto = newObject(0, objProto);
  weakSetProto->flags |= OBJ_PROTO;
  abProto = newObject(0, objProto);
  abProto->flags |= OBJ_PROTO;
  dvProto = newObject(0, objProto);
  dvProto->flags |= OBJ_PROTO;

  // Well-known symbols
  symIterator = newSymbol("Symbol.iterator", true);
  symToPrimitive = newSymbol("Symbol.toPrimitive", true);
  symToStringTag = newSymbol("Symbol.toStringTag", true);
  propSymIterator = symbols[symIterator].propId;
  propSymToPrimitive = symbols[symToPrimitive].propId;
  propSymToStringTag = symbols[symToStringTag].propId;

  auto mkFn = [&](JSNativeFn fn) { return fromPtr(TAG_FUNC, newClosure(nullptr, fn)); };
  auto addMethod = [&](JSObject* o, const char* name, JSNativeFn fn) {
    setObjProp(o, internProp(name), mkFn(fn));
  };
  auto mkCtor = [&](const char* name, JSNativeFn fn, JSObject* protoObj) {
    JSClosure* cl = newClosure(nullptr, fn);
    cl->props = newObject(0, fnProto);
    setObjProp(cl->props, propPrototype, fromPtr(TAG_OBJ, protoObj));
    globals[internGlobal(name)] = fromPtr(TAG_FUNC, cl);
    return cl;
  };

  addMethod(objProto, "hasOwnProperty", natObjHasOwn);
  addMethod(objProto, "toString", natObjToString);
  addMethod(fnProto, "call", natFnCall);
  addMethod(fnProto, "apply", natFnApply);
  addMethod(fnProto, "bind", natFnBind);

  addMethod(arrProto, "push", natArrPush);
  addMethod(arrProto, "pop", natArrPop);
  addMethod(arrProto, "shift", natArrShift);
  addMethod(arrProto, "unshift", natArrUnshift);
  addMethod(arrProto, "fill", natArrFill);
  addMethod(arrProto, "slice", natArrSlice);
  addMethod(arrProto, "join", natArrJoin);
  addMethod(arrProto, "sort", natArrSort);
  addMethod(arrProto, "map", natArrMap);
  addMethod(arrProto, "filter", natArrFilter);
  addMethod(arrProto, "reduce", natArrReduce);
  addMethod(arrProto, "forEach", natArrForEach);
  addMethod(arrProto, "indexOf", natArrIndexOf);
  addMethod(arrProto, "includes", natArrIncludes);
  addMethod(arrProto, "reverse", natArrReverse);
  addMethod(arrProto, "concat", natArrConcat);
  setObjProp(arrProto, propSymIterator, mkFn(natArrIter));

  addMethod(taProto, "fill", natTaFill);
  addMethod(taProto, "subarray", natTaSubarray);
  addMethod(taProto, "set", natTaSet);
  setObjProp(taProto, propSymIterator, mkFn(natArrIter));

  addMethod(strProto, "charCodeAt", natStrCharCodeAt);
  addMethod(strProto, "charAt", natStrCharAt);
  addMethod(strProto, "slice", natStrSlice);
  addMethod(strProto, "substring", natStrSubstring);
  addMethod(strProto, "indexOf", natStrIndexOf);
  addMethod(strProto, "split", natStrSplit);
  addMethod(strProto, "repeat", natStrRepeat);
  addMethod(strProto, "toUpperCase", natStrToUpper);
  addMethod(strProto, "toLowerCase", natStrToLower);
  addMethod(strProto, "trim", natStrTrim);
  addMethod(strProto, "startsWith", natStrStartsWith);
  addMethod(strProto, "endsWith", natStrEndsWith);
  addMethod(strProto, "includes", natStrIncludes);
  addMethod(strProto, "padStart", natStrPadStart);
  addMethod(strProto, "match", natStrMatch);
  addMethod(strProto, "replace", natStrReplace);
  setObjProp(strProto, propSymIterator, mkFn(natArrIter));

  addMethod(numProto, "toFixed", natNumToFixed);
  addMethod(numProto, "toString", natNumToString);

  addMethod(mapProto, "set", natMapSet);
  addMethod(mapProto, "get", natMapGet);
  addMethod(mapProto, "has", natMapHas);
  addMethod(mapProto, "delete", natMapDelete);
  addMethod(mapProto, "clear", natMapClear);
  addMethod(mapProto, "entries", natMapEntries);
  addMethod(mapProto, "keys", natMapKeys);
  addMethod(mapProto, "values", natMapValues);
  defineAccessor(mapProto, internProp("size"), mkFn(natMapSize), false);
  setObjProp(mapProto, propSymIterator, mkFn(natMapIter));

  addMethod(setProto, "add", natSetAdd);
  addMethod(setProto, "has", natSetHas);
  addMethod(setProto, "delete", natSetDelete);
  addMethod(setProto, "clear", natSetClear);
  addMethod(setProto, "values", natSetValues);
  addMethod(setProto, "keys", natSetValues);
  defineAccessor(setProto, internProp("size"), mkFn(natSetSize), false);
  setObjProp(setProto, propSymIterator, mkFn(natSetIter));

  addMethod(reProto, "test", natReTest);
  addMethod(reProto, "exec", natReExec);
  defineAccessor(reProto, internProp("source"), mkFn(natReGetSource), false);
  defineAccessor(reProto, internProp("flags"), mkFn(natReGetFlags), false);
  defineAccessor(reProto, internProp("lastIndex"), mkFn(natReGetLastIndex), false);
  defineAccessor(reProto, internProp("lastIndex"), mkFn(natReSetLastIndex), true);

  addMethod(promiseProto, "then", natPromiseThen);
  addMethod(promiseProto, "catch", natPromiseCatch);
  addMethod(promiseProto, "finally", natPromiseFinally);

  addMethod(genProto, "next", natGenNext);
  addMethod(genProto, "return", natGenReturn);
  addMethod(genProto, "throw", natGenThrow);
  setObjProp(genProto, propSymIterator, mkFn(natSelfIter));

  addMethod(symProto, "toString", natSymToString);
  addMethod(symProto, "valueOf", natSymValueOf);
  defineAccessor(symProto, internProp("description"), mkFn(natSymDescription), false);

  addMethod(bigIntProto, "toString", natBigIntToString);
  addMethod(bigIntProto, "valueOf", natBigIntValueOf);

  addMethod(weakMapProto, "set", natWeakMapSet);
  addMethod(weakMapProto, "get", natWeakMapGet);
  addMethod(weakMapProto, "has", natWeakMapHas);
  addMethod(weakMapProto, "delete", natWeakMapDelete);

  addMethod(weakSetProto, "add", natWeakSetAdd);
  addMethod(weakSetProto, "has", natWeakSetHas);
  addMethod(weakSetProto, "delete", natWeakSetDelete);

  defineAccessor(abProto, propByteLength, mkFn(natAbByteLength), false);
  addMethod(abProto, "slice", natAbSlice);

  defineAccessor(dvProto, propBuffer, mkFn(natDvBuffer), false);
  defineAccessor(dvProto, propByteOffset, mkFn(natDvByteOffset), false);
  defineAccessor(dvProto, propByteLength, mkFn(natDvByteLength), false);
  addMethod(dvProto, "getInt8", dvGetImpl<int8_t>);
  addMethod(dvProto, "getUint8", dvGetImpl<uint8_t>);
  addMethod(dvProto, "getInt16", dvGetImpl<int16_t>);
  addMethod(dvProto, "getUint16", dvGetImpl<uint16_t>);
  addMethod(dvProto, "getInt32", dvGetImpl<int32_t>);
  addMethod(dvProto, "getUint32", dvGetImpl<uint32_t>);
  addMethod(dvProto, "getFloat32", dvGetImpl<float>);
  addMethod(dvProto, "getFloat64", dvGetImpl<double>);
  addMethod(dvProto, "setInt8", dvSetImpl<int8_t>);
  addMethod(dvProto, "setUint8", dvSetImpl<uint8_t>);
  addMethod(dvProto, "setInt16", dvSetImpl<int16_t>);
  addMethod(dvProto, "setUint16", dvSetImpl<uint16_t>);
  addMethod(dvProto, "setInt32", dvSetImpl<int32_t>);
  addMethod(dvProto, "setUint32", dvSetImpl<uint32_t>);
  addMethod(dvProto, "setFloat32", dvSetImpl<float>);
  addMethod(dvProto, "setFloat64", dvSetImpl<double>);

  objectCtor = mkCtor("Object", natObjectCtor, objProto);
  addMethod(objectCtor->props, "keys", natObjectKeys);
  addMethod(objectCtor->props, "values", natObjectValues);
  addMethod(objectCtor->props, "entries", natObjectEntries);
  addMethod(objectCtor->props, "fromEntries", natObjectFromEntries);
  addMethod(objectCtor->props, "create", natObjectCreate);
  addMethod(objectCtor->props, "assign", natObjectAssign);
  addMethod(objectCtor->props, "defineProperty", natObjectDefineProperty);
  addMethod(objectCtor->props, "getOwnPropertyDescriptor", natObjectGetOwnPropDesc);
  addMethod(objectCtor->props, "getOwnPropertySymbols", natObjectGetOwnPropSyms);
  addMethod(objectCtor->props, "freeze", natObjectFreeze);
  addMethod(objectCtor->props, "isFrozen", natObjectIsFrozen);
  addMethod(objectCtor->props, "getPrototypeOf", natObjectGetProto);
  addMethod(objectCtor->props, "setPrototypeOf", natObjectSetProto);
  addMethod(objectCtor->props, "is", natObjectIs);

  arrayCtor = mkCtor("Array", natArrayCtor, arrProto);
  addMethod(arrayCtor->props, "isArray", natArrayIsArray);
  addMethod(arrayCtor->props, "from", natArrayFrom);

  fnCtor = mkCtor("Function", natFunctionCtor, fnProto);

  f64Ctor = mkCtor("Float64Array", natF64Ctor, taProto);
  i32Ctor = mkCtor("Int32Array", natI32Ctor, taProto);
  u8Ctor = mkCtor("Uint8Array", natU8Ctor, taProto);
  f32Ctor = mkCtor("Float32Array", natF32Ctor, taProto);
  u32Ctor = mkCtor("Uint32Array", natU32Ctor, taProto);
  i16Ctor = mkCtor("Int16Array", natI16Ctor, taProto);
  u16Ctor = mkCtor("Uint16Array", natU16Ctor, taProto);
  i8Ctor = mkCtor("Int8Array", natI8Ctor, taProto);

  mapCtor = mkCtor("Map", natMapCtor, mapProto);
  setCtor = mkCtor("Set", natSetCtor, setProto);
  reCtor = mkCtor("RegExp", natRegExpCtor, reProto);

  promiseCtor = mkCtor("Promise", natPromiseCtor, promiseProto);
  addMethod(promiseCtor->props, "resolve", natPromiseResolve);
  addMethod(promiseCtor->props, "reject", natPromiseReject);
  addMethod(promiseCtor->props, "all", natPromiseAll);
  addMethod(promiseCtor->props, "race", natPromiseRace);
  addMethod(promiseCtor->props, "allSettled", natPromiseAllSettled);
  addMethod(promiseCtor->props, "any", natPromiseAny);

  symCtor = mkCtor("Symbol", natSymCtor, symProto);
  addMethod(symCtor->props, "for", natSymFor);
  addMethod(symCtor->props, "keyFor", natSymKeyFor);
  setObjProp(symCtor->props, internProp("iterator"), fromSym(symIterator));
  setObjProp(symCtor->props, internProp("toPrimitive"), fromSym(symToPrimitive));
  setObjProp(symCtor->props, internProp("toStringTag"), fromSym(symToStringTag));

  bigIntCtor = mkCtor("BigInt", natBigIntCtor, bigIntProto);
  weakMapCtor = mkCtor("WeakMap", natWeakMapCtor, weakMapProto);
  weakSetCtor = mkCtor("WeakSet", natWeakSetCtor, weakSetProto);

  abCtor = mkCtor("ArrayBuffer", natAbCtor, abProto);
  addMethod(abCtor->props, "isView", natAbIsView);
  dvCtor = mkCtor("DataView", natDvCtor, dvProto);

  proxyCtor = mkCtor("Proxy", natProxyCtor, objProto);

  JSObject* reflObj = newObject(0, objProto);
  addMethod(reflObj, "get", natReflectGet);
  addMethod(reflObj, "set", natReflectSet);
  addMethod(reflObj, "has", natReflectHas);
  addMethod(reflObj, "deleteProperty", natReflectDel);
  addMethod(reflObj, "apply", natReflectApply);
  addMethod(reflObj, "construct", natReflectConstruct);
  addMethod(reflObj, "ownKeys", natReflectOwnKeys);
  reflectVal = fromPtr(TAG_OBJ, reflObj);
  globals[internGlobal("Reflect")] = reflectVal;

  JSObject* jsonObj = newObject(0, objProto);
  addMethod(jsonObj, "parse", natJsonParse);
  addMethod(jsonObj, "stringify", natJsonStringify);
  jsonVal = fromPtr(TAG_OBJ, jsonObj);
  globals[internGlobal("JSON")] = jsonVal;

  stringCtor = mkCtor("String", natStringCtor, strProto);
  addMethod(stringCtor->props, "fromCharCode", natStringFromCharCode);

  numberCtor = mkCtor("Number", natNumberCtor, numProto);
  addMethod(numberCtor->props, "isNaN", natNumIsNaN);
  addMethod(numberCtor->props, "isFinite", natNumIsFinite);
  addMethod(numberCtor->props, "isInteger", natNumIsInt);
  setObjProp(numberCtor->props, internProp("MAX_SAFE_INTEGER"), fromNum(9007199254740991.0));
  setObjProp(numberCtor->props, internProp("MIN_SAFE_INTEGER"), fromNum(-9007199254740991.0));
  setObjProp(numberCtor->props, internProp("POSITIVE_INFINITY"), fromNum(INFINITY));
  setObjProp(numberCtor->props, internProp("NEGATIVE_INFINITY"), fromNum(-INFINITY));
  setObjProp(numberCtor->props, internProp("NaN"), fromNum(std::nan("")));

  errorCtor = mkCtor("Error", natErrorCtor, objProto);
  typeErrorCtor = mkCtor("TypeError", natTypeErrorCtor, objProto);
  rangeErrorCtor = mkCtor("RangeError", natRangeErrorCtor, objProto);
  syntaxErrorCtor = mkCtor("SyntaxError", natSyntaxErrorCtor, objProto);
  globals[internGlobal("Boolean")] = mkFn(natBooleanCtor);

  JSObject* math = newObject(0, objProto);
  setObjProp(math, internProp("PI"), fromNum(3.14159265358979323846));
  setObjProp(math, internProp("E"), fromNum(2.71828182845904523536));
  setObjProp(math, internProp("SQRT2"), fromNum(1.41421356237309504880));
  setObjProp(math, internProp("SQRT1_2"), fromNum(0.70710678118654752440));
  setObjProp(math, internProp("LN2"), fromNum(0.69314718055994530942));
  setObjProp(math, internProp("LN10"), fromNum(2.30258509299404568402));
  addMethod(math, "sqrt", natMathSqrt);
  addMethod(math, "abs", natMathAbs);
  addMethod(math, "floor", natMathFloor);
  addMethod(math, "ceil", natMathCeil);
  addMethod(math, "round", natMathRound);
  addMethod(math, "trunc", natMathTrunc);
  addMethod(math, "min", natMathMin);
  addMethod(math, "max", natMathMax);
  addMethod(math, "sin", natMathSin);
  addMethod(math, "cos", natMathCos);
  addMethod(math, "tan", natMathTan);
  addMethod(math, "exp", natMathExp);
  addMethod(math, "log", natMathLog);
  addMethod(math, "pow", natMathPow);
  addMethod(math, "imul", natMathImul);
  addMethod(math, "clz32", natMathClz32);
  addMethod(math, "sign", natMathSign);
  addMethod(math, "random", natMathRandom);
  mathVal = fromPtr(TAG_OBJ, math);
  globals[internGlobal("Math")] = mathVal;

  JSObject* con = newObject(0, objProto);
  addMethod(con, "log", natConsoleLog);
  consoleVal = fromPtr(TAG_OBJ, con);
  globals[internGlobal("console")] = consoleVal;

  JSObject* dt = newObject(0, objProto);
  addMethod(dt, "now", natDateNow);
  dateVal = fromPtr(TAG_OBJ, dt);
  globals[internGlobal("Date")] = dateVal;

  JSObject* pf = newObject(0, objProto);
  addMethod(pf, "now", natPerfNow);
  perfVal = fromPtr(TAG_OBJ, pf);
  globals[internGlobal("performance")] = perfVal;

  globals[internGlobal("parseInt")] = mkFn(natParseInt);
  globals[internGlobal("parseFloat")] = mkFn(natParseFloat);
  globals[internGlobal("isNaN")] = mkFn(natIsNaN);
  globals[internGlobal("isFinite")] = mkFn(natIsFinite);
  globals[internGlobal("NaN")] = fromNum(std::nan(""));
  globals[internGlobal("Infinity")] = fromNum(INFINITY);
  globals[internGlobal("undefined")] = JS_UNDEF;
  globals[internGlobal("eval")] = mkFn(natEval);
  globals[internGlobal("queueMicrotask")] = mkFn(natQueueMicrotask);
  globals[internGlobal("setTimeout")] = mkFn(natSetTimeout);
  globals[internGlobal("clearTimeout")] = mkFn(natClearTimeout);

  JSClosure* reqCl = newClosure(nullptr, natRequire);
  reqCl->props = newObject(0, fnProto);
  requireCacheObj = newObject(0, objProto);
  setObjProp(reqCl->props, internProp("cache"), fromPtr(TAG_OBJ, requireCacheObj));
  requireVal = fromPtr(TAG_FUNC, reqCl);
  globals[internGlobal("require")] = requireVal;

  JSObject* expObj = newObject(0, objProto);
  exportsVal = fromPtr(TAG_OBJ, expObj);
  JSObject* modObj = newObject(0, objProto);
  setObjProp(modObj, internProp("exports"), exportsVal);
  moduleVal = fromPtr(TAG_OBJ, modObj);
  globals[internGlobal("exports")] = exportsVal;
  globals[internGlobal("module")] = moduleVal;

  setCliArgs("jsjit", 0, nullptr, 0);
  gcEnabled = true;
}

void JSRuntime::setCliArgs(const char* prog, int argc, char** argv, int fileIdx) {
  JSArray* sa = newArray(0);
  JSArray* pa = newArray(0);
  arrEnsure(pa, 1);
  pa->data[pa->len++] = fromPtr(TAG_STR, newString(prog ? prog : "jsjit"));
  if (fileIdx > 0 && fileIdx < argc) {
    for (int i = fileIdx; i < argc; i++) {
      JSVal sv = fromPtr(TAG_STR, newString(argv[i]));
      arrEnsure(sa, sa->len + 1);
      sa->data[sa->len++] = sv;
      arrEnsure(pa, pa->len + 1);
      pa->data[pa->len++] = sv;
    }
  }
  scriptArgsVal = fromPtr(TAG_ARR, sa);
  globals[internGlobal("scriptArgs")] = scriptArgsVal;
  JSObject* proc = newObject(0, objProto);
  setObjProp(proc, internProp("argv"), fromPtr(TAG_ARR, pa));
  processVal = fromPtr(TAG_OBJ, proc);
  globals[internGlobal("process")] = processVal;
}

// --- Host Callbacks Exposed to JIT via JitSym ---

static JSVal js_getprop(JSRuntime* rt, JSVal o, PropIC* ic) {
  rt->icSlowHits++;
  return rt->getProp(o, ic->propId, ic);
}
static JSVal js_setprop(JSRuntime* rt, JSVal o, PropIC* ic, JSVal v) {
  rt->icSlowHits++;
  rt->setProp(o, ic->propId, v, ic);
  return v;
}
static JSVal js_delprop(JSRuntime* rt, JSVal o, uint64_t pid) { return rt->delProp(o, (u32)pid); }
static JSVal js_getelem(JSRuntime* rt, JSVal o, JSVal i, ElemIC* ic) {
  rt->icSlowHits++;
  return rt->getElem(o, i, ic);
}
static JSVal js_setelem(JSRuntime* rt, JSVal o, JSVal i, JSVal v, ElemIC* ic) {
  rt->icSlowHits++;
  rt->setElem(o, i, v, ic);
  return v;
}
static JSVal js_delelem(JSRuntime* rt, JSVal o, JSVal i) { return rt->delElem(o, i); }
static JSVal js_binop(JSRuntime* rt, uint64_t sub, JSVal a, JSVal b) {
  if ((sub == B_ADD && (isTag(a, TAG_STR) || isTag(b, TAG_STR))) || isBigInt(a) || isBigInt(b)) {
    JSVal r[2] = {a, b};
    GcFrame gf{rt->gcTop, r, 2};
    rt->gcTop = &gf;
    rt->maybeGC();
    JSVal res = rt->evalBin((u32)sub, r[0], r[1]);
    rt->gcTop = gf.prev;
    return res;
  }
  return rt->evalBin((u32)sub, a, b);
}
static JSVal js_unop(JSRuntime* rt, uint64_t sub, JSVal v) {
  GcFrame gf{rt->gcTop, &v, 1};
  rt->gcTop = &gf;
  rt->maybeGC();
  JSVal res = rt->evalUn((u32)sub, v);
  rt->gcTop = gf.prev;
  return res;
}
static double js_fmod(double a, double b) { return std::fmod(a, b); }
static double js_pow(double a, double b) { return std::pow(a, b); }
static JSVal js_typeof(JSRuntime* rt, JSVal v) { return rt->evalTypeof(v); }
static uint64_t js_truthy(JSVal v) { return isTruthy(v) ? 1 : 0; }
static JSVal js_new_inst(JSRuntime* rt, JSObject* protoObj) {
  if (rt->objBump >= rt->objEnd)
    rt->refillObjBump();
  return fromPtr(TAG_OBJ, rt->newObject(0, protoObj));
}
static JSVal js_new_obj(JSRuntime* rt, JSProto* pr, uint64_t lit, JSVal* vals) {
  const auto& props = pr->objLits[(size_t)lit];
  GcFrame gf{rt->gcTop, vals, props.size()};
  rt->gcTop = &gf;
  rt->maybeGC();
  u32 sid = 0;
  for (u32 pid : props)
    sid = rt->transitionShape(sid, pid);
  JSObject* o = rt->newObject(sid, rt->objProto);
  for (size_t i = 0; i < props.size(); i++) {
    o->slots[i] = vals[i];
    rt->noteShapeWrite(sid, (u32)i, vals[i]);
  }
  rt->gcTop = gf.prev;
  return fromPtr(TAG_OBJ, o);
}
static JSVal js_new_arr(JSRuntime* rt, uint64_t n, JSVal* vals) {
  GcFrame gf{rt->gcTop, vals, n};
  rt->gcTop = &gf;
  rt->maybeGC();
  JSArray* a = rt->newArray((u32)n);
  for (uint64_t i = 0; i < n; i++)
    a->data[i] = vals[i];
  rt->gcTop = gf.prev;
  return fromPtr(TAG_ARR, a);
}
static JSVal js_new_typed(JSRuntime* rt, uint64_t k, JSVal len) {
  GcFrame gf{rt->gcTop, &len, 1};
  rt->gcTop = &gf;
  rt->maybeGC();
  JSVal res = makeTypedFromArgs(rt, (u32)k, &len, 1);
  rt->gcTop = gf.prev;
  return res;
}
static JSVal js_alloc_upval(JSRuntime* rt) {
  rt->maybeGC();
  return fromPtr(TAG_UPVAL, rt->newUpval(JS_UNDEF));
}
static JSVal js_closure(JSRuntime* rt, JSClosure* curCl, JSProto* sub, JSVal* locals) {
  rt->maybeGC();
  JSClosure* cl = rt->newClosure(sub, nullptr, (u32)sub->upvalDescs.size());
  for (size_t i = 0; i < sub->upvalDescs.size(); i++) {
    const UpvalDesc& d = sub->upvalDescs[i];
    if (d.inLocal)
      cl->upvals[i] = asPtr<Upval>(locals[d.idx]);
    else
      cl->upvals[i] = curCl->upvals[d.idx];
  }
  return fromPtr(TAG_FUNC, cl);
}
static JSVal js_set_class_proto(JSRuntime* rt, JSVal ctorV, JSVal baseV) {
  JSVal r[2] = {ctorV, baseV};
  GcFrame gf{rt->gcTop, r, 2};
  rt->gcTop = &gf;
  JSClosure* ctor = asPtr<JSClosure>(ctorV);
  JSObject* baseProto = rt->objProto;
  if (isTag(baseV, TAG_FUNC)) {
    JSClosure* bc = asPtr<JSClosure>(baseV);
    ctor->superCtor = baseV;
    if (bc->props) {
      JSVal bp = rt->getObjProp(bc->props, rt->propPrototype);
      if (isTag(bp, TAG_OBJ))
        baseProto = asPtr<JSObject>(bp);
    }
    ctor->superProto = baseProto;
  }
  rt->markProtoChain(baseProto);
  JSObject* protoObj = rt->newObject(0, baseProto);
  protoObj->flags |= OBJ_PROTO;
  rt->setObjProp(protoObj, rt->propConstructor, ctorV);
  if (!ctor->props)
    ctor->props = rt->newObject(0, rt->fnProto);
  rt->setObjProp(ctor->props, rt->propPrototype, fromPtr(TAG_OBJ, protoObj));
  rt->gcTop = gf.prev;
  return fromPtr(TAG_OBJ, protoObj);
}
static JSVal js_get_super_prop(JSRuntime* rt, JSClosure* cl, uint64_t pid) {
  return cl->superProto ? rt->getObjProp(cl->superProto, (u32)pid) : JS_UNDEF;
}
static JSVal js_call_val(JSRuntime* rt, JSVal callee, JSVal thisVal, uint64_t argc, JSVal* args, CallIC* ic) {
  JSRuntime::recCall(ic, callee);
  return rt->call(callee, thisVal, args, (u32)argc);
}
static JSVal js_construct(JSRuntime* rt, JSVal ctor, uint64_t argc, JSVal* args, CallIC* ic) {
  JSRuntime::recCall(ic, ctor);
  return rt->construct(ctor, args, (u32)argc);
}
static JSVal js_call_super(JSRuntime* rt, JSClosure* cl, JSVal thisVal, uint64_t argc, JSVal* args) {
  if (!isTag(cl->superCtor, TAG_FUNC))
    return JS_UNDEF;
  return rt->call(cl->superCtor, thisVal, args, (u32)argc);
}
static JSVal js_call_spread(JSRuntime* rt, uint64_t mode, JSVal callee, JSVal thisVal, JSVal argArr) {
  if (!isTag(argArr, TAG_ARR))
    return JS_UNDEF;
  JSArray* a = asPtr<JSArray>(argArr);
  if (mode == 2)
    return rt->construct(callee, a->data, a->len);
  return rt->call(callee, thisVal, a->data, a->len);
}
static JSVal js_collect_rest(JSRuntime* rt, const JSVal* args, uint64_t argc, uint64_t nfixed) {
  u32 n = argc > nfixed ? (u32)(argc - nfixed) : 0;
  JSArray* a = rt->newArray(n);
  for (u32 i = 0; i < n; i++)
    a->data[i] = args[nfixed + i];
  return fromPtr(TAG_ARR, a);
}
static JSVal js_arr_push(JSRuntime* rt, JSVal arr, JSVal v) {
  if (!isTag(arr, TAG_ARR))
    return JS_UNDEF;
  JSArray* a = asPtr<JSArray>(arr);
  rt->arrEnsure(a, a->len + 1);
  a->data[a->len++] = v;
  return fromNum((double)a->len);
}
static JSVal js_get_keys(JSRuntime* rt, JSVal obj) {
  JSArray* out = rt->newArray(0);
  JSVal outV = fromPtr(TAG_ARR, out);
  GcFrame gf{rt->gcTop, &outV, 1};
  rt->gcTop = &gf;
  if (isTag(obj, TAG_OBJ)) {
    std::unordered_set<u32> seen;
    for (JSObject* p = asPtr<JSObject>(obj); p && p != rt->objProto; p = p->proto) {
      for (u32 pid : rt->shapes[p->shapeId].propOrder) {
        if (!rt->propIsSym[pid] && rt->isPropEnumerable(p, pid) && seen.insert(pid).second) {
          rt->arrEnsure(out, out->len + 1);
          out->data[out->len++] = fromPtr(TAG_STR, rt->propStrs[pid]);
        }
      }
    }
  } else if (isTag(obj, TAG_ARR)) {
    JSArray* a = asPtr<JSArray>(obj);
    rt->arrEnsure(out, a->len);
    for (u32 i = 0; i < a->len; i++)
      out->data[out->len++] = fromPtr(TAG_STR, rt->newString(std::to_string(i)));
  } else if (isTag(obj, TAG_TYPED)) {
    JSTypedArray* t = asPtr<JSTypedArray>(obj);
    rt->arrEnsure(out, t->len);
    for (u32 i = 0; i < t->len; i++)
      out->data[out->len++] = fromPtr(TAG_STR, rt->newString(std::to_string(i)));
  }
  rt->gcTop = gf.prev;
  return outV;
}
static JSVal js_iter_start(JSRuntime* rt, JSVal v) {
  if (isTag(v, TAG_OBJ)) {
    JSObject* o = asPtr<JSObject>(v);
    if (rt->maps.count(o))
      return natMapEntries(rt, v, nullptr, 0);
    if (rt->sets.count(o))
      return natSetValues(rt, v, nullptr, 0);
    JSVal iterFn = rt->getObjProp(o, rt->propSymIterator);
    if (isTag(iterFn, TAG_FUNC))
      return rt->call(iterFn, v, nullptr, 0);
  }
  return v;
}
static JSVal js_iter_len(JSVal v) {
  if (isTag(v, TAG_ARR))
    return fromNum((double)asPtr<JSArray>(v)->len);
  if (isTag(v, TAG_TYPED))
    return fromNum((double)asPtr<JSTypedArray>(v)->len);
  if (isTag(v, TAG_STR))
    return fromNum((double)asPtr<JSString>(v)->len);
  if (isTag(v, TAG_OBJ))
    return fromNum(-1.0);  // iterator protocol (lazy .next())!
  return fromNum(0.0);
}
static JSVal js_get_iter(JSRuntime* rt, JSVal v) { return rt->getIterator(v); }
static JSVal js_slice_rest(JSRuntime* rt, JSVal src, uint64_t from) {
  JSArray* out = rt->newArray(0);
  if (isTag(src, TAG_ARR)) {
    JSArray* a = asPtr<JSArray>(src);
    if (from < a->len) {
      u32 cnt = a->len - (u32)from;
      rt->arrEnsure(out, cnt);
      for (u32 i = 0; i < cnt; i++)
        out->data[out->len++] = a->data[from + i];
    }
  } else if (isTag(src, TAG_TYPED)) {
    JSTypedArray* t = asPtr<JSTypedArray>(src);
    if (from < t->len) {
      u32 cnt = t->len - (u32)from;
      rt->arrEnsure(out, cnt);
      for (u32 i = 0; i < cnt; i++)
        out->data[out->len++] = rt->getElem(src, fromNum((double)(from + i)));
    }
  }
  return fromPtr(TAG_ARR, out);
}
static JSVal js_obj_rest(JSRuntime* rt, JSVal src, JSProto* pr, uint64_t exclLit) {
  JSObject* out = rt->newObject(0, rt->objProto);
  if (isTag(src, TAG_OBJ)) {
    JSObject* so = asPtr<JSObject>(src);
    const auto& excl = pr->objLits[(size_t)exclLit];
    const auto& ord = rt->shapes[so->shapeId].propOrder;
    for (u32 pid : ord)
      if (std::find(excl.begin(), excl.end(), pid) == excl.end())
        rt->setObjProp(out, pid, so->slots[rt->shapes[so->shapeId].propSlot[pid]]);
  }
  return fromPtr(TAG_OBJ, out);
}
static JSVal js_copy_props(JSRuntime* rt, JSVal dst, JSVal src) {
  if (isTag(dst, TAG_OBJ) && isTag(src, TAG_OBJ)) {
    JSObject *d = asPtr<JSObject>(dst), *s = asPtr<JSObject>(src);
    const auto& ord = rt->shapes[s->shapeId].propOrder;
    for (u32 pid : ord)
      if (rt->isPropEnumerable(s, pid))
        rt->setObjProp(d, pid, s->slots[rt->shapes[s->shapeId].propSlot[pid]]);
  }
  return dst;
}
static JSVal js_def_accessor(JSRuntime* rt, JSVal obj, uint64_t pid, JSVal fn, uint64_t isSet) {
  if (isTag(obj, TAG_OBJ)) {
    rt->defineAccessor(asPtr<JSObject>(obj), (u32)pid, fn, isSet != 0);
  } else if (isTag(obj, TAG_FUNC)) {
    JSClosure* cl = asPtr<JSClosure>(obj);
    if (!cl->props)
      cl->props = rt->newObject(0, rt->fnProto);
    rt->defineAccessor(cl->props, (u32)pid, fn, isSet != 0);
  }
  return obj;
}
static JSVal js_new_regex(JSRuntime* rt, JSProto* pr, uint64_t idx) {
  const auto& rf = pr->regexLits[(size_t)idx];
  return makeRegExpObj(rt, rf.first, rf.second);
}
static JSVal js_tostr(JSRuntime* rt, JSVal v) {
  if (isTag(v, TAG_STR))
    return v;
  return fromPtr(TAG_STR, rt->newString(rt->toString(v)));
}
static JSVal js_concat(JSRuntime* rt, uint64_t n, JSVal* vals) {
  GcFrame gf{rt->gcTop, vals, n};
  rt->gcTop = &gf;
  rt->maybeGC();
  std::string out;
  out.reserve(64);
  for (uint64_t i = 0; i < n; i++) {
    JSVal v = vals[i];
    if (isTag(v, TAG_STR)) {
      JSString* s = asPtr<JSString>(v);
      out.append(s->data ? s->data : "", s->len);
    } else if (isNum(v)) {
      double d = asNum(v);
      if (d >= -9007199254740991.0 && d <= 9007199254740991.0 && d == (double)(int64_t)d)
        appendInt64((int64_t)d, out);
      else
        out += rt->toString(v);
    } else {
      out += rt->toString(v);
    }
  }
  JSVal res = fromPtr(TAG_STR, rt->newString(out));
  rt->gcTop = gf.prev;
  return res;
}
static JSVal js_throw(JSRuntime* rt, JSVal v) { rt->throwVal(v); }

// --- Lexer ---

static constexpr int
    T_EOF = 0,
    T_ID = 128, T_NUM = 129, T_STR = 130, T_TPL_FULL = 131, T_TPL_HEAD = 132, T_TPL_MID = 133, T_TPL_TAIL = 134,
    T_LET = 135, T_CONST = 136, T_VAR = 137, T_FN = 138, T_RET = 139, T_IF = 140, T_ELSE = 141,
    T_WHILE = 142, T_DO = 143, T_FOR = 144, T_OF = 145, T_IN = 146, T_SWITCH = 147, T_CASE = 148,
    T_DEFAULT = 149, T_BREAK = 150, T_CONT = 151, T_TRY = 152, T_CATCH = 153, T_FINALLY = 154,
    T_THROW = 155, T_CLASS = 156, T_EXTENDS = 157, T_SUPER = 158, T_NEW = 159, T_THIS = 160,
    T_TYPEOF = 161, T_INSTANCEOF = 162, T_DELETE = 163, T_VOID = 164, T_TRUE = 165, T_FALSE = 166,
    T_NULL = 167, T_UNDEF = 168,
    T_PLUSEQ = 170, T_MINUSEQ = 171, T_STAREQ = 172, T_SLASHEQ = 173, T_MODEQ = 174, T_POWEQ = 175,
    T_OREQ = 176, T_ANDEQ = 177, T_XOREQ = 178, T_SHLEQ = 179, T_SHREQ = 180, T_USHREQ = 181,
    T_INC = 182, T_DEC = 183, T_EQ = 184, T_NE = 185, T_SEQ = 186, T_SNE = 187, T_LE = 188, T_GE = 189,
    T_SHL = 190, T_SHR = 191, T_USHR = 192, T_ANDAND = 193, T_OROR = 194, T_NULLISH = 195,
    T_POW = 196, T_ARROW = 197, T_DOT3 = 198, T_QDOT = 199, T_REGEX = 200,
    T_BIGINT = 201, T_IMPORT = 202, T_EXPORT = 203;

struct Lexer {
  std::string_view src;
  size_t pos = 0;
  int kind = T_EOF;
  bool hadNewline = false, allowRegex = true;
  std::string text, flagsStr;
  double num = 0.0;

  explicit Lexer(std::string_view s) : src(s) {
    if (src.size() >= 2 && src[0] == '#' && src[1] == '!')
      while (pos < src.size() && src[pos] != '\n')
        pos++;
    next();
  }
  static bool canStartRegexAfter(int k) {
    return !(k == T_ID || k == T_NUM || k == T_BIGINT || k == T_STR || k == T_REGEX || k == T_TRUE || k == T_FALSE ||
             k == T_NULL || k == T_UNDEF || k == T_THIS || k == ')' || k == ']' || k == '}' ||
             k == T_INC || k == T_DEC || k == T_TPL_FULL || k == T_TPL_TAIL);
  }
  char peek(size_t o = 0) const { return pos + o < src.size() ? src[pos + o] : '\0'; }
  static bool id0(char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_' || c == '$'; }
  static bool id1(char c) { return id0(c) || (c >= '0' && c <= '9'); }
  static int hexVal(char c) {
    if (c >= '0' && c <= '9')
      return c - '0';
    if (c >= 'a' && c <= 'f')
      return c - 'a' + 10;
    if (c >= 'A' && c <= 'F')
      return c - 'A' + 10;
    return -1;
  }

  void readEscape(std::string& out) {
    if (pos >= src.size())
      return;
    char e = src[pos++];
    if (e == 'n')
      out.push_back('\n');
    else if (e == 't')
      out.push_back('\t');
    else if (e == 'r')
      out.push_back('\r');
    else if (e == '0')
      out.push_back('\0');
    else if (e == 'x' && pos + 1 < src.size()) {
      int a = hexVal(src[pos]), b = hexVal(src[pos + 1]);
      if (a >= 0 && b >= 0) {
        out.push_back((char)((a << 4) | b));
        pos += 2;
      }
    } else if (e == 'u' && pos + 3 < src.size()) {
      int v = 0;
      bool ok = true;
      for (int i = 0; i < 4; i++) {
        int h = hexVal(src[pos + (size_t)i]);
        if (h < 0)
          ok = false;
        v = (v << 4) | (h & 15);
      }
      if (ok) {
        pos += 4;
        if (v < 0x80)
          out.push_back((char)v);
        else if (v < 0x800) {
          out.push_back((char)(0xc0 | (v >> 6)));
          out.push_back((char)(0x80 | (v & 0x3f)));
        } else {
          out.push_back((char)(0xe0 | (v >> 12)));
          out.push_back((char)(0x80 | ((v >> 6) & 0x3f)));
          out.push_back((char)(0x80 | (v & 0x3f)));
        }
      }
    } else
      out.push_back(e);
  }

  int scanTemplateTail() {
    hadNewline = false;
    text.clear();
    while (pos < src.size()) {
      char c = src[pos];
      if (c == '`') {
        pos++;
        return kind = T_TPL_TAIL;
      }
      if (c == '$' && peek(1) == '{') {
        pos += 2;
        return kind = T_TPL_MID;
      }
      if (c == '\\') {
        pos++;
        readEscape(text);
      } else {
        text.push_back(c);
        pos++;
      }
    }
    return kind = T_TPL_TAIL;
  }

  int next() {
    hadNewline = false;
    while (pos < src.size()) {
      char c = src[pos];
      if (c == '\n') {
        hadNewline = true;
        pos++;
      } else if (c == ' ' || c == '\t' || c == '\r')
        pos++;
      else if (c == '/' && peek(1) == '/') {
        while (pos < src.size() && src[pos] != '\n')
          pos++;
      } else if (c == '/' && peek(1) == '*') {
        for (pos += 2; pos + 1 < src.size() && !(src[pos] == '*' && src[pos + 1] == '/'); pos++)
          if (src[pos] == '\n')
            hadNewline = true;
        pos = std::min(src.size(), pos + 2);
      } else
        break;
    }
    text.clear();
    flagsStr.clear();
    auto finish = [&](int k) {
      kind = k;
      allowRegex = canStartRegexAfter(k);
      return k;
    };
    if (pos >= src.size())
      return finish(T_EOF);
    char c = src[pos];
    if (c == '/' && allowRegex && peek(1) != '/' && peek(1) != '*') {
      pos++;
      bool inCls = false;
      while (pos < src.size()) {
        char ch = src[pos++];
        if (ch == '\\' && pos < src.size()) {
          text.push_back(ch);
          text.push_back(src[pos++]);
          continue;
        }
        if (ch == '[')
          inCls = true;
        else if (ch == ']')
          inCls = false;
        else if (ch == '/' && !inCls)
          break;
        text.push_back(ch);
      }
      while (pos < src.size() && ((src[pos] >= 'a' && src[pos] <= 'z') || (src[pos] >= 'A' && src[pos] <= 'Z')))
        flagsStr.push_back(src[pos++]);
      return finish(T_REGEX);
    }
    if (id0(c)) {
      size_t s = pos;
      while (pos < src.size() && id1(src[pos]))
        pos++;
      text.assign(src.substr(s, pos - s));
      static constexpr struct {
        const char* s;
        int k;
      } kw[] = {
          {"let", T_LET}, {"const", T_CONST}, {"var", T_VAR}, {"function", T_FN}, {"return", T_RET}, {"if", T_IF}, {"else", T_ELSE}, {"while", T_WHILE}, {"do", T_DO}, {"for", T_FOR}, {"of", T_OF}, {"in", T_IN}, {"switch", T_SWITCH}, {"case", T_CASE}, {"default", T_DEFAULT}, {"break", T_BREAK}, {"continue", T_CONT}, {"try", T_TRY}, {"catch", T_CATCH}, {"finally", T_FINALLY}, {"throw", T_THROW}, {"class", T_CLASS}, {"extends", T_EXTENDS}, {"super", T_SUPER}, {"new", T_NEW}, {"this", T_THIS}, {"typeof", T_TYPEOF}, {"instanceof", T_INSTANCEOF}, {"delete", T_DELETE}, {"void", T_VOID}, {"true", T_TRUE}, {"false", T_FALSE}, {"null", T_NULL}, {"undefined", T_UNDEF}, {"import", T_IMPORT}, {"export", T_EXPORT}};
      for (const auto& e : kw)
        if (text == e.s)
          return finish(e.k);
      return finish(T_ID);
    }
    if ((c >= '0' && c <= '9') || (c == '.' && peek(1) >= '0' && peek(1) <= '9')) {
      size_t start = pos;
      if (c == '0' && (peek(1) == 'x' || peek(1) == 'X' || peek(1) == 'b' || peek(1) == 'B' || peek(1) == 'o' || peek(1) == 'O')) {
        char baseCh = peek(1);
        int base = (baseCh == 'x' || baseCh == 'X') ? 16 : (baseCh == 'b' || baseCh == 'B') ? 2
                                                                                            : 8;
        pos += 2;
        std::string digs;
        while (pos < src.size()) {
          char ch = src[pos];
          if (ch == '_') {
            pos++;
            continue;
          }
          int hv = hexVal(ch);
          if (hv < 0 || hv >= base)
            break;
          digs.push_back(ch);
          pos++;
        }
        if (pos < src.size() && src[pos] == 'n') {
          pos++;
          text = std::string(src.substr(start, pos - start - 1));
          return finish(T_BIGINT);
        }
        num = digs.empty() ? 0.0 : (double)strtoull(digs.c_str(), nullptr, base);
        return finish(T_NUM);
      }
      // Decimal integer or float (supporting _ separators and BigInt 'n' suffix)
      bool hasDot = false, hasExp = false;
      std::string clean;
      while (pos < src.size()) {
        char ch = src[pos];
        if (ch >= '0' && ch <= '9') {
          clean.push_back(ch);
          pos++;
        } else if (ch == '_') {
          pos++;
        } else if (ch == '.' && !hasDot && !hasExp) {
          hasDot = true;
          clean.push_back(ch);
          pos++;
        } else if ((ch == 'e' || ch == 'E') && !hasExp) {
          hasExp = true;
          clean.push_back(ch);
          pos++;
          if (pos < src.size() && (src[pos] == '+' || src[pos] == '-')) {
            clean.push_back(src[pos]);
            pos++;
          }
        } else
          break;
      }
      if (!hasDot && !hasExp && pos < src.size() && src[pos] == 'n') {
        pos++;
        text = std::move(clean);
        return finish(T_BIGINT);
      }
      num = strtod(clean.c_str(), nullptr);
      return finish(T_NUM);
    }
    if (c == '"' || c == '\'') {
      char q = src[pos++];
      while (pos < src.size() && src[pos] != q)
        if (src[pos] == '\\') {
          pos++;
          readEscape(text);
        } else
          text.push_back(src[pos++]);
      if (pos < src.size())
        pos++;
      return finish(T_STR);
    }
    if (c == '`') {
      pos++;
      while (pos < src.size()) {
        char ch = src[pos];
        if (ch == '`') {
          pos++;
          return finish(T_TPL_FULL);
        }
        if (ch == '$' && peek(1) == '{') {
          pos += 2;
          return finish(T_TPL_HEAD);
        }
        if (ch == '\\') {
          pos++;
          readEscape(text);
        } else {
          text.push_back(ch);
          pos++;
        }
      }
      return finish(T_TPL_FULL);
    }
    if (c == '.' && peek(1) == '.' && peek(2) == '.') {
      pos += 3;
      return finish(T_DOT3);
    }
    pos++;
    auto eat = [&](char ch) { return peek() == ch ? (pos++, true) : false; };
    if (c == '+')
      return finish(eat('+') ? T_INC : eat('=') ? T_PLUSEQ
                                                : '+');
    if (c == '-')
      return finish(eat('-') ? T_DEC : eat('=') ? T_MINUSEQ
                                                : '-');
    if (c == '*')
      return finish(eat('*') ? (eat('=') ? T_POWEQ : T_POW) : eat('=') ? T_STAREQ
                                                                       : '*');
    if (c == '/')
      return finish(eat('=') ? T_SLASHEQ : '/');
    if (c == '%')
      return finish(eat('=') ? T_MODEQ : '%');
    if (c == '^')
      return finish(eat('=') ? T_XOREQ : '^');
    if (c == '&')
      return finish(eat('&') ? T_ANDAND : eat('=') ? T_ANDEQ
                                                   : '&');
    if (c == '|')
      return finish(eat('|') ? T_OROR : eat('=') ? T_OREQ
                                                 : '|');
    if (c == '?') {
      if (peek() == '.' && !(peek(1) >= '0' && peek(1) <= '9')) {
        pos++;
        return finish(T_QDOT);
      }
      return finish(eat('?') ? T_NULLISH : '?');
    }
    if (c == '=')
      return finish(eat('=') ? (eat('=') ? T_SEQ : T_EQ) : eat('>') ? T_ARROW
                                                                    : '=');
    if (c == '!')
      return finish(eat('=') ? (eat('=') ? T_SNE : T_NE) : '!');
    if (c == '<')
      return finish(eat('<') ? (eat('=') ? T_SHLEQ : T_SHL) : eat('=') ? T_LE
                                                                       : '<');
    if (c == '>')
      return finish(eat('>') ? (eat('>') ? (eat('=') ? T_USHREQ : T_USHR) : (eat('=') ? T_SHREQ : T_SHR)) : eat('=') ? T_GE
                                                                                                                     : '>');
    return finish((unsigned char)c);
  }
};

// --- AST & Recursive-Descent Parser ---

enum class AstKind : u8 {
  Num,
  BigInt,
  Str,
  Regex,
  Bool,
  Null,
  Undef,
  This,
  Super,
  Ident,
  Template,
  ArrLit,
  ObjLit,
  ArrPat,
  ObjPat,
  RestPat,
  AssignPat,
  Func,
  Class,
  Unary,
  Update,
  Binary,
  Logical,
  Ternary,
  Assign,
  Member,
  Index,
  Call,
  New,
  Seq,
  Spread,
  Await,
  Yield,
  Block,
  VarDecl,
  ExprStmt,
  If,
  While,
  DoWhile,
  For,
  ForOf,
  ForIn,
  Switch,
  Case,
  Break,
  Continue,
  Return,
  Throw,
  Try,
  Labeled,
  Import,
  Export
};

struct ImportSpec {
  std::string imported, local;
  bool isDefault = false, isNamespace = false;
};
struct Param {
  std::string name;
  struct Ast* pat = nullptr;
  struct Ast* def = nullptr;
  bool isRest = false;
};
struct ObjProp {
  std::string key;
  struct Ast* keyExpr = nullptr;
  struct Ast* val = nullptr;
  bool isSpread = false;
  u8 accKind = 0;  // 0=normal, 1=get, 2=set
};
struct VarItem {
  std::string name;
  struct Ast* pat = nullptr;
  struct Ast* init = nullptr;
};
struct MethodDef {
  std::string name;
  struct Ast* keyExpr = nullptr;
  struct Ast* fn = nullptr;
  bool isStatic = false;
  u8 accKind = 0;  // 0=method, 1=get, 2=set
};

struct Ast {
  AstKind kind;
  int op = 0;
  bool flag = false, flag2 = false;  // prefix/post, isArrow, isOptional, isDelegate, isDefaultExport
  bool isAsync = false, isGen = false;
  double num = 0.0;
  std::string str, str2;
  Ast *a = nullptr, *b = nullptr, *c = nullptr, *d = nullptr;
  std::vector<Ast*> list;
  std::vector<std::string> strList;
  std::vector<Param> params;
  std::vector<ObjProp> props;
  std::vector<VarItem> vars;
  std::vector<MethodDef> methods;
  std::vector<ImportSpec> imports;
};

struct Parser {
  Lexer lex;
  JSRuntime* rt = nullptr;
  bool inAsync = false, inGen = false;
  std::vector<std::unique_ptr<Ast>> pool;

  explicit Parser(std::string_view src, JSRuntime* r = nullptr) : lex(src), rt(r) {}
  Ast* mk(AstKind k) {
    pool.push_back(std::make_unique<Ast>());
    Ast* n = pool.back().get();
    n->kind = k;
    return n;
  }
  [[noreturn]] void err(const char* msg) {
    if (rt)
      rt->throwSyntaxError(std::string(msg) + " near '" + lex.text + "'");
    fprintf(stderr, "jsjit: parse error (%s) near '%s' (tok=%d)\n", msg, lex.text.c_str(), lex.kind);
    exit(1);
  }
  void expect(int k) {
    if (lex.kind != k)
      err("unexpected token");
    lex.next();
  }
  bool match(int k) { return lex.kind == k ? (lex.next(), true) : false; }
  void eatSemi() {
    if (lex.kind == ';')
      lex.next();
  }
  bool isPropName() const {
    return lex.kind == T_ID || (lex.kind >= T_LET && lex.kind <= T_UNDEF) ||
           lex.kind == T_IMPORT || lex.kind == T_EXPORT;
  }
  std::string eatPropName() {
    if (isPropName() || lex.kind == T_STR) {
      std::string s = lex.text;
      lex.next();
      return s;
    }
    if (lex.kind == T_NUM) {
      char buf[64];
      snprintf(buf, sizeof buf, "%.15g", lex.num);
      lex.next();
      return buf;
    }
    err("expected property name");
  }

  Ast* parseProgram() {
    Ast* blk = mk(AstKind::Block);
    while (lex.kind != T_EOF)
      blk->list.push_back(parseStmt());
    return blk;
  }

  Ast* parsePattern() {
    if (match('[')) {
      Ast* p = mk(AstKind::ArrPat);
      while (lex.kind != ']' && lex.kind != T_EOF) {
        if (lex.kind == ',') {
          p->list.push_back(nullptr);
          lex.next();
          continue;
        }
        if (match(T_DOT3)) {
          Ast* rp = mk(AstKind::RestPat);
          rp->a = parsePattern();
          p->list.push_back(rp);
          break;
        }
        Ast* el = parsePattern();
        if (match('=')) {
          Ast* ap = mk(AstKind::AssignPat);
          ap->a = el;
          ap->b = parseAssign();
          el = ap;
        }
        p->list.push_back(el);
        if (!match(','))
          break;
      }
      expect(']');
      return p;
    }
    if (match('{')) {
      Ast* p = mk(AstKind::ObjPat);
      while (lex.kind != '}' && lex.kind != T_EOF) {
        ObjProp pr;
        if (match(T_DOT3)) {
          pr.isSpread = true;
          pr.val = parsePattern();
          p->props.push_back(pr);
          break;
        }
        if (match('[')) {
          pr.keyExpr = parseAssign();
          expect(']');
          expect(':');
          pr.val = parsePattern();
        } else {
          pr.key = eatPropName();
          if (match(':')) {
            pr.val = parsePattern();
          } else {
            Ast* id = mk(AstKind::Ident);
            id->str = pr.key;
            pr.val = id;
          }
        }
        if (match('=')) {
          Ast* ap = mk(AstKind::AssignPat);
          ap->a = pr.val;
          ap->b = parseAssign();
          pr.val = ap;
        }
        p->props.push_back(pr);
        if (!match(','))
          break;
      }
      expect('}');
      return p;
    }
    Ast* id = mk(AstKind::Ident);
    id->str = lex.text;
    expect(T_ID);
    return id;
  }

  std::vector<Param> parseParamList() {
    std::vector<Param> ps;
    expect('(');
    while (lex.kind != ')' && lex.kind != T_EOF) {
      Param p;
      if (match(T_DOT3))
        p.isRest = true;
      if (lex.kind == '[' || lex.kind == '{') {
        p.pat = parsePattern();
        p.name = "";
      } else {
        p.name = lex.text;
        expect(T_ID);
      }
      if (!p.isRest && match('='))
        p.def = parseAssign();
      ps.push_back(std::move(p));
      if (p.isRest || !match(','))
        break;
    }
    expect(')');
    return ps;
  }

  Ast* parseBlock() {
    Ast* blk = mk(AstKind::Block);
    expect('{');
    while (lex.kind != '}' && lex.kind != T_EOF)
      blk->list.push_back(parseStmt());
    expect('}');
    return blk;
  }

  Ast* parseFunc(bool needName, bool isAsync = false) {
    Ast* fn = mk(AstKind::Func);
    fn->isAsync = isAsync;
    fn->isGen = match('*');
    if (lex.kind == T_ID) {
      fn->str = lex.text;
      lex.next();
    } else if (needName)
      err("expected function name");
    bool prevA = inAsync, prevG = inGen;
    inAsync = fn->isAsync;
    inGen = fn->isGen;
    fn->params = parseParamList();
    fn->a = parseBlock();
    inAsync = prevA;
    inGen = prevG;
    return fn;
  }

  Ast* parseClass(bool needName) {
    Ast* cl = mk(AstKind::Class);
    if (lex.kind == T_ID) {
      cl->str = lex.text;
      lex.next();
    } else if (needName)
      err("expected class name");
    if (match(T_EXTENDS))
      cl->a = parseUnary();
    expect('{');
    while (lex.kind != '}' && lex.kind != T_EOF) {
      if (match(';'))
        continue;
      bool isStatic = false;
      if (lex.kind == T_ID && lex.text == "static") {
        Lexer save = lex;
        lex.next();
        if (lex.kind != '(')
          isStatic = true;
        else
          lex = save;
      }
      bool mAsync = false;
      if (lex.kind == T_ID && lex.text == "async") {
        Lexer save = lex;
        lex.next();
        if (!lex.hadNewline && lex.kind != '(')
          mAsync = true;
        else
          lex = save;
      }
      bool mGen = match('*');
      u8 accKind = 0;
      if (!mAsync && !mGen && lex.kind == T_ID && (lex.text == "get" || lex.text == "set")) {
        Lexer save = lex;
        u8 ak = lex.text == "get" ? 1 : 2;
        lex.next();
        if (lex.kind != '(')
          accKind = ak;
        else
          lex = save;
      }
      Ast* keyExpr = nullptr;
      std::string mname;
      if (match('[')) {
        keyExpr = parseAssign();
        expect(']');
      } else {
        mname = eatPropName();
      }
      Ast* fn = mk(AstKind::Func);
      fn->isAsync = mAsync;
      fn->isGen = mGen;
      fn->str = cl->str.empty() ? (mname.empty() ? "<method>" : mname) : (cl->str + "." + (mname.empty() ? "<method>" : mname));
      bool prevA = inAsync, prevG = inGen;
      inAsync = mAsync;
      inGen = mGen;
      fn->params = parseParamList();
      fn->a = parseBlock();
      inAsync = prevA;
      inGen = prevG;
      cl->methods.push_back(MethodDef{mname, keyExpr, fn, isStatic, accKind});
    }
    expect('}');
    return cl;
  }

  Ast* parseVarDecl(bool eatS) {
    Ast* n = mk(AstKind::VarDecl);
    n->op = lex.kind;  // T_LET, T_CONST, T_VAR
    lex.next();
    do {
      VarItem vi;
      if (lex.kind == '[' || lex.kind == '{') {
        vi.pat = parsePattern();
      } else {
        vi.name = lex.text;
        expect(T_ID);
      }
      if (match('='))
        vi.init = parseAssign();
      n->vars.push_back(std::move(vi));
    } while (match(','));
    if (eatS)
      eatSemi();
    return n;
  }

  Ast* parseImport() {
    Ast* n = mk(AstKind::Import);
    if (lex.kind == T_STR) {
      n->str = lex.text;
      lex.next();
      eatSemi();
      return n;
    }
    if (lex.kind == T_ID) {
      n->imports.push_back(ImportSpec{"default", lex.text, true, false});
      lex.next();
      if (match(',')) {
        if (match('*')) {
          if (!(lex.kind == T_ID && lex.text == "as"))
            err("expected 'as'");
          lex.next();
          n->imports.push_back(ImportSpec{"*", lex.text, false, true});
          expect(T_ID);
        } else if (match('{')) {
          while (lex.kind != '}' && lex.kind != T_EOF) {
            std::string imp = eatPropName(), loc = imp;
            if (lex.kind == T_ID && lex.text == "as") {
              lex.next();
              loc = lex.text;
              expect(T_ID);
            }
            n->imports.push_back(ImportSpec{imp, loc, false, false});
            if (!match(','))
              break;
          }
          expect('}');
        }
      }
    } else if (match('*')) {
      if (!(lex.kind == T_ID && lex.text == "as"))
        err("expected 'as'");
      lex.next();
      n->imports.push_back(ImportSpec{"*", lex.text, false, true});
      expect(T_ID);
    } else if (match('{')) {
      while (lex.kind != '}' && lex.kind != T_EOF) {
        std::string imp = eatPropName(), loc = imp;
        if (lex.kind == T_ID && lex.text == "as") {
          lex.next();
          loc = lex.text;
          expect(T_ID);
        }
        n->imports.push_back(ImportSpec{imp, loc, false, false});
        if (!match(','))
          break;
      }
      expect('}');
    }
    if (!(lex.kind == T_ID && lex.text == "from"))
      err("expected 'from' in import");
    lex.next();
    if (lex.kind != T_STR)
      err("expected module path string");
    n->str = lex.text;
    lex.next();
    eatSemi();
    return n;
  }

  Ast* parseExport() {
    Ast* n = mk(AstKind::Export);
    if (match(T_DEFAULT)) {
      n->flag = true;  // default export
      if (match(T_FN))
        n->a = parseFunc(false, false);
      else if (lex.kind == T_ID && lex.text == "async") {
        Lexer save = lex;
        lex.next();
        if (!lex.hadNewline && match(T_FN))
          n->a = parseFunc(false, true);
        else {
          lex = save;
          n->a = parseAssign();
          eatSemi();
        }
      } else if (match(T_CLASS))
        n->a = parseClass(false);
      else {
        n->a = parseAssign();
        eatSemi();
      }
      return n;
    }
    if (match('{')) {
      while (lex.kind != '}' && lex.kind != T_EOF) {
        std::string loc = eatPropName(), exp = loc;
        if (lex.kind == T_ID && lex.text == "as") {
          lex.next();
          exp = eatPropName();
        }
        n->imports.push_back(ImportSpec{exp, loc, false, false});
        if (!match(','))
          break;
      }
      expect('}');
      eatSemi();
      return n;
    }
    if (lex.kind == T_LET || lex.kind == T_CONST || lex.kind == T_VAR) {
      n->a = parseVarDecl(true);
      return n;
    }
    if (match(T_FN)) {
      n->a = parseFunc(true, false);
      return n;
    }
    if (lex.kind == T_ID && lex.text == "async") {
      Lexer save = lex;
      lex.next();
      if (!lex.hadNewline && match(T_FN)) {
        n->a = parseFunc(true, true);
        return n;
      }
      lex = save;
    }
    if (match(T_CLASS)) {
      n->a = parseClass(true);
      return n;
    }
    err("unexpected export declaration");
  }

  Ast* parseStmt() {
    if (lex.kind == '{')
      return parseBlock();
    if (match(';'))
      return mk(AstKind::Block);
    if (match(T_IMPORT))
      return parseImport();
    if (match(T_EXPORT))
      return parseExport();
    if (lex.kind == T_LET || lex.kind == T_CONST || lex.kind == T_VAR)
      return parseVarDecl(true);
    if (match(T_FN))
      return parseFunc(true, false);
    if (lex.kind == T_ID && lex.text == "async") {
      Lexer save = lex;
      lex.next();
      if (!lex.hadNewline && match(T_FN))
        return parseFunc(true, true);
      lex = save;
    }
    if (match(T_CLASS))
      return parseClass(true);
    if (match(T_RET)) {
      Ast* n = mk(AstKind::Return);
      if (lex.kind != ';' && lex.kind != '}' && lex.kind != T_EOF && !lex.hadNewline)
        n->a = parseExpr();
      eatSemi();
      return n;
    }
    if (match(T_THROW)) {
      Ast* n = mk(AstKind::Throw);
      n->a = parseExpr();
      eatSemi();
      return n;
    }
    if (match(T_BREAK)) {
      Ast* n = mk(AstKind::Break);
      if (!lex.hadNewline && lex.kind == T_ID) {
        n->str = lex.text;
        lex.next();
      }
      eatSemi();
      return n;
    }
    if (match(T_CONT)) {
      Ast* n = mk(AstKind::Continue);
      if (!lex.hadNewline && lex.kind == T_ID) {
        n->str = lex.text;
        lex.next();
      }
      eatSemi();
      return n;
    }
    if (lex.kind == T_ID) {
      Lexer save = lex;
      std::string lbl = lex.text;
      lex.next();
      if (match(':')) {
        Ast* n = mk(AstKind::Labeled);
        n->str = std::move(lbl);
        n->a = parseStmt();
        return n;
      }
      lex = save;
    }
    if (match(T_IF)) {
      Ast* n = mk(AstKind::If);
      expect('(');
      n->a = parseExpr();
      expect(')');
      n->b = parseStmt();
      if (match(T_ELSE))
        n->c = parseStmt();
      return n;
    }
    if (match(T_WHILE)) {
      Ast* n = mk(AstKind::While);
      expect('(');
      n->a = parseExpr();
      expect(')');
      n->b = parseStmt();
      return n;
    }
    if (match(T_DO)) {
      Ast* n = mk(AstKind::DoWhile);
      n->b = parseStmt();
      expect(T_WHILE);
      expect('(');
      n->a = parseExpr();
      expect(')');
      eatSemi();
      return n;
    }
    if (match(T_FOR)) {
      expect('(');
      // Detect for..of / for..in (including destructuring patterns: for (const [k, v] of map)!)
      if (lex.kind == T_LET || lex.kind == T_CONST || lex.kind == T_VAR) {
        int declK = lex.kind;
        Lexer save = lex;
        lex.next();
        if (lex.kind == T_ID || lex.kind == '[' || lex.kind == '{') {
          Ast* pat = (lex.kind == '[' || lex.kind == '{') ? parsePattern() : nullptr;
          std::string vname;
          if (!pat) {
            vname = lex.text;
            lex.next();
          }
          if (lex.kind == T_OF || lex.kind == T_IN) {
            bool isOf = (lex.kind == T_OF);
            lex.next();
            Ast* n = mk(isOf ? AstKind::ForOf : AstKind::ForIn);
            n->op = declK;
            n->str = vname;
            n->c = pat;
            n->a = parseExpr();
            expect(')');
            n->b = parseStmt();
            return n;
          }
        }
        lex = save;
      } else if (lex.kind == T_ID) {
        Lexer save = lex;
        std::string vname = lex.text;
        lex.next();
        if (lex.kind == T_OF || lex.kind == T_IN) {
          bool isOf = (lex.kind == T_OF);
          lex.next();
          Ast* n = mk(isOf ? AstKind::ForOf : AstKind::ForIn);
          n->op = 0;
          n->str = vname;
          n->a = parseExpr();
          expect(')');
          n->b = parseStmt();
          return n;
        }
        lex = save;
      }
      Ast* n = mk(AstKind::For);
      if (lex.kind == T_LET || lex.kind == T_CONST || lex.kind == T_VAR)
        n->a = parseVarDecl(false);
      else if (lex.kind != ';')
        n->a = parseExpr();
      expect(';');
      if (lex.kind != ';')
        n->b = parseExpr();
      expect(';');
      if (lex.kind != ')')
        n->c = parseExpr();
      expect(')');
      n->d = parseStmt();
      return n;
    }
    if (match(T_SWITCH)) {
      Ast* n = mk(AstKind::Switch);
      expect('(');
      n->a = parseExpr();
      expect(')');
      expect('{');
      while (lex.kind != '}' && lex.kind != T_EOF) {
        Ast* cs = mk(AstKind::Case);
        if (match(T_CASE)) {
          cs->a = parseExpr();
          expect(':');
        } else if (match(T_DEFAULT)) {
          cs->flag = true;
          expect(':');
        } else
          err("expected case or default");
        while (lex.kind != T_CASE && lex.kind != T_DEFAULT && lex.kind != '}' && lex.kind != T_EOF)
          cs->list.push_back(parseStmt());
        n->list.push_back(cs);
      }
      expect('}');
      return n;
    }
    if (match(T_TRY)) {
      Ast* n = mk(AstKind::Try);
      n->a = parseBlock();
      if (match(T_CATCH)) {
        if (match('(')) {
          n->str = lex.text;
          expect(T_ID);
          expect(')');
        }
        n->b = parseBlock();
      }
      if (match(T_FINALLY))
        n->c = parseBlock();
      return n;
    }
    Ast* e = mk(AstKind::ExprStmt);
    e->a = parseExpr();
    eatSemi();
    return e;
  }

  Ast* parseExpr() {
    Ast* e = parseAssign();
    if (lex.kind != ',')
      return e;
    Ast* seq = mk(AstKind::Seq);
    seq->list.push_back(e);
    while (match(','))
      seq->list.push_back(parseAssign());
    return seq;
  }

  bool isArrowAhead() {
    Lexer s = lex;
    if (s.kind == T_ID) {
      s.next();
      return s.kind == T_ARROW;
    }
    if (s.kind != '(')
      return false;
    int depth = 0;
    while (s.kind != T_EOF) {
      if (s.kind == '(')
        depth++;
      else if (s.kind == ')') {
        if (--depth == 0) {
          s.next();
          return s.kind == T_ARROW;
        }
      }
      s.next();
    }
    return false;
  }

  Ast* parseArrow(bool isAsync = false) {
    Ast* fn = mk(AstKind::Func);
    fn->flag = true;  // isArrow
    fn->isAsync = isAsync;
    fn->str = "<arrow>";
    bool prevA = inAsync, prevG = inGen;
    inAsync = isAsync;
    inGen = false;
    if (lex.kind == T_ID) {
      fn->params.push_back(Param{lex.text, nullptr, nullptr, false});
      lex.next();
    } else
      fn->params = parseParamList();
    expect(T_ARROW);
    if (lex.kind == '{')
      fn->a = parseBlock();
    else {
      Ast* ret = mk(AstKind::Return);
      ret->a = parseAssign();
      Ast* blk = mk(AstKind::Block);
      blk->list.push_back(ret);
      fn->a = blk;
    }
    inAsync = prevA;
    inGen = prevG;
    return fn;
  }

  static bool isAssignOp(int k) {
    return k == '=' || (k >= T_PLUSEQ && k <= T_USHREQ);
  }

  Ast* parseAssign() {
    if (inGen && lex.kind == T_ID && lex.text == "yield") {
      lex.next();
      Ast* n = mk(AstKind::Yield);
      if (!lex.hadNewline && match('*')) {
        n->flag = true;  // yield*
        n->a = parseAssign();
      } else if (!lex.hadNewline && lex.kind != ';' && lex.kind != '}' && lex.kind != ')' &&
                 lex.kind != ']' && lex.kind != ',' && lex.kind != ':' && lex.kind != T_EOF) {
        n->a = parseAssign();
      }
      return n;
    }
    if (lex.kind == T_ID && lex.text == "async") {
      Lexer save = lex;
      lex.next();
      if (!lex.hadNewline && (lex.kind == '(' || lex.kind == T_ID) && isArrowAhead())
        return parseArrow(true);
      lex = save;
    }
    if ((lex.kind == '(' || lex.kind == T_ID) && isArrowAhead())
      return parseArrow(false);
    Ast* lhs = parseCond();
    if (isAssignOp(lex.kind)) {
      Ast* n = mk(AstKind::Assign);
      n->op = lex.kind;
      lex.next();
      n->a = lhs;
      n->b = parseAssign();
      return n;
    }
    return lhs;
  }

  Ast* parseCond() {
    Ast* c = parseBin(1);
    if (match('?')) {
      Ast* n = mk(AstKind::Ternary);
      n->a = c;
      n->b = parseAssign();
      expect(':');
      n->c = parseAssign();
      return n;
    }
    return c;
  }

  static int binPrec(int k, bool& rightAssoc) {
    rightAssoc = false;
    switch (k) {
    case T_NULLISH: return 1;
    case T_OROR: return 2;
    case T_ANDAND: return 3;
    case '|': return 4;
    case '^': return 5;
    case '&': return 6;
    case T_EQ:
    case T_NE:
    case T_SEQ:
    case T_SNE: return 7;
    case '<':
    case T_LE:
    case '>':
    case T_GE:
    case T_INSTANCEOF:
    case T_IN: return 8;
    case T_SHL:
    case T_SHR:
    case T_USHR: return 9;
    case '+':
    case '-': return 10;
    case '*':
    case '/':
    case '%': return 11;
    case T_POW: rightAssoc = true; return 12;
    default: return 0;
    }
  }

  Ast* parseBin(int minP) {
    Ast* lhs = parseUnary();
    for (;;) {
      bool ra = false;
      int k = lex.kind, p = binPrec(k, ra);
      if (p < minP)
        break;
      lex.next();
      Ast* rhs = parseBin(ra ? p : p + 1);
      Ast* n = mk((k == T_OROR || k == T_ANDAND || k == T_NULLISH) ? AstKind::Logical : AstKind::Binary);
      n->op = k;
      n->a = lhs;
      n->b = rhs;
      lhs = n;
    }
    return lhs;
  }

  Ast* parseUnary() {
    int k = lex.kind;
    if (inAsync && k == T_ID && lex.text == "await") {
      lex.next();
      Ast* n = mk(AstKind::Await);
      n->a = parseUnary();
      return n;
    }
    if (k == '-' || k == '+' || k == '!' || k == '~' || k == T_TYPEOF || k == T_DELETE || k == T_VOID) {
      lex.next();
      Ast* n = mk(AstKind::Unary);
      n->op = k;
      n->a = parseUnary();
      return n;
    }
    if (k == T_INC || k == T_DEC) {
      lex.next();
      Ast* n = mk(AstKind::Update);
      n->op = k;
      n->flag = true;  // prefix
      n->a = parseUnary();
      return n;
    }
    return parsePostfix();
  }

  void parseArgList(std::vector<Ast*>& out) {
    expect('(');
    while (lex.kind != ')' && lex.kind != T_EOF) {
      if (match(T_DOT3)) {
        Ast* sp = mk(AstKind::Spread);
        sp->a = parseAssign();
        out.push_back(sp);
      } else
        out.push_back(parseAssign());
      if (!match(','))
        break;
    }
    expect(')');
  }

  Ast* parseNew() {
    expect(T_NEW);
    Ast* callee = (lex.kind == T_NEW) ? parseNew() : parsePrimary();
    while (lex.kind == '.' || lex.kind == '[') {
      if (match('.')) {
        Ast* m = mk(AstKind::Member);
        m->a = callee;
        m->str = eatPropName();
        callee = m;
      } else {
        lex.next();
        Ast* idx = mk(AstKind::Index);
        idx->a = callee;
        idx->b = parseExpr();
        expect(']');
        callee = idx;
      }
    }
    Ast* n = mk(AstKind::New);
    n->a = callee;
    if (lex.kind == '(')
      parseArgList(n->list);
    return n;
  }

  Ast* parsePostfix() {
    Ast* e = (lex.kind == T_NEW) ? parseNew() : parsePrimary();
    for (;;)
      if (match(T_QDOT)) {
        if (match('[')) {
          Ast* idx = mk(AstKind::Index);
          idx->flag = true;
          idx->a = e;
          idx->b = parseExpr();
          expect(']');
          e = idx;
        } else if (lex.kind == '(') {
          Ast* c = mk(AstKind::Call);
          c->flag = true;
          c->a = e;
          parseArgList(c->list);
          e = c;
        } else {
          Ast* m = mk(AstKind::Member);
          m->flag = true;
          m->a = e;
          m->str = eatPropName();
          e = m;
        }
      } else if (match('.')) {
        Ast* m = mk(AstKind::Member);
        m->a = e;
        m->str = eatPropName();
        e = m;
      } else if (match('[')) {
        Ast* idx = mk(AstKind::Index);
        idx->a = e;
        idx->b = parseExpr();
        expect(']');
        e = idx;
      } else if (lex.kind == '(') {
        Ast* c = mk(AstKind::Call);
        c->a = e;
        parseArgList(c->list);
        e = c;
      } else if ((lex.kind == T_INC || lex.kind == T_DEC) && !lex.hadNewline) {
        Ast* u = mk(AstKind::Update);
        u->op = lex.kind;
        u->flag = false;  // postfix
        u->a = e;
        lex.next();
        e = u;
      } else
        break;
    return e;
  }

  Ast* parsePrimary() {
    int k = lex.kind;
    if (k == T_NUM) {
      Ast* n = mk(AstKind::Num);
      n->num = lex.num;
      lex.next();
      return n;
    }
    if (k == T_BIGINT) {
      Ast* n = mk(AstKind::BigInt);
      n->str = lex.text;
      lex.next();
      return n;
    }
    if (k == T_STR) {
      Ast* n = mk(AstKind::Str);
      n->str = lex.text;
      lex.next();
      return n;
    }
    if (k == T_REGEX) {
      Ast* n = mk(AstKind::Regex);
      n->str = lex.text;
      n->str2 = lex.flagsStr;
      lex.next();
      return n;
    }
    if (k == T_TPL_FULL) {
      Ast* n = mk(AstKind::Str);
      n->str = lex.text;
      lex.next();
      return n;
    }
    if (k == T_TPL_HEAD) {
      Ast* n = mk(AstKind::Template);
      n->strList.push_back(lex.text);
      lex.next();
      for (;;) {
        n->list.push_back(parseExpr());
        if (lex.kind != '}')
          err("expected '}' in template literal");
        int tk = lex.scanTemplateTail();
        n->strList.push_back(lex.text);
        lex.next();
        if (tk == T_TPL_TAIL)
          break;
      }
      return n;
    }
    if (k == T_TRUE || k == T_FALSE) {
      Ast* n = mk(AstKind::Bool);
      n->flag = (k == T_TRUE);
      lex.next();
      return n;
    }
    if (match(T_NULL))
      return mk(AstKind::Null);
    if (match(T_UNDEF))
      return mk(AstKind::Undef);
    if (match(T_THIS))
      return mk(AstKind::This);
    if (match(T_SUPER))
      return mk(AstKind::Super);
    if (match(T_FN))
      return parseFunc(false, false);
    if (k == T_ID && lex.text == "async") {
      Lexer save = lex;
      lex.next();
      if (!lex.hadNewline && match(T_FN))
        return parseFunc(false, true);
      lex = save;
    }
    if (match(T_CLASS))
      return parseClass(false);
    if (k == T_ID) {
      Ast* n = mk(AstKind::Ident);
      n->str = lex.text;
      lex.next();
      return n;
    }
    if (match('(')) {
      Ast* e = parseExpr();
      expect(')');
      return e;
    }
    if (match('[')) {
      Ast* a = mk(AstKind::ArrLit);
      while (lex.kind != ']' && lex.kind != T_EOF) {
        if (lex.kind == ',') {
          a->list.push_back(nullptr);
          lex.next();
          continue;
        }
        if (match(T_DOT3)) {
          Ast* sp = mk(AstKind::Spread);
          sp->a = parseAssign();
          a->list.push_back(sp);
        } else
          a->list.push_back(parseAssign());
        if (!match(','))
          break;
      }
      expect(']');
      return a;
    }
    if (match('{')) {
      Ast* o = mk(AstKind::ObjLit);
      while (lex.kind != '}' && lex.kind != T_EOF) {
        ObjProp p;
        if (match(T_DOT3)) {
          p.isSpread = true;
          p.val = parseAssign();
          o->props.push_back(p);
          if (!match(','))
            break;
          continue;
        }
        bool mAsync = false, mGen = false;
        if (lex.kind == T_ID && lex.text == "async") {
          Lexer save = lex;
          lex.next();
          if (!lex.hadNewline && lex.kind != ':' && lex.kind != ',' && lex.kind != '}' && lex.kind != '(')
            mAsync = true;
          else
            lex = save;
        }
        if (match('*'))
          mGen = true;
        if (!mAsync && !mGen && lex.kind == T_ID && (lex.text == "get" || lex.text == "set")) {
          Lexer save = lex;
          u8 ak = lex.text == "get" ? 1 : 2;
          lex.next();
          if (lex.kind != ':' && lex.kind != ',' && lex.kind != '}' && lex.kind != '(') {
            p.accKind = ak;
            p.key = eatPropName();
            Ast* fn = mk(AstKind::Func);
            fn->str = p.key;
            bool prevA = inAsync, prevG = inGen;
            inAsync = false;
            inGen = false;
            fn->params = parseParamList();
            fn->a = parseBlock();
            inAsync = prevA;
            inGen = prevG;
            p.val = fn;
            o->props.push_back(p);
            if (!match(','))
              break;
            continue;
          }
          lex = save;
        }
        if (match('[')) {
          p.keyExpr = parseAssign();
          expect(']');
          if (lex.kind == '(') {
            Ast* fn = mk(AstKind::Func);
            fn->isAsync = mAsync;
            fn->isGen = mGen;
            fn->str = "<method>";
            bool prevA = inAsync, prevG = inGen;
            inAsync = mAsync;
            inGen = mGen;
            fn->params = parseParamList();
            fn->a = parseBlock();
            inAsync = prevA;
            inGen = prevG;
            p.val = fn;
          } else {
            expect(':');
            p.val = parseAssign();
          }
        } else {
          p.key = eatPropName();
          if (lex.kind == '(') {
            Ast* fn = mk(AstKind::Func);
            fn->isAsync = mAsync;
            fn->isGen = mGen;
            fn->str = p.key;
            bool prevA = inAsync, prevG = inGen;
            inAsync = mAsync;
            inGen = mGen;
            fn->params = parseParamList();
            fn->a = parseBlock();
            inAsync = prevA;
            inGen = prevG;
            p.val = fn;
          } else if (match(':')) {
            p.val = parseAssign();
          } else if (match('=')) {
            Ast* ap = mk(AstKind::AssignPat);
            Ast* id = mk(AstKind::Ident);
            id->str = p.key;
            ap->a = id;
            ap->b = parseAssign();
            p.val = ap;
          } else {
            Ast* id = mk(AstKind::Ident);
            id->str = p.key;
            p.val = id;
          }
        }
        o->props.push_back(p);
        if (!match(','))
          break;
      }
      expect('}');
      return o;
    }
    err("unexpected expression");
  }
};

// --- Bytecode Compiler (AST -> JSProto with Lexical Closures, Classes & Loop Hints) ---

struct Compiler {
  JSRuntime& rt;
  struct LoopCtx {
    bool isSwitch = false;
    bool isBlock = false;
    u32 tryDepth = 0;
    size_t finDepth = 0;
    std::vector<std::string> labels;
    std::vector<u32> breaks, conts;
  };
  struct FnCtx {
    FnCtx* parent = nullptr;
    JSProto* proto = nullptr;
    bool isGlobal = false, isArrow = false;
    u32 thisCellSlot = UINT32_MAX;
    u32 evalResSlot = UINT32_MAX;
    std::vector<std::unordered_map<std::string, u32>> scopes;
    std::vector<bool> localCaptured;
    std::unordered_map<std::string, u32> upvalMap;
    std::unordered_set<std::string> capturedNames;
    std::vector<LoopCtx> loops;
    std::vector<std::string> pendingLabels;
    std::vector<const Ast*> activeFinallies;
    u32 tryDepth = 0;
  };
  FnCtx* fc = nullptr;

  explicit Compiler(JSRuntime& r) : rt(r) {}

  JSProto* newProto(const std::string& name) {
    rt.protos.push_back(std::make_unique<JSProto>());
    JSProto* p = rt.protos.back().get();
    p->name = name;
    p->id = (u32)rt.protos.size() - 1;
    return p;
  }
  u32 curPc() const { return (u32)fc->proto->code.size(); }
  u32 emit(BcOp op, u32 imm = 0, u32 aux = 0) {
    fc->proto->code.push_back(BcInst{op, imm, aux});
    return curPc() - 1;
  }
  void patch(u32 pc, u32 tgt) { fc->proto->code[pc].imm = tgt; }
  u32 emitNum(double d) {
    fc->proto->nums.push_back(d);
    return emit(BcOp::PushNum, (u32)fc->proto->nums.size() - 1);
  }
  u32 emitVal(JSVal v) {
    fc->proto->vals.push_back(v);
    return emit(BcOp::PushVal, (u32)fc->proto->vals.size() - 1);
  }
  u32 addPropIC(u32 pid) {
    u32 idx = (u32)fc->proto->propICs.size();
    PropIC ic;
    ic.propId = pid;
    fc->proto->propICs.push_back(ic);
    return idx;
  }
  u32 addElemIC() {
    u32 idx = (u32)fc->proto->elemICs.size();
    fc->proto->elemICs.push_back(ElemIC{IC_UNINIT});
    return idx;
  }
  u32 addCallIC() {
    u32 idx = (u32)fc->proto->callICs.size();
    fc->proto->callICs.push_back(CallIC{});
    return idx;
  }
  u32 allocLocal(const std::string& name = "", bool captured = false) {
    u32 s = fc->proto->nlocals++;
    fc->localCaptured.push_back(captured);
    if (!name.empty() && !fc->scopes.empty())
      fc->scopes.back()[name] = s;
    return s;
  }

  // Pre-scan AST inside a function to find names referenced by any nested function/arrow/class.
  static void collectRefs(const Ast* n, std::unordered_set<std::string>& refs, bool inInner) {
    if (!n)
      return;
    if (n->kind == AstKind::Ident && inInner)
      refs.insert(n->str);
    if (n->kind == AstKind::This && inInner)
      refs.insert("<this>");
    if (n->kind == AstKind::Func) {
      if (!n->str.empty() && inInner)
        refs.insert(n->str);
      for (const auto& p : n->params) {
        collectRefs(p.pat, refs, true);
        collectRefs(p.def, refs, true);
      }
      collectRefs(n->a, refs, true);
      return;
    }
    if (n->kind == AstKind::Class) {
      collectRefs(n->a, refs, inInner);
      for (const auto& m : n->methods) {
        collectRefs(m.keyExpr, refs, inInner);
        collectRefs(m.fn, refs, true);
      }
      return;
    }
    collectRefs(n->a, refs, inInner);
    collectRefs(n->b, refs, inInner);
    collectRefs(n->c, refs, inInner);
    collectRefs(n->d, refs, inInner);
    for (const Ast* ch : n->list)
      collectRefs(ch, refs, inInner);
    for (const auto& p : n->props) {
      collectRefs(p.keyExpr, refs, inInner);
      collectRefs(p.val, refs, inInner);
    }
    for (const auto& v : n->vars) {
      collectRefs(v.pat, refs, inInner);
      collectRefs(v.init, refs, inInner);
    }
  }

  enum class VarKind { Local,
                       Cell,
                       Upval,
                       Global };
  struct VarRef {
    VarKind kind;
    u32 idx;
  };

  int findLocalIn(FnCtx* ctx, const std::string& name) {
    for (int i = (int)ctx->scopes.size() - 1; i >= 0; i--)
      if (auto it = ctx->scopes[(size_t)i].find(name); it != ctx->scopes[(size_t)i].end())
        return (int)it->second;
    return -1;
  }

  int resolveUpvalIn(FnCtx* ctx, const std::string& name) {
    if (!ctx->parent || ctx->parent->isGlobal)
      return -1;
    if (auto it = ctx->upvalMap.find(name); it != ctx->upvalMap.end())
      return (int)it->second;
    int pLoc = findLocalIn(ctx->parent, name);
    if (pLoc >= 0) {
      u32 idx = (u32)ctx->proto->upvalDescs.size();
      ctx->proto->upvalDescs.push_back(UpvalDesc{true, (u32)pLoc});
      ctx->upvalMap[name] = idx;
      return (int)idx;
    }
    int pUv = resolveUpvalIn(ctx->parent, name);
    if (pUv >= 0) {
      u32 idx = (u32)ctx->proto->upvalDescs.size();
      ctx->proto->upvalDescs.push_back(UpvalDesc{false, (u32)pUv});
      ctx->upvalMap[name] = idx;
      return (int)idx;
    }
    return -1;
  }

  VarRef resolveVar(const std::string& name) {
    if (name == "BigInt")
      rt.hasAnyBigInt = true;
    if (!fc->isGlobal) {
      int loc = findLocalIn(fc, name);
      if (loc >= 0)
        return {fc->localCaptured[(size_t)loc] ? VarKind::Cell : VarKind::Local, (u32)loc};
      int uv = resolveUpvalIn(fc, name);
      if (uv >= 0)
        return {VarKind::Upval, (u32)uv};
    }
    return {VarKind::Global, rt.internGlobal(name)};
  }

  void emitLoadVar(const VarRef& r) {
    if (r.kind == VarKind::Local)
      emit(BcOp::LoadLocal, r.idx);
    else if (r.kind == VarKind::Cell)
      emit(BcOp::LoadCell, r.idx);
    else if (r.kind == VarKind::Upval)
      emit(BcOp::LoadUpval, r.idx);
    else
      emit(BcOp::LoadGlobal, r.idx);
  }
  void emitStoreVar(const VarRef& r) {
    if (r.kind == VarKind::Local)
      emit(BcOp::StoreLocal, r.idx);
    else if (r.kind == VarKind::Cell)
      emit(BcOp::StoreCell, r.idx);
    else if (r.kind == VarKind::Upval)
      emit(BcOp::StoreUpval, r.idx);
    else {
      if (r.idx < rt.globalConst.size())
        rt.globalConst[r.idx] = 2;
      emit(BcOp::StoreGlobal, r.idx);
    }
  }

  void hoistBlockDecls(const Ast* blk) {
    if (!blk || blk->kind != AstKind::Block)
      return;
    auto isHoistedFn = [](const Ast* s) -> const Ast* {
      if (s->kind == AstKind::Func && !s->str.empty())
        return s;
      if (s->kind == AstKind::Export && !s->flag && s->a && s->a->kind == AstKind::Func && !s->a->str.empty())
        return s->a;
      return nullptr;
    };
    for (const Ast* s : blk->list) {
      if (const Ast* fn = isHoistedFn(s)) {
        if (fc->isGlobal)
          rt.internGlobal(fn->str);
        else if (findLocalIn(fc, fn->str) < 0) {
          bool cap = fc->capturedNames.count(fn->str) != 0;
          u32 slot = allocLocal(fn->str, cap);
          if (cap)
            emit(BcOp::AllocUpval, slot);
        }
      }
    }
    // Emit hoisted function declarations first so mutual recursion & forward calls work
    for (const Ast* s : blk->list) {
      if (const Ast* fn = isHoistedFn(s)) {
        compileFuncExpr(fn);
        if (fc->isGlobal) {
          u32 gid = rt.internGlobal(fn->str);
          if (fc->loops.empty() && fc->scopes.empty() && rt.globalConst[gid] == 0)
            rt.globalConst[gid] = 1;
          else
            rt.globalConst[gid] = 2;
          emit(BcOp::StoreGlobal, gid);
        } else {
          emitStoreVar(resolveVar(fn->str));
        }
        if (s->kind == AstKind::Export) {
          emitLoadVar(resolveVar("exports"));
          emit(BcOp::Swap);
          emit(BcOp::SetProp, addPropIC(rt.internProp(fn->str)));
          emit(BcOp::Pop);
        } else {
          emit(BcOp::Pop);
        }
      }
    }
  }

  JSProto* compileProgram(const Ast* prog, bool returnLastExpr = false) {
    JSProto* mainP = newProto("__main__");
    FnCtx root;
    root.proto = mainP;
    root.isGlobal = true;
    fc = &root;
    if (returnLastExpr) {
      root.evalResSlot = allocLocal();
      emitVal(JS_UNDEF);
      emit(BcOp::StoreLocal, root.evalResSlot);
      emit(BcOp::Pop);
    }
    hoistBlockDecls(prog);
    for (const Ast* s : prog->list) {
      bool wasHoisted = (s->kind == AstKind::Func && !s->str.empty()) ||
                        (s->kind == AstKind::Export && !s->flag && s->a && s->a->kind == AstKind::Func && !s->a->str.empty());
      if (!wasHoisted)
        compileStmt(s);
    }
    if (returnLastExpr)
      emit(BcOp::LoadLocal, root.evalResSlot);
    else
      emitVal(JS_UNDEF);
    emit(BcOp::Ret);
    fc = nullptr;
    return mainP;
  }

  JSProto* compileFuncBody(const Ast* fnAst, bool isCtor = false) {
    std::string nm = fnAst->str.empty() ? "<anon>" : fnAst->str;
    JSProto* p = newProto(nm);
    p->isArrow = fnAst->flag;
    p->isCtor = isCtor;
    p->isAsync = fnAst->isAsync;
    p->isGen = fnAst->isGen;
    FnCtx ctx;
    ctx.parent = fc;
    ctx.proto = p;
    ctx.isGlobal = false;
    ctx.isArrow = fnAst->flag;
    ctx.scopes.emplace_back();
    for (const auto& par : fnAst->params) {
      collectRefs(par.pat, ctx.capturedNames, false);
      collectRefs(par.def, ctx.capturedNames, false);
    }
    collectRefs(fnAst->a, ctx.capturedNames, false);

    FnCtx* saved = fc;
    fc = &ctx;
    // Allocate parameter locals
    u32 nfixed = 0;
    for (const auto& par : fnAst->params) {
      if (par.isRest) {
        p->hasRest = true;
        break;
      }
      nfixed++;
    }
    p->nparams = nfixed;
    std::vector<std::pair<u32, bool>> paramSlots;
    for (size_t i = 0; i < fnAst->params.size(); i++) {
      bool cap = !fnAst->params[i].pat && ctx.capturedNames.count(fnAst->params[i].name) != 0;
      u32 s = allocLocal(fnAst->params[i].pat ? "" : fnAst->params[i].name, cap);
      paramSlots.push_back({s, cap});
    }
    // Box captured `this` if an inner arrow function references `this`
    if (!ctx.isArrow && ctx.capturedNames.count("<this>")) {
      ctx.thisCellSlot = allocLocal("<this>", true);
      emit(BcOp::AllocUpval, ctx.thisCellSlot);
      emit(BcOp::PushThis);
      emit(BcOp::StoreCell, ctx.thisCellSlot);
      emit(BcOp::Pop);
    }
    // Collect rest parameter if present
    if (p->hasRest) {
      u32 rs = paramSlots.back().first;
      bool rcap = paramSlots.back().second;
      if (rcap) {
        u32 tmp = allocLocal();
        emit(BcOp::CollectRest, nfixed, tmp);
        emit(BcOp::AllocUpval, rs);
        emit(BcOp::LoadLocal, tmp);
        emit(BcOp::StoreCell, rs);
        emit(BcOp::Pop);
      } else
        emit(BcOp::CollectRest, nfixed, rs);
      if (fnAst->params.back().pat) {
        emit(BcOp::LoadLocal, rs);
        compilePatBind(fnAst->params.back().pat, true, T_LET);
      }
    }
    // Box captured fixed params, evaluate default values, and bind destructuring params
    for (u32 i = 0; i < nfixed; i++) {
      u32 s = paramSlots[i].first;
      bool cap = paramSlots[i].second;
      if (fnAst->params[i].def) {
        emit(BcOp::LoadLocal, s);
        emitVal(JS_UNDEF);
        emit(BcOp::BinOp, B_SEQ);
        u32 jf = emit(BcOp::JmpFalse);
        compileExpr(fnAst->params[i].def);
        emit(BcOp::StoreLocal, s);
        emit(BcOp::Pop);
        patch(jf, curPc());
      }
      if (fnAst->params[i].pat) {
        emit(BcOp::LoadLocal, s);
        compilePatBind(fnAst->params[i].pat, true, T_LET);
      } else if (cap) {
        u32 tmp = allocLocal();
        emit(BcOp::LoadLocal, s);
        emit(BcOp::StoreLocal, tmp);
        emit(BcOp::Pop);
        emit(BcOp::AllocUpval, s);
        emit(BcOp::LoadLocal, tmp);
        emit(BcOp::StoreCell, s);
        emit(BcOp::Pop);
      }
    }
    // Compile body
    if (fnAst->a && fnAst->a->kind == AstKind::Block) {
      hoistBlockDecls(fnAst->a);
      for (const Ast* s : fnAst->a->list)
        if (s->kind != AstKind::Func)
          compileStmt(s);
    } else if (fnAst->a)
      compileStmt(fnAst->a);
    emitVal(JS_UNDEF);
    emit(BcOp::Ret);
    fc = saved;
    return p;
  }

  void compileFuncExpr(const Ast* fnAst, bool isCtor = false) {
    JSProto* sub = compileFuncBody(fnAst, isCtor);
    u32 idx = (u32)fc->proto->subProtos.size();
    fc->proto->subProtos.push_back(sub);
    emit(BcOp::Closure, idx);
  }

  void compileClass(const Ast* cl, bool asExpr) {
    const Ast* ctorAst = nullptr;
    for (const auto& m : cl->methods)
      if (!m.isStatic && m.name == "constructor")
        ctorAst = m.fn;
    Ast synthCtor;
    Ast synthBlk;
    if (!ctorAst) {
      synthCtor.kind = AstKind::Func;
      synthCtor.str = cl->str.empty() ? "<ctor>" : cl->str;
      synthBlk.kind = AstKind::Block;
      if (cl->a) {
        // Synthetic super(...args)
        synthCtor.params.push_back(Param{"__args", nullptr, nullptr, true});
        Ast sup, call, sp, id, es;
        sup.kind = AstKind::Super;
        id.kind = AstKind::Ident;
        id.str = "__args";
        sp.kind = AstKind::Spread;
        sp.a = &id;
        call.kind = AstKind::Call;
        call.a = &sup;
        call.list.push_back(&sp);
        es.kind = AstKind::ExprStmt;
        es.a = &call;
        synthBlk.list.push_back(&es);
        synthCtor.a = &synthBlk;
        compileFuncExpr(&synthCtor, true);
      } else {
        synthCtor.a = &synthBlk;
        compileFuncExpr(&synthCtor, true);
      }
    } else
      compileFuncExpr(ctorAst, true);
    // Stack: [ctor]
    emit(BcOp::Dup);
    if (cl->a)
      compileExpr(cl->a);
    else
      emitVal(JS_UNDEF);
    emit(BcOp::SetClassProto);  // Stack: [ctor, protoObj]
    for (const auto& m : cl->methods) {
      if (!m.isStatic && !m.keyExpr && m.name == "constructor")
        continue;
      if (m.isStatic) {
        // Set on ctor (second from top)
        u32 tmpP = allocLocal();
        emit(BcOp::StoreLocal, tmpP);
        emit(BcOp::Pop);  // [ctor]
        emit(BcOp::Dup);
        if (m.keyExpr) {
          compileExpr(m.keyExpr);
          compileFuncExpr(m.fn);
          emit(BcOp::SetElem, addElemIC());
        } else {
          compileFuncExpr(m.fn);
          if (m.accKind != 0)
            emit(BcOp::DefAccessor, rt.internProp(m.name), m.accKind == 2 ? 1u : 0u);
          else
            emit(BcOp::SetProp, addPropIC(rt.internProp(m.name)));
        }
        emit(BcOp::Pop);
        emit(BcOp::LoadLocal, tmpP);
      } else {
        emit(BcOp::Dup);
        if (m.keyExpr) {
          compileExpr(m.keyExpr);
          compileFuncExpr(m.fn);
          emit(BcOp::SetElem, addElemIC());
        } else {
          compileFuncExpr(m.fn);
          if (m.accKind != 0)
            emit(BcOp::DefAccessor, rt.internProp(m.name), m.accKind == 2 ? 1u : 0u);
          else
            emit(BcOp::SetProp, addPropIC(rt.internProp(m.name)));
        }
        emit(BcOp::Pop);
      }
    }
    emit(BcOp::Pop);  // pop protoObj, leaving [ctor]
    if (!asExpr && !cl->str.empty()) {
      if (fc->isGlobal) {
        u32 gid = rt.internGlobal(cl->str);
        if (fc->loops.empty() && fc->scopes.empty() && rt.globalConst[gid] == 0)
          rt.globalConst[gid] = 1;
        else
          rt.globalConst[gid] = 2;
        emit(BcOp::StoreGlobal, gid);
      } else {
        bool cap = fc->capturedNames.count(cl->str) != 0;
        u32 s = allocLocal(cl->str, cap);
        if (cap) {
          u32 tmp = allocLocal();
          emit(BcOp::StoreLocal, tmp);
          emit(BcOp::Pop);
          emit(BcOp::AllocUpval, s);
          emit(BcOp::LoadLocal, tmp);
          emit(BcOp::StoreCell, s);
        } else
          emit(BcOp::StoreLocal, s);
      }
      emit(BcOp::Pop);
    }
  }

  void runActiveFinallies(size_t downTo) {
    for (size_t i = fc->activeFinallies.size(); i > downTo; i--) {
      const Ast* fin = fc->activeFinallies[i - 1];
      auto saved = std::move(fc->activeFinallies);
      fc->activeFinallies.assign(saved.begin(), saved.begin() + (ptrdiff_t)(i - 1));
      compileStmt(fin);
      fc->activeFinallies = std::move(saved);
    }
  }

  void emitBindName(const std::string& name, bool isDecl, int declOp) {
    if (!isDecl) {
      emitStoreVar(resolveVar(name));
      emit(BcOp::Pop);
      return;
    }
    if (fc->isGlobal) {
      u32 gid = rt.internGlobal(name);
      if (declOp == T_CONST && fc->loops.empty() && fc->scopes.empty() && rt.globalConst[gid] == 0)
        rt.globalConst[gid] = 1;
      else
        rt.globalConst[gid] = 2;
      emit(BcOp::StoreGlobal, gid);
      emit(BcOp::Pop);
      return;
    }
    bool isVar = (declOp == T_VAR);
    bool cap = fc->capturedNames.count(name) != 0;
    u32 slot = 0;
    if (isVar && !fc->scopes.empty()) {
      auto it = fc->scopes[0].find(name);
      if (it != fc->scopes[0].end()) {
        slot = it->second;
        cap = fc->localCaptured[slot];
      } else {
        slot = fc->proto->nlocals++;
        fc->localCaptured.push_back(cap);
        fc->scopes[0][name] = slot;
        if (cap)
          emit(BcOp::AllocUpval, slot);
      }
    } else {
      slot = allocLocal(name, cap);
      if (cap)
        emit(BcOp::AllocUpval, slot);
    }
    emit(cap ? BcOp::StoreCell : BcOp::StoreLocal, slot);
    emit(BcOp::Pop);
  }

  // Pops top-of-stack value and binds it into a destructuring pattern or assignment target.
  void compilePatBind(const Ast* pat, bool isDecl, int declOp) {
    if (!pat) {
      emit(BcOp::Pop);
      return;
    }
    if (pat->kind == AstKind::Ident) {
      emitBindName(pat->str, isDecl, declOp);
      return;
    }
    if (pat->kind == AstKind::AssignPat || (!isDecl && pat->kind == AstKind::Assign && pat->op == '=')) {
      emit(BcOp::Dup);
      emitVal(JS_UNDEF);
      emit(BcOp::BinOp, B_SEQ);
      u32 jf = emit(BcOp::JmpFalse);
      emit(BcOp::Pop);
      compileExpr(pat->b);
      patch(jf, curPc());
      compilePatBind(pat->a, isDecl, declOp);
      return;
    }
    if (!isDecl && pat->kind == AstKind::Member) {
      u32 valS = allocLocal();
      emit(BcOp::StoreLocal, valS);
      emit(BcOp::Pop);
      compileExpr(pat->a);
      emit(BcOp::LoadLocal, valS);
      emit(BcOp::SetProp, addPropIC(rt.internProp(pat->str)));
      emit(BcOp::Pop);
      return;
    }
    if (!isDecl && pat->kind == AstKind::Index) {
      u32 valS = allocLocal();
      emit(BcOp::StoreLocal, valS);
      emit(BcOp::Pop);
      compileExpr(pat->a);
      compileExpr(pat->b);
      emit(BcOp::LoadLocal, valS);
      emit(BcOp::SetElem, addElemIC());
      emit(BcOp::Pop);
      return;
    }
    if (pat->kind == AstKind::ArrPat || pat->kind == AstKind::ArrLit) {
      emit(BcOp::IterStart);
      u32 srcS = allocLocal(), lenS = allocLocal();
      emit(BcOp::StoreLocal, srcS);
      emit(BcOp::IterLen);
      emit(BcOp::StoreLocal, lenS);
      emit(BcOp::Pop);
      for (size_t i = 0; i < pat->list.size(); i++) {
        const Ast* el = pat->list[i];
        if (!el) {
          // Still advance lazy iterator if lenS < 0!
          emit(BcOp::LoadLocal, lenS);
          emitNum(0.0);
          emit(BcOp::BinOp, B_LT);
          u32 jSkip = emit(BcOp::JmpFalse);
          emit(BcOp::LoadLocal, srcS);
          emit(BcOp::Dup);
          emit(BcOp::GetProp, addPropIC(rt.propNext));
          emit(BcOp::CallMethod, addCallIC(), 0);
          emit(BcOp::Pop);
          patch(jSkip, curPc());
          continue;
        }
        if (el->kind == AstKind::RestPat || el->kind == AstKind::Spread) {
          emit(BcOp::LoadLocal, lenS);
          emitNum(0.0);
          emit(BcOp::BinOp, B_LT);
          u32 jIdxRest = emit(BcOp::JmpFalse);
          // Drain remaining iterator elements into array
          u32 arrS = allocLocal(), stepS = allocLocal();
          emit(BcOp::NewArr, 0);
          emit(BcOp::StoreLocal, arrS);
          emit(BcOp::Pop);
          u32 lHdr = curPc();
          emit(BcOp::LoadLocal, srcS);
          emit(BcOp::Dup);
          emit(BcOp::GetProp, addPropIC(rt.propNext));
          emit(BcOp::CallMethod, addCallIC(), 0);
          emit(BcOp::StoreLocal, stepS);
          emit(BcOp::GetProp, addPropIC(rt.propDone));
          u32 jDone = emit(BcOp::JmpTrue);
          emit(BcOp::LoadLocal, arrS);
          emit(BcOp::LoadLocal, stepS);
          emit(BcOp::GetProp, addPropIC(rt.propValue));
          emit(BcOp::ArrPush);
          emit(BcOp::Pop);
          emit(BcOp::Jmp, lHdr);
          patch(jDone, curPc());
          emit(BcOp::LoadLocal, arrS);
          u32 jEndRest = emit(BcOp::Jmp);
          patch(jIdxRest, curPc());
          emit(BcOp::LoadLocal, srcS);
          emit(BcOp::SliceRest, (u32)i);
          patch(jEndRest, curPc());
          compilePatBind(el->a, isDecl, declOp);
          break;
        }
        emit(BcOp::LoadLocal, lenS);
        emitNum(0.0);
        emit(BcOp::BinOp, B_LT);
        u32 jIdxEl = emit(BcOp::JmpFalse);
        emit(BcOp::LoadLocal, srcS);
        emit(BcOp::Dup);
        emit(BcOp::GetProp, addPropIC(rt.propNext));
        emit(BcOp::CallMethod, addCallIC(), 0);
        emit(BcOp::GetProp, addPropIC(rt.propValue));
        u32 jEndEl = emit(BcOp::Jmp);
        patch(jIdxEl, curPc());
        emit(BcOp::LoadLocal, srcS);
        emitNum((double)i);
        emit(BcOp::GetElem, addElemIC());
        patch(jEndEl, curPc());
        compilePatBind(el, isDecl, declOp);
      }
      return;
    }
    if (pat->kind == AstKind::ObjPat || pat->kind == AstKind::ObjLit) {
      u32 srcS = allocLocal();
      emit(BcOp::StoreLocal, srcS);
      emit(BcOp::Pop);
      std::vector<u32> excl;
      for (const auto& p : pat->props) {
        if (p.isSpread) {
          fc->proto->objLits.push_back(excl);
          emit(BcOp::LoadLocal, srcS);
          emit(BcOp::ObjRest, (u32)fc->proto->objLits.size() - 1);
          compilePatBind(p.val, isDecl, declOp);
          break;
        }
        emit(BcOp::LoadLocal, srcS);
        if (p.keyExpr) {
          compileExpr(p.keyExpr);
          emit(BcOp::GetElem, addElemIC());
        } else {
          u32 pid = rt.internProp(p.key);
          excl.push_back(pid);
          emit(BcOp::GetProp, addPropIC(pid));
        }
        compilePatBind(p.val, isDecl, declOp);
      }
      return;
    }
    emit(BcOp::Pop);
  }

  void compileVarDecl(const Ast* s) {
    for (const auto& vi : s->vars) {
      if (vi.pat) {
        if (vi.init)
          compileExpr(vi.init);
        else
          emitVal(JS_UNDEF);
        compilePatBind(vi.pat, true, s->op);
        continue;
      }
      if (vi.init)
        compileExpr(vi.init);
      else
        emitVal(JS_UNDEF);
      emitBindName(vi.name, true, s->op);
    }
  }

  void compileStmt(const Ast* s) {
    if (!s)
      return;
    switch (s->kind) {
    case AstKind::Block:
      if (!fc->isGlobal)
        fc->scopes.emplace_back();
      hoistBlockDecls(s);
      for (const Ast* ch : s->list)
        if (ch->kind != AstKind::Func)
          compileStmt(ch);
      if (!fc->isGlobal)
        fc->scopes.pop_back();
      return;
    case AstKind::VarDecl:
      compileVarDecl(s);
      return;
    case AstKind::Func:
      if (!s->str.empty()) {
        compileFuncExpr(s);
        emitStoreVar(resolveVar(s->str));
        emit(BcOp::Pop);
      }
      return;
    case AstKind::Class:
      compileClass(s, false);
      return;
    case AstKind::ExprStmt:
      compileExpr(s->a);
      if (fc->evalResSlot != UINT32_MAX)
        emit(BcOp::StoreLocal, fc->evalResSlot);
      emit(BcOp::Pop);
      return;
    case AstKind::Labeled: {
      bool isLoopOrSw = s->a && (s->a->kind == AstKind::While || s->a->kind == AstKind::DoWhile ||
                                 s->a->kind == AstKind::For || s->a->kind == AstKind::ForOf ||
                                 s->a->kind == AstKind::ForIn || s->a->kind == AstKind::Switch ||
                                 s->a->kind == AstKind::Labeled);
      if (isLoopOrSw) {
        fc->pendingLabels.push_back(s->str);
        compileStmt(s->a);
        return;
      }
      auto lbls = std::move(fc->pendingLabels);
      fc->pendingLabels.clear();
      lbls.push_back(s->str);
      fc->loops.push_back(LoopCtx{true, true, fc->tryDepth, fc->activeFinallies.size(), std::move(lbls), {}, {}});
      compileStmt(s->a);
      u32 endPc = curPc();
      for (u32 p : fc->loops.back().breaks)
        patch(p, endPc);
      fc->loops.pop_back();
      return;
    }
    case AstKind::Import: {
      emitLoadVar(resolveVar("require"));
      emitVal(fromPtr(TAG_STR, rt.newString(s->str, true)));
      emit(BcOp::CallVal, addCallIC(), 1);
      if (s->imports.empty()) {
        emit(BcOp::Pop);
        return;
      }
      u32 modS = allocLocal();
      emit(BcOp::StoreLocal, modS);
      emit(BcOp::Pop);
      for (const auto& sp : s->imports) {
        if (sp.isNamespace) {
          emit(BcOp::LoadLocal, modS);
          emitBindName(sp.local, true, T_CONST);
        } else if (sp.isDefault) {
          emit(BcOp::LoadLocal, modS);
          emit(BcOp::GetProp, addPropIC(rt.propEsModule));
          u32 jf = emit(BcOp::JmpFalse);
          emit(BcOp::LoadLocal, modS);
          emit(BcOp::GetProp, addPropIC(rt.propDefault));
          u32 je = emit(BcOp::Jmp);
          patch(jf, curPc());
          emit(BcOp::LoadLocal, modS);
          patch(je, curPc());
          emitBindName(sp.local, true, T_CONST);
        } else {
          emit(BcOp::LoadLocal, modS);
          emit(BcOp::GetProp, addPropIC(rt.internProp(sp.imported)));
          emitBindName(sp.local, true, T_CONST);
        }
      }
      return;
    }
    case AstKind::Export: {
      if (s->flag) {
        // export default expr/fn/class
        emitLoadVar(resolveVar("exports"));
        emitVal(JS_TRUE);
        emit(BcOp::SetProp, addPropIC(rt.propEsModule));
        emit(BcOp::Pop);
        emitLoadVar(resolveVar("exports"));
        if (s->a && s->a->kind == AstKind::Func)
          compileFuncExpr(s->a);
        else if (s->a && s->a->kind == AstKind::Class)
          compileClass(s->a, true);
        else
          compileExpr(s->a);
        emit(BcOp::SetProp, addPropIC(rt.propDefault));
        emit(BcOp::Pop);
        return;
      }
      if (!s->imports.empty()) {
        for (const auto& sp : s->imports) {
          emitLoadVar(resolveVar("exports"));
          emitLoadVar(resolveVar(sp.local));
          emit(BcOp::SetProp, addPropIC(rt.internProp(sp.imported)));
          emit(BcOp::Pop);
        }
        return;
      }
      if (s->a && s->a->kind == AstKind::VarDecl) {
        compileVarDecl(s->a);
        for (const auto& vi : s->a->vars)
          if (!vi.name.empty()) {
            emitLoadVar(resolveVar("exports"));
            emitLoadVar(resolveVar(vi.name));
            emit(BcOp::SetProp, addPropIC(rt.internProp(vi.name)));
            emit(BcOp::Pop);
          }
        return;
      }
      if (s->a && s->a->kind == AstKind::Class) {
        compileClass(s->a, false);
        if (!s->a->str.empty()) {
          emitLoadVar(resolveVar("exports"));
          emitLoadVar(resolveVar(s->a->str));
          emit(BcOp::SetProp, addPropIC(rt.internProp(s->a->str)));
          emit(BcOp::Pop);
        }
        return;
      }
      if (s->a && s->a->kind == AstKind::Func && !s->a->str.empty()) {
        compileFuncExpr(s->a);
        emitStoreVar(resolveVar(s->a->str));
        emitLoadVar(resolveVar("exports"));
        emit(BcOp::Swap);
        emit(BcOp::SetProp, addPropIC(rt.internProp(s->a->str)));
        emit(BcOp::Pop);
      }
      return;
    }
    case AstKind::Return:
      if (s->a)
        compileExpr(s->a);
      else
        emitVal(JS_UNDEF);
      if (!fc->activeFinallies.empty() || fc->tryDepth > 0) {
        u32 tmp = allocLocal();
        emit(BcOp::StoreLocal, tmp);
        emit(BcOp::Pop);
        for (u32 k = 0; k < fc->tryDepth; k++)
          emit(BcOp::PopTry);
        runActiveFinallies(0);
        emit(BcOp::LoadLocal, tmp);
      }
      emit(BcOp::Ret);
      return;
    case AstKind::Throw:
      compileExpr(s->a);
      emit(BcOp::Throw);
      return;
    case AstKind::If: {
      compileExpr(s->a);
      u32 jf = emit(BcOp::JmpFalse);
      compileStmt(s->b);
      if (s->c) {
        u32 je = emit(BcOp::Jmp);
        patch(jf, curPc());
        compileStmt(s->c);
        patch(je, curPc());
      } else
        patch(jf, curPc());
      return;
    }
    case AstKind::While: {
      fc->proto->hasLoops = true;
      auto lbls = std::move(fc->pendingLabels);
      fc->pendingLabels.clear();
      u32 hdr = curPc();
      compileExpr(s->a);
      u32 jf = emit(BcOp::JmpFalse);
      fc->loops.push_back(LoopCtx{false, false, fc->tryDepth, fc->activeFinallies.size(), std::move(lbls), {}, {}});
      compileStmt(s->b);
      emit(BcOp::Jmp, hdr);
      u32 endPc = curPc();
      patch(jf, endPc);
      for (u32 p : fc->loops.back().breaks)
        patch(p, endPc);
      for (u32 p : fc->loops.back().conts)
        patch(p, hdr);
      fc->loops.pop_back();
      return;
    }
    case AstKind::DoWhile: {
      fc->proto->hasLoops = true;
      auto lbls = std::move(fc->pendingLabels);
      fc->pendingLabels.clear();
      u32 body = curPc();
      fc->loops.push_back(LoopCtx{false, false, fc->tryDepth, fc->activeFinallies.size(), std::move(lbls), {}, {}});
      compileStmt(s->b);
      u32 condPc = curPc();
      compileExpr(s->a);
      emit(BcOp::JmpTrue, body);
      u32 endPc = curPc();
      for (u32 p : fc->loops.back().breaks)
        patch(p, endPc);
      for (u32 p : fc->loops.back().conts)
        patch(p, condPc);
      fc->loops.pop_back();
      return;
    }
    case AstKind::For: {
      fc->proto->hasLoops = true;
      auto lbls = std::move(fc->pendingLabels);
      fc->pendingLabels.clear();
      if (!fc->isGlobal)
        fc->scopes.emplace_back();
      if (s->a) {
        if (s->a->kind == AstKind::VarDecl)
          compileVarDecl(s->a);
        else {
          compileExpr(s->a);
          emit(BcOp::Pop);
        }
      }
      u32 hdr = curPc(), jf = ~0u;
      if (s->b) {
        compileExpr(s->b);
        jf = emit(BcOp::JmpFalse);
      }
      u32 body = curPc();
      fc->loops.push_back(LoopCtx{false, false, fc->tryDepth, fc->activeFinallies.size(), std::move(lbls), {}, {}});
      compileStmt(s->d);
      u32 stepPc = curPc();
      if (s->c) {
        compileExpr(s->c);
        emit(BcOp::Pop);
      }
      emit(BcOp::Jmp, hdr);
      u32 endPc = curPc();
      if (jf != ~0u)
        patch(jf, endPc);
      for (u32 p : fc->loops.back().breaks)
        patch(p, endPc);
      for (u32 p : fc->loops.back().conts)
        patch(p, stepPc);
      fc->loops.pop_back();

      // Detect counted for-loop for hoisted-bounds unboxed TypedArray JIT!
      if (!fc->isGlobal && s->b && s->c && jf != ~0u && s->b->kind == AstKind::Binary &&
          (s->b->op == '<' || s->b->op == T_LE) && s->b->a->kind == AstKind::Ident) {
        VarRef iv = resolveVar(s->b->a->str);
        if (iv.kind == VarKind::Local) {
          u32 bndLoc = UINT32_MAX;
          double bndConst = 0.0;
          bool okBnd = false;
          if (s->b->b->kind == AstKind::Ident) {
            VarRef br = resolveVar(s->b->b->str);
            if (br.kind == VarKind::Local) {
              bndLoc = br.idx;
              okBnd = true;
            }
          } else if (s->b->b->kind == AstKind::Num) {
            bndConst = s->b->b->num;
            okBnd = true;
          }
          u32 stepLoc = UINT32_MAX;
          i32 stepConst = 1;
          bool okStep = false;
          if (s->c->kind == AstKind::Update && s->c->op == T_INC && s->c->a->kind == AstKind::Ident &&
              s->c->a->str == s->b->a->str) {
            stepConst = 1;
            okStep = true;
          } else if (s->c->kind == AstKind::Assign && s->c->op == T_PLUSEQ &&
                     s->c->a->kind == AstKind::Ident && s->c->a->str == s->b->a->str) {
            if (s->c->b->kind == AstKind::Num && s->c->b->num > 0 && (double)(i32)s->c->b->num == s->c->b->num) {
              stepConst = (i32)s->c->b->num;
              okStep = true;
            } else if (s->c->b->kind == AstKind::Ident) {
              VarRef sr = resolveVar(s->c->b->str);
              if (sr.kind == VarKind::Local) {
                stepLoc = sr.idx;
                okStep = true;
              }
            }
          }
          if (okBnd && okStep)
            fc->proto->loops.push_back(ForLoopHint{hdr, body, stepPc, endPc, iv.idx, bndLoc, stepLoc,
                                                   s->b->op == T_LE, stepConst, bndConst});
        }
      }
      if (!fc->isGlobal)
        fc->scopes.pop_back();
      return;
    }
    case AstKind::ForOf:
    case AstKind::ForIn: {
      fc->proto->hasLoops = true;
      auto lbls = std::move(fc->pendingLabels);
      fc->pendingLabels.clear();
      bool isOf = (s->kind == AstKind::ForOf);
      if (!fc->isGlobal)
        fc->scopes.emplace_back();
      u32 iterS = allocLocal(), lenS = allocLocal(), idxS = allocLocal();
      compileExpr(s->a);
      emit(isOf ? BcOp::IterStart : BcOp::GetKeys);
      emit(BcOp::StoreLocal, iterS);
      emit(BcOp::IterLen);
      emit(BcOp::StoreLocal, lenS);
      emit(BcOp::Pop);
      emitNum(0.0);
      emit(BcOp::StoreLocal, idxS);
      emit(BcOp::Pop);
      VarRef vref{};
      if (!s->c) {
        if (s->op != 0 && !fc->isGlobal) {
          bool cap = fc->capturedNames.count(s->str) != 0;
          u32 vs = allocLocal(s->str, cap);
          if (cap)
            emit(BcOp::AllocUpval, vs);
          vref = {cap ? VarKind::Cell : VarKind::Local, vs};
        } else if (s->op != 0 && fc->isGlobal) {
          vref = {VarKind::Global, rt.internGlobal(s->str)};
        } else
          vref = resolveVar(s->str);
      }
      u32 hdr = curPc();
      u32 jf = ~0u, jIterDone = ~0u;
      if (isOf) {
        // Support both fast indexed containers (lenS >= 0) AND lazy [Symbol.iterator] (lenS < 0)!
        emit(BcOp::LoadLocal, lenS);
        emitNum(0.0);
        emit(BcOp::BinOp, B_LT);
        u32 jIdxPath = emit(BcOp::JmpFalse);
        // Iterator protocol path
        u32 stepS = allocLocal();
        emit(BcOp::LoadLocal, iterS);
        emit(BcOp::Dup);
        emit(BcOp::GetProp, addPropIC(rt.propNext));
        emit(BcOp::CallMethod, addCallIC(), 0);
        emit(BcOp::StoreLocal, stepS);
        emit(BcOp::GetProp, addPropIC(rt.propDone));
        jIterDone = emit(BcOp::JmpTrue);
        emit(BcOp::LoadLocal, stepS);
        emit(BcOp::GetProp, addPropIC(rt.propValue));
        u32 jBind = emit(BcOp::Jmp);
        // Fast indexed path
        patch(jIdxPath, curPc());
        emit(BcOp::LoadLocal, idxS);
        emit(BcOp::LoadLocal, lenS);
        emit(BcOp::BinOp, B_LT);
        jf = emit(BcOp::JmpFalse);
        emit(BcOp::LoadLocal, iterS);
        emit(BcOp::LoadLocal, idxS);
        emit(BcOp::GetElem, addElemIC());
        emit(BcOp::LoadLocal, idxS);
        emitNum(1.0);
        emit(BcOp::BinOp, B_ADD);
        emit(BcOp::StoreLocal, idxS);
        emit(BcOp::Pop);
        patch(jBind, curPc());
      } else {
        emit(BcOp::LoadLocal, idxS);
        emit(BcOp::LoadLocal, lenS);
        emit(BcOp::BinOp, B_LT);
        jf = emit(BcOp::JmpFalse);
        emit(BcOp::LoadLocal, iterS);
        emit(BcOp::LoadLocal, idxS);
        emit(BcOp::GetElem, addElemIC());
        emit(BcOp::LoadLocal, idxS);
        emitNum(1.0);
        emit(BcOp::BinOp, B_ADD);
        emit(BcOp::StoreLocal, idxS);
        emit(BcOp::Pop);
      }
      if (s->c) {
        compilePatBind(s->c, s->op != 0, s->op);
      } else {
        emitStoreVar(vref);
        emit(BcOp::Pop);
      }
      fc->loops.push_back(LoopCtx{false, false, fc->tryDepth, fc->activeFinallies.size(), std::move(lbls), {}, {}});
      compileStmt(s->b);
      emit(BcOp::Jmp, hdr);
      u32 endPc = curPc();
      patch(jf, endPc);
      if (jIterDone != ~0u)
        patch(jIterDone, endPc);
      for (u32 p : fc->loops.back().breaks)
        patch(p, endPc);
      for (u32 p : fc->loops.back().conts)
        patch(p, hdr);
      fc->loops.pop_back();
      if (!fc->isGlobal)
        fc->scopes.pop_back();
      return;
    }
    case AstKind::Switch: {
      auto lbls = std::move(fc->pendingLabels);
      fc->pendingLabels.clear();
      u32 disc = allocLocal();
      compileExpr(s->a);
      emit(BcOp::StoreLocal, disc);
      emit(BcOp::Pop);
      std::vector<u32> caseJmps(s->list.size(), ~0u);
      int defIdx = -1;
      for (size_t i = 0; i < s->list.size(); i++) {
        if (s->list[i]->flag)
          defIdx = (int)i;
        else {
          emit(BcOp::LoadLocal, disc);
          compileExpr(s->list[i]->a);
          emit(BcOp::BinOp, B_SEQ);
          caseJmps[i] = emit(BcOp::JmpTrue);
        }
      }
      u32 defJmp = emit(BcOp::Jmp);
      fc->loops.push_back(LoopCtx{true, false, fc->tryDepth, fc->activeFinallies.size(), std::move(lbls), {}, {}});
      for (size_t i = 0; i < s->list.size(); i++) {
        if ((int)i == defIdx)
          patch(defJmp, curPc());
        else
          patch(caseJmps[i], curPc());
        for (const Ast* st : s->list[i]->list)
          compileStmt(st);
      }
      u32 endPc = curPc();
      if (defIdx < 0)
        patch(defJmp, endPc);
      for (u32 p : fc->loops.back().breaks)
        patch(p, endPc);
      fc->loops.pop_back();
      return;
    }
    case AstKind::Break: {
      for (int i = (int)fc->loops.size() - 1; i >= 0; i--) {
        LoopCtx& lc = fc->loops[(size_t)i];
        bool match = s->str.empty() ? !lc.isBlock
                                    : (std::find(lc.labels.begin(), lc.labels.end(), s->str) != lc.labels.end());
        if (match) {
          for (u32 k = lc.tryDepth; k < fc->tryDepth; k++)
            emit(BcOp::PopTry);
          if (fc->activeFinallies.size() > lc.finDepth)
            runActiveFinallies(lc.finDepth);
          lc.breaks.push_back(emit(BcOp::Jmp));
          return;
        }
      }
      return;
    }
    case AstKind::Continue: {
      for (int i = (int)fc->loops.size() - 1; i >= 0; i--) {
        LoopCtx& lc = fc->loops[(size_t)i];
        bool match = !lc.isSwitch && !lc.isBlock &&
                     (s->str.empty() || std::find(lc.labels.begin(), lc.labels.end(), s->str) != lc.labels.end());
        if (match) {
          for (u32 k = lc.tryDepth; k < fc->tryDepth; k++)
            emit(BcOp::PopTry);
          if (fc->activeFinallies.size() > lc.finDepth)
            runActiveFinallies(lc.finDepth);
          lc.conts.push_back(emit(BcOp::Jmp));
          return;
        }
      }
      return;
    }
    case AstKind::Try: {
      fc->proto->hasTry = true;
      bool hasCatch = s->b != nullptr, hasFin = s->c != nullptr;
      if (hasFin)
        fc->activeFinallies.push_back(s->c);
      u32 pt = emit(BcOp::PushTry, 0, (!hasCatch && hasFin) ? 1u : 0u);
      fc->tryDepth++;
      compileStmt(s->a);
      fc->tryDepth--;
      emit(BcOp::PopTry);
      u32 jAfterTry = emit(BcOp::Jmp);
      u32 jAfterCatch = ~0u;
      u32 catchPc = curPc();
      patch(pt, catchPc);
      if (hasCatch) {
        u32 ptCatch = hasFin ? emit(BcOp::PushTry, 0, 1u) : ~0u;
        if (hasFin)
          fc->tryDepth++;
        if (!fc->isGlobal)
          fc->scopes.emplace_back();
        if (!s->str.empty()) {
          if (fc->isGlobal) {
            u32 gid = rt.internGlobal(s->str);
            rt.globalConst[gid] = 2;
            emit(BcOp::GetThrown);
            emit(BcOp::StoreGlobal, gid);
            emit(BcOp::Pop);
          } else {
            bool cap = fc->capturedNames.count(s->str) != 0;
            u32 cs = allocLocal(s->str, cap);
            if (cap)
              emit(BcOp::AllocUpval, cs);
            emit(BcOp::GetThrown);
            emit(cap ? BcOp::StoreCell : BcOp::StoreLocal, cs);
            emit(BcOp::Pop);
          }
        }
        compileStmt(s->b);
        if (!fc->isGlobal)
          fc->scopes.pop_back();
        if (hasFin) {
          fc->tryDepth--;
          emit(BcOp::PopTry);
          jAfterCatch = emit(BcOp::Jmp);
          patch(ptCatch, curPc());
          u32 errTmp = allocLocal();
          emit(BcOp::GetThrown);
          emit(BcOp::StoreLocal, errTmp);
          emit(BcOp::Pop);
          fc->activeFinallies.pop_back();
          compileStmt(s->c);
          emit(BcOp::LoadLocal, errTmp);
          emit(BcOp::Throw);
        }
      } else if (hasFin) {
        u32 errTmp = allocLocal();
        emit(BcOp::GetThrown);
        emit(BcOp::StoreLocal, errTmp);
        emit(BcOp::Pop);
        fc->activeFinallies.pop_back();
        compileStmt(s->c);
        emit(BcOp::LoadLocal, errTmp);
        emit(BcOp::Throw);
      }
      u32 finPc = curPc();
      patch(jAfterTry, finPc);
      if (jAfterCatch != ~0u)
        patch(jAfterCatch, finPc);
      if (hasFin) {
        if (fc->activeFinallies.size() && fc->activeFinallies.back() == s->c)
          fc->activeFinallies.pop_back();
        compileStmt(s->c);
      }
      return;
    }
    default: break;
    }
  }

  static u32 tokToBinSub(int k) {
    switch (k) {
    case '+':
    case T_PLUSEQ: return B_ADD;
    case '-':
    case T_MINUSEQ: return B_SUB;
    case '*':
    case T_STAREQ: return B_MUL;
    case '/':
    case T_SLASHEQ: return B_DIV;
    case '%':
    case T_MODEQ: return B_MOD;
    case T_POW:
    case T_POWEQ: return B_POW;
    case '|':
    case T_OREQ: return B_OR;
    case '^':
    case T_XOREQ: return B_XOR;
    case '&':
    case T_ANDEQ: return B_AND;
    case T_SHL:
    case T_SHLEQ: return B_SHL;
    case T_SHR:
    case T_SHREQ: return B_SHR;
    case T_USHR:
    case T_USHREQ: return B_USHR;
    case T_EQ: return B_EQ;
    case T_NE: return B_NE;
    case T_SEQ: return B_SEQ;
    case T_SNE: return B_SNE;
    case '<': return B_LT;
    case T_LE: return B_LE;
    case '>': return B_GT;
    case T_GE: return B_GE;
    case T_INSTANCEOF: return B_INSTANCEOF;
    case T_IN: return B_IN;
    default: return B_ADD;
    }
  }

  bool hasSpread(const std::vector<Ast*>& args) const {
    for (const Ast* a : args)
      if (a && a->kind == AstKind::Spread)
        return true;
    return false;
  }

  static bool hasOptInChain(const Ast* e) {
    while (e && (e->kind == AstKind::Member || e->kind == AstKind::Index || e->kind == AstKind::Call)) {
      if (e->flag)
        return true;
      e = e->a;
    }
    return false;
  }

  void compileOptNode(const Ast* e, std::vector<u32>& shortJmps) {
    if (!e) {
      emitVal(JS_UNDEF);
      return;
    }
    auto checkOpt = [&]() {
      emit(BcOp::Dup);
      u32 jOk = emit(BcOp::JmpNotNullish);
      emit(BcOp::Pop);
      shortJmps.push_back(emit(BcOp::Jmp));
      patch(jOk, curPc());
    };
    if (e->kind == AstKind::Member) {
      if (hasOptInChain(e->a))
        compileOptNode(e->a, shortJmps);
      else
        compileExpr(e->a);
      if (e->flag)
        checkOpt();
      emit(BcOp::GetProp, addPropIC(rt.internProp(e->str)));
      return;
    }
    if (e->kind == AstKind::Index) {
      if (hasOptInChain(e->a))
        compileOptNode(e->a, shortJmps);
      else
        compileExpr(e->a);
      if (e->flag)
        checkOpt();
      compileExpr(e->b);
      emit(BcOp::GetElem, addElemIC());
      return;
    }
    if (e->kind == AstKind::Call) {
      bool sp = hasSpread(e->list);
      if (e->a->kind == AstKind::Member) {
        if (hasOptInChain(e->a->a))
          compileOptNode(e->a->a, shortJmps);
        else
          compileExpr(e->a->a);
        if (e->a->flag)
          checkOpt();
        emit(BcOp::Dup);
        emit(BcOp::GetProp, addPropIC(rt.internProp(e->a->str)));
        if (e->flag) {
          emit(BcOp::Dup);
          u32 jOk = emit(BcOp::JmpNotNullish);
          emit(BcOp::Pop);
          emit(BcOp::Pop);
          shortJmps.push_back(emit(BcOp::Jmp));
          patch(jOk, curPc());
        }
        if (sp) {
          emit(BcOp::Swap);
          compileSpreadArray(e->list);
          emit(BcOp::CallSpread, 1);
        } else {
          for (const Ast* a : e->list)
            compileExpr(a);
          emit(BcOp::CallMethod, addCallIC(), (u32)e->list.size());
        }
        return;
      }
      if (e->a->kind == AstKind::Index) {
        if (hasOptInChain(e->a->a))
          compileOptNode(e->a->a, shortJmps);
        else
          compileExpr(e->a->a);
        if (e->a->flag)
          checkOpt();
        emit(BcOp::Dup);
        compileExpr(e->a->b);
        emit(BcOp::GetElem, addElemIC());
        if (e->flag) {
          emit(BcOp::Dup);
          u32 jOk = emit(BcOp::JmpNotNullish);
          emit(BcOp::Pop);
          emit(BcOp::Pop);
          shortJmps.push_back(emit(BcOp::Jmp));
          patch(jOk, curPc());
        }
        if (sp) {
          emit(BcOp::Swap);
          compileSpreadArray(e->list);
          emit(BcOp::CallSpread, 1);
        } else {
          for (const Ast* a : e->list)
            compileExpr(a);
          emit(BcOp::CallMethod, addCallIC(), (u32)e->list.size());
        }
        return;
      }
      if (hasOptInChain(e->a))
        compileOptNode(e->a, shortJmps);
      else
        compileExpr(e->a);
      if (e->flag)
        checkOpt();
      if (sp) {
        emitVal(JS_UNDEF);
        compileSpreadArray(e->list);
        emit(BcOp::CallSpread, 0);
      } else {
        for (const Ast* a : e->list)
          compileExpr(a);
        emit(BcOp::CallVal, addCallIC(), (u32)e->list.size());
      }
      return;
    }
    compileExpr(e);
  }

  void compileSpreadArray(const std::vector<Ast*>& items) {
    emit(BcOp::NewArr, 0);
    for (const Ast* it : items) {
      if (it && it->kind == AstKind::Spread) {
        u32 arrS = allocLocal(), spS = allocLocal(), lenS = allocLocal(), iS = allocLocal();
        emit(BcOp::StoreLocal, arrS);
        emit(BcOp::Pop);
        compileExpr(it->a);
        emit(BcOp::IterStart);
        emit(BcOp::StoreLocal, spS);
        emit(BcOp::IterLen);
        emit(BcOp::StoreLocal, lenS);
        emit(BcOp::Pop);
        emit(BcOp::LoadLocal, lenS);
        emitNum(0.0);
        emit(BcOp::BinOp, B_LT);
        u32 jIdxPath = emit(BcOp::JmpFalse);
        // Lazy iterator protocol spread
        u32 stepS = allocLocal();
        u32 ihdr = curPc();
        emit(BcOp::LoadLocal, spS);
        emit(BcOp::Dup);
        emit(BcOp::GetProp, addPropIC(rt.propNext));
        emit(BcOp::CallMethod, addCallIC(), 0);
        emit(BcOp::StoreLocal, stepS);
        emit(BcOp::GetProp, addPropIC(rt.propDone));
        u32 jIterEnd = emit(BcOp::JmpTrue);
        emit(BcOp::LoadLocal, arrS);
        emit(BcOp::LoadLocal, stepS);
        emit(BcOp::GetProp, addPropIC(rt.propValue));
        emit(BcOp::ArrPush);
        emit(BcOp::Pop);
        emit(BcOp::Jmp, ihdr);
        u32 jDoneAll = ~0u;
        patch(jIterEnd, curPc());
        jDoneAll = emit(BcOp::Jmp);
        // Indexed spread
        patch(jIdxPath, curPc());
        emitNum(0.0);
        emit(BcOp::StoreLocal, iS);
        emit(BcOp::Pop);
        u32 hdr = curPc();
        emit(BcOp::LoadLocal, iS);
        emit(BcOp::LoadLocal, lenS);
        emit(BcOp::BinOp, B_LT);
        u32 jf = emit(BcOp::JmpFalse);
        emit(BcOp::LoadLocal, arrS);
        emit(BcOp::LoadLocal, spS);
        emit(BcOp::LoadLocal, iS);
        emit(BcOp::GetElem, addElemIC());
        emit(BcOp::ArrPush);
        emit(BcOp::Pop);
        emit(BcOp::LoadLocal, iS);
        emitNum(1.0);
        emit(BcOp::BinOp, B_ADD);
        emit(BcOp::StoreLocal, iS);
        emit(BcOp::Pop);
        emit(BcOp::Jmp, hdr);
        patch(jf, curPc());
        patch(jDoneAll, curPc());
        emit(BcOp::LoadLocal, arrS);
      } else {
        emit(BcOp::Dup);
        if (it)
          compileExpr(it);
        else
          emitVal(JS_UNDEF);
        emit(BcOp::ArrPush);
        emit(BcOp::Pop);
      }
    }
  }

  void compileExpr(const Ast* e) {
    if (!e) {
      emitVal(JS_UNDEF);
      return;
    }
    switch (e->kind) {
    case AstKind::Num: emitNum(e->num); return;
    case AstKind::BigInt: {
      rt.hasAnyBigInt = true;
      BigNum bn;
      bnFromStr(e->str, bn);
      emitVal(rt.newBigInt(bn, true));
      return;
    }
    case AstKind::Await:
      compileExpr(e->a);
      emit(BcOp::Await);
      return;
    case AstKind::Yield:
      if (!e->flag) {
        if (e->a)
          compileExpr(e->a);
        else
          emitVal(JS_UNDEF);
        emit(BcOp::Yield);
      } else {
        // yield* iterable
        u32 itS = allocLocal(), sentS = allocLocal(), stepS = allocLocal();
        compileExpr(e->a);
        emit(BcOp::GetIter);
        emit(BcOp::StoreLocal, itS);
        emit(BcOp::Pop);
        emitVal(JS_UNDEF);
        emit(BcOp::StoreLocal, sentS);
        emit(BcOp::Pop);
        u32 hdr = curPc();
        emit(BcOp::LoadLocal, itS);
        emit(BcOp::Dup);
        emit(BcOp::GetProp, addPropIC(rt.propNext));
        emit(BcOp::LoadLocal, sentS);
        emit(BcOp::CallMethod, addCallIC(), 1);
        emit(BcOp::StoreLocal, stepS);
        emit(BcOp::GetProp, addPropIC(rt.propDone));
        u32 jDone = emit(BcOp::JmpTrue);
        emit(BcOp::LoadLocal, stepS);
        emit(BcOp::GetProp, addPropIC(rt.propValue));
        emit(BcOp::Yield);
        emit(BcOp::StoreLocal, sentS);
        emit(BcOp::Pop);
        emit(BcOp::Jmp, hdr);
        patch(jDone, curPc());
        emit(BcOp::LoadLocal, stepS);
        emit(BcOp::GetProp, addPropIC(rt.propValue));
      }
      return;
    case AstKind::Str: emitVal(fromPtr(TAG_STR, rt.newString(e->str, true))); return;
    case AstKind::Regex: {
      u32 idx = (u32)fc->proto->regexLits.size();
      fc->proto->regexLits.push_back({e->str, e->str2});
      emit(BcOp::NewRegex, idx);
      return;
    }
    case AstKind::Bool: emitVal(e->flag ? JS_TRUE : JS_FALSE); return;
    case AstKind::Null: emitVal(JS_NULL); return;
    case AstKind::Undef: emitVal(JS_UNDEF); return;
    case AstKind::This:
      if (fc->isArrow)
        emitLoadVar(resolveVar("<this>"));
      else
        emit(BcOp::PushThis);
      return;
    case AstKind::Ident:
      emitLoadVar(resolveVar(e->str));
      return;
    case AstKind::Template: {
      u32 parts = 0;
      for (size_t i = 0; i < e->strList.size(); i++) {
        if (!e->strList[i].empty()) {
          emitVal(fromPtr(TAG_STR, rt.newString(e->strList[i], true)));
          parts++;
        }
        if (i < e->list.size()) {
          compileExpr(e->list[i]);
          parts++;
        }
      }
      if (parts == 0)
        emitVal(fromPtr(TAG_STR, rt.newString("", true)));
      else if (parts == 1)
        emit(BcOp::ToStr);
      else
        emit(BcOp::Concat, parts);
      return;
    }
    case AstKind::ArrLit:
      if (hasSpread(e->list))
        compileSpreadArray(e->list);
      else {
        for (const Ast* it : e->list)
          if (it)
            compileExpr(it);
          else
            emitVal(JS_UNDEF);
        emit(BcOp::NewArr, (u32)e->list.size());
      }
      return;
    case AstKind::ObjLit: {
      bool anyDyn = false;
      for (const auto& p : e->props)
        if (p.keyExpr || p.isSpread || p.accKind != 0)
          anyDyn = true;
      if (!anyDyn) {
        std::vector<u32> pids;
        for (const auto& p : e->props) {
          compileExpr(p.val);
          pids.push_back(rt.internProp(p.key));
        }
        fc->proto->objLits.push_back(std::move(pids));
        emit(BcOp::NewObj, (u32)fc->proto->objLits.size() - 1);
      } else {
        fc->proto->objLits.push_back({});
        emit(BcOp::NewObj, (u32)fc->proto->objLits.size() - 1);
        for (const auto& p : e->props) {
          if (p.isSpread) {
            compileExpr(p.val);
            emit(BcOp::CopyProps);
          } else if (p.accKind != 0) {
            emit(BcOp::Dup);
            compileExpr(p.val);
            emit(BcOp::DefAccessor, rt.internProp(p.key), p.accKind == 2 ? 1u : 0u);
            emit(BcOp::Pop);
          } else if (p.keyExpr) {
            emit(BcOp::Dup);
            compileExpr(p.keyExpr);
            compileExpr(p.val);
            emit(BcOp::SetElem, addElemIC());
            emit(BcOp::Pop);
          } else {
            emit(BcOp::Dup);
            compileExpr(p.val);
            emit(BcOp::SetProp, addPropIC(rt.internProp(p.key)));
            emit(BcOp::Pop);
          }
        }
      }
      return;
    }
    case AstKind::Func:
      compileFuncExpr(e);
      return;
    case AstKind::Class:
      compileClass(e, true);
      return;
    case AstKind::Seq:
      for (size_t i = 0; i < e->list.size(); i++) {
        compileExpr(e->list[i]);
        if (i + 1 < e->list.size())
          emit(BcOp::Pop);
      }
      return;
    case AstKind::Unary:
      if (e->op == T_DELETE) {
        if (e->a->kind == AstKind::Member) {
          compileExpr(e->a->a);
          emit(BcOp::DelProp, rt.internProp(e->a->str));
        } else if (e->a->kind == AstKind::Index) {
          compileExpr(e->a->a);
          compileExpr(e->a->b);
          emit(BcOp::DelElem);
        } else {
          compileExpr(e->a);
          emit(BcOp::Pop);
          emitVal(JS_TRUE);
        }
        return;
      }
      if (e->op == T_TYPEOF && e->a->kind == AstKind::Ident) {
        // typeof undeclared global safely returns "undefined"
        emitLoadVar(resolveVar(e->a->str));
        emit(BcOp::UnOp, U_TYPEOF);
        return;
      }
      compileExpr(e->a);
      emit(BcOp::UnOp, e->op == '-' ? U_NEG : e->op == '+'    ? U_POS
                                          : e->op == '~'      ? U_BNOT
                                          : e->op == '!'      ? U_NOT
                                          : e->op == T_TYPEOF ? U_TYPEOF
                                                              : U_VOID);
      return;
    case AstKind::Update: {
      u32 sub = e->op == T_INC ? B_ADD : B_SUB;
      bool pre = e->flag;
      if (e->a->kind == AstKind::Ident) {
        VarRef r = resolveVar(e->a->str);
        emitLoadVar(r);
        if (!pre)
          emit(BcOp::Dup);
        emitNum(1.0);
        emit(BcOp::BinOp, sub);
        emitStoreVar(r);
        if (!pre)
          emit(BcOp::Pop);
      } else if (e->a->kind == AstKind::Member) {
        u32 ic = addPropIC(rt.internProp(e->a->str));
        compileExpr(e->a->a);
        if (pre) {
          emit(BcOp::Dup);
          emit(BcOp::GetProp, ic);
          emitNum(1.0);
          emit(BcOp::BinOp, sub);
          emit(BcOp::SetProp, ic);
        } else {
          u32 to = allocLocal(), told = allocLocal();
          emit(BcOp::StoreLocal, to);
          emit(BcOp::GetProp, ic);
          emit(BcOp::StoreLocal, told);
          emit(BcOp::Pop);
          emit(BcOp::LoadLocal, to);
          emit(BcOp::LoadLocal, told);
          emitNum(1.0);
          emit(BcOp::BinOp, sub);
          emit(BcOp::SetProp, ic);
          emit(BcOp::Pop);
          emit(BcOp::LoadLocal, told);
        }
      } else if (e->a->kind == AstKind::Index) {
        u32 ic = addElemIC();
        u32 to = allocLocal(), ti = allocLocal(), told = allocLocal();
        compileExpr(e->a->a);
        emit(BcOp::StoreLocal, to);
        emit(BcOp::Pop);
        compileExpr(e->a->b);
        emit(BcOp::StoreLocal, ti);
        emit(BcOp::Pop);
        emit(BcOp::LoadLocal, to);
        emit(BcOp::LoadLocal, ti);
        emit(BcOp::GetElem, ic);
        emit(BcOp::StoreLocal, told);
        emit(BcOp::Pop);
        emit(BcOp::LoadLocal, to);
        emit(BcOp::LoadLocal, ti);
        emit(BcOp::LoadLocal, told);
        emitNum(1.0);
        emit(BcOp::BinOp, sub);
        emit(BcOp::SetElem, ic);
        if (!pre) {
          emit(BcOp::Pop);
          emit(BcOp::LoadLocal, told);
        }
      }
      return;
    }
    case AstKind::Logical: {
      compileExpr(e->a);
      emit(BcOp::Dup);
      u32 j = emit(e->op == T_OROR ? BcOp::JmpTrue : e->op == T_ANDAND ? BcOp::JmpFalse
                                                                       : BcOp::JmpNotNullish);
      emit(BcOp::Pop);
      compileExpr(e->b);
      patch(j, curPc());
      return;
    }
    case AstKind::Binary:
      compileExpr(e->a);
      compileExpr(e->b);
      emit(BcOp::BinOp, tokToBinSub(e->op));
      return;
    case AstKind::Ternary: {
      compileExpr(e->a);
      u32 jf = emit(BcOp::JmpFalse);
      compileExpr(e->b);
      u32 je = emit(BcOp::Jmp);
      patch(jf, curPc());
      compileExpr(e->c);
      patch(je, curPc());
      return;
    }
    case AstKind::Assign: {
      bool comp = (e->op != '=');
      u32 sub = tokToBinSub(e->op);
      if (!comp && (e->a->kind == AstKind::ArrLit || e->a->kind == AstKind::ObjLit ||
                    e->a->kind == AstKind::ArrPat || e->a->kind == AstKind::ObjPat)) {
        compileExpr(e->b);
        emit(BcOp::Dup);
        compilePatBind(e->a, false, 0);
        return;
      }
      if (e->a->kind == AstKind::Ident) {
        VarRef r = resolveVar(e->a->str);
        if (comp)
          emitLoadVar(r);
        compileExpr(e->b);
        if (comp)
          emit(BcOp::BinOp, sub);
        emitStoreVar(r);
      } else if (e->a->kind == AstKind::Member) {
        u32 ic = addPropIC(rt.internProp(e->a->str));
        compileExpr(e->a->a);
        if (comp) {
          emit(BcOp::Dup);
          emit(BcOp::GetProp, ic);
        }
        compileExpr(e->b);
        if (comp)
          emit(BcOp::BinOp, sub);
        emit(BcOp::SetProp, ic);
      } else if (e->a->kind == AstKind::Index) {
        u32 ic = addElemIC();
        if (!comp) {
          compileExpr(e->a->a);
          compileExpr(e->a->b);
          compileExpr(e->b);
          emit(BcOp::SetElem, ic);
        } else {
          u32 to = allocLocal(), ti = allocLocal();
          compileExpr(e->a->a);
          emit(BcOp::StoreLocal, to);
          emit(BcOp::Pop);
          compileExpr(e->a->b);
          emit(BcOp::StoreLocal, ti);
          emit(BcOp::Pop);
          emit(BcOp::LoadLocal, to);
          emit(BcOp::LoadLocal, ti);
          emit(BcOp::LoadLocal, to);
          emit(BcOp::LoadLocal, ti);
          emit(BcOp::GetElem, ic);
          compileExpr(e->b);
          emit(BcOp::BinOp, sub);
          emit(BcOp::SetElem, ic);
        }
      }
      return;
    }
    case AstKind::Member:
      if (hasOptInChain(e)) {
        std::vector<u32> sj;
        compileOptNode(e, sj);
        u32 jEnd = emit(BcOp::Jmp);
        for (u32 j : sj)
          patch(j, curPc());
        emitVal(JS_UNDEF);
        patch(jEnd, curPc());
        return;
      }
      if (e->a->kind == AstKind::Super) {
        emit(BcOp::GetSuperProp, rt.internProp(e->str));
        return;
      }
      compileExpr(e->a);
      emit(BcOp::GetProp, addPropIC(rt.internProp(e->str)));
      return;
    case AstKind::Index:
      if (hasOptInChain(e)) {
        std::vector<u32> sj;
        compileOptNode(e, sj);
        u32 jEnd = emit(BcOp::Jmp);
        for (u32 j : sj)
          patch(j, curPc());
        emitVal(JS_UNDEF);
        patch(jEnd, curPc());
        return;
      }
      compileExpr(e->a);
      compileExpr(e->b);
      emit(BcOp::GetElem, addElemIC());
      return;
    case AstKind::New: {
      if (!hasSpread(e->list) && e->list.size() == 1 && e->a->kind == AstKind::Ident &&
          resolveVar(e->a->str).kind == VarKind::Global) {
        int tk = -1;
        if (e->a->str == "Float64Array")
          tk = TA_F64;
        else if (e->a->str == "Int32Array")
          tk = TA_I32;
        else if (e->a->str == "Uint8Array")
          tk = TA_U8;
        else if (e->a->str == "Float32Array")
          tk = TA_F32;
        else if (e->a->str == "Uint32Array")
          tk = TA_U32;
        else if (e->a->str == "Int16Array")
          tk = TA_I16;
        else if (e->a->str == "Uint16Array")
          tk = TA_U16;
        else if (e->a->str == "Int8Array")
          tk = TA_I8;
        if (tk >= 0) {
          compileExpr(e->list[0]);
          emit(BcOp::NewTyped, (u32)tk);
          return;
        }
      }
      compileExpr(e->a);
      if (hasSpread(e->list)) {
        emitVal(JS_UNDEF);
        compileSpreadArray(e->list);
        emit(BcOp::CallSpread, 2);
      } else {
        for (const Ast* a : e->list)
          compileExpr(a);
        emit(BcOp::Construct, addCallIC(), (u32)e->list.size());
      }
      return;
    }
    case AstKind::Call: {
      if (hasOptInChain(e)) {
        std::vector<u32> sj;
        compileOptNode(e, sj);
        u32 jEnd = emit(BcOp::Jmp);
        for (u32 j : sj)
          patch(j, curPc());
        emitVal(JS_UNDEF);
        patch(jEnd, curPc());
        return;
      }
      bool sp = hasSpread(e->list);
      // super(...) constructor call
      if (e->a->kind == AstKind::Super) {
        if (sp) {
          emit(BcOp::PushThis);
          compileSpreadArray(e->list);
          emit(BcOp::CallSpread, 3);  // super spread
        } else {
          for (const Ast* a : e->list)
            compileExpr(a);
          emit(BcOp::CallSuper, (u32)e->list.size());
        }
        return;
      }
      // Fast Math intrinsics when Math is unshadowed
      if (!sp && e->a->kind == AstKind::Member && e->a->a->kind == AstKind::Ident &&
          e->a->a->str == "Math" && resolveVar("Math").kind == VarKind::Global) {
        const std::string& m = e->a->str;
        int msub = -1;
        if (e->list.size() == 1) {
          if (m == "sqrt")
            msub = M_SQRT;
          else if (m == "abs")
            msub = M_ABS;
          else if (m == "floor")
            msub = M_FLOOR;
          else if (m == "ceil")
            msub = M_CEIL;
          else if (m == "clz32")
            msub = M_CLZ32;
        } else if (e->list.size() == 2) {
          if (m == "min")
            msub = M_MIN;
          else if (m == "max")
            msub = M_MAX;
          else if (m == "imul")
            msub = M_IMUL;
        }
        if (msub >= 0) {
          for (const Ast* a : e->list)
            compileExpr(a);
          emit(BcOp::Math, (u32)msub);
          return;
        }
      }
      // Method calls: obj.m(args) / super.m(args) / obj[k](args)
      if (e->a->kind == AstKind::Member) {
        if (e->a->a->kind == AstKind::Super) {
          emit(BcOp::PushThis);
          emit(BcOp::GetSuperProp, rt.internProp(e->a->str));
        } else {
          compileExpr(e->a->a);
          emit(BcOp::Dup);
          emit(BcOp::GetProp, addPropIC(rt.internProp(e->a->str)));
        }
        if (sp) {
          emit(BcOp::Swap);
          compileSpreadArray(e->list);
          emit(BcOp::CallSpread, 1);
        } else {
          for (const Ast* a : e->list)
            compileExpr(a);
          emit(BcOp::CallMethod, addCallIC(), (u32)e->list.size());
        }
        return;
      }
      if (e->a->kind == AstKind::Index) {
        compileExpr(e->a->a);
        emit(BcOp::Dup);
        compileExpr(e->a->b);
        emit(BcOp::GetElem, addElemIC());
        if (sp) {
          emit(BcOp::Swap);
          compileSpreadArray(e->list);
          emit(BcOp::CallSpread, 1);
        } else {
          for (const Ast* a : e->list)
            compileExpr(a);
          emit(BcOp::CallMethod, addCallIC(), (u32)e->list.size());
        }
        return;
      }
      // Regular call
      compileExpr(e->a);
      if (sp) {
        emitVal(JS_UNDEF);
        compileSpreadArray(e->list);
        emit(BcOp::CallSpread, 0);
      } else {
        for (const Ast* a : e->list)
          compileExpr(a);
        emit(BcOp::CallVal, addCallIC(), (u32)e->list.size());
      }
      return;
    }
    default:
      emitVal(JS_UNDEF);
      return;
    }
  }
};

// --- Bytecode VM Interpreter & Loop-Header OSR ---

static JSVal natAsyncFulfilled(JSRuntime* rt, JSVal, const JSVal* a, u32 n) {
  JSObject* obj = asPtr<JSObject>(rt->curNativeCl->upvals[0]->val);
  rt->stepAsync(obj, RESUME_NEXT, n > 0 ? a[0] : JS_UNDEF);
  return JS_UNDEF;
}
static JSVal natAsyncRejected(JSRuntime* rt, JSVal, const JSVal* a, u32 n) {
  JSObject* obj = asPtr<JSObject>(rt->curNativeCl->upvals[0]->val);
  rt->stepAsync(obj, RESUME_THROW, n > 0 ? a[0] : JS_UNDEF);
  return JS_UNDEF;
}

JSVal JSRuntime::stepGen(JSObject* genObj, ResumeKind kind, JSVal arg) {
  JSVal roots[2] = {fromPtr(TAG_OBJ, genObj), arg};
  GcFrame gf{gcTop, roots, 2};
  gcTop = &gf;
  auto it0 = gens.find(genObj);
  if (it0 == gens.end()) {
    gcTop = gf.prev;
    return makeIterResult(JS_UNDEF, true);
  }
  {
    JSGenObj& g0 = it0->second;
    if (g0.state == JSGenObj::GEN_COMPLETED) {
      gcTop = gf.prev;
      if (kind == RESUME_THROW)
        throwVal(roots[1]);
      if (kind == RESUME_RETURN)
        return makeIterResult(roots[1], true);
      return makeIterResult(JS_UNDEF, true);
    }
    if (g0.state == JSGenObj::GEN_SUSPENDED_START) {
      if (kind == RESUME_RETURN) {
        g0.state = JSGenObj::GEN_COMPLETED;
        gcTop = gf.prev;
        return makeIterResult(roots[1], true);
      }
      if (kind == RESUME_THROW) {
        g0.state = JSGenObj::GEN_COMPLETED;
        gcTop = gf.prev;
        if (g0.isAsync) {
          rejectPromise(g0.promiseObj, roots[1]);
          return JS_UNDEF;
        }
        throwVal(roots[1]);
      }
    } else if (g0.state == JSGenObj::GEN_SUSPENDED_YIELD) {
      if (kind == RESUME_NEXT) {
        g0.stack.push_back(roots[1]);
      } else if (kind == RESUME_RETURN) {
        g0.returnVal = roots[1];
        while (!g0.tryStack.empty() && !g0.tryStack.back().isFinallyOnly)
          g0.tryStack.pop_back();
        if (g0.tryStack.empty()) {
          g0.state = JSGenObj::GEN_COMPLETED;
          gcTop = gf.prev;
          return makeIterResult(g0.returnVal, true);
        }
        auto te = g0.tryStack.back();
        g0.tryStack.pop_back();
        g0.stack.resize(te.stackDepth);
        g0.pc = te.catchPc;
        thrownVal = JS_RET_SENTINEL;
      }
    }
    g0.state = JSGenObj::GEN_EXECUTING;
  }

  ErrFrame ef;
  ef.prev = errTop;
  ef.savedGcTop = gcTop;
  ef.savedVTop = vtop;
  errTop = &ef;
  if (setjmp(ef.env) != 0) {
    JSGenObj& g = gens[genObj];
    if (thrownVal == JS_RET_SENTINEL) {
      while (!g.tryStack.empty() && !g.tryStack.back().isFinallyOnly)
        g.tryStack.pop_back();
      if (g.tryStack.empty()) {
        errTop = ef.prev;
        gcTop = gf.prev;
        g.state = JSGenObj::GEN_COMPLETED;
        return makeIterResult(g.returnVal, true);
      }
    }
    if (!g.tryStack.empty()) {
      auto te = g.tryStack.back();
      g.tryStack.pop_back();
      g.stack.resize(te.stackDepth);
      g.pc = te.catchPc;
    } else {
      errTop = ef.prev;
      gcTop = gf.prev;
      g.state = JSGenObj::GEN_COMPLETED;
      if (g.isAsync) {
        rejectPromise(g.promiseObj, thrownVal);
        return JS_UNDEF;
      }
      throwVal(thrownVal);
    }
  } else if (kind == RESUME_THROW) {
    throwVal(roots[1]);
  }

  for (;;) {
    JSGenObj& g = gens[genObj];
    JSProto* proto = g.cl->proto;
    const auto& code = proto->code;
    if (g.pc >= code.size())
      break;
    const BcInst in = code[g.pc++];
    auto popS = [&]() {
      JSVal v = g.stack.back();
      g.stack.pop_back();
      return v;
    };
    switch (in.op) {
    case BcOp::PushNum: g.stack.push_back(fromNum(proto->nums[in.imm])); break;
    case BcOp::PushVal: g.stack.push_back(proto->vals[in.imm]); break;
    case BcOp::PushThis: g.stack.push_back(g.thisVal); break;
    case BcOp::Pop: g.stack.pop_back(); break;
    case BcOp::Dup: g.stack.push_back(g.stack.back()); break;
    case BcOp::Dup2: {
      JSVal a = g.stack[g.stack.size() - 2], b = g.stack.back();
      g.stack.push_back(a);
      g.stack.push_back(b);
      break;
    }
    case BcOp::Swap: std::swap(g.stack[g.stack.size() - 1], g.stack[g.stack.size() - 2]); break;
    case BcOp::LoadLocal: g.stack.push_back(g.locals[in.imm]); break;
    case BcOp::StoreLocal: g.locals[in.imm] = g.stack.back(); break;
    case BcOp::AllocUpval:
      maybeGC();
      g.locals[in.imm] = fromPtr(TAG_UPVAL, newUpval(JS_UNDEF));
      break;
    case BcOp::LoadCell: g.stack.push_back(asPtr<Upval>(g.locals[in.imm])->val); break;
    case BcOp::StoreCell: asPtr<Upval>(g.locals[in.imm])->val = g.stack.back(); break;
    case BcOp::LoadUpval: g.stack.push_back(g.cl->upvals[in.imm]->val); break;
    case BcOp::StoreUpval: g.cl->upvals[in.imm]->val = g.stack.back(); break;
    case BcOp::LoadGlobal: g.stack.push_back(globals[in.imm]); break;
    case BcOp::StoreGlobal: globals[in.imm] = g.stack.back(); break;
    case BcOp::BinOp: {
      JSVal b = popS();
      JSVal r = evalBin(in.imm, g.stack.back(), b);
      gens[genObj].stack.back() = r;
      break;
    }
    case BcOp::UnOp: {
      JSVal r = evalUn(in.imm, g.stack.back());
      gens[genObj].stack.back() = r;
      break;
    }
    case BcOp::Jmp: g.pc = in.imm; break;
    case BcOp::JmpFalse:
      if (!isTruthy(popS()))
        g.pc = in.imm;
      break;
    case BcOp::JmpTrue:
      if (isTruthy(popS()))
        g.pc = in.imm;
      break;
    case BcOp::JmpNotNullish:
      if (!isNullish(popS()))
        g.pc = in.imm;
      break;
    case BcOp::PushTry:
      g.tryStack.push_back(JSGenObj::TryEntry{in.imm, g.stack.size(), in.aux != 0});
      break;
    case BcOp::PopTry:
      if (!g.tryStack.empty())
        g.tryStack.pop_back();
      break;
    case BcOp::Throw: throwVal(popS());
    case BcOp::GetThrown: g.stack.push_back(thrownVal); break;
    case BcOp::NewObj: {
      u32 n = (u32)proto->objLits[in.imm].size();
      std::vector<JSVal> tmp(g.stack.end() - (ptrdiff_t)n, g.stack.end());
      g.stack.resize(g.stack.size() - n);
      JSVal o = js_new_obj(this, proto, in.imm, n ? tmp.data() : nullptr);
      gens[genObj].stack.push_back(o);
      break;
    }
    case BcOp::NewArr: {
      u32 n = in.imm;
      std::vector<JSVal> tmp(g.stack.end() - (ptrdiff_t)n, g.stack.end());
      g.stack.resize(g.stack.size() - n);
      JSVal a = js_new_arr(this, n, n ? tmp.data() : nullptr);
      gens[genObj].stack.push_back(a);
      break;
    }
    case BcOp::NewTyped: {
      JSVal r = js_new_typed(this, in.imm, g.stack.back());
      gens[genObj].stack.back() = r;
      break;
    }
    case BcOp::Closure: {
      JSProto* sub = proto->subProtos[in.imm];
      JSVal fn = js_closure(this, g.cl, sub, g.locals.data());
      gens[genObj].stack.push_back(fn);
      break;
    }
    case BcOp::SetClassProto: {
      JSVal base = popS(), ctor = popS();
      JSVal pr = js_set_class_proto(this, ctor, base);
      gens[genObj].stack.push_back(pr);
      break;
    }
    case BcOp::GetProp: {
      JSVal r = getProp(g.stack.back(), proto->propICs[in.imm].propId, &proto->propICs[in.imm]);
      gens[genObj].stack.back() = r;
      break;
    }
    case BcOp::SetProp: {
      JSVal v = popS();
      setProp(g.stack.back(), proto->propICs[in.imm].propId, v, &proto->propICs[in.imm]);
      gens[genObj].stack.back() = v;
      break;
    }
    case BcOp::DelProp: {
      JSVal r = delProp(g.stack.back(), in.imm);
      gens[genObj].stack.back() = r;
      break;
    }
    case BcOp::GetElem: {
      JSVal idx = popS();
      JSVal r = getElem(g.stack.back(), idx, &proto->elemICs[in.imm]);
      gens[genObj].stack.back() = r;
      break;
    }
    case BcOp::SetElem: {
      JSVal v = popS(), idx = popS();
      setElem(g.stack.back(), idx, v, &proto->elemICs[in.imm]);
      gens[genObj].stack.back() = v;
      break;
    }
    case BcOp::DelElem: {
      JSVal idx = popS();
      JSVal r = delElem(g.stack.back(), idx);
      gens[genObj].stack.back() = r;
      break;
    }
    case BcOp::GetSuperProp: {
      JSVal r = js_get_super_prop(this, g.cl, in.imm);
      gens[genObj].stack.push_back(r);
      break;
    }
    case BcOp::CallVal: {
      u32 n = in.aux;
      std::vector<JSVal> ca(g.stack.end() - (ptrdiff_t)n, g.stack.end());
      JSVal callee = g.stack[g.stack.size() - n - 1];
      g.stack.resize(g.stack.size() - n - 1);
      JSVal r = call(callee, JS_UNDEF, n ? ca.data() : nullptr, n);
      gens[genObj].stack.push_back(r);
      break;
    }
    case BcOp::CallMethod: {
      u32 n = in.aux;
      std::vector<JSVal> ca(g.stack.end() - (ptrdiff_t)n, g.stack.end());
      JSVal callee = g.stack[g.stack.size() - n - 1];
      JSVal tv = g.stack[g.stack.size() - n - 2];
      g.stack.resize(g.stack.size() - n - 2);
      JSVal r = call(callee, tv, n ? ca.data() : nullptr, n);
      gens[genObj].stack.push_back(r);
      break;
    }
    case BcOp::Construct: {
      u32 n = in.aux;
      std::vector<JSVal> ca(g.stack.end() - (ptrdiff_t)n, g.stack.end());
      JSVal ctor = g.stack[g.stack.size() - n - 1];
      g.stack.resize(g.stack.size() - n - 1);
      JSVal r = construct(ctor, n ? ca.data() : nullptr, n);
      gens[genObj].stack.push_back(r);
      break;
    }
    case BcOp::CallSuper: {
      u32 n = in.imm;
      std::vector<JSVal> ca(g.stack.end() - (ptrdiff_t)n, g.stack.end());
      g.stack.resize(g.stack.size() - n);
      JSVal r = js_call_super(this, g.cl, g.thisVal, n, n ? ca.data() : nullptr);
      gens[genObj].stack.push_back(r);
      break;
    }
    case BcOp::CallSpread: {
      JSVal argArr = popS(), tv = popS(), r = JS_UNDEF;
      if (in.imm == 3) {
        JSArray* a = isTag(argArr, TAG_ARR) ? asPtr<JSArray>(argArr) : nullptr;
        r = js_call_super(this, g.cl, tv, a ? a->len : 0, a ? a->data : nullptr);
      } else {
        JSVal callee = popS();
        r = js_call_spread(this, in.imm, callee, tv, argArr);
      }
      gens[genObj].stack.push_back(r);
      break;
    }
    case BcOp::CollectRest:
      g.locals[in.aux] = js_collect_rest(this, g.restArgs.empty() ? nullptr : g.restArgs.data(), g.restArgs.size(), in.imm);
      break;
    case BcOp::ArrPush: {
      JSVal v = popS();
      JSVal r = js_arr_push(this, g.stack.back(), v);
      gens[genObj].stack.back() = r;
      break;
    }
    case BcOp::Math: {
      if (in.imm <= M_CLZ32) {
        double x = toNumber(g.stack.back());
        g.stack.back() = in.imm == M_SQRT    ? fromNum(std::sqrt(x))
                         : in.imm == M_ABS   ? fromNum(std::fabs(x))
                         : in.imm == M_FLOOR ? fromNum(std::floor(x))
                         : in.imm == M_CEIL  ? fromNum(std::ceil(x))
                                             : fromNum((double)((uint32_t)toInt32(g.stack.back()) == 0 ? 32 : __builtin_clz((uint32_t)toInt32(g.stack.back()))));
      } else {
        JSVal bv = popS(), av = g.stack.back();
        if (in.imm == M_IMUL)
          g.stack.back() = fromNum((double)(int32_t)((uint32_t)toInt32(av) * (uint32_t)toInt32(bv)));
        else {
          double a = toNumber(av), b = toNumber(bv);
          g.stack.back() = fromNum((std::isnan(a) || std::isnan(b)) ? std::nan("") : (in.imm == M_MIN ? std::fmin(a, b) : std::fmax(a, b)));
        }
      }
      break;
    }
    case BcOp::GetKeys: {
      JSVal r = js_get_keys(this, g.stack.back());
      gens[genObj].stack.back() = r;
      break;
    }
    case BcOp::IterStart: {
      JSVal r = js_iter_start(this, g.stack.back());
      gens[genObj].stack.back() = r;
      break;
    }
    case BcOp::IterLen: g.stack.back() = js_iter_len(g.stack.back()); break;
    case BcOp::GetIter: {
      JSVal r = js_get_iter(this, g.stack.back());
      gens[genObj].stack.back() = r;
      break;
    }
    case BcOp::SliceRest: {
      JSVal r = js_slice_rest(this, g.stack.back(), in.imm);
      gens[genObj].stack.back() = r;
      break;
    }
    case BcOp::ObjRest: {
      JSVal r = js_obj_rest(this, g.stack.back(), proto, in.imm);
      gens[genObj].stack.back() = r;
      break;
    }
    case BcOp::CopyProps: {
      JSVal src = popS();
      JSVal r = js_copy_props(this, g.stack.back(), src);
      gens[genObj].stack.back() = r;
      break;
    }
    case BcOp::DefAccessor: {
      JSVal fn = popS();
      JSVal r = js_def_accessor(this, g.stack.back(), in.imm, fn, in.aux);
      gens[genObj].stack.back() = r;
      break;
    }
    case BcOp::NewRegex: {
      JSVal r = js_new_regex(this, proto, in.imm);
      gens[genObj].stack.push_back(r);
      break;
    }
    case BcOp::ToStr: {
      JSVal r = js_tostr(this, g.stack.back());
      gens[genObj].stack.back() = r;
      break;
    }
    case BcOp::Concat: {
      u32 n = in.imm;
      std::vector<JSVal> tmp(g.stack.end() - (ptrdiff_t)n, g.stack.end());
      g.stack.resize(g.stack.size() - n);
      JSVal s = js_concat(this, n, n ? tmp.data() : nullptr);
      gens[genObj].stack.push_back(s);
      break;
    }
    case BcOp::Yield: {
      JSVal yv = popS();
      g.state = JSGenObj::GEN_SUSPENDED_YIELD;
      errTop = ef.prev;
      JSVal res = makeIterResult(yv, false);
      gcTop = gf.prev;
      return res;
    }
    case BcOp::Await: {
      JSVal av = popS();
      g.state = JSGenObj::GEN_SUSPENDED_YIELD;
      errTop = ef.prev;
      JSVal pr = natPromiseResolve(this, JS_UNDEF, &av, 1);
      JSClosure* onF = newClosure(nullptr, natAsyncFulfilled, 1);
      onF->upvals[0] = newUpval(fromPtr(TAG_OBJ, genObj));
      JSClosure* onR = newClosure(nullptr, natAsyncRejected, 1);
      onR->upvals[0] = newUpval(fromPtr(TAG_OBJ, genObj));
      promiseThen(asPtr<JSObject>(pr), fromPtr(TAG_FUNC, onF), fromPtr(TAG_FUNC, onR));
      gcTop = gf.prev;
      return JS_UNDEF;
    }
    case BcOp::Ret: {
      JSVal rv = popS();
      g.state = JSGenObj::GEN_COMPLETED;
      errTop = ef.prev;
      if (g.isAsync) {
        resolvePromise(g.promiseObj, rv);
        gcTop = gf.prev;
        return JS_UNDEF;
      }
      JSVal res = makeIterResult(rv, true);
      gcTop = gf.prev;
      return res;
    }
    }
  }
  JSGenObj& gend = gens[genObj];
  gend.state = JSGenObj::GEN_COMPLETED;
  errTop = ef.prev;
  if (gend.isAsync) {
    resolvePromise(gend.promiseObj, JS_UNDEF);
    gcTop = gf.prev;
    return JS_UNDEF;
  }
  JSVal res = makeIterResult(JS_UNDEF, true);
  gcTop = gf.prev;
  return res;
}

void JSRuntime::stepAsync(JSObject* asyncObj, ResumeKind kind, JSVal arg) {
  stepGen(asyncObj, kind, arg);
}

JSVal JSRuntime::evalSource(std::string_view src, bool returnLastExpr) {
  Parser parser(src, this);
  Ast* prog = parser.parseProgram();
  Compiler comp(*this);
  JSProto* p = comp.compileProgram(prog, returnLastExpr);
  JSClosure* cl = newClosure(p);
  return runFunc(cl, JS_UNDEF, nullptr, 0);
}

JSVal JSRuntime::requireModule(std::string_view reqPath) {
  namespace fs = std::filesystem;
  fs::path p(reqPath);
  if (p.is_relative())
    p = fs::path(currentDir) / p;
  if (!fs::exists(p) && p.extension().empty()) {
    fs::path pjs = p;
    pjs += ".js";
    if (fs::exists(pjs))
      p = pjs;
  }
  std::error_code ec;
  fs::path canon = fs::weakly_canonical(p, ec);
  std::string absPath = ec ? p.string() : canon.string();
  u32 cachePid = internProp(absPath);
  if (shapes[requireCacheObj->shapeId].propSlot.count(cachePid)) {
    JSVal cachedMod = getObjProp(requireCacheObj, cachePid);
    return getProp(cachedMod, internProp("exports"));
  }
  std::ifstream ifs(absPath);
  if (!ifs)
    throwVal(newErrorObj("Error", "Cannot find module '" + std::string(reqPath) + "'"));
  std::ostringstream ss;
  ss << ifs.rdbuf();
  std::string fileSrc = ss.str();

  JSObject* expObj = newObject(0, objProto);
  JSObject* modObj = newObject(0, objProto);
  JSVal expV = fromPtr(TAG_OBJ, expObj), modV = fromPtr(TAG_OBJ, modObj);
  JSVal roots[2] = {expV, modV};
  GcFrame gf{gcTop, roots, 2};
  gcTop = &gf;
  setObjProp(modObj, internProp("exports"), expV);
  setObjProp(requireCacheObj, cachePid, modV);

  std::string wrapped = "(function(exports, require, module, __filename, __dirname) {\n" + fileSrc + "\n})";
  JSVal fn = evalSource(wrapped, true);
  std::string prevDir = currentDir;
  std::string modDir = fs::path(absPath).parent_path().string();
  if (modDir.empty())
    modDir = ".";
  currentDir = modDir;

  ErrFrame ef;
  ef.prev = errTop;
  ef.savedGcTop = gcTop;
  ef.savedVTop = vtop;
  errTop = &ef;
  if (setjmp(ef.env) == 0) {
    JSVal args[5] = {expV, requireVal, modV, fromPtr(TAG_STR, newString(absPath)), fromPtr(TAG_STR, newString(modDir))};
    call(fn, expV, args, 5);
    errTop = ef.prev;
    currentDir = prevDir;
  } else {
    errTop = ef.prev;
    currentDir = prevDir;
    gcTop = gf.prev;
    throwVal(thrownVal);
  }
  JSVal res = getObjProp(modObj, internProp("exports"));
  gcTop = gf.prev;
  return res;
}

JSVal JSRuntime::call(JSVal callee, JSVal thisVal, const JSVal* args, u32 argc) {
  if (isTag(callee, TAG_OBJ) && (asPtr<JSObject>(callee)->flags & OBJ_PROXY))
    return proxyApply(asPtr<JSObject>(callee), thisVal, args, argc);
  if (!isTag(callee, TAG_FUNC))
    return JS_UNDEF;
  JSClosure* cl = asPtr<JSClosure>(callee);
  if (cl->native) {
    if (cl->nupvals) {
      JSClosure* prev = curNativeCl;
      curNativeCl = cl;
      JSVal r = cl->native(this, thisVal, args, argc);
      curNativeCl = prev;
      return r;
    }
    return cl->native(this, thisVal, args, argc);
  }
  return runFunc(cl, thisVal, args, argc);
}

JSVal JSRuntime::construct(JSVal ctorVal, const JSVal* args, u32 argc) {
  if (isTag(ctorVal, TAG_OBJ) && (asPtr<JSObject>(ctorVal)->flags & OBJ_PROXY))
    return proxyConstruct(asPtr<JSObject>(ctorVal), args, argc, ctorVal);
  if (!isTag(ctorVal, TAG_FUNC))
    return JS_UNDEF;
  JSClosure* cl = asPtr<JSClosure>(ctorVal);
  if (cl->native) {
    if (cl == symCtor)
      throwTypeError("Symbol is not a constructor");
    if (cl == bigIntCtor)
      throwTypeError("BigInt is not a constructor");
    bool isDirect = (cl == objectCtor || cl == arrayCtor || cl == f64Ctor || cl == i32Ctor ||
                     cl == u8Ctor || cl == f32Ctor || cl == u32Ctor || cl == i16Ctor ||
                     cl == u16Ctor || cl == i8Ctor || cl == stringCtor || cl == numberCtor ||
                     cl == mapCtor || cl == setCtor || cl == reCtor || cl == promiseCtor ||
                     cl == weakMapCtor || cl == weakSetCtor || cl == abCtor || cl == dvCtor ||
                     cl == proxyCtor || cl == fnCtor);
    if (cl == errorCtor || cl == typeErrorCtor || cl == rangeErrorCtor || cl == syntaxErrorCtor ||
        (!isDirect && cl->props && getObjProp(cl->props, propPrototype) == fromPtr(TAG_OBJ, objProto))) {
      JSObject* o = newObject(0, objProto);
      JSVal ov = fromPtr(TAG_OBJ, o);
      GcFrame gf{gcTop, &ov, 1};
      gcTop = &gf;
      JSVal r = cl->native(this, ov, args, argc);
      gcTop = gf.prev;
      return isObjectLike(r) ? r : ov;
    }
    return cl->native(this, JS_UNDEF, args, argc);
  }
  maybeGC();
  JSObject* protoObj = objProto;
  if (cl->props) {
    JSVal pv = getObjProp(cl->props, propPrototype);
    if (isTag(pv, TAG_OBJ))
      protoObj = asPtr<JSObject>(pv);
  }
  JSObject* obj = newObject(0, protoObj);
  JSVal ov = fromPtr(TAG_OBJ, obj);
  GcFrame gf{gcTop, &ov, 1};
  gcTop = &gf;
  JSVal ret = runFunc(cl, ov, args, argc);
  gcTop = gf.prev;
  if (isObjectLike(ret))
    return ret;
  return ov;
}

JSVal JSRuntime::runFunc(JSClosure* cl, JSVal thisVal, const JSVal* args, u32 argc) {
  JSProto* proto = cl->proto;
  if (proto->isGen || proto->isAsync) {
    maybeGC();
    JSObject* gObj = newObject(0, proto->isGen ? genProto : objProto);
    gObj->flags |= OBJ_NATIVE;
    JSGenObj g;
    g.cl = cl;
    g.thisVal = thisVal;
    g.isAsync = proto->isAsync;
    g.locals.assign(proto->nlocals, JS_UNDEF);
    for (u32 i = 0; i < proto->nparams && i < argc; i++)
      g.locals[i] = args[i];
    if (proto->hasRest && argc > 0)
      g.restArgs.assign(args, args + argc);
    if (proto->isAsync) {
      JSObject* pObj = newPromise();
      g.promiseObj = pObj;
      gens[gObj] = std::move(g);
      JSVal pv = fromPtr(TAG_OBJ, pObj);
      JSVal r[2] = {pv, fromPtr(TAG_OBJ, gObj)};
      GcFrame gf{gcTop, r, 2};
      gcTop = &gf;
      stepAsync(gObj, RESUME_NEXT, JS_UNDEF);
      gcTop = gf.prev;
      return pv;
    }
    gens[gObj] = std::move(g);
    return fromPtr(TAG_OBJ, gObj);
  }
  if (jitEnabled && !proto->hasTry) {
    bool ready = proto->hasLoops ? (++proto->callCount >= 2 && (proto->totalBackedges >= 200 || proto->callCount >= 128))
                                 : (++proto->callCount >= 1024);
    if (!proto->jitEntry && !proto->jitTried && proto->id > 0 && ready)
      jitCompileBatch(proto);
    if (proto->jitEntry)
      return proto->jitEntry(this, cl, thisVal, args, argc);
  }

  size_t savedTop = vtop;
  size_t need = savedTop + 2 + proto->nlocals + 64;
  if (need > vstack.size())
    vstack.resize(std::max(vstack.size() * 2, need), JS_UNDEF);
  vstack[savedTop] = fromPtr(TAG_FUNC, cl);
  vstack[savedTop + 1] = thisVal;
  size_t locBase = savedTop + 2;
  for (u32 i = 0; i < proto->nlocals; i++)
    vstack[locBase + i] = (i < proto->nparams && i < argc) ? args[i] : JS_UNDEF;
  vtop = locBase + proto->nlocals;
  size_t stBase = vtop;

  auto push = [&](JSVal v) {
    if (vtop >= vstack.size())
      vstack.resize(vstack.size() * 2, JS_UNDEF);
    vstack[vtop++] = v;
  };
  auto pop = [&]() { return vstack[--vtop]; };
  auto top = [&]() -> JSVal& { return vstack[vtop - 1]; };

  struct LocalTry {
    ErrFrame ef;
    size_t depth;
  };
  std::deque<LocalTry> tryStack;

  const auto& code = proto->code;
  for (size_t pc = 0; pc < code.size();) {
    const BcInst& in = code[pc++];
    switch (in.op) {
    case BcOp::PushNum: push(fromNum(proto->nums[in.imm])); break;
    case BcOp::PushVal: push(proto->vals[in.imm]); break;
    case BcOp::PushThis: push(thisVal); break;
    case BcOp::Pop: vtop--; break;
    case BcOp::Dup: {
      JSVal v = top();
      push(v);
      break;
    }
    case BcOp::Dup2: {
      JSVal a = vstack[vtop - 2], b = vstack[vtop - 1];
      push(a);
      push(b);
      break;
    }
    case BcOp::Swap: std::swap(vstack[vtop - 1], vstack[vtop - 2]); break;
    case BcOp::LoadLocal: push(vstack[locBase + in.imm]); break;
    case BcOp::StoreLocal: vstack[locBase + in.imm] = top(); break;
    case BcOp::AllocUpval:
      maybeGC();
      vstack[locBase + in.imm] = fromPtr(TAG_UPVAL, newUpval(JS_UNDEF));
      break;
    case BcOp::LoadCell: push(asPtr<Upval>(vstack[locBase + in.imm])->val); break;
    case BcOp::StoreCell: asPtr<Upval>(vstack[locBase + in.imm])->val = top(); break;
    case BcOp::LoadUpval: push(cl->upvals[in.imm]->val); break;
    case BcOp::StoreUpval: cl->upvals[in.imm]->val = top(); break;
    case BcOp::LoadGlobal: push(globals[in.imm]); break;
    case BcOp::StoreGlobal:
      if (in.imm < globalConst.size() && globalConst[in.imm] == 1 && globals[in.imm] != JS_UNDEF)
        globalConst[in.imm] = 2;
      globals[in.imm] = top();
      break;
    case BcOp::BinOp: {
      JSVal b = pop();
      top() = evalBin(in.imm, top(), b);
      break;
    }
    case BcOp::UnOp:
      top() = evalUn(in.imm, top());
      break;
    case BcOp::Jmp: {
      u32 tgt = in.imm;
      if (tgt < pc)
        proto->totalBackedges++;
      if (tgt < pc && vtop == stBase && jitEnabled && !proto->hasTry) {
        auto it = proto->osrEntries.find(tgt);
        if (it == proto->osrEntries.end() && !proto->osrTried.count(tgt)) {
          if (proto->osrThresh == 0) {
            if (proto->id == 0) {
              proto->osrThresh = 2048u;
            } else {
              u32 callHeavy = 0;
              for (const BcInst& bi : proto->code)
                if (bi.op == BcOp::NewObj || bi.op == BcOp::NewArr || bi.op == BcOp::Concat ||
                    bi.op == BcOp::IterStart || bi.op == BcOp::CallMethod || bi.op == BcOp::CallVal ||
                    bi.op == BcOp::Construct)
                  callHeavy++;
              u32 extra = proto->code.size() > 160 ? (u32)(proto->code.size() - 160) * (callHeavy >= 8 ? 32u : 2u) : 0u;
              proto->osrThresh = 256u + extra;
            }
          }
          if (++proto->backedgeHits[tgt] >= proto->osrThresh) {
            proto->osrTried.insert(tgt);
            jitCompileBatch(proto, tgt);
            it = proto->osrEntries.find(tgt);
          }
        }
        if (it != proto->osrEntries.end()) {
          std::vector<JSVal> locCopy(vstack.begin() + (ptrdiff_t)locBase,
                                     vstack.begin() + (ptrdiff_t)(locBase + proto->nlocals));
          GcFrame gf{gcTop, locCopy.data(), locCopy.size()};
          gcTop = &gf;
          JSVal rv = it->second(this, cl, thisVal, locCopy.data());
          gcTop = gf.prev;
          vtop = savedTop;
          return rv;
        }
      }
      pc = tgt;
      break;
    }
    case BcOp::JmpFalse:
      if (!isTruthy(pop()))
        pc = in.imm;
      break;
    case BcOp::JmpTrue:
      if (isTruthy(pop()))
        pc = in.imm;
      break;
    case BcOp::JmpNotNullish:
      if (!isNullish(pop()))
        pc = in.imm;
      break;
    case BcOp::PushTry: {
      tryStack.emplace_back();
      LocalTry& lt = tryStack.back();
      lt.depth = tryStack.size() - 1;
      lt.ef.prev = errTop;
      lt.ef.savedGcTop = gcTop;
      lt.ef.savedVTop = vtop;
      lt.ef.catchPc = in.imm;
      lt.ef.proto = proto;
      errTop = &lt.ef;
      if (setjmp(lt.ef.env) != 0) {
        errTop = lt.ef.prev;
        pc = lt.ef.catchPc;
        tryStack.resize(lt.depth);
      }
      break;
    }
    case BcOp::PopTry:
      if (!tryStack.empty()) {
        errTop = tryStack.back().ef.prev;
        tryStack.pop_back();
      }
      break;
    case BcOp::Throw: throwVal(pop());
    case BcOp::GetThrown: push(thrownVal); break;
    case BcOp::NewObj: {
      u32 n = (u32)proto->objLits[in.imm].size();
      JSVal o = js_new_obj(this, proto, in.imm, n ? &vstack[vtop - n] : nullptr);
      vtop -= n;
      push(o);
      break;
    }
    case BcOp::NewArr: {
      JSVal a = js_new_arr(this, in.imm, in.imm ? &vstack[vtop - in.imm] : nullptr);
      vtop -= in.imm;
      push(a);
      break;
    }
    case BcOp::NewTyped: top() = js_new_typed(this, in.imm, top()); break;
    case BcOp::Closure: {
      JSProto* sub = proto->subProtos[in.imm];
      push(js_closure(this, cl, sub, &vstack[locBase]));
      break;
    }
    case BcOp::SetClassProto: {
      JSVal base = pop();
      JSVal ctor = pop();
      push(js_set_class_proto(this, ctor, base));
      break;
    }
    case BcOp::GetProp:
      top() = getProp(top(), proto->propICs[in.imm].propId, &proto->propICs[in.imm]);
      break;
    case BcOp::SetProp: {
      JSVal v = pop();
      setProp(top(), proto->propICs[in.imm].propId, v, &proto->propICs[in.imm]);
      top() = v;
      break;
    }
    case BcOp::DelProp: top() = delProp(top(), in.imm); break;
    case BcOp::GetElem: {
      JSVal idx = pop();
      top() = getElem(top(), idx, &proto->elemICs[in.imm]);
      break;
    }
    case BcOp::SetElem: {
      JSVal v = pop(), idx = pop();
      setElem(top(), idx, v, &proto->elemICs[in.imm]);
      top() = v;
      break;
    }
    case BcOp::DelElem: {
      JSVal idx = pop();
      top() = delElem(top(), idx);
      break;
    }
    case BcOp::GetSuperProp: push(js_get_super_prop(this, cl, in.imm)); break;
    case BcOp::CallVal: {
      u32 n = in.aux;
      JSVal callee = vstack[vtop - n - 1];
      CallIC* ic = &proto->callICs[in.imm];
      recCall(ic, callee);
      JSVal r = call(callee, JS_UNDEF, n ? &vstack[vtop - n] : nullptr, n);
      vtop -= (n + 1);
      push(r);
      break;
    }
    case BcOp::CallMethod: {
      u32 n = in.aux;
      JSVal tv = vstack[vtop - n - 2], callee = vstack[vtop - n - 1];
      CallIC* ic = &proto->callICs[in.imm];
      recCall(ic, callee);
      JSVal r = call(callee, tv, n ? &vstack[vtop - n] : nullptr, n);
      vtop -= (n + 2);
      push(r);
      break;
    }
    case BcOp::Construct: {
      u32 n = in.aux;
      JSVal ctor = vstack[vtop - n - 1];
      CallIC* ic = &proto->callICs[in.imm];
      recCall(ic, ctor);
      JSVal r = construct(ctor, n ? &vstack[vtop - n] : nullptr, n);
      vtop -= (n + 1);
      push(r);
      break;
    }
    case BcOp::CallSuper: {
      u32 n = in.imm;
      JSVal r = js_call_super(this, cl, thisVal, n, n ? &vstack[vtop - n] : nullptr);
      vtop -= n;
      push(r);
      break;
    }
    case BcOp::CallSpread: {
      JSVal argArr = pop();
      JSVal tv = pop();
      JSVal r = JS_UNDEF;
      if (in.imm == 3) {
        JSArray* a = isTag(argArr, TAG_ARR) ? asPtr<JSArray>(argArr) : nullptr;
        r = js_call_super(this, cl, tv, a ? a->len : 0, a ? a->data : nullptr);
      } else {
        JSVal callee = pop();
        r = js_call_spread(this, in.imm, callee, tv, argArr);
      }
      push(r);
      break;
    }
    case BcOp::CollectRest:
      vstack[locBase + in.aux] = js_collect_rest(this, args, argc, in.imm);
      break;
    case BcOp::ArrPush: {
      JSVal v = pop();
      top() = js_arr_push(this, top(), v);
      break;
    }
    case BcOp::Math: {
      if (in.imm <= M_CLZ32) {
        double x = toNumber(top());
        if (in.imm == M_SQRT)
          top() = fromNum(std::sqrt(x));
        else if (in.imm == M_ABS)
          top() = fromNum(std::fabs(x));
        else if (in.imm == M_FLOOR)
          top() = fromNum(std::floor(x));
        else if (in.imm == M_CEIL)
          top() = fromNum(std::ceil(x));
        else {
          uint32_t u = (uint32_t)toInt32(top());
          top() = fromNum((double)(u == 0 ? 32 : __builtin_clz(u)));
        }
      } else {
        JSVal bv = pop(), av = top();
        if (in.imm == M_IMUL) {
          top() = fromNum((double)(int32_t)((uint32_t)toInt32(av) * (uint32_t)toInt32(bv)));
        } else {
          double a = toNumber(av), b = toNumber(bv);
          top() = fromNum((std::isnan(a) || std::isnan(b)) ? std::nan("") : (in.imm == M_MIN ? std::fmin(a, b) : std::fmax(a, b)));
        }
      }
      break;
    }
    case BcOp::GetKeys: top() = js_get_keys(this, top()); break;
    case BcOp::IterStart: top() = js_iter_start(this, top()); break;
    case BcOp::IterLen: top() = js_iter_len(top()); break;
    case BcOp::GetIter: top() = js_get_iter(this, top()); break;
    case BcOp::Await:
    case BcOp::Yield: break;
    case BcOp::SliceRest: top() = js_slice_rest(this, top(), in.imm); break;
    case BcOp::ObjRest: top() = js_obj_rest(this, top(), proto, in.imm); break;
    case BcOp::CopyProps: {
      JSVal src = pop();
      top() = js_copy_props(this, top(), src);
      break;
    }
    case BcOp::DefAccessor: {
      JSVal fn = pop();
      top() = js_def_accessor(this, top(), in.imm, fn, in.aux);
      break;
    }
    case BcOp::NewRegex: push(js_new_regex(this, proto, in.imm)); break;
    case BcOp::ToStr: top() = js_tostr(this, top()); break;
    case BcOp::Concat: {
      JSVal s = js_concat(this, in.imm, in.imm ? &vstack[vtop - in.imm] : nullptr);
      vtop -= in.imm;
      push(s);
      break;
    }
    case BcOp::Ret: {
      JSVal rv = pop();
      while (!tryStack.empty()) {
        errTop = tryStack.back().ef.prev;
        tryStack.pop_back();
      }
      vtop = savedTop;
      return rv;
    }
    }
  }
  while (!tryStack.empty()) {
    errTop = tryStack.back().ef.prev;
    tryStack.pop_back();
  }
  vtop = savedTop;
  return JS_UNDEF;
}

// --- High-Performance RIR SSA JIT Compiler (using librivr.a) ---

struct BatchEntry {
  JSProto* proto = nullptr;
  u32 fastIdx = 0;
  bool fixedArity = false;
  bool canAlloc = false;
  bool hasOsrParam = false;
};

struct JitLower {
  JSRuntime& rt;
  IRModule& M;
  const Target& T;
  const std::unordered_map<JSProto*, BatchEntry>& batchMap;
  const std::unordered_map<JSProto*, u32>& numFuncs;
  const std::unordered_map<JSProto*, u32>& extJitSyms;
  bool usedNumericOpt = false;
  bool usedUnboxedLoop = false;

  // Disjoint TBAA classes for JS VM heap/runtime structures (safe under strictAlias=1)
  enum JsTbaa : u8 {
    TC_LOCAL_W = 40,
    TC_LOCAL_F = 41,
    TC_OBJ_SHAPE = 42,
    TC_OBJ_FLAGS = 43,
    TC_OBJ_PROTO = 44,
    TC_OBJ_SLOTS_PTR = 45,
    TC_OBJ_SLOT = 46,
    TC_ARR_HDR = 47,
    TC_ARR_DATA = 48,
    TC_EPOCH = 49,
    TC_GLOBAL = 50,
    TC_UPVAL_PTR = 51,
    TC_UPVAL_VAL = 52,
    TC_GC_STATE = 53,
    TC_BUMP = 54,
    TC_TA_DATA = 55,
  };

  enum {
    H_GETP,
    H_SETP,
    H_DELP,
    H_GETE,
    H_SETE,
    H_DELE,
    H_BIN,
    H_UNOP,
    H_FMOD,
    H_POW,
    H_TYPEOF,
    H_TRUTHY,
    H_NEWINST,
    H_NEWO,
    H_NEWA,
    H_NEWT,
    H_ALLOCUV,
    H_CLOSURE,
    H_SETCLS,
    H_GETSUP,
    H_CALLV,
    H_CONSTRUCT,
    H_CALLSUP,
    H_CALLSPR,
    H_REST,
    H_PUSH,
    H_KEYS,
    H_ITERSTART,
    H_ITERLEN,
    H_GETITER,
    H_SLICEREST,
    H_OBJREST,
    H_COPYPROPS,
    H_DEFACC,
    H_NEWREGEX,
    H_TOSTR,
    H_CONCAT,
    H_THROW,
    H_COUNT
  };
  u32 h[H_COUNT] = {};

  static IRFunc* addIRFunc(IRModule& M, const char* name, u8 retTy, std::initializer_list<u8> ptys, bool exp) {
    IRFunc* f = M.A.make<IRFunc>();
    f->name = strtab.intern(name);
    f->index = M.funcs.n;
    f->retTy = retTy;
    f->retVal = (retTy != IT_VOID);
    f->exported = exp;
    for (u8 t : ptys)
      f->paramTy.push(t);
    f->nparams = f->paramTy.n;
    M.funcs.push(f);
    return f;
  }
  static Inst* kW(IRFunc* f, Block* b, i64 v) { return f->emitConstEnd(b, v, IT_W); }
  static Inst* kF(IRFunc* f, Block* b, double d) { return f->emitConstEnd(b, f64Bits(d), IT_F64); }
  static Inst* un(IRFunc* f, Block* b, Op op, u8 ty, Inst* a) { return f->emitEnd(b, op, ty, IRFunc::zeroLoc, a); }
  static Inst* bin(IRFunc* f, Block* b, Op op, u8 ty, Inst* a, Inst* y) { return f->emitEnd(b, op, ty, IRFunc::zeroLoc, a, y); }
  static Inst* ld(IRFunc* f, Block* b, Inst* p, u8 ty = IT_W, u8 sz = 8, bool sgn = false, u8 tc = TC_ANY) {
    Inst* l = un(f, b, Op::Load, ty, p);
    l->size = sz;
    l->sign = sgn;
    l->tc = tc;
    return l;
  }
  static void st(IRFunc* f, Block* b, Inst* p, Inst* v, u8 sz = 8, u8 tc = TC_ANY) {
    Inst* s = bin(f, b, Op::Store, IT_VOID, p, v);
    s->size = sz;
    s->tc = tc;
  }
  static Inst* condBr(IRFunc* f, Block* from, Inst* c, Block* t, Block* e, u32 prob = 0) {
    Inst* br = irEmitCondBr(f, from, c, t, e, IRFunc::zeroLoc);
    if (prob)
      br->aux = prob;
    return br;
  }
  static Inst* callH(IRFunc* f, Block* b, u32 idx, std::initializer_list<Inst*> args, u8 retTy = IT_W) {
    Inst* c = f->emitEnd(b, Op::Call, retTy);
    c->imm = idx;
    for (Inst* a : args)
      addArg(c, a);
    return c;
  }
  static Inst* isNumIR(IRFunc* f, Block* b, Inst* v) { return bin(f, b, Op::LtU, IT_W, v, kW(f, b, (i64)TAG_PRIM)); }
  static Inst* tagEq(IRFunc* f, Block* b, Inst* v, JSVal t) {
    return bin(f, b, Op::Eq, IT_W, bin(f, b, Op::And, IT_W, v, kW(f, b, (i64)TAG_MASK)), kW(f, b, (i64)t));
  }
  static Inst* isBigIntPtrIR(IRFunc* f, Block* b, Inst* v) {
    return bin(f, b, Op::Eq, IT_W, bin(f, b, Op::And, IT_W, v, kW(f, b, (i64)BIGINT_MASK)), kW(f, b, (i64)TAG_BIGINT_PREFIX));
  }
  static Inst* ptrOf(IRFunc* f, Block* b, Inst* v) { return bin(f, b, Op::And, IT_W, v, kW(f, b, (i64)PTR_MASK)); }
  static Inst* fToI(IRFunc* f, Block* b, Inst* x) {
    Inst* r = un(f, b, Op::FToI, IT_W, x);
    r->sign = true;
    return r;
  }
  static Inst* iToF(IRFunc* f, Block* b, Inst* x) {
    Inst* r = un(f, b, Op::IToF, IT_F64, x);
    r->sign = true;
    return r;
  }
  static Inst* ext32(IRFunc* f, Block* b, Op op, Inst* x) {
    Inst* r = un(f, b, op, IT_W, x);
    r->imm = 32;
    return r;
  }

  template <class F1, class F2>
  Inst* fastSlow(IRFunc* f, Block*& cur, Inst* cond, F1 fastFn, F2 slowFn, u32 prob = 999, u8 resTy = IT_W) {
    Block *bF = f->newBlock(nullptr), *bS = f->newBlock(nullptr), *bM = f->newBlock(nullptr);
    condBr(f, cur, cond, bF, bS, prob);
    Block* eF = bF;
    Inst* rF = fastFn(eF);
    irEmitBr(f, eF, bM, IRFunc::zeroLoc);
    Block* eS = bS;
    Inst* rS = slowFn(eS);
    irEmitBr(f, eS, bM, IRFunc::zeroLoc);
    cur = bM;
    Inst* phi = f->emitEnd(bM, Op::Phi, resTy);
    addArg(phi, rF);
    addArg(phi, rS);
    return phi;
  }

  static Inst* emitBinF64(IRFunc* f, Block* b, u32 sub, Inst* af, Inst* bf) {
    if (sub <= B_DIV)
      return bin(f, b, sub == B_ADD ? Op::FAdd : sub == B_SUB ? Op::FSub
                                             : sub == B_MUL   ? Op::FMul
                                                              : Op::FDiv,
                 IT_F64, af, bf);
    Inst *ai = fToI(f, b, af), *bi = fToI(f, b, bf), *r = nullptr;
    if (sub <= B_AND)
      r = ext32(f, b, Op::SExt, bin(f, b, sub == B_OR ? Op::Or : sub == B_XOR ? Op::Xor
                                                                              : Op::And,
                                    IT_W, ai, bi));
    else {
      Inst* sh = bin(f, b, Op::And, IT_W, bi, kW(f, b, 31));
      r = sub == B_USHR  ? bin(f, b, Op::ShrL, IT_W, ext32(f, b, Op::ZExt, ai), sh)
          : sub == B_SHR ? bin(f, b, Op::ShrA, IT_W, ext32(f, b, Op::SExt, ai), sh)
                         : ext32(f, b, Op::SExt, bin(f, b, Op::Shl, IT_W, ai, sh));
    }
    return iToF(f, b, r);
  }

  // Exact bit-identical inline fmod for positive integer domain (0 <= a < 2^52, 1 <= b <= 2^31-1);
  // uses native 64-bit Op::RemS (3-cycle magic multiply-shift for constant divisors!) and falls back
  // to std::fmod (H_FMOD) on negatives, non-integers, or out-of-range values.
  Inst* emitFmodF64(IRFunc* f, Block*& cur, Inst* af, Inst* bf) {
    Inst* fa = un(f, cur, Op::FRound, IT_F64, af);
    fa->imm = FR_FLOOR;
    Inst* aOk = bin(f, cur, Op::And, IT_W,
                    bin(f, cur, Op::And, IT_W,
                        bin(f, cur, Op::FLe, IT_W, kF(f, cur, 0.0), af),
                        bin(f, cur, Op::FLt, IT_W, af, kF(f, cur, 4503599627370496.0))),
                    bin(f, cur, Op::FEq, IT_W, fa, af));
    i64 constDiv = 0;
    if (bf->op == Op::Const) {
      double bd = 0.0;
      memcpy(&bd, &bf->imm, 8);
      if (bd >= 1.0 && bd <= 2147483647.0 && bd == std::floor(bd))
        constDiv = (i64)bd;
    }
    Inst* ok = aOk;
    if (!constDiv) {
      Inst* fb = un(f, cur, Op::FRound, IT_F64, bf);
      fb->imm = FR_FLOOR;
      ok = bin(f, cur, Op::And, IT_W, aOk,
               bin(f, cur, Op::And, IT_W,
                   bin(f, cur, Op::And, IT_W,
                       bin(f, cur, Op::FLe, IT_W, kF(f, cur, 1.0), bf),
                       bin(f, cur, Op::FLe, IT_W, bf, kF(f, cur, 2147483647.0))),
                   bin(f, cur, Op::FEq, IT_W, fb, bf)));
    }
    return fastSlow(f, cur, ok, [&](Block*& bl) {
      Inst* ai = fToI(f, bl, af);
      Inst* bi = constDiv ? kW(f, bl, constDiv) : fToI(f, bl, bf);
      Inst* r = bin(f, bl, Op::RemS, IT_W, ai, bi);
      r->noOvf = true;
      return iToF(f, bl, r); }, [&](Block*& bl) { return callH(f, bl, h[H_FMOD], {af, bf}, IT_F64); }, 999, IT_F64);
  }

  static Inst* emitMathF64(IRFunc* f, Block* b, u32 sub, Inst* a, Inst* y = nullptr) {
    if (sub <= M_CEIL) {
      Inst* r = un(f, b, sub == M_SQRT ? Op::FSqrt : sub == M_ABS ? Op::FAbs
                                                                  : Op::FRound,
                   IT_F64, a);
      if (sub == M_FLOOR)
        r->imm = FR_FLOOR;
      else if (sub == M_CEIL)
        r->imm = FR_CEIL;
      return r;
    }
    if (sub == M_CLZ32) {
      Inst* c = un(f, b, Op::Clz, IT_W, ext32(f, b, Op::ZExt, fToI(f, b, a)));
      c->imm = 32;
      return iToF(f, b, c);
    }
    if (sub == M_IMUL)
      return iToF(f, b, ext32(f, b, Op::SExt, bin(f, b, Op::Mul, IT_W, fToI(f, b, a), fToI(f, b, y))));
    Inst* r = bin(f, b, sub == M_MIN ? Op::FMin : Op::FMax, IT_F64, a, y);
    r->imm = FMM_IEEE;
    return r;
  }

  // Check if a small function is pure numeric (straight-line f64 -> f64, e.g. spectralnorm A(i, j))
  static bool isPureNumeric(const JSProto* p) {
    if (p->hasTry || p->hasRest || !p->upvalDescs.empty() || p->nparams > 4 || p->code.size() > 64)
      return false;
    bool hasRet = false;
    for (const BcInst& in : p->code) {
      if (in.op == BcOp::PushNum || in.op == BcOp::Pop || in.op == BcOp::Dup ||
          in.op == BcOp::LoadLocal || in.op == BcOp::StoreLocal)
        continue;
      if (in.op == BcOp::BinOp && in.imm <= B_USHR && in.imm != B_MOD && in.imm != B_POW)
        continue;
      if (in.op == BcOp::UnOp && (in.imm == U_NEG || in.imm == U_POS || in.imm == U_BNOT))
        continue;
      if (in.op == BcOp::Math)
        continue;
      if (in.op == BcOp::Ret) {
        hasRet = true;
        break;
      }
      return false;
    }
    return hasRet;
  }

  static void emitPureNumeric(const JSProto* jf, IRFunc* f) {
    Block* b = f->newBlock(nullptr);
    std::vector<Inst*> locs(jf->nlocals, kF(f, b, 0.0));
    for (u32 i = 0; i < jf->nparams; i++) {
      Inst* a = f->emitEnd(b, Op::Arg, IT_F64);
      a->imm = i;
      locs[i] = a;
    }
    std::vector<Inst*> st;
    for (const BcInst& in : jf->code) {
      if (in.op == BcOp::PushNum)
        st.push_back(kF(f, b, jf->nums[in.imm]));
      else if (in.op == BcOp::Pop)
        st.pop_back();
      else if (in.op == BcOp::Dup)
        st.push_back(st.back());
      else if (in.op == BcOp::LoadLocal)
        st.push_back(locs[in.imm]);
      else if (in.op == BcOp::StoreLocal)
        locs[in.imm] = st.back();
      else if (in.op == BcOp::BinOp) {
        Inst* y = st.back();
        st.pop_back();
        st.back() = emitBinF64(f, b, in.imm, st.back(), y);
      } else if (in.op == BcOp::UnOp) {
        if (in.imm == U_NEG)
          st.back() = un(f, b, Op::FNeg, IT_F64, st.back());
        else if (in.imm == U_BNOT)
          st.back() = iToF(f, b, ext32(f, b, Op::SExt, un(f, b, Op::Not, IT_W, fToI(f, b, st.back()))));
      } else if (in.op == BcOp::Math) {
        if (in.imm <= M_CLZ32)
          st.back() = emitMathF64(f, b, in.imm, st.back());
        else {
          Inst* y = st.back();
          st.pop_back();
          st.back() = emitMathF64(f, b, in.imm, st.back(), y);
        }
      } else if (in.op == BcOp::Ret) {
        f->emitEnd(b, Op::Ret, IT_VOID, IRFunc::zeroLoc, st.back());
        return;
      }
    }
    f->emitEnd(b, Op::Ret, IT_VOID, IRFunc::zeroLoc, kF(f, b, 0.0));
  }

  Inst* emitTruthy(IRFunc* f, Block*& cur, Inst* v, bool isBool) {
    if (isBool)
      return bin(f, cur, Op::Eq, IT_W, v, kW(f, cur, (i64)JS_TRUE));
    // Fast path for non-number truthiness: undef/null/false/0n (< JS_TRUE) are falsy, obj/arr/typed/func/sym/nonzero-bigint/true are truthy!
    return fastSlow(f, cur, isNumIR(f, cur, v), [&](Block*& b) {
      Inst *d = un(f, b, Op::Bitcast, IT_F64, v), *z = kF(f, b, 0.0);
      return bin(f, b, Op::Or, IT_W, bin(f, b, Op::FLt, IT_W, d, z), bin(f, b, Op::FLt, IT_W, z, d)); }, [&](Block*& b) { return fastSlow(f, b, tagEq(f, b, v, TAG_STR), [&](Block*& bs) { return callH(f, bs, h[H_TRUTHY], {v}); }, [&](Block*& bo) { return bin(f, bo, Op::LeU, IT_W, kW(f, bo, (i64)JS_TRUE), v); }, 2); }, 500);
  }

  // Hoisted-bounds unboxed TypedArray + numeric loop JIT (Float64Array, Int32Array, Uint8Array!)
  // Supports `<`/`<=`, constant or variable positive step, `iv + constOff` indexing, and pure-numeric calls!
  bool tryEmitUnboxedLoop(const JSProto* jf, IRFunc* f, const ForLoopHint& lp, Block* pre, Block* genHdr, Block* endBlk,
                          const std::vector<Inst*>& localPtrs, const std::vector<bool>& numLoc,
                          const std::vector<u8>& intLoc, const std::vector<u8>& taLoc,
                          const std::vector<Inst*>& taDataSlots, const std::vector<Inst*>& taLenSlots) {
    const auto& code = jf->code;
    std::unordered_map<u32, u32> taKind;
    std::unordered_map<u32, std::pair<i32, i32>> taOffRange;  // minOff, maxOff
    std::unordered_set<u32> taIndirect;
    std::unordered_map<u32, JSVal> globalCalleeGuards;  // gid -> expected closure JSVal
    std::vector<u32> liveIn, written;
    std::vector<bool> wrBefore(jf->nlocals), isIn(jf->nlocals), isWr(jf->nlocals);
    bool anyWrite = false;
    auto noteIn = [&](int loc) {
      if (loc >= 0 && (u32)loc != lp.ivLocal && !wrBefore[(u32)loc] && !isIn[(u32)loc]) {
        isIn[(u32)loc] = true;
        liveIn.push_back((u32)loc);
      }
    };
    struct SimItem {
      int loc = -1;
      bool isIv = false;
      i32 ivOff = 0;
      bool isConst = false;
      double cval = 0.0;
      u32 globId = UINT32_MAX;
    };
    std::vector<SimItem> sim;
    for (u32 pc = lp.bodyPc; pc < lp.stepPc; pc++) {
      const BcInst& in = code[pc];
      if (in.op == BcOp::PushNum) {
        sim.push_back(SimItem{-1, false, 0, true, jf->nums[in.imm], UINT32_MAX});
      } else if (in.op == BcOp::Pop && !sim.empty()) {
        sim.pop_back();
      } else if (in.op == BcOp::Dup && !sim.empty()) {
        sim.push_back(sim.back());
      } else if (in.op == BcOp::LoadLocal) {
        sim.push_back(SimItem{(int)in.imm, in.imm == lp.ivLocal, 0, false, 0.0, UINT32_MAX});
      } else if (in.op == BcOp::LoadGlobal) {
        sim.push_back(SimItem{-1, false, 0, false, 0.0, in.imm});
      } else if (in.op == BcOp::StoreLocal && !sim.empty() && in.imm != lp.ivLocal &&
                 in.imm != lp.boundLocal && in.imm != lp.stepLocal) {
        if (sim.back().globId != UINT32_MAX)
          return false;
        noteIn(sim.back().loc);
        sim.back() = SimItem{(int)in.imm, false, 0, false, 0.0, UINT32_MAX};
        wrBefore[in.imm] = true;
        anyWrite = true;
        if (!isWr[in.imm]) {
          isWr[in.imm] = true;
          written.push_back(in.imm);
        }
      } else if ((in.op == BcOp::BinOp && in.imm <= B_USHR && in.imm != B_MOD && in.imm != B_POW) ||
                 (in.op == BcOp::Math && in.imm >= M_MIN)) {
        if (sim.size() < 2)
          return false;
        SimItem b = sim.back();
        sim.pop_back();
        SimItem a = sim.back();
        if (a.globId != UINT32_MAX || b.globId != UINT32_MAX)
          return false;
        noteIn(a.loc);
        noteIn(b.loc);
        // Track `iv + const` or `iv - const` for shifted array indexing (e.g., p[j + 1])
        if (in.op == BcOp::BinOp && (in.imm == B_ADD || in.imm == B_SUB) && a.isIv && b.isConst &&
            b.cval >= -16 && b.cval <= 16 && (double)(i32)b.cval == b.cval) {
          i32 off = a.ivOff + (in.imm == B_ADD ? (i32)b.cval : -(i32)b.cval);
          sim.back() = SimItem{-1, true, off, false, 0.0, UINT32_MAX};
        } else {
          sim.back() = SimItem{};
        }
      } else if ((in.op == BcOp::UnOp && (in.imm == U_NEG || in.imm == U_POS || in.imm == U_BNOT)) ||
                 (in.op == BcOp::Math && in.imm <= M_CLZ32)) {
        if (sim.empty() || sim.back().globId != UINT32_MAX)
          return false;
        noteIn(sim.back().loc);
        sim.back() = SimItem{};
      } else if (in.op == BcOp::CallVal) {
        u32 argc = in.aux;
        if (sim.size() < argc + 1)
          return false;
        const CallIC& cic = jf->callICs[in.imm];
        if (cic.mega || cic.count != 1 || !isTag(cic.targets[0], TAG_FUNC))
          return false;
        JSClosure* ccl = asPtr<JSClosure>(cic.targets[0]);
        if (!ccl->proto || ccl->proto->nparams != argc || !numFuncs.count(ccl->proto))
          return false;
        SimItem callee = sim[sim.size() - argc - 1];
        if (callee.globId == UINT32_MAX)
          return false;
        if (globalCalleeGuards.count(callee.globId) && globalCalleeGuards[callee.globId] != cic.targets[0])
          return false;
        globalCalleeGuards[callee.globId] = cic.targets[0];
        for (u32 k = 0; k < argc; k++) {
          const SimItem& a = sim[sim.size() - argc + k];
          if (a.globId != UINT32_MAX)
            return false;
          noteIn(a.loc);
        }
        sim.resize(sim.size() - argc);
        sim.back() = SimItem{};
      } else if (in.op == BcOp::GetElem || in.op == BcOp::SetElem) {
        bool isSet = in.op == BcOp::SetElem;
        if (sim.size() < (isSet ? 3u : 2u))
          return false;
        if (isSet) {
          if (sim.back().globId != UINT32_MAX)
            return false;
          noteIn(sim.back().loc);
          sim.pop_back();
          anyWrite = true;
        }
        SimItem idx = sim.back();
        sim.pop_back();
        SimItem arr = sim.back();
        if (arr.loc < 0 || arr.isIv || arr.globId != UINT32_MAX)
          return false;
        if (!idx.isIv && (isSet || anyWrite || idx.globId != UINT32_MAX))
          return false;
        u32 aloc = (u32)arr.loc;
        u8 th = aloc < taLoc.size() ? (taLoc[aloc] & 0x7f) : 0x7f;
        u32 rawK = th <= TA_U8 ? (u32)th : jf->elemICs[in.imm].kind;
        if (rawK == IC_UNINIT)
          rawK = TA_F64;  // guarded below by runtime TAG_TYPED && kind == TA_F64 check!
        if (rawK != TA_F64 && rawK != TA_I32 && rawK != TA_U8)
          return false;
        if (taKind.count(aloc) && taKind[aloc] != rawK)
          return false;
        taKind[aloc] = rawK;
        if (idx.isIv) {
          if (!taOffRange.count(aloc))
            taOffRange[aloc] = {idx.ivOff, idx.ivOff};
          else {
            taOffRange[aloc].first = std::min(taOffRange[aloc].first, idx.ivOff);
            taOffRange[aloc].second = std::max(taOffRange[aloc].second, idx.ivOff);
          }
        } else {
          noteIn(idx.loc);
          taIndirect.insert(aloc);
        }
        sim.back() = SimItem{};
      } else {
        return false;
      }
    }
    if (!sim.empty())
      return false;
    for (auto& [loc, _] : taKind)
      if (isWr[loc] || isIn[loc])
        return false;

    Block* entry = f->blocks[0];
    auto mkSlot = [&]() {
      u32 s = f->slots.n;
      f->slots.push(Slot{8, 8});
      Inst* sp = f->emitAt(entry, entry->insts.n - 1, Op::Slot, IT_W);
      sp->imm = s;
      return sp;
    };
    Inst* ivSlot = mkSlot();
    Inst* ivfSlot = mkSlot();
    std::unordered_map<u32, Inst*> numSlots, taData, taLen;
    for (u32 loc : liveIn)
      numSlots[loc] = mkSlot();
    for (u32 loc : written)
      if (!numSlots.count(loc))
        numSlots[loc] = mkSlot();

    Block* cur = pre;
    auto guard = [&](Inst* c) {
      Block* ok = f->newBlock(nullptr);
      condBr(f, cur, c, ok, genHdr, 999);
      cur = ok;
    };
    auto loadLocalF64 = [&](u32 loc) -> Inst* {
      if (intLoc[loc] == 1)
        return iToF(f, cur, ld(f, cur, localPtrs[loc], IT_W, 8, false, TC_LOCAL_W));
      if (intLoc[loc] == 2) {
        Inst* iv0 = ld(f, cur, localPtrs[loc], IT_W, 8, false, TC_LOCAL_W);
        guard(bin(f, cur, Op::Ne, IT_W, iv0, kW(f, cur, (i64)JS_UNDEF)));
        return iToF(f, cur, iv0);
      }
      if (numLoc[loc])
        return ld(f, cur, localPtrs[loc], IT_F64, 8, false, TC_LOCAL_F);
      Inst* v = ld(f, cur, localPtrs[loc], IT_W, 8, false, TC_LOCAL_W);
      guard(isNumIR(f, cur, v));
      return un(f, cur, Op::Bitcast, IT_F64, v);
    };
    Inst *ivI = nullptr, *ivF = nullptr;
    if (intLoc[lp.ivLocal] == 1) {
      ivI = ld(f, cur, localPtrs[lp.ivLocal], IT_W, 8, false, TC_LOCAL_W);
      guard(bin(f, cur, Op::LeS, IT_W, kW(f, cur, 0), ivI));
      ivF = iToF(f, cur, ivI);
    } else if (intLoc[lp.ivLocal] == 2) {
      ivI = ld(f, cur, localPtrs[lp.ivLocal], IT_W, 8, false, TC_LOCAL_W);
      guard(bin(f, cur, Op::And, IT_W, bin(f, cur, Op::Ne, IT_W, ivI, kW(f, cur, (i64)JS_UNDEF)),
                bin(f, cur, Op::LeS, IT_W, kW(f, cur, 0), ivI)));
      ivF = iToF(f, cur, ivI);
    } else {
      ivF = loadLocalF64(lp.ivLocal);
      ivI = fToI(f, cur, ivF);
      guard(bin(f, cur, Op::And, IT_W, bin(f, cur, Op::FEq, IT_W, iToF(f, cur, ivI), ivF),
                bin(f, cur, Op::LeS, IT_W, kW(f, cur, 0), ivI)));
    }

    Inst* bnI = nullptr;
    if (lp.boundLocal != UINT32_MAX) {
      if (intLoc[lp.boundLocal] == 1) {
        bnI = ld(f, cur, localPtrs[lp.boundLocal], IT_W, 8, false, TC_LOCAL_W);
      } else if (intLoc[lp.boundLocal] == 2) {
        bnI = ld(f, cur, localPtrs[lp.boundLocal], IT_W, 8, false, TC_LOCAL_W);
        guard(bin(f, cur, Op::Ne, IT_W, bnI, kW(f, cur, (i64)JS_UNDEF)));
      } else {
        Inst* bnF = loadLocalF64(lp.boundLocal);
        bnI = fToI(f, cur, bnF);
        guard(bin(f, cur, Op::FEq, IT_W, iToF(f, cur, bnI), bnF));
      }
    } else {
      if ((double)(i64)lp.boundConst != lp.boundConst)
        return false;
      bnI = kW(f, cur, (i64)lp.boundConst);
    }

    Inst *stI = nullptr, *stF = nullptr;
    if (lp.stepLocal != UINT32_MAX) {
      if (intLoc[lp.stepLocal] == 1) {
        stI = ld(f, cur, localPtrs[lp.stepLocal], IT_W, 8, false, TC_LOCAL_W);
        guard(bin(f, cur, Op::LtS, IT_W, kW(f, cur, 0), stI));
        stF = iToF(f, cur, stI);
      } else {
        stF = loadLocalF64(lp.stepLocal);
        stI = fToI(f, cur, stF);
        guard(bin(f, cur, Op::And, IT_W, bin(f, cur, Op::FEq, IT_W, iToF(f, cur, stI), stF),
                  bin(f, cur, Op::LtS, IT_W, kW(f, cur, 0), stI)));
      }
    } else {
      stI = kW(f, cur, lp.stepConst);
      stF = kF(f, cur, (double)lp.stepConst);
    }

    // Hoisted global callee guards (e.g. A in spectralnorm)
    for (auto& [gid, expected] : globalCalleeGuards) {
      Inst* gv = ld(f, cur, kW(f, cur, (i64)(uintptr_t)&rt.globals[gid]), IT_W, 8, false, TC_GLOBAL);
      guard(bin(f, cur, Op::Eq, IT_W, gv, kW(f, cur, (i64)expected)));
    }

    // Hoisted TypedArray type + bounds checks (reuse cached taDataSlots/taLenSlots for proven NewTyped locals!)
    for (auto& [loc, k] : taKind) {
      Inst *len = nullptr, *dp = nullptr;
      if (taDataSlots[loc] && (taLoc[loc] & 0x7f) == k) {
        len = ld(f, cur, taLenSlots[loc], IT_W, 8, false, TC_LOCAL_W);
        dp = ld(f, cur, taDataSlots[loc], IT_W, 8, false, TC_LOCAL_W);
      } else {
        Inst* av = ld(f, cur, localPtrs[loc], IT_W, 8, false, TC_LOCAL_W);
        guard(tagEq(f, cur, av, TAG_TYPED));
        Inst* ap = ptrOf(f, cur, av);
        guard(bin(f, cur, Op::Eq, IT_W, ld(f, cur, ap, IT_W, 4, false, TC_RO), kW(f, cur, k)));
        len = ld(f, cur, bin(f, cur, Op::Add, IT_W, ap, kW(f, cur, (i64)offsetof(JSTypedArray, len))), IT_W, 4, false, TC_RO);
        dp = ld(f, cur, bin(f, cur, Op::Add, IT_W, ap, kW(f, cur, (i64)offsetof(JSTypedArray, data))), IT_W, 8, false, TC_RO);
      }
      taLen[loc] = len;
      if (taOffRange.count(loc)) {
        i32 minOff = taOffRange[loc].first, maxOff = taOffRange[loc].second;
        if (minOff < 0)
          guard(bin(f, cur, Op::LeS, IT_W, kW(f, cur, -minOff), ivI));
        Inst* maxIdx = maxOff ? bin(f, cur, Op::Add, IT_W, bnI, kW(f, cur, maxOff)) : bnI;
        guard(bin(f, cur, lp.isLe ? Op::LtS : Op::LeS, IT_W, maxIdx, len));
      }
      taData[loc] = dp;
    }
    for (u32 loc : liveIn)
      st(f, cur, numSlots[loc], loadLocalF64(loc), 8, TC_LOCAL_F);
    st(f, cur, ivSlot, ivI, 8, TC_LOCAL_W);
    st(f, cur, ivfSlot, ivF, 8, TC_LOCAL_F);
    Block *fHdr = f->newBlock(nullptr), *fBody = f->newBlock(nullptr), *fExit = f->newBlock(nullptr);
    Block* bailB = taIndirect.empty() ? nullptr : f->newBlock(nullptr);
    Op cmpOp = lp.isLe ? Op::LeS : Op::LtS;

    // General fixed-width IT_VF64 vector loop (e.g. 8-wide AVX-512 / 4-wide AVX2) for unit-stride
    // pure-Float64Array loops with FAdd reductions and/or non-overlapping stores + pure-numeric callees!
    u32 vecLanes = (T.vec.bytes >= 16 &&
                    (T.vec.caps[IT_VF64 - IT_V8] & (VC_FLOAT | VC_RED)) == (VC_FLOAT | VC_RED))
                       ? (T.vec.bytes / 8)
                       : 0;
    bool canVecF64 = vecLanes >= 2 && lp.stepLocal == UINT32_MAX && lp.stepConst == 1 && taIndirect.empty();
    std::unordered_set<u32> taReadSet, taWriteSet;
    std::unordered_set<u32> redLocs;
    if (canVecF64) {
      for (auto& [loc, k] : taKind)
        if (k != TA_F64)
          canVecF64 = false;
      std::unordered_map<u32, u32> wrReadCnt, wrStoreCnt;
      auto checkPureVecProto = [&](const JSProto* cp) -> bool {
        for (const BcInst& bi : cp->code) {
          if (bi.op == BcOp::BinOp && bi.imm > B_DIV)
            return false;
          if (bi.op == BcOp::UnOp && bi.imm != U_NEG && bi.imm != U_POS)
            return false;
          if (bi.op == BcOp::Math && (bi.imm == M_CLZ32 || bi.imm == M_IMUL))
            return false;
        }
        return true;
      };
      // Verify every body op is pure f64 and every written scalar local is a pure FAdd reduction
      std::vector<int> vsim;  // >=0 local, -2 ta, -1 expr
      for (u32 pc = lp.bodyPc; pc < lp.stepPc && canVecF64; pc++) {
        const BcInst& bi = code[pc];
        if (bi.op == BcOp::PushNum) {
          vsim.push_back(-1);
        } else if (bi.op == BcOp::Pop) {
          vsim.pop_back();
        } else if (bi.op == BcOp::Dup) {
          vsim.push_back(vsim.back());
        } else if (bi.op == BcOp::LoadGlobal) {
          vsim.push_back(-1);
        } else if (bi.op == BcOp::LoadLocal) {
          if (taKind.count(bi.imm))
            vsim.push_back((int)bi.imm);
          else {
            if (isWr[bi.imm])
              wrReadCnt[bi.imm]++;
            vsim.push_back((int)bi.imm);
          }
        } else if (bi.op == BcOp::StoreLocal) {
          wrStoreCnt[bi.imm]++;
          // Must be `loc = loc + expr` (previous op was BinOp(B_ADD) with one operand == loc)
          if (vsim.back() != -(int)(bi.imm + 100))
            canVecF64 = false;
          vsim.back() = -1;
        } else if (bi.op == BcOp::BinOp) {
          if (bi.imm > B_DIV) {
            canVecF64 = false;
            break;
          }
          int sb = vsim.back();
          vsim.pop_back();
          int sa = vsim.back();
          if (bi.imm == B_ADD && sa >= 0 && isWr[(u32)sa] && sb < 0)
            vsim.back() = -(sa + 100);
          else if (bi.imm == B_ADD && sb >= 0 && isWr[(u32)sb] && sa < 0)
            vsim.back() = -(sb + 100);
          else if ((sa >= 0 && isWr[(u32)sa]) || (sb >= 0 && isWr[(u32)sb]))
            canVecF64 = false;
          else
            vsim.back() = -1;
        } else if (bi.op == BcOp::UnOp) {
          if (bi.imm != U_NEG && bi.imm != U_POS)
            canVecF64 = false;
          if (vsim.back() >= 0 && isWr[(u32)vsim.back()])
            canVecF64 = false;
          vsim.back() = -1;
        } else if (bi.op == BcOp::Math) {
          if (bi.imm == M_CLZ32 || bi.imm == M_IMUL)
            canVecF64 = false;
          if (bi.imm >= M_MIN) {
            if (vsim.back() >= 0 && isWr[(u32)vsim.back()])
              canVecF64 = false;
            vsim.pop_back();
          }
          if (vsim.back() >= 0 && isWr[(u32)vsim.back()])
            canVecF64 = false;
          vsim.back() = -1;
        } else if (bi.op == BcOp::CallVal) {
          JSProto* cp = asPtr<JSClosure>(jf->callICs[bi.imm].targets[0])->proto;
          if (!checkPureVecProto(cp))
            canVecF64 = false;
          for (u32 k = 0; k < bi.aux; k++)
            if (vsim[vsim.size() - bi.aux + k] >= 0 && isWr[(u32)vsim[vsim.size() - bi.aux + k]])
              canVecF64 = false;
          vsim.resize(vsim.size() - bi.aux);
          vsim.back() = -1;
        } else if (bi.op == BcOp::GetElem) {
          vsim.pop_back();
          taReadSet.insert((u32)vsim.back());
          vsim.back() = -1;
        } else if (bi.op == BcOp::SetElem) {
          if (vsim.back() >= 0 && isWr[(u32)vsim.back()])
            canVecF64 = false;
          vsim.pop_back();
          vsim.pop_back();
          taWriteSet.insert((u32)vsim.back());
          vsim.back() = -1;
        }
      }
      for (u32 w : written) {
        if (wrReadCnt[w] != 1 || wrStoreCnt[w] != 1)
          canVecF64 = false;
        redLocs.insert(w);
      }
      for (u32 al : taWriteSet)
        if (taReadSet.count(al))
          canVecF64 = false;
    }

    if (canVecF64) {
      auto mkVecSlot = [&]() {
        u32 s = f->slots.n;
        f->slots.push(Slot{vecLanes * 8, 64});
        Inst* sp = f->emitAt(entry, entry->insts.n - 1, Op::Slot, IT_W);
        sp->imm = s;
        return sp;
      };
      auto emitVLoad = [&](Block* b, Inst* addr, u8 tc) {
        Inst* vl = bin(f, b, Op::VLoad, IT_VF64, addr, kW(f, b, vecLanes));
        vl->size = 8;
        vl->tc = tc;
        return vl;
      };
      auto emitVStore = [&](Block* b, Inst* addr, Inst* val, u8 tc) {
        Inst* vs = f->emitEnd(b, Op::VStore, IT_VOID, IRFunc::zeroLoc, addr, val, kW(f, b, vecLanes));
        vs->size = 8;
        vs->tc = tc;
      };
      auto emitVMath = [&](Block* b, u32 sub, Inst* a, Inst* y = nullptr) -> Inst* {
        if (sub <= M_CEIL) {
          Inst* r = un(f, b, sub == M_SQRT ? Op::FSqrt : sub == M_ABS ? Op::FAbs
                                                                      : Op::FRound,
                       IT_VF64, a);
          if (sub == M_FLOOR)
            r->imm = FR_FLOOR;
          else if (sub == M_CEIL)
            r->imm = FR_CEIL;
          return r;
        }
        Inst* r = bin(f, b, sub == M_MIN ? Op::FMin : Op::FMax, IT_VF64, a, y);
        r->imm = FMM_IEEE;
        return r;
      };
      auto emitVecPureProto = [&](Block* b, const JSProto* cp, const std::vector<Inst*>& vargs) -> Inst* {
        std::vector<Inst*> vlocs(cp->nlocals, un(f, b, Op::VSplat, IT_VF64, kF(f, b, 0.0)));
        for (u32 k = 0; k < cp->nparams; k++)
          vlocs[k] = vargs[k];
        std::vector<Inst*> vst;
        for (const BcInst& bi : cp->code) {
          if (bi.op == BcOp::PushNum)
            vst.push_back(un(f, b, Op::VSplat, IT_VF64, kF(f, b, cp->nums[bi.imm])));
          else if (bi.op == BcOp::Pop)
            vst.pop_back();
          else if (bi.op == BcOp::Dup)
            vst.push_back(vst.back());
          else if (bi.op == BcOp::LoadLocal)
            vst.push_back(vlocs[bi.imm]);
          else if (bi.op == BcOp::StoreLocal)
            vlocs[bi.imm] = vst.back();
          else if (bi.op == BcOp::BinOp) {
            Inst* y = vst.back();
            vst.pop_back();
            Op op = bi.imm == B_ADD ? Op::FAdd : bi.imm == B_SUB ? Op::FSub
                                             : bi.imm == B_MUL   ? Op::FMul
                                                                 : Op::FDiv;
            vst.back() = bin(f, b, op, IT_VF64, vst.back(), y);
          } else if (bi.op == BcOp::UnOp) {
            if (bi.imm == U_NEG)
              vst.back() = un(f, b, Op::FNeg, IT_VF64, vst.back());
          } else if (bi.op == BcOp::Math) {
            if (bi.imm <= M_CEIL)
              vst.back() = emitVMath(b, bi.imm, vst.back());
            else {
              Inst* y = vst.back();
              vst.pop_back();
              vst.back() = emitVMath(b, bi.imm, vst.back(), y);
            }
          } else if (bi.op == BcOp::Ret) {
            return vst.back();
          }
        }
        return un(f, b, Op::VSplat, IT_VF64, kF(f, b, 0.0));
      };

      Inst* rampSlot = mkVecSlot();
      std::vector<u32> redVec(redLocs.begin(), redLocs.end());

      Block *vPre = f->newBlock(nullptr), *vHdr = f->newBlock(nullptr),
            *vBody = f->newBlock(nullptr), *vExit = f->newBlock(nullptr);
      Inst* endEx = lp.isLe ? bin(f, cur, Op::Add, IT_W, bnI, kW(f, cur, 1)) : bnI;
      Inst* vecLim = bin(f, cur, Op::Sub, IT_W, endEx, kW(f, cur, vecLanes));
      Inst* canRunVec = bin(f, cur, Op::LeS, IT_W, ivI, vecLim);
      // Guard non-aliasing between any written and read TypedArrays
      for (u32 w : taWriteSet)
        for (u32 r : taReadSet)
          canRunVec = bin(f, cur, Op::And, IT_W, canRunVec, bin(f, cur, Op::Ne, IT_W, taData[w], taData[r]));
      Block* scalarEntry = f->newBlock(nullptr);
      condBr(f, cur, canRunVec, vPre, scalarEntry, 999);
      condBr(f, scalarEntry, bin(f, scalarEntry, cmpOp, IT_W, ivI, bnI), fHdr, endBlk, 999);

      for (u32 lane = 0; lane < vecLanes; lane++)
        st(f, vPre, bin(f, vPre, Op::Add, IT_W, rampSlot, kW(f, vPre, (i64)lane * 8)), kF(f, vPre, (double)lane), 8, TC_LOCAL_F);
      Inst* vRamp = emitVLoad(vPre, rampSlot, TC_LOCAL_F);
      Inst* vIvInit = bin(f, vPre, Op::FAdd, IT_VF64, un(f, vPre, Op::VSplat, IT_VF64, ivF), vRamp);
      Inst* vZero = un(f, vPre, Op::VSplat, IT_VF64, kF(f, vPre, 0.0));
      Inst* vStep = un(f, vPre, Op::VSplat, IT_VF64, kF(f, vPre, (double)vecLanes));
      std::unordered_map<u32, Inst*> vLiveIn;
      for (u32 loc : liveIn)
        if (!redLocs.count(loc))
          vLiveIn[loc] = un(f, vPre, Op::VSplat, IT_VF64, ld(f, vPre, numSlots[loc], IT_F64, 8, false, TC_LOCAL_F));
      irEmitBr(f, vPre, vHdr, IRFunc::zeroLoc);

      // Keep vector induction variable and reduction accumulators in SSA Phis (registers, no stack spills)
      Inst* vIvPhi = f->emitEnd(vHdr, Op::Phi, IT_VF64);
      std::unordered_map<u32, Inst*> vRedPhi, vRedCur;
      for (u32 loc : redVec) {
        Inst* rp = f->emitEnd(vHdr, Op::Phi, IT_VF64);
        vRedPhi[loc] = rp;
        vRedCur[loc] = rp;
      }
      Inst* vIvI = ld(f, vHdr, ivSlot, IT_W, 8, false, TC_LOCAL_W);
      condBr(f, vHdr, bin(f, vHdr, Op::LeS, IT_W, vIvI, vecLim), vBody, vExit, 999);
      Inst* vIvF = vIvPhi;
      struct VLoopItem {
        Inst* vec = nullptr;
        int taLoc = -1;
        bool isIv = false;
        i32 ivOff = 0;
        int redLoc = -1;
      };
      std::vector<VLoopItem> vstk;
      auto asV = [&](const VLoopItem& it) -> Inst* {
        if (it.vec)
          return it.vec;
        if (it.isIv)
          return it.ivOff ? bin(f, vBody, Op::FAdd, IT_VF64, vIvF, un(f, vBody, Op::VSplat, IT_VF64, kF(f, vBody, (double)it.ivOff))) : vIvF;
        if (it.redLoc >= 0)
          return vRedCur[(u32)it.redLoc];
        return vZero;
      };
      for (u32 pc = lp.bodyPc; pc < lp.stepPc; pc++) {
        const BcInst& bi = code[pc];
        if (bi.op == BcOp::PushNum) {
          vstk.push_back(VLoopItem{un(f, vBody, Op::VSplat, IT_VF64, kF(f, vBody, jf->nums[bi.imm])), -1, false, 0, -1});
        } else if (bi.op == BcOp::Pop) {
          vstk.pop_back();
        } else if (bi.op == BcOp::Dup) {
          vstk.push_back(vstk.back());
        } else if (bi.op == BcOp::LoadGlobal) {
          vstk.push_back(VLoopItem{});
        } else if (bi.op == BcOp::LoadLocal) {
          if (bi.imm == lp.ivLocal)
            vstk.push_back(VLoopItem{nullptr, -1, true, 0, -1});
          else if (taKind.count(bi.imm))
            vstk.push_back(VLoopItem{nullptr, (int)bi.imm, false, 0, -1});
          else if (redLocs.count(bi.imm))
            vstk.push_back(VLoopItem{nullptr, -1, false, 0, (int)bi.imm});
          else
            vstk.push_back(VLoopItem{vLiveIn[bi.imm], -1, false, 0, -1});
        } else if (bi.op == BcOp::StoreLocal) {
          Inst* v = asV(vstk.back());
          vRedCur[bi.imm] = v;
          vstk.back() = VLoopItem{v, -1, false, 0, -1};
        } else if (bi.op == BcOp::BinOp) {
          VLoopItem b = vstk.back();
          vstk.pop_back();
          VLoopItem a = vstk.back();
          if ((bi.imm == B_ADD || bi.imm == B_SUB) && a.isIv && b.vec &&
              b.vec->op == Op::VSplat && b.vec->args[0]->op == Op::Const) {
            double cv = 0.0;
            memcpy(&cv, &b.vec->args[0]->imm, 8);
            if (cv >= -16 && cv <= 16 && (double)(i32)cv == cv) {
              vstk.back() = VLoopItem{nullptr, -1, true, a.ivOff + (bi.imm == B_ADD ? (i32)cv : -(i32)cv), -1};
              continue;
            }
          }
          Op op = bi.imm == B_ADD ? Op::FAdd : bi.imm == B_SUB ? Op::FSub
                                           : bi.imm == B_MUL   ? Op::FMul
                                                               : Op::FDiv;
          vstk.back() = VLoopItem{bin(f, vBody, op, IT_VF64, asV(a), asV(b)), -1, false, 0, -1};
        } else if (bi.op == BcOp::UnOp) {
          Inst* a = asV(vstk.back());
          vstk.back() = VLoopItem{bi.imm == U_NEG ? un(f, vBody, Op::FNeg, IT_VF64, a) : a, -1, false, 0, -1};
        } else if (bi.op == BcOp::Math) {
          if (bi.imm <= M_CEIL)
            vstk.back() = VLoopItem{emitVMath(vBody, bi.imm, asV(vstk.back())), -1, false, 0, -1};
          else {
            Inst* b = asV(vstk.back());
            vstk.pop_back();
            vstk.back() = VLoopItem{emitVMath(vBody, bi.imm, asV(vstk.back()), b), -1, false, 0, -1};
          }
        } else if (bi.op == BcOp::CallVal) {
          u32 argc = bi.aux;
          JSProto* cp = asPtr<JSClosure>(jf->callICs[bi.imm].targets[0])->proto;
          std::vector<Inst*> ca;
          for (u32 k = 0; k < argc; k++)
            ca.push_back(asV(vstk[vstk.size() - argc + k]));
          Inst* r = emitVecPureProto(vBody, cp, ca);
          vstk.resize(vstk.size() - argc);
          vstk.back() = VLoopItem{r, -1, false, 0, -1};
        } else if (bi.op == BcOp::GetElem || bi.op == BcOp::SetElem) {
          bool isSet = bi.op == BcOp::SetElem;
          VLoopItem valItem;
          if (isSet) {
            valItem = vstk.back();
            vstk.pop_back();
          }
          VLoopItem idxItem = vstk.back();
          vstk.pop_back();
          u32 al = (u32)vstk.back().taLoc;
          Inst* effIv = idxItem.ivOff ? bin(f, vBody, Op::Add, IT_W, vIvI, kW(f, vBody, idxItem.ivOff)) : vIvI;
          Inst* addr = bin(f, vBody, Op::Add, IT_W, taData[al], bin(f, vBody, Op::Shl, IT_W, effIv, kW(f, vBody, 3)));
          if (isSet) {
            Inst* vv = asV(valItem);
            emitVStore(vBody, addr, vv, TC_TA_DATA);
            vstk.back() = VLoopItem{vv, -1, false, 0, -1};
          } else {
            vstk.back() = VLoopItem{emitVLoad(vBody, addr, TC_TA_DATA), -1, false, 0, -1};
          }
        }
      }
      st(f, vBody, ivSlot, bin(f, vBody, Op::Add, IT_W, vIvI, kW(f, vBody, vecLanes)), 8, TC_LOCAL_W);
      Inst* vIvNext = bin(f, vBody, Op::FAdd, IT_VF64, vIvF, vStep);
      irEmitBr(f, vBody, vHdr, IRFunc::zeroLoc);
      addArg(vIvPhi, vIvInit);
      addArg(vIvPhi, vIvNext);
      for (u32 loc : redVec) {
        addArg(vRedPhi[loc], vZero);
        addArg(vRedPhi[loc], vRedCur[loc]);
      }

      for (u32 loc : redVec) {
        Inst* rs = bin(f, vExit, Op::VRed, IT_F64, vRedPhi[loc], kW(f, vExit, vecLanes));
        rs->imm = (i64)Op::FAdd;
        st(f, vExit, numSlots[loc], bin(f, vExit, Op::FAdd, IT_F64, ld(f, vExit, numSlots[loc], IT_F64, 8, false, TC_LOCAL_F), rs), 8, TC_LOCAL_F);
      }
      st(f, vExit, ivfSlot, iToF(f, vExit, ld(f, vExit, ivSlot, IT_W, 8, false, TC_LOCAL_W)), 8, TC_LOCAL_F);
      irEmitBr(f, vExit, fHdr, IRFunc::zeroLoc);
    } else {
      condBr(f, cur, bin(f, cur, cmpOp, IT_W, ivI, bnI), fHdr, endBlk, 999);
    }

    Inst* iv = ld(f, fHdr, ivSlot, IT_W, 8, false, TC_LOCAL_W);
    condBr(f, fHdr, bin(f, fHdr, cmpOp, IT_W, iv, bnI), fBody, fExit, 999);
    Block* curB = fBody;
    Inst* ivfVal = nullptr;
    auto getIvf = [&]() -> Inst* {
      if (!ivfVal)
        ivfVal = ld(f, fBody, ivfSlot, IT_F64, 8, false, TC_LOCAL_F);
      return ivfVal;
    };
    struct FItem {
      Inst* val = nullptr;
      Inst* intVal = nullptr;
      int taLoc = -1;
      bool isIv = false;
      i32 ivOff = 0;
      bool isConst = false;
      double cval = 0.0;
    };
    std::vector<FItem> fst;
    auto asF = [&](const FItem& it) -> Inst* {
      if (it.val)
        return it.val;
      if (it.intVal)
        return iToF(f, curB, it.intVal);
      if (it.isIv) {
        Inst* vf = getIvf();
        return it.ivOff ? bin(f, curB, Op::FAdd, IT_F64, vf, kF(f, curB, (double)it.ivOff)) : vf;
      }
      return kF(f, curB, it.cval);
    };
    auto asI = [&](const FItem& it) -> Inst* {
      if (it.intVal)
        return it.intVal;
      if (it.isIv)
        return it.ivOff ? bin(f, curB, Op::Add, IT_W, iv, kW(f, curB, it.ivOff)) : iv;
      if (it.isConst && (double)(i32)it.cval == it.cval)
        return kW(f, curB, (i32)it.cval);
      return fToI(f, curB, asF(it));
    };
    for (u32 pc = lp.bodyPc; pc < lp.stepPc; pc++) {
      const BcInst& in = code[pc];
      if (in.op == BcOp::PushNum) {
        double cv = jf->nums[in.imm];
        fst.push_back(FItem{kF(f, curB, cv), nullptr, -1, false, 0, true, cv});
      } else if (in.op == BcOp::Pop) {
        fst.pop_back();
      } else if (in.op == BcOp::Dup) {
        fst.push_back(fst.back());
      } else if (in.op == BcOp::LoadGlobal) {
        fst.push_back(FItem{});  // placeholder for CallVal callee
      } else if (in.op == BcOp::LoadLocal) {
        if (in.imm == lp.ivLocal)
          fst.push_back(FItem{nullptr, nullptr, -1, true, 0, false, 0.0});
        else if (taKind.count(in.imm))
          fst.push_back(FItem{nullptr, nullptr, (int)in.imm, false, 0, false, 0.0});
        else
          fst.push_back(FItem{ld(f, curB, numSlots[in.imm], IT_F64, 8, false, TC_LOCAL_F), nullptr, -1, false, 0, false, 0.0});
      } else if (in.op == BcOp::StoreLocal) {
        Inst* v = asF(fst.back());
        st(f, curB, numSlots[in.imm], v, 8, TC_LOCAL_F);
        fst.back() = FItem{v, nullptr, -1, false, 0, false, 0.0};
      } else if (in.op == BcOp::BinOp) {
        FItem b = fst.back();
        fst.pop_back();
        FItem a = fst.back();
        if ((in.imm == B_ADD || in.imm == B_SUB) && a.isIv && b.isConst && b.cval >= -16 && b.cval <= 16 && (double)(i32)b.cval == b.cval) {
          i32 off = a.ivOff + (in.imm == B_ADD ? (i32)b.cval : -(i32)b.cval);
          fst.back() = FItem{nullptr, nullptr, -1, true, off, false, 0.0};
        } else {
          fst.back() = FItem{emitBinF64(f, curB, in.imm, asF(a), asF(b)), nullptr, -1, false, 0, false, 0.0};
        }
      } else if (in.op == BcOp::UnOp) {
        Inst* a = asF(fst.back());
        Inst* r = in.imm == U_NEG ? un(f, curB, Op::FNeg, IT_F64, a) : in.imm == U_POS ? a
                                                                                       : iToF(f, curB, ext32(f, curB, Op::SExt, un(f, curB, Op::Not, IT_W, fToI(f, curB, a))));
        fst.back() = FItem{r, nullptr, -1, false, 0, false, 0.0};
      } else if (in.op == BcOp::Math) {
        if (in.imm <= M_CLZ32)
          fst.back() = FItem{emitMathF64(f, curB, in.imm, asF(fst.back())), nullptr, -1, false, 0, false, 0.0};
        else {
          Inst* b = asF(fst.back());
          fst.pop_back();
          fst.back() = FItem{emitMathF64(f, curB, in.imm, asF(fst.back()), b), nullptr, -1, false, 0, false, 0.0};
        }
      } else if (in.op == BcOp::CallVal) {
        u32 argc = in.aux;
        JSProto* cp = asPtr<JSClosure>(jf->callICs[in.imm].targets[0])->proto;
        std::vector<Inst*> ca;
        for (u32 k = 0; k < argc; k++)
          ca.push_back(asF(fst[fst.size() - argc + k]));
        Inst* c = f->emitEnd(curB, Op::Call, IT_F64);
        c->imm = numFuncs.at(cp);
        for (Inst* a : ca)
          addArg(c, a);
        fst.resize(fst.size() - argc);
        fst.back() = FItem{c, nullptr, -1, false, 0, false, 0.0};
      } else if (in.op == BcOp::GetElem || in.op == BcOp::SetElem) {
        bool isSet = in.op == BcOp::SetElem;
        FItem valItem;
        if (isSet) {
          valItem = fst.back();
          fst.pop_back();
        }
        FItem idxItem = fst.back();
        fst.pop_back();
        u32 al = (u32)fst.back().taLoc, k = taKind[al];
        Inst* effIv = nullptr;
        if (idxItem.isIv) {
          effIv = idxItem.ivOff ? bin(f, curB, Op::Add, IT_W, iv, kW(f, curB, idxItem.ivOff)) : iv;
        } else {
          effIv = asI(idxItem);
          Block* okB = f->newBlock(nullptr);
          condBr(f, curB, bin(f, curB, Op::LtU, IT_W, effIv, taLen[al]), okB, bailB, 999);
          curB = okB;
        }
        Inst* off = k == TA_U8 ? effIv : bin(f, curB, Op::Shl, IT_W, effIv, kW(f, curB, k == TA_F64 ? 3 : 2));
        Inst* addr = bin(f, curB, Op::Add, IT_W, taData[al], off);
        if (isSet) {
          if (k == TA_F64) {
            Inst* vf = asF(valItem);
            st(f, curB, addr, vf, 8, TC_TA_DATA);
            fst.back() = FItem{vf, nullptr, -1, false, 0, false, 0.0};
          } else if (k == TA_I32) {
            Inst* vi = asI(valItem);
            st(f, curB, addr, vi, 4, TC_TA_DATA);
            fst.back() = FItem{nullptr, vi, -1, false, 0, false, 0.0};
          } else {
            Inst* vi = valItem.isConst ? kW(f, curB, (i32)valItem.cval & 0xff) : asI(valItem);
            st(f, curB, addr, vi, 1, TC_TA_DATA);
            fst.back() = FItem{nullptr, vi, -1, false, 0, valItem.isConst, valItem.cval};
          }
        } else if (k == TA_F64) {
          Inst* rv = ld(f, curB, addr, IT_F64, 8, false, TC_TA_DATA);
          fst.back() = FItem{rv, nullptr, -1, false, 0, false, 0.0};
        } else if (k == TA_I32) {
          Inst* ri = ld(f, curB, addr, IT_W, 4, true, TC_TA_DATA);
          fst.back() = FItem{nullptr, ri, -1, false, 0, false, 0.0};
        } else {
          Inst* ri = ld(f, curB, addr, IT_W, 1, false, TC_TA_DATA);
          fst.back() = FItem{nullptr, ri, -1, false, 0, false, 0.0};
        }
      }
    }
    st(f, curB, ivSlot, bin(f, curB, Op::Add, IT_W, iv, stI), 8, TC_LOCAL_W);
    if (ivfVal)
      st(f, curB, ivfSlot, bin(f, curB, Op::FAdd, IT_F64, ivfVal, stF), 8, TC_LOCAL_F);
    irEmitBr(f, curB, fHdr, IRFunc::zeroLoc);
    auto storeLocalF64To = [&](Block* blk, u32 loc, Inst* fv) {
      if (intLoc[loc])
        st(f, blk, localPtrs[loc], fToI(f, blk, fv), 8, TC_LOCAL_W);
      else if (numLoc[loc])
        st(f, blk, localPtrs[loc], fv, 8, TC_LOCAL_F);
      else
        st(f, blk, localPtrs[loc], un(f, blk, Op::Bitcast, IT_W, fv), 8, TC_LOCAL_W);
    };
    if (intLoc[lp.ivLocal])
      st(f, fExit, localPtrs[lp.ivLocal], ld(f, fExit, ivSlot, IT_W, 8, false, TC_LOCAL_W), 8, TC_LOCAL_W);
    else
      storeLocalF64To(fExit, lp.ivLocal, iToF(f, fExit, ld(f, fExit, ivSlot, IT_W, 8, false, TC_LOCAL_W)));
    for (u32 loc : written)
      storeLocalF64To(fExit, loc, ld(f, fExit, numSlots[loc], IT_F64, 8, false, TC_LOCAL_F));
    irEmitBr(f, fExit, endBlk, IRFunc::zeroLoc);
    if (bailB) {
      if (intLoc[lp.ivLocal])
        st(f, bailB, localPtrs[lp.ivLocal], ld(f, bailB, ivSlot, IT_W, 8, false, TC_LOCAL_W), 8, TC_LOCAL_W);
      else
        storeLocalF64To(bailB, lp.ivLocal, iToF(f, bailB, ld(f, bailB, ivSlot, IT_W, 8, false, TC_LOCAL_W)));
      for (u32 loc : written)
        storeLocalF64To(bailB, loc, ld(f, bailB, numSlots[loc], IT_F64, 8, false, TC_LOCAL_F));
      irEmitBr(f, bailB, genHdr, IRFunc::zeroLoc);
    }
    return true;
  }

  // General outer-loop lockstep IT_VF64 SPMD vectorizer (8-wide AVX-512 / 4-wide AVX2):
  // Vectorizes counted unit-stride outer `for` loops whose body contains a bounded pure-FP inner
  // early-exit loop (no memory writes/calls in the inner loop — e.g. escape-time fractals,
  // ray-marching, iterative root-finding), running `lanes` outer iterations in lockstep with
  // VAll early exit once all lanes escape, followed by a lane-by-lane scalar epilogue and
  // scalar remainder loop for trailing iterations!
  bool tryEmitLockstepSpmdLoop(const JSProto* jf, IRFunc* f, const ForLoopHint& lp, Block* pre, Block* genHdr,
                               Block* endBlk, const std::vector<Inst*>& localPtrs,
                               const std::vector<bool>& numLoc, const std::vector<u8>& intLoc) {
    u32 vecLanes = (T.vec.bytes >= 16 &&
                    (T.vec.caps[IT_VF64 - IT_V8] & (VC_FLOAT | VC_LOGIC | VC_CMP | VC_LT)) ==
                        (VC_FLOAT | VC_LOGIC | VC_CMP | VC_LT))
                       ? (T.vec.bytes / 8)
                       : 0;
    if (vecLanes < 2 || lp.stepLocal != UINT32_MAX || lp.stepConst != 1)
      return false;
    const auto& code = jf->code;

    // Locate a bounded unit-stride inner ForLoopHint strictly inside [lp.bodyPc, lp.stepPc)
    const ForLoopHint* inLp = nullptr;
    for (const auto& cand : jf->loops) {
      if (cand.headerPc > lp.bodyPc && cand.endPc <= lp.stepPc &&
          cand.boundLocal == UINT32_MAX && cand.boundConst > 0 &&
          (double)(i64)cand.boundConst == cand.boundConst &&
          cand.stepLocal == UINT32_MAX && cand.stepConst == 1) {
        if (inLp)
          return false;  // single inner loop only
        inLp = &cand;
      }
    }
    if (!inLp || inLp->ivLocal == lp.ivLocal || inLp->ivLocal == lp.boundLocal)
      return false;

    // 1. Validate Segment 1 (pre-inner setup: [lp.bodyPc, inLp->headerPc)):
    //    pure FP ops + flag initialization (`flagLoc = false/true`) + `inLp->ivLocal = 0`!
    u32 flagLoc = UINT32_MAX;
    JSVal initFlagVal = JS_FALSE, setFlagVal = JS_TRUE;
    std::unordered_set<u32> innerFpLocs, invFpLocs;
    std::vector<int> sim;
    for (u32 pc = lp.bodyPc; pc < inLp->headerPc; pc++) {
      const BcInst& bi = code[pc];
      if (bi.op == BcOp::PushNum) {
        sim.push_back(0);
      } else if (bi.op == BcOp::PushVal) {
        JSVal v = jf->vals[bi.imm];
        if (v != JS_FALSE && v != JS_TRUE)
          return false;
        if (pc + 2 < inLp->headerPc && code[pc + 1].op == BcOp::StoreLocal && code[pc + 2].op == BcOp::Pop && flagLoc == UINT32_MAX) {
          flagLoc = code[pc + 1].imm;
          initFlagVal = v;
          setFlagVal = (v == JS_FALSE) ? JS_TRUE : JS_FALSE;
          pc += 2;
          continue;
        }
        return false;
      } else if (bi.op == BcOp::Pop && !sim.empty()) {
        sim.pop_back();
      } else if (bi.op == BcOp::Dup && !sim.empty()) {
        sim.push_back(sim.back());
      } else if (bi.op == BcOp::LoadLocal) {
        if (bi.imm == flagLoc || bi.imm == inLp->ivLocal)
          return false;
        if (bi.imm != lp.ivLocal && !innerFpLocs.count(bi.imm))
          invFpLocs.insert(bi.imm);
        sim.push_back(0);
      } else if (bi.op == BcOp::StoreLocal && !sim.empty()) {
        if (bi.imm == lp.ivLocal || bi.imm == lp.boundLocal || bi.imm == flagLoc || invFpLocs.count(bi.imm))
          return false;
        if (bi.imm == inLp->ivLocal) {
          if (pc == lp.bodyPc || code[pc - 1].op != BcOp::PushNum || jf->nums[code[pc - 1].imm] != 0.0)
            return false;
        } else {
          innerFpLocs.insert(bi.imm);
        }
      } else if (bi.op == BcOp::BinOp && bi.imm <= B_DIV && sim.size() >= 2) {
        sim.pop_back();
      } else if (bi.op == BcOp::UnOp && (bi.imm == U_NEG || bi.imm == U_POS) && !sim.empty()) {
      } else if (bi.op == BcOp::Math && bi.imm <= M_MAX && bi.imm != M_CLZ32 && bi.imm != M_IMUL) {
        if (bi.imm >= M_MIN) {
          if (sim.size() < 2)
            return false;
          sim.pop_back();
        }
        if (sim.empty())
          return false;
      } else {
        return false;
      }
    }
    if (!sim.empty() || flagLoc == UINT32_MAX)
      return false;

    // 2. Validate Segment 2 (inner early-exit body: [inLp->bodyPc, inLp->stepPc)):
    if (inLp->stepPc < inLp->bodyPc + 6)
      return false;
    u32 condBrPc = inLp->stepPc - 5;
    if (code[condBrPc].op != BcOp::JmpFalse || code[condBrPc].imm != inLp->stepPc ||
        code[condBrPc + 1].op != BcOp::PushVal || jf->vals[code[condBrPc + 1].imm] != setFlagVal ||
        code[condBrPc + 2].op != BcOp::StoreLocal || code[condBrPc + 2].imm != flagLoc ||
        code[condBrPc + 3].op != BcOp::Pop ||
        code[condBrPc + 4].op != BcOp::Jmp || code[condBrPc + 4].imm != inLp->endPc ||
        code[condBrPc - 1].op != BcOp::BinOp ||
        code[condBrPc - 1].imm < B_LT || code[condBrPc - 1].imm > B_GE)
      return false;
    u32 exitCmpSub = code[condBrPc - 1].imm;
    sim.clear();
    for (u32 pc = inLp->bodyPc; pc < condBrPc - 1; pc++) {
      const BcInst& bi = code[pc];
      if (bi.op == BcOp::PushNum) {
        sim.push_back(0);
      } else if (bi.op == BcOp::Pop && !sim.empty()) {
        sim.pop_back();
      } else if (bi.op == BcOp::Dup && !sim.empty()) {
        sim.push_back(sim.back());
      } else if (bi.op == BcOp::LoadLocal) {
        if (bi.imm == flagLoc || bi.imm == inLp->ivLocal)
          return false;
        if (bi.imm != lp.ivLocal && !innerFpLocs.count(bi.imm))
          invFpLocs.insert(bi.imm);
        sim.push_back(0);
      } else if (bi.op == BcOp::StoreLocal && !sim.empty()) {
        if (bi.imm == lp.ivLocal || bi.imm == lp.boundLocal || bi.imm == flagLoc || bi.imm == inLp->ivLocal || invFpLocs.count(bi.imm))
          return false;
        innerFpLocs.insert(bi.imm);
      } else if (bi.op == BcOp::BinOp && bi.imm <= B_DIV && sim.size() >= 2) {
        sim.pop_back();
      } else if (bi.op == BcOp::UnOp && (bi.imm == U_NEG || bi.imm == U_POS) && !sim.empty()) {
      } else if (bi.op == BcOp::Math && bi.imm <= M_MAX && bi.imm != M_CLZ32 && bi.imm != M_IMUL) {
        if (bi.imm >= M_MIN) {
          if (sim.size() < 2)
            return false;
          sim.pop_back();
        }
        if (sim.empty())
          return false;
      } else {
        return false;
      }
    }
    if (sim.size() != 2)
      return false;

    // 3. Validate Segment 3 (post-inner scalar epilogue: [inLp->endPc, lp.stepPc)):
    u32 epBeg = inLp->endPc, epEnd = lp.stepPc;
    bool epReadsIv = false;
    std::vector<bool> epLeader(epEnd - epBeg + 1, false);
    epLeader[0] = true;
    epLeader[epEnd - epBeg] = true;
    for (u32 pc = epBeg; pc < epEnd; pc++) {
      const BcInst& bi = code[pc];
      if (bi.op == BcOp::PushNum || bi.op == BcOp::PushVal || bi.op == BcOp::Pop || bi.op == BcOp::Dup)
        continue;
      if (bi.op == BcOp::LoadLocal) {
        if (innerFpLocs.count(bi.imm) || bi.imm == inLp->ivLocal)
          return false;
        if (bi.imm == lp.ivLocal)
          epReadsIv = true;
        continue;
      }
      if (bi.op == BcOp::StoreLocal) {
        if (bi.imm == lp.ivLocal || bi.imm == lp.boundLocal || invFpLocs.count(bi.imm) || innerFpLocs.count(bi.imm))
          return false;
        if (intLoc[bi.imm] == IL_NONE && !numLoc[bi.imm] && bi.imm != flagLoc)
          return false;
        continue;
      }
      if (bi.op == BcOp::BinOp && bi.imm <= B_GE && bi.imm != B_POW)
        continue;
      if (bi.op == BcOp::UnOp && (bi.imm == U_NOT || bi.imm == U_NEG || bi.imm == U_POS || bi.imm == U_BNOT))
        continue;
      if (bi.op == BcOp::Jmp || bi.op == BcOp::JmpFalse || bi.op == BcOp::JmpTrue) {
        if (bi.imm < epBeg || bi.imm > epEnd)
          return false;
        epLeader[bi.imm - epBeg] = true;
        if (pc + 1 <= epEnd)
          epLeader[pc + 1 - epBeg] = true;
        continue;
      }
      return false;
    }

    for (u32 pc = epBeg; pc < epEnd; pc++) {
      const BcInst& bi = code[pc];
      if (bi.op == BcOp::LoadLocal && bi.imm != flagLoc && bi.imm != lp.ivLocal &&
          intLoc[bi.imm] == IL_NONE && !numLoc[bi.imm])
        return false;
    }

    // Allocate vector & scalar slots in entry block
    Block* entry = f->blocks[0];
    auto mkSlot = [&](u32 bytes, u32 align = 8) {
      u32 s = f->slots.n;
      f->slots.push(Slot{bytes, align});
      Inst* sp = f->emitAt(entry, entry->insts.n - 1, Op::Slot, IT_W);
      sp->imm = s;
      return sp;
    };
    auto emitVLoad = [&](Block* b, Inst* addr, u8 tc) {
      Inst* vl = bin(f, b, Op::VLoad, IT_VF64, addr, kW(f, b, vecLanes));
      vl->size = 8;
      vl->tc = tc;
      return vl;
    };
    auto emitVStore = [&](Block* b, Inst* addr, Inst* val, u8 tc) {
      Inst* vs = f->emitEnd(b, Op::VStore, IT_VOID, IRFunc::zeroLoc, addr, val, kW(f, b, vecLanes));
      vs->size = 8;
      vs->tc = tc;
    };

    u32 totalLanes = vecLanes * 2;
    Inst* ivSlot = mkSlot(8);
    Inst* kSlot = mkSlot(8);
    Inst* laneSlot = mkSlot(8);
    Inst* rampSlot = mkSlot(vecLanes * 8, 64);
    Inst* escBufSlot = mkSlot(totalLanes * 8, 64);
    std::vector<u32> kPhiLocs;
    {
      std::unordered_set<u32> kWr;
      for (u32 pc = inLp->bodyPc; pc < condBrPc - 1; pc++)
        if (code[pc].op == BcOp::StoreLocal && innerFpLocs.count(code[pc].imm))
          kWr.insert(code[pc].imm);
      for (u32 loc : innerFpLocs)
        if (kWr.count(loc))
          kPhiLocs.push_back(loc);
    }

    // Preheader guards (fallback to genHdr on any unexpected type/bounds)
    Block* cur = pre;
    auto guard = [&](Inst* c) {
      Block* ok = f->newBlock(nullptr);
      condBr(f, cur, c, ok, genHdr, 999);
      cur = ok;
    };
    auto loadLocalF64 = [&](u32 loc) -> Inst* {
      if (intLoc[loc] == IL_EXACT)
        return iToF(f, cur, ld(f, cur, localPtrs[loc], IT_W, 8, false, TC_LOCAL_W));
      if (numLoc[loc])
        return ld(f, cur, localPtrs[loc], IT_F64, 8, false, TC_LOCAL_F);
      Inst* v = ld(f, cur, localPtrs[loc], IT_W, 8, false, TC_LOCAL_W);
      guard(isNumIR(f, cur, v));
      return un(f, cur, Op::Bitcast, IT_F64, v);
    };

    Inst *ivI = nullptr, *ivF = nullptr;
    if (intLoc[lp.ivLocal] == IL_EXACT) {
      ivI = ld(f, cur, localPtrs[lp.ivLocal], IT_W, 8, false, TC_LOCAL_W);
      guard(bin(f, cur, Op::LeS, IT_W, kW(f, cur, 0), ivI));
      ivF = iToF(f, cur, ivI);
    } else {
      ivF = loadLocalF64(lp.ivLocal);
      ivI = fToI(f, cur, ivF);
      guard(bin(f, cur, Op::And, IT_W, bin(f, cur, Op::FEq, IT_W, iToF(f, cur, ivI), ivF),
                bin(f, cur, Op::LeS, IT_W, kW(f, cur, 0), ivI)));
    }
    Inst* bnI = nullptr;
    if (lp.boundLocal != UINT32_MAX) {
      if (intLoc[lp.boundLocal] == IL_EXACT)
        bnI = ld(f, cur, localPtrs[lp.boundLocal], IT_W, 8, false, TC_LOCAL_W);
      else {
        Inst* bnF = loadLocalF64(lp.boundLocal);
        bnI = fToI(f, cur, bnF);
        guard(bin(f, cur, Op::FEq, IT_W, iToF(f, cur, bnI), bnF));
      }
    } else {
      if ((double)(i64)lp.boundConst != lp.boundConst)
        return false;
      bnI = kW(f, cur, (i64)lp.boundConst);
    }
    std::unordered_map<u32, Inst*> vInv;
    for (u32 loc : invFpLocs)
      vInv[loc] = un(f, cur, Op::VSplat, IT_VF64, loadLocalF64(loc));

    Inst* endEx = lp.isLe ? bin(f, cur, Op::Add, IT_W, bnI, kW(f, cur, 1)) : bnI;
    Inst* vecLim = bin(f, cur, Op::Sub, IT_W, endEx, kW(f, cur, totalLanes));
    guard(bin(f, cur, Op::LeS, IT_W, ivI, vecLim));

    for (u32 lane = 0; lane < vecLanes; lane++)
      st(f, cur, bin(f, cur, Op::Add, IT_W, rampSlot, kW(f, cur, (i64)lane * 8)), kF(f, cur, (double)lane), 8, TC_LOCAL_F);
    Inst* vRamp = emitVLoad(cur, rampSlot, TC_LOCAL_F);
    st(f, cur, ivSlot, ivI, 8, TC_LOCAL_W);
    Inst* vIvInit = bin(f, cur, Op::FAdd, IT_VF64, un(f, cur, Op::VSplat, IT_VF64, ivF), vRamp);
    Inst* vStep1 = un(f, cur, Op::VSplat, IT_VF64, kF(f, cur, (double)vecLanes));
    Inst* vStep2 = un(f, cur, Op::VSplat, IT_VF64, kF(f, cur, (double)totalLanes));
    Inst* vZero = un(f, cur, Op::VSplat, IT_VF64, kF(f, cur, 0.0));

    Block *sHdr = f->newBlock(nullptr), *sSetup = f->newBlock(nullptr),
          *kHdr = f->newBlock(nullptr), *kBody = f->newBlock(nullptr), *kStep = f->newBlock(nullptr),
          *sPost = f->newBlock(nullptr), *lHdr = f->newBlock(nullptr), *lBody = f->newBlock(nullptr),
          *lStep = f->newBlock(nullptr), *sStep = f->newBlock(nullptr), *sExit = f->newBlock(nullptr);
    irEmitBr(f, cur, sHdr, IRFunc::zeroLoc);

    // Outer SPMD header: while (iv <= vecLim), 2x unrolled independent vector groups for ILP
    Inst* vCurIv0 = f->emitEnd(sHdr, Op::Phi, IT_VF64);
    Inst* curIv = ld(f, sHdr, ivSlot, IT_W, 8, false, TC_LOCAL_W);
    condBr(f, sHdr, bin(f, sHdr, Op::LeS, IT_W, curIv, vecLim), sSetup, sExit, 999);

    auto emitVecRange = [&](Block* b, u32 pcA, u32 pcB, Inst* vIvLane, std::unordered_map<u32, Inst*>& curV, std::vector<Inst*>& vstk) {
      for (u32 pc = pcA; pc < pcB; pc++) {
        const BcInst& bi = code[pc];
        if (bi.op == BcOp::PushNum) {
          vstk.push_back(un(f, b, Op::VSplat, IT_VF64, kF(f, b, jf->nums[bi.imm])));
        } else if (bi.op == BcOp::PushVal) {
          pc += 2;
        } else if (bi.op == BcOp::Pop) {
          vstk.pop_back();
        } else if (bi.op == BcOp::Dup) {
          vstk.push_back(vstk.back());
        } else if (bi.op == BcOp::LoadLocal) {
          if (bi.imm == lp.ivLocal)
            vstk.push_back(vIvLane);
          else if (innerFpLocs.count(bi.imm))
            vstk.push_back(curV[bi.imm]);
          else
            vstk.push_back(vInv[bi.imm]);
        } else if (bi.op == BcOp::StoreLocal) {
          if (bi.imm != inLp->ivLocal)
            curV[bi.imm] = vstk.back();
        } else if (bi.op == BcOp::BinOp) {
          Inst* y = vstk.back();
          vstk.pop_back();
          Op op = bi.imm == B_ADD ? Op::FAdd : bi.imm == B_SUB ? Op::FSub
                                           : bi.imm == B_MUL   ? Op::FMul
                                                               : Op::FDiv;
          vstk.back() = bin(f, b, op, IT_VF64, vstk.back(), y);
        } else if (bi.op == BcOp::UnOp) {
          if (bi.imm == U_NEG)
            vstk.back() = un(f, b, Op::FNeg, IT_VF64, vstk.back());
        } else if (bi.op == BcOp::Math) {
          if (bi.imm <= M_CEIL) {
            Inst* r = un(f, b, bi.imm == M_SQRT ? Op::FSqrt : bi.imm == M_ABS ? Op::FAbs
                                                                              : Op::FRound,
                         IT_VF64, vstk.back());
            if (bi.imm == M_FLOOR)
              r->imm = FR_FLOOR;
            else if (bi.imm == M_CEIL)
              r->imm = FR_CEIL;
            vstk.back() = r;
          } else {
            Inst* y = vstk.back();
            vstk.pop_back();
            Inst* r = bin(f, b, bi.imm == M_MIN ? Op::FMin : Op::FMax, IT_VF64, vstk.back(), y);
            r->imm = FMM_IEEE;
            vstk.back() = r;
          }
        }
      }
    };

    // Segment 1: Vector setup for both independent vector groups in pure SSA
    Inst* vCurIv1 = bin(f, sSetup, Op::FAdd, IT_VF64, vCurIv0, vStep1);
    std::unordered_map<u32, Inst*> setupV0, setupV1;
    for (u32 loc : innerFpLocs) {
      setupV0[loc] = vZero;
      setupV1[loc] = vZero;
    }
    {
      std::vector<Inst*> vstk0, vstk1;
      emitVecRange(sSetup, lp.bodyPc, inLp->headerPc, vCurIv0, setupV0, vstk0);
      emitVecRange(sSetup, lp.bodyPc, inLp->headerPc, vCurIv1, setupV1, vstk1);
    }
    st(f, sSetup, kSlot, kW(f, sSetup, 0), 8, TC_LOCAL_W);
    irEmitBr(f, sSetup, kHdr, IRFunc::zeroLoc);

    // Segment 2: 2x-ILP lockstep inner vector loop in pure SSA Phis with VAll early exit!
    Inst* vEscPhi0 = f->emitEnd(kHdr, Op::Phi, IT_VF64);
    Inst* vEscPhi1 = f->emitEnd(kHdr, Op::Phi, IT_VF64);
    std::unordered_map<u32, Inst*> kPhi0, kPhi1, kCurV0 = setupV0, kCurV1 = setupV1;
    for (u32 loc : kPhiLocs) {
      Inst* vp0 = f->emitEnd(kHdr, Op::Phi, IT_VF64);
      Inst* vp1 = f->emitEnd(kHdr, Op::Phi, IT_VF64);
      kPhi0[loc] = vp0;
      kCurV0[loc] = vp0;
      kPhi1[loc] = vp1;
      kCurV1[loc] = vp1;
    }
    Inst* curK = ld(f, kHdr, kSlot, IT_W, 8, false, TC_LOCAL_W);
    i64 maxK = (i64)inLp->boundConst;
    condBr(f, kHdr, bin(f, kHdr, inLp->isLe ? Op::LeS : Op::LtS, IT_W, curK, kW(f, kHdr, maxK)), kBody, sPost, 990);
    Inst *newEsc0 = nullptr, *newEsc1 = nullptr;
    {
      auto mkVCmp = [&](Inst* va, Inst* vb) -> Inst* {
        return (exitCmpSub == B_LT)   ? bin(f, kBody, Op::FLt, IT_VF64, va, vb)
               : (exitCmpSub == B_LE) ? bin(f, kBody, Op::FLe, IT_VF64, va, vb)
               : (exitCmpSub == B_GT) ? bin(f, kBody, Op::FLt, IT_VF64, vb, va)
                                      : bin(f, kBody, Op::FLe, IT_VF64, vb, va);
      };
      std::vector<Inst*> vstk0, vstk1;
      emitVecRange(kBody, inLp->bodyPc, condBrPc - 1, vCurIv0, kCurV0, vstk0);
      emitVecRange(kBody, inLp->bodyPc, condBrPc - 1, vCurIv1, kCurV1, vstk1);
      newEsc0 = bin(f, kBody, Op::Or, IT_VF64, vEscPhi0, mkVCmp(vstk0[0], vstk0[1]));
      newEsc1 = bin(f, kBody, Op::Or, IT_VF64, vEscPhi1, mkVCmp(vstk1[0], vstk1[1]));
      Inst* allDone = un(f, kBody, Op::VAll, IT_W, bin(f, kBody, Op::And, IT_VF64, newEsc0, newEsc1));
      condBr(f, kBody, allDone, sPost, kStep, 100);
    }
    st(f, kStep, kSlot, bin(f, kStep, Op::Add, IT_W, curK, kW(f, kStep, 1)), 8, TC_LOCAL_W);
    irEmitBr(f, kStep, kHdr, IRFunc::zeroLoc);
    addArg(vEscPhi0, vZero);
    addArg(vEscPhi0, newEsc0);
    addArg(vEscPhi1, vZero);
    addArg(vEscPhi1, newEsc1);
    for (u32 loc : kPhiLocs) {
      addArg(kPhi0[loc], setupV0[loc]);
      addArg(kPhi0[loc], kCurV0[loc]);
      addArg(kPhi1[loc], setupV1[loc]);
      addArg(kPhi1[loc], kCurV1[loc]);
    }

    // Segment 3: Merge escape masks via Phis, store to escBufSlot, run scalar epilogue
    Inst* finalEsc0 = f->emitEnd(sPost, Op::Phi, IT_VF64);
    Inst* finalEsc1 = f->emitEnd(sPost, Op::Phi, IT_VF64);
    addArg(finalEsc0, vEscPhi0);
    addArg(finalEsc0, newEsc0);
    addArg(finalEsc1, vEscPhi1);
    addArg(finalEsc1, newEsc1);
    emitVStore(sPost, escBufSlot, finalEsc0, TC_LOCAL_W);
    emitVStore(sPost, bin(f, sPost, Op::Add, IT_W, escBufSlot, kW(f, sPost, (i64)vecLanes * 8)), finalEsc1, TC_LOCAL_W);
    st(f, sPost, laneSlot, kW(f, sPost, 0), 8, TC_LOCAL_W);
    irEmitBr(f, sPost, lHdr, IRFunc::zeroLoc);

    Inst* curLane = ld(f, lHdr, laneSlot, IT_W, 8, false, TC_LOCAL_W);
    condBr(f, lHdr, bin(f, lHdr, Op::LtS, IT_W, curLane, kW(f, lHdr, totalLanes)), lBody, sStep, 999);
    Inst* laneMask = ld(f, lBody, bin(f, lBody, Op::Add, IT_W, escBufSlot, bin(f, lBody, Op::Shl, IT_W, curLane, kW(f, lBody, 3))), IT_W, 8, false, TC_LOCAL_W);
    Inst* laneFlag = f->emitEnd(lBody, Op::Select, IT_W, IRFunc::zeroLoc, bin(f, lBody, Op::Ne, IT_W, laneMask, kW(f, lBody, 0)),
                                kW(f, lBody, (i64)setFlagVal), kW(f, lBody, (i64)initFlagVal));
    st(f, lBody, localPtrs[flagLoc], laneFlag, 8, TC_LOCAL_W);
    if (epReadsIv) {
      Inst* xVal = bin(f, lBody, Op::Add, IT_W, curIv, curLane);
      if (intLoc[lp.ivLocal] == IL_EXACT)
        st(f, lBody, localPtrs[lp.ivLocal], xVal, 8, TC_LOCAL_W);
      else if (numLoc[lp.ivLocal])
        st(f, lBody, localPtrs[lp.ivLocal], iToF(f, lBody, xVal), 8, TC_LOCAL_F);
      else
        st(f, lBody, localPtrs[lp.ivLocal], un(f, lBody, Op::Bitcast, IT_W, iToF(f, lBody, xVal)), 8, TC_LOCAL_W);
    }

    // Lower structured scalar epilogue [epBeg, epEnd) jumping into lStep
    std::vector<Block*> epBB(epEnd - epBeg + 1, nullptr);
    for (u32 i = 0; i < epEnd - epBeg; i++)
      if (epLeader[i])
        epBB[i] = f->newBlock(nullptr);
    epBB[epEnd - epBeg] = lStep;
    irEmitBr(f, lBody, epBB[0], IRFunc::zeroLoc);

    for (u32 sOff = 0; sOff < epEnd - epBeg; sOff++) {
      if (!epBB[sOff])
        continue;
      Block* ec = epBB[sOff];
      struct EItem {
        Inst* val = nullptr;
        u8 kind = VK_ANY;
        Inst* rawCond = nullptr;
      };
      std::vector<EItem> est;
      auto eAsF = [&](Block* b, const EItem& v) -> Inst* {
        if (v.kind == VK_NUM)
          return v.val;
        if (v.kind == VK_INT)
          return iToF(f, b, v.val);
        return un(f, b, Op::Bitcast, IT_F64, v.val);
      };
      u32 pc = epBeg + sOff;
      bool eterm = false;
      for (; pc < epEnd && (pc == epBeg + sOff || !epLeader[pc - epBeg]) && !eterm; pc++) {
        const BcInst& bi = code[pc];
        if (bi.op == BcOp::PushNum) {
          double cv = jf->nums[bi.imm];
          if (cv >= -1073741824.0 && cv <= 1073741824.0 && cv == (double)(i32)cv && !std::signbit(cv))
            est.push_back({kW(f, ec, (i32)cv), VK_INT, nullptr});
          else
            est.push_back({kF(f, ec, cv), VK_NUM, nullptr});
        } else if (bi.op == BcOp::PushVal) {
          JSVal v = jf->vals[bi.imm];
          est.push_back({kW(f, ec, (i64)v), (v == JS_TRUE || v == JS_FALSE) ? VK_BOOL : VK_ANY, nullptr});
        } else if (bi.op == BcOp::Pop) {
          est.pop_back();
        } else if (bi.op == BcOp::Dup) {
          est.push_back(est.back());
        } else if (bi.op == BcOp::LoadLocal) {
          if (bi.imm == flagLoc)
            est.push_back({ld(f, ec, localPtrs[bi.imm], IT_W, 8, false, TC_LOCAL_W), VK_BOOL, nullptr});
          else if (intLoc[bi.imm] == IL_EXACT)
            est.push_back({ld(f, ec, localPtrs[bi.imm], IT_W, 8, false, TC_LOCAL_W), VK_INT, nullptr});
          else
            est.push_back({ld(f, ec, localPtrs[bi.imm], IT_F64, 8, false, TC_LOCAL_F), VK_NUM, nullptr});
        } else if (bi.op == BcOp::StoreLocal) {
          const EItem& sv = est.back();
          if (bi.imm == flagLoc)
            st(f, ec, localPtrs[bi.imm], sv.val, 8, TC_LOCAL_W);
          else if (intLoc[bi.imm] == IL_EXACT)
            st(f, ec, localPtrs[bi.imm], sv.kind == VK_INT ? sv.val : fToI(f, ec, eAsF(ec, sv)), 8, TC_LOCAL_W);
          else
            st(f, ec, localPtrs[bi.imm], eAsF(ec, sv), 8, TC_LOCAL_F);
        } else if (bi.op == BcOp::BinOp) {
          EItem vb = est.back();
          est.pop_back();
          EItem va = est.back();
          u32 sub = bi.imm;
          if (va.kind == VK_INT && vb.kind == VK_INT && (sub == B_ADD || sub == B_SUB || (sub >= B_EQ && sub <= B_GE))) {
            if (sub == B_ADD || sub == B_SUB)
              est.back() = {bin(f, ec, sub == B_ADD ? Op::Add : Op::Sub, IT_W, va.val, vb.val), VK_INT, nullptr};
            else {
              Inst* c = (sub == B_EQ || sub == B_SEQ)   ? bin(f, ec, Op::Eq, IT_W, va.val, vb.val)
                        : (sub == B_NE || sub == B_SNE) ? bin(f, ec, Op::Ne, IT_W, va.val, vb.val)
                        : (sub == B_LT)                 ? bin(f, ec, Op::LtS, IT_W, va.val, vb.val)
                        : (sub == B_LE)                 ? bin(f, ec, Op::LeS, IT_W, va.val, vb.val)
                        : (sub == B_GT)                 ? bin(f, ec, Op::LtS, IT_W, vb.val, va.val)
                                                        : bin(f, ec, Op::LeS, IT_W, vb.val, va.val);
              est.back() = {f->emitEnd(ec, Op::Select, IT_W, IRFunc::zeroLoc, c, kW(f, ec, (i64)JS_TRUE), kW(f, ec, (i64)JS_FALSE)), VK_BOOL, c};
            }
          } else if (sub == B_MOD) {
            est.back() = {emitFmodF64(f, ec, eAsF(ec, va), eAsF(ec, vb)), VK_NUM, nullptr};
          } else if (sub < B_EQ) {
            est.back() = {emitBinF64(f, ec, sub, eAsF(ec, va), eAsF(ec, vb)), VK_NUM, nullptr};
          } else {
            Inst *af = eAsF(ec, va), *bf = eAsF(ec, vb);
            Inst* c = (sub == B_EQ || sub == B_SEQ)   ? bin(f, ec, Op::FEq, IT_W, af, bf)
                      : (sub == B_NE || sub == B_SNE) ? bin(f, ec, Op::FNe, IT_W, af, bf)
                      : (sub == B_LT)                 ? bin(f, ec, Op::FLt, IT_W, af, bf)
                      : (sub == B_LE)                 ? bin(f, ec, Op::FLe, IT_W, af, bf)
                      : (sub == B_GT)                 ? bin(f, ec, Op::FLt, IT_W, bf, af)
                                                      : bin(f, ec, Op::FLe, IT_W, bf, af);
            est.back() = {f->emitEnd(ec, Op::Select, IT_W, IRFunc::zeroLoc, c, kW(f, ec, (i64)JS_TRUE), kW(f, ec, (i64)JS_FALSE)), VK_BOOL, c};
          }
        } else if (bi.op == BcOp::UnOp) {
          EItem va = est.back();
          if (bi.imm == U_NOT) {
            Inst* t = va.rawCond ? va.rawCond
                      : va.kind == VK_BOOL
                          ? bin(f, ec, Op::Eq, IT_W, va.val, kW(f, ec, (i64)JS_TRUE))
                      : va.kind == VK_INT
                          ? bin(f, ec, Op::Ne, IT_W, va.val, kW(f, ec, 0))
                          : bin(f, ec, Op::Or, IT_W, bin(f, ec, Op::FLt, IT_W, va.val, kF(f, ec, 0.0)), bin(f, ec, Op::FLt, IT_W, kF(f, ec, 0.0), va.val));
            Inst* nt = bin(f, ec, Op::Eq, IT_W, t, kW(f, ec, 0));
            est.back() = {f->emitEnd(ec, Op::Select, IT_W, IRFunc::zeroLoc, nt, kW(f, ec, (i64)JS_TRUE), kW(f, ec, (i64)JS_FALSE)), VK_BOOL, nt};
          } else if (bi.imm == U_NEG) {
            est.back() = {un(f, ec, Op::FNeg, IT_F64, eAsF(ec, va)), VK_NUM, nullptr};
          } else if (bi.imm == U_BNOT) {
            est.back() = {ext32(f, ec, Op::SExt, un(f, ec, Op::Not, IT_W, va.kind == VK_INT ? va.val : fToI(f, ec, eAsF(ec, va)))), VK_INT, nullptr};
          }
        } else if (bi.op == BcOp::Jmp) {
          irEmitBr(f, ec, epBB[bi.imm - epBeg], IRFunc::zeroLoc);
          eterm = true;
        } else if (bi.op == BcOp::JmpFalse || bi.op == BcOp::JmpTrue) {
          EItem cv = est.back();
          est.pop_back();
          Inst* cond = cv.rawCond ? cv.rawCond
                       : cv.kind == VK_BOOL
                           ? bin(f, ec, Op::Eq, IT_W, cv.val, kW(f, ec, (i64)JS_TRUE))
                       : cv.kind == VK_INT
                           ? bin(f, ec, Op::Ne, IT_W, cv.val, kW(f, ec, 0))
                           : bin(f, ec, Op::Or, IT_W, bin(f, ec, Op::FLt, IT_W, cv.val, kF(f, ec, 0.0)), bin(f, ec, Op::FLt, IT_W, kF(f, ec, 0.0), cv.val));
          Block *bT = epBB[(bi.op == BcOp::JmpTrue ? bi.imm : pc + 1) - epBeg],
                *bF = epBB[(bi.op == BcOp::JmpTrue ? pc + 1 : bi.imm) - epBeg];
          condBr(f, ec, cond, bT, bF);
          eterm = true;
        }
      }
      if (!eterm)
        irEmitBr(f, ec, epBB[pc - epBeg], IRFunc::zeroLoc);
    }

    st(f, lStep, laneSlot, bin(f, lStep, Op::Add, IT_W, curLane, kW(f, lStep, 1)), 8, TC_LOCAL_W);
    irEmitBr(f, lStep, lHdr, IRFunc::zeroLoc);

    // Outer SPMD step & scalar remainder handoff
    st(f, sStep, ivSlot, bin(f, sStep, Op::Add, IT_W, curIv, kW(f, sStep, totalLanes)), 8, TC_LOCAL_W);
    Inst* vNextIv = bin(f, sStep, Op::FAdd, IT_VF64, vCurIv0, vStep2);
    irEmitBr(f, sStep, sHdr, IRFunc::zeroLoc);
    addArg(vCurIv0, vIvInit);
    addArg(vCurIv0, vNextIv);

    Inst* remIv = ld(f, sExit, ivSlot, IT_W, 8, false, TC_LOCAL_W);
    if (intLoc[lp.ivLocal] == IL_EXACT)
      st(f, sExit, localPtrs[lp.ivLocal], remIv, 8, TC_LOCAL_W);
    else if (numLoc[lp.ivLocal])
      st(f, sExit, localPtrs[lp.ivLocal], iToF(f, sExit, remIv), 8, TC_LOCAL_F);
    else
      st(f, sExit, localPtrs[lp.ivLocal], un(f, sExit, Op::Bitcast, IT_W, iToF(f, sExit, remIv)), 8, TC_LOCAL_W);
    irEmitBr(f, sExit, genHdr, IRFunc::zeroLoc);
    return true;
  }

  // General hoisted object-array numeric loop: hoists JSArray header/data/bounds, numFieldEpoch,
  // invariant object shape/flags guards, and promotes loop-invariant object fields into scalar f64
  // registers across the inner loop (with a single cold bailout outside the loop).
  bool tryEmitObjArrayLoop(const JSProto* jf, IRFunc* f, const ForLoopHint& lp, Block* pre, Block* genHdr,
                           Block* endBlk, const std::vector<Inst*>& localPtrs, const std::vector<bool>& numLoc,
                           const std::vector<u8>& intLoc) {
    if (lp.stepLocal != UINT32_MAX || lp.stepConst != 1 || lp.bodyPc >= lp.stepPc)
      return false;
    const auto& code = jf->code;
    struct AItem {
      enum Kind : u8 { A_NUM,
                       A_LOC,
                       A_ELEM } kind = A_NUM;
      u32 loc = UINT32_MAX;
    };
    u32 arrLoc = UINT32_MAX, elemLoc = UINT32_MAX, elemShape = UINT32_MAX;
    bool elemWritten = false;
    std::unordered_set<u32> writtenLocs, readBeforeWrite, redLocs, tmpLocs, invNumLocs;
    std::unordered_map<u32, u32> invObjShape;
    std::unordered_map<u32, bool> invObjWritten;
    std::vector<std::pair<u32, u32>> invObjFields, invObjWrittenFields;
    auto addField = [](std::vector<std::pair<u32, u32>>& v, u32 loc, u32 sl) {
      for (auto& p : v)
        if (p.first == loc && p.second == sl)
          return;
      v.push_back({loc, sl});
    };
    auto noteNumRead = [&](const AItem& it) -> bool {
      if (it.kind == AItem::A_ELEM)
        return false;
      if (it.kind == AItem::A_LOC) {
        if (it.loc == lp.ivLocal)
          return true;
        if (it.loc == arrLoc || it.loc == elemLoc || invObjShape.count(it.loc))
          return false;
        if (!writtenLocs.count(it.loc)) {
          readBeforeWrite.insert(it.loc);
          invNumLocs.insert(it.loc);
        }
      }
      return true;
    };

    std::vector<AItem> stk;
    for (u32 pc = lp.bodyPc; pc < lp.stepPc; pc++) {
      const BcInst& bi = code[pc];
      if (bi.op == BcOp::PushNum) {
        stk.push_back({AItem::A_NUM, UINT32_MAX});
      } else if (bi.op == BcOp::Pop) {
        if (stk.empty())
          return false;
        stk.pop_back();
      } else if (bi.op == BcOp::Dup) {
        if (stk.empty())
          return false;
        stk.push_back(stk.back());
      } else if (bi.op == BcOp::LoadLocal) {
        if (bi.imm == elemLoc)
          stk.push_back({AItem::A_ELEM, bi.imm});
        else if (writtenLocs.count(bi.imm))
          stk.push_back({AItem::A_NUM, UINT32_MAX});
        else
          stk.push_back({AItem::A_LOC, bi.imm});
      } else if (bi.op == BcOp::StoreLocal) {
        if (stk.empty() || bi.imm == lp.ivLocal || bi.imm == arrLoc)
          return false;
        AItem top = stk.back();
        if (top.kind == AItem::A_ELEM) {
          if ((elemLoc != UINT32_MAX && elemLoc != bi.imm) || invObjShape.count(bi.imm) || invNumLocs.count(bi.imm))
            return false;
          elemLoc = bi.imm;
          writtenLocs.insert(bi.imm);
          stk.back() = {AItem::A_ELEM, bi.imm};
        } else {
          if (bi.imm == elemLoc || invObjShape.count(bi.imm) || !noteNumRead(top))
            return false;
          if (readBeforeWrite.count(bi.imm)) {
            redLocs.insert(bi.imm);
            invNumLocs.erase(bi.imm);
          } else if (!redLocs.count(bi.imm)) {
            tmpLocs.insert(bi.imm);
          }
          writtenLocs.insert(bi.imm);
          stk.back() = {AItem::A_NUM, UINT32_MAX};
        }
      } else if (bi.op == BcOp::GetElem) {
        if (stk.size() < 2)
          return false;
        AItem idx = stk.back();
        stk.pop_back();
        AItem arr = stk.back();
        if (idx.kind != AItem::A_LOC || idx.loc != lp.ivLocal)
          return false;
        if (arr.kind != AItem::A_LOC || arr.loc == lp.ivLocal || writtenLocs.count(arr.loc) ||
            invObjShape.count(arr.loc) || invNumLocs.count(arr.loc))
          return false;
        const ElemIC& eic = jf->elemICs[bi.imm];
        if (eic.kind != EK_ARR)
          return false;
        if (arrLoc != UINT32_MAX && arrLoc != arr.loc)
          return false;
        arrLoc = arr.loc;
        stk.back() = {AItem::A_ELEM, UINT32_MAX};
      } else if (bi.op == BcOp::GetProp || bi.op == BcOp::SetProp) {
        bool isSet = (bi.op == BcOp::SetProp);
        if (stk.size() < (isSet ? 2u : 1u))
          return false;
        if (isSet) {
          AItem val = stk.back();
          stk.pop_back();
          if (!noteNumRead(val))
            return false;
        }
        const PropIC& pic = jf->propICs[bi.imm];
        if (pic.mega || pic.count != 1 || pic.entries[0].kind != PK_OWN || pic.entries[0].slot >= INLINE_SLOTS)
          return false;
        u32 sid = pic.entries[0].shapeId, sl = pic.entries[0].slot;
        if (sid >= rt.shapes.size() || rt.shapes[sid].nonNumMask != 0)
          return false;
        AItem obj = stk.back();
        if (obj.kind == AItem::A_ELEM) {
          if (elemShape != UINT32_MAX && elemShape != sid)
            return false;
          elemShape = sid;
          if (isSet)
            elemWritten = true;
        } else if (obj.kind == AItem::A_LOC && obj.loc != lp.ivLocal && obj.loc != arrLoc &&
                   !writtenLocs.count(obj.loc) && !invNumLocs.count(obj.loc)) {
          auto it = invObjShape.find(obj.loc);
          if (it != invObjShape.end() && it->second != sid)
            return false;
          invObjShape[obj.loc] = sid;
          addField(invObjFields, obj.loc, sl);
          if (isSet) {
            invObjWritten[obj.loc] = true;
            addField(invObjWrittenFields, obj.loc, sl);
          }
        } else {
          return false;
        }
        stk.back() = {AItem::A_NUM, UINT32_MAX};
      } else if (bi.op == BcOp::BinOp) {
        if (stk.size() < 2 || (bi.imm != B_ADD && bi.imm != B_SUB && bi.imm != B_MUL && bi.imm != B_DIV))
          return false;
        AItem b = stk.back();
        stk.pop_back();
        AItem a = stk.back();
        if (!noteNumRead(a) || !noteNumRead(b))
          return false;
        stk.back() = {AItem::A_NUM, UINT32_MAX};
      } else if (bi.op == BcOp::UnOp) {
        if (stk.empty() || (bi.imm != U_NEG && bi.imm != U_POS))
          return false;
        if (!noteNumRead(stk.back()))
          return false;
        stk.back() = {AItem::A_NUM, UINT32_MAX};
      } else if (bi.op == BcOp::Math) {
        if (bi.imm > M_MAX)
          return false;
        u32 ar = bi.imm <= M_CEIL ? 1u : 2u;
        if (stk.size() < ar)
          return false;
        if (ar == 2) {
          AItem b = stk.back();
          stk.pop_back();
          if (!noteNumRead(b))
            return false;
        }
        if (!noteNumRead(stk.back()))
          return false;
        stk.back() = {AItem::A_NUM, UINT32_MAX};
      } else {
        return false;
      }
    }
    if (!stk.empty() || arrLoc == UINT32_MAX || elemShape == UINT32_MAX)
      return false;

    // Ensure elemLoc is dead outside loop; promote any tmpLoc read outside loop to redLocs.
    for (u32 pc = 0; pc < (u32)code.size(); pc++) {
      if (pc >= lp.bodyPc && pc < lp.stepPc)
        continue;
      if (code[pc].op == BcOp::LoadLocal) {
        u32 l = code[pc].imm;
        if (l == elemLoc)
          return false;
        if (tmpLocs.count(l)) {
          tmpLocs.erase(l);
          redLocs.insert(l);
        }
      }
    }

    Block* entry = f->blocks[0];
    auto mkSlot = [&]() {
      u32 s = f->slots.n;
      f->slots.push(Slot{8, 8});
      Inst* sp = f->emitAt(entry, entry->insts.n - 1, Op::Slot, IT_W);
      sp->imm = s;
      return sp;
    };

    Block* cur = pre;
    auto guard = [&](Inst* c) {
      Block* ok = f->newBlock(nullptr);
      condBr(f, cur, c, ok, genHdr, 999);
      cur = ok;
    };
    auto loadLocalF64 = [&](u32 loc) -> Inst* {
      if (intLoc[loc] == IL_EXACT)
        return iToF(f, cur, ld(f, cur, localPtrs[loc], IT_W, 8, false, TC_LOCAL_W));
      if (numLoc[loc])
        return ld(f, cur, localPtrs[loc], IT_F64, 8, false, TC_LOCAL_F);
      Inst* v = ld(f, cur, localPtrs[loc], IT_W, 8, false, TC_LOCAL_W);
      guard(isNumIR(f, cur, v));
      return un(f, cur, Op::Bitcast, IT_F64, v);
    };

    // Guard iv and bound are exact integers; fast-skip empty loops straight to endBlk
    Inst* ivI = nullptr;
    if (intLoc[lp.ivLocal] == IL_EXACT) {
      ivI = ld(f, cur, localPtrs[lp.ivLocal], IT_W, 8, false, TC_LOCAL_W);
    } else {
      Inst* ivF = loadLocalF64(lp.ivLocal);
      ivI = fToI(f, cur, ivF);
      guard(bin(f, cur, Op::FEq, IT_W, iToF(f, cur, ivI), ivF));
    }
    Inst* bnI = nullptr;
    if (lp.boundLocal != UINT32_MAX) {
      if (intLoc[lp.boundLocal] == IL_EXACT)
        bnI = ld(f, cur, localPtrs[lp.boundLocal], IT_W, 8, false, TC_LOCAL_W);
      else {
        Inst* bnF = loadLocalF64(lp.boundLocal);
        bnI = fToI(f, cur, bnF);
        guard(bin(f, cur, Op::FEq, IT_W, iToF(f, cur, bnI), bnF));
      }
    } else {
      if ((double)(i64)lp.boundConst != lp.boundConst)
        return false;
      bnI = kW(f, cur, (i64)lp.boundConst);
    }

    Op cmpOp = lp.isLe ? Op::LeS : Op::LtS;
    Block* nonEmpty = f->newBlock(nullptr);
    condBr(f, cur, bin(f, cur, cmpOp, IT_W, ivI, bnI), nonEmpty, endBlk, 900);
    cur = nonEmpty;

    // Guard non-negative start, JSArray tag, bounds <= arr->len, and numFieldEpoch ONCE!
    guard(bin(f, cur, Op::LeS, IT_W, kW(f, cur, 0), ivI));
    Inst* arrV = ld(f, cur, localPtrs[arrLoc], IT_W, 8, false, TC_LOCAL_W);
    guard(tagEq(f, cur, arrV, TAG_ARR));
    Inst* arrPtr = ptrOf(f, cur, arrV);
    Inst* arrLen = ld(f, cur, bin(f, cur, Op::Add, IT_W, arrPtr, kW(f, cur, (i64)offsetof(JSArray, len))), IT_W, 4, false, TC_ARR_HDR);
    Inst* endEx = lp.isLe ? bin(f, cur, Op::Add, IT_W, bnI, kW(f, cur, 1)) : bnI;
    guard(bin(f, cur, Op::LeS, IT_W, endEx, arrLen));
    Inst* arrData = ld(f, cur, arrPtr, IT_W, 8, false, TC_ARR_HDR);
    guard(bin(f, cur, Op::Eq, IT_W, ld(f, cur, kW(f, cur, (i64)(uintptr_t)&rt.numFieldEpoch), IT_W, 8, false, TC_EPOCH),
              kW(f, cur, (i64)rt.numFieldEpoch)));

    // Guard and unbox invariant numeric locals & reduction locals
    std::unordered_map<u32, Inst*> invF64, redSlots, tmpSlots;
    for (u32 loc : invNumLocs)
      invF64[loc] = loadLocalF64(loc);
    for (u32 loc : redLocs) {
      Inst* s = mkSlot();
      redSlots[loc] = s;
      st(f, cur, s, loadLocalF64(loc), 8, TC_LOCAL_F);
    }
    for (u32 loc : tmpLocs)
      tmpSlots[loc] = mkSlot();

    // Guard invariant objects ONCE and promote all accessed fields to scalar f64 slots (registers!)
    std::unordered_map<u32, Inst*> invObjPtr;
    for (auto& [loc, sid] : invObjShape) {
      Inst* ov = ld(f, cur, localPtrs[loc], IT_W, 8, false, TC_LOCAL_W);
      guard(tagEq(f, cur, ov, TAG_OBJ));
      Inst* op = ptrOf(f, cur, ov);
      Inst* ok = bin(f, cur, Op::Eq, IT_W, ext32(f, cur, Op::ZExt, ld(f, cur, op, IT_W, 4, false, TC_OBJ_SHAPE)), kW(f, cur, sid));
      if (invObjWritten[loc]) {
        Inst* fl = ext32(f, cur, Op::ZExt, ld(f, cur, bin(f, cur, Op::Add, IT_W, op, kW(f, cur, (i64)offsetof(JSObject, flags))), IT_W, 4, false, TC_OBJ_FLAGS));
        ok = bin(f, cur, Op::And, IT_W, ok, bin(f, cur, Op::Eq, IT_W, bin(f, cur, Op::And, IT_W, fl, kW(f, cur, OBJ_SLOW_SET)), kW(f, cur, 0)));
      }
      guard(ok);
      invObjPtr[loc] = op;
    }
    std::unordered_map<u64, Inst*> promSlots;
    auto fieldKey = [](u32 loc, u32 sl) -> u64 { return ((u64)loc << 32) | sl; };
    for (auto [loc, sl] : invObjFields) {
      Inst* s = mkSlot();
      promSlots[fieldKey(loc, sl)] = s;
      Inst* fa = bin(f, cur, Op::Add, IT_W, invObjPtr[loc], kW(f, cur, (i64)(offsetof(JSObject, inlineSlots) + sl * 8)));
      st(f, cur, s, ld(f, cur, fa, IT_F64, 8, false, TC_OBJ_SLOT), 8, TC_LOCAL_F);
    }

    Inst* ivSlot = mkSlot();
    st(f, cur, ivSlot, ivI, 8, TC_LOCAL_W);
    Block *fHdr = f->newBlock(nullptr), *fBody = f->newBlock(nullptr),
          *fExit = f->newBlock(nullptr), *bailB = f->newBlock(nullptr);
    irEmitBr(f, cur, fHdr, IRFunc::zeroLoc);

    // Loop header: pure integer compare
    Inst* iv = ld(f, fHdr, ivSlot, IT_W, 8, false, TC_LOCAL_W);
    condBr(f, fHdr, bin(f, fHdr, cmpOp, IT_W, iv, bnI), fBody, fExit, 999);

    // Loop body: load elem, guard elem tag/shape/flags/non-aliasing BEFORE any mutation
    Block* b = fBody;
    Inst* elVal = ld(f, b, bin(f, b, Op::Add, IT_W, arrData, bin(f, b, Op::Shl, IT_W, iv, kW(f, b, 3))), IT_W, 8, false, TC_ARR_DATA);
    {
      Block* ok = f->newBlock(nullptr);
      condBr(f, b, tagEq(f, b, elVal, TAG_OBJ), ok, bailB, 999);
      b = ok;
    }
    Inst* elPtr = ptrOf(f, b, elVal);
    {
      Inst* ok = bin(f, b, Op::Eq, IT_W, ext32(f, b, Op::ZExt, ld(f, b, elPtr, IT_W, 4, false, TC_OBJ_SHAPE)), kW(f, b, elemShape));
      if (elemWritten) {
        Inst* fl = ext32(f, b, Op::ZExt, ld(f, b, bin(f, b, Op::Add, IT_W, elPtr, kW(f, b, (i64)offsetof(JSObject, flags))), IT_W, 4, false, TC_OBJ_FLAGS));
        ok = bin(f, b, Op::And, IT_W, ok, bin(f, b, Op::Eq, IT_W, bin(f, b, Op::And, IT_W, fl, kW(f, b, OBJ_SLOW_SET)), kW(f, b, 0)));
      }
      for (auto& [loc, op] : invObjPtr)
        if (elemWritten || invObjWritten[loc])
          ok = bin(f, b, Op::And, IT_W, ok, bin(f, b, Op::Ne, IT_W, elPtr, op));
      Block* okB = f->newBlock(nullptr);
      condBr(f, b, ok, okB, bailB, 999);
      b = okB;
    }

    // Pure FP straight-line body using promoted invariant fields (registers) & direct elem inline slots!
    struct EItem {
      Inst* val = nullptr;
      bool isElem = false;
      u32 objLoc = UINT32_MAX;
    };
    std::vector<EItem> est;
    for (u32 pc = lp.bodyPc; pc < lp.stepPc; pc++) {
      const BcInst& bi = code[pc];
      if (bi.op == BcOp::PushNum) {
        est.push_back({kF(f, b, jf->nums[bi.imm]), false, UINT32_MAX});
      } else if (bi.op == BcOp::Pop) {
        est.pop_back();
      } else if (bi.op == BcOp::Dup) {
        est.push_back(est.back());
      } else if (bi.op == BcOp::LoadLocal) {
        if (bi.imm == lp.ivLocal)
          est.push_back({iToF(f, b, iv), false, UINT32_MAX});
        else if (bi.imm == elemLoc)
          est.push_back({nullptr, true, UINT32_MAX});
        else if (bi.imm == arrLoc)
          est.push_back({nullptr, false, UINT32_MAX});
        else if (invObjShape.count(bi.imm))
          est.push_back({nullptr, false, bi.imm});
        else if (redSlots.count(bi.imm))
          est.push_back({ld(f, b, redSlots[bi.imm], IT_F64, 8, false, TC_LOCAL_F), false, UINT32_MAX});
        else if (tmpSlots.count(bi.imm))
          est.push_back({ld(f, b, tmpSlots[bi.imm], IT_F64, 8, false, TC_LOCAL_F), false, UINT32_MAX});
        else
          est.push_back({invF64[bi.imm], false, UINT32_MAX});
      } else if (bi.op == BcOp::StoreLocal) {
        if (bi.imm == elemLoc)
          continue;
        Inst* v = est.back().val;
        if (redSlots.count(bi.imm))
          st(f, b, redSlots[bi.imm], v, 8, TC_LOCAL_F);
        else
          st(f, b, tmpSlots[bi.imm], v, 8, TC_LOCAL_F);
      } else if (bi.op == BcOp::GetElem) {
        est.pop_back();
        est.back() = {nullptr, true, UINT32_MAX};
      } else if (bi.op == BcOp::GetProp) {
        u32 sl = jf->propICs[bi.imm].entries[0].slot;
        EItem obj = est.back();
        if (obj.isElem) {
          Inst* fa = bin(f, b, Op::Add, IT_W, elPtr, kW(f, b, (i64)(offsetof(JSObject, inlineSlots) + sl * 8)));
          est.back() = {ld(f, b, fa, IT_F64, 8, false, TC_OBJ_SLOT), false, UINT32_MAX};
        } else {
          est.back() = {ld(f, b, promSlots[fieldKey(obj.objLoc, sl)], IT_F64, 8, false, TC_LOCAL_F), false, UINT32_MAX};
        }
      } else if (bi.op == BcOp::SetProp) {
        u32 sl = jf->propICs[bi.imm].entries[0].slot;
        Inst* v = est.back().val;
        est.pop_back();
        EItem obj = est.back();
        if (obj.isElem) {
          Inst* fa = bin(f, b, Op::Add, IT_W, elPtr, kW(f, b, (i64)(offsetof(JSObject, inlineSlots) + sl * 8)));
          st(f, b, fa, v, 8, TC_OBJ_SLOT);
        } else {
          st(f, b, promSlots[fieldKey(obj.objLoc, sl)], v, 8, TC_LOCAL_F);
        }
        est.back() = {v, false, UINT32_MAX};
      } else if (bi.op == BcOp::BinOp) {
        Inst* y = est.back().val;
        est.pop_back();
        Op op = bi.imm == B_ADD ? Op::FAdd : bi.imm == B_SUB ? Op::FSub
                                         : bi.imm == B_MUL   ? Op::FMul
                                                             : Op::FDiv;
        est.back() = {bin(f, b, op, IT_F64, est.back().val, y), false, UINT32_MAX};
      } else if (bi.op == BcOp::UnOp) {
        if (bi.imm == U_NEG)
          est.back().val = un(f, b, Op::FNeg, IT_F64, est.back().val);
      } else if (bi.op == BcOp::Math) {
        if (bi.imm <= M_CEIL) {
          Inst* r = un(f, b, bi.imm == M_SQRT ? Op::FSqrt : bi.imm == M_ABS ? Op::FAbs
                                                                            : Op::FRound,
                       IT_F64, est.back().val);
          if (bi.imm == M_FLOOR)
            r->imm = FR_FLOOR;
          else if (bi.imm == M_CEIL)
            r->imm = FR_CEIL;
          est.back() = {r, false, UINT32_MAX};
        } else {
          Inst* y = est.back().val;
          est.pop_back();
          Inst* r = bin(f, b, bi.imm == M_MIN ? Op::FMin : Op::FMax, IT_F64, est.back().val, y);
          r->imm = FMM_IEEE;
          est.back() = {r, false, UINT32_MAX};
        }
      }
    }
    st(f, b, ivSlot, bin(f, b, Op::Add, IT_W, iv, kW(f, b, 1)), 8, TC_LOCAL_W);
    irEmitBr(f, b, fHdr, IRFunc::zeroLoc);

    // Shared writeback helper for both normal exit (fExit -> endBlk) and cold bail (bailB -> genHdr)
    auto emitWriteback = [&](Block* wb, Block* target) {
      for (auto [loc, sl] : invObjWrittenFields) {
        Inst* fa = bin(f, wb, Op::Add, IT_W, invObjPtr[loc], kW(f, wb, (i64)(offsetof(JSObject, inlineSlots) + sl * 8)));
        st(f, wb, fa, ld(f, wb, promSlots[fieldKey(loc, sl)], IT_F64, 8, false, TC_LOCAL_F), 8, TC_OBJ_SLOT);
      }
      for (u32 loc : redLocs) {
        Inst* v = ld(f, wb, redSlots[loc], IT_F64, 8, false, TC_LOCAL_F);
        if (intLoc[loc] == IL_EXACT)
          st(f, wb, localPtrs[loc], fToI(f, wb, v), 8, TC_LOCAL_W);
        else if (numLoc[loc])
          st(f, wb, localPtrs[loc], v, 8, TC_LOCAL_F);
        else
          st(f, wb, localPtrs[loc], un(f, wb, Op::Bitcast, IT_W, v), 8, TC_LOCAL_W);
      }
      Inst* curIv = ld(f, wb, ivSlot, IT_W, 8, false, TC_LOCAL_W);
      if (intLoc[lp.ivLocal] == IL_EXACT)
        st(f, wb, localPtrs[lp.ivLocal], curIv, 8, TC_LOCAL_W);
      else if (numLoc[lp.ivLocal])
        st(f, wb, localPtrs[lp.ivLocal], iToF(f, wb, curIv), 8, TC_LOCAL_F);
      else
        st(f, wb, localPtrs[lp.ivLocal], un(f, wb, Op::Bitcast, IT_W, iToF(f, wb, curIv)), 8, TC_LOCAL_W);
      irEmitBr(f, wb, target, IRFunc::zeroLoc);
    };
    emitWriteback(fExit, endBlk);
    emitWriteback(bailB, genHdr);
    return true;
  }

  // General pairwise nested object-array loop:
  //   for (i = 0; i < n; i++) { const bi = arr[i]; ...; for (j = i+1; j < n; j++) { const bj = arr[j]; ... } }
  // Hoists JSArray header/data/bounds, numFieldEpoch, and runs an O(n) pre-validation pass over
  // arr[i0..endEx-1] ONCE before the outer loop, eliminating all O(n^2) tag/shape/flags guards
  // inside both loops and promoting outer-element fields into XMM registers across the inner loop!
  bool tryEmitNestedObjArrayLoop(const JSProto* jf, IRFunc* f, const ForLoopHint& lp, Block* pre, Block* genHdr,
                                 Block* endBlk, const std::vector<Inst*>& localPtrs, const std::vector<bool>& numLoc,
                                 const std::vector<u8>& intLoc) {
    if (lp.stepLocal != UINT32_MAX || lp.stepConst != 1 || lp.bodyPc >= lp.stepPc)
      return false;
    const ForLoopHint* inLp = nullptr;
    for (const ForLoopHint& cand : jf->loops) {
      if (cand.headerPc > lp.bodyPc && cand.endPc <= lp.stepPc) {
        if (inLp)
          return false;
        inLp = &cand;
      }
    }
    if (!inLp || inLp->stepLocal != UINT32_MAX || inLp->stepConst != 1 || inLp->endPc != lp.stepPc)
      return false;
    if (inLp->boundLocal != lp.boundLocal || inLp->boundConst != lp.boundConst || inLp->isLe != lp.isLe)
      return false;
    if (inLp->ivLocal == lp.ivLocal)
      return false;

    const auto& code = jf->code;
    u32 arrLoc = UINT32_MAX, outerObjLoc = UINT32_MAX, innerObjLoc = UINT32_MAX, elemShape = UINT32_MAX;
    bool outerWritten = false, innerWritten = false;
    std::unordered_set<u32> outerSetupLocs, innerTmpLocs, redLocs, invNumLocs, readBeforeWrite;
    std::vector<u32> outerFieldSlots, outerWrittenSlots;
    auto addSlot = [](std::vector<u32>& v, u32 sl) {
      for (u32 x : v)
        if (x == sl)
          return;
      v.push_back(sl);
    };

    // Pass 1A: Analyze outer setup [lp.bodyPc, inLp->headerPc)
    struct AItem {
      enum Kind : u8 { A_NUM,
                       A_LOC,
                       A_OUTER_OBJ,
                       A_INNER_OBJ,
                       A_JINIT } kind = A_NUM;
      u32 loc = UINT32_MAX;
      i32 off = 0;
    };
    bool hasJInit = false;
    i32 jInitOff = 0;
    bool jInitFromI = false;
    std::vector<AItem> stk;
    auto noteReadOuter = [&](const AItem& it) -> bool {
      if (it.kind == AItem::A_OUTER_OBJ || it.kind == AItem::A_INNER_OBJ)
        return false;
      if (it.kind == AItem::A_LOC) {
        if (it.loc == lp.ivLocal)
          return true;
        if (it.loc == arrLoc || it.loc == outerObjLoc || it.loc == inLp->ivLocal)
          return false;
        if (!outerSetupLocs.count(it.loc)) {
          readBeforeWrite.insert(it.loc);
          invNumLocs.insert(it.loc);
        }
      }
      return true;
    };
    for (u32 pc = lp.bodyPc; pc < inLp->headerPc; pc++) {
      const BcInst& bi = code[pc];
      if (bi.op == BcOp::PushNum) {
        double cv = jf->nums[bi.imm];
        if (cv == (double)(i32)cv && cv >= -16 && cv <= 16)
          stk.push_back({AItem::A_NUM, UINT32_MAX, (i32)cv});
        else
          stk.push_back({AItem::A_NUM, UINT32_MAX, INT32_MIN});
      } else if (bi.op == BcOp::Pop) {
        if (stk.empty())
          return false;
        stk.pop_back();
      } else if (bi.op == BcOp::Dup) {
        if (stk.empty())
          return false;
        stk.push_back(stk.back());
      } else if (bi.op == BcOp::LoadLocal) {
        if (bi.imm == outerObjLoc)
          stk.push_back({AItem::A_OUTER_OBJ, bi.imm, 0});
        else if (outerSetupLocs.count(bi.imm))
          stk.push_back({AItem::A_NUM, UINT32_MAX, INT32_MIN});
        else
          stk.push_back({AItem::A_LOC, bi.imm, 0});
      } else if (bi.op == BcOp::StoreLocal) {
        if (stk.empty() || bi.imm == lp.ivLocal || bi.imm == arrLoc)
          return false;
        AItem top = stk.back();
        if (bi.imm == inLp->ivLocal) {
          if (top.kind == AItem::A_JINIT) {
            jInitFromI = true;
            jInitOff = top.off;
          } else if (top.kind == AItem::A_LOC && top.loc == lp.ivLocal) {
            jInitFromI = true;
            jInitOff = 0;
          } else if (top.kind == AItem::A_NUM && top.off == 0) {
            jInitFromI = false;
            jInitOff = 0;
          } else {
            return false;
          }
          hasJInit = true;
          stk.back() = {AItem::A_NUM, UINT32_MAX, INT32_MIN};
        } else if (top.kind == AItem::A_OUTER_OBJ) {
          if (outerObjLoc != UINT32_MAX && outerObjLoc != bi.imm)
            return false;
          outerObjLoc = bi.imm;
          stk.back() = {AItem::A_OUTER_OBJ, bi.imm, 0};
        } else {
          if (bi.imm == outerObjLoc || !noteReadOuter(top))
            return false;
          if (readBeforeWrite.count(bi.imm)) {
            redLocs.insert(bi.imm);
            invNumLocs.erase(bi.imm);
          } else if (!redLocs.count(bi.imm)) {
            outerSetupLocs.insert(bi.imm);
          }
          stk.back() = {AItem::A_NUM, UINT32_MAX, INT32_MIN};
        }
      } else if (bi.op == BcOp::GetElem) {
        if (stk.size() < 2)
          return false;
        AItem idx = stk.back();
        stk.pop_back();
        AItem arr = stk.back();
        if (idx.kind != AItem::A_LOC || idx.loc != lp.ivLocal)
          return false;
        if (arr.kind != AItem::A_LOC || arr.loc == lp.ivLocal || outerSetupLocs.count(arr.loc) || invNumLocs.count(arr.loc))
          return false;
        if (jf->elemICs[bi.imm].kind != EK_ARR)
          return false;
        if (arrLoc != UINT32_MAX && arrLoc != arr.loc)
          return false;
        arrLoc = arr.loc;
        stk.back() = {AItem::A_OUTER_OBJ, UINT32_MAX, 0};
      } else if (bi.op == BcOp::GetProp) {
        if (stk.empty() || stk.back().kind != AItem::A_OUTER_OBJ)
          return false;
        const PropIC& pic = jf->propICs[bi.imm];
        if (pic.mega || pic.count != 1 || pic.entries[0].kind != PK_OWN || pic.entries[0].slot >= INLINE_SLOTS)
          return false;
        u32 sid = pic.entries[0].shapeId;
        if (sid >= rt.shapes.size() || rt.shapes[sid].nonNumMask != 0)
          return false;
        if (elemShape != UINT32_MAX && elemShape != sid)
          return false;
        elemShape = sid;
        stk.back() = {AItem::A_NUM, UINT32_MAX, INT32_MIN};
      } else if (bi.op == BcOp::BinOp) {
        if (stk.size() < 2 || (bi.imm != B_ADD && bi.imm != B_SUB && bi.imm != B_MUL && bi.imm != B_DIV))
          return false;
        AItem b = stk.back();
        stk.pop_back();
        AItem a = stk.back();
        if (bi.imm == B_ADD && a.kind == AItem::A_LOC && a.loc == lp.ivLocal && b.kind == AItem::A_NUM && b.off >= 0 && b.off <= 4) {
          stk.back() = {AItem::A_JINIT, UINT32_MAX, b.off};
        } else {
          if (!noteReadOuter(a) || !noteReadOuter(b))
            return false;
          stk.back() = {AItem::A_NUM, UINT32_MAX, INT32_MIN};
        }
      } else if (bi.op == BcOp::UnOp) {
        if (stk.empty() || (bi.imm != U_NEG && bi.imm != U_POS) || !noteReadOuter(stk.back()))
          return false;
        stk.back() = {AItem::A_NUM, UINT32_MAX, INT32_MIN};
      } else if (bi.op == BcOp::Math) {
        if (bi.imm > M_MAX)
          return false;
        u32 ar = bi.imm <= M_CEIL ? 1u : 2u;
        if (stk.size() < ar)
          return false;
        if (ar == 2) {
          AItem b = stk.back();
          stk.pop_back();
          if (!noteReadOuter(b))
            return false;
        }
        if (!noteReadOuter(stk.back()))
          return false;
        stk.back() = {AItem::A_NUM, UINT32_MAX, INT32_MIN};
      } else {
        return false;
      }
    }
    if (!stk.empty() || !hasJInit || arrLoc == UINT32_MAX || outerObjLoc == UINT32_MAX)
      return false;

    // Pass 1B: Analyze inner body [inLp->bodyPc, inLp->stepPc)
    std::unordered_set<u32> innerWrittenLocs;
    auto noteReadInner = [&](const AItem& it) -> bool {
      if (it.kind == AItem::A_OUTER_OBJ || it.kind == AItem::A_INNER_OBJ)
        return false;
      if (it.kind == AItem::A_LOC) {
        if (it.loc == lp.ivLocal || it.loc == inLp->ivLocal || outerSetupLocs.count(it.loc) || redLocs.count(it.loc))
          return true;
        if (it.loc == arrLoc || it.loc == outerObjLoc || it.loc == innerObjLoc)
          return false;
        if (!innerWrittenLocs.count(it.loc)) {
          readBeforeWrite.insert(it.loc);
          invNumLocs.insert(it.loc);
        }
      }
      return true;
    };
    for (u32 pc = inLp->bodyPc; pc < inLp->stepPc; pc++) {
      const BcInst& bi = code[pc];
      if (bi.op == BcOp::PushNum) {
        stk.push_back({AItem::A_NUM, UINT32_MAX, 0});
      } else if (bi.op == BcOp::Pop) {
        if (stk.empty())
          return false;
        stk.pop_back();
      } else if (bi.op == BcOp::Dup) {
        if (stk.empty())
          return false;
        stk.push_back(stk.back());
      } else if (bi.op == BcOp::LoadLocal) {
        if (bi.imm == outerObjLoc)
          stk.push_back({AItem::A_OUTER_OBJ, bi.imm, 0});
        else if (bi.imm == innerObjLoc)
          stk.push_back({AItem::A_INNER_OBJ, bi.imm, 0});
        else if (innerWrittenLocs.count(bi.imm) || outerSetupLocs.count(bi.imm))
          stk.push_back({AItem::A_NUM, UINT32_MAX, 0});
        else
          stk.push_back({AItem::A_LOC, bi.imm, 0});
      } else if (bi.op == BcOp::StoreLocal) {
        if (stk.empty() || bi.imm == lp.ivLocal || bi.imm == inLp->ivLocal || bi.imm == arrLoc ||
            bi.imm == outerObjLoc || outerSetupLocs.count(bi.imm))
          return false;
        AItem top = stk.back();
        if (top.kind == AItem::A_INNER_OBJ) {
          if (innerObjLoc != UINT32_MAX && innerObjLoc != bi.imm)
            return false;
          innerObjLoc = bi.imm;
          innerWrittenLocs.insert(bi.imm);
          stk.back() = {AItem::A_INNER_OBJ, bi.imm, 0};
        } else {
          if (bi.imm == innerObjLoc || !noteReadInner(top))
            return false;
          if (readBeforeWrite.count(bi.imm) || redLocs.count(bi.imm)) {
            redLocs.insert(bi.imm);
            invNumLocs.erase(bi.imm);
          } else {
            innerTmpLocs.insert(bi.imm);
          }
          innerWrittenLocs.insert(bi.imm);
          stk.back() = {AItem::A_NUM, UINT32_MAX, 0};
        }
      } else if (bi.op == BcOp::GetElem) {
        if (stk.size() < 2)
          return false;
        AItem idx = stk.back();
        stk.pop_back();
        AItem arr = stk.back();
        if (idx.kind != AItem::A_LOC || idx.loc != inLp->ivLocal)
          return false;
        if (arr.kind != AItem::A_LOC || arr.loc != arrLoc)
          return false;
        if (jf->elemICs[bi.imm].kind != EK_ARR)
          return false;
        stk.back() = {AItem::A_INNER_OBJ, UINT32_MAX, 0};
      } else if (bi.op == BcOp::GetProp || bi.op == BcOp::SetProp) {
        bool isSet = (bi.op == BcOp::SetProp);
        if (stk.size() < (isSet ? 2u : 1u))
          return false;
        if (isSet) {
          AItem val = stk.back();
          stk.pop_back();
          if (!noteReadInner(val))
            return false;
        }
        const PropIC& pic = jf->propICs[bi.imm];
        if (pic.mega || pic.count != 1 || pic.entries[0].kind != PK_OWN || pic.entries[0].slot >= INLINE_SLOTS)
          return false;
        u32 sid = pic.entries[0].shapeId, sl = pic.entries[0].slot;
        if (sid >= rt.shapes.size() || rt.shapes[sid].nonNumMask != 0)
          return false;
        if (elemShape != UINT32_MAX && elemShape != sid)
          return false;
        elemShape = sid;
        AItem obj = stk.back();
        if (obj.kind == AItem::A_INNER_OBJ) {
          if (isSet)
            innerWritten = true;
        } else if (obj.kind == AItem::A_OUTER_OBJ) {
          addSlot(outerFieldSlots, sl);
          if (isSet) {
            outerWritten = true;
            addSlot(outerWrittenSlots, sl);
          }
        } else {
          return false;
        }
        stk.back() = {AItem::A_NUM, UINT32_MAX, 0};
      } else if (bi.op == BcOp::BinOp) {
        if (stk.size() < 2 || (bi.imm != B_ADD && bi.imm != B_SUB && bi.imm != B_MUL && bi.imm != B_DIV))
          return false;
        AItem b = stk.back();
        stk.pop_back();
        AItem a = stk.back();
        if (!noteReadInner(a) || !noteReadInner(b))
          return false;
        stk.back() = {AItem::A_NUM, UINT32_MAX, 0};
      } else if (bi.op == BcOp::UnOp) {
        if (stk.empty() || (bi.imm != U_NEG && bi.imm != U_POS) || !noteReadInner(stk.back()))
          return false;
        stk.back() = {AItem::A_NUM, UINT32_MAX, 0};
      } else if (bi.op == BcOp::Math) {
        if (bi.imm > M_MAX)
          return false;
        u32 ar = bi.imm <= M_CEIL ? 1u : 2u;
        if (stk.size() < ar)
          return false;
        if (ar == 2) {
          AItem b = stk.back();
          stk.pop_back();
          if (!noteReadInner(b))
            return false;
        }
        if (!noteReadInner(stk.back()))
          return false;
        stk.back() = {AItem::A_NUM, UINT32_MAX, 0};
      } else {
        return false;
      }
    }
    if (!stk.empty() || elemShape == UINT32_MAX)
      return false;

    // Ensure outerObjLoc, innerObjLoc, outerSetupLocs, innerTmpLocs are dead outside the outer loop
    for (u32 pc = 0; pc < (u32)code.size(); pc++) {
      if (pc >= lp.bodyPc && pc < lp.stepPc)
        continue;
      if (code[pc].op == BcOp::LoadLocal) {
        u32 l = code[pc].imm;
        if (l == outerObjLoc || l == innerObjLoc || l == inLp->ivLocal || outerSetupLocs.count(l) || innerTmpLocs.count(l))
          return false;
      }
    }

    Block* entry = f->blocks[0];
    auto mkSlot = [&]() {
      u32 s = f->slots.n;
      f->slots.push(Slot{8, 8});
      Inst* sp = f->emitAt(entry, entry->insts.n - 1, Op::Slot, IT_W);
      sp->imm = s;
      return sp;
    };

    Block* cur = pre;
    auto guard = [&](Inst* c) {
      Block* ok = f->newBlock(nullptr);
      condBr(f, cur, c, ok, genHdr, 999);
      cur = ok;
    };
    auto loadLocalF64 = [&](u32 loc) -> Inst* {
      if (intLoc[loc] == IL_EXACT)
        return iToF(f, cur, ld(f, cur, localPtrs[loc], IT_W, 8, false, TC_LOCAL_W));
      if (numLoc[loc])
        return ld(f, cur, localPtrs[loc], IT_F64, 8, false, TC_LOCAL_F);
      Inst* v = ld(f, cur, localPtrs[loc], IT_W, 8, false, TC_LOCAL_W);
      guard(isNumIR(f, cur, v));
      return un(f, cur, Op::Bitcast, IT_F64, v);
    };

    Inst* ivI = nullptr;
    if (intLoc[lp.ivLocal] == IL_EXACT) {
      ivI = ld(f, cur, localPtrs[lp.ivLocal], IT_W, 8, false, TC_LOCAL_W);
    } else {
      Inst* ivF = loadLocalF64(lp.ivLocal);
      ivI = fToI(f, cur, ivF);
      guard(bin(f, cur, Op::FEq, IT_W, iToF(f, cur, ivI), ivF));
    }
    Inst* bnI = nullptr;
    if (lp.boundLocal != UINT32_MAX) {
      if (intLoc[lp.boundLocal] == IL_EXACT)
        bnI = ld(f, cur, localPtrs[lp.boundLocal], IT_W, 8, false, TC_LOCAL_W);
      else {
        Inst* bnF = loadLocalF64(lp.boundLocal);
        bnI = fToI(f, cur, bnF);
        guard(bin(f, cur, Op::FEq, IT_W, iToF(f, cur, bnI), bnF));
      }
    } else {
      if ((double)(i64)lp.boundConst != lp.boundConst)
        return false;
      bnI = kW(f, cur, (i64)lp.boundConst);
    }

    Op cmpOp = lp.isLe ? Op::LeS : Op::LtS;
    Block* nonEmpty = f->newBlock(nullptr);
    condBr(f, cur, bin(f, cur, cmpOp, IT_W, ivI, bnI), nonEmpty, endBlk, 999);
    cur = nonEmpty;

    guard(bin(f, cur, Op::LeS, IT_W, kW(f, cur, 0), ivI));
    Inst* arrV = ld(f, cur, localPtrs[arrLoc], IT_W, 8, false, TC_LOCAL_W);
    guard(tagEq(f, cur, arrV, TAG_ARR));
    Inst* arrPtr = ptrOf(f, cur, arrV);
    Inst* arrLen = ld(f, cur, bin(f, cur, Op::Add, IT_W, arrPtr, kW(f, cur, (i64)offsetof(JSArray, len))), IT_W, 4, false, TC_ARR_HDR);
    Inst* endEx = lp.isLe ? bin(f, cur, Op::Add, IT_W, bnI, kW(f, cur, 1)) : bnI;
    guard(bin(f, cur, Op::LeS, IT_W, endEx, arrLen));
    Inst* arrData = ld(f, cur, arrPtr, IT_W, 8, false, TC_ARR_HDR);
    guard(bin(f, cur, Op::Eq, IT_W, ld(f, cur, kW(f, cur, (i64)(uintptr_t)&rt.numFieldEpoch), IT_W, 8, false, TC_EPOCH),
              kW(f, cur, (i64)rt.numFieldEpoch)));

    std::unordered_map<u32, Inst*> invF64, redSlots, setupSlots, tmpSlots, promSlots;
    for (u32 loc : invNumLocs)
      invF64[loc] = loadLocalF64(loc);
    for (u32 loc : redLocs) {
      Inst* s = mkSlot();
      redSlots[loc] = s;
      st(f, cur, s, loadLocalF64(loc), 8, TC_LOCAL_F);
    }
    for (u32 loc : outerSetupLocs)
      setupSlots[loc] = mkSlot();
    for (u32 loc : innerTmpLocs)
      tmpSlots[loc] = mkSlot();
    for (u32 sl : outerFieldSlots)
      promSlots[sl] = mkSlot();

    // O(n) pre-validation pass over arr[kStart..endEx-1]: proves EVERY element has TAG_OBJ,
    // exact elemShape, and OBJ_SLOW_SET == 0 BEFORE any mutation!
    Inst* chkStart = jInitFromI ? ivI : kW(f, cur, 0);
    Inst* chkSlot = mkSlot();
    st(f, cur, chkSlot, chkStart, 8, TC_LOCAL_W);
    Block *chkHdr = f->newBlock(nullptr), *chkBody = f->newBlock(nullptr),
          *chkOk = f->newBlock(nullptr), *oStart = f->newBlock(nullptr);
    irEmitBr(f, cur, chkHdr, IRFunc::zeroLoc);
    Inst* ck = ld(f, chkHdr, chkSlot, IT_W, 8, false, TC_LOCAL_W);
    condBr(f, chkHdr, bin(f, chkHdr, Op::LtS, IT_W, ck, endEx), chkBody, oStart, 999);
    Inst* cv = ld(f, chkBody, bin(f, chkBody, Op::Add, IT_W, arrData, bin(f, chkBody, Op::Shl, IT_W, ck, kW(f, chkBody, 3))), IT_W, 8, false, TC_ARR_DATA);
    condBr(f, chkBody, tagEq(f, chkBody, cv, TAG_OBJ), chkOk, genHdr, 999);
    Inst* cp = ptrOf(f, chkOk, cv);
    Inst* cok = bin(f, chkOk, Op::Eq, IT_W, ext32(f, chkOk, Op::ZExt, ld(f, chkOk, cp, IT_W, 4, false, TC_OBJ_SHAPE)), kW(f, chkOk, elemShape));
    if (outerWritten || innerWritten) {
      Inst* fl = ext32(f, chkOk, Op::ZExt, ld(f, chkOk, bin(f, chkOk, Op::Add, IT_W, cp, kW(f, chkOk, (i64)offsetof(JSObject, flags))), IT_W, 4, false, TC_OBJ_FLAGS));
      cok = bin(f, chkOk, Op::And, IT_W, cok, bin(f, chkOk, Op::Eq, IT_W, bin(f, chkOk, Op::And, IT_W, fl, kW(f, chkOk, OBJ_SLOW_SET)), kW(f, chkOk, 0)));
    }
    Block* chkStep = f->newBlock(nullptr);
    condBr(f, chkOk, cok, chkStep, genHdr, 999);
    st(f, chkStep, chkSlot, bin(f, chkStep, Op::Add, IT_W, ck, kW(f, chkStep, 1)), 8, TC_LOCAL_W);
    irEmitBr(f, chkStep, chkHdr, IRFunc::zeroLoc);

    // Outer loop: ZERO guards on arr/bi/bj/shape/flags/epoch!
    Inst* iSlot = mkSlot();
    Inst* jSlot = mkSlot();
    st(f, oStart, iSlot, ivI, 8, TC_LOCAL_W);
    Block *oHdr = f->newBlock(nullptr), *oBody = f->newBlock(nullptr),
          *jHdr = f->newBlock(nullptr), *jBody = f->newBlock(nullptr),
          *jStep = f->newBlock(nullptr), *oStep = f->newBlock(nullptr), *oExit = f->newBlock(nullptr);
    irEmitBr(f, oStart, oHdr, IRFunc::zeroLoc);

    Inst* iv = ld(f, oHdr, iSlot, IT_W, 8, false, TC_LOCAL_W);
    condBr(f, oHdr, bin(f, oHdr, cmpOp, IT_W, iv, bnI), oBody, oExit, 999);

    Inst* biVal = ld(f, oBody, bin(f, oBody, Op::Add, IT_W, arrData, bin(f, oBody, Op::Shl, IT_W, iv, kW(f, oBody, 3))), IT_W, 8, false, TC_ARR_DATA);
    Inst* biPtr = ptrOf(f, oBody, biVal);

    // Emit outer setup [lp.bodyPc, inLp->headerPc)
    {
      std::vector<Inst*> ost;
      for (u32 pc = lp.bodyPc; pc < inLp->headerPc; pc++) {
        const BcInst& bi = code[pc];
        if (bi.op == BcOp::PushNum) {
          ost.push_back(kF(f, oBody, jf->nums[bi.imm]));
        } else if (bi.op == BcOp::Pop) {
          ost.pop_back();
        } else if (bi.op == BcOp::Dup) {
          ost.push_back(ost.back());
        } else if (bi.op == BcOp::LoadLocal) {
          if (bi.imm == lp.ivLocal)
            ost.push_back(iToF(f, oBody, iv));
          else if (bi.imm == arrLoc || bi.imm == outerObjLoc)
            ost.push_back(nullptr);
          else if (redSlots.count(bi.imm))
            ost.push_back(ld(f, oBody, redSlots[bi.imm], IT_F64, 8, false, TC_LOCAL_F));
          else if (setupSlots.count(bi.imm))
            ost.push_back(ld(f, oBody, setupSlots[bi.imm], IT_F64, 8, false, TC_LOCAL_F));
          else
            ost.push_back(invF64[bi.imm]);
        } else if (bi.op == BcOp::StoreLocal) {
          if (bi.imm == outerObjLoc || bi.imm == inLp->ivLocal)
            continue;
          if (redSlots.count(bi.imm))
            st(f, oBody, redSlots[bi.imm], ost.back(), 8, TC_LOCAL_F);
          else
            st(f, oBody, setupSlots[bi.imm], ost.back(), 8, TC_LOCAL_F);
        } else if (bi.op == BcOp::GetElem) {
          ost.pop_back();
          ost.back() = nullptr;
        } else if (bi.op == BcOp::GetProp) {
          u32 sl = jf->propICs[bi.imm].entries[0].slot;
          Inst* fa = bin(f, oBody, Op::Add, IT_W, biPtr, kW(f, oBody, (i64)(offsetof(JSObject, inlineSlots) + sl * 8)));
          ost.back() = ld(f, oBody, fa, IT_F64, 8, false, TC_OBJ_SLOT);
        } else if (bi.op == BcOp::BinOp) {
          Inst* y = ost.back();
          ost.pop_back();
          Op op = bi.imm == B_ADD ? Op::FAdd : bi.imm == B_SUB ? Op::FSub
                                           : bi.imm == B_MUL   ? Op::FMul
                                                               : Op::FDiv;
          ost.back() = bin(f, oBody, op, IT_F64, ost.back(), y);
        } else if (bi.op == BcOp::UnOp) {
          if (bi.imm == U_NEG)
            ost.back() = un(f, oBody, Op::FNeg, IT_F64, ost.back());
        } else if (bi.op == BcOp::Math) {
          if (bi.imm <= M_CEIL) {
            Inst* r = un(f, oBody, bi.imm == M_SQRT ? Op::FSqrt : bi.imm == M_ABS ? Op::FAbs
                                                                                  : Op::FRound,
                         IT_F64, ost.back());
            if (bi.imm == M_FLOOR)
              r->imm = FR_FLOOR;
            else if (bi.imm == M_CEIL)
              r->imm = FR_CEIL;
            ost.back() = r;
          } else {
            Inst* y = ost.back();
            ost.pop_back();
            Inst* r = bin(f, oBody, bi.imm == M_MIN ? Op::FMin : Op::FMax, IT_F64, ost.back(), y);
            r->imm = FMM_IEEE;
            ost.back() = r;
          }
        }
      }
    }
    for (u32 sl : outerFieldSlots) {
      Inst* fa = bin(f, oBody, Op::Add, IT_W, biPtr, kW(f, oBody, (i64)(offsetof(JSObject, inlineSlots) + sl * 8)));
      st(f, oBody, promSlots[sl], ld(f, oBody, fa, IT_F64, 8, false, TC_OBJ_SLOT), 8, TC_LOCAL_F);
    }
    Inst* jInit = jInitFromI ? (jInitOff ? bin(f, oBody, Op::Add, IT_W, iv, kW(f, oBody, jInitOff)) : iv) : kW(f, oBody, jInitOff);
    st(f, oBody, jSlot, jInit, 8, TC_LOCAL_W);
    irEmitBr(f, oBody, jHdr, IRFunc::zeroLoc);

    // Inner loop: pure integer compare, direct ptr load, ZERO shape/tag/flags guards!
    Inst* jv = ld(f, jHdr, jSlot, IT_W, 8, false, TC_LOCAL_W);
    condBr(f, jHdr, bin(f, jHdr, cmpOp, IT_W, jv, bnI), jBody, oStep, 999);
    Inst* bjVal = ld(f, jBody, bin(f, jBody, Op::Add, IT_W, arrData, bin(f, jBody, Op::Shl, IT_W, jv, kW(f, jBody, 3))), IT_W, 8, false, TC_ARR_DATA);
    Inst* bjPtr = ptrOf(f, jBody, bjVal);

    auto emitInner = [&](Block* b, bool useProm) {
      struct EItem {
        Inst* val = nullptr;
        u8 objK = 0;  // 0=num, 1=outer, 2=inner
      };
      std::vector<EItem> est;
      for (u32 pc = inLp->bodyPc; pc < inLp->stepPc; pc++) {
        const BcInst& bi = code[pc];
        if (bi.op == BcOp::PushNum) {
          est.push_back({kF(f, b, jf->nums[bi.imm]), 0});
        } else if (bi.op == BcOp::Pop) {
          est.pop_back();
        } else if (bi.op == BcOp::Dup) {
          est.push_back(est.back());
        } else if (bi.op == BcOp::LoadLocal) {
          if (bi.imm == lp.ivLocal)
            est.push_back({iToF(f, b, iv), 0});
          else if (bi.imm == inLp->ivLocal)
            est.push_back({iToF(f, b, jv), 0});
          else if (bi.imm == outerObjLoc)
            est.push_back({nullptr, 1});
          else if (bi.imm == innerObjLoc)
            est.push_back({nullptr, 2});
          else if (bi.imm == arrLoc)
            est.push_back({nullptr, 0});
          else if (redSlots.count(bi.imm))
            est.push_back({ld(f, b, redSlots[bi.imm], IT_F64, 8, false, TC_LOCAL_F), 0});
          else if (setupSlots.count(bi.imm))
            est.push_back({ld(f, b, setupSlots[bi.imm], IT_F64, 8, false, TC_LOCAL_F), 0});
          else if (tmpSlots.count(bi.imm))
            est.push_back({ld(f, b, tmpSlots[bi.imm], IT_F64, 8, false, TC_LOCAL_F), 0});
          else
            est.push_back({invF64[bi.imm], 0});
        } else if (bi.op == BcOp::StoreLocal) {
          if (bi.imm == innerObjLoc)
            continue;
          Inst* v = est.back().val;
          if (redSlots.count(bi.imm))
            st(f, b, redSlots[bi.imm], v, 8, TC_LOCAL_F);
          else
            st(f, b, tmpSlots[bi.imm], v, 8, TC_LOCAL_F);
        } else if (bi.op == BcOp::GetElem) {
          est.pop_back();
          est.back() = {nullptr, 2};
        } else if (bi.op == BcOp::GetProp) {
          u32 sl = jf->propICs[bi.imm].entries[0].slot;
          u8 ok = est.back().objK;
          if (ok == 1 && useProm) {
            est.back() = {ld(f, b, promSlots[sl], IT_F64, 8, false, TC_LOCAL_F), 0};
          } else {
            Inst* base = (ok == 1) ? biPtr : bjPtr;
            Inst* fa = bin(f, b, Op::Add, IT_W, base, kW(f, b, (i64)(offsetof(JSObject, inlineSlots) + sl * 8)));
            est.back() = {ld(f, b, fa, IT_F64, 8, false, TC_OBJ_SLOT), 0};
          }
        } else if (bi.op == BcOp::SetProp) {
          u32 sl = jf->propICs[bi.imm].entries[0].slot;
          Inst* v = est.back().val;
          est.pop_back();
          u8 ok = est.back().objK;
          if (ok == 1 && useProm) {
            st(f, b, promSlots[sl], v, 8, TC_LOCAL_F);
          } else {
            Inst* base = (ok == 1) ? biPtr : bjPtr;
            Inst* fa = bin(f, b, Op::Add, IT_W, base, kW(f, b, (i64)(offsetof(JSObject, inlineSlots) + sl * 8)));
            st(f, b, fa, v, 8, TC_OBJ_SLOT);
          }
          est.back() = {v, 0};
        } else if (bi.op == BcOp::BinOp) {
          Inst* y = est.back().val;
          est.pop_back();
          Op op = bi.imm == B_ADD ? Op::FAdd : bi.imm == B_SUB ? Op::FSub
                                           : bi.imm == B_MUL   ? Op::FMul
                                                               : Op::FDiv;
          est.back() = {bin(f, b, op, IT_F64, est.back().val, y), 0};
        } else if (bi.op == BcOp::UnOp) {
          if (bi.imm == U_NEG)
            est.back().val = un(f, b, Op::FNeg, IT_F64, est.back().val);
        } else if (bi.op == BcOp::Math) {
          if (bi.imm <= M_CEIL) {
            Inst* r = un(f, b, bi.imm == M_SQRT ? Op::FSqrt : bi.imm == M_ABS ? Op::FAbs
                                                                              : Op::FRound,
                         IT_F64, est.back().val);
            if (bi.imm == M_FLOOR)
              r->imm = FR_FLOOR;
            else if (bi.imm == M_CEIL)
              r->imm = FR_CEIL;
            est.back() = {r, 0};
          } else {
            Inst* y = est.back().val;
            est.pop_back();
            Inst* r = bin(f, b, bi.imm == M_MIN ? Op::FMin : Op::FMax, IT_F64, est.back().val, y);
            r->imm = FMM_IEEE;
            est.back() = {r, 0};
          }
        }
      }
    };

    if (!outerFieldSlots.empty() && (outerWritten || innerWritten)) {
      Block *fastJ = f->newBlock(nullptr), *aliasJ = f->newBlock(nullptr);
      condBr(f, jBody, bin(f, jBody, Op::Ne, IT_W, bjPtr, biPtr), fastJ, aliasJ, 999);
      emitInner(fastJ, true);
      irEmitBr(f, fastJ, jStep, IRFunc::zeroLoc);
      // Exact fallback when arr[i] === arr[j] (duplicate object pointer in array)
      for (u32 sl : outerWrittenSlots) {
        Inst* fa = bin(f, aliasJ, Op::Add, IT_W, biPtr, kW(f, aliasJ, (i64)(offsetof(JSObject, inlineSlots) + sl * 8)));
        st(f, aliasJ, fa, ld(f, aliasJ, promSlots[sl], IT_F64, 8, false, TC_LOCAL_F), 8, TC_OBJ_SLOT);
      }
      emitInner(aliasJ, false);
      for (u32 sl : outerFieldSlots) {
        Inst* fa = bin(f, aliasJ, Op::Add, IT_W, biPtr, kW(f, aliasJ, (i64)(offsetof(JSObject, inlineSlots) + sl * 8)));
        st(f, aliasJ, promSlots[sl], ld(f, aliasJ, fa, IT_F64, 8, false, TC_OBJ_SLOT), 8, TC_LOCAL_F);
      }
      irEmitBr(f, aliasJ, jStep, IRFunc::zeroLoc);
    } else {
      emitInner(jBody, true);
      irEmitBr(f, jBody, jStep, IRFunc::zeroLoc);
    }

    st(f, jStep, jSlot, bin(f, jStep, Op::Add, IT_W, jv, kW(f, jStep, 1)), 8, TC_LOCAL_W);
    irEmitBr(f, jStep, jHdr, IRFunc::zeroLoc);

    for (u32 sl : outerWrittenSlots) {
      Inst* fa = bin(f, oStep, Op::Add, IT_W, biPtr, kW(f, oStep, (i64)(offsetof(JSObject, inlineSlots) + sl * 8)));
      st(f, oStep, fa, ld(f, oStep, promSlots[sl], IT_F64, 8, false, TC_LOCAL_F), 8, TC_OBJ_SLOT);
    }
    st(f, oStep, iSlot, bin(f, oStep, Op::Add, IT_W, iv, kW(f, oStep, 1)), 8, TC_LOCAL_W);
    irEmitBr(f, oStep, oHdr, IRFunc::zeroLoc);

    for (u32 loc : redLocs) {
      Inst* v = ld(f, oExit, redSlots[loc], IT_F64, 8, false, TC_LOCAL_F);
      if (intLoc[loc] == IL_EXACT)
        st(f, oExit, localPtrs[loc], fToI(f, oExit, v), 8, TC_LOCAL_W);
      else if (numLoc[loc])
        st(f, oExit, localPtrs[loc], v, 8, TC_LOCAL_F);
      else
        st(f, oExit, localPtrs[loc], un(f, oExit, Op::Bitcast, IT_W, v), 8, TC_LOCAL_W);
    }
    Inst* finIv = ld(f, oExit, iSlot, IT_W, 8, false, TC_LOCAL_W);
    if (intLoc[lp.ivLocal] == IL_EXACT)
      st(f, oExit, localPtrs[lp.ivLocal], finIv, 8, TC_LOCAL_W);
    else if (numLoc[lp.ivLocal])
      st(f, oExit, localPtrs[lp.ivLocal], iToF(f, oExit, finIv), 8, TC_LOCAL_F);
    else
      st(f, oExit, localPtrs[lp.ivLocal], un(f, oExit, Op::Bitcast, IT_W, iToF(f, oExit, finIv)), 8, TC_LOCAL_W);
    irEmitBr(f, oExit, endBlk, IRFunc::zeroLoc);
    return true;
  }

  static int stackDelta(const JSProto* jf, const BcInst& in) {
    switch (in.op) {
    case BcOp::PushNum:
    case BcOp::PushVal:
    case BcOp::PushThis:
    case BcOp::Dup:
    case BcOp::LoadLocal:
    case BcOp::LoadCell:
    case BcOp::LoadUpval:
    case BcOp::LoadGlobal:
    case BcOp::GetThrown:
    case BcOp::Closure:
    case BcOp::GetSuperProp:
    case BcOp::NewRegex: return 1;
    case BcOp::Dup2: return 2;
    case BcOp::Pop:
    case BcOp::BinOp:
    case BcOp::SetClassProto:
    case BcOp::SetProp:
    case BcOp::GetElem:
    case BcOp::DelElem:
    case BcOp::ArrPush:
    case BcOp::CopyProps:
    case BcOp::DefAccessor: return -1;
    case BcOp::SetElem: return -2;
    case BcOp::NewObj: return 1 - (int)jf->objLits[in.imm].size();
    case BcOp::NewArr:
    case BcOp::Concat: return 1 - (int)in.imm;
    case BcOp::CallVal:
    case BcOp::Construct: return -(int)in.aux;
    case BcOp::CallMethod: return -1 - (int)in.aux;
    case BcOp::CallSuper: return 1 - (int)in.imm;
    case BcOp::CallSpread: return in.imm == 3 ? -1 : -2;
    case BcOp::Math: return in.imm <= M_CLZ32 ? 0 : -1;
    default: return 0;
    }
  }

  enum VKind : u8 { VK_ANY = 0,
                    VK_BOOL = 1,
                    VK_NUM = 2,
                    VK_INT = 3,
                    VK_INT_UNDEF = 4 };
  enum IntLocMode : u8 { IL_NONE = 0,
                         IL_EXACT = 1,
                         IL_TA_INT = 2 };

  // Forward dataflow pass: find non-parameter uncaptured locals that hold a number at every LoadLocal.
  static std::vector<bool> inferNumLocals(const JSProto* jf, bool hasBigInt = false) {
    u32 n = (u32)jf->code.size(), nl = jf->nlocals;
    std::vector<bool> res(nl, false);
    if (nl == 0 || n == 0)
      return res;
    std::vector<bool> bad(nl, false);
    for (u32 i = 0; i < jf->nparams && i < nl; i++)
      bad[i] = true;
    for (const BcInst& in : jf->code)
      if (in.op == BcOp::AllocUpval || in.op == BcOp::LoadCell || in.op == BcOp::StoreCell)
        bad[in.imm] = true;
      else if (in.op == BcOp::CollectRest)
        bad[in.aux] = true;

    // Lattice: 0=unreached, 2=num, 1=uninit_or_num, 3=any
    std::vector<std::vector<u8>> st(n, std::vector<u8>(nl, 0));
    std::vector<u8> reached(n, 0);
    reached[0] = 1;
    for (u32 i = 0; i < nl; i++)
      st[0][i] = bad[i] ? 3 : 1;
    auto merge = [&](u32 dst, const std::vector<u8>& cur) -> bool {
      if (dst >= n)
        return false;
      if (!reached[dst]) {
        reached[dst] = 1;
        st[dst] = cur;
        return true;
      }
      bool chg = false;
      for (u32 i = 0; i < nl; i++) {
        u8 a = st[dst][i], b = cur[i];
        if (a == b || b == 0)
          continue;
        u8 m = (a == 0) ? b : (a == 3 || b == 3) ? 3
                          : (a == 2 && b == 2)   ? 2
                                                 : 1;
        if (m != a) {
          st[dst][i] = m;
          chg = true;
        }
      }
      return chg;
    };

    std::vector<bool> leader(n, false);
    leader[0] = true;
    for (u32 pc = 0; pc < n; pc++) {
      BcOp op = jf->code[pc].op;
      if (op == BcOp::Jmp || op == BcOp::JmpFalse || op == BcOp::JmpTrue || op == BcOp::JmpNotNullish) {
        if (jf->code[pc].imm < n)
          leader[jf->code[pc].imm] = true;
        if (pc + 1 < n)
          leader[pc + 1] = true;
      } else if ((op == BcOp::Ret || op == BcOp::Throw) && pc + 1 < n)
        leader[pc + 1] = true;
    }

    for (int it = 0, chg = 1; chg && it < 32; it++) {
      chg = 0;
      for (u32 start = 0; start < n; start++) {
        if (!leader[start] || !reached[start])
          continue;
        auto cur = st[start];
        std::vector<u8> stk;
        auto popK = [&]() -> u8 {
          if (stk.empty())
            return VK_ANY;
          u8 v = stk.back();
          stk.pop_back();
          return v;
        };
        auto topK = [&]() -> u8 { return stk.empty() ? (u8)VK_ANY : stk.back(); };
        u32 pc = start;
        bool term = false;
        for (; pc < n && (pc == start || !leader[pc]) && !term; pc++) {
          const BcInst& in = jf->code[pc];
          switch (in.op) {
          case BcOp::PushNum: stk.push_back(VK_NUM); break;
          case BcOp::PushVal:
          case BcOp::PushThis:
          case BcOp::LoadCell:
          case BcOp::LoadUpval:
          case BcOp::LoadGlobal:
          case BcOp::GetThrown:
          case BcOp::Closure:
          case BcOp::GetSuperProp: stk.push_back(VK_ANY); break;
          case BcOp::Pop: popK(); break;
          case BcOp::Dup: stk.push_back(topK()); break;
          case BcOp::Dup2: {
            u8 b = stk.size() >= 1 ? stk[stk.size() - 1] : (u8)VK_ANY;
            u8 a = stk.size() >= 2 ? stk[stk.size() - 2] : (u8)VK_ANY;
            stk.push_back(a);
            stk.push_back(b);
            break;
          }
          case BcOp::Swap:
            if (stk.size() >= 2)
              std::swap(stk[stk.size() - 1], stk[stk.size() - 2]);
            break;
          case BcOp::LoadLocal: stk.push_back(cur[in.imm] == 2 ? VK_NUM : VK_ANY); break;
          case BcOp::StoreLocal:
            if (!bad[in.imm])
              cur[in.imm] = (topK() == VK_NUM) ? 2 : 3;
            break;
          case BcOp::BinOp: {
            u8 kb = popK(), ka = popK();
            bool alwaysNum = hasBigInt ? (in.imm <= B_USHR && ka == VK_NUM && kb == VK_NUM)
                                       : ((in.imm >= B_SUB && in.imm <= B_USHR) || (in.imm == B_ADD && ka == VK_NUM && kb == VK_NUM));
            stk.push_back(alwaysNum ? VK_NUM : VK_ANY);
            break;
          }
          case BcOp::UnOp: {
            u8 ka = popK();
            bool alwaysNum = (in.imm == U_POS) || ((in.imm == U_NEG || in.imm == U_BNOT) && (!hasBigInt || ka == VK_NUM));
            stk.push_back(alwaysNum ? VK_NUM : VK_ANY);
            break;
          }
          case BcOp::Math:
            if (in.imm > M_CLZ32)
              popK();
            popK();
            stk.push_back(VK_NUM);
            break;
          case BcOp::IterLen:
            popK();
            stk.push_back(VK_NUM);
            break;
          case BcOp::Jmp:
            chg |= merge(in.imm, cur);
            term = true;
            break;
          case BcOp::JmpFalse:
          case BcOp::JmpTrue:
          case BcOp::JmpNotNullish:
            popK();
            chg |= merge(in.imm, cur);
            chg |= merge(pc + 1, cur);
            term = true;
            break;
          case BcOp::Ret:
          case BcOp::Throw:
            term = true;
            break;
          default: {
            int del = stackDelta(jf, in);
            while (del < 0 && !stk.empty()) {
              stk.pop_back();
              del++;
            }
            if (del > 0)
              for (int k = 0; k < del; k++)
                stk.push_back(VK_ANY);
            else if (in.op == BcOp::GetProp || in.op == BcOp::GetElem || in.op == BcOp::NewTyped ||
                     in.op == BcOp::DelProp || in.op == BcOp::GetKeys || in.op == BcOp::ToStr) {
              if (!stk.empty())
                stk.back() = VK_ANY;
            } else if (in.op == BcOp::NewObj || in.op == BcOp::NewArr || in.op == BcOp::Concat ||
                       in.op == BcOp::CallVal || in.op == BcOp::CallMethod || in.op == BcOp::Construct ||
                       in.op == BcOp::CallSuper || in.op == BcOp::CallSpread || in.op == BcOp::ArrPush ||
                       in.op == BcOp::SetProp || in.op == BcOp::SetElem || in.op == BcOp::DelElem) {
              if (!stk.empty())
                stk.back() = VK_ANY;
            }
            break;
          }
          }
        }
        if (!term && pc < n)
          chg |= merge(pc, cur);
      }
    }

    // Final verification pass: simulate each block with converged entry states and verify
    // that EVERY reachable LoadLocal(i) sees cur[i] == 2 (definitely a number)!
    std::vector<bool> ok(nl, true), hasStore(nl, false);
    for (u32 i = 0; i < nl; i++)
      if (bad[i])
        ok[i] = false;
    for (u32 start = 0; start < n; start++) {
      if (!leader[start] || !reached[start])
        continue;
      auto cur = st[start];
      std::vector<u8> stk;
      auto popK = [&]() -> u8 {
        if (stk.empty())
          return (u8)VK_ANY;
        u8 v = stk.back();
        stk.pop_back();
        return v;
      };
      auto topK = [&]() -> u8 { return stk.empty() ? (u8)VK_ANY : stk.back(); };
      for (u32 p = start; p < n && (p == start || !leader[p]); p++) {
        const BcInst& in = jf->code[p];
        if (in.op == BcOp::PushNum)
          stk.push_back(VK_NUM);
        else if (in.op == BcOp::LoadLocal) {
          if (cur[in.imm] != 2)
            ok[in.imm] = false;
          stk.push_back(cur[in.imm] == 2 ? VK_NUM : VK_ANY);
        } else if (in.op == BcOp::StoreLocal) {
          hasStore[in.imm] = true;
          if (!bad[in.imm]) {
            cur[in.imm] = (topK() == VK_NUM) ? 2 : 3;
            if (cur[in.imm] != 2)
              ok[in.imm] = false;
          }
        } else if (in.op == BcOp::Pop)
          popK();
        else if (in.op == BcOp::Dup)
          stk.push_back(topK());
        else if (in.op == BcOp::Dup2) {
          u8 b = stk.size() >= 1 ? stk[stk.size() - 1] : (u8)VK_ANY;
          u8 a = stk.size() >= 2 ? stk[stk.size() - 2] : (u8)VK_ANY;
          stk.push_back(a);
          stk.push_back(b);
        } else if (in.op == BcOp::Swap) {
          if (stk.size() >= 2)
            std::swap(stk[stk.size() - 1], stk[stk.size() - 2]);
        } else if (in.op == BcOp::BinOp) {
          u8 kb = popK(), ka = popK();
          bool alwaysNum = hasBigInt ? (in.imm <= B_USHR && ka == VK_NUM && kb == VK_NUM)
                                     : ((in.imm >= B_SUB && in.imm <= B_USHR) || (in.imm == B_ADD && ka == VK_NUM && kb == VK_NUM));
          stk.push_back(alwaysNum ? VK_NUM : VK_ANY);
        } else if (in.op == BcOp::UnOp) {
          u8 ka = popK();
          bool alwaysNum = (in.imm == U_POS) || ((in.imm == U_NEG || in.imm == U_BNOT) && (!hasBigInt || ka == VK_NUM));
          stk.push_back(alwaysNum ? VK_NUM : VK_ANY);
        } else if (in.op == BcOp::Math) {
          if (in.imm > M_CLZ32)
            popK();
          popK();
          stk.push_back(VK_NUM);
        } else if (in.op == BcOp::IterLen) {
          popK();
          stk.push_back(VK_NUM);
        } else if (in.op == BcOp::Jmp || in.op == BcOp::JmpFalse || in.op == BcOp::JmpTrue ||
                   in.op == BcOp::JmpNotNullish || in.op == BcOp::Ret || in.op == BcOp::Throw) {
          break;
        } else {
          int del = stackDelta(jf, in);
          while (del < 0 && !stk.empty()) {
            stk.pop_back();
            del++;
          }
          if (del > 0)
            for (int k = 0; k < del; k++)
              stk.push_back(VK_ANY);
          else if (!stk.empty() && in.op != BcOp::StoreCell && in.op != BcOp::StoreUpval && in.op != BcOp::StoreGlobal)
            stk.back() = VK_ANY;
        }
      }
    }
    for (u32 i = 0; i < nl; i++)
      res[i] = ok[i] && hasStore[i];
    return res;
  }

  // Find non-parameter uncaptured locals assigned ONLY by NewTyped(k <= TA_U8).
  // Bit 0x80 = initialized in entry block before any LoadLocal (can skip tag & kind checks!).
  // Low bits 0..2 = TA_F64/TA_I32/TA_U8 static hint (0x7f = unknown).
  static std::vector<u8> inferTypedLocals(const JSProto* jf) {
    u32 n = (u32)jf->code.size(), nl = jf->nlocals;
    std::vector<u8> kind(nl, 0x7f);
    if (nl == 0 || n == 0)
      return kind;
    std::vector<bool> bad(nl, false), seen(nl, false), leader(n, false);
    for (u32 i = 0; i < jf->nparams && i < nl; i++)
      bad[i] = true;
    for (u32 pc = 0; pc < n; pc++) {
      const BcInst& in = jf->code[pc];
      if (in.op == BcOp::Jmp || in.op == BcOp::JmpFalse || in.op == BcOp::JmpTrue || in.op == BcOp::JmpNotNullish) {
        if (in.imm < n)
          leader[in.imm] = true;
      }
      if (in.op == BcOp::AllocUpval || in.op == BcOp::LoadCell || in.op == BcOp::StoreCell)
        bad[in.imm] = true;
      else if (in.op == BcOp::CollectRest)
        bad[in.aux] = true;
      else if (in.op == BcOp::StoreLocal) {
        if (pc > 0 && jf->code[pc - 1].op == BcOp::NewTyped && jf->code[pc - 1].imm <= TA_U8) {
          u8 k = (u8)jf->code[pc - 1].imm;
          if (!seen[in.imm]) {
            seen[in.imm] = true;
            kind[in.imm] = k;
          } else if (kind[in.imm] != k)
            bad[in.imm] = true;
        } else
          bad[in.imm] = true;
      }
    }
    std::vector<u32> storeCnt(nl, 0), defPc(nl, UINT32_MAX);
    for (u32 pc = 0; pc < n; pc++)
      if (jf->code[pc].op == BcOp::StoreLocal) {
        storeCnt[jf->code[pc].imm]++;
        defPc[jf->code[pc].imm] = pc;
      }
    std::vector<bool> inEntry(nl, false), loadedBefore(nl, false);
    for (u32 pc = 0; pc < n; pc++) {
      if (pc > 0 && leader[pc])
        break;
      const BcInst& in = jf->code[pc];
      if (in.op == BcOp::LoadLocal && !inEntry[in.imm])
        loadedBefore[in.imm] = true;
      if (in.op == BcOp::StoreLocal && !bad[in.imm] && seen[in.imm] && !loadedBefore[in.imm])
        inEntry[in.imm] = true;
      if (in.op == BcOp::Jmp || in.op == BcOp::JmpFalse || in.op == BcOp::JmpTrue ||
          in.op == BcOp::JmpNotNullish || in.op == BcOp::Ret || in.op == BcOp::Throw)
        break;
    }
    // Also prove single-def NewTyped locals whose definition strictly dominates all uses (e.g. after an init loop)
    for (u32 i = 0; i < nl; i++) {
      if (bad[i] || !seen[i] || inEntry[i] || storeCnt[i] != 1)
        continue;
      u32 dp = defPc[i];
      bool dom = true;
      for (u32 pc = 0; pc < n && dom; pc++) {
        const BcInst& in = jf->code[pc];
        if (in.op == BcOp::LoadLocal && in.imm == i && pc < dp)
          dom = false;
        if (in.op == BcOp::Jmp || in.op == BcOp::JmpFalse || in.op == BcOp::JmpTrue || in.op == BcOp::JmpNotNullish) {
          if (pc < dp && in.imm > dp)
            dom = false;
          if (pc > dp && in.imm <= dp)
            dom = false;
        }
      }
      if (dom)
        inEntry[i] = true;
    }
    for (u32 i = 0; i < nl; i++)
      if (bad[i] || !seen[i])
        kind[i] = 0x7f;
      else if (inEntry[i])
        kind[i] |= 0x80;
    return kind;
  }

  // Forward dataflow pass: identify uncaptured non-parameter locals that hold exact signed integers
  // (IL_EXACT = 1, raw i64 in [-2^48, 2^48], never -0.0 or JS_UNDEF) or Int32Array/Uint8Array loads
  // (IL_TA_INT = 2, raw i32 sign-extended to i64 OR JS_UNDEF on OOB).
  static std::vector<u8> inferIntLocals(const JSProto* jf, const std::vector<u8>& taLoc, bool hasBigInt = false) {
    u32 n = (u32)jf->code.size(), nl = jf->nlocals;
    std::vector<u8> res(nl, IL_NONE);
    if (nl == 0 || n == 0 || hasBigInt)
      return res;
    std::vector<bool> bad(nl, false);
    for (u32 i = 0; i < jf->nparams && i < nl; i++)
      bad[i] = true;
    for (const BcInst& in : jf->code)
      if (in.op == BcOp::AllocUpval || in.op == BcOp::LoadCell || in.op == BcOp::StoreCell)
        bad[in.imm] = true;
      else if (in.op == BcOp::CollectRest)
        bad[in.aux] = true;

    // Abstract value on stack:
    //   0 = non-int, 1 = I32 (exact int32), 2 = CTR (exact int in [-2^48,2^48] via small step/sum),
    //   3 = TA_INT (exact i32 or JS_UNDEF from proven TA_I32/TA_U8 GetElem)
    // Also track small int const and source local for counter step detection (`x = x + c`).
    struct SVal {
      u8 k = 0;
      bool isSmallC = false;
      bool isNum = false;
      int loc = -1;
      u8 taK = 0x7f;
    };
    // Per-local lattice: 0=unreached, 1=uninit, 2=I32, 3=CTR, 4=TA_INT, 5=bad
    std::vector<std::vector<u8>> st(n, std::vector<u8>(nl, 0));
    std::vector<u8> reached(n, 0);
    reached[0] = 1;
    for (u32 i = 0; i < nl; i++)
      st[0][i] = bad[i] ? 5 : 1;
    auto joinLoc = [](u8 a, u8 b) -> u8 {
      if (a == 0)
        return b;
      if (b == 0 || a == b)
        return a;
      if (a == 5 || b == 5)
        return 5;
      if (a == 1 || b == 1)
        return 1;  // uninit on one path -> caught by final LoadLocal check
      if (a == 4 || b == 4)
        return (a == 2 || b == 2) ? 4 : 5;
      return 3;  // join(I32, CTR) = CTR
    };
    auto merge = [&](u32 dst, const std::vector<u8>& cur) -> bool {
      if (dst >= n)
        return false;
      if (!reached[dst]) {
        reached[dst] = 1;
        st[dst] = cur;
        return true;
      }
      bool chg = false;
      for (u32 i = 0; i < nl; i++) {
        u8 m = joinLoc(st[dst][i], cur[i]);
        if (m != st[dst][i]) {
          st[dst][i] = m;
          chg = true;
        }
      }
      return chg;
    };

    std::vector<bool> leader(n, false);
    leader[0] = true;
    for (u32 pc = 0; pc < n; pc++) {
      BcOp op = jf->code[pc].op;
      if (op == BcOp::Jmp || op == BcOp::JmpFalse || op == BcOp::JmpTrue || op == BcOp::JmpNotNullish) {
        if (jf->code[pc].imm < n)
          leader[jf->code[pc].imm] = true;
        if (pc + 1 < n)
          leader[pc + 1] = true;
      } else if ((op == BcOp::Ret || op == BcOp::Throw) && pc + 1 < n)
        leader[pc + 1] = true;
    }

    auto simBlock = [&](u32 start, std::vector<u8>& cur, bool verify, std::vector<bool>& ok, std::vector<bool>& hasStore, std::vector<u8>& maxSt) -> u32 {
      std::vector<SVal> stk;
      auto popV = [&]() -> SVal {
        if (stk.empty())
          return {};
        SVal v = stk.back();
        stk.pop_back();
        return v;
      };
      auto topV = [&]() -> SVal { return stk.empty() ? SVal{} : stk.back(); };
      u32 pc = start;
      for (; pc < n && (pc == start || !leader[pc]); pc++) {
        const BcInst& in = jf->code[pc];
        switch (in.op) {
        case BcOp::PushNum: {
          double d = jf->nums[in.imm];
          bool isI32 = (d >= -1073741824.0 && d <= 1073741824.0 && d == (double)(i32)d && !std::signbit(d));
          bool isSm = isI32 && d >= -16.0 && d <= 16.0;
          stk.push_back({isI32 ? (u8)1 : (u8)0, isSm, true, -1, 0x7f});
          break;
        }
        case BcOp::PushVal:
        case BcOp::PushThis:
        case BcOp::LoadCell:
        case BcOp::LoadUpval:
        case BcOp::LoadGlobal:
        case BcOp::GetThrown:
        case BcOp::Closure:
        case BcOp::GetSuperProp:
          stk.push_back({});
          break;
        case BcOp::Pop: popV(); break;
        case BcOp::Dup: stk.push_back(topV()); break;
        case BcOp::Dup2: {
          SVal b = stk.size() >= 1 ? stk[stk.size() - 1] : SVal{};
          SVal a = stk.size() >= 2 ? stk[stk.size() - 2] : SVal{};
          stk.push_back(a);
          stk.push_back(b);
          break;
        }
        case BcOp::Swap:
          if (stk.size() >= 2)
            std::swap(stk[stk.size() - 1], stk[stk.size() - 2]);
          break;
        case BcOp::LoadLocal: {
          u8 lk = cur[in.imm];
          if (verify && (lk < 2 || lk > 4))
            ok[in.imm] = false;
          u8 sk = lk == 2 ? 1 : lk == 3 ? 2
                            : lk == 4   ? 3
                                        : 0;
          stk.push_back({sk, false, sk == 1 || sk == 2, (int)in.imm, taLoc[in.imm]});
          break;
        }
        case BcOp::StoreLocal: {
          SVal v = topV();
          if (verify)
            hasStore[in.imm] = true;
          if (!bad[in.imm]) {
            u8 nk = v.k == 1 ? 2 : v.k == 2 ? 3
                               : v.k == 3   ? 4
                                            : 5;
            cur[in.imm] = nk;
            if (verify) {
              if (nk == 5)
                ok[in.imm] = false;
              else if (nk > maxSt[in.imm])
                maxSt[in.imm] = nk;
            }
          }
          break;
        }
        case BcOp::BinOp: {
          SVal b = popV(), a = popV();
          u32 sub = in.imm;
          if (sub == B_OR || sub == B_XOR || sub == B_AND || sub == B_SHL || sub == B_SHR)
            stk.push_back({1, false, true, -1, 0x7f});
          else if (sub == B_USHR)
            stk.push_back({2, false, true, -1, 0x7f});
          else if ((sub == B_ADD || sub == B_SUB) && a.k == 1 && b.k == 1)
            stk.push_back({2, false, true, -1, 0x7f});
          else if ((sub == B_ADD || sub == B_SUB) && a.k == 2 && b.isSmallC)
            stk.push_back({2, false, true, -1, 0x7f});
          else if (sub == B_ADD && b.k == 2 && a.isSmallC)
            stk.push_back({2, false, true, -1, 0x7f});
          else
            stk.push_back({0, false, sub >= B_SUB && sub <= B_USHR, -1, 0x7f});
          break;
        }
        case BcOp::UnOp: {
          SVal a = popV();
          if (in.imm == U_BNOT)
            stk.push_back({1, false, true, -1, 0x7f});
          else if (in.imm == U_POS)
            stk.push_back({a.k == 1 || a.k == 2 ? a.k : (u8)0, false, true, -1, 0x7f});
          else
            stk.push_back({0, false, in.imm == U_NEG, -1, 0x7f});
          break;
        }
        case BcOp::Math:
          if (in.imm > M_CLZ32)
            popV();
          popV();
          stk.push_back({(in.imm == M_IMUL || in.imm == M_CLZ32) ? (u8)1 : (u8)0, false, true, -1, 0x7f});
          break;
        case BcOp::IterLen:
          popV();
          stk.push_back({1, false, true, -1, 0x7f});
          break;
        case BcOp::GetElem: {
          SVal idx = popV(), arr = popV();
          bool pTa = (arr.taK & 0x80) != 0 && ((arr.taK & 0x7f) == TA_I32 || (arr.taK & 0x7f) == TA_U8);
          bool idxNum = idx.isNum || idx.k >= 1;
          stk.push_back({(pTa && idxNum) ? (u8)3 : (u8)0, false, false, -1, 0x7f});
          break;
        }
        case BcOp::Jmp:
        case BcOp::JmpFalse:
        case BcOp::JmpTrue:
        case BcOp::JmpNotNullish:
        case BcOp::Ret:
        case BcOp::Throw:
          return pc;
        default: {
          int del = stackDelta(jf, in);
          while (del < 0 && !stk.empty()) {
            stk.pop_back();
            del++;
          }
          if (del > 0)
            for (int k = 0; k < del; k++)
              stk.push_back({});
          else if (!stk.empty() && in.op != BcOp::StoreCell && in.op != BcOp::StoreUpval && in.op != BcOp::StoreGlobal)
            stk.back() = {};
          break;
        }
        }
      }
      return pc;
    };

    std::vector<bool> dummyOk, dummyHs;
    std::vector<u8> dummyMax;
    for (int it = 0, chg = 1; chg && it < 32; it++) {
      chg = 0;
      for (u32 start = 0; start < n; start++) {
        if (!leader[start] || !reached[start])
          continue;
        auto cur = st[start];
        u32 endPc = simBlock(start, cur, false, dummyOk, dummyHs, dummyMax);
        if (endPc < n) {
          const BcInst& in = jf->code[endPc];
          if (in.op == BcOp::Jmp)
            chg |= merge(in.imm, cur);
          else if (in.op == BcOp::JmpFalse || in.op == BcOp::JmpTrue || in.op == BcOp::JmpNotNullish) {
            chg |= merge(in.imm, cur);
            chg |= merge(endPc + 1, cur);
          } else if (in.op != BcOp::Ret && in.op != BcOp::Throw)
            chg |= merge(endPc, cur);
        }
      }
    }

    std::vector<bool> ok(nl, true), hasStore(nl, false);
    std::vector<u8> maxSt(nl, 0);
    for (u32 i = 0; i < nl; i++)
      if (bad[i])
        ok[i] = false;
    for (u32 start = 0; start < n; start++) {
      if (!leader[start] || !reached[start])
        continue;
      auto cur = st[start];
      simBlock(start, cur, true, ok, hasStore, maxSt);
    }
    for (u32 i = 0; i < nl; i++)
      if (ok[i] && hasStore[i])
        res[i] = (maxSt[i] == 4) ? IL_TA_INT : IL_EXACT;
    return res;
  }

  struct InlineSelfCtx {
    Block* entryB = nullptr;
    Block* slotB = nullptr;
    Inst* rtA = nullptr;
    Inst* clA = nullptr;
    Inst* thisA = nullptr;
    Inst* argBuf = nullptr;
    Inst* gcFrameSlot = nullptr;
    Inst* rootBufSlot = nullptr;
    Inst* clValRoot = nullptr;
    const std::vector<Inst*>* inArgs = nullptr;
    const std::vector<Inst*>* extraRootSlots = nullptr;
    Block* retMergeB = nullptr;
    Inst* retSlot = nullptr;
  };

  // Lower a JSProto into an IRFunc (fixedArity, general wrapper, unified OSR+normal, or pure OSR entry).
  void lowerFunc(JSProto* jf, IRFunc* f, bool fixedArity, bool needsFastGc, u32 osrPc = UINT32_MAX, bool unifiedOsr = false,
                 const InlineSelfCtx* inl = nullptr) {
    const auto& code = jf->code;
    u32 n = (u32)code.size();
    u32 entryPc = (osrPc == UINT32_MAX || unifiedOsr) ? 0u : osrPc;
    std::vector<bool> numLoc = inferNumLocals(jf, rt.hasAnyBigInt);
    std::vector<u8> taLoc = inferTypedLocals(jf);
    std::vector<u8> intLoc = inferIntLocals(jf, taLoc, rt.hasAnyBigInt);
    for (u32 i = 0; i < jf->nlocals; i++)
      if (intLoc[i] != IL_NONE)
        numLoc[i] = false;

    std::vector<bool> leader(n, false);
    leader[entryPc] = true;
    if (unifiedOsr && osrPc < n)
      leader[osrPc] = true;
    for (u32 pc = 0; pc < n; pc++) {
      BcOp op = code[pc].op;
      if (op == BcOp::Jmp || op == BcOp::JmpFalse || op == BcOp::JmpTrue || op == BcOp::JmpNotNullish) {
        if (code[pc].imm < n)
          leader[code[pc].imm] = true;
        if (pc + 1 < n)
          leader[pc + 1] = true;
      } else if ((op == BcOp::Ret || op == BcOp::Throw) && pc + 1 < n)
        leader[pc + 1] = true;
    }
    std::unordered_map<u32, const ForLoopHint*> loopAt;
    for (const auto& lp : jf->loops) {
      if (lp.headerPc < n && lp.endPc < n) {
        loopAt[lp.headerPc] = &lp;
        leader[lp.headerPc] = leader[lp.endPc] = true;
      }
    }

    std::vector<int> depth(n, -1);
    std::vector<u32> wl = {entryPc};
    depth[entryPc] = 0;
    int maxD = 0;
    auto pushSt = [&](u32 t, int d) {
      if (t < n && d >= 0 && depth[t] < 0) {
        depth[t] = d;
        maxD = std::max(maxD, d);
        wl.push_back(t);
      }
    };
    while (!wl.empty()) {
      u32 pc = wl.back();
      wl.pop_back();
      int d = depth[pc];
      const BcInst& in = code[pc];
      if (in.op == BcOp::Jmp)
        pushSt(in.imm, d);
      else if (in.op == BcOp::JmpFalse || in.op == BcOp::JmpTrue || in.op == BcOp::JmpNotNullish) {
        pushSt(in.imm, d - 1);
        pushSt(pc + 1, d - 1);
      } else if (in.op != BcOp::Ret && in.op != BcOp::Throw) {
        pushSt(pc + 1, d + stackDelta(jf, in));
      }
    }

    Block* b0 = inl ? inl->entryB : f->newBlock(nullptr);
    Block* slotB = inl ? inl->slotB : b0;
    Inst *rtA = nullptr, *clA = nullptr, *thisA = nullptr;
    Inst *argsA = nullptr, *argcA = nullptr, *osrLocA = nullptr;
    std::vector<Inst*> fixedArgs;
    if (inl) {
      rtA = inl->rtA;
      clA = inl->clA;
      thisA = inl->thisA;
      fixedArgs = *inl->inArgs;
    } else {
      rtA = f->emitEnd(b0, Op::Arg, IT_W);
      rtA->imm = 0;
      clA = f->emitEnd(b0, Op::Arg, IT_W);
      clA->imm = 1;
      thisA = f->emitEnd(b0, Op::Arg, IT_W);
      thisA->imm = 2;
      if (osrPc != UINT32_MAX && !unifiedOsr) {
        osrLocA = f->emitEnd(b0, Op::Arg, IT_W);
        osrLocA->imm = 3;
      } else if (!fixedArity) {
        argsA = f->emitEnd(b0, Op::Arg, IT_W);
        argsA->imm = 3;
        argcA = f->emitEnd(b0, Op::Arg, IT_W);
        argcA->imm = 4;
        if (unifiedOsr) {
          osrLocA = f->emitEnd(b0, Op::Arg, IT_W);
          osrLocA->imm = 5;
        }
      } else {
        for (u32 i = 0; i < jf->nparams; i++) {
          Inst* a = f->emitEnd(b0, Op::Arg, IT_W);
          a->imm = 3 + i;
          fixedArgs.push_back(a);
        }
        if (unifiedOsr) {
          osrLocA = f->emitEnd(b0, Op::Arg, IT_W);
          osrLocA->imm = 3 + jf->nparams;
        }
      }
    }

    auto mkSlot = [&](u32 bytes) {
      u32 s = f->slots.n;
      f->slots.push(Slot{bytes, 8});
      bool hasTerm = slotB->insts.n > 0 && (slotB->insts.back()->op == Op::Br || slotB->insts.back()->op == Op::CondBr);
      Inst* p = hasTerm ? f->emitAt(slotB, slotB->insts.n - 1, Op::Slot, IT_W) : f->emitEnd(slotB, Op::Slot, IT_W);
      p->imm = s;
      return p;
    };
    bool canPeelSelf = !inl && fixedArity && osrPc == UINT32_MAX && !unifiedOsr && !jf->hasLoops &&
                       !jf->hasRest && jf->code.size() <= 36 && jf->nlocals <= 8 && maxD <= 8 &&
                       jf->singleClosure != nullptr && jf->upvalDescs.empty();
    if (canPeelSelf) {
      bool hasSelf = false;
      for (const CallIC& cic : jf->callICs)
        if (!cic.mega && cic.count == 1 && isTag(cic.targets[0], TAG_FUNC) &&
            asPtr<JSClosure>(cic.targets[0])->proto == jf)
          hasSelf = true;
      canPeelSelf = hasSelf;
    }
    std::vector<Inst*> localPtrs(jf->nlocals), stackPtrs((size_t)maxD + 1);
    std::vector<Inst*> taDataSlots(jf->nlocals, nullptr), taLenSlots(jf->nlocals, nullptr);
    for (u32 i = 0; i < jf->nlocals; i++) {
      localPtrs[i] = mkSlot(8);
      if ((taLoc[i] & 0x80) && (taLoc[i] & 0x7f) <= TA_U8) {
        taDataSlots[i] = mkSlot(8);
        taLenSlots[i] = mkSlot(8);
      }
    }
    for (int i = 0; i <= maxD; i++)
      stackPtrs[(size_t)i] = mkSlot(8);

    Inst *argBuf = nullptr, *gcFrameSlot = nullptr, *rootBufSlot = nullptr, *clValRoot = nullptr;
    Inst* savedGcPrev = nullptr;
    if (inl) {
      argBuf = inl->argBuf;
      gcFrameSlot = inl->gcFrameSlot;
      rootBufSlot = inl->rootBufSlot;
      clValRoot = inl->clValRoot;
    } else {
      u32 argN = 8;
      for (const auto& ol : jf->objLits)
        argN = std::max(argN, (u32)ol.size());
      for (const auto& bi : code)
        if (bi.op == BcOp::NewArr || bi.op == BcOp::Concat || bi.op == BcOp::CallSuper)
          argN = std::max(argN, bi.imm);
        else if (bi.op == BcOp::CallVal || bi.op == BcOp::CallMethod || bi.op == BcOp::Construct)
          argN = std::max(argN, bi.aux);
      argBuf = mkSlot(argN * 8);
      // Reserve GcFrame & root buffer slots (only linked in prologue when needsFastGc is true;
      // for non-allocating fast paths, linked ONLY inside cold slow-path blocks!)
      u32 maxRoots = (2 + jf->nlocals + (u32)maxD + 2) * (canPeelSelf ? 3u : 1u);
      gcFrameSlot = mkSlot((u32)sizeof(GcFrame));
      rootBufSlot = mkSlot(maxRoots * 8);
      clValRoot = bin(f, b0, Op::Or, IT_W, clA, kW(f, b0, (i64)TAG_FUNC));
      if (needsFastGc) {
        Inst* gcTopAddr = kW(f, b0, (i64)(uintptr_t)&rt.gcTop);
        savedGcPrev = ld(f, b0, gcTopAddr, IT_W, 8, false, TC_GC_STATE);
        st(f, b0, bin(f, b0, Op::Add, IT_W, gcFrameSlot, kW(f, b0, (i64)offsetof(GcFrame, prev))), savedGcPrev, 8, TC_GC_STATE);
        st(f, b0, bin(f, b0, Op::Add, IT_W, gcFrameSlot, kW(f, b0, (i64)offsetof(GcFrame, roots))), rootBufSlot, 8, TC_GC_STATE);
        st(f, b0, bin(f, b0, Op::Add, IT_W, gcFrameSlot, kW(f, b0, (i64)offsetof(GcFrame, nroots))), kW(f, b0, 0), 8, TC_GC_STATE);
        st(f, b0, gcTopAddr, gcFrameSlot, 8, TC_GC_STATE);
      }
    }

    std::vector<Block*> bbAt(n, nullptr);
    std::unordered_map<u32, Block*> loopPre;
    for (u32 pc = 0; pc < n; pc++)
      if (leader[pc] && depth[pc] >= 0)
        bbAt[pc] = f->newBlock(nullptr);
    for (auto& [pc, lp] : loopAt)
      if (bbAt[pc] && bbAt[lp->endPc])
        loopPre[pc] = f->newBlock(nullptr);
    auto tgtFor = [&](u32 fromPc, u32 tgtPc) {
      auto it = loopPre.find(tgtPc);
      return (it != loopPre.end() && (fromPc < loopAt[tgtPc]->headerPc || fromPc >= loopAt[tgtPc]->endPc)) ? it->second : bbAt[tgtPc];
    };

    auto initFromOsr = [&](Block*& blk) {
      for (u32 i = 0; i < jf->nlocals; i++) {
        Inst* src = bin(f, blk, Op::Add, IT_W, osrLocA, kW(f, blk, (i64)i * 8));
        if (intLoc[i] != IL_NONE) {
          Inst* raw = ld(f, blk, src, IT_W, 8, false, TC_ANY);
          Inst* iv = fToI(f, blk, un(f, blk, Op::Bitcast, IT_F64, raw));
          Inst* fallback = kW(f, blk, intLoc[i] == IL_TA_INT ? (i64)JS_UNDEF : 0);
          st(f, blk, localPtrs[i], f->emitEnd(blk, Op::Select, IT_W, IRFunc::zeroLoc, isNumIR(f, blk, raw), iv, fallback), 8, TC_LOCAL_W);
        } else if (numLoc[i]) {
          st(f, blk, localPtrs[i], ld(f, blk, src, IT_F64, 8, false, TC_ANY), 8, TC_LOCAL_F);
        } else {
          Inst* v = ld(f, blk, src, IT_W, 8, false, TC_ANY);
          st(f, blk, localPtrs[i], v, 8, TC_LOCAL_W);
          if (taDataSlots[i]) {
            Block *isTa = f->newBlock(nullptr), *nxt = f->newBlock(nullptr);
            condBr(f, blk, tagEq(f, blk, v, TAG_TYPED), isTa, nxt, 900);
            Inst* tp = ptrOf(f, isTa, v);
            st(f, isTa, taLenSlots[i], ld(f, isTa, bin(f, isTa, Op::Add, IT_W, tp, kW(f, isTa, (i64)offsetof(JSTypedArray, len))), IT_W, 4, false, TC_RO), 8, TC_LOCAL_W);
            st(f, isTa, taDataSlots[i], ld(f, isTa, bin(f, isTa, Op::Add, IT_W, tp, kW(f, isTa, (i64)offsetof(JSTypedArray, data))), IT_W, 8, false, TC_RO), 8, TC_LOCAL_W);
            irEmitBr(f, isTa, nxt, IRFunc::zeroLoc);
            blk = nxt;
          }
        }
      }
    };
    Block* initB = b0;
    if (osrPc != UINT32_MAX && !unifiedOsr) {
      initFromOsr(initB);
      irEmitBr(f, initB, tgtFor(~0u, entryPc), IRFunc::zeroLoc);
    } else {
      Block* osrInitB = nullptr;
      if (unifiedOsr) {
        osrInitB = f->newBlock(nullptr);
        Block* normB = f->newBlock(nullptr);
        condBr(f, b0, bin(f, b0, Op::Ne, IT_W, osrLocA, kW(f, b0, 0)), osrInitB, normB, 2);
        initFromOsr(osrInitB);
        irEmitBr(f, osrInitB, tgtFor(~0u, osrPc), IRFunc::zeroLoc);
        initB = normB;
      }
      if (fixedArity) {
        for (u32 i = 0; i < jf->nparams; i++)
          st(f, initB, localPtrs[i], fixedArgs[i], 8, TC_LOCAL_W);
        Inst* uK = kW(f, initB, (i64)JS_UNDEF);
        Inst* zF = kF(f, initB, 0.0);
        Inst* zI = kW(f, initB, 0);
        for (u32 i = jf->nparams; i < jf->nlocals; i++)
          if (intLoc[i] != IL_NONE)
            st(f, initB, localPtrs[i], intLoc[i] == IL_TA_INT ? uK : zI, 8, TC_LOCAL_W);
          else if (numLoc[i])
            st(f, initB, localPtrs[i], zF, 8, TC_LOCAL_F);
          else
            st(f, initB, localPtrs[i], uK, 8, TC_LOCAL_W);
      } else {
        Inst* uK = kW(f, initB, (i64)JS_UNDEF);
        Inst* zF = kF(f, initB, 0.0);
        Inst* zI = kW(f, initB, 0);
        for (u32 i = 0; i < jf->nlocals; i++)
          if (intLoc[i] != IL_NONE)
            st(f, initB, localPtrs[i], intLoc[i] == IL_TA_INT ? uK : zI, 8, TC_LOCAL_W);
          else if (numLoc[i])
            st(f, initB, localPtrs[i], zF, 8, TC_LOCAL_F);
          else
            st(f, initB, localPtrs[i], uK, 8, TC_LOCAL_W);
        for (u32 i = 0; i < jf->nparams; i++) {
          Block *lb = f->newBlock(nullptr), *nb = f->newBlock(nullptr);
          condBr(f, initB, bin(f, initB, Op::LtU, IT_W, kW(f, initB, i), argcA), lb, nb, 999);
          st(f, lb, localPtrs[i], ld(f, lb, bin(f, lb, Op::Add, IT_W, argsA, kW(f, lb, (i64)i * 8)), IT_W, 8, false, TC_ANY), 8, TC_LOCAL_W);
          irEmitBr(f, lb, nb, IRFunc::zeroLoc);
          initB = nb;
        }
      }
      irEmitBr(f, initB, tgtFor(~0u, entryPc), IRFunc::zeroLoc);
    }
    // Process outer loops before inner loops so nested loops already absorbed by
    // tryEmitNestedObjArrayLoop/tryEmitLockstepSpmdLoop do not emit dead duplicate fast loops!
    std::vector<u32> loopPcs;
    for (auto& [pc, preB] : loopPre)
      loopPcs.push_back(pc);
    std::sort(loopPcs.begin(), loopPcs.end());
    std::vector<std::pair<u32, u32>> coveredRanges;
    auto isCovered = [&](u32 pc) {
      for (auto [a, b] : coveredRanges)
        if (pc > a && pc < b)
          return true;
      return false;
    };
    for (u32 pc : loopPcs) {
      Block* preB = loopPre[pc];
      if (isCovered(pc)) {
        irEmitBr(f, preB, bbAt[pc], IRFunc::zeroLoc);
        continue;
      }
      if (tryEmitUnboxedLoop(jf, f, *loopAt[pc], preB, bbAt[pc], bbAt[loopAt[pc]->endPc], localPtrs, numLoc, intLoc, taLoc, taDataSlots, taLenSlots)) {
        usedNumericOpt = true;
        usedUnboxedLoop = true;
      } else if (tryEmitLockstepSpmdLoop(jf, f, *loopAt[pc], preB, bbAt[pc], bbAt[loopAt[pc]->endPc], localPtrs, numLoc, intLoc) ||
                 tryEmitNestedObjArrayLoop(jf, f, *loopAt[pc], preB, bbAt[pc], bbAt[loopAt[pc]->endPc], localPtrs, numLoc, intLoc)) {
        usedNumericOpt = true;
        usedUnboxedLoop = true;
        coveredRanges.push_back({loopAt[pc]->bodyPc, loopAt[pc]->stepPc});
      } else if (tryEmitObjArrayLoop(jf, f, *loopAt[pc], preB, bbAt[pc], bbAt[loopAt[pc]->endPc], localPtrs, numLoc, intLoc)) {
        usedNumericOpt = true;
        usedUnboxedLoop = true;
      } else
        irEmitBr(f, preB, bbAt[pc], IRFunc::zeroLoc);
    }

    bool jfUsesThis = false;
    for (const BcInst& bi : code)
      if (bi.op == BcOp::PushThis || bi.op == BcOp::GetSuperProp || bi.op == BcOp::CallSuper) {
        jfUsesThis = true;
        break;
      }

    struct VItem {
      Inst* val = nullptr;
      u8 kind = VK_ANY;
      u8 taK = 0x7f;
      Inst* rawCond = nullptr;
      int taSrcLoc = -1;
    };
    for (u32 startPc = 0; startPc < n; startPc++) {
      if (!bbAt[startPc])
        continue;
      Block* cur = bbAt[startPc];
      std::vector<VItem> vst;
      for (int i = 0; i < depth[startPc]; i++)
        vst.push_back({ld(f, cur, stackPtrs[(size_t)i], IT_W, 8, false, TC_LOCAL_W), VK_ANY, 0x7f, nullptr, -1});
      auto asBoxed = [&](Block* b, const VItem& v) -> Inst* {
        if (v.kind == VK_NUM)
          return un(f, b, Op::Bitcast, IT_W, v.val);
        if (v.kind == VK_INT)
          return un(f, b, Op::Bitcast, IT_W, iToF(f, b, v.val));
        if (v.kind == VK_INT_UNDEF) {
          Inst* bx = un(f, b, Op::Bitcast, IT_W, iToF(f, b, v.val));
          return f->emitEnd(b, Op::Select, IT_W, IRFunc::zeroLoc, bin(f, b, Op::Eq, IT_W, v.val, kW(f, b, (i64)JS_UNDEF)), kW(f, b, (i64)JS_UNDEF), bx);
        }
        return v.val;
      };
      auto asF64 = [&](Block* b, const VItem& v) -> Inst* {
        if (v.kind == VK_NUM)
          return v.val;
        if (v.kind == VK_INT || v.kind == VK_INT_UNDEF)
          return iToF(f, b, v.val);
        return un(f, b, Op::Bitcast, IT_F64, v.val);
      };
      auto isNumChk = [&](Block* b, const VItem& v) -> Inst* {
        if (v.kind == VK_NUM || v.kind == VK_INT)
          return nullptr;
        if (v.kind == VK_INT_UNDEF)
          return bin(f, b, Op::Ne, IT_W, v.val, kW(f, b, (i64)JS_UNDEF));
        return isNumIR(f, b, v.val);
      };
      auto flushVst = [&]() {
        for (size_t i = 0; i < vst.size(); i++)
          st(f, cur, stackPtrs[i], asBoxed(cur, vst[i]), 8, TC_LOCAL_W);
      };
      auto spillTo = [&](Block* b, u32 cnt) {
        for (u32 i = 0; i < cnt; i++)
          st(f, b, bin(f, b, Op::Add, IT_W, argBuf, kW(f, b, (i64)i * 8)), asBoxed(b, vst[vst.size() - cnt + i]), 8, TC_GC_STATE);
      };
      auto fillRoots = [&](Block* b, size_t keepVst) -> u32 {
        u32 r = 0;
        if (!jf->singleClosure)
          st(f, b, bin(f, b, Op::Add, IT_W, rootBufSlot, kW(f, b, (i64)(r++) * 8)), clValRoot, 8, TC_GC_STATE);
        if (jfUsesThis)
          st(f, b, bin(f, b, Op::Add, IT_W, rootBufSlot, kW(f, b, (i64)(r++) * 8)), thisA, 8, TC_GC_STATE);
        if (inl && inl->extraRootSlots)
          for (Inst* ep : *inl->extraRootSlots)
            st(f, b, bin(f, b, Op::Add, IT_W, rootBufSlot, kW(f, b, (i64)(r++) * 8)), ld(f, b, ep, IT_W, 8, false, TC_LOCAL_W), 8, TC_GC_STATE);
        for (u32 i = 0; i < jf->nlocals; i++)
          if (!numLoc[i] && intLoc[i] == IL_NONE)
            st(f, b, bin(f, b, Op::Add, IT_W, rootBufSlot, kW(f, b, (i64)(r++) * 8)), ld(f, b, localPtrs[i], IT_W, 8, false, TC_LOCAL_W), 8, TC_GC_STATE);
        for (size_t i = 0; i < keepVst; i++) {
          if (vst[i].kind != VK_ANY)
            continue;
          if (vst[i].val->op == Op::Const) {
            JSVal cv = (JSVal)vst[i].val->imm;
            if (cv < TAG_OBJ || (isTag(cv, TAG_FUNC) && asPtr<JSClosure>(cv)->proto &&
                                 asPtr<JSClosure>(cv)->proto->singleClosure == asPtr<JSClosure>(cv)))
              continue;
          }
          st(f, b, bin(f, b, Op::Add, IT_W, rootBufSlot, kW(f, b, (i64)(r++) * 8)), vst[i].val, 8, TC_GC_STATE);
        }
        return r;
      };
      auto flushRoots = [&](Block* b, size_t keepVst) {
        if (!needsFastGc)
          return;
        u32 r = fillRoots(b, keepVst);
        st(f, b, bin(f, b, Op::Add, IT_W, gcFrameSlot, kW(f, b, (i64)offsetof(GcFrame, nroots))), kW(f, b, r), 8, TC_GC_STATE);
      };
      // Cold slow-path GC wrapper: zero overhead on fast path when !needsFastGc!
      auto callColdAlloc = [&](Block* b, size_t keepVst, u32 hIdx, std::initializer_list<Inst*> args) -> Inst* {
        if (needsFastGc) {
          flushRoots(b, keepVst);
          return callH(f, b, hIdx, args);
        }
        u32 r = fillRoots(b, keepVst);
        Inst* gcTopAddr = kW(f, b, (i64)(uintptr_t)&rt.gcTop);
        Inst* prev = ld(f, b, gcTopAddr, IT_W, 8, false, TC_GC_STATE);
        st(f, b, bin(f, b, Op::Add, IT_W, gcFrameSlot, kW(f, b, (i64)offsetof(GcFrame, prev))), prev, 8, TC_GC_STATE);
        st(f, b, bin(f, b, Op::Add, IT_W, gcFrameSlot, kW(f, b, (i64)offsetof(GcFrame, roots))), rootBufSlot, 8, TC_GC_STATE);
        st(f, b, bin(f, b, Op::Add, IT_W, gcFrameSlot, kW(f, b, (i64)offsetof(GcFrame, nroots))), kW(f, b, r), 8, TC_GC_STATE);
        st(f, b, gcTopAddr, gcFrameSlot, 8, TC_GC_STATE);
        Inst* res = callH(f, b, hIdx, args);
        st(f, b, gcTopAddr, prev, 8, TC_GC_STATE);
        return res;
      };
      auto emitRet = [&](Block* b, Inst* v) {
        if (inl) {
          st(f, b, inl->retSlot, v, 8, TC_LOCAL_W);
          irEmitBr(f, b, inl->retMergeB, IRFunc::zeroLoc);
          return;
        }
        if (needsFastGc)
          st(f, b, kW(f, b, (i64)(uintptr_t)&rt.gcTop), savedGcPrev, 8, TC_GC_STATE);
        f->emitEnd(b, Op::Ret, IT_VOID, IRFunc::zeroLoc, v);
      };

      // Straight-line shape-guarded field-access burst (e.g. nbody advance/energy, step):
      // hoists object tag/shape/flags/numeric guards ONCE for an entire sequence of field + FP ops!
      auto tryEmitFieldBurst = [&](u32 pc0) -> u32 {
        struct ObjReq {
          u32 loc, shapeId;
          bool needsNotProto;
        };
        std::vector<ObjReq> objs;
        std::vector<std::pair<size_t, u32>> readFields;  // (objIdx, slot)
        std::vector<u32> numInLocs;
        std::unordered_set<u32> writtenLocs, objLocSet;
        auto findOrAddObj = [&](u32 loc, u32 sid, bool wr) -> int {
          for (size_t i = 0; i < objs.size(); i++) {
            if (objs[i].loc == loc) {
              if (objs[i].shapeId != sid)
                return -1;
              if (wr)
                objs[i].needsNotProto = true;
              return (int)i;
            }
          }
          if (writtenLocs.count(loc))
            return -1;
          objs.push_back({loc, sid, wr});
          objLocSet.insert(loc);
          return (int)objs.size() - 1;
        };
        auto noteNumIn = [&](int loc) {
          if (loc >= 0 && !writtenLocs.count((u32)loc) && !objLocSet.count((u32)loc) && !numLoc[(u32)loc] && intLoc[(u32)loc] == IL_NONE) {
            if (std::find(numInLocs.begin(), numInLocs.end(), (u32)loc) == numInLocs.end())
              numInLocs.push_back((u32)loc);
          }
        };

        // Scan forward collecting valid statements ending at stack depth 0
        std::vector<int> sim;  // >=0: local idx, -1: numeric temp
        u32 bestEnd = pc0, fieldOps = 0, bestFieldOps = 0;
        std::vector<ObjReq> bestObjs;
        std::vector<std::pair<size_t, u32>> bestReads;
        std::vector<u32> bestNumIn;
        for (u32 p = pc0; p < n && (p == pc0 || !leader[p]); p++) {
          const BcInst& bi = code[p];
          bool ok = true;
          if (bi.op == BcOp::PushNum) {
            sim.push_back(-1);
          } else if (bi.op == BcOp::Pop && !sim.empty()) {
            sim.pop_back();
          } else if (bi.op == BcOp::Dup && !sim.empty()) {
            sim.push_back(sim.back());
          } else if (bi.op == BcOp::LoadLocal) {
            sim.push_back((int)bi.imm);
          } else if (bi.op == BcOp::StoreLocal && !sim.empty()) {
            if (objLocSet.count(bi.imm) || intLoc[bi.imm] != IL_NONE) {
              ok = false;
            } else {
              noteNumIn(sim.back());
              writtenLocs.insert(bi.imm);
              sim.back() = -1;
            }
          } else if ((bi.op == BcOp::BinOp && bi.imm <= B_USHR && bi.imm != B_MOD && bi.imm != B_POW) ||
                     (bi.op == BcOp::Math && bi.imm >= M_MIN)) {
            if (sim.size() < 2)
              ok = false;
            else {
              noteNumIn(sim.back());
              sim.pop_back();
              noteNumIn(sim.back());
              sim.back() = -1;
            }
          } else if ((bi.op == BcOp::UnOp && (bi.imm == U_NEG || bi.imm == U_POS || bi.imm == U_BNOT)) ||
                     (bi.op == BcOp::Math && bi.imm <= M_CLZ32)) {
            if (sim.empty())
              ok = false;
            else {
              noteNumIn(sim.back());
              sim.back() = -1;
            }
          } else if (bi.op == BcOp::GetProp || bi.op == BcOp::SetProp) {
            bool isSet = bi.op == BcOp::SetProp;
            const PropIC& ic = jf->propICs[bi.imm];
            if (ic.mega || ic.count != 1 || ic.entries[0].kind != PK_OWN ||
                rt.shapes[ic.entries[0].shapeId].nslots > INLINE_SLOTS ||
                sim.size() < (isSet ? 2u : 1u)) {
              ok = false;
            } else {
              if (isSet) {
                noteNumIn(sim.back());
                sim.pop_back();
              }
              int ol = sim.back();
              int oi = ol >= 0 ? findOrAddObj((u32)ol, ic.entries[0].shapeId, isSet) : -1;
              if (oi < 0)
                ok = false;
              else {
                if (!isSet) {
                  std::pair<size_t, u32> rf{(size_t)oi, ic.entries[0].slot};
                  if (std::find(readFields.begin(), readFields.end(), rf) == readFields.end())
                    readFields.push_back(rf);
                }
                fieldOps++;
                sim.back() = -1;
              }
            }
          } else {
            ok = false;
          }
          if (!ok)
            break;
          if (sim.empty() && fieldOps >= 2) {
            bestEnd = p + 1;
            bestFieldOps = fieldOps;
            bestObjs = objs;
            bestReads = readFields;
            bestNumIn = numInLocs;
          }
        }
        if (bestFieldOps < 2 || bestEnd <= pc0)
          return pc0;
        // Reject if any numInLoc was also used as an object
        for (u32 nl : bestNumIn)
          for (const auto& o : bestObjs)
            if (o.loc == nl)
              return pc0;

        Block *fastB = f->newBlock(nullptr), *slowB = f->newBlock(nullptr), *mrgB = f->newBlock(nullptr);
        std::vector<Inst*> objPtrs(bestObjs.size());
        for (size_t i = 0; i < bestObjs.size(); i++) {
          Inst* ov = ld(f, cur, localPtrs[bestObjs[i].loc], IT_W, 8, false, TC_LOCAL_W);
          Block* bObj = f->newBlock(nullptr);
          condBr(f, cur, tagEq(f, cur, ov, TAG_OBJ), bObj, slowB, 999);
          cur = bObj;
          Inst* p = ptrOf(f, cur, ov);
          objPtrs[i] = p;
          Inst* sid = ld(f, cur, p, IT_W, 4, false, TC_OBJ_SHAPE);
          Inst* ok = bin(f, cur, Op::Eq, IT_W, sid, kW(f, cur, bestObjs[i].shapeId));
          if (bestObjs[i].needsNotProto) {
            Inst* fl = ld(f, cur, bin(f, cur, Op::Add, IT_W, p, kW(f, cur, (i64)offsetof(JSObject, flags))), IT_W, 4, false, TC_OBJ_FLAGS);
            ok = bin(f, cur, Op::And, IT_W, ok, bin(f, cur, Op::Eq, IT_W, bin(f, cur, Op::And, IT_W, fl, kW(f, cur, OBJ_SLOW_SET)), kW(f, cur, 0)));
          }
          Block* bOk = f->newBlock(nullptr);
          condBr(f, cur, ok, bOk, slowB, 999);
          cur = bOk;
        }
        bool allShapeNum = !bestReads.empty();
        for (auto& rf : bestReads) {
          u32 sid = bestObjs[rf.first].shapeId;
          if (rf.second >= 64 || (rt.shapes[sid].nonNumMask & (1ULL << rf.second))) {
            allShapeNum = false;
            break;
          }
        }
        Inst* allNum = kW(f, cur, 1);
        std::map<std::pair<size_t, u32>, Inst*> guardRaw;
        if (allShapeNum) {
          u64 snapEp = rt.numFieldEpoch;
          Inst* curEp = ld(f, cur, kW(f, cur, (i64)(uintptr_t)&rt.numFieldEpoch), IT_W, 8, false, TC_EPOCH);
          allNum = bin(f, cur, Op::Eq, IT_W, curEp, kW(f, cur, (i64)snapEp));
        } else {
          for (auto& rf : bestReads) {
            Inst* raw = ld(f, cur, bin(f, cur, Op::Add, IT_W, objPtrs[rf.first], kW(f, cur, (i64)offsetof(JSObject, inlineSlots) + (i64)rf.second * 8)), IT_W, 8, false, TC_OBJ_SLOT);
            guardRaw[rf] = raw;
            allNum = bin(f, cur, Op::And, IT_W, allNum, isNumIR(f, cur, raw));
          }
        }
        std::unordered_map<u32, Inst*> numInRaw;
        for (u32 nl : bestNumIn) {
          Inst* raw = ld(f, cur, localPtrs[nl], IT_W, 8, false, TC_LOCAL_W);
          numInRaw[nl] = raw;
          allNum = bin(f, cur, Op::And, IT_W, allNum, isNumIR(f, cur, raw));
        }
        condBr(f, cur, allNum, fastB, slowB, 999);

        // Emit 100% branchless unboxed IT_F64 fastB (reusing guard-loaded raw values until written)!
        std::vector<std::pair<Inst*, int>> fst;
        auto objIdxOf = [&](u32 loc) -> int {
          for (size_t i = 0; i < bestObjs.size(); i++)
            if (bestObjs[i].loc == loc)
              return (int)i;
          return -1;
        };
        for (u32 p = pc0; p < bestEnd; p++) {
          const BcInst& bi = code[p];
          if (bi.op == BcOp::PushNum) {
            fst.push_back({kF(f, fastB, jf->nums[bi.imm]), -1});
          } else if (bi.op == BcOp::Pop) {
            fst.pop_back();
          } else if (bi.op == BcOp::Dup) {
            fst.push_back(fst.back());
          } else if (bi.op == BcOp::LoadLocal) {
            int oi = objIdxOf(bi.imm);
            if (oi >= 0)
              fst.push_back({nullptr, oi});
            else if (intLoc[bi.imm] == IL_EXACT)
              fst.push_back({iToF(f, fastB, ld(f, fastB, localPtrs[bi.imm], IT_W, 8, false, TC_LOCAL_W)), -1});
            else if (numLoc[bi.imm])
              fst.push_back({ld(f, fastB, localPtrs[bi.imm], IT_F64, 8, false, TC_LOCAL_F), -1});
            else if (auto it = numInRaw.find(bi.imm); it != numInRaw.end())
              fst.push_back({un(f, fastB, Op::Bitcast, IT_F64, it->second), -1});
            else
              fst.push_back({un(f, fastB, Op::Bitcast, IT_F64, ld(f, fastB, localPtrs[bi.imm], IT_W, 8, false, TC_LOCAL_W)), -1});
          } else if (bi.op == BcOp::StoreLocal) {
            numInRaw.erase(bi.imm);
            Inst* v = fst.back().first;
            if (numLoc[bi.imm])
              st(f, fastB, localPtrs[bi.imm], v, 8, TC_LOCAL_F);
            else
              st(f, fastB, localPtrs[bi.imm], un(f, fastB, Op::Bitcast, IT_W, v), 8, TC_LOCAL_W);
          } else if (bi.op == BcOp::BinOp) {
            Inst* b = fst.back().first;
            fst.pop_back();
            fst.back() = {emitBinF64(f, fastB, bi.imm, fst.back().first, b), -1};
          } else if (bi.op == BcOp::UnOp) {
            Inst* a = fst.back().first;
            Inst* r = bi.imm == U_NEG ? un(f, fastB, Op::FNeg, IT_F64, a) : bi.imm == U_POS ? a
                                                                                            : iToF(f, fastB, ext32(f, fastB, Op::SExt, un(f, fastB, Op::Not, IT_W, fToI(f, fastB, a))));
            fst.back() = {r, -1};
          } else if (bi.op == BcOp::Math) {
            if (bi.imm <= M_CLZ32)
              fst.back() = {emitMathF64(f, fastB, bi.imm, fst.back().first), -1};
            else {
              Inst* b = fst.back().first;
              fst.pop_back();
              fst.back() = {emitMathF64(f, fastB, bi.imm, fst.back().first, b), -1};
            }
          } else if (bi.op == BcOp::GetProp) {
            int oi = fst.back().second;
            u32 slot = jf->propICs[bi.imm].entries[0].slot;
            if (auto it = guardRaw.find({(size_t)oi, slot}); it != guardRaw.end()) {
              fst.back() = {un(f, fastB, Op::Bitcast, IT_F64, it->second), -1};
            } else {
              Inst* addr = bin(f, fastB, Op::Add, IT_W, objPtrs[(size_t)oi], kW(f, fastB, (i64)offsetof(JSObject, inlineSlots) + (i64)slot * 8));
              fst.back() = {ld(f, fastB, addr, IT_F64, 8, false, TC_OBJ_SLOT), -1};
            }
          } else if (bi.op == BcOp::SetProp) {
            Inst* v = fst.back().first;
            fst.pop_back();
            int oi = fst.back().second;
            u32 slot = jf->propICs[bi.imm].entries[0].slot;
            for (auto it = guardRaw.begin(); it != guardRaw.end();)
              if (it->first.second == slot)
                it = guardRaw.erase(it);
              else
                ++it;
            Inst* addr = bin(f, fastB, Op::Add, IT_W, objPtrs[(size_t)oi], kW(f, fastB, (i64)offsetof(JSObject, inlineSlots) + (i64)slot * 8));
            st(f, fastB, addr, v, 8, TC_OBJ_SLOT);
            fst.back() = {v, -1};
          }
        }
        irEmitBr(f, fastB, mrgB, IRFunc::zeroLoc);

        // Emit cold 0.1% slowB fallback via host helpers
        std::vector<Inst*> sst;
        for (u32 p = pc0; p < bestEnd; p++) {
          const BcInst& bi = code[p];
          if (bi.op == BcOp::PushNum)
            sst.push_back(kW(f, slowB, (i64)fromNum(jf->nums[bi.imm])));
          else if (bi.op == BcOp::Pop)
            sst.pop_back();
          else if (bi.op == BcOp::Dup)
            sst.push_back(sst.back());
          else if (bi.op == BcOp::LoadLocal)
            sst.push_back(intLoc[bi.imm] == IL_EXACT ? un(f, slowB, Op::Bitcast, IT_W, iToF(f, slowB, ld(f, slowB, localPtrs[bi.imm], IT_W, 8, false, TC_LOCAL_W)))
                          : numLoc[bi.imm]           ? un(f, slowB, Op::Bitcast, IT_W, ld(f, slowB, localPtrs[bi.imm], IT_F64, 8, false, TC_LOCAL_F))
                                                     : ld(f, slowB, localPtrs[bi.imm], IT_W, 8, false, TC_LOCAL_W));
          else if (bi.op == BcOp::StoreLocal) {
            if (numLoc[bi.imm])
              st(f, slowB, localPtrs[bi.imm], un(f, slowB, Op::Bitcast, IT_F64, sst.back()), 8, TC_LOCAL_F);
            else
              st(f, slowB, localPtrs[bi.imm], sst.back(), 8, TC_LOCAL_W);
          } else if (bi.op == BcOp::BinOp) {
            Inst* b = sst.back();
            sst.pop_back();
            sst.back() = callColdAlloc(slowB, 0, h[H_BIN], {rtA, kW(f, slowB, bi.imm), sst.back(), b});
          } else if (bi.op == BcOp::UnOp) {
            Inst* a = sst.back();
            if (bi.imm == U_NEG)
              sst.back() = callH(f, slowB, h[H_BIN], {rtA, kW(f, slowB, B_SUB), kW(f, slowB, (i64)fromNum(0.0)), a});
            else if (bi.imm == U_POS)
              sst.back() = callH(f, slowB, h[H_BIN], {rtA, kW(f, slowB, B_SUB), a, kW(f, slowB, (i64)fromNum(0.0))});
            else
              sst.back() = callH(f, slowB, h[H_BIN], {rtA, kW(f, slowB, B_XOR), a, kW(f, slowB, (i64)fromNum(-1.0))});
          } else if (bi.op == BcOp::Math) {
            if (bi.imm <= M_CLZ32)
              sst.back() = un(f, slowB, Op::Bitcast, IT_W, emitMathF64(f, slowB, bi.imm, un(f, slowB, Op::Bitcast, IT_F64, sst.back())));
            else {
              Inst* b = un(f, slowB, Op::Bitcast, IT_F64, sst.back());
              sst.pop_back();
              sst.back() = un(f, slowB, Op::Bitcast, IT_W, emitMathF64(f, slowB, bi.imm, un(f, slowB, Op::Bitcast, IT_F64, sst.back()), b));
            }
          } else if (bi.op == BcOp::GetProp) {
            PropIC* ic = &jf->propICs[bi.imm];
            sst.back() = callH(f, slowB, h[H_GETP], {rtA, sst.back(), kW(f, slowB, (i64)(uintptr_t)ic)});
          } else if (bi.op == BcOp::SetProp) {
            PropIC* ic = &jf->propICs[bi.imm];
            Inst* v = sst.back();
            sst.pop_back();
            sst.back() = callH(f, slowB, h[H_SETP], {rtA, sst.back(), kW(f, slowB, (i64)(uintptr_t)ic), v});
          }
        }
        irEmitBr(f, slowB, mrgB, IRFunc::zeroLoc);
        cur = mrgB;
        return bestEnd;
      };

      u32 pc = startPc;
      bool term = false;
      for (; pc < n && (pc == startPc || !leader[pc]) && !term; pc++) {
        if (vst.empty()) {
          u32 nxt = tryEmitFieldBurst(pc);
          if (nxt > pc) {
            usedNumericOpt = true;
            pc = nxt - 1;
            continue;
          }
        }
        const BcInst& in = code[pc];
        switch (in.op) {
        case BcOp::PushNum: {
          double cv = jf->nums[in.imm];
          if (cv >= -1073741824.0 && cv <= 1073741824.0 && cv == (double)(i32)cv && !std::signbit(cv))
            vst.push_back({kW(f, cur, (i32)cv), VK_INT});
          else
            vst.push_back({kF(f, cur, cv), VK_NUM});
          break;
        }
        case BcOp::PushVal: vst.push_back({kW(f, cur, (i64)jf->vals[in.imm]), (jf->vals[in.imm] == JS_TRUE || jf->vals[in.imm] == JS_FALSE) ? VK_BOOL : VK_ANY}); break;
        case BcOp::PushThis: vst.push_back({thisA, VK_ANY}); break;
        case BcOp::Pop: vst.pop_back(); break;
        case BcOp::Dup: vst.push_back(vst.back()); break;
        case BcOp::Dup2: {
          auto a = vst[vst.size() - 2], b = vst[vst.size() - 1];
          vst.push_back(a);
          vst.push_back(b);
          break;
        }
        case BcOp::Swap: std::swap(vst[vst.size() - 1], vst[vst.size() - 2]); break;
        case BcOp::LoadLocal:
          if (intLoc[in.imm] != IL_NONE)
            vst.push_back({ld(f, cur, localPtrs[in.imm], IT_W, 8, false, TC_LOCAL_W), intLoc[in.imm] == IL_EXACT ? VK_INT : VK_INT_UNDEF});
          else if (numLoc[in.imm])
            vst.push_back({ld(f, cur, localPtrs[in.imm], IT_F64, 8, false, TC_LOCAL_F), VK_NUM});
          else
            vst.push_back({ld(f, cur, localPtrs[in.imm], IT_W, 8, false, TC_LOCAL_W), VK_ANY, taLoc[in.imm], nullptr, taDataSlots[in.imm] ? (int)in.imm : -1});
          break;
        case BcOp::StoreLocal:
          if (intLoc[in.imm] != IL_NONE) {
            const VItem& sv = vst.back();
            Inst* iv = (sv.kind == VK_INT || sv.kind == VK_INT_UNDEF) ? sv.val : fToI(f, cur, asF64(cur, sv));
            st(f, cur, localPtrs[in.imm], iv, 8, TC_LOCAL_W);
          } else if (numLoc[in.imm])
            st(f, cur, localPtrs[in.imm], asF64(cur, vst.back()), 8, TC_LOCAL_F);
          else {
            Inst* bv = asBoxed(cur, vst.back());
            st(f, cur, localPtrs[in.imm], bv, 8, TC_LOCAL_W);
            if (taDataSlots[in.imm]) {
              Inst* tp = ptrOf(f, cur, bv);
              st(f, cur, taLenSlots[in.imm], ld(f, cur, bin(f, cur, Op::Add, IT_W, tp, kW(f, cur, (i64)offsetof(JSTypedArray, len))), IT_W, 4, false, TC_RO), 8, TC_LOCAL_W);
              st(f, cur, taDataSlots[in.imm], ld(f, cur, bin(f, cur, Op::Add, IT_W, tp, kW(f, cur, (i64)offsetof(JSTypedArray, data))), IT_W, 8, false, TC_RO), 8, TC_LOCAL_W);
            }
          }
          break;
        case BcOp::AllocUpval:
          flushRoots(cur, vst.size());
          st(f, cur, localPtrs[in.imm], callH(f, cur, h[H_ALLOCUV], {rtA}), 8, TC_LOCAL_W);
          break;
        case BcOp::LoadCell: {
          Inst* p = ptrOf(f, cur, ld(f, cur, localPtrs[in.imm], IT_W, 8, false, TC_LOCAL_W));
          vst.push_back({ld(f, cur, p, IT_W, 8, false, TC_UPVAL_VAL), VK_ANY});
          break;
        }
        case BcOp::StoreCell: {
          Inst* p = ptrOf(f, cur, ld(f, cur, localPtrs[in.imm], IT_W, 8, false, TC_LOCAL_W));
          st(f, cur, p, asBoxed(cur, vst.back()), 8, TC_UPVAL_VAL);
          break;
        }
        case BcOp::LoadUpval: {
          Inst* uvs = ld(f, cur, bin(f, cur, Op::Add, IT_W, clA, kW(f, cur, (i64)offsetof(JSClosure, upvals))), IT_W, 8, false, TC_UPVAL_PTR);
          Inst* uv = ld(f, cur, bin(f, cur, Op::Add, IT_W, uvs, kW(f, cur, (i64)in.imm * 8)), IT_W, 8, false, TC_UPVAL_PTR);
          vst.push_back({ld(f, cur, uv, IT_W, 8, false, TC_UPVAL_VAL), VK_ANY});
          break;
        }
        case BcOp::StoreUpval: {
          Inst* uvs = ld(f, cur, bin(f, cur, Op::Add, IT_W, clA, kW(f, cur, (i64)offsetof(JSClosure, upvals))), IT_W, 8, false, TC_UPVAL_PTR);
          Inst* uv = ld(f, cur, bin(f, cur, Op::Add, IT_W, uvs, kW(f, cur, (i64)in.imm * 8)), IT_W, 8, false, TC_UPVAL_PTR);
          st(f, cur, uv, asBoxed(cur, vst.back()), 8, TC_UPVAL_VAL);
          break;
        }
        case BcOp::LoadGlobal:
          if (!rt.hasEval && in.imm < rt.globalConst.size() && rt.globalConst[in.imm] == 1) {
            JSVal gv = rt.globals[in.imm];
            if (isNum(gv)) {
              vst.push_back({kF(f, cur, asNum(gv)), VK_NUM});
              break;
            }
            if (gv == JS_TRUE || gv == JS_FALSE) {
              vst.push_back({kW(f, cur, (i64)gv), VK_BOOL});
              break;
            }
            if (gv == JS_NULL) {
              vst.push_back({kW(f, cur, (i64)gv), VK_ANY});
              break;
            }
            if (isTag(gv, TAG_FUNC)) {
              JSClosure* gcl = asPtr<JSClosure>(gv);
              if (gcl->proto && gcl->proto->upvalDescs.empty() && gcl->proto->singleClosure == gcl) {
                vst.push_back({kW(f, cur, (i64)gv), VK_ANY});
                break;
              }
            }
          }
          vst.push_back({ld(f, cur, kW(f, cur, (i64)(uintptr_t)&rt.globals[in.imm]), IT_W, 8, false, TC_GLOBAL), VK_ANY});
          break;
        case BcOp::StoreGlobal:
          st(f, cur, kW(f, cur, (i64)(uintptr_t)&rt.globals[in.imm]), asBoxed(cur, vst.back()), 8, TC_GLOBAL);
          break;
        case BcOp::BinOp: {
          auto vb = vst.back();
          vst.pop_back();
          auto va = vst.back();
          u32 sub = in.imm;
          if (sub == B_INSTANCEOF || sub == B_IN) {
            vst.back() = {callH(f, cur, h[H_BIN], {rtA, kW(f, cur, sub), asBoxed(cur, va), asBoxed(cur, vb)}), VK_BOOL};
            break;
          }
          // Native integer fast paths for VK_INT and VK_INT_UNDEF (zero FP conversions!)
          if (va.kind == VK_INT && vb.kind == VK_INT) {
            if (sub == B_ADD || sub == B_SUB) {
              vst.back() = {bin(f, cur, sub == B_ADD ? Op::Add : Op::Sub, IT_W, va.val, vb.val), VK_INT};
              break;
            }
            if (sub >= B_OR && sub <= B_USHR) {
              Inst* r = nullptr;
              if (sub <= B_AND)
                r = ext32(f, cur, Op::SExt, bin(f, cur, sub == B_OR ? Op::Or : sub == B_XOR ? Op::Xor
                                                                                            : Op::And,
                                                IT_W, va.val, vb.val));
              else {
                Inst* sh = bin(f, cur, Op::And, IT_W, vb.val, kW(f, cur, 31));
                r = sub == B_USHR  ? bin(f, cur, Op::ShrL, IT_W, ext32(f, cur, Op::ZExt, va.val), sh)
                    : sub == B_SHR ? bin(f, cur, Op::ShrA, IT_W, ext32(f, cur, Op::SExt, va.val), sh)
                                   : ext32(f, cur, Op::SExt, bin(f, cur, Op::Shl, IT_W, va.val, sh));
              }
              vst.back() = {r, VK_INT};
              break;
            }
            if (sub >= B_EQ && sub <= B_GE) {
              Inst* c = (sub == B_EQ || sub == B_SEQ)   ? bin(f, cur, Op::Eq, IT_W, va.val, vb.val)
                        : (sub == B_NE || sub == B_SNE) ? bin(f, cur, Op::Ne, IT_W, va.val, vb.val)
                        : (sub == B_LT)                 ? bin(f, cur, Op::LtS, IT_W, va.val, vb.val)
                        : (sub == B_LE)                 ? bin(f, cur, Op::LeS, IT_W, va.val, vb.val)
                        : (sub == B_GT)                 ? bin(f, cur, Op::LtS, IT_W, vb.val, va.val)
                                                        : bin(f, cur, Op::LeS, IT_W, vb.val, va.val);
              vst.back() = {f->emitEnd(cur, Op::Select, IT_W, IRFunc::zeroLoc, c, kW(f, cur, (i64)JS_TRUE), kW(f, cur, (i64)JS_FALSE)), VK_BOOL, 0x7f, c};
              break;
            }
          }
          if ((va.kind == VK_INT || va.kind == VK_INT_UNDEF) && (vb.kind == VK_INT || vb.kind == VK_INT_UNDEF) &&
              sub >= B_EQ && sub <= B_GE) {
            Inst* c = nullptr;
            if (sub == B_EQ || sub == B_SEQ)
              c = bin(f, cur, Op::Eq, IT_W, va.val, vb.val);
            else if (sub == B_NE || sub == B_SNE)
              c = bin(f, cur, Op::Ne, IT_W, va.val, vb.val);
            else {
              Inst* cmp = (sub == B_LT)   ? bin(f, cur, Op::LtS, IT_W, va.val, vb.val)
                          : (sub == B_LE) ? bin(f, cur, Op::LeS, IT_W, va.val, vb.val)
                          : (sub == B_GT) ? bin(f, cur, Op::LtS, IT_W, vb.val, va.val)
                                          : bin(f, cur, Op::LeS, IT_W, vb.val, va.val);
              // Since (i64)JS_UNDEF < INT32_MIN, LtS(int, JS_UNDEF) and LeS(int, JS_UNDEF) are already false;
              // only guard when JS_UNDEF could appear on the lesser side!
              if (va.kind == VK_INT_UNDEF && (sub == B_LT || sub == B_LE))
                cmp = bin(f, cur, Op::And, IT_W, bin(f, cur, Op::Ne, IT_W, va.val, kW(f, cur, (i64)JS_UNDEF)), cmp);
              if (vb.kind == VK_INT_UNDEF && (sub == B_GT || sub == B_GE))
                cmp = bin(f, cur, Op::And, IT_W, bin(f, cur, Op::Ne, IT_W, vb.val, kW(f, cur, (i64)JS_UNDEF)), cmp);
              c = cmp;
            }
            vst.back() = {f->emitEnd(cur, Op::Select, IT_W, IRFunc::zeroLoc, c, kW(f, cur, (i64)JS_TRUE), kW(f, cur, (i64)JS_FALSE)), VK_BOOL, 0x7f, c};
            break;
          }
          bool aIsNum = (va.kind == VK_NUM || va.kind == VK_INT);
          bool bIsNum = (vb.kind == VK_NUM || vb.kind == VK_INT);
          bool bothNum = (aIsNum && bIsNum);
          auto makeChk = [&]() -> Inst* {
            Inst* ca = isNumChk(cur, va);
            Inst* cb = isNumChk(cur, vb);
            return (ca && cb) ? bin(f, cur, Op::And, IT_W, ca, cb) : (ca ? ca : cb);
          };
          if (sub == B_MOD || sub == B_POW) {
            if (sub == B_MOD) {
              if (bothNum) {
                vst.back() = {emitFmodF64(f, cur, asF64(cur, va), asF64(cur, vb)), VK_NUM};
              } else if (rt.hasAnyBigInt) {
                Inst* chk = makeChk();
                vst.back() = {fastSlow(f, cur, chk, [&](Block*& bl) { return un(f, bl, Op::Bitcast, IT_W, emitFmodF64(f, bl, asF64(bl, va), asF64(bl, vb))); }, [&](Block*& bl) { return callColdAlloc(bl, vst.size() - 1, h[H_BIN], {rtA, kW(f, bl, sub), asBoxed(bl, va), asBoxed(bl, vb)}); }, 999, IT_W), VK_ANY};
              } else {
                Inst* chk = makeChk();
                vst.back() = {fastSlow(f, cur, chk, [&](Block*& bl) { return emitFmodF64(f, bl, asF64(bl, va), asF64(bl, vb)); }, [&](Block*& bl) { return un(f, bl, Op::Bitcast, IT_F64, callH(f, bl, h[H_BIN], {rtA, kW(f, bl, sub), asBoxed(bl, va), asBoxed(bl, vb)})); }, 999, IT_F64), VK_NUM};
              }
            } else if (bothNum) {
              vst.back() = {callH(f, cur, h[H_POW], {asF64(cur, va), asF64(cur, vb)}, IT_F64), VK_NUM};
            } else if (rt.hasAnyBigInt) {
              Inst* chk = makeChk();
              vst.back() = {fastSlow(f, cur, chk, [&](Block*& bl) { return un(f, bl, Op::Bitcast, IT_W, callH(f, bl, h[H_POW], {asF64(bl, va), asF64(bl, vb)}, IT_F64)); }, [&](Block*& bl) { return callColdAlloc(bl, vst.size() - 1, h[H_BIN], {rtA, kW(f, bl, sub), asBoxed(bl, va), asBoxed(bl, vb)}); }, 999, IT_W), VK_ANY};
            } else {
              Inst* chk = makeChk();
              vst.back() = {fastSlow(f, cur, chk, [&](Block*& bl) { return callH(f, bl, h[H_POW], {asF64(bl, va), asF64(bl, vb)}, IT_F64); }, [&](Block*& bl) { return un(f, bl, Op::Bitcast, IT_F64, callH(f, bl, h[H_BIN], {rtA, kW(f, bl, sub), asBoxed(bl, va), asBoxed(bl, vb)})); }, 999, IT_F64), VK_NUM};
            }
            break;
          }
          if (bothNum) {
            Inst *af = asF64(cur, va), *bf = asF64(cur, vb);
            if (sub < B_EQ) {
              vst.back() = {emitBinF64(f, cur, sub, af, bf), VK_NUM};
            } else {
              Inst* c = (sub == B_EQ || sub == B_SEQ)   ? bin(f, cur, Op::FEq, IT_W, af, bf)
                        : (sub == B_NE || sub == B_SNE) ? bin(f, cur, Op::FNe, IT_W, af, bf)
                        : (sub == B_LT)                 ? bin(f, cur, Op::FLt, IT_W, af, bf)
                        : (sub == B_LE)                 ? bin(f, cur, Op::FLe, IT_W, af, bf)
                        : (sub == B_GT)                 ? bin(f, cur, Op::FLt, IT_W, bf, af)
                                                        : bin(f, cur, Op::FLe, IT_W, bf, af);
              vst.back() = {f->emitEnd(cur, Op::Select, IT_W, IRFunc::zeroLoc, c, kW(f, cur, (i64)JS_TRUE), kW(f, cur, (i64)JS_FALSE)), VK_BOOL, 0x7f, c};
            }
            break;
          }
          if (sub == B_SEQ || sub == B_SNE) {
            bool ne = (sub == B_SNE);
            u32 prob = (aIsNum || bIsNum) ? 999u : 500u;
            Inst* chk = makeChk();
            Inst* rc = fastSlow(f, cur, chk, [&](Block*& bl) { return bin(f, bl, ne ? Op::FNe : Op::FEq, IT_W, asF64(bl, va), asF64(bl, vb)); }, [&](Block*& bl) {
                                     Inst *ab = asBoxed(bl, va), *bb = asBoxed(bl, vb);
                                     Inst* bothSlow = bin(f, bl, Op::And, IT_W, tagEq(f, bl, ab, TAG_STR), tagEq(f, bl, bb, TAG_STR));
                                     if (rt.hasAnyBigInt)
                                       bothSlow = bin(f, bl, Op::Or, IT_W, bothSlow, bin(f, bl, Op::And, IT_W, isBigIntPtrIR(f, bl, ab), isBigIntPtrIR(f, bl, bb)));
                                     return fastSlow(f, bl, bothSlow,
                                                     [&](Block*& bs) { return bin(f, bs, Op::Eq, IT_W, callH(f, bs, h[H_BIN], {rtA, kW(f, bs, sub), ab, bb}), kW(f, bs, (i64)JS_TRUE)); },
                                                     [&](Block*& bo) { return bin(f, bo, ne ? Op::Ne : Op::Eq, IT_W, ab, bb); },
                                                     2); }, prob);
            vst.back() = {f->emitEnd(cur, Op::Select, IT_W, IRFunc::zeroLoc, rc, kW(f, cur, (i64)JS_TRUE), kW(f, cur, (i64)JS_FALSE)), VK_BOOL, 0x7f, rc};
            break;
          }
          bool isCmp = sub >= B_EQ;
          u8 resKind = isCmp ? VK_BOOL : ((!rt.hasAnyBigInt && sub >= B_SUB && sub <= B_USHR) ? VK_NUM : VK_ANY);
          u8 resTy = resKind == VK_NUM ? IT_F64 : IT_W;
          size_t keep = vst.size() - 1;
          Inst* chk = makeChk();
          if (isCmp) {
            Inst* rc = fastSlow(f, cur, chk, [&](Block*& bl) {
                                     Inst *af = asF64(bl, va), *bf = asF64(bl, vb);
                                     return (sub == B_EQ)   ? bin(f, bl, Op::FEq, IT_W, af, bf)
                                            : (sub == B_NE) ? bin(f, bl, Op::FNe, IT_W, af, bf)
                                            : (sub == B_LT) ? bin(f, bl, Op::FLt, IT_W, af, bf)
                                            : (sub == B_LE) ? bin(f, bl, Op::FLe, IT_W, af, bf)
                                            : (sub == B_GT) ? bin(f, bl, Op::FLt, IT_W, bf, af)
                                                            : bin(f, bl, Op::FLe, IT_W, bf, af); }, [&](Block*& bl) {
                                     Inst *ab = asBoxed(bl, va), *bb = asBoxed(bl, vb);
                                     Inst* r = rt.hasAnyBigInt ? callColdAlloc(bl, keep, h[H_BIN], {rtA, kW(f, bl, sub), ab, bb})
                                                               : callH(f, bl, h[H_BIN], {rtA, kW(f, bl, sub), ab, bb});
                                     return bin(f, bl, Op::Eq, IT_W, r, kW(f, bl, (i64)JS_TRUE)); }, 999);
            vst.back() = {f->emitEnd(cur, Op::Select, IT_W, IRFunc::zeroLoc, rc, kW(f, cur, (i64)JS_TRUE), kW(f, cur, (i64)JS_FALSE)), VK_BOOL, 0x7f, rc};
          } else {
            vst.back() = {fastSlow(f, cur, chk, [&](Block*& bl) {
                                     Inst* r = emitBinF64(f, bl, sub, asF64(bl, va), asF64(bl, vb));
                                     return resTy == IT_F64 ? r : un(f, bl, Op::Bitcast, IT_W, r); }, [&](Block*& bl) {
                                     Inst *ab = asBoxed(bl, va), *bb = asBoxed(bl, vb);
                                     Inst* r = (sub == B_ADD || rt.hasAnyBigInt) ? callColdAlloc(bl, keep, h[H_BIN], {rtA, kW(f, bl, sub), ab, bb})
                                                                                 : callH(f, bl, h[H_BIN], {rtA, kW(f, bl, sub), ab, bb});
                                     return resTy == IT_F64 ? un(f, bl, Op::Bitcast, IT_F64, r) : r; }, 999, resTy), resKind};
          }
          break;
        }
        case BcOp::UnOp: {
          auto va = vst.back();
          if (in.imm == U_NOT) {
            Inst* t = va.rawCond ? va.rawCond
                      : va.kind == VK_INT
                          ? bin(f, cur, Op::Ne, IT_W, va.val, kW(f, cur, 0))
                      : va.kind == VK_INT_UNDEF
                          ? bin(f, cur, Op::And, IT_W, bin(f, cur, Op::Ne, IT_W, va.val, kW(f, cur, 0)),
                                bin(f, cur, Op::Ne, IT_W, va.val, kW(f, cur, (i64)JS_UNDEF)))
                      : va.kind == VK_NUM
                          ? bin(f, cur, Op::Or, IT_W, bin(f, cur, Op::FLt, IT_W, va.val, kF(f, cur, 0.0)), bin(f, cur, Op::FLt, IT_W, kF(f, cur, 0.0), va.val))
                          : emitTruthy(f, cur, va.val, va.kind == VK_BOOL);
            Inst* nt = bin(f, cur, Op::Eq, IT_W, t, kW(f, cur, 0));
            vst.back() = {f->emitEnd(cur, Op::Select, IT_W, IRFunc::zeroLoc, nt, kW(f, cur, (i64)JS_TRUE), kW(f, cur, (i64)JS_FALSE)), VK_BOOL, 0x7f, nt};
          } else if (in.imm == U_NEG) {
            if (va.kind == VK_NUM || va.kind == VK_INT)
              vst.back() = {un(f, cur, Op::FNeg, IT_F64, asF64(cur, va)), VK_NUM};
            else if (rt.hasAnyBigInt)
              vst.back() = {fastSlow(f, cur, isNumChk(cur, va), [&](Block*& bl) { return un(f, bl, Op::Bitcast, IT_W, un(f, bl, Op::FNeg, IT_F64, asF64(bl, va))); }, [&](Block*& bl) { return callColdAlloc(bl, vst.size() - 1, h[H_UNOP], {rtA, kW(f, bl, U_NEG), asBoxed(bl, va)}); }, 999, IT_W), VK_ANY};
            else
              vst.back() = {fastSlow(f, cur, isNumChk(cur, va), [&](Block*& bl) { return un(f, bl, Op::FNeg, IT_F64, asF64(bl, va)); }, [&](Block*& bl) { return un(f, bl, Op::Bitcast, IT_F64, callH(f, bl, h[H_UNOP], {rtA, kW(f, bl, U_NEG), asBoxed(bl, va)})); }, 999, IT_F64), VK_NUM};
          } else if (in.imm == U_POS) {
            if (va.kind == VK_INT)
              vst.back() = {va.val, VK_INT};
            else if (va.kind == VK_NUM)
              vst.back() = {va.val, VK_NUM};
            else
              vst.back() = {fastSlow(f, cur, isNumChk(cur, va), [&](Block*& bl) { return asF64(bl, va); }, [&](Block*& bl) { return un(f, bl, Op::Bitcast, IT_F64, callH(f, bl, h[H_UNOP], {rtA, kW(f, bl, U_POS), asBoxed(bl, va)})); }, 999, IT_F64), VK_NUM};
          } else if (in.imm == U_BNOT) {
            if (va.kind == VK_INT)
              vst.back() = {ext32(f, cur, Op::SExt, un(f, cur, Op::Not, IT_W, va.val)), VK_INT};
            else if (va.kind == VK_NUM)
              vst.back() = {ext32(f, cur, Op::SExt, un(f, cur, Op::Not, IT_W, fToI(f, cur, va.val))), VK_INT};
            else if (rt.hasAnyBigInt)
              vst.back() = {fastSlow(f, cur, isNumChk(cur, va), [&](Block*& bl) { return un(f, bl, Op::Bitcast, IT_W, iToF(f, bl, ext32(f, bl, Op::SExt, un(f, bl, Op::Not, IT_W, fToI(f, bl, asF64(bl, va)))))); }, [&](Block*& bl) { return callColdAlloc(bl, vst.size() - 1, h[H_UNOP], {rtA, kW(f, bl, U_BNOT), asBoxed(bl, va)}); }, 999, IT_W), VK_ANY};
            else
              vst.back() = {fastSlow(f, cur, isNumChk(cur, va), [&](Block*& bl) { return iToF(f, bl, ext32(f, bl, Op::SExt, un(f, bl, Op::Not, IT_W, fToI(f, bl, asF64(bl, va))))); }, [&](Block*& bl) { return un(f, bl, Op::Bitcast, IT_F64, callH(f, bl, h[H_UNOP], {rtA, kW(f, bl, U_BNOT), asBoxed(bl, va)})); }, 999, IT_F64), VK_NUM};
          } else if (in.imm == U_TYPEOF) {
            vst.back() = {callColdAlloc(cur, vst.size() - 1, h[H_TYPEOF], {rtA, asBoxed(cur, va)}), VK_ANY};
          } else {
            vst.back() = {kW(f, cur, (i64)JS_UNDEF), VK_ANY};
          }
          break;
        }
        // 4-entry polymorphic PropIC (PK_OWN + PK_PROTO with inlineSlots direct addressing!) + inline .length!
        // Also fuses `GetProp(PK_PROTO) + pure args + CallMethod` directly into a single shape/proto->Op::Call dispatch!
        case BcOp::GetProp: {
          PropIC* ic = &jf->propICs[in.imm];
          Inst* obj = asBoxed(cur, vst.back());
          // Check for fused `GetProp(PK_PROTO) + [pure 1-push args] + CallMethod`
          if (!ic->mega && ic->count > 0 && vst.size() >= 2) {
            bool allProtoDispatch = true;
            for (u8 i = 0; i < ic->count; i++) {
              const PropICEntry& e = ic->entries[i];
              if (e.kind != PK_PROTO || !isTag(e.cachedVal, TAG_FUNC)) {
                allProtoDispatch = false;
                break;
              }
              JSClosure* tcl = asPtr<JSClosure>(e.cachedVal);
              if (!tcl->proto || !tcl->proto->upvalDescs.empty() || tcl->proto->singleClosure != tcl ||
                  (!batchMap.count(tcl->proto) && !extJitSyms.count(tcl->proto)) ||
                  (batchMap.count(tcl->proto) && batchMap.at(tcl->proto).fastIdx == UINT32_MAX)) {
                allProtoDispatch = false;
                break;
              }
            }
            if (allProtoDispatch) {
              u32 callPc = pc + 1;
              u32 pureArgs = 0;
              bool canFuse = false;
              while (callPc < n && !leader[callPc] && pureArgs <= 6) {
                BcOp nop = code[callPc].op;
                if (nop == BcOp::CallMethod && code[callPc].aux == pureArgs) {
                  canFuse = true;
                  break;
                }
                if (nop == BcOp::PushNum || nop == BcOp::PushVal || nop == BcOp::PushThis ||
                    nop == BcOp::LoadLocal || nop == BcOp::LoadGlobal) {
                  pureArgs++;
                  callPc++;
                } else
                  break;
              }
              if (canFuse) {
                CallIC* cic = &jf->callICs[code[callPc].imm];
                Inst* tv = asBoxed(cur, vst[vst.size() - 2]);
                size_t baseKeep = vst.size() - 2;
                std::vector<Inst*> fargs(pureArgs);
                for (u32 k = 0; k < pureArgs; k++) {
                  const BcInst& ai = code[pc + 1 + k];
                  if (ai.op == BcOp::PushNum)
                    fargs[k] = kW(f, cur, (i64)fromNum(jf->nums[ai.imm]));
                  else if (ai.op == BcOp::PushVal)
                    fargs[k] = kW(f, cur, (i64)jf->vals[ai.imm]);
                  else if (ai.op == BcOp::PushThis)
                    fargs[k] = thisA;
                  else if (ai.op == BcOp::LoadLocal)
                    fargs[k] = intLoc[ai.imm] == IL_EXACT    ? un(f, cur, Op::Bitcast, IT_W, iToF(f, cur, ld(f, cur, localPtrs[ai.imm], IT_W, 8, false, TC_LOCAL_W)))
                               : intLoc[ai.imm] == IL_TA_INT ? asBoxed(cur, {ld(f, cur, localPtrs[ai.imm], IT_W, 8, false, TC_LOCAL_W), VK_INT_UNDEF})
                               : numLoc[ai.imm]              ? un(f, cur, Op::Bitcast, IT_W, ld(f, cur, localPtrs[ai.imm], IT_F64, 8, false, TC_LOCAL_F))
                                                             : ld(f, cur, localPtrs[ai.imm], IT_W, 8, false, TC_LOCAL_W);
                  else
                    fargs[k] = ld(f, cur, kW(f, cur, (i64)(uintptr_t)&rt.globals[ai.imm]), IT_W, 8, false, TC_GLOBAL);
                }
                for (u32 k = 0; k < pureArgs; k++)
                  vst.push_back({fargs[k], VK_ANY});
                Block *bChk = f->newBlock(nullptr), *bSlow = f->newBlock(nullptr), *bM = f->newBlock(nullptr);
                condBr(f, cur, tagEq(f, cur, obj, TAG_OBJ), bChk, bSlow, 999);
                Inst* p = ptrOf(f, bChk, obj);
                Inst* sid = ld(f, bChk, p, IT_W, 4, false, TC_OBJ_SHAPE);
                Inst* objPr = ld(f, bChk, bin(f, bChk, Op::Add, IT_W, p, kW(f, bChk, (i64)offsetof(JSObject, proto))), IT_W, 8, false, TC_OBJ_PROTO);
                Inst* curEp = ld(f, bChk, kW(f, bChk, (i64)(uintptr_t)&rt.protoEpoch), IT_W, 8, false, TC_EPOCH);
                std::vector<Inst*> phiVals;
                Block* cBlk = bChk;
                for (u8 i = 0; i < ic->count; i++) {
                  const PropICEntry& e = ic->entries[i];
                  JSClosure* tcl = asPtr<JSClosure>(e.cachedVal);
                  JSProto* tp = tcl->proto;
                  auto bit = batchMap.find(tp);
                  const BatchEntry* be = bit != batchMap.end() ? &bit->second : nullptr;
                  Block* hit = f->newBlock(nullptr);
                  Block* miss = (i + 1 < ic->count) ? f->newBlock(nullptr) : bSlow;
                  Inst* ok = bin(f, cBlk, Op::And, IT_W,
                                 bin(f, cBlk, Op::Eq, IT_W, sid, kW(f, cBlk, e.shapeId)),
                                 bin(f, cBlk, Op::And, IT_W,
                                     bin(f, cBlk, Op::Eq, IT_W, objPr, kW(f, cBlk, (i64)(uintptr_t)e.proto)),
                                     bin(f, cBlk, Op::Eq, IT_W, curEp, kW(f, cBlk, (i64)e.epoch))));
                  condBr(f, cBlk, ok, hit, miss, (i + 1 < ic->count) ? 500 : 999);
                  Inst* clPtr = kW(f, hit, (i64)(uintptr_t)tcl);
                  if (be && be->fixedArity) {
                    if (be->canAlloc)
                      flushRoots(hit, vst.size());
                    std::vector<Inst*> ca = {rtA, clPtr, tv};
                    for (u32 k = 0; k < tp->nparams; k++)
                      ca.push_back(k < pureArgs ? fargs[k] : kW(f, hit, (i64)JS_UNDEF));
                    if (be->hasOsrParam)
                      ca.push_back(kW(f, hit, 0));
                    Inst* c = f->emitEnd(hit, Op::Call, IT_W);
                    c->imm = be->fastIdx;
                    for (Inst* a : ca)
                      addArg(c, a);
                    phiVals.push_back(c);
                  } else if (!be && tp->jitFast && tp->jitFastFixed) {
                    if (tp->jitCanAlloc)
                      flushRoots(hit, vst.size());
                    std::vector<Inst*> ca = {rtA, clPtr, tv};
                    for (u32 k = 0; k < tp->nparams; k++)
                      ca.push_back(k < pureArgs ? fargs[k] : kW(f, hit, (i64)JS_UNDEF));
                    Inst* c = f->emitEnd(hit, Op::Call, IT_W);
                    c->imm = extJitSyms.at(tp);
                    for (Inst* a : ca)
                      addArg(c, a);
                    phiVals.push_back(c);
                  } else {
                    u32 idx = be ? be->fastIdx : extJitSyms.at(tp);
                    if (be ? be->canAlloc : tp->jitCanAlloc)
                      flushRoots(hit, vst.size());
                    for (u32 k = 0; k < pureArgs; k++)
                      st(f, hit, bin(f, hit, Op::Add, IT_W, argBuf, kW(f, hit, (i64)k * 8)), fargs[k], 8, TC_GC_STATE);
                    if (be && be->hasOsrParam)
                      phiVals.push_back(callH(f, hit, idx, {rtA, clPtr, tv, argBuf, kW(f, hit, pureArgs), kW(f, hit, 0)}));
                    else
                      phiVals.push_back(callH(f, hit, idx, {rtA, clPtr, tv, argBuf, kW(f, hit, pureArgs)}));
                  }
                  irEmitBr(f, hit, bM, IRFunc::zeroLoc);
                  cBlk = miss;
                }
                Inst* slowCallee = callH(f, bSlow, h[H_GETP], {rtA, obj, kW(f, bSlow, (i64)(uintptr_t)ic)});
                for (u32 k = 0; k < pureArgs; k++)
                  st(f, bSlow, bin(f, bSlow, Op::Add, IT_W, argBuf, kW(f, bSlow, (i64)k * 8)), fargs[k], 8, TC_GC_STATE);
                phiVals.push_back(callColdAlloc(bSlow, vst.size(), h[H_CALLV], {rtA, slowCallee, tv, kW(f, bSlow, pureArgs), argBuf, kW(f, bSlow, (i64)(uintptr_t)cic)}));
                irEmitBr(f, bSlow, bM, IRFunc::zeroLoc);
                cur = bM;
                Inst* phi = f->emitEnd(bM, Op::Phi, IT_W);
                for (Inst* v : phiVals)
                  addArg(phi, v);
                vst.resize(baseKeep);
                vst.push_back({phi, VK_ANY});
                pc = callPc;
                break;
              }
            }
          }
          if (ic->propId == rt.propLength && ic->count == 0) {
            Block *bArr = f->newBlock(nullptr), *bNotArr = f->newBlock(nullptr), *bTa = f->newBlock(nullptr),
                  *bSlow = f->newBlock(nullptr), *bM = f->newBlock(nullptr);
            condBr(f, cur, tagEq(f, cur, obj, TAG_ARR), bArr, bNotArr, 500);
            Inst* al = ld(f, bArr, bin(f, bArr, Op::Add, IT_W, ptrOf(f, bArr, obj), kW(f, bArr, (i64)offsetof(JSArray, len))), IT_W, 4, false, TC_ARR_HDR);
            Inst* ar = un(f, bArr, Op::Bitcast, IT_W, iToF(f, bArr, al));
            irEmitBr(f, bArr, bM, IRFunc::zeroLoc);
            condBr(f, bNotArr, tagEq(f, bNotArr, obj, TAG_TYPED), bTa, bSlow, 999);
            Inst* tl = ld(f, bTa, bin(f, bTa, Op::Add, IT_W, ptrOf(f, bTa, obj), kW(f, bTa, (i64)offsetof(JSTypedArray, len))), IT_W, 4, false, TC_RO);
            Inst* tr = un(f, bTa, Op::Bitcast, IT_W, iToF(f, bTa, tl));
            irEmitBr(f, bTa, bM, IRFunc::zeroLoc);
            Inst* sr = callH(f, bSlow, h[H_GETP], {rtA, obj, kW(f, bSlow, (i64)(uintptr_t)ic)});
            irEmitBr(f, bSlow, bM, IRFunc::zeroLoc);
            cur = bM;
            Inst* phi = f->emitEnd(bM, Op::Phi, IT_W);
            addArg(phi, ar);
            addArg(phi, tr);
            addArg(phi, sr);
            vst.back() = {phi, VK_ANY};
          } else if (!ic->mega && ic->count > 0) {
            Block *bChk = f->newBlock(nullptr), *bSlow = f->newBlock(nullptr), *bM = f->newBlock(nullptr);
            condBr(f, cur, tagEq(f, cur, obj, TAG_OBJ), bChk, bSlow, 999);
            Inst* p = ptrOf(f, bChk, obj);
            Inst* sid = ld(f, bChk, p, IT_W, 4, false, TC_OBJ_SHAPE);
            bool anyProto = false;
            for (u8 i = 0; i < ic->count; i++)
              if (ic->entries[i].kind == PK_PROTO)
                anyProto = true;
            Inst* objPr = anyProto ? ld(f, bChk, bin(f, bChk, Op::Add, IT_W, p, kW(f, bChk, (i64)offsetof(JSObject, proto))), IT_W, 8, false, TC_OBJ_PROTO) : nullptr;
            Inst* curEp = anyProto ? ld(f, bChk, kW(f, bChk, (i64)(uintptr_t)&rt.protoEpoch), IT_W, 8, false, TC_EPOCH) : nullptr;
            std::vector<Inst*> phiVals;
            Block* cBlk = bChk;
            for (u8 i = 0; i < ic->count; i++) {
              const PropICEntry& e = ic->entries[i];
              Block* hit = f->newBlock(nullptr);
              Block* miss = (i + 1 < ic->count) ? f->newBlock(nullptr) : bSlow;
              Inst* ok = bin(f, cBlk, Op::Eq, IT_W, sid, kW(f, cBlk, e.shapeId));
              if (e.kind == PK_PROTO)
                ok = bin(f, cBlk, Op::And, IT_W, ok,
                         bin(f, cBlk, Op::And, IT_W,
                             bin(f, cBlk, Op::Eq, IT_W, objPr, kW(f, cBlk, (i64)(uintptr_t)e.proto)),
                             bin(f, cBlk, Op::Eq, IT_W, curEp, kW(f, cBlk, (i64)e.epoch))));
              condBr(f, cBlk, ok, hit, miss, (i + 1 < ic->count) ? 500 : 999);
              if (e.kind == PK_OWN) {
                if (rt.shapes[e.shapeId].nslots <= INLINE_SLOTS) {
                  phiVals.push_back(ld(f, hit, bin(f, hit, Op::Add, IT_W, p, kW(f, hit, (i64)offsetof(JSObject, inlineSlots) + (i64)e.slot * 8)), IT_W, 8, false, TC_OBJ_SLOT));
                } else {
                  Inst* sp = ld(f, hit, bin(f, hit, Op::Add, IT_W, p, kW(f, hit, (i64)offsetof(JSObject, slots))), IT_W, 8, false, TC_OBJ_SLOTS_PTR);
                  phiVals.push_back(ld(f, hit, bin(f, hit, Op::Add, IT_W, sp, kW(f, hit, (i64)e.slot * 8)), IT_W, 8, false, TC_OBJ_SLOT));
                }
              } else {
                phiVals.push_back(kW(f, hit, (i64)e.cachedVal));
              }
              irEmitBr(f, hit, bM, IRFunc::zeroLoc);
              cBlk = miss;
            }
            phiVals.push_back(callH(f, bSlow, h[H_GETP], {rtA, obj, kW(f, bSlow, (i64)(uintptr_t)ic)}));
            irEmitBr(f, bSlow, bM, IRFunc::zeroLoc);
            cur = bM;
            Inst* phi = f->emitEnd(bM, Op::Phi, IT_W);
            for (Inst* v : phiVals)
              addArg(phi, v);
            vst.back() = {phi, VK_ANY};
          } else {
            vst.back() = {callH(f, cur, h[H_GETP], {rtA, obj, kW(f, cur, (i64)(uintptr_t)ic)}), VK_ANY};
          }
          break;
        }
        // 4-entry polymorphic SetProp IC (PK_OWN + PK_TRANS with inlineSlots direct addressing!)
        case BcOp::SetProp: {
          PropIC* ic = &jf->propICs[in.imm];
          auto vval = vst.back();
          vst.pop_back();
          Inst* obj = asBoxed(cur, vst.back());
          Inst* val = asBoxed(cur, vval);
          if (!ic->mega && ic->count > 0) {
            Block *bChk = f->newBlock(nullptr), *bSlow = f->newBlock(nullptr), *bM = f->newBlock(nullptr);
            condBr(f, cur, tagEq(f, cur, obj, TAG_OBJ), bChk, bSlow, 999);
            Inst* p = ptrOf(f, bChk, obj);
            Inst* fl = ld(f, bChk, bin(f, bChk, Op::Add, IT_W, p, kW(f, bChk, (i64)offsetof(JSObject, flags))), IT_W, 4, false, TC_OBJ_FLAGS);
            Block* bNotProto = f->newBlock(nullptr);
            condBr(f, bChk, bin(f, bChk, Op::Eq, IT_W, bin(f, bChk, Op::And, IT_W, fl, kW(f, bChk, OBJ_SLOW_SET)), kW(f, bChk, 0)), bNotProto, bSlow, 999);
            Inst* sid = ld(f, bNotProto, p, IT_W, 4, false, TC_OBJ_SHAPE);
            Block* cBlk = bNotProto;
            bool any = false;
            for (u8 i = 0; i < ic->count; i++) {
              const PropICEntry& e = ic->entries[i];
              if (e.kind != PK_OWN && e.kind != PK_TRANS)
                continue;
              any = true;
              Block* hit = f->newBlock(nullptr);
              Block* miss = (i + 1 < ic->count) ? f->newBlock(nullptr) : bSlow;
              u32 tsid = (e.kind == PK_OWN) ? e.shapeId : e.newShapeId;
              bool isInl = rt.shapes[tsid].nslots <= INLINE_SLOTS;
              Inst* ok = bin(f, cBlk, Op::Eq, IT_W, sid, kW(f, cBlk, e.shapeId));
              if (e.slot < 64 && !(rt.shapes[tsid].nonNumMask & (1ULL << e.slot)) && vval.kind != VK_NUM && vval.kind != VK_INT)
                ok = bin(f, cBlk, Op::And, IT_W, ok, isNumIR(f, cBlk, val));
              if (e.kind == PK_TRANS && !isInl) {
                Inst* cap = ld(f, cBlk, bin(f, cBlk, Op::Add, IT_W, p, kW(f, cBlk, (i64)offsetof(JSObject, cap))), IT_W, 4, false, TC_OBJ_SLOTS_PTR);
                ok = bin(f, cBlk, Op::And, IT_W, ok, bin(f, cBlk, Op::LtU, IT_W, kW(f, cBlk, e.slot), cap));
              }
              condBr(f, cBlk, ok, hit, miss, (i + 1 < ic->count) ? 500 : 999);
              if (e.kind == PK_TRANS)
                st(f, hit, p, kW(f, hit, e.newShapeId), 4, TC_OBJ_SHAPE);
              if (isInl) {
                st(f, hit, bin(f, hit, Op::Add, IT_W, p, kW(f, hit, (i64)offsetof(JSObject, inlineSlots) + (i64)e.slot * 8)), val, 8, TC_OBJ_SLOT);
              } else {
                Inst* sp = ld(f, hit, bin(f, hit, Op::Add, IT_W, p, kW(f, hit, (i64)offsetof(JSObject, slots))), IT_W, 8, false, TC_OBJ_SLOTS_PTR);
                st(f, hit, bin(f, hit, Op::Add, IT_W, sp, kW(f, hit, (i64)e.slot * 8)), val, 8, TC_OBJ_SLOT);
              }
              irEmitBr(f, hit, bM, IRFunc::zeroLoc);
              cBlk = miss;
            }
            if (!any || cBlk != bSlow)
              irEmitBr(f, cBlk, bSlow, IRFunc::zeroLoc);
            callH(f, bSlow, h[H_SETP], {rtA, obj, kW(f, bSlow, (i64)(uintptr_t)ic), val});
            irEmitBr(f, bSlow, bM, IRFunc::zeroLoc);
            cur = bM;
            vst.back() = vval;
          } else {
            callH(f, cur, h[H_SETP], {rtA, obj, kW(f, cur, (i64)(uintptr_t)ic), val});
            vst.back() = vval;
          }
          break;
        }
        case BcOp::DelProp:
          vst.back() = {callH(f, cur, h[H_DELP], {rtA, asBoxed(cur, vst.back()), kW(f, cur, in.imm)}), VK_BOOL};
          break;
        // TypedArray (F64, I32, U8 with TC_RO metadata + static inferTypedLocals!) + JSArray inline-cache element access!
        case BcOp::GetElem:
        case BcOp::SetElem: {
          bool isSet = in.op == BcOp::SetElem;
          ElemIC* eic = &jf->elemICs[in.imm];
          VItem vval = isSet ? vst.back() : VItem{};
          if (isSet)
            vst.pop_back();
          VItem vidx = vst.back();
          vst.pop_back();
          u8 rawTa = vst.back().taK;
          int taSrc = vst.back().taSrcLoc;
          bool provenTa = (rawTa & 0x80) != 0 && (rawTa & 0x7f) <= TA_U8;
          u8 hintTa = rawTa & 0x7f;
          u32 k = hintTa <= TA_U8 ? (u32)hintTa : eic->kind;
          Inst* obj = asBoxed(cur, vst.back());
          if (k == TA_F64 || k == TA_I32 || k == TA_U8) {
            Block *bF = f->newBlock(nullptr), *bS = f->newBlock(nullptr), *bM = f->newBlock(nullptr);
            Block* b2 = cur;
            bool idxRawInt = (vidx.kind == VK_INT || vidx.kind == VK_INT_UNDEF);
            bool valRawInt = (vval.kind == VK_INT || vval.kind == VK_INT_UNDEF);
            Inst* g1 = provenTa ? nullptr : tagEq(f, cur, obj, TAG_TYPED);
            if (!idxRawInt && vidx.kind != VK_NUM)
              g1 = g1 ? bin(f, cur, Op::And, IT_W, g1, isNumIR(f, cur, vidx.val)) : isNumIR(f, cur, vidx.val);
            if (isSet && vval.kind != VK_NUM && vval.kind != VK_INT) {
              // For TA_I32/TA_U8, (i32)JS_UNDEF == 0 == ToInt32(undefined), so VK_INT_UNDEF needs NO guard!
              if (!(valRawInt && (k == TA_I32 || k == TA_U8))) {
                Inst* vc = isNumChk(cur, vval);
                g1 = g1 ? bin(f, cur, Op::And, IT_W, g1, vc) : vc;
              }
            }
            if (g1) {
              b2 = f->newBlock(nullptr);
              condBr(f, cur, g1, b2, bS, 999);
            }
            Inst* p = (provenTa && taSrc >= 0) ? nullptr : ptrOf(f, b2, obj);
            Inst* ii = idxRawInt ? vidx.val : fToI(f, b2, asF64(b2, vidx));
            Inst* len = (provenTa && taSrc >= 0)
                            ? ld(f, b2, taLenSlots[(u32)taSrc], IT_W, 8, false, TC_LOCAL_W)
                            : ld(f, b2, bin(f, b2, Op::Add, IT_W, p, kW(f, b2, (i64)offsetof(JSTypedArray, len))), IT_W, 4, false, TC_RO);
            Inst* g2 = bin(f, b2, Op::LtU, IT_W, ii, len);
            if (!provenTa)
              g2 = bin(f, b2, Op::And, IT_W, bin(f, b2, Op::Eq, IT_W, ld(f, b2, p, IT_W, 4, false, TC_RO), kW(f, b2, k)), g2);
            condBr(f, b2, g2, bF, bS, 999);
            Inst* dp = (provenTa && taSrc >= 0)
                           ? ld(f, bF, taDataSlots[(u32)taSrc], IT_W, 8, false, TC_LOCAL_W)
                           : ld(f, bF, bin(f, bF, Op::Add, IT_W, p, kW(f, bF, (i64)offsetof(JSTypedArray, data))), IT_W, 8, false, TC_RO);
            Inst* off = k == TA_U8 ? ii : bin(f, bF, Op::Shl, IT_W, ii, kW(f, bF, k == TA_F64 ? 3 : 2));
            Inst* addr = bin(f, bF, Op::Add, IT_W, dp, off);
            bool retRawTaInt = (!isSet && provenTa && (k == TA_I32 || k == TA_U8) && (idxRawInt || vidx.kind == VK_NUM));
            Inst* rF = nullptr;
            if (isSet) {
              if (k == TA_F64)
                st(f, bF, addr, asF64(bF, vval), 8, TC_TA_DATA);
              else if (k == TA_I32)
                st(f, bF, addr, valRawInt ? vval.val : fToI(f, bF, asF64(bF, vval)), 4, TC_TA_DATA);
              else
                st(f, bF, addr, valRawInt ? vval.val : fToI(f, bF, asF64(bF, vval)), 1, TC_TA_DATA);
            } else if (retRawTaInt) {
              rF = k == TA_I32 ? ld(f, bF, addr, IT_W, 4, true, TC_TA_DATA)
                               : ld(f, bF, addr, IT_W, 1, false, TC_TA_DATA);
            } else {
              Inst* fv = k == TA_F64   ? ld(f, bF, addr, IT_F64, 8, false, TC_TA_DATA)
                         : k == TA_I32 ? iToF(f, bF, ld(f, bF, addr, IT_W, 4, true, TC_TA_DATA))
                                       : iToF(f, bF, ld(f, bF, addr, IT_W, 1, false, TC_TA_DATA));
              rF = un(f, bF, Op::Bitcast, IT_W, fv);
            }
            irEmitBr(f, bF, bM, IRFunc::zeroLoc);
            Inst* rS = isSet ? callH(f, bS, h[H_SETE], {rtA, obj, asBoxed(bS, vidx), asBoxed(bS, vval), kW(f, bS, (i64)(uintptr_t)eic)})
                             : callH(f, bS, h[H_GETE], {rtA, obj, asBoxed(bS, vidx), kW(f, bS, (i64)(uintptr_t)eic)});
            if (retRawTaInt) {
              Inst* si = fToI(f, bS, un(f, bS, Op::Bitcast, IT_F64, rS));
              rS = f->emitEnd(bS, Op::Select, IT_W, IRFunc::zeroLoc, isNumIR(f, bS, rS), si, kW(f, bS, (i64)JS_UNDEF));
            }
            irEmitBr(f, bS, bM, IRFunc::zeroLoc);
            cur = bM;
            if (!isSet) {
              Inst* phi = f->emitEnd(bM, Op::Phi, IT_W);
              addArg(phi, rF);
              addArg(phi, rS);
              vst.back() = {phi, retRawTaInt ? VK_INT_UNDEF : VK_ANY};
            } else
              vst.back() = vval;
          } else if (k == EK_ARR || k == IC_UNINIT) {
            bool idxRawInt = (vidx.kind == VK_INT || vidx.kind == VK_INT_UNDEF);
            Inst* g1 = (idxRawInt || vidx.kind == VK_NUM) ? tagEq(f, cur, obj, TAG_ARR)
                                                          : bin(f, cur, Op::And, IT_W, tagEq(f, cur, obj, TAG_ARR), isNumIR(f, cur, vidx.val));
            Block *b2 = f->newBlock(nullptr), *bF = f->newBlock(nullptr), *bS = f->newBlock(nullptr), *bM = f->newBlock(nullptr);
            condBr(f, cur, g1, b2, bS, 999);
            Inst* p = ptrOf(f, b2, obj);
            Inst* ii = idxRawInt ? vidx.val : fToI(f, b2, asF64(b2, vidx));
            Inst* len = ld(f, b2, bin(f, b2, Op::Add, IT_W, p, kW(f, b2, (i64)offsetof(JSArray, len))), IT_W, 4, false, TC_ARR_HDR);
            condBr(f, b2, bin(f, b2, Op::LtU, IT_W, ii, len), bF, bS, 999);
            Inst* dp = ld(f, bF, p, IT_W, 8, false, TC_ARR_HDR);
            Inst* addr = bin(f, bF, Op::Add, IT_W, dp, bin(f, bF, Op::Shl, IT_W, ii, kW(f, bF, 3)));
            Inst* rF = isSet ? (st(f, bF, addr, asBoxed(bF, vval), 8, TC_ARR_DATA), nullptr) : ld(f, bF, addr, IT_W, 8, false, TC_ARR_DATA);
            irEmitBr(f, bF, bM, IRFunc::zeroLoc);
            Inst* rS = isSet ? callH(f, bS, h[H_SETE], {rtA, obj, asBoxed(bS, vidx), asBoxed(bS, vval), kW(f, bS, (i64)(uintptr_t)eic)})
                             : callH(f, bS, h[H_GETE], {rtA, obj, asBoxed(bS, vidx), kW(f, bS, (i64)(uintptr_t)eic)});
            irEmitBr(f, bS, bM, IRFunc::zeroLoc);
            cur = bM;
            if (!isSet) {
              Inst* phi = f->emitEnd(bM, Op::Phi, IT_W);
              addArg(phi, rF);
              addArg(phi, rS);
              vst.back() = {phi, VK_ANY};
            } else
              vst.back() = vval;
          } else if (isSet) {
            callH(f, cur, h[H_SETE], {rtA, obj, asBoxed(cur, vidx), asBoxed(cur, vval), kW(f, cur, (i64)(uintptr_t)eic)});
            vst.back() = vval;
          } else {
            vst.back() = {callH(f, cur, h[H_GETE], {rtA, obj, asBoxed(cur, vidx), kW(f, cur, (i64)(uintptr_t)eic)}), VK_ANY};
          }
          break;
        }
        case BcOp::DelElem: {
          Inst* i = asBoxed(cur, vst.back());
          vst.pop_back();
          vst.back() = {callH(f, cur, h[H_DELE], {rtA, asBoxed(cur, vst.back()), i}), VK_BOOL};
          break;
        }
        case BcOp::GetSuperProp:
          vst.push_back({callH(f, cur, h[H_GETSUP], {rtA, clA, kW(f, cur, in.imm)}), VK_ANY});
          break;
        case BcOp::NewObj: {
          const auto& props = jf->objLits[in.imm];
          u32 cnt = (u32)props.size();
          if (cnt <= INLINE_SLOTS) {
            u32 sid = 0;
            for (u32 pid : props)
              sid = rt.transitionShape(sid, pid);
            std::vector<VItem> vals(cnt);
            for (u32 i = 0; i < cnt; i++)
              vals[i] = vst[vst.size() - cnt + i];
            Inst* bumpAddr = kW(f, cur, (i64)(uintptr_t)&rt.objBump);
            Inst* oPtr = ld(f, cur, bumpAddr, IT_W, 8, false, TC_BUMP);
            Inst* oEnd = ld(f, cur, kW(f, cur, (i64)(uintptr_t)&rt.objEnd), IT_W, 8, false, TC_BUMP);
            Inst* ok = bin(f, cur, Op::LtU, IT_W, oPtr, oEnd);
            u64 nnMask = rt.shapes[sid].nonNumMask;
            for (u32 i = 0; i < cnt; i++)
              if (i < 64 && !(nnMask & (1ULL << i)) && vals[i].kind != VK_NUM && vals[i].kind != VK_INT)
                ok = bin(f, cur, Op::And, IT_W, ok, isNumChk(cur, vals[i]));
            Block *bF = f->newBlock(nullptr), *bS = f->newBlock(nullptr), *bM = f->newBlock(nullptr);
            condBr(f, cur, ok, bF, bS, 999);
            st(f, bF, bumpAddr, bin(f, bF, Op::Add, IT_W, oPtr, kW(f, bF, (i64)sizeof(JSObject))), 8, TC_BUMP);
            st(f, bF, oPtr, kW(f, bF, sid), 4, TC_OBJ_SHAPE);
            st(f, bF, bin(f, bF, Op::Add, IT_W, oPtr, kW(f, bF, (i64)offsetof(JSObject, cap))), kW(f, bF, INLINE_SLOTS), 4, TC_OBJ_SLOTS_PTR);
            Inst* inlBase = bin(f, bF, Op::Add, IT_W, oPtr, kW(f, bF, (i64)offsetof(JSObject, inlineSlots)));
            st(f, bF, bin(f, bF, Op::Add, IT_W, oPtr, kW(f, bF, (i64)offsetof(JSObject, slots))), inlBase, 8, TC_OBJ_SLOTS_PTR);
            st(f, bF, bin(f, bF, Op::Add, IT_W, oPtr, kW(f, bF, (i64)offsetof(JSObject, proto))), kW(f, bF, (i64)(uintptr_t)rt.objProto), 8, TC_OBJ_PROTO);
            st(f, bF, bin(f, bF, Op::Add, IT_W, oPtr, kW(f, bF, (i64)offsetof(JSObject, flags))), kW(f, bF, GC_LIVE), 4, TC_OBJ_FLAGS);
            for (u32 i = 0; i < cnt; i++)
              st(f, bF, bin(f, bF, Op::Add, IT_W, inlBase, kW(f, bF, (i64)i * 8)), asBoxed(bF, vals[i]), 8, TC_OBJ_SLOT);
            Inst* rF = bin(f, bF, Op::Or, IT_W, oPtr, kW(f, bF, (i64)TAG_OBJ));
            irEmitBr(f, bF, bM, IRFunc::zeroLoc);
            spillTo(bS, cnt);
            flushRoots(bS, vst.size() - cnt);
            Inst* rS = callH(f, bS, h[H_NEWO], {rtA, kW(f, bS, (i64)(uintptr_t)jf), kW(f, bS, in.imm), argBuf});
            irEmitBr(f, bS, bM, IRFunc::zeroLoc);
            cur = bM;
            Inst* phi = f->emitEnd(bM, Op::Phi, IT_W);
            addArg(phi, rF);
            addArg(phi, rS);
            vst.resize(vst.size() - cnt);
            vst.push_back({phi, VK_ANY});
          } else {
            spillTo(cur, cnt);
            vst.resize(vst.size() - cnt);
            flushRoots(cur, vst.size());
            vst.push_back({callH(f, cur, h[H_NEWO], {rtA, kW(f, cur, (i64)(uintptr_t)jf), kW(f, cur, in.imm), argBuf}), VK_ANY});
          }
          break;
        }
        case BcOp::NewArr: {
          spillTo(cur, in.imm);
          vst.resize(vst.size() - in.imm);
          flushRoots(cur, vst.size());
          vst.push_back({callH(f, cur, h[H_NEWA], {rtA, kW(f, cur, in.imm), argBuf}), VK_ANY});
          break;
        }
        case BcOp::NewTyped:
          flushRoots(cur, vst.size() - 1);
          vst.back() = {callH(f, cur, h[H_NEWT], {rtA, kW(f, cur, in.imm), asBoxed(cur, vst.back())}), VK_ANY, in.imm <= TA_U8 ? (u8)(0x80 | in.imm) : (u8)0x7f};
          break;
        case BcOp::Closure: {
          flushRoots(cur, vst.size());
          for (u32 i = 0; i < jf->nlocals; i++)
            if (!numLoc[i] && intLoc[i] == IL_NONE)
              st(f, cur, bin(f, cur, Op::Add, IT_W, rootBufSlot, kW(f, cur, (i64)i * 8)), ld(f, cur, localPtrs[i], IT_W, 8, false, TC_LOCAL_W), 8, TC_GC_STATE);
          vst.push_back({callH(f, cur, h[H_CLOSURE], {rtA, clA, kW(f, cur, (i64)(uintptr_t)jf->subProtos[in.imm]), rootBufSlot}), VK_ANY});
          break;
        }
        case BcOp::SetClassProto: {
          Inst* base = asBoxed(cur, vst.back());
          vst.pop_back();
          Inst* ctor = asBoxed(cur, vst.back());
          flushRoots(cur, vst.size() - 1);
          vst.back() = {callH(f, cur, h[H_SETCLS], {rtA, ctor, base}), VK_ANY};
          break;
        }
        case BcOp::ArrPush: {
          Inst* v = asBoxed(cur, vst.back());
          vst.pop_back();
          vst.back() = {callH(f, cur, h[H_PUSH], {rtA, asBoxed(cur, vst.back()), v}), VK_ANY};
          break;
        }
        case BcOp::Math:
          if (in.imm <= M_CLZ32) {
            vst.back() = {emitMathF64(f, cur, in.imm, asF64(cur, vst.back())), VK_NUM};
          } else {
            Inst* b = asF64(cur, vst.back());
            vst.pop_back();
            vst.back() = {emitMathF64(f, cur, in.imm, asF64(cur, vst.back()), b), VK_NUM};
          }
          break;
        case BcOp::GetKeys:
          flushRoots(cur, vst.size());
          vst.back() = {callH(f, cur, h[H_KEYS], {rtA, asBoxed(cur, vst.back())}), VK_ANY};
          break;
        case BcOp::IterStart:
          flushRoots(cur, vst.size());
          vst.back() = {callH(f, cur, h[H_ITERSTART], {rtA, asBoxed(cur, vst.back())}), VK_ANY};
          break;
        case BcOp::IterLen:
          vst.back() = {un(f, cur, Op::Bitcast, IT_F64, callH(f, cur, h[H_ITERLEN], {asBoxed(cur, vst.back())})), VK_NUM};
          break;
        case BcOp::GetIter:
          flushRoots(cur, vst.size());
          vst.back() = {callH(f, cur, h[H_GETITER], {rtA, asBoxed(cur, vst.back())}), VK_ANY};
          break;
        case BcOp::SliceRest:
          flushRoots(cur, vst.size());
          vst.back() = {callH(f, cur, h[H_SLICEREST], {rtA, asBoxed(cur, vst.back()), kW(f, cur, in.imm)}), VK_ANY};
          break;
        case BcOp::ObjRest:
          flushRoots(cur, vst.size());
          vst.back() = {callH(f, cur, h[H_OBJREST], {rtA, asBoxed(cur, vst.back()), kW(f, cur, (i64)(uintptr_t)jf), kW(f, cur, in.imm)}), VK_ANY};
          break;
        case BcOp::CopyProps: {
          Inst* src = asBoxed(cur, vst.back());
          vst.pop_back();
          flushRoots(cur, vst.size());
          vst.back() = {callH(f, cur, h[H_COPYPROPS], {rtA, asBoxed(cur, vst.back()), src}), VK_ANY};
          break;
        }
        case BcOp::DefAccessor: {
          Inst* fn = asBoxed(cur, vst.back());
          vst.pop_back();
          flushRoots(cur, vst.size());
          vst.back() = {callH(f, cur, h[H_DEFACC], {rtA, asBoxed(cur, vst.back()), kW(f, cur, in.imm), fn, kW(f, cur, in.aux)}), VK_ANY};
          break;
        }
        case BcOp::NewRegex:
          flushRoots(cur, vst.size());
          vst.push_back({callH(f, cur, h[H_NEWREGEX], {rtA, kW(f, cur, (i64)(uintptr_t)jf), kW(f, cur, in.imm)}), VK_ANY});
          break;
        case BcOp::ToStr:
          flushRoots(cur, vst.size());
          vst.back() = {callH(f, cur, h[H_TOSTR], {rtA, asBoxed(cur, vst.back())}), VK_ANY};
          break;
        case BcOp::Concat: {
          spillTo(cur, in.imm);
          vst.resize(vst.size() - in.imm);
          flushRoots(cur, vst.size());
          vst.push_back({callH(f, cur, h[H_CONCAT], {rtA, kW(f, cur, in.imm), argBuf}), VK_ANY});
          break;
        }
        // 4-entry polymorphic CallIC with single-compare closure check & direct fixed-arity batch Op::Call!
        case BcOp::CallVal:
        case BcOp::CallMethod: {
          bool isMeth = (in.op == BcOp::CallMethod);
          u32 argc = in.aux;
          CallIC* ic = &jf->callICs[in.imm];
          std::vector<Inst*> args(argc);
          for (u32 k = 0; k < argc; k++)
            args[k] = asBoxed(cur, vst[vst.size() - argc + k]);
          Inst* callee = asBoxed(cur, vst[vst.size() - argc - 1]);
          Inst* tv = isMeth ? asBoxed(cur, vst[vst.size() - argc - 2]) : kW(f, cur, (i64)JS_UNDEF);
          size_t baseKeep = vst.size() - argc - (isMeth ? 2 : 1);

          // Collect dispatchable IC targets (in-batch fixed-arity or external JIT entry)
          struct DispTgt {
            JSVal clVal;
            JSClosure* cl;
            const BatchEntry* be;
            u32 extIdx;
          };
          std::vector<DispTgt> tgts;
          if (!ic->mega) {
            for (u8 i = 0; i < ic->count; i++) {
              JSVal t = ic->targets[i];
              if (!isTag(t, TAG_FUNC))
                continue;
              JSClosure* tcl = asPtr<JSClosure>(t);
              if (!tcl->proto)
                continue;
              auto bit = batchMap.find(tcl->proto);
              auto eit = extJitSyms.find(tcl->proto);
              if (bit != batchMap.end() && bit->second.fastIdx != UINT32_MAX)
                tgts.push_back({t, tcl, &bit->second, 0});
              else if (eit != extJitSyms.end())
                tgts.push_back({t, tcl, nullptr, eit->second});
            }
          }

          if (!tgts.empty()) {
            Block *bSlow = f->newBlock(nullptr), *bM = f->newBlock(nullptr);
            Block* cBlk = cur;
            std::vector<Inst*> phiVals;
            for (size_t i = 0; i < tgts.size(); i++) {
              const DispTgt& dt = tgts[i];
              JSProto* tp = dt.cl->proto;
              Block* hit = f->newBlock(nullptr);
              Block* miss = (i + 1 < tgts.size()) ? f->newBlock(nullptr) : bSlow;
              bool singleCl = (tp->upvalDescs.empty() && tp->singleClosure == dt.cl);
              Inst* clPtr = nullptr;
              if (singleCl) {
                // Single-compare closure check for upvalue-free methods/functions!
                condBr(f, cBlk, bin(f, cBlk, Op::Eq, IT_W, callee, kW(f, cBlk, (i64)dt.clVal)), hit, miss,
                       (i + 1 < tgts.size()) ? 500 : 999);
                clPtr = kW(f, hit, (i64)(uintptr_t)dt.cl);
              } else {
                Block* chkP = f->newBlock(nullptr);
                condBr(f, cBlk, tagEq(f, cBlk, callee, TAG_FUNC), chkP, miss, 999);
                Inst* cp = ptrOf(f, chkP, callee);
                Inst* pr = ld(f, chkP, cp, IT_W, 8, false, TC_INT + 3);
                condBr(f, chkP, bin(f, chkP, Op::Eq, IT_W, pr, kW(f, chkP, (i64)(uintptr_t)tp)), hit, miss,
                       (i + 1 < tgts.size()) ? 500 : 999);
                clPtr = cp;
              }
              bool allArgsNum = !isMeth && numFuncs.count(tp) && tp->nparams == argc;
              if (allArgsNum)
                for (u32 k = 0; k < argc; k++)
                  if (vst[vst.size() - argc + k].kind != VK_NUM && vst[vst.size() - argc + k].kind != VK_INT)
                    allArgsNum = false;
              if (allArgsNum) {
                std::vector<Inst*> ca;
                for (u32 k = 0; k < argc; k++)
                  ca.push_back(asF64(hit, vst[vst.size() - argc + k]));
                Inst* c = f->emitEnd(hit, Op::Call, IT_F64);
                c->imm = numFuncs.at(tp);
                for (Inst* a : ca)
                  addArg(c, a);
                phiVals.push_back(un(f, hit, Op::Bitcast, IT_W, c));
              } else if (canPeelSelf && !isMeth && tp == jf && dt.be && dt.be->fixedArity && !dt.be->hasOsrParam) {
                // Direct 1-level inline self-recursion expansion inside the same IRFunc (bypasses SCC limit!)
                std::vector<Inst*> inArgs(tp->nparams);
                for (u32 k = 0; k < tp->nparams; k++)
                  inArgs[k] = (k < argc) ? args[k] : kW(f, hit, (i64)JS_UNDEF);
                std::vector<Inst*> extraRoots;
                if (needsFastGc) {
                  for (u32 li = 0; li < jf->nlocals; li++)
                    if (!numLoc[li] && intLoc[li] == IL_NONE)
                      extraRoots.push_back(localPtrs[li]);
                  for (size_t si = 0; si < baseKeep; si++) {
                    if (vst[si].kind != VK_ANY)
                      continue;
                    if (vst[si].val->op == Op::Const) {
                      JSVal cv = (JSVal)vst[si].val->imm;
                      if (cv < TAG_OBJ || (isTag(cv, TAG_FUNC) && asPtr<JSClosure>(cv)->proto &&
                                           asPtr<JSClosure>(cv)->proto->singleClosure == asPtr<JSClosure>(cv)))
                        continue;
                    }
                    st(f, hit, stackPtrs[si], vst[si].val, 8, TC_LOCAL_W);
                    extraRoots.push_back(stackPtrs[si]);
                  }
                }
                Inst* retSlot = mkSlot(8);
                Block* inlDone = f->newBlock(nullptr);
                InlineSelfCtx ctx{hit, slotB, rtA, clPtr, tv, argBuf, gcFrameSlot, rootBufSlot, clValRoot,
                                  &inArgs, &extraRoots, inlDone, retSlot};
                lowerFunc(jf, f, true, needsFastGc, UINT32_MAX, false, &ctx);
                phiVals.push_back(ld(f, inlDone, retSlot, IT_W, 8, false, TC_LOCAL_W));
                irEmitBr(f, inlDone, bM, IRFunc::zeroLoc);
                cBlk = miss;
                continue;
              } else if (dt.be && dt.be->fixedArity) {
                if (dt.be->canAlloc)
                  flushRoots(hit, vst.size());
                std::vector<Inst*> ca = {rtA, clPtr, tv};
                for (u32 k = 0; k < tp->nparams; k++)
                  ca.push_back(k < argc ? args[k] : kW(f, hit, (i64)JS_UNDEF));
                if (dt.be->hasOsrParam)
                  ca.push_back(kW(f, hit, 0));
                Inst* c = f->emitEnd(hit, Op::Call, IT_W);
                c->imm = dt.be->fastIdx;
                for (Inst* a : ca)
                  addArg(c, a);
                phiVals.push_back(c);
              } else if (!dt.be && tp->jitFast && tp->jitFastFixed) {
                if (tp->jitCanAlloc)
                  flushRoots(hit, vst.size());
                std::vector<Inst*> ca = {rtA, clPtr, tv};
                for (u32 k = 0; k < tp->nparams; k++)
                  ca.push_back(k < argc ? args[k] : kW(f, hit, (i64)JS_UNDEF));
                Inst* c = f->emitEnd(hit, Op::Call, IT_W);
                c->imm = dt.extIdx;
                for (Inst* a : ca)
                  addArg(c, a);
                phiVals.push_back(c);
              } else {
                u32 idx = dt.be ? dt.be->fastIdx : dt.extIdx;
                if (dt.be ? dt.be->canAlloc : tp->jitCanAlloc)
                  flushRoots(hit, vst.size());
                for (u32 k = 0; k < argc; k++)
                  st(f, hit, bin(f, hit, Op::Add, IT_W, argBuf, kW(f, hit, (i64)k * 8)), args[k]);
                if (dt.be && dt.be->hasOsrParam)
                  phiVals.push_back(callH(f, hit, idx, {rtA, clPtr, tv, argBuf, kW(f, hit, argc), kW(f, hit, 0)}));
                else
                  phiVals.push_back(callH(f, hit, idx, {rtA, clPtr, tv, argBuf, kW(f, hit, argc)}));
              }
              irEmitBr(f, hit, bM, IRFunc::zeroLoc);
              cBlk = miss;
            }
            for (u32 k = 0; k < argc; k++)
              st(f, bSlow, bin(f, bSlow, Op::Add, IT_W, argBuf, kW(f, bSlow, (i64)k * 8)), args[k]);
            phiVals.push_back(callColdAlloc(bSlow, vst.size(), h[H_CALLV], {rtA, callee, tv, kW(f, bSlow, argc), argBuf, kW(f, bSlow, (i64)(uintptr_t)ic)}));
            irEmitBr(f, bSlow, bM, IRFunc::zeroLoc);
            cur = bM;
            Inst* phi = f->emitEnd(bM, Op::Phi, IT_W);
            for (Inst* v : phiVals)
              addArg(phi, v);
            vst.resize(baseKeep);
            vst.push_back({phi, false});
          } else {
            for (u32 k = 0; k < argc; k++)
              st(f, cur, bin(f, cur, Op::Add, IT_W, argBuf, kW(f, cur, (i64)k * 8)), args[k]);
            Inst* r = callColdAlloc(cur, vst.size(), h[H_CALLV], {rtA, callee, tv, kW(f, cur, argc), argBuf, kW(f, cur, (i64)(uintptr_t)ic)});
            vst.resize(baseKeep);
            vst.push_back({r, false});
          }
          break;
        }
        // Fast inline `new ClassName(args...)` with slab allocation + direct fixed-arity constructor inlining!
        case BcOp::Construct: {
          u32 argc = in.aux;
          CallIC* ic = &jf->callICs[in.imm];
          std::vector<Inst*> args(argc);
          for (u32 k = 0; k < argc; k++)
            args[k] = asBoxed(cur, vst[vst.size() - argc + k]);
          Inst* ctor = asBoxed(cur, vst[vst.size() - argc - 1]);
          size_t baseKeep = vst.size() - argc - 1;

          JSClosure* ccl = (!ic->mega && ic->count == 1 && isTag(ic->targets[0], TAG_FUNC)) ? asPtr<JSClosure>(ic->targets[0]) : nullptr;
          auto bit = (ccl && ccl->proto) ? batchMap.find(ccl->proto) : batchMap.end();
          JSObject* protoObj = nullptr;
          if (ccl && ccl->props && bit != batchMap.end() && bit->second.fastIdx != UINT32_MAX && bit->second.fixedArity &&
              ccl->proto->upvalDescs.empty() && ccl->proto->singleClosure == ccl) {
            JSVal pv = rt.getObjProp(ccl->props, rt.propPrototype);
            if (isTag(pv, TAG_OBJ)) {
              protoObj = asPtr<JSObject>(pv);
              ccl->props->flags |= OBJ_PROTO;
            }
          }
          if (protoObj) {
            // Detect pure inline field-initializing constructor (`this.f0 = arg0; ...; return undefined;`)
            // so bBump emits 7 straight-line bump + direct slot stores with ZERO shape/flags/tag checks!
            struct SimpleInitField {
              u32 slot = 0;
              int paramIdx = -1;  // >=0: param, -1: constVal
              JSVal constVal = JS_UNDEF;
            };
            std::vector<SimpleInitField> simpleFields;
            u32 simpleFinalSid = 0;
            bool isSimpleCtor = false;
            {
              const JSProto* cp = ccl->proto;
              const auto& cc = cp->code;
              u32 sid = 0;
              bool okC = !cp->hasTry && !cp->hasRest && !cp->hasLoops && cc.size() >= 2 &&
                         cc.back().op == BcOp::Ret && cc[cc.size() - 2].op == BcOp::PushVal &&
                         cp->vals[cc[cc.size() - 2].imm] == JS_UNDEF;
              size_t p = 0;
              while (okC && p + 4 <= cc.size() - 2) {
                if (cc[p].op != BcOp::PushThis || cc[p + 2].op != BcOp::SetProp || cc[p + 3].op != BcOp::Pop) {
                  okC = false;
                  break;
                }
                const PropIC& pic = cp->propICs[cc[p + 2].imm];
                if (pic.mega || pic.count != 1 || pic.entries[0].kind != PK_TRANS ||
                    pic.entries[0].shapeId != sid || rt.shapes[pic.entries[0].newShapeId].nslots > INLINE_SLOTS) {
                  okC = false;
                  break;
                }
                SimpleInitField sf;
                sf.slot = pic.entries[0].slot;
                if (cc[p + 1].op == BcOp::LoadLocal && cc[p + 1].imm < cp->nparams) {
                  sf.paramIdx = (int)cc[p + 1].imm;
                } else if (cc[p + 1].op == BcOp::PushNum) {
                  sf.constVal = fromNum(cp->nums[cc[p + 1].imm]);
                } else if (cc[p + 1].op == BcOp::PushVal) {
                  sf.constVal = cp->vals[cc[p + 1].imm];
                } else {
                  okC = false;
                  break;
                }
                sid = pic.entries[0].newShapeId;
                simpleFields.push_back(sf);
                p += 4;
              }
              if (okC && p == cc.size() - 2 && !simpleFields.empty()) {
                isSimpleCtor = true;
                simpleFinalSid = sid;
              }
            }

            u64 snapEpoch = rt.protoEpoch;
            Block *bF = f->newBlock(nullptr), *bS = f->newBlock(nullptr), *bM = f->newBlock(nullptr);
            Inst* ok = bin(f, cur, Op::And, IT_W,
                           bin(f, cur, Op::Eq, IT_W, ctor, kW(f, cur, (i64)ic->targets[0])),
                           bin(f, cur, Op::Eq, IT_W, ld(f, cur, kW(f, cur, (i64)(uintptr_t)&rt.protoEpoch), IT_W, 8, false, TC_EPOCH), kW(f, cur, (i64)snapEpoch)));
            if (isSimpleCtor) {
              u64 nnMask = rt.shapes[simpleFinalSid].nonNumMask;
              for (const auto& sf : simpleFields) {
                if (sf.slot < 64 && !(nnMask & (1ULL << sf.slot))) {
                  if (sf.paramIdx >= 0) {
                    if ((u32)sf.paramIdx < argc) {
                      const VItem& av = vst[vst.size() - argc + (u32)sf.paramIdx];
                      if (av.kind != VK_NUM && av.kind != VK_INT)
                        ok = bin(f, cur, Op::And, IT_W, ok, isNumChk(cur, av));
                    } else {
                      isSimpleCtor = false;  // missing arg -> JS_UNDEF would flip nonNumMask
                    }
                  } else if (!isNum(sf.constVal)) {
                    isSimpleCtor = false;
                  }
                }
              }
            }
            condBr(f, cur, ok, bF, bS, 999);
            // Inline 7-instruction bump-pointer allocation + direct field init or inlined constructor call!
            Inst* bumpAddr = kW(f, bF, (i64)(uintptr_t)&rt.objBump);
            Inst* oPtr = ld(f, bF, bumpAddr, IT_W, 8, false, TC_BUMP);
            Inst* oEnd = ld(f, bF, kW(f, bF, (i64)(uintptr_t)&rt.objEnd), IT_W, 8, false, TC_BUMP);
            Block *bBump = f->newBlock(nullptr), *bRefill = f->newBlock(nullptr);
            condBr(f, bF, bin(f, bF, Op::LtU, IT_W, oPtr, oEnd), bBump, bRefill, 999);
            auto emitCtorCall = [&](Block* blk, Inst* obj) -> Inst* {
              if (bit->second.canAlloc) {
                u32 r = fillRoots(blk, vst.size());
                st(f, blk, bin(f, blk, Op::Add, IT_W, rootBufSlot, kW(f, blk, (i64)r * 8)), obj, 8, TC_GC_STATE);
                st(f, blk, bin(f, blk, Op::Add, IT_W, gcFrameSlot, kW(f, blk, (i64)offsetof(GcFrame, nroots))), kW(f, blk, r + 1), 8, TC_GC_STATE);
              }
              std::vector<Inst*> ca = {rtA, kW(f, blk, (i64)(uintptr_t)ccl), obj};
              for (u32 k = 0; k < ccl->proto->nparams; k++)
                ca.push_back(k < argc ? args[k] : kW(f, blk, (i64)JS_UNDEF));
              if (bit->second.hasOsrParam)
                ca.push_back(kW(f, blk, 0));
              Inst* c = f->emitEnd(blk, Op::Call, IT_W);
              c->imm = bit->second.fastIdx;
              for (Inst* a : ca)
                addArg(c, a);
              Inst* rtTag = bin(f, blk, Op::And, IT_W, c, kW(f, blk, (i64)TAG_MASK));
              Inst* isObjRet = bin(f, blk, Op::And, IT_W,
                                   bin(f, blk, Op::LeU, IT_W, kW(f, blk, (i64)TAG_OBJ), rtTag),
                                   bin(f, blk, Op::Ne, IT_W, rtTag, kW(f, blk, (i64)TAG_STR)));
              return f->emitEnd(blk, Op::Select, IT_W, IRFunc::zeroLoc, isObjRet, c, obj);
            };
            st(f, bBump, bumpAddr, bin(f, bBump, Op::Add, IT_W, oPtr, kW(f, bBump, (i64)sizeof(JSObject))), 8, TC_BUMP);
            st(f, bBump, oPtr, kW(f, bBump, isSimpleCtor ? simpleFinalSid : 0), 4, TC_OBJ_SHAPE);
            st(f, bBump, bin(f, bBump, Op::Add, IT_W, oPtr, kW(f, bBump, (i64)offsetof(JSObject, cap))), kW(f, bBump, INLINE_SLOTS), 4, TC_OBJ_SLOTS_PTR);
            Inst* inlBase = bin(f, bBump, Op::Add, IT_W, oPtr, kW(f, bBump, (i64)offsetof(JSObject, inlineSlots)));
            st(f, bBump, bin(f, bBump, Op::Add, IT_W, oPtr, kW(f, bBump, (i64)offsetof(JSObject, slots))), inlBase, 8, TC_OBJ_SLOTS_PTR);
            st(f, bBump, bin(f, bBump, Op::Add, IT_W, oPtr, kW(f, bBump, (i64)offsetof(JSObject, proto))), kW(f, bBump, (i64)(uintptr_t)protoObj), 8, TC_OBJ_PROTO);
            st(f, bBump, bin(f, bBump, Op::Add, IT_W, oPtr, kW(f, bBump, (i64)offsetof(JSObject, flags))), kW(f, bBump, GC_LIVE), 4, TC_OBJ_FLAGS);
            Inst* objFast = bin(f, bBump, Op::Or, IT_W, oPtr, kW(f, bBump, (i64)TAG_OBJ));
            Inst* rFast = objFast;
            if (isSimpleCtor) {
              for (const auto& sf : simpleFields) {
                Inst* fv = sf.paramIdx >= 0 ? ((u32)sf.paramIdx < argc ? args[(u32)sf.paramIdx] : kW(f, bBump, (i64)JS_UNDEF))
                                            : kW(f, bBump, (i64)sf.constVal);
                st(f, bBump, bin(f, bBump, Op::Add, IT_W, inlBase, kW(f, bBump, (i64)sf.slot * 8)), fv, 8, TC_OBJ_SLOT);
              }
            } else {
              rFast = emitCtorCall(bBump, objFast);
            }
            irEmitBr(f, bBump, bM, IRFunc::zeroLoc);
            flushRoots(bRefill, vst.size());
            Inst* objSlow = callH(f, bRefill, h[H_NEWINST], {rtA, kW(f, bRefill, (i64)(uintptr_t)protoObj)});
            Inst* rRefill = emitCtorCall(bRefill, objSlow);
            irEmitBr(f, bRefill, bM, IRFunc::zeroLoc);
            for (u32 k = 0; k < argc; k++)
              st(f, bS, bin(f, bS, Op::Add, IT_W, argBuf, kW(f, bS, (i64)k * 8)), args[k], 8, TC_GC_STATE);
            Inst* rS = callColdAlloc(bS, vst.size(), h[H_CONSTRUCT], {rtA, ctor, kW(f, bS, argc), argBuf, kW(f, bS, (i64)(uintptr_t)ic)});
            irEmitBr(f, bS, bM, IRFunc::zeroLoc);
            cur = bM;
            Inst* phi = f->emitEnd(bM, Op::Phi, IT_W);
            addArg(phi, rFast);
            addArg(phi, rRefill);
            addArg(phi, rS);
            vst.resize(baseKeep);
            vst.push_back({phi, false});
          } else {
            for (u32 k = 0; k < argc; k++)
              st(f, cur, bin(f, cur, Op::Add, IT_W, argBuf, kW(f, cur, (i64)k * 8)), args[k]);
            Inst* r = callColdAlloc(cur, vst.size(), h[H_CONSTRUCT], {rtA, ctor, kW(f, cur, argc), argBuf, kW(f, cur, (i64)(uintptr_t)ic)});
            vst.resize(baseKeep);
            vst.push_back({r, false});
          }
          break;
        }
        case BcOp::CallSuper: {
          spillTo(cur, in.imm);
          vst.resize(vst.size() - in.imm);
          flushRoots(cur, vst.size());
          vst.push_back({callH(f, cur, h[H_CALLSUP], {rtA, clA, thisA, kW(f, cur, in.imm), argBuf}), false});
          break;
        }
        case BcOp::CallSpread: {
          Inst* argArr = asBoxed(cur, vst.back());
          vst.pop_back();
          Inst* tv = asBoxed(cur, vst.back());
          vst.pop_back();
          if (in.imm == 3) {
            flushRoots(cur, vst.size());
            Inst* superCtor = ld(f, cur, bin(f, cur, Op::Add, IT_W, clA, kW(f, cur, (i64)offsetof(JSClosure, superCtor))), IT_W, 8, false, TC_INT + 3);
            vst.push_back({callH(f, cur, h[H_CALLSPR], {rtA, kW(f, cur, 1), superCtor, tv, argArr}), VK_ANY});
          } else {
            Inst* callee = asBoxed(cur, vst.back());
            vst.pop_back();
            flushRoots(cur, vst.size());
            vst.push_back({callH(f, cur, h[H_CALLSPR], {rtA, kW(f, cur, in.imm), callee, tv, argArr}), VK_ANY});
          }
          break;
        }
        case BcOp::CollectRest:
          if (!fixedArity && osrPc == UINT32_MAX) {
            flushRoots(cur, vst.size());
            st(f, cur, localPtrs[in.aux], callH(f, cur, h[H_REST], {rtA, argsA, argcA, kW(f, cur, in.imm)}), 8, TC_INT + 3);
          }
          break;
        case BcOp::Jmp:
          flushVst();
          irEmitBr(f, cur, tgtFor(pc, in.imm), IRFunc::zeroLoc);
          term = true;
          break;
        case BcOp::JmpFalse:
        case BcOp::JmpTrue: {
          auto cv = vst.back();
          vst.pop_back();
          Inst* cond = cv.rawCond ? cv.rawCond
                       : cv.kind == VK_INT
                           ? bin(f, cur, Op::Ne, IT_W, cv.val, kW(f, cur, 0))
                       : cv.kind == VK_INT_UNDEF
                           ? bin(f, cur, Op::And, IT_W, bin(f, cur, Op::Ne, IT_W, cv.val, kW(f, cur, 0)),
                                 bin(f, cur, Op::Ne, IT_W, cv.val, kW(f, cur, (i64)JS_UNDEF)))
                       : cv.kind == VK_NUM
                           ? bin(f, cur, Op::Or, IT_W, bin(f, cur, Op::FLt, IT_W, cv.val, kF(f, cur, 0.0)), bin(f, cur, Op::FLt, IT_W, kF(f, cur, 0.0), cv.val))
                           : emitTruthy(f, cur, cv.val, cv.kind == VK_BOOL);
          flushVst();
          Block *bT = tgtFor(pc, in.op == BcOp::JmpTrue ? in.imm : pc + 1),
                *bF = tgtFor(pc, in.op == BcOp::JmpTrue ? pc + 1 : in.imm);
          if (bT == bF)
            irEmitBr(f, cur, bT, IRFunc::zeroLoc);
          else
            condBr(f, cur, cond, bT, bF, (in.op == BcOp::JmpTrue && in.imm < pc) ? 950 : 0);
          term = true;
          break;
        }
        case BcOp::JmpNotNullish: {
          auto cv = vst.back();
          vst.pop_back();
          if (cv.kind == VK_NUM || cv.kind == VK_INT) {
            flushVst();
            irEmitBr(f, cur, tgtFor(pc, in.imm), IRFunc::zeroLoc);
            term = true;
            break;
          }
          Inst* v = cv.val;
          Inst* notN = cv.kind == VK_INT_UNDEF
                           ? bin(f, cur, Op::Ne, IT_W, v, kW(f, cur, (i64)JS_UNDEF))
                           : bin(f, cur, Op::And, IT_W, bin(f, cur, Op::Ne, IT_W, v, kW(f, cur, (i64)JS_UNDEF)),
                                 bin(f, cur, Op::Ne, IT_W, v, kW(f, cur, (i64)JS_NULL)));
          flushVst();
          Block *bT = tgtFor(pc, in.imm), *bF = tgtFor(pc, pc + 1);
          if (bT == bF)
            irEmitBr(f, cur, bT, IRFunc::zeroLoc);
          else
            condBr(f, cur, notN, bT, bF);
          term = true;
          break;
        }
        case BcOp::Throw:
          callH(f, cur, h[H_THROW], {rtA, asBoxed(cur, vst.back())});
          emitRet(cur, kW(f, cur, (i64)JS_UNDEF));
          term = true;
          break;
        case BcOp::Ret:
          emitRet(cur, asBoxed(cur, vst.back()));
          term = true;
          break;
        case BcOp::PushTry:
        case BcOp::PopTry:
        case BcOp::GetThrown:
        case BcOp::Await:
        case BcOp::Yield:
          break;
        }
      }
      if (!term) {
        if (pc < n && bbAt[pc]) {
          flushVst();
          irEmitBr(f, cur, tgtFor(pc - 1, pc), IRFunc::zeroLoc);
        } else {
          emitRet(cur, kW(f, cur, (i64)JS_UNDEF));
        }
      }
    }
  }

  static void emitFixedWrapper(IRFunc* f, JSProto* jf, u32 fastIdx, bool hasOsrParam = false) {
    Block* cur = f->newBlock(nullptr);
    Inst* rtA = f->emitEnd(cur, Op::Arg, IT_W);
    rtA->imm = 0;
    Inst* clA = f->emitEnd(cur, Op::Arg, IT_W);
    clA->imm = 1;
    Inst* thA = f->emitEnd(cur, Op::Arg, IT_W);
    thA->imm = 2;
    Inst* argsA = f->emitEnd(cur, Op::Arg, IT_W);
    argsA->imm = 3;
    Inst* argcA = f->emitEnd(cur, Op::Arg, IT_W);
    argcA->imm = 4;
    std::vector<Inst*> ps(jf->nparams);
    for (u32 p = 0; p < jf->nparams; p++) {
      u32 s = f->slots.n;
      f->slots.push(Slot{8, 8});
      ps[p] = f->emitEnd(cur, Op::Slot, IT_W);
      ps[p]->imm = s;
      st(f, cur, ps[p], kW(f, cur, (i64)JS_UNDEF));
    }
    for (u32 p = 0; p < jf->nparams; p++) {
      Block *lb = f->newBlock(nullptr), *nb = f->newBlock(nullptr);
      condBr(f, cur, bin(f, cur, Op::LtU, IT_W, kW(f, cur, p), argcA), lb, nb, 999);
      st(f, lb, ps[p], ld(f, lb, bin(f, lb, Op::Add, IT_W, argsA, kW(f, lb, (i64)p * 8))));
      irEmitBr(f, lb, nb, IRFunc::zeroLoc);
      cur = nb;
    }
    std::vector<Inst*> ca = {rtA, clA, thA};
    for (u32 p = 0; p < jf->nparams; p++)
      ca.push_back(ld(f, cur, ps[p]));
    if (hasOsrParam)
      ca.push_back(kW(f, cur, 0));
    Inst* c = f->emitEnd(cur, Op::Call, IT_W);
    c->imm = fastIdx;
    for (Inst* a : ca)
      addArg(c, a);
    f->emitEnd(cur, Op::Ret, IT_VOID, IRFunc::zeroLoc, c);
  }

  static void emitOsrWrapper(IRFunc* f, JSProto* jf, u32 fastIdx, bool fixedArity) {
    Block* cur = f->newBlock(nullptr);
    Inst* rtA = f->emitEnd(cur, Op::Arg, IT_W);
    rtA->imm = 0;
    Inst* clA = f->emitEnd(cur, Op::Arg, IT_W);
    clA->imm = 1;
    Inst* thA = f->emitEnd(cur, Op::Arg, IT_W);
    thA->imm = 2;
    Inst* locA = f->emitEnd(cur, Op::Arg, IT_W);
    locA->imm = 3;
    std::vector<Inst*> ca = {rtA, clA, thA};
    if (fixedArity) {
      for (u32 p = 0; p < jf->nparams; p++)
        ca.push_back(kW(f, cur, (i64)JS_UNDEF));
    } else {
      ca.push_back(kW(f, cur, 0));
      ca.push_back(kW(f, cur, 0));
    }
    ca.push_back(locA);
    Inst* c = f->emitEnd(cur, Op::Call, IT_W);
    c->imm = fastIdx;
    for (Inst* a : ca)
      addArg(c, a);
    f->emitEnd(cur, Op::Ret, IT_VOID, IRFunc::zeroLoc, c);
  }
};

bool JSRuntime::jitCompileBatch(JSProto* root, u32 osrPc) {
  if (root->hasTry || root->isAsync || root->isGen)
    return false;
  if (osrPc == UINT32_MAX)
    root->jitTried = true;
  const char* host = hostTarget();
  Target* T = host ? targetByName(host) : nullptr;
  if (!T)
    return false;
  enableHostExts(*T, true);
#if defined(__x86_64__)
  {
    uint32_t eax = 0, ebx = 0, ecx = 0, edx = 0;
    __asm__ volatile("cpuid" : "=a"(eax), "=b"(ebx), "=c"(ecx), "=d"(edx) : "a"(1), "c"(0));
    constexpr uint32_t kC1 = (1u << 1) | (1u << 20) | (1u << 27) | (1u << 28);
    if ((ecx & kC1) == kC1) {
      uint32_t xlo = 0, xhi = 0;
      __asm__ volatile("xgetbv" : "=a"(xlo), "=d"(xhi) : "c"(0));
      if ((xlo & 0xe6u) == 0xe6u) {
        uint32_t maxLeaf = 0;
        __asm__ volatile("cpuid" : "=a"(maxLeaf), "=b"(ebx), "=c"(ecx), "=d"(edx) : "a"(0), "c"(0));
        if (maxLeaf >= 7) {
          __asm__ volatile("cpuid" : "=a"(eax), "=b"(ebx), "=c"(ecx), "=d"(edx) : "a"(7), "c"(0));
          constexpr uint32_t kB7 = (1u << 3) | (1u << 5) | (1u << 8) | (1u << 16) | (1u << 17) | (1u << 28) | (1u << 30) | (1u << 31);
          if ((ebx & kB7) == kB7)
            T->enableExt({"avx512"});
        }
      }
    }
  }
#endif

  // BFS-collect reachable observed CallIC & PropIC(PK_PROTO) callees (up to 48 protos) into one RIR batch
  // so RIR inlines hot methods, constructors, and recursive calls across the call graph!
  std::vector<JSProto*> batch = {root};
  std::unordered_set<JSProto*> inBatch = {root};
  std::unordered_map<JSProto*, u32> extJitSyms;
  size_t maxBatch = (root->hasLoops || osrPc != UINT32_MAX) ? 48 : 8;
  auto tryAdd = [&](JSVal v) {
    if (!isTag(v, TAG_FUNC))
      return;
    JSProto* cp = asPtr<JSClosure>(v)->proto;
    if (!cp || cp->hasTry || cp->isAsync || cp->isGen)
      return;
    if (!inBatch.count(cp) && batch.size() < maxBatch && (cp->code.size() <= 48 || !cp->jitEntry)) {
      inBatch.insert(cp);
      batch.push_back(cp);
    }
  };
  for (size_t q = 0; q < batch.size(); q++) {
    JSProto* cur = batch[q];
    u32 scanFrom = (q == 0 && osrPc != UINT32_MAX) ? osrPc : 0u;
    for (u32 pc = scanFrom; pc < (u32)cur->code.size(); pc++) {
      const BcInst& in = cur->code[pc];
      if (in.op == BcOp::CallVal || in.op == BcOp::CallMethod || in.op == BcOp::Construct) {
        const CallIC& cic = cur->callICs[in.imm];
        if (!cic.mega)
          for (u8 i = 0; i < cic.count; i++)
            tryAdd(cic.targets[i]);
      } else if (in.op == BcOp::GetProp) {
        const PropIC& pic = cur->propICs[in.imm];
        if (!pic.mega)
          for (u8 i = 0; i < pic.count; i++)
            if (pic.entries[i].kind == PK_PROTO)
              tryAdd(pic.entries[i].cachedVal);
      }
    }
  }

  // Compute transitive fast-path allocation analysis across the batch so non-allocating
  // fast paths (richards.js, nbody.js, itemCheck, etc.) elide GcFrame/flushRoots completely!
  auto directAlloc = [](const JSProto* p) {
    for (const BcInst& in : p->code)
      if (in.op == BcOp::NewObj || in.op == BcOp::NewArr || in.op == BcOp::NewTyped ||
          in.op == BcOp::Closure || in.op == BcOp::AllocUpval || in.op == BcOp::Construct ||
          in.op == BcOp::CollectRest || in.op == BcOp::CallSpread || in.op == BcOp::CallSuper ||
          in.op == BcOp::GetKeys || in.op == BcOp::IterStart || in.op == BcOp::GetIter || in.op == BcOp::SliceRest ||
          in.op == BcOp::ObjRest || in.op == BcOp::CopyProps || in.op == BcOp::DefAccessor ||
          in.op == BcOp::NewRegex || in.op == BcOp::ToStr || in.op == BcOp::Concat ||
          in.op == BcOp::SetClassProto)
        return true;
    return false;
  };
  std::unordered_map<JSProto*, bool> canAlloc;
  for (JSProto* p : batch)
    canAlloc[p] = directAlloc(p);
  for (bool chg = true; chg;) {
    chg = false;
    for (JSProto* p : batch) {
      if (canAlloc[p])
        continue;
      for (const CallIC& cic : p->callICs) {
        for (u8 i = 0; i < cic.count; i++) {
          if (!isTag(cic.targets[i], TAG_FUNC))
            continue;
          JSProto* cp = asPtr<JSClosure>(cic.targets[i])->proto;
          if (cp && canAlloc.count(cp) && canAlloc[cp]) {
            canAlloc[p] = true;
            chg = true;
          }
        }
      }
    }
  }

  IRModule M;
  M.wordBits = T->wordBits();
  M.ptrBits = T->ptrBits();
  M.bigEndian = T->bigEndian;
  M.cc = T->cc;
  Vec<JitSym> syms;
  std::deque<std::string> symNames;

  // Register external already-JITed callees outside the batch (using direct register jitFast when available)
  auto regExt = [&](JSVal v) {
    if (!isTag(v, TAG_FUNC))
      return;
    JSProto* cp = asPtr<JSClosure>(v)->proto;
    if (!cp || !cp->jitEntry || inBatch.count(cp) || extJitSyms.count(cp))
      return;
    symNames.push_back("js_ext_" + std::to_string(extJitSyms.size()));
    const char* sn = symNames.back().c_str();
    if (cp->jitFast && cp->jitFastFixed) {
      syms.push(JitSym{sn, cp->jitFast});
      IRFunc* ef = JitLower::addIRFunc(M, sn, IT_W, {IT_W, IT_W, IT_W}, false);
      for (u32 k = 0; k < cp->nparams; k++)
        ef->paramTy.push(IT_W);
      ef->nparams = ef->paramTy.n;
      extJitSyms[cp] = ef->index;
    } else {
      syms.push(JitSym{sn, (void*)cp->jitEntry});
      extJitSyms[cp] = JitLower::addIRFunc(M, sn, IT_W, {IT_W, IT_W, IT_W, IT_W, IT_W}, false)->index;
    }
  };
  for (JSProto* cur : batch) {
    for (const CallIC& cic : cur->callICs)
      if (!cic.mega)
        for (u8 i = 0; i < cic.count; i++)
          regExt(cic.targets[i]);
    for (const PropIC& pic : cur->propICs)
      if (!pic.mega)
        for (u8 i = 0; i < pic.count; i++)
          if (pic.entries[i].kind == PK_PROTO)
            regExt(pic.entries[i].cachedVal);
  }

  // Create internal pure-numeric helpers (for unboxed loop calls like spectralnorm A(i, j))
  std::unordered_map<JSProto*, u32> numFuncs;
  for (size_t i = 0; i < batch.size(); i++) {
    JSProto* p = batch[i];
    if (JitLower::isPureNumeric(p)) {
      IRFunc* nf = JitLower::addIRFunc(M, ("js_num_" + std::to_string(i)).c_str(), IT_F64, {}, false);
      for (u32 k = 0; k < p->nparams; k++)
        nf->paramTy.push(IT_F64);
      nf->nparams = nf->paramTy.n;
      numFuncs[p] = nf->index;
    }
  }

  // Skip lowering non-OSR root entry for __main__ (never called again) or large one-shot OSR drivers.
  bool skipNonOsrRoot = (osrPc != UINT32_MAX) && (root->id == 0 || root->code.size() > 140);
  bool rootSelfCalls = false;
  if (skipNonOsrRoot && root->id > 0) {
    for (const CallIC& cic : root->callICs)
      for (u8 k = 0; k < cic.count; k++)
        if (isTag(cic.targets[k], TAG_FUNC) && asPtr<JSClosure>(cic.targets[k])->proto == root)
          rootSelfCalls = true;
    if (rootSelfCalls)
      skipNonOsrRoot = false;
  }

  // Declare batch IRFuncs (unify normal + OSR entry into ONE IRFunc when !skipNonOsrRoot!)
  bool unifiedRootOsr = (osrPc != UINT32_MAX && !skipNonOsrRoot);
  std::unordered_map<JSProto*, BatchEntry> batchMap;
  for (size_t i = 0; i < batch.size(); i++) {
    JSProto* p = batch[i];
    if (i == 0 && skipNonOsrRoot) {
      batchMap[p] = {p, UINT32_MAX, false, canAlloc[p], false};
      continue;
    }
    bool uosr = (i == 0 && unifiedRootOsr);
    bool fixed = !p->hasRest && p->nparams <= 6;
    if (fixed) {
      bool wantExport = !uosr && p->id > 0 && (i == 0 || p->hasLoops);
      IRFunc* gf = JitLower::addIRFunc(M, ("js_f_" + std::to_string(i)).c_str(), IT_W, {IT_W, IT_W, IT_W}, wantExport);
      for (u32 k = 0; k < p->nparams; k++)
        gf->paramTy.push(IT_W);
      bool selfRec = false;
      for (const CallIC& cic : p->callICs)
        for (u8 k = 0; k < cic.count; k++)
          if (isTag(cic.targets[k], TAG_FUNC) && asPtr<JSClosure>(cic.targets[k])->proto == p)
            selfRec = true;
      if (uosr) {
        gf->paramTy.push(IT_W);
        gf->noinline = true;
      } else if (i > 0 && !p->hasLoops && p->code.size() <= 45) {
        gf->softInline = true;
        if (p->code.size() <= 32 && !selfRec)
          gf->inlineHint = true;
      }
      gf->nparams = gf->paramTy.n;
      batchMap[p] = {p, gf->index, true, canAlloc[p], uosr};
    } else if (uosr) {
      IRFunc* gf = JitLower::addIRFunc(M, ("js_f_" + std::to_string(i)).c_str(), IT_W, {IT_W, IT_W, IT_W, IT_W, IT_W, IT_W}, false);
      gf->noinline = true;
      batchMap[p] = {p, gf->index, false, canAlloc[p], true};
    } else {
      IRFunc* gf = JitLower::addIRFunc(M, ("js_e_" + std::to_string(i)).c_str(), IT_W, {IT_W, IT_W, IT_W, IT_W, IT_W}, true);
      batchMap[p] = {p, gf->index, false, canAlloc[p], false};
    }
  }

  JitLower jl{*this, M, *T, batchMap, numFuncs, extJitSyms};
  auto regH = [&](u32 slot, const char* nm, u8 ret, std::initializer_list<u8> ptys, void* fn) {
    jl.h[slot] = JitLower::addIRFunc(M, nm, ret, ptys, false)->index;
    syms.push(JitSym{nm, fn});
  };
  regH(JitLower::H_GETP, "js_getprop", IT_W, {IT_W, IT_W, IT_W}, (void*)&js_getprop);
  regH(JitLower::H_SETP, "js_setprop", IT_W, {IT_W, IT_W, IT_W, IT_W}, (void*)&js_setprop);
  regH(JitLower::H_DELP, "js_delprop", IT_W, {IT_W, IT_W, IT_W}, (void*)&js_delprop);
  regH(JitLower::H_GETE, "js_getelem", IT_W, {IT_W, IT_W, IT_W, IT_W}, (void*)&js_getelem);
  regH(JitLower::H_SETE, "js_setelem", IT_W, {IT_W, IT_W, IT_W, IT_W, IT_W}, (void*)&js_setelem);
  regH(JitLower::H_DELE, "js_delelem", IT_W, {IT_W, IT_W, IT_W}, (void*)&js_delelem);
  regH(JitLower::H_BIN, "js_binop", IT_W, {IT_W, IT_W, IT_W, IT_W}, (void*)&js_binop);
  regH(JitLower::H_UNOP, "js_unop", IT_W, {IT_W, IT_W, IT_W}, (void*)&js_unop);
  regH(JitLower::H_FMOD, "js_fmod", IT_F64, {IT_F64, IT_F64}, (void*)&js_fmod);
  regH(JitLower::H_POW, "js_pow", IT_F64, {IT_F64, IT_F64}, (void*)&js_pow);
  regH(JitLower::H_TYPEOF, "js_typeof", IT_W, {IT_W, IT_W}, (void*)&js_typeof);
  regH(JitLower::H_TRUTHY, "js_truthy", IT_W, {IT_W}, (void*)&js_truthy);
  regH(JitLower::H_NEWINST, "js_new_inst", IT_W, {IT_W, IT_W}, (void*)&js_new_inst);
  regH(JitLower::H_NEWO, "js_new_obj", IT_W, {IT_W, IT_W, IT_W, IT_W}, (void*)&js_new_obj);
  regH(JitLower::H_NEWA, "js_new_arr", IT_W, {IT_W, IT_W, IT_W}, (void*)&js_new_arr);
  regH(JitLower::H_NEWT, "js_new_typed", IT_W, {IT_W, IT_W, IT_W}, (void*)&js_new_typed);
  regH(JitLower::H_ALLOCUV, "js_alloc_upval", IT_W, {IT_W}, (void*)&js_alloc_upval);
  regH(JitLower::H_CLOSURE, "js_closure", IT_W, {IT_W, IT_W, IT_W, IT_W}, (void*)&js_closure);
  regH(JitLower::H_SETCLS, "js_set_class_proto", IT_W, {IT_W, IT_W, IT_W}, (void*)&js_set_class_proto);
  regH(JitLower::H_GETSUP, "js_get_super_prop", IT_W, {IT_W, IT_W, IT_W}, (void*)&js_get_super_prop);
  regH(JitLower::H_CALLV, "js_call_val", IT_W, {IT_W, IT_W, IT_W, IT_W, IT_W, IT_W}, (void*)&js_call_val);
  regH(JitLower::H_CONSTRUCT, "js_construct", IT_W, {IT_W, IT_W, IT_W, IT_W, IT_W}, (void*)&js_construct);
  regH(JitLower::H_CALLSUP, "js_call_super", IT_W, {IT_W, IT_W, IT_W, IT_W, IT_W}, (void*)&js_call_super);
  regH(JitLower::H_CALLSPR, "js_call_spread", IT_W, {IT_W, IT_W, IT_W, IT_W, IT_W}, (void*)&js_call_spread);
  regH(JitLower::H_REST, "js_collect_rest", IT_W, {IT_W, IT_W, IT_W, IT_W}, (void*)&js_collect_rest);
  regH(JitLower::H_PUSH, "js_arr_push", IT_W, {IT_W, IT_W, IT_W}, (void*)&js_arr_push);
  regH(JitLower::H_KEYS, "js_get_keys", IT_W, {IT_W, IT_W}, (void*)&js_get_keys);
  regH(JitLower::H_ITERSTART, "js_iter_start", IT_W, {IT_W, IT_W}, (void*)&js_iter_start);
  regH(JitLower::H_ITERLEN, "js_iter_len", IT_W, {IT_W}, (void*)&js_iter_len);
  regH(JitLower::H_GETITER, "js_get_iter", IT_W, {IT_W, IT_W}, (void*)&js_get_iter);
  regH(JitLower::H_SLICEREST, "js_slice_rest", IT_W, {IT_W, IT_W, IT_W}, (void*)&js_slice_rest);
  regH(JitLower::H_OBJREST, "js_obj_rest", IT_W, {IT_W, IT_W, IT_W, IT_W}, (void*)&js_obj_rest);
  regH(JitLower::H_COPYPROPS, "js_copy_props", IT_W, {IT_W, IT_W, IT_W}, (void*)&js_copy_props);
  regH(JitLower::H_DEFACC, "js_def_accessor", IT_W, {IT_W, IT_W, IT_W, IT_W, IT_W}, (void*)&js_def_accessor);
  regH(JitLower::H_NEWREGEX, "js_new_regex", IT_W, {IT_W, IT_W, IT_W}, (void*)&js_new_regex);
  regH(JitLower::H_TOSTR, "js_tostr", IT_W, {IT_W, IT_W}, (void*)&js_tostr);
  regH(JitLower::H_CONCAT, "js_concat", IT_W, {IT_W, IT_W, IT_W}, (void*)&js_concat);
  regH(JitLower::H_THROW, "js_throw", IT_W, {IT_W, IT_W}, (void*)&js_throw);

  for (auto& [p, idx] : numFuncs)
    JitLower::emitPureNumeric(p, M.funcs[idx]);

  std::vector<std::tuple<JSProto*, std::string, std::string, bool>> entries;
  for (size_t i = 0; i < batch.size(); i++) {
    JSProto* p = batch[i];
    const BatchEntry& be = batchMap[p];
    if (be.fastIdx == UINT32_MAX)
      continue;
    jl.lowerFunc(p, M.funcs[be.fastIdx], be.fixedArity, be.canAlloc, be.hasOsrParam ? osrPc : UINT32_MAX, be.hasOsrParam);
    if (p->id > 0 && (i == 0 || !be.fixedArity || p->hasLoops)) {
      std::string en = "js_e_" + std::to_string(i);
      std::string fnName = (be.fixedArity && !be.hasOsrParam && M.funcs[be.fastIdx]->exported) ? ("js_f_" + std::to_string(i)) : "";
      if (be.fixedArity)
        JitLower::emitFixedWrapper(JitLower::addIRFunc(M, en.c_str(), IT_W, {IT_W, IT_W, IT_W, IT_W, IT_W}, true), p, be.fastIdx, be.hasOsrParam);
      else if (be.hasOsrParam) {
        IRFunc* wf = JitLower::addIRFunc(M, en.c_str(), IT_W, {IT_W, IT_W, IT_W, IT_W, IT_W}, true);
        Block* wb = wf->newBlock(nullptr);
        std::vector<Inst*> wa;
        for (u32 k = 0; k < 5; k++) {
          Inst* a = wf->emitEnd(wb, Op::Arg, IT_W);
          a->imm = k;
          wa.push_back(a);
        }
        wa.push_back(JitLower::kW(wf, wb, 0));
        Inst* c = wf->emitEnd(wb, Op::Call, IT_W);
        c->imm = be.fastIdx;
        for (Inst* a : wa)
          addArg(c, a);
        wf->emitEnd(wb, Op::Ret, IT_VOID, IRFunc::zeroLoc, c);
      }
      entries.push_back({p, en, fnName, be.canAlloc});
    }
  }
  std::string osrName;
  if (osrPc != UINT32_MAX) {
    osrName = "js_osr_" + std::to_string(osrPc);
    IRFunc* osrF = JitLower::addIRFunc(M, osrName.c_str(), IT_W, {IT_W, IT_W, IT_W, IT_W}, true);
    if (unifiedRootOsr)
      JitLower::emitOsrWrapper(osrF, root, batchMap[root].fastIdx, batchMap[root].fixedArity);
    else
      jl.lowerFunc(root, osrF, false, batchMap[root].canAlloc, osrPc);
  }

  CompileOptions opt;
  u32 totalBlocks = 0;
  for (u32 i = 0; i < M.funcs.n; i++)
    totalBlocks += M.funcs[i]->blocks.n;
  // Large batches benefit from -O1 (fast compile, full inlining & regalloc, no unroll/vectorize bloat).
  opt.optLevel = (totalBlocks > (jl.usedUnboxedLoop ? 95u : 120u)) ? 1 : 2;
  opt.strictAlias = 1;
  opt.contract = false;
  opt.assoc = 1;
  opt.verifyIr = verifyIr;
  opt.dumpIr = dumpIr;
  auto bundle = std::make_unique<JitBundle>();
  StrBuf err;
  auto tJ0 = std::chrono::steady_clock::now();
  if (!jitCompileIR(M, *T, opt, bundle->img, bundle->obj, &err, &syms)) {
    fprintf(stderr, "jsjit: RIR JIT compile failed for '%s': %s\n", root->name.c_str(), err.c_str());
    return false;
  }
  double cms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tJ0).count();
  jitCompileMs += cms;
  jitCompiles++;
  if (stats)
    fprintf(stderr, "  [jit] %-20s osr=%4d funcs=%2zu time=%6.2f ms\n", root->name.c_str(), osrPc == UINT32_MAX ? -1 : (int)osrPc, batch.size(), cms);
  for (auto& [p, en, fnName, pAlloc] : entries) {
    if (void* ptr = bundle->img.lookup(bundle->obj, en.c_str())) {
      p->jitEntry = (JitEntryFn)ptr;
      p->jitTried = true;
      p->jitCanAlloc = pAlloc;
      if (!fnName.empty()) {
        if (void* fp = bundle->img.lookup(bundle->obj, fnName.c_str())) {
          p->jitFast = fp;
          p->jitFastFixed = true;
        }
      }
    }
  }
  if (!osrName.empty()) {
    if (void* ptr = bundle->img.lookup(bundle->obj, osrName.c_str()))
      root->osrEntries[osrPc] = (JitOsrFn)ptr;
  }
  jitBundles.push_back(std::move(bundle));
  return true;
}

// --- Built-in Verification Suite & Microbenchmark ---

static const char* kTestScript = R"JS(
function fib(n) {
  if (n < 2) return n;
  return fib(n - 1) + fib(n - 2);
}
function saxpy(a, x, y, n) {
  for (let i = 0; i < n; i++) y[i] = a * x[i] + y[i];
}
function dot(a, b, n) {
  let s = 0.0;
  for (let i = 0; i < n; i++) s += a[i] * b[i];
  return s;
}
function bench_vec(n, reps) {
  let x = new Float64Array(n), y = new Float64Array(n);
  for (let i = 0; i < n; i++) { x[i] = (i & 63) * 0.25; y[i] = (i & 31) * 0.5; }
  for (let r = 0; r < reps; r++) saxpy(1.5, x, y, n);
  return dot(x, y, n);
}
function step(p, n) {
  for (let i = 0; i < n; i++) { p.x += p.vx; p.y += p.vy; }
  return p.x + p.y;
}
function bench_obj(n) {
  let p = { x: 0.0, y: 0.0, vx: 1.5, vy: 2.25 };
  return step(p, n);
}
function test_poly() {
  let p1 = { x: 1.0, y: 2.0, vx: 0.5, vy: 1.5 };
  let p2 = { tag: 99, vy: 3.0, y: 10.0, vx: 2.0, x: 5.0 };
  let r1 = step(p1, 100), r2 = step(p2, 100);
  p2.z = r1 + r2;
  return p2.z;
}
function sieve_u8(n) {
  const f = new Uint8Array(n);
  let cnt = 0;
  for (let i = 2; i < n; i++) {
    if (f[i] === 0) {
      cnt++;
      for (let k = i + i; k < n; k += i) f[k] = 1;
    }
  }
  return cnt;
}
function makeRng(seed) {
  let s = seed | 0;
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) | 0;
    return (s >>> 0) % 1000;
  };
}
class Base {
  constructor(v) { this.v = v; }
  val() { return this.v; }
  static kind() { return 7; }
}
class Sub extends Base {
  constructor(v, extra = 10) {
    super(v);
    this.extra = extra;
  }
  val() { return super.val() + this.extra; }
}
function sumRest(a, b = 5, ...rest) {
  let s = a + b;
  for (const x of rest) s += x;
  return s;
}
function test_es6() {
  // Closures & mutable shared upvalues
  const r = makeRng(42);
  let rsum = 0;
  for (let i = 0; i < 20; i++) rsum += r();

  // Classes, extends, super, instanceof, defaults, rest
  const sub = new Sub(12);
  const instOk = (sub instanceof Sub) && (sub instanceof Base) && !(sub instanceof Array);
  const clsRes = sub.val() + Base.kind() + sumRest(1, undefined, 2, 3, 4);

  // Template literals, **, ??, &&, ||, switch, do..while, for..in, delete, typeof
  const tpl = `v=${2 ** 3 ** 2}:${null ?? 9}:${0 ?? 9}:${"a" && "b"}:${"" || "c"}`;
  let sw = 0;
  for (let i = 0; i < 4; i++) {
    switch (i) {
      case 0: sw += 1; break;
      case 1: sw += 10;
      case 2: sw += 100; break;
      default: sw += 1000;
    }
  }
  let dw = 0;
  do { dw++; } while (dw < 5);

  const obj = { a: 1, b: 2, c: 3 };
  delete obj.b;
  let keySum = 0;
  for (const k in obj) keySum += obj[k];
  const okeys = Object.keys(obj).join(",");
  const proto = { p: 42 };
  const child = Object.create(proto);
  child.q = 8;

  // Try / catch / finally / throw
  let tlog = "";
  try {
    tlog += "T";
    throw "E";
  } catch (e) {
    tlog += e;
  } finally {
    tlog += "F";
  }

  // Array, TypedArray, String, Number, Math
  const arr = [3, 1, 4, 1, 5];
  arr.sort((a, b) => a - b);
  const mapped = arr.filter(x => x > 1).map(x => x * 2).reduce((a, b) => a + b, 0);
  const ta = new Int32Array(6);
  ta.fill(7, 1, 5);
  const subTa = ta.subarray(2, 4);
  const s = "Hello, World!";
  const strRes = `${s.slice(0, 5).toUpperCase()}:${s.indexOf("World")}:${s.split(", ").join("-")}:${"ab".repeat(3)}:${String.fromCharCode(65, 66)}`;
  const numRes = `${(3.14159).toFixed(2)}:${parseInt("0x1f")}:${parseFloat("2.5x")}:${Number.isNaN(NaN)}:${isFinite(42)}`;
  const mathRes = Math.clz32(1) + Math.ceil(1.2) + Math.round(2.5) + Math.imul(3, 4);

  // GC stress test (150k objects -> triggers mark-and-sweep GC cleanly!)
  let gcAcc = 0;
  for (let i = 0; i < 150000; i++) {
    const tmp = { x: i, y: i + 1 };
    gcAcc += tmp.y - tmp.x;
  }

  return `${rsum}|${instOk}|${clsRes}|${tpl}|${sw}|${dw}|${keySum}|${okeys}|${child.p + child.q}|${tlog}|${mapped}|${subTa[0] + subTa[1]}|${strRes}|${numRes}|${mathRes}|${typeof sub}|${gcAcc}`;
}

function destrParam({ x, y: yy, z = 10 }, [a, b = 3, ...rest]) {
  return x + yy + z + a + b + rest.length;
}

class Box {
  constructor(v) { this._v = v; }
  get value() { return this._v * 2; }
  set value(nv) { this._v = nv + 1; }
  static get tag() { return "BOX"; }
}

function test_es6_plus() {
  // Destructuring: array, object, defaults, rest, swap, params
  const [da, , db = 9, ...drest] = [1, 2, undefined, 4, 5];
  let sx = 10, sy = 20;
  [sx, sy] = [sy, sx];
  const { p: dp, q = 7, ...orest } = { p: 3, r: 8, s: 9 };
  const pRes = destrParam({ x: 1, y: 2 }, [5, undefined, 6, 7]);

  // Shorthand, method shorthand, computed props, spread
  const kname = "dyn";
  const baseObj = { sx, sy, [kname]: 42, add(n) { return this.sx + n; } };
  const merged = { ...baseObj, extra: 99, sx: 100 };

  // Optional chaining
  const deep = { a: { b: [10, 20], f(x) { return x + this.b[1]; } } };
  const nil = null;
  let sideEff = 0;
  const optRes = `${deep?.a?.b?.[0]}:${nil?.a?.b}:${nil?.[sideEff++]}:${deep?.a?.f?.(5)}:${nil?.f?.(sideEff++)}:${sideEff}`;

  // Getters & setters (object literal & class)
  const accObj = {
    _n: 5,
    get n() { return this._n + 1; },
    set n(v) { this._n = v * 2; }
  };
  accObj.n = 7;
  const box = new Box(4);
  box.value = 10;
  const accRes = `${accObj.n}:${box.value}:${Box.tag}:${"n" in accObj}:${"value" in box}`;

  // JSON.stringify & JSON.parse
  const jSrc = { name: "rivr\n\"js\"", nums: [1, -2.5, true, false, null], nested: { ok: 1 } };
  const jStr = JSON.stringify(jSrc);
  const jBack = JSON.parse(jStr);
  const jOk = jBack.name === jSrc.name && jBack.nums[1] === -2.5 && jBack.nums[4] === null && jBack.nested.ok === 1;

  // Map & Set + for..of destructuring
  const mp = new Map([["a", 1], ["b", 2]]);
  mp.set("c", 3);
  mp.set("a", 10);
  mp.delete("b");
  let mpSum = 0;
  for (const [mk, mv] of mp) mpSum += mk.charCodeAt(0) + mv;
  const st = new Set([1, 2, 2, 3, 4]);
  st.delete(2);
  st.add(5);
  let stSum = 0;
  for (const sv of st) stSum += sv;

  // Full TypedArray family
  const f32 = new Float32Array([1.5, 2.5]);
  const u32 = new Uint32Array([4000000000, 1]);
  const i16 = new Int16Array([-1000, 32768]);
  const u16 = new Uint16Array([65535, 65536]);
  const i8 = new Int8Array([-128, 128]);
  const taRes = `${f32[0] + f32[1]}:${u32[0]}:${i16[0]},${i16[1]}:${u16[0]},${u16[1]}:${i8[0]},${i8[1]}`;

  // RegExp literals, new RegExp, .test, .exec, .match, .replace, .split
  const re1 = /([a-z]+)=(\d+)/gi;
  const mAll = "x=12, Y=34, z=56".match(re1).join(";");
  const ex = /([a-z]+)-(\d+)/i.exec("Item-42!");
  const rpl1 = "foo12bar34".replace(/\d+/g, "[$&]");
  const rpl2 = "a=1, b=2".replace(/([a-z])=(\d)/g, "$2:$1");
  const rpl3 = "10 20 30".replace(/\d+/g, m => String(Number(m) * 2));
  const spl = "a,  b;c   d".split(/[,;\s]+/).join("|");
  const re2 = new RegExp("^hello\\s+(world|js)$", "i");
  const reRes = `${mAll}|${ex[1]}:${ex[2]}|${rpl1}|${rpl2}|${rpl3}|${spl}|${re2.test("Hello JS")}:${re2.test("no")}`;

  // Object.entries / values / fromEntries & Array.from
  const oe = Object.entries({ k1: 10, k2: 20 });
  const ov = Object.values({ k1: 10, k2: 20 }).reduce((a, b) => a + b, 0);
  const ofe = Object.fromEntries(oe.map(([k, v]) => [k, v + 1]));
  const af = Array.from(st, x => x * 2).join(",");

  return `${da},${db},${drest.join("+")}|${sx},${sy}|${dp},${q},${orest.r + orest.s}|${pRes}|${baseObj.add(5)},${merged.sx},${merged.dyn},${merged.extra}|${optRes}|${accRes}|${jOk}|${mp.size}:${mp.get("a")}:${mp.has("b")}:${mpSum}|${st.size}:${st.has(3)}:${stSum}|${taRes}|${reRes}|${ov}:${ofe.k1 + ofe.k2}:${af}`;
}
)JS";

static const char* kCoreTestScript = R"JS(
const asyncLog = [];
function run_async_tests() {
  asyncLog.length = 0;
  queueMicrotask(() => asyncLog.push("micro1"));
  Promise.resolve(10)
    .then(x => { asyncLog.push("p1:" + x); return x + 5; })
    .then(x => { asyncLog.push("p2:" + x); throw "boom"; })
    .catch(e => { asyncLog.push("catch:" + e); return 99; })
    .finally(() => { asyncLog.push("finally"); })
    .then(x => asyncLog.push("afterFin:" + x));
  Promise.all([Promise.resolve(1), 2, new Promise(r => r(3))])
    .then(xs => asyncLog.push("all:" + xs.join(",")));
  Promise.race([
    new Promise(r => setTimeout(() => r("slow"), 15)),
    Promise.resolve("fast")
  ]).then(v => asyncLog.push("race:" + v));
  Promise.allSettled([Promise.resolve("ok"), Promise.reject("no")])
    .then(rs => asyncLog.push("settled:" + rs.map(r => r.status + "=" + (r.value ?? r.reason)).join(";")));
  Promise.any([Promise.reject("e1"), Promise.resolve("win")])
    .then(v => asyncLog.push("any:" + v));

  async function asyncFlow(n) {
    let acc = await Promise.resolve(n);
    try {
      acc += await new Promise((res, rej) => rej(7));
    } catch (e) {
      acc += e * 2;
    } finally {
      acc += 1;
    }
    const arrow = async x => (await Promise.resolve(x)) * 3;
    return acc + await arrow(4);
  }
  asyncFlow(5).then(v => asyncLog.push("async:" + v));

  const badId = setTimeout(() => asyncLog.push("BAD"), 2);
  clearTimeout(badId);
  setTimeout((a, b) => {
    asyncLog.push("t1:" + (a + b));
    queueMicrotask(() => asyncLog.push("tm"));
  }, 5, 20, 22);
  setTimeout(() => asyncLog.push("t2"), 20);
}

function* innerGen() { yield 10; yield 20; return 99; }
function* outerGen(start) {
  const a = yield start;
  const b = yield (a + 1);
  const r = yield* innerGen();
  yield r + b;
}
function* naturals() {
  let i = 0;
  while (true) yield i++;
}
function test_generators() {
  const g = outerGen(1);
  const steps = [g.next().value, g.next(5).value, g.next(7).value, g.next().value, g.next().value, g.next().done];
  const taken = [];
  for (const x of naturals()) {
    if (x >= 5) break;
    taken.push(x);
  }
  const [a0, a1, , a3] = naturals();
  const obj = { *seq() { yield "a"; yield "b"; yield "c"; } };
  return `${steps.join(",")}|${taken.join(",")}|${a0},${a1},${a3}|${[...obj.seq()].join("")}`;
}

function test_symbol_bigint_ab_meta() {
  // Symbol + custom [Symbol.iterator] + [Symbol.toPrimitive] + [Symbol.toStringTag]
  const s1 = Symbol("id"), s2 = Symbol("id");
  const sf1 = Symbol.for("k"), sf2 = Symbol.for("k");
  const range = {
    from: 2, to: 5,
    [s1]: 777,
    [Symbol.toStringTag]: "Range",
    [Symbol.toPrimitive](h) { return h === "number" ? 42 : "RangeStr"; },
    [Symbol.iterator]() {
      let cur = this.from, end = this.to;
      return { next() { return cur <= end ? { value: cur++, done: false } : { value: undefined, done: true }; } };
    }
  };
  let rSum = 0;
  for (const v of range) rSum += v;
  const symRes = `${s1 !== s2},${sf1 === sf2},${Symbol.keyFor(sf1)},${s1.description},${range[s1]},${Object.keys(range).join(",")},${rSum},${[...range].join(",")},${Array.from(range, x => x * 2).join(",")},${+range},${Object.prototype.toString.call(range)}`;

  // BigInt
  const b = 2n ** 128n;
  const biRes = `${b.toString(16)}|${(b / 1000000000000000000000000n).toString()}|${(b % 97n).toString()}|${(-7n / 2n).toString()},${(~5n).toString()},${(-5n & 3n).toString()},${(-5n | 3n).toString()},${(-5n ^ 3n).toString()},${(-7n >> 1n).toString()}|${10n == 10},${10n === 10},${10n < 10.5},${typeof 0n},${Boolean(0n)}`;

  // ArrayBuffer + DataView + TypedArray.buffer aliasing
  const ab = new ArrayBuffer(16);
  const dv = new DataView(ab);
  dv.setInt32(0, 0x12345678, false);
  dv.setInt32(4, 0x12345678, true);
  dv.setFloat64(8, 3.25, true);
  const u8 = new Uint8Array(ab);
  const f64 = new Float64Array(ab, 8, 1);
  const abRes = `${ab.byteLength},${dv.getInt32(0, false).toString(16)},${dv.getInt32(4, true).toString(16)},${dv.getUint8(0).toString(16)},${dv.getUint8(4).toString(16)},${dv.getFloat64(8, true)},${f64[0]},${u8.buffer === ab},${f64.byteOffset}`;

  // Object meta-API, Proxy, Reflect
  const mo = {};
  Object.defineProperty(mo, "h", { value: 123, enumerable: false, writable: false, configurable: false });
  Object.defineProperty(mo, "v", { value: 456, enumerable: true, writable: true, configurable: true });
  mo.h = 999;
  const frz = Object.freeze({ x: 10 });
  frz.x = 20;
  frz.y = 30;
  const tgt = { a: 1, b: 2 };
  const prx = new Proxy(tgt, {
    get(t, k, r) { return k in t ? Reflect.get(t, k, r) * 10 : -1; },
    set(t, k, v, r) { return Reflect.set(t, k, v + 1, r); },
    has(t, k) { return Reflect.has(t, k); },
    deleteProperty(t, k) { return Reflect.deleteProperty(t, k); }
  });
  prx.c = 5;
  const fnP = new Proxy((x, y) => x + y, { apply(t, th, args) { return Reflect.apply(t, th, args) * 2; } });
  const metaRes = `${Object.keys(mo).join(",")}:${mo.h}:${frz.x}:${frz.y}:${Object.isFrozen(frz)}:${Object.is(NaN, NaN)}:${Object.is(+0, -0)}|${prx.a},${prx.c},${prx.z},${"b" in prx},${delete prx.b},${"b" in tgt},${fnP(3, 4)},${Reflect.ownKeys({ a: 1, [s1]: 2 }).length}`;

  // Labeled break/continue, eval, new Function
  let acc = 0;
  outer: for (let i = 0; i < 4; i++) {
    for (let j = 0; j < 4; j++) {
      if (j === 2 && i === 1) continue outer;
      if (i === 3 && j === 1) break outer;
      acc += i * 10 + j;
    }
  }
  let bv = 0;
  blk: { bv = 1; break blk; bv = 9; }
  const ev = eval("let _ev = 6; _ev * 7");
  const fn = new Function("a", "b", "return a * 10 + b")(4, 2);
  return `${symRes}|${biRes}|${abRes}|${metaRes}|${acc},${bv},${ev},${fn}`;
}

const keptWeakKey = { keep: true };
const testWM = new WeakMap();
const testWS = new WeakSet();
testWM.set(keptWeakKey, "alive");
testWS.add(keptWeakKey);
function populateWeakGarbage() {
  for (let i = 0; i < 64; i++) {
    const tmp = { id: i };
    testWM.set(tmp, { payload: i });
    testWS.add(tmp);
  }
}
)JS";

static double nowMs() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

static int runSelfTestBench(bool dumpIr, bool verifyIr) {
  JSRuntime rt;
  rt.verifyIr = verifyIr;
  rt.dumpIr = dumpIr;
  rt.jitEnabled = false;
  Parser parser(kTestScript);
  Ast* prog = parser.parseProgram();
  Compiler comp(rt);
  JSProto* mainP = comp.compileProgram(prog);
  JSClosure* mainCl = rt.newClosure(mainP);
  rt.runFunc(mainCl, JS_UNDEF, nullptr, 0);

  auto findGlobal = [&](const char* name) -> JSVal {
    return rt.globals[rt.internGlobal(name)];
  };
  struct Case {
    const char* name;
    JSVal fn;
    JSVal args[2];
    u32 argc;
    JSVal iRes = 0, jRes = 0;
    double iMs = 0, jMs = 0;
  };
  Case cases[] = {
      {"fib(30)", findGlobal("fib"), {fromNum(30), 0}, 1},
      {"Float64Array saxpy+dot (65536x80)", findGlobal("bench_vec"), {fromNum(65536), fromNum(80)}, 2},
      {"Hidden-class step(p, 1000000)", findGlobal("bench_obj"), {fromNum(1000000), 0}, 1},
      {"Uint8Array sieve (100000)", findGlobal("sieve_u8"), {fromNum(100000), 0}, 1},
  };
  JSVal fPoly = findGlobal("test_poly"), fEs6 = findGlobal("test_es6"), fEs6Plus = findGlobal("test_es6_plus");

  // Run interpreter baseline (warms up all ICs!)
  for (auto& c : cases) {
    double t0 = nowMs();
    c.iRes = rt.call(c.fn, JS_UNDEF, c.args, c.argc);
    c.iMs = nowMs() - t0;
  }
  std::string polyI = rt.toString(rt.call(fPoly, JS_UNDEF, nullptr, 0));
  std::string es6I = rt.toString(rt.call(fEs6, JS_UNDEF, nullptr, 0));
  std::string es6PlusI = rt.toString(rt.call(fEs6Plus, JS_UNDEF, nullptr, 0));

  // Compile all functions via RIR SSA JIT and verify identical results!
  rt.jitEnabled = true;
  bool ok = true;
  for (auto& c : cases) {
    JSProto* p = asPtr<JSClosure>(c.fn)->proto;
    if (!p->jitEntry && !rt.jitCompileBatch(p))
      return 1;
    double t0 = nowMs();
    c.jRes = rt.call(c.fn, JS_UNDEF, c.args, c.argc);
    c.jMs = nowMs() - t0;
    if (rt.toString(c.iRes) != rt.toString(c.jRes)) {
      fprintf(stderr, "FAIL %s: interp=%s jit=%s\n", c.name, rt.toString(c.iRes).c_str(), rt.toString(c.jRes).c_str());
      ok = false;
    }
  }
  if (!rt.jitCompileBatch(asPtr<JSClosure>(fPoly)->proto))
    return 1;
  std::string polyJ = rt.toString(rt.call(fPoly, JS_UNDEF, nullptr, 0));
  // Run test_es6 with JIT enabled (test_es6 has `try`, so it runs in interpreter while calling JITed Sub/makeRng/sumRest!)
  rt.jitCompileBatch(asPtr<JSClosure>(findGlobal("sumRest"))->proto);
  rt.jitCompileBatch(asPtr<JSClosure>(findGlobal("makeRng"))->proto);
  std::string es6J = rt.toString(rt.call(fEs6, JS_UNDEF, nullptr, 0));
  if (!rt.jitCompileBatch(asPtr<JSClosure>(fEs6Plus)->proto))
    return 1;
  std::string es6PlusJ = rt.toString(rt.call(fEs6Plus, JS_UNDEF, nullptr, 0));

  if (polyI != polyJ || es6I != es6J || es6PlusI != es6PlusJ) {
    fprintf(stderr, "FAIL ES6/poly:\n  polyI=%s\n  polyJ=%s\n  es6I=%s\n  es6J=%s\n  es6PlusI=%s\n  es6PlusJ=%s\n",
            polyI.c_str(), polyJ.c_str(), es6I.c_str(), es6J.c_str(), es6PlusI.c_str(), es6PlusJ.c_str());
    ok = false;
  }

  // Test ES6+ Core features (Promises/async/await/timers, Generators, Symbol, BigInt, WeakMap/WeakSet GC, ArrayBuffer/DataView, Proxy/Reflect, labels/eval/Function/require/import)
  JSRuntime rtCore;
  rtCore.verifyIr = verifyIr;
  rtCore.dumpIr = dumpIr;
  rtCore.jitEnabled = false;
  {
    Parser cp(kCoreTestScript, &rtCore);
    Compiler cc(rtCore);
    JSProto* mp = cc.compileProgram(cp.parseProgram());
    rtCore.runFunc(rtCore.newClosure(mp), JS_UNDEF, nullptr, 0);
  }
  auto findCore = [&](const char* name) { return rtCore.globals[rtCore.internGlobal(name)]; };
  JSVal fGen = findCore("test_generators"), fCore = findCore("test_symbol_bigint_ab_meta");
  std::string genI = rtCore.toString(rtCore.call(fGen, JS_UNDEF, nullptr, 0));
  std::string coreI = rtCore.toString(rtCore.call(fCore, JS_UNDEF, nullptr, 0));
  rtCore.call(findCore("run_async_tests"), JS_UNDEF, nullptr, 0);
  rtCore.runEventLoop();
  std::string asyncI = rtCore.toString(findCore("asyncLog"));

  rtCore.jitEnabled = true;
  if (!rtCore.jitCompileBatch(asPtr<JSClosure>(fGen)->proto) || !rtCore.jitCompileBatch(asPtr<JSClosure>(fCore)->proto))
    return 1;
  std::string genJ = rtCore.toString(rtCore.call(fGen, JS_UNDEF, nullptr, 0));
  std::string coreJ = rtCore.toString(rtCore.call(fCore, JS_UNDEF, nullptr, 0));
  rtCore.call(findCore("run_async_tests"), JS_UNDEF, nullptr, 0);
  rtCore.runEventLoop();
  std::string asyncJ = rtCore.toString(findCore("asyncLog"));

  // Verify WeakMap & WeakSet GC sweep removes dead keys while preserving live keys!
  rtCore.call(findCore("populateWeakGarbage"), JS_UNDEF, nullptr, 0);
  JSObject* wmObj = asPtr<JSObject>(findCore("testWM"));
  JSObject* wsObj = asPtr<JSObject>(findCore("testWS"));
  size_t wmBefore = rtCore.weakMaps[wmObj].entries.size();
  size_t wsBefore = rtCore.weakSets[wsObj].entries.size();
  rtCore.collectGC();
  size_t wmAfter = rtCore.weakMaps[wmObj].entries.size();
  size_t wsAfter = rtCore.weakSets[wsObj].entries.size();
  bool weakGcOk = (wmBefore == 65 && wsBefore == 65 && wmAfter == 1 && wsAfter == 1 &&
                   rtCore.toString(natWeakMapGet(&rtCore, fromPtr(TAG_OBJ, wmObj), &rtCore.globals[rtCore.internGlobal("keptWeakKey")], 1)) == "alive");

  // Verify CommonJS require() + require.cache + ES import/export using temp module files (cleaned up after!)
  bool modOk = false;
  {
    namespace fs = std::filesystem;
    fs::path tmpDir = fs::path("tmp") / ("jsjit_modtest_" + std::to_string((uint64_t)jsNowMs()));
    std::error_code ec;
    fs::create_directories(tmpDir, ec);
    {
      std::ofstream f1(tmpDir / "cjs.js");
      f1 << "let n = 0; n++; exports.mul = (a, b) => a * b; exports.n = n;\n";
      std::ofstream f2(tmpDir / "esm.js");
      f2 << "export const K = 7; export function inc(x) { return x + 1; } export default 100;\n";
    }
    rtCore.currentDir = tmpDir.string();
    JSVal mres = rtCore.evalSource(
        "const c1 = require('./cjs.js'), c2 = require('./cjs');\n"
        "import defV, { K, inc } from './esm.js';\n"
        "`${c1.mul(6, 7)}:${c1 === c2}:${c1.n}:${defV + inc(K)}`;",
        true);
    modOk = (rtCore.toString(mres) == "42:true:1:108");
    fs::remove_all(tmpDir, ec);
  }

  std::string expectedAsync = "micro1,p1:10,p2:15,all:1,2,3,race:fast,settled:fulfilled=ok;rejected=no,any:win,catch:boom,finally,async:32,afterFin:99,t1:42,tm,t2";
  bool coreOk = (genI == genJ && coreI == coreJ && asyncI == asyncJ && asyncJ == expectedAsync && weakGcOk && modOk);
  if (!coreOk) {
    fprintf(stderr, "FAIL ES6+ core:\n  genI=%s\n  genJ=%s\n  coreI=%s\n  coreJ=%s\n  asyncI=%s\n  asyncJ=%s\n  weakGc=%d (%zu->%zu, %zu->%zu) modOk=%d\n",
            genI.c_str(), genJ.c_str(), coreI.c_str(), coreJ.c_str(), asyncI.c_str(), asyncJ.c_str(),
            (int)weakGcOk, wmBefore, wmAfter, wsBefore, wsAfter, (int)modOk);
    ok = false;
  }

  printf("jsjit (RIR SSA JIT on %s, -O2%s)\n", hostTarget(), verifyIr ? ", --verify-ir" : "");
  printf("%-36s %10s %10s %9s  %s\n", "Benchmark", "Interp ms", "JIT ms", "Speedup", "Result");
  printf("--------------------------------------------------------------------------------\n");
  for (const auto& c : cases)
    printf("%-36s %10.2f %10.2f %8.1fx  %s\n", c.name, c.iMs, c.jMs, c.jMs > 1e-6 ? c.iMs / c.jMs : 0.0, rt.toString(c.jRes).c_str());
  printf("Polymorphic shape-miss fallback: %s (res=%s)\n", polyI == polyJ ? "OK" : "FAIL", polyJ.c_str());
  printf("ES6 language & builtins & GC (%zu runs): %s\n", rt.gcRuns, es6I == es6J ? "OK" : "FAIL");
  printf("ES6+ features (destr/?.get/JSON/Map/Set/Re/TA): %s\n", es6PlusI == es6PlusJ ? "OK" : "FAIL");
  printf("ES6+ core (Promise/async/gen/Sym/BigInt/WeakGC/AB/Proxy/mod): %s\n", coreOk ? "OK" : "FAIL");
  return ok ? 0 : 1;
}

int main(int argc, char** argv) {
  bool forceInterp = false, forceJit = false, dumpIr = false, verifyIr = false, runTest = false, showStats = false;
  int fileIdx = -1;
  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    if (fileIdx < 0) {
      if (a == "--interp")
        forceInterp = true;
      else if (a == "--jit")
        forceJit = true;
      else if (a == "--dump-ir")
        dumpIr = true;
      else if (a == "--verify-ir")
        verifyIr = true;
      else if (a == "--stats")
        showStats = true;
      else if (a == "--bench" || a == "--test")
        runTest = true;
      else if (a == "-h" || a == "--help")
        return printf("usage: jsjit [--bench|--test] [--interp|--jit] [--dump-ir] [--verify-ir] [file.js [args...]]\n"), 0;
      else {
        fileIdx = i;
        break;
      }
    }
  }
  if (runTest || fileIdx < 0)
    return runSelfTestBench(dumpIr, verifyIr || runTest);
  std::ifstream ifs(argv[fileIdx]);
  if (!ifs)
    return fprintf(stderr, "jsjit: cannot open '%s'\n", argv[fileIdx]), 1;
  std::ostringstream ss;
  ss << ifs.rdbuf();
  std::string src = ss.str();

  JSRuntime rt;
  rt.verifyIr = verifyIr;
  rt.dumpIr = dumpIr;
  rt.stats = showStats;
  rt.jitEnabled = !forceInterp;
  {
    std::string dir = std::filesystem::path(argv[fileIdx]).parent_path().string();
    rt.currentDir = dir.empty() ? "." : dir;
  }
  rt.setCliArgs(argv[0], argc, argv, fileIdx);

  double tStart = nowMs();
  Parser parser(src);
  Ast* prog = parser.parseProgram();
  Compiler comp(rt);
  JSProto* mainP = comp.compileProgram(prog);
  JSClosure* mainCl = rt.newClosure(mainP);
  if (forceJit) {
    for (auto& p : rt.protos)
      if (!p->hasTry && !p->isAsync && !p->isGen && !p->jitEntry)
        rt.jitCompileBatch(p.get());
  }
  rt.runFunc(mainCl, JS_UNDEF, nullptr, 0);
  rt.runEventLoop();
  if (showStats) {
    double tot = nowMs() - tStart;
    fprintf(stderr, "  [tot] total=%6.2f ms  jit=%6.2f ms (%zu bundles)  exec=%6.2f ms  gc=%zu\n",
            tot, rt.jitCompileMs, rt.jitCompiles, tot - rt.jitCompileMs, rt.gcRuns);
  }
  return 0;
}
