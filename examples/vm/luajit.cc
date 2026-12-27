// rivr - Lua 5.1 bytecode VM and RIR SSA JIT using librivr.a
// Copyright (C) 2026 René Rebe <rene@exactco.de>
// SPDX-License-Identifier: GPL-2.0-only
#include "codegen/jit.h"
#include "codegen/target.h"
#include "comp/compile.h"
#include "examples/vm/vm_jit.h"
#include "examples/vm/vm_slab.h"
#include <algorithm>
#include <cctype>
#include <cerrno>
#include <clocale>
#include <cmath>
#include <csetjmp>
#include <cstdarg>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <deque>
#ifndef RIVR_NO_DLOPEN
#include <dlfcn.h>
#endif
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <sys/wait.h>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>
#include <vector>

// ── NaN-boxed 64-bit LuaVal ─────────────────────────────────────────────────
// IEEE-754 doubles (including +/-inf and canonical quiet NaNs) satisfy v < TAG_NIL.
static constexpr u64 QNAN = 0xfff8000000000000ull, TAG_MASK = 0xffff000000000000ull, PAYLOAD = 0x0000ffffffffffffull;
static constexpr u64 TAG_NIL = 0xfff9000000000000ull, TAG_BOOL = 0xfff9000000000002ull, TAG_LIGHTUD = 0xfffa000000000000ull;
static constexpr u64 TAG_TBL = 0xfffb000000000000ull, TAG_STR = 0xfffc000000000000ull, TAG_FUNC = 0xfffd000000000000ull;
static constexpr u64 TAG_CFUNC = 0xfffe000000000000ull;
// subtag in bits 0..2: 0=LuaThread*, 1=LuaFile*, 2=LuaBuffer*, 3=LuaCData*, 4=LuaUserdata*, 5=LuaCClosure*
static constexpr u64 TAG_EXT = 0xffff000000000000ull, TAG_USERDATA = TAG_EXT | 4ull;
static constexpr u64 VAL_FALSE = TAG_BOOL, VAL_TRUE = TAG_BOOL | 1ull;

struct LuaTable;
struct LuaString;
struct LuaProto;
struct LuaClosure;
struct LuaThread;
struct LuaFile;
struct LuaBuffer;
struct LuaCData;
struct LuaUserdata;
struct LuaCClosure;
struct FfiCallback;
struct lua_State;
struct Upval;
struct VM;

typedef int (*lua_CFunction)(lua_State* L);
typedef double lua_Number;
typedef ptrdiff_t lua_Integer;

struct luaL_Reg {
  const char* name;
  lua_CFunction func;
};

static inline bool isNum(u64 v) { return v < TAG_NIL; }
static inline bool isNil(u64 v) { return v == TAG_NIL; }
static inline bool isBool(u64 v) { return (v & ~1ull) == TAG_BOOL; }
static inline bool isLightUD(u64 v) { return (v & TAG_MASK) == TAG_LIGHTUD; }
static inline bool isTbl(u64 v) { return (v & TAG_MASK) == TAG_TBL; }
static inline bool isStr(u64 v) { return (v & TAG_MASK) == TAG_STR; }
static inline bool isFunc(u64 v) { return (v & TAG_MASK) == TAG_FUNC; }
static inline bool isCFunc(u64 v) { return (v & TAG_MASK) == TAG_CFUNC; }
static inline bool isThread(u64 v) { return (v & (TAG_MASK | 7ull)) == TAG_EXT; }
static inline bool isFile(u64 v) { return (v & (TAG_MASK | 7ull)) == (TAG_EXT | 1ull); }
static inline bool isBuffer(u64 v) { return (v & (TAG_MASK | 7ull)) == (TAG_EXT | 2ull); }
static inline bool isCData(u64 v) { return (v & (TAG_MASK | 7ull)) == (TAG_EXT | 3ull); }
static inline bool isUserdata(u64 v) { return (v & (TAG_MASK | 7ull)) == TAG_USERDATA; }
static inline bool isCClosure(u64 v) { return (v & (TAG_MASK | 7ull)) == (TAG_EXT | 5ull); }
static inline bool isTruthy(u64 v) { return v != TAG_NIL && v != VAL_FALSE; }
static inline u64 valNum(double d) {
  u64 u = vmF64Bits(d);
  return u >= TAG_NIL ? QNAN : u;
}
static inline double asNum(u64 v) { return vmBitsToF64(v); }
static inline u64 canonKey(u64 k) { return k == 0x8000000000000000ull ? 0ull : k; }
static inline u64 valBool(bool b) { return TAG_BOOL | (u64)b; }
static inline u64 valLightUD(void* p) { return TAG_LIGHTUD | ((u64)(uintptr_t)p & PAYLOAD); }
static inline u64 valTbl(LuaTable* t) { return TAG_TBL | ((u64)(uintptr_t)t & PAYLOAD); }
static inline u64 valStr(LuaString* s) { return TAG_STR | ((u64)(uintptr_t)s & PAYLOAD); }
static inline u64 valClosure(LuaClosure* c) { return TAG_FUNC | ((u64)(uintptr_t)c & PAYLOAD); }
static inline u64 valCFunc(u64 id) { return TAG_CFUNC | (id & PAYLOAD); }
static inline u64 valThread(LuaThread* th) { return TAG_EXT | ((u64)(uintptr_t)th & PAYLOAD); }
static inline u64 valFile(LuaFile* f) { return TAG_EXT | ((u64)(uintptr_t)f & PAYLOAD) | 1ull; }
static inline u64 valBuffer(LuaBuffer* b) { return TAG_EXT | ((u64)(uintptr_t)b & PAYLOAD) | 2ull; }
static inline u64 valCData(LuaCData* cd) { return TAG_EXT | ((u64)(uintptr_t)cd & PAYLOAD) | 3ull; }
static inline u64 valUserdata(LuaUserdata* u) { return TAG_USERDATA | ((u64)(uintptr_t)u & PAYLOAD); }
static inline u64 valCClosure(LuaCClosure* c) { return TAG_EXT | ((u64)(uintptr_t)c & PAYLOAD) | 5ull; }
static inline void* asLightUD(u64 v) { return (void*)(uintptr_t)((i64)(v << 16) >> 16); }
static inline LuaTable* asTbl(u64 v) { return (LuaTable*)(uintptr_t)(v & PAYLOAD); }
static inline LuaString* asStr(u64 v) { return (LuaString*)(uintptr_t)(v & PAYLOAD); }
static inline LuaClosure* asClosure(u64 v) { return (LuaClosure*)(uintptr_t)(v & PAYLOAD); }
static inline u64 asCFunc(u64 v) { return v & PAYLOAD; }
static inline LuaThread* asThread(u64 v) { return (LuaThread*)(uintptr_t)((v & PAYLOAD) & ~7ull); }
static inline LuaFile* asFile(u64 v) { return (LuaFile*)(uintptr_t)((v & PAYLOAD) & ~7ull); }
static inline LuaBuffer* asBuffer(u64 v) { return (LuaBuffer*)(uintptr_t)((v & PAYLOAD) & ~7ull); }
static inline LuaCData* asCData(u64 v) { return (LuaCData*)(uintptr_t)((v & PAYLOAD) & ~7ull); }
static inline LuaUserdata* asUserdata(u64 v) { return (LuaUserdata*)(uintptr_t)((v & PAYLOAD) & ~7ull); }
static inline LuaCClosure* asCClosure(u64 v) { return (LuaCClosure*)(uintptr_t)((v & PAYLOAD) & ~7ull); }
static inline bool rawLuaEq(u64 a, u64 b) { return (isNum(a) && isNum(b)) ? asNum(a) == asNum(b) : a == b; }
static inline double luaMod(double a, double b) { return a - std::floor(a / b) * b; }
static inline bool dblToInt64(double d, i64& out) {
  if (!std::isfinite(d) || std::trunc(d) != d)
    return false;
  if (d < -9223372036854775808.0 || d >= 9223372036854775808.0)
    return false;
  out = (i64)d;
  return true;
}

static bool parseNumberStr(const std::string& s, double& out) {
  const char* p = s.c_str();
  const char* endAll = p + s.size();
  while (p < endAll && std::isspace((unsigned char)*p))
    p++;
  if (p == endAll)
    return false;
  // Reject non-numeric prefixes like "inf" / "nan" that strtod accepts
  const char* q = p;
  if (*q == '+' || *q == '-')
    q++;
  if (q == endAll || (!std::isdigit((unsigned char)*q) && *q != '.'))
    return false;
  char* end = nullptr;
  out = std::strtod(p, &end);
  if (end == p)
    return false;
  while (end < endAll && std::isspace((unsigned char)*end))
    end++;
  return end == endAll;
}

static bool utf8Encode(u32 cp, std::string& out, bool lax = false) {
  if (!lax && (cp > 0x10FFFFu || (cp >= 0xD800u && cp <= 0xDFFFu)))
    return false;
  if (cp <= 0x7Fu) {
    out.push_back((char)cp);
  } else if (cp <= 0x7FFu) {
    out.push_back((char)(0xC0u | (cp >> 6)));
    out.push_back((char)(0x80u | (cp & 0x3Fu)));
  } else if (cp <= 0xFFFFu) {
    out.push_back((char)(0xE0u | (cp >> 12)));
    out.push_back((char)(0x80u | ((cp >> 6) & 0x3Fu)));
    out.push_back((char)(0x80u | (cp & 0x3Fu)));
  } else if (cp <= 0x1FFFFFu) {
    out.push_back((char)(0xF0u | (cp >> 18)));
    out.push_back((char)(0x80u | ((cp >> 12) & 0x3Fu)));
    out.push_back((char)(0x80u | ((cp >> 6) & 0x3Fu)));
    out.push_back((char)(0x80u | (cp & 0x3Fu)));
  } else if (lax && cp <= 0x3FFFFFFu) {
    out.push_back((char)(0xF8u | (cp >> 24)));
    out.push_back((char)(0x80u | ((cp >> 18) & 0x3Fu)));
    out.push_back((char)(0x80u | ((cp >> 12) & 0x3Fu)));
    out.push_back((char)(0x80u | ((cp >> 6) & 0x3Fu)));
    out.push_back((char)(0x80u | (cp & 0x3Fu)));
  } else if (lax && cp <= 0x7FFFFFFFu) {
    out.push_back((char)(0xFCu | (cp >> 30)));
    out.push_back((char)(0x80u | ((cp >> 24) & 0x3Fu)));
    out.push_back((char)(0x80u | ((cp >> 18) & 0x3Fu)));
    out.push_back((char)(0x80u | ((cp >> 12) & 0x3Fu)));
    out.push_back((char)(0x80u | ((cp >> 6) & 0x3Fu)));
    out.push_back((char)(0x80u | (cp & 0x3Fu)));
  } else {
    return false;
  }
  return true;
}

static bool utf8Decode(const char* s, size_t len, size_t pos, u32& cp, size_t& nextPos, bool lax = false) {
  if (pos >= len)
    return false;
  u8 c0 = (u8)s[pos];
  if (c0 < 0x80u) {
    cp = c0;
    nextPos = pos + 1;
    return true;
  }
  static const u32 kLimits[6] = {0, 0x80u, 0x800u, 0x10000u, 0x200000u, 0x4000000u};
  size_t need = 0;
  u32 res = 0;
  if ((c0 & 0xE0u) == 0xC0u) {
    need = 1;
    res = c0 & 0x1Fu;
  } else if ((c0 & 0xF0u) == 0xE0u) {
    need = 2;
    res = c0 & 0x0Fu;
  } else if ((c0 & 0xF8u) == 0xF0u) {
    need = 3;
    res = c0 & 0x07u;
  } else if (lax && (c0 & 0xFCu) == 0xF8u) {
    need = 4;
    res = c0 & 0x03u;
  } else if (lax && (c0 & 0xFEu) == 0xFCu) {
    need = 5;
    res = c0 & 0x01u;
  } else {
    return false;
  }
  if (pos + need >= len)
    return false;
  for (size_t i = 1; i <= need; i++) {
    u8 cc = (u8)s[pos + i];
    if ((cc & 0xC0u) != 0x80u)
      return false;
    res = (res << 6) | (cc & 0x3Fu);
  }
  if (res < kLimits[need])
    return false;  // overlong
  if (!lax && (res > 0x10FFFFu || (res >= 0xD800u && res <= 0xDFFFu)))
    return false;
  cp = res;
  nextPos = pos + need + 1;
  return true;
}

struct LuaString {
  std::string s;
  const char* ptr = nullptr;
  size_t len = 0;
  u32 propId = 0;  // interned property ID (1-based; 0 = not interned yet)
  u32 flags = 0;   // bit 0: marked, bit 1: immortal
  LuaString* nextAll = nullptr;
};

// ── Hidden Classes (Shapes) & Table Layout ──────────────────────────────────
static constexpr u32 SHAPE_EMPTY = 0;
static constexpr u32 SHAPE_DICT = 1;
static constexpr u32 MAX_SHAPE_SLOTS = 64;

struct Shape {
  u32 id = 0, nslots = 0;
  LuaTable* metatable = nullptr;
  bool isProto = false;
  bool hasNonNumSlot = false;
  u32 protoShape = 0;
  std::unordered_map<u32, u32> propSlot;         // propId -> slot index
  std::unordered_map<u32, u32> trans;            // propId -> next shapeId
  std::unordered_map<LuaTable*, u32> metaTrans;  // metatable -> next shapeId
  std::vector<u32> slotProp;                     // slot index -> propId (for next/pairs)
};

enum TableFlags : u32 {
  TF_HAS_META = 1u << 0,
  TF_NUM_MODE = 1u << 1,
  TF_MARKED = 1u << 2,
  TF_PROTO = 1u << 3,
  TF_ALIVE = 1u << 4,
  TF_BOOL_MODE = 1u << 5,
  TF_INT_MODE = 1u << 6,
  TF_GLOBAL = 1u << 7,
  TF_FINALIZED = 1u << 8,
  TF_HAS_GC = 1u << 9,
};

struct TableExtra {
  std::unordered_map<u64, u64> map;
  u64 iterKey = TAG_NIL;
  std::unordered_map<u64, u64>::iterator iterNext;
  bool iterValid = false;

  u64 get(u64 k) const {
    auto it = map.find(k);
    return it != map.end() ? it->second : TAG_NIL;
  }
  void set(u64 k, u64 v) {
    if (v == TAG_NIL) {
      auto it = map.find(k);
      if (it != map.end()) {
        if (iterValid && iterNext == it)
          iterNext = std::next(it);
        map.erase(it);
      }
      return;
    }
    auto it = map.find(k);
    if (it != map.end()) {
      it->second = v;
    } else {
      map.emplace(k, v);
      iterValid = false;
    }
  }
  void eraseIt(std::unordered_map<u64, u64>::iterator it) {
    if (iterValid && iterNext == it)
      iterNext = std::next(it);
    map.erase(it);
  }
};

// Standard-layout table accessed directly by JIT machine code via offsetof.
// numArr, boxArr, boolArr, and intArr are mutually exclusive (selected by TF_*_MODE).
struct LuaTable {
  union {
    double* numArr;
    u64* boxArr;
    u8* boolArr;  // 0 = nil, 1 = false, 2 = true
    i64* intArr;  // exact integers in [-2^48, 2^48] for private non-escaping tables
  };
  u64* slots;
  union {
    LuaTable* metatable;
    LuaTable* nextFree;
  };
  TableExtra* extra;
  u32 arrLen;
  u32 arrCap;
  u32 shapeId;
  u32 flags;
  u32 slotCap;
  u32 pad0;
  u64 inlineArr[4];
};
using TableHdr = LuaTable;
static_assert(std::is_standard_layout_v<LuaTable>, "LuaTable must be standard layout");
static_assert(sizeof(LuaTable) == 88, "LuaTable must be 88 bytes");

struct Upval {
  u64* loc;
  u64 closed;
  union {
    Upval* nextOpen;
    Upval* nextFree;
  };
  u32 flags;  // bit 0: marked, bit 1: alive, bit 2: mutated
  u32 pad;
};
static_assert(std::is_standard_layout_v<Upval>, "Upval must be standard layout");
static_assert(sizeof(Upval) == 32, "Upval must be 32 bytes");

struct LuaClosure {
  LuaProto* proto;
  Upval** upvals;
  union {
    LuaTable* env;  // nullptr => default globalVals fast path
    LuaClosure* nextFree;
  };
  u32 nupvals;
  u32 flags;  // bit 0: marked, bit 1: alive
  Upval* inlineUpvals[4];
};
static_assert(std::is_standard_layout_v<LuaClosure>, "LuaClosure must be standard layout");
static_assert(sizeof(LuaClosure) == 64, "LuaClosure must be 64 bytes");

// ── Bytecode Opcodes & Inline Caches ────────────────────────────────────────
static constexpr u16 MULTRET = 0xffffu;

enum BcOp : u8 {
  OP_LOADK,
  OP_MOVE,
  OP_GETGLOBAL,
  OP_SETGLOBAL,
  OP_GETUPVAL,
  OP_SETUPVAL,
  OP_CLOSE,
  OP_CLOSURE,
  OP_NEWTABLE,
  OP_NEWARR,  // a = dst, b = count (1..4), c = first src reg
  OP_GETTABLE,
  OP_SETTABLE,
  OP_GETI,      // a = dst, b = tbl reg, c = 1-based const int key
  OP_SETI,      // a = tbl reg, b = 1-based const int key, c = val reg
  OP_GETFIELD,  // a = dst, b = tbl reg, c = propIC index
  OP_SETFIELD,  // a = tbl reg, b = propIC index, c = val reg
  OP_SELF,      // a = dst base (R[a+1]=obj, R[a]=obj[field]), b = obj reg, c = propIC index
  OP_SETLIST,   // a = tbl reg, b = first reg, c = count (0 = MULTRET from vm->retBuf)
  OP_LEN,
  OP_ADD,
  OP_SUB,
  OP_MUL,
  OP_DIV,
  OP_MOD,
  OP_POW,
  OP_IDIV,
  OP_BAND,
  OP_BOR,
  OP_BXOR,
  OP_SHL,
  OP_SHR,
  OP_CONCAT,
  OP_NEG,
  OP_BNOT,
  OP_NOT,
  OP_EQ,
  OP_NE,
  OP_LT,
  OP_LE,
  OP_JMP,
  OP_JMPF,
  OP_JMPT,
  OP_FORPREP,
  OP_FORLOOP,
  OP_TFORLOOP,  // a = base (f, s, var), b = nvars, c = jump offset to loop body
  OP_CALL,      // a = base, b = nargs (or MULTRET-encoded via aux), c = callIC index
  OP_TAILCALL,  // a = base, b = nargs, c = callIC index (reuses frame in O(1) stack)
  OP_VARARG,    // a = dst, b = nwant (or MULTRET)
  OP_INTRIN,
  OP_RET,     // a = first reg, b = nres (0, 1, ..., or MULTRET with c = fixed prefix count)
  OP_TBC,     // a = reg to mark as to-be-closed (<close>)
  OP_GETENV,  // a = dst reg (current function/thread environment table or _G)
};

static inline bool isBinNumOp(u8 op) { return op >= OP_ADD && op <= OP_SHR; }
static inline bool isUnNumOp(u8 op) { return op == OP_NEG || op == OP_BNOT; }

enum IntrinId : u8 {
  IN_SQRT,
  IN_ABS,
  IN_FLOOR,
  IN_SIN,
  IN_COS,
  IN_MIN,
  IN_MAX,
  IN_BIT_TOBIT,
  IN_BIT_BNOT,
  IN_BIT_BSWAP,
  IN_BIT_BAND,
  IN_BIT_BOR,
  IN_BIT_BXOR,
  IN_BIT_LSHIFT,
  IN_BIT_RSHIFT,
  IN_BIT_ARSHIFT,
  IN_BIT_ROL,
  IN_BIT_ROR,
};

static inline u32 intrinArity(int id) {
  return (id == IN_MIN || id == IN_MAX || id >= IN_BIT_BAND) ? 2u : 1u;
}

enum CFuncId : u64 {
  CF_PRINT = 1,
  CF_TYPE,
  CF_TONUMBER,
  CF_TOSTRING,
  CF_ASSERT,
  CF_ERROR,
  CF_PCALL,
  CF_XPCALL,
  CF_LOAD,
  CF_LOADSTRING,
  CF_LOADFILE,
  CF_DOFILE,
  CF_REQUIRE,
  CF_SETFENV,
  CF_GETFENV,
  CF_COLLECTGARBAGE,
  CF_WARN,
  CF_PAIRS,
  CF_IPAIRS,
  CF_IPAIRS_ITER,
  CF_NEXT,
  CF_SELECT,
  CF_UNPACK,
  CF_RAWGET,
  CF_RAWSET,
  CF_RAWEQUAL,
  CF_RAWLEN,
  CF_SETMETATABLE,
  CF_GETMETATABLE,
  CF_NEWPROXY,
  CF_GCINFO,
  CF_MODULE,
  // coroutine
  CF_CORO_CREATE,
  CF_CORO_RESUME,
  CF_CORO_YIELD,
  CF_CORO_STATUS,
  CF_CORO_WRAP,
  CF_CORO_WRAP_RESUME,
  CF_CORO_RUNNING,
  CF_CORO_ISYIELDABLE,
  CF_CORO_CLOSE,
  // package
  CF_PKG_SEARCHPATH,
  CF_PKG_SEARCH_PRELOAD,
  CF_PKG_SEARCH_LUA,
  CF_PKG_SEARCH_C,
  CF_PKG_SEARCH_CROOT,
  CF_PKG_SEEALL,
  CF_PKG_LOADLIB,
  CF_PRELOAD_BUF,
  CF_PRELOAD_TBL_CLEAR,
  CF_PRELOAD_TBL_ISEMPTY,
  CF_PRELOAD_TBL_NKEYS,
  // math
  CF_MATH_ABS,
  CF_MATH_ACOS,
  CF_MATH_ASIN,
  CF_MATH_ATAN,
  CF_MATH_ATAN2,
  CF_MATH_CEIL,
  CF_MATH_COS,
  CF_MATH_COSH,
  CF_MATH_DEG,
  CF_MATH_EXP,
  CF_MATH_FLOOR,
  CF_MATH_FMOD,
  CF_MATH_FREXP,
  CF_MATH_LDEXP,
  CF_MATH_LOG,
  CF_MATH_LOG10,
  CF_MATH_MAX,
  CF_MATH_MIN,
  CF_MATH_MODF,
  CF_MATH_POW,
  CF_MATH_RAD,
  CF_MATH_RANDOM,
  CF_MATH_RANDOMSEED,
  CF_MATH_SIN,
  CF_MATH_SINH,
  CF_MATH_SQRT,
  CF_MATH_TAN,
  CF_MATH_TANH,
  CF_MATH_TYPE,
  CF_MATH_TOINTEGER,
  CF_MATH_ULT,
  // table
  CF_TBL_INSERT,
  CF_TBL_REMOVE,
  CF_TBL_CONCAT,
  CF_TBL_SORT,
  CF_TBL_MAXN,
  CF_TBL_FOREACH,
  CF_TBL_FOREACHI,
  CF_TBL_GETN,
  CF_TBL_MOVE,
  CF_TBL_PACK,
  CF_TBL_UNPACK,
  CF_TBL_NEW,
  CF_TBL_CLEAR,
  CF_TBL_ISEMPTY,
  CF_TBL_NKEYS,
  // string
  CF_STR_LEN,
  CF_STR_SUB,
  CF_STR_BYTE,
  CF_STR_CHAR,
  CF_STR_REP,
  CF_STR_REVERSE,
  CF_STR_LOWER,
  CF_STR_UPPER,
  CF_STR_FORMAT,
  CF_STR_FIND,
  CF_STR_MATCH,
  CF_STR_GMATCH,
  CF_STR_GMATCH_ITER,
  CF_STR_GSUB,
  CF_STR_PACK,
  CF_STR_UNPACK,
  CF_STR_PACKSIZE,
  CF_STR_DUMP,
  // utf8
  CF_UTF8_CHAR,
  CF_UTF8_CODES,
  CF_UTF8_CODES_ITER,
  CF_UTF8_CODES_ITER_LAX,
  CF_UTF8_CODEPOINT,
  CF_UTF8_LEN,
  CF_UTF8_OFFSET,
  // string.buffer
  CF_BUF_NEW,
  CF_BUF_PUT,
  CF_BUF_PUTF,
  CF_BUF_GET,
  CF_BUF_SET,
  CF_BUF_RESET,
  CF_BUF_SKIP,
  CF_BUF_TOSTRING,
  CF_BUF_LEN,
  CF_BUF_ENCODE,
  CF_BUF_DECODE,
  // debug
  CF_DBG_DEBUG,
  CF_DBG_TRACEBACK,
  CF_DBG_GETINFO,
  CF_DBG_GETUPVALUE,
  CF_DBG_SETUPVALUE,
  CF_DBG_GETMETATABLE,
  CF_DBG_SETMETATABLE,
  CF_DBG_GETFENV,
  CF_DBG_SETFENV,
  CF_DBG_GETLOCAL,
  CF_DBG_SETLOCAL,
  CF_DBG_SETHOOK,
  CF_DBG_GETHOOK,
  CF_DBG_UPVALUEID,
  CF_DBG_UPVALUEJOIN,
  CF_DBG_GETREGISTRY,
  // io / os
  CF_IO_OPEN,
  CF_IO_POPEN,
  CF_IO_CLOSE,
  CF_IO_READ,
  CF_IO_WRITE,
  CF_IO_FLUSH,
  CF_IO_LINES,
  CF_IO_TMPFILE,
  CF_IO_TYPE,
  CF_IO_INPUT,
  CF_IO_OUTPUT,
  CF_FILE_READ,
  CF_FILE_WRITE,
  CF_FILE_CLOSE,
  CF_FILE_FLUSH,
  CF_FILE_SEEK,
  CF_FILE_LINES,
  CF_FILE_LINES_ITER,
  CF_FILE_SETVBUF,
  CF_FILE_TOSTRING,
  CF_OS_CLOCK,
  CF_OS_TIME,
  CF_OS_EXIT,
  CF_OS_GETENV,
  CF_OS_REMOVE,
  CF_OS_RENAME,
  CF_OS_TMPNAME,
  CF_OS_DATE,
  CF_OS_DIFFTIME,
  CF_OS_EXECUTE,
  CF_OS_SETLOCALE,
  // jit (LuaJIT)
  CF_JIT_ON,
  CF_JIT_OFF,
  CF_JIT_STATUS,
  CF_JIT_FLUSH,
  CF_JIT_OPT_START,
  // ffi (LuaJIT)
  CF_FFI_OPEN,
  CF_FFI_CDEF,
  CF_FFI_NEW,
  CF_FFI_TYPEOF,
  CF_FFI_CAST,
  CF_FFI_SIZEOF,
  CF_FFI_ALIGNOF,
  CF_FFI_OFFSETOF,
  CF_FFI_ISTYPE,
  CF_FFI_METATYPE,
  CF_FFI_COPY,
  CF_FFI_FILL,
  CF_FFI_STRING,
  CF_FFI_GC,
  CF_FFI_ERRNO,
  CF_FFI_ABI,
  CF_FFI_LOAD,
  CF_FFI_CB_FREE,
  CF_FFI_CB_SET,
  // bit (LuaJIT)
  CF_BIT_BAND,
  CF_BIT_BOR,
  CF_BIT_BXOR,
  CF_BIT_BNOT,
  CF_BIT_LSHIFT,
  CF_BIT_RSHIFT,
  CF_BIT_ARSHIFT,
  CF_BIT_ROL,
  CF_BIT_ROR,
  CF_BIT_TOBIT,
  CF_BIT_TOHEX,
  CF_BIT_BSWAP,
  // bit32 (Lua 5.2)
  CF_BIT32_BAND,
  CF_BIT32_BOR,
  CF_BIT32_BXOR,
  CF_BIT32_BNOT,
  CF_BIT32_BTEST,
  CF_BIT32_LSHIFT,
  CF_BIT32_RSHIFT,
  CF_BIT32_ARSHIFT,
  CF_BIT32_LROTATE,
  CF_BIT32_RROTATE,
  CF_BIT32_EXTRACT,
  CF_BIT32_REPLACE,
};

struct BC {
  u8 op = 0, a = 0;
  u16 b = 0;
  i32 c = 0;
};

static constexpr u32 IC_UNINIT = ~0u;
static constexpr u32 MAX_PIC = 4;

enum PropKind : u8 {
  PK_NONE = 0,
  PK_OWN = 1,
  PK_PROTO = 2,
};

struct PropICEntry {
  u64 cachedVal = TAG_NIL;
  u32 shapeId = IC_UNINIT;
  u32 slot = 0;
  u32 epoch = 0;
  u8 kind = PK_NONE;
  u8 valKind = 0;  // 0=unseen, 1=num, 2=tbl, 3=bool, 4=other/mixed
  u8 hasMeta = 0;
  u8 pad = 0;
};
static_assert(sizeof(PropICEntry) == 24, "PropICEntry must be 24 bytes");

struct PropIC {
  LuaString* key = nullptr;
  u32 propId = 0;
  u8 count = 0;
  bool mega = false;
  PropICEntry entries[MAX_PIC];
};

enum ElemKind : u8 {
  EK_NONE = 0,
  EK_NUM = 1,
  EK_BOX = 2,
  EK_MIXED = 3,
  EK_CDATA_F64 = 4,
  EK_CDATA_I32 = 5,
  EK_CDATA_U8 = 6,
};

struct ElemIC {
  u8 kind = EK_NONE;
  u8 valKind = 0;  // 0=unseen, 1=num, 2=tbl, 3=bool, 4=mixed
};

struct CallIC {
  u16 nwant = 1;
  bool hasMultArg = false;
  u8 count = 0;
  bool mega = false;
  bool isMethod = false;
  u64 targets[MAX_PIC] = {0, 0, 0, 0};  // observed callee LuaVal (closure or cfunc)
};

struct UpvalDesc {
  bool inStack = false;
  bool mutated = false;
  u32 idx = 0;
};

using JitEntryFn = u64 (*)(VM*, LuaClosure*, u64*, u64);

struct LocalVarInfo {
  std::string name;
  u32 reg = 0;
  u32 startPc = 0;
  u32 endPc = 0;
};

struct LuaProto {
  std::string name;
  std::string source;
  u32 lineDefined = 0, lastLineDefined = 0;
  u32 nparams = 0, nregs = 0, callCount = 0, closureCount = 0, deoptCount = 0;
  bool isVararg = false, hasLoops = false, hasFieldOpsInLoop = false, hasCalls = false, capturesOwnLocals = false;
  bool jitTried = false, isNumeric = false, hasCustomEnv = false, hasTailCall = false, hasTBC = false;
  LuaClosure* singleClosure = nullptr;
  JitEntryFn jitEntry = nullptr;
  std::vector<BC> code;
  std::vector<u32> lines;
  std::vector<u64> consts;
  std::vector<UpvalDesc> upvalDescs;
  std::vector<std::string> upvalNames;
  std::vector<LocalVarInfo> localVars;
  std::vector<LuaProto*> subProtos;
  std::vector<PropIC> propICs;
  std::vector<ElemIC> elemICs;
  std::vector<CallIC> callICs;
  struct ForOsrEntry {
    JitEntryFn fn = nullptr;
    bool tried = false;
  };
  std::unordered_map<u32, ForOsrEntry> forOsr;
  std::unordered_map<u32, u32> backEdgeCount;
};

// ── Debug Hooks, Coroutines, File Handles, Buffers & FFI CData ──────────────
enum HookBits : u8 {
  HOOK_CALL = 1u << 0,
  HOOK_RET = 1u << 1,
  HOOK_LINE = 1u << 2,
  HOOK_COUNT = 1u << 3,
};

struct HookState {
  u64 fn = TAG_NIL;
  u8 mask = 0;
  u32 count = 0;
  u32 counter = 0;
  u32 lastLine = 0;
  bool active = false;
};

enum CoroStatus : u8 {
  CORO_SUSPENDED = 0,
  CORO_RUNNING = 1,
  CORO_NORMAL = 2,
  CORO_DEAD = 3,
};

struct CallFrame {
  LuaClosure* cl = nullptr;
  size_t base = 0;
  size_t pc = 0;
  u16 retDst = 0;
  u16 nwant = 0;
  u8 callKind = 0;  // 0 = normal call, 1 = OP_TFORLOOP
  i32 tforOff = 0;
  bool isPcall = false;
  bool pcallTail = false;
  u64 pcallHandler = TAG_NIL;
  size_t pcallBaseVTop = 0;
  size_t pcallTbcSize = 0;
  const char* callName = nullptr;
  const char* callNameWhat = nullptr;
  std::vector<u64> varargs;
};

struct LuaThread {
  std::vector<u64> vstack;
  size_t vtop = 0;
  std::vector<CallFrame> frames;
  std::vector<size_t> tbcList;
  Upval* openUpvals = nullptr;
  LuaClosure* entryFn = nullptr;
  LuaTable* env = nullptr;
  CoroStatus status = CORO_SUSPENDED;
  bool started = false;
  bool hasDeadErr = false;
  u64 deadErr = TAG_NIL;
  u32 nonYieldableDepth = 0;
  HookState hook;
  u32 flags = 0;  // bit 0: marked, bit 1: alive
  LuaThread* nextAll = nullptr;
};

struct LuaFile {
  FILE* fp = nullptr;
  bool closed = false;
  bool isStd = false;
  bool isPipe = false;
  u32 flags = 0;  // bit 0: marked, bit 1: alive
  LuaFile* nextAll = nullptr;
};

struct LuaBuffer {
  std::string data;
  size_t rpos = 0;
  u32 flags = 0;  // bit 0: marked, bit 1: alive
  LuaBuffer* nextAll = nullptr;
  size_t len() const { return data.size() - rpos; }
  void compact() {
    if (rpos == data.size()) {
      data.clear();
      rpos = 0;
    } else if (rpos > 4096 && rpos * 2 > data.size()) {
      data.erase(0, rpos);
      rpos = 0;
    }
  }
};

// ── LuaJIT FFI C Types & CData ──────────────────────────────────────────────
enum CTypeKind : u8 {
  CT_VOID = 0,
  CT_BOOL,
  CT_I8,
  CT_U8,
  CT_I16,
  CT_U16,
  CT_I32,
  CT_U32,
  CT_I64,
  CT_U64,
  CT_F32,
  CT_F64,
  CT_COMPLEX_F32,
  CT_COMPLEX_F64,
  CT_PTR,
  CT_ARRAY,
  CT_STRUCT,
  CT_UNION,
  CT_ENUM,
  CT_FUNC,
};

enum BuiltinCTypeId : u32 {
  CTID_VOID = 0,
  CTID_BOOL = 1,
  CTID_I8 = 2,
  CTID_U8 = 3,
  CTID_I16 = 4,
  CTID_U16 = 5,
  CTID_I32 = 6,
  CTID_U32 = 7,
  CTID_I64 = 8,
  CTID_U64 = 9,
  CTID_F32 = 10,
  CTID_F64 = 11,
  CTID_VOID_PTR = 12,
  CTID_CHAR_PTR = 13,
  CTID_CCHAR_PTR = 14,
  CTID_COMPLEX_F32 = 15,
  CTID_COMPLEX_F64 = 16,
};

struct CField {
  std::string name;
  u32 ctypeId = 0;
  u32 offset = 0;
  u8 bitOffset = 0;
  u8 bitWidth = 0;
};

struct CType {
  CTypeKind kind = CT_VOID;
  std::string name;
  u32 size = 0;
  u32 align = 1;
  u32 elemType = 0;  // pointee (CT_PTR), element (CT_ARRAY), return type (CT_FUNC)
  u32 nelem = 0;     // element count (CT_ARRAY)
  bool isVla = false;
  bool isConst = false;
  bool isPtrConst = false;
  bool isVararg = false;
  bool isComplete = true;
  std::vector<CField> fields;
  std::vector<u32> paramTypes;
  LuaTable* metatype = nullptr;
};

enum CDataKind : u8 {
  CD_VALUE = 0,
  CD_CTYPE = 1,
  CD_CLIB = 2,
  CD_CFUNC = 3,
};

struct FfiCallback {
  VM* vm = nullptr;
  u32 funcTypeId = 0;
  u64 luaFn = TAG_NIL;
  void* codePtr = nullptr;
  std::unique_ptr<JitImage> img;
  bool freed = false;
};

struct alignas(8) LuaUserdata {
  void* data = nullptr;
  size_t size = 0;
  LuaTable* metatable = nullptr;
  LuaTable* env = nullptr;
  u32 flags = 0;  // bit 0: marked, bit 1: alive, bit 2: finalized, bit 4: newproxy
  LuaUserdata* nextAll = nullptr;
};

struct alignas(8) LuaCClosure {
  lua_CFunction fn = nullptr;
  std::vector<u64> upvals;
  LuaTable* env = nullptr;
  u32 flags = 0;  // bit 0: marked, bit 1: alive
  LuaCClosure* nextAll = nullptr;
};

struct CCallFrame {
  size_t base = 0;
  LuaCClosure* cl = nullptr;
};

struct lua_State {
  VM* vm = nullptr;
  std::vector<u64> stack;
  std::vector<CCallFrame> frames;
  size_t base() const { return frames.empty() ? 0 : frames.back().base; }
};

// Standard Lua 5.1/5.4 C API constants
static constexpr int LUA_TNONE = -1;
static constexpr int LUA_TNIL = 0;
static constexpr int LUA_TBOOLEAN = 1;
static constexpr int LUA_TLIGHTUSERDATA = 2;
static constexpr int LUA_TNUMBER = 3;
static constexpr int LUA_TSTRING = 4;
static constexpr int LUA_TTABLE = 5;
static constexpr int LUA_TFUNCTION = 6;
static constexpr int LUA_TUSERDATA = 7;
static constexpr int LUA_TTHREAD = 8;
static constexpr int LUA_MULTRET = -1;
static constexpr int LUA_REGISTRYINDEX = -10000;
static constexpr int LUA_ENVIRONINDEX = -10001;
static constexpr int LUA_GLOBALSINDEX = -10002;
static constexpr int LUA_OK = 0;
static constexpr int LUA_YIELD = 1;
static constexpr int LUA_ERRRUN = 2;
static constexpr int LUA_ERRSYNTAX = 3;
static constexpr int LUA_ERRMEM = 4;
static constexpr int LUA_ERRERR = 5;
static inline int lua_upvalueindex(int i) { return LUA_GLOBALSINDEX - i; }

// Standard-layout CData header accessed directly by JIT machine code for typed array fast paths.
struct LuaCData {
  void* ptr;          // data pointer (&inlineVal, heap buffer, view), dlHandle, or fnPtr
  u64 inlineVal;      // inline storage for <= 8-byte scalars & pointers
  u32 ctypeId;        // index in VM::ctypes
  u32 nelem;          // element count for CT_ARRAY/VLA (0 for scalars/pointers)
  u32 byteSize;       // total byte size
  u8 kind;            // CDataKind
  u8 elemKind;        // ElemKind shortcut for JIT typed-array fast path (EK_CDATA_* or 0)
  u8 ownsMem;         // 1 = std::free(ptr) on GC sweep
  u8 flags;           // bit 0: marked, bit 1: alive, bit 2: finalized, bit 3: inFinList
  LuaCData* anchor;   // parent allocation kept alive by view
  u64 gcFin;          // custom finalizer from ffi.gc(cd, fn) or TAG_NIL
  FfiCallback* cb;    // non-null for JIT-compiled FFI callbacks
  LuaCData* nextAll;  // GC sweep list
};
static_assert(std::is_standard_layout_v<LuaCData>, "LuaCData must be standard layout");
static_assert(alignof(LuaThread) >= 8 && alignof(LuaFile) >= 8 && alignof(LuaBuffer) >= 8 &&
                  alignof(LuaCData) >= 8 && alignof(LuaUserdata) >= 8 && alignof(LuaCClosure) >= 8,
              "TAG_EXT objects must be at least 8-byte aligned");

struct InterpFrame {
  LuaClosure* cl = nullptr;
  size_t pc = 0;
  size_t base = 0;
  const u64* varargPtr = nullptr;
  u64 nvarargs = 0;
  const char* callName = nullptr;
  const char* callNameWhat = nullptr;
};

struct TbcSlot {
  size_t idx = 0;      // index in VM::vstack (when ptr == nullptr)
  u64* ptr = nullptr;  // non-null for JIT stack slot
  u32 reg = 0;         // register index in JIT frame
};

// ── VM Runtime ──────────────────────────────────────────────────────────────
struct ErrFrame {
  jmp_buf env;
  ErrFrame* prev = nullptr;
  VmGcFrame* savedGcTop = nullptr;
  u32 savedGcInhibit = 0;
  u32 savedCallDepth = 0;
  size_t savedVTop = 0;
  size_t savedTbcSize = 0;
  LuaThread* savedThread = nullptr;
  size_t savedThVTop = 0;
  size_t savedThFrames = 0;
  size_t savedThTbcSize = 0;
  u32 savedThNonYield = 0;
  size_t savedThreadStackSize = 0;
  size_t savedInterpStackSize = 0;
  size_t savedCStackSize = 0;
  size_t savedCFramesSize = 0;
  u64 errHandler = TAG_NIL;
  bool isResumeFrame = false;
  bool caughtByThreadPcall = false;
};

struct VM {
  VmSlabPool<LuaTable, 4096> tblPool;
  VmSlabPool<LuaClosure, 1024> clPool;
  VmSlabPool<Upval, 1024> uvPool;
  LuaThread* allThreads = nullptr;
  LuaFile* allFiles = nullptr;
  LuaBuffer* allBuffers = nullptr;
  LuaCData* allCData = nullptr;
  LuaUserdata* allUserdata = nullptr;
  LuaCClosure* allCClosures = nullptr;
  LuaString* allStrings = nullptr;
  size_t strCount = 0;
  size_t strBytes = 0;
  size_t strGcThreshold = 4 * 1024 * 1024;
  std::vector<std::unique_ptr<LuaProto>> protos;
  std::unordered_map<std::string_view, LuaString*> internStr;
  std::vector<Shape> shapes;
  std::vector<LuaString*> propStrs;  // 1-based propId -> LuaString*
  std::unordered_map<std::string, u32> globalIdx;
  std::deque<u64> globalVals;
  std::vector<LuaString*> globalNames;
  std::vector<std::unique_ptr<JitImage>> jitImages;

  // Fast bump-pointer slab for inline JIT table allocation (capped by gcThreshold)
  LuaTable* tblBump = nullptr;
  LuaTable* tblBumpEnd = nullptr;
  LuaTable* tblBumpStart = nullptr;

  // GC state
  VmGcFrame* gcTop = nullptr;
  Upval* openUpvals = nullptr;
  size_t gcThreshold = 262144;
  u32 gcInhibit = 0;
  bool gcStopped = false;
  u32 gcPause = 200;
  u32 gcStepMul = 200;
  size_t gcStepWork = 0;
  u32 protoEpoch = 1;
  u64 numSlotEpoch = 1;
  bool anyArithMeta = false;
  bool anyTblMeta = false;
  bool anyCData = false;
  bool warnOn = false;
  std::vector<LuaTable*> weakTables;
  std::vector<LuaTable*> gcFinList;
  std::vector<LuaCData*> cdataFinList;
  std::vector<TbcSlot> tbcList;

  // FFI type registry & dlopen handles
  std::vector<CType> ctypes;
  std::unordered_map<std::string, u32> ffiTypedefs;
  std::unordered_map<std::string, u32> ffiTags;
  std::unordered_map<std::string, u32> ffiFuncs;
  std::unordered_map<std::string, u32> ffiVars;
  std::unordered_map<std::string, std::string> ffiAsmRedir;
  std::unordered_map<std::string, i64> ffiEnums;
  std::unordered_map<u64, u32> ffiPtrCache;
  std::vector<void*> ffiDlHandles;
  std::vector<LuaCData*> ffiPinnedCbs;
  LuaTable* ffiTbl = nullptr;
  LuaCData* ffiC = nullptr;
  std::unique_ptr<lua_State> cState;

  // Debug hook & registry
  HookState hook;
  LuaTable* registryTbl = nullptr;
  LuaTable* jitTbl = nullptr;
  LuaTable* packageSearchers = nullptr;

  // Interpreter value stack, active call/thread stacks & multi-return buffer
  std::vector<u64> vstack;
  size_t vtop = 0;
  std::vector<u64> retBuf;
  u64* retBufData = nullptr;
  u32 nret = 0;
  std::vector<LuaThread*> threadStack;
  std::vector<InterpFrame> interpStack;

  // Error handling (pcall/xpcall/error/coroutine.resume)
  ErrFrame* errTop = nullptr;
  u64 errVal = TAG_NIL;
  u32 callDepth = 0;
  int activeErrCFrames = 0;
  const char* pendingCallName = nullptr;
  const char* pendingCallNameWhat = nullptr;
  bool curCallIsMethod = false;
  bool directFromPcall = false;

  // Cached metamethod strings, tables & helper protos
  LuaString *sIdx = nullptr, *sNewIdx = nullptr, *sAdd = nullptr, *sSub = nullptr, *sMul = nullptr;
  LuaString *sDiv = nullptr, *sMod = nullptr, *sPow = nullptr, *sUnm = nullptr, *sEq = nullptr;
  LuaString *sLt = nullptr, *sLe = nullptr, *sConcat = nullptr, *sLen = nullptr, *sCall = nullptr;
  LuaString *sToStr = nullptr, *sMetatable = nullptr, *sMode = nullptr;
  LuaString *sIdiv = nullptr, *sBand = nullptr, *sBor = nullptr, *sBxor = nullptr, *sBnot = nullptr;
  LuaString *sShl = nullptr, *sShr = nullptr, *sPairs = nullptr, *sIpairs = nullptr;
  LuaString *sGc = nullptr, *sName = nullptr, *sClose = nullptr;
  LuaTable* globalTbl = nullptr;
  LuaTable* strMeta = nullptr;
  LuaTable* fileMeta = nullptr;
  LuaTable* bufMeta = nullptr;
  LuaTable* bufModTbl = nullptr;
  LuaTable* lightUdMeta = nullptr;
  LuaTable* nilMeta = nullptr;
  LuaTable* boolMeta = nullptr;
  LuaTable* numMeta = nullptr;
  LuaTable* funcMeta = nullptr;
  LuaTable* threadMeta = nullptr;
  LuaTable* argTbl = nullptr;
  LuaTable* packageTbl = nullptr;
  LuaTable* packageLoaded = nullptr;
  LuaTable* packagePreload = nullptr;
  LuaFile *ioStdin = nullptr, *ioStdout = nullptr, *ioStderr = nullptr;
  LuaFile *ioDefaultIn = nullptr, *ioDefaultOut = nullptr;
  LuaProto *wrapProto = nullptr, *gmatchProto = nullptr, *linesProto = nullptr;

  // RNG state for math.random (xoshiro256**)
  u64 rngS[4] = {};

  // JIT / CLI config
  std::unique_ptr<Target> target;
  bool interpOnly = false, forceJit = false, dumpIr = false, verifyIr = false, silentPrint = false;
  bool jitEnabled = true;
  u32 jitThreshold = 2, jitCompiled = 0, interpWarmupDepth = 0;
  double startTimeMs = 0.0;

  static inline u64 rotl64(u64 x, int k) { return (x << k) | (x >> (64 - k)); }
  u64 nextRand() {
    u64 res = rotl64(rngS[1] * 5ull, 7) * 9ull;
    u64 t = rngS[1] << 17;
    rngS[2] ^= rngS[0];
    rngS[3] ^= rngS[1];
    rngS[1] ^= rngS[2];
    rngS[0] ^= rngS[3];
    rngS[2] ^= t;
    rngS[3] = rotl64(rngS[3], 45);
    return res;
  }
  void seedRand(u64 s1, u64 s2) {
    rngS[0] = s1;
    rngS[1] = 0xffull;
    rngS[2] = s2;
    rngS[3] = 0ull;
    for (int i = 0; i < 16; i++)
      nextRand();
  }

  void markAnyCData() {
    if (anyCData)
      return;
    anyCData = true;
    for (auto& p : protos) {
      if (p->jitEntry) {
        p->jitEntry = nullptr;
        p->jitTried = false;
        p->forOsr.clear();
      }
    }
  }

  VM() : startTimeMs(vmNowMs()) {
    vstack.resize(65536, TAG_NIL);
    retBuf.resize(256, TAG_NIL);
    retBufData = retBuf.data();
    // Shape 0 = empty, Shape 1 = dictionary mode
    shapes.push_back(Shape{SHAPE_EMPTY, 0, nullptr, false, false, 0, {}, {}, {}, {}});
    shapes.push_back(Shape{SHAPE_DICT, 0, nullptr, false, true, 0, {}, {}, {}, {}});
    propStrs.push_back(nullptr);  // 0 unused

    auto mkImmStr = [&](const char* s) {
      LuaString* ls = makeStr(s);
      ls->flags |= 2u;
      return ls;
    };
    sIdx = mkImmStr("__index");
    sNewIdx = mkImmStr("__newindex");
    sAdd = mkImmStr("__add");
    sSub = mkImmStr("__sub");
    sMul = mkImmStr("__mul");
    sDiv = mkImmStr("__div");
    sMod = mkImmStr("__mod");
    sPow = mkImmStr("__pow");
    sUnm = mkImmStr("__unm");
    sEq = mkImmStr("__eq");
    sLt = mkImmStr("__lt");
    sLe = mkImmStr("__le");
    sConcat = mkImmStr("__concat");
    sLen = mkImmStr("__len");
    sCall = mkImmStr("__call");
    sToStr = mkImmStr("__tostring");
    sMetatable = mkImmStr("__metatable");
    sMode = mkImmStr("__mode");
    sIdiv = mkImmStr("__idiv");
    sBand = mkImmStr("__band");
    sBor = mkImmStr("__bor");
    sBxor = mkImmStr("__bxor");
    sBnot = mkImmStr("__bnot");
    sShl = mkImmStr("__shl");
    sShr = mkImmStr("__shr");
    sPairs = mkImmStr("__pairs");
    sIpairs = mkImmStr("__ipairs");
    sGc = mkImmStr("__gc");
    sName = mkImmStr("__name");
    sClose = mkImmStr("__close");

    seedRand(1ull, 0ull);
    initStdLib();
    target = vmMakeHostTarget(true);
  }
  ~VM() {
    while (allThreads) {
      LuaThread* next = allThreads->nextAll;
      delete allThreads;
      allThreads = next;
    }
    while (allFiles) {
      LuaFile* next = allFiles->nextAll;
      if (!allFiles->closed && !allFiles->isStd && allFiles->fp) {
        if (allFiles->isPipe)
          ::pclose(allFiles->fp);
        else
          std::fclose(allFiles->fp);
      }
      delete allFiles;
      allFiles = next;
    }
    while (allBuffers) {
      LuaBuffer* next = allBuffers->nextAll;
      delete allBuffers;
      allBuffers = next;
    }
    while (allCData) {
      LuaCData* next = allCData->nextAll;
      if (allCData->cb)
        delete allCData->cb;
      if (allCData->ownsMem && allCData->ptr)
        std::free(allCData->ptr);
      delete allCData;
      allCData = next;
    }
    while (allUserdata) {
      LuaUserdata* next = allUserdata->nextAll;
      if (allUserdata->data)
        std::free(allUserdata->data);
      delete allUserdata;
      allUserdata = next;
    }
    while (allCClosures) {
      LuaCClosure* next = allCClosures->nextAll;
      delete allCClosures;
      allCClosures = next;
    }
#ifndef RIVR_NO_DLOPEN
    for (void* h : ffiDlHandles)
      if (h)
        ::dlclose(h);
#endif
    internStr.clear();
    while (allStrings) {
      LuaString* next = allStrings->nextAll;
      delete allStrings;
      allStrings = next;
    }
    tblPool.forEachChunk([](LuaTable* c, size_t n) {
      for (size_t i = 0; i < n; i++)
        if (c[i].flags & TF_ALIVE)
          freeTableContents(&c[i]);
    });
    clPool.forEachChunk([](LuaClosure* c, size_t n) {
      for (size_t i = 0; i < n; i++)
        if ((c[i].flags & 2u) && c[i].upvals && c[i].upvals != c[i].inlineUpvals)
          std::free(c[i].upvals);
    });
  }

  static void freeTableContents(LuaTable* t) {
    if (t->flags & TF_NUM_MODE) {
      if (t->numArr)
        std::free(t->numArr);
    } else if (t->flags & TF_BOOL_MODE) {
      if (t->boolArr)
        std::free(t->boolArr);
    } else if (t->boxArr && t->boxArr != t->inlineArr) {
      std::free(t->boxArr);
    }
    if (t->slots)
      std::free(t->slots);
    if (t->extra)
      delete t->extra;
    t->boxArr = nullptr;
    t->arrLen = t->arrCap = 0;
    t->slots = nullptr;
    t->extra = nullptr;
    t->flags = 0;
  }

  LuaString* makeStr(const std::string& s) {
    if (auto it = internStr.find(std::string_view(s)); it != internStr.end())
      return it->second;
    LuaString* ls = new LuaString{s, nullptr, 0, 0, 0, allStrings};
    ls->ptr = ls->s.data();
    ls->len = ls->s.size();
    allStrings = ls;
    strCount++;
    strBytes += sizeof(LuaString) + ls->s.size();
    internStr.emplace(std::string_view(ls->s), ls);
    return ls;
  }
  u32 internProp(LuaString* ls) {
    if (ls->propId)
      return ls->propId;
    u32 id = (u32)propStrs.size();
    ls->propId = id;
    propStrs.push_back(ls);
    return id;
  }
  u32 internProp(const std::string& s) { return internProp(makeStr(s)); }

  void markShapeNonNum(u32 sid) {
    if (sid != SHAPE_DICT && !shapes[sid].hasNonNumSlot) {
      shapes[sid].hasNonNumSlot = true;
      numSlotEpoch++;
    }
  }
  u32 transitionShape(u32 sid, u32 pid) {
    if (sid == SHAPE_DICT)
      return SHAPE_DICT;
    auto it = shapes[sid].trans.find(pid);
    if (it != shapes[sid].trans.end()) {
      if (shapes[sid].hasNonNumSlot)
        markShapeNonNum(it->second);
      return it->second;
    }
    if (shapes[sid].nslots >= MAX_SHAPE_SLOTS)
      return SHAPE_DICT;
    Shape ns = shapes[sid];
    ns.id = (u32)shapes.size();
    ns.protoShape = 0;
    ns.trans.clear();
    ns.metaTrans.clear();
    ns.propSlot[pid] = ns.nslots++;
    ns.slotProp.push_back(pid);
    shapes[sid].trans[pid] = ns.id;
    shapes.push_back(std::move(ns));
    return (u32)shapes.size() - 1;
  }
  u32 transitionMeta(u32 sid, LuaTable* mt) {
    if (sid == SHAPE_DICT || shapes[sid].metatable == mt)
      return sid;
    auto it = shapes[sid].metaTrans.find(mt);
    if (it != shapes[sid].metaTrans.end()) {
      if (shapes[sid].hasNonNumSlot)
        markShapeNonNum(it->second);
      return it->second;
    }
    Shape ns = shapes[sid];
    ns.id = (u32)shapes.size();
    ns.metatable = mt;
    ns.protoShape = 0;
    ns.trans.clear();
    ns.metaTrans.clear();
    shapes[sid].metaTrans[mt] = ns.id;
    shapes.push_back(std::move(ns));
    return (u32)shapes.size() - 1;
  }
  void markProtoTable(LuaTable* t) {
    if (t->flags & TF_PROTO)
      return;
    t->flags |= TF_PROTO;
    if (t->shapeId != SHAPE_DICT && !shapes[t->shapeId].isProto) {
      u32 sid = t->shapeId;
      if (!shapes[sid].protoShape) {
        Shape ns = shapes[sid];
        ns.id = (u32)shapes.size();
        ns.isProto = true;
        ns.protoShape = ns.id;
        ns.trans.clear();
        ns.metaTrans.clear();
        shapes[sid].protoShape = ns.id;
        shapes.push_back(std::move(ns));
      } else if (shapes[sid].hasNonNumSlot) {
        markShapeNonNum(shapes[sid].protoShape);
      }
      t->shapeId = shapes[sid].protoShape;
    }
  }

  // ── GC Mark & Sweep (with Weak Tables, Threads, Files) ────────────────────
  u8 getWeakMode(LuaTable* t) {
    if (!t->metatable)
      return 0;
    u64 mv = rawGetStr(t->metatable, sMode);
    if (!isStr(mv))
      return 0;
    const std::string& ms = asStr(mv)->s;
    u8 wm = 0;
    if (ms.find('k') != std::string::npos)
      wm |= 1;
    if (ms.find('v') != std::string::npos)
      wm |= 2;
    return wm;
  }
  static bool isMarkedOrImmortal(u64 v) {
    if (isTbl(v))
      return (asTbl(v)->flags & TF_MARKED) != 0;
    if (isFunc(v))
      return (asClosure(v)->flags & 1u) != 0;
    if (isThread(v))
      return (asThread(v)->flags & 1u) != 0;
    if (isFile(v))
      return (asFile(v)->flags & 1u) != 0;
    if (isBuffer(v))
      return (asBuffer(v)->flags & 1u) != 0;
    if (isCData(v))
      return (asCData(v)->flags & 1u) != 0;
    if (isUserdata(v))
      return (asUserdata(v)->flags & 1u) != 0;
    if (isCClosure(v))
      return (asCClosure(v)->flags & 1u) != 0;
    return true;
  }
  void markFile(LuaFile* f) {
    if (f)
      f->flags |= 1u;
  }
  void markBuffer(LuaBuffer* b) {
    if (b)
      b->flags |= 1u;
  }
  void markCData(LuaCData* cd) {
    while (cd && !(cd->flags & 1u)) {
      cd->flags |= 1u;
      if (cd->gcFin != TAG_NIL)
        markVal(cd->gcFin);
      if (cd->cb && !cd->cb->freed && cd->cb->luaFn != TAG_NIL)
        markVal(cd->cb->luaFn);
      cd = cd->anchor;
    }
  }
  void markUserdata(LuaUserdata* ud) {
    if (!ud || (ud->flags & 1u))
      return;
    ud->flags |= 1u;
    if (ud->metatable)
      markTable(ud->metatable);
    if (ud->env)
      markTable(ud->env);
  }
  void markCClosure(LuaCClosure* ccl) {
    if (!ccl || (ccl->flags & 1u))
      return;
    ccl->flags |= 1u;
    if (ccl->env)
      markTable(ccl->env);
    for (u64 uv : ccl->upvals)
      markVal(uv);
  }
  void markStr(LuaString* s) {
    if (s)
      s->flags |= 1u;
  }
  void markThread(LuaThread* th) {
    if (!th || (th->flags & 1u))
      return;
    th->flags |= 1u;
    if (th->entryFn)
      markClosure(th->entryFn);
    if (th->env)
      markTable(th->env);
    markVal(th->deadErr);
    markVal(th->hook.fn);
    for (size_t i = 0; i < th->vtop && i < th->vstack.size(); i++)
      markVal(th->vstack[i]);
    for (const CallFrame& fr : th->frames) {
      if (fr.cl)
        markClosure(fr.cl);
      markVal(fr.pcallHandler);
      for (u64 v : fr.varargs)
        markVal(v);
    }
    for (Upval* uv = th->openUpvals; uv; uv = uv->nextOpen)
      markUpval(uv);
  }
  void markVal(u64 v) {
    if (v < TAG_TBL)
      return;
    if (isTbl(v))
      markTable(asTbl(v));
    else if (isStr(v))
      asStr(v)->flags |= 1u;
    else if (isFunc(v))
      markClosure(asClosure(v));
    else if (isThread(v))
      markThread(asThread(v));
    else if (isFile(v))
      markFile(asFile(v));
    else if (isBuffer(v))
      markBuffer(asBuffer(v));
    else if (isCData(v))
      markCData(asCData(v));
    else if (isUserdata(v))
      markUserdata(asUserdata(v));
    else if (isCClosure(v))
      markCClosure(asCClosure(v));
  }
  void markTable(LuaTable* t) {
    if (!t || (t->flags & TF_MARKED))
      return;
    t->flags |= TF_MARKED;
    if (t->metatable) {
      markTable(t->metatable);
      u8 wm = getWeakMode(t);
      if (wm != 0) {
        weakTables.push_back(t);
        // Strings have value semantics in weak tables; keep them marked while referenced
        if (!(t->flags & (TF_NUM_MODE | TF_BOOL_MODE | TF_INT_MODE)) && t->boxArr) {
          for (u32 i = 0; i < t->arrLen; i++)
            if (isStr(t->boxArr[i]))
              asStr(t->boxArr[i])->flags |= 1u;
        }
        if (t->slots && t->shapeId != SHAPE_DICT) {
          u32 ns = shapes[t->shapeId].nslots;
          for (u32 i = 0; i < ns; i++)
            if (isStr(t->slots[i]))
              asStr(t->slots[i])->flags |= 1u;
        }
        if (t->extra) {
          for (auto& kv : t->extra->map) {
            if (wm == 2)
              markVal(kv.first);
            else if (isStr(kv.first))
              asStr(kv.first)->flags |= 1u;
            if (isStr(kv.second))
              asStr(kv.second)->flags |= 1u;
          }
        }
        // wm == 1 (ephemeron) handled in fixpoint pass; wm == 3 marks neither
        return;
      }
    }
    if (!(t->flags & (TF_NUM_MODE | TF_BOOL_MODE | TF_INT_MODE)) && t->boxArr)
      for (u32 i = 0; i < t->arrLen; i++)
        markVal(t->boxArr[i]);
    if (t->slots && t->shapeId != SHAPE_DICT) {
      u32 ns = shapes[t->shapeId].nslots;
      for (u32 i = 0; i < ns; i++)
        markVal(t->slots[i]);
    }
    if (t->extra) {
      for (auto& kv : t->extra->map) {
        markVal(kv.first);
        markVal(kv.second);
      }
    }
  }
  void markUpval(Upval* uv) {
    if (!uv || (uv->flags & 1u))
      return;
    uv->flags |= 1u;
    markVal(*uv->loc);
  }
  void markClosure(LuaClosure* cl) {
    if (!cl || (cl->flags & 1u))
      return;
    cl->flags |= 1u;
    if (cl->env)
      markTable(cl->env);
    for (u32 i = 0; i < cl->nupvals; i++)
      if (cl->upvals[i])
        markUpval(cl->upvals[i]);
  }
  size_t gcLive() const { return tblPool.live + clPool.live + uvPool.live; }
  void syncTblBump() {
    if (tblBumpStart) {
      tblPool.live += (size_t)(tblBump - tblBumpStart);
      while (tblBump < tblBumpEnd) {
        tblBump->flags = 0;
        tblBump->nextFree = tblPool.freeList;
        tblPool.freeList = tblBump++;
      }
      tblBump = tblBumpStart = tblBumpEnd = nullptr;
    }
  }
  LuaTable* allocTableSlow() {
    constexpr size_t CHUNK = decltype(tblPool)::chunkSize();
    if (tblBumpStart) {
      tblPool.live += (size_t)(tblBump - tblBumpStart);
      tblBump = tblBumpStart = tblBumpEnd = nullptr;
    }
    if (!gcInhibit && !gcStopped && gcLive() >= gcThreshold)
      runGC();
    size_t live = gcLive();
    size_t budget = live < gcThreshold ? (gcThreshold - live) : 1;
    if (!tblPool.emptyChunks.empty()) {
      LuaTable* c = tblPool.allocChunk();
      size_t take = std::min<size_t>(CHUNK, budget);
      tblBumpStart = c;
      tblBump = c + 1;
      tblBumpEnd = c + take;
      return c;
    }
    if (tblPool.freeList && budget < CHUNK) {
      LuaTable* t = tblPool.freeList;
      tblPool.freeList = t->nextFree;
      t->nextFree = nullptr;
      tblPool.live++;
      return t;
    }
    if (budget >= CHUNK) {
      LuaTable* mem = tblPool.allocChunk();
      tblBumpStart = mem;
      tblBump = mem + 1;
      tblBumpEnd = mem + CHUNK;
      return mem;
    }
    if (tblPool.freeList) {
      LuaTable* t = tblPool.freeList;
      tblPool.freeList = t->nextFree;
      t->nextFree = nullptr;
      tblPool.live++;
      return t;
    }
    LuaTable* mem = tblPool.allocChunk();
    size_t take = std::min<size_t>(CHUNK, budget);
    tblBumpStart = mem;
    tblBump = mem + 1;
    tblBumpEnd = mem + take;
    return mem;
  }
  LuaTable* allocTableFast() {
    if (tblBump < tblBumpEnd)
      return tblBump++;
    return allocTableSlow();
  }
  void runGC() {
    syncTblBump();
    weakTables.clear();
    for (u64 v : globalVals)
      markVal(v);
    for (LuaString* gs : globalNames)
      markStr(gs);
    for (size_t i = 0; i < vtop; i++)
      markVal(vstack[i]);
    for (u32 i = 0; i < nret && i < retBuf.size(); i++)
      markVal(retBuf[i]);
    markVal(errVal);
    for (const TbcSlot& ts : tbcList)
      if (ts.ptr)
        markVal(*ts.ptr);
    for (LuaThread* th : threadStack)
      markThread(th);
    for (const InterpFrame& fr : interpStack)
      markClosure(fr.cl);
    if (globalTbl)
      markTable(globalTbl);
    if (strMeta)
      markTable(strMeta);
    if (fileMeta)
      markTable(fileMeta);
    if (bufMeta)
      markTable(bufMeta);
    if (bufModTbl)
      markTable(bufModTbl);
    if (lightUdMeta)
      markTable(lightUdMeta);
    if (nilMeta)
      markTable(nilMeta);
    if (boolMeta)
      markTable(boolMeta);
    if (numMeta)
      markTable(numMeta);
    if (funcMeta)
      markTable(funcMeta);
    if (threadMeta)
      markTable(threadMeta);
    if (argTbl)
      markTable(argTbl);
    if (packageTbl)
      markTable(packageTbl);
    if (packageLoaded)
      markTable(packageLoaded);
    if (packagePreload)
      markTable(packagePreload);
    if (packageSearchers)
      markTable(packageSearchers);
    if (registryTbl)
      markTable(registryTbl);
    if (jitTbl)
      markTable(jitTbl);
    if (ffiTbl)
      markTable(ffiTbl);
    if (ffiC)
      markCData(ffiC);
    for (LuaCData* cbCd : ffiPinnedCbs)
      markCData(cbCd);
    if (cState) {
      for (u64 sv : cState->stack)
        markVal(sv);
      for (const CCallFrame& cf : cState->frames)
        if (cf.cl)
          markCClosure(cf.cl);
    }
    markVal(hook.fn);
    for (const CType& ct : ctypes)
      if (ct.metatype)
        markTable(ct.metatype);
    markFile(ioStdin);
    markFile(ioStdout);
    markFile(ioStderr);
    markFile(ioDefaultIn);
    markFile(ioDefaultOut);
    for (Upval* uv = openUpvals; uv; uv = uv->nextOpen)
      markUpval(uv);
    for (VmGcFrame* f = gcTop; f; f = f->prev)
      for (u64 i = 0; i < f->count; i++)
        markVal(f->slots[i]);
    for (auto& p : protos) {
      for (u64 k : p->consts)
        markVal(k);
      if (p->singleClosure)
        markClosure(p->singleClosure);
      for (const PropIC& ic : p->propICs) {
        markStr(ic.key);
        for (u8 i = 0; i < ic.count; i++)
          markVal(ic.entries[i].cachedVal);
      }
      for (const CallIC& ic : p->callICs)
        for (u8 i = 0; i < ic.count; i++)
          markVal(ic.targets[i]);
    }
    auto runEphemeron = [&]() {
      if (weakTables.empty())
        return;
      for (bool changed = true; changed;) {
        changed = false;
        size_t n = weakTables.size();
        for (size_t wi = 0; wi < n; wi++) {
          LuaTable* t = weakTables[wi];
          if (getWeakMode(t) != 1)
            continue;
          // Integer and string keys are immortal: always mark their values
          if (!(t->flags & (TF_NUM_MODE | TF_BOOL_MODE | TF_INT_MODE)) && t->boxArr) {
            for (u32 i = 0; i < t->arrLen; i++)
              if (!isMarkedOrImmortal(t->boxArr[i])) {
                markVal(t->boxArr[i]);
                changed = true;
              }
          }
          if (t->slots && t->shapeId != SHAPE_DICT) {
            u32 ns = shapes[t->shapeId].nslots;
            for (u32 i = 0; i < ns; i++)
              if (!isMarkedOrImmortal(t->slots[i])) {
                markVal(t->slots[i]);
                changed = true;
              }
          }
          if (t->extra) {
            for (auto& kv : t->extra->map)
              if (isMarkedOrImmortal(kv.first) && !isMarkedOrImmortal(kv.second)) {
                markVal(kv.second);
                changed = true;
              }
          }
        }
      }
    };
    runEphemeron();
    // Separate unreachable tables with __gc finalizers (LIFO order) and mark them so finalizers run safely
    std::vector<u64> pendingFin;
    if (!gcFinList.empty()) {
      for (size_t i = gcFinList.size(); i-- > 0;) {
        LuaTable* t = gcFinList[i];
        if (!(t->flags & TF_ALIVE)) {
          gcFinList.erase(gcFinList.begin() + (ptrdiff_t)i);
          continue;
        }
        if (!(t->flags & TF_MARKED)) {
          gcFinList.erase(gcFinList.begin() + (ptrdiff_t)i);
          t->flags |= TF_FINALIZED;
          if (t->metatable && rawGetStr(t->metatable, sGc) != TAG_NIL) {
            pendingFin.push_back(valTbl(t));
            markTable(t);
          }
        }
      }
      if (!pendingFin.empty())
        runEphemeron();
    }
    // Separate unreachable cdata with custom ffi.gc or metatype __gc finalizers
    if (!cdataFinList.empty()) {
      bool addedCd = false;
      for (size_t i = cdataFinList.size(); i-- > 0;) {
        LuaCData* cd = cdataFinList[i];
        if (!(cd->flags & 2u)) {
          cdataFinList.erase(cdataFinList.begin() + (ptrdiff_t)i);
          continue;
        }
        if (!(cd->flags & 1u)) {
          cdataFinList.erase(cdataFinList.begin() + (ptrdiff_t)i);
          cd->flags &= ~8u;
          if (!(cd->flags & 4u)) {
            cd->flags |= 4u;
            u64 fn = cd->gcFin;
            if (fn == TAG_NIL && cd->ctypeId < ctypes.size() && ctypes[cd->ctypeId].metatype)
              fn = rawGetStr(ctypes[cd->ctypeId].metatype, sGc);
            if (fn != TAG_NIL) {
              pendingFin.push_back(valCData(cd));
              markCData(cd);
              addedCd = true;
            }
          }
        }
      }
      if (addedCd)
        runEphemeron();
    }
    // Separate unreachable full userdata with __gc finalizers (allUserdata head->tail is LIFO creation order)
    if (allUserdata) {
      bool addedUd = false;
      for (LuaUserdata* ud = allUserdata; ud; ud = ud->nextAll) {
        if (!(ud->flags & 1u) && !(ud->flags & 4u) && ud->metatable && rawGetStr(ud->metatable, sGc) != TAG_NIL) {
          ud->flags |= 4u;
          pendingFin.push_back(valUserdata(ud));
          markUserdata(ud);
          addedUd = true;
        }
      }
      if (addedUd)
        runEphemeron();
    }
    // Clear unmarked entries from weak tables before sweeping
    if (!weakTables.empty()) {
      for (LuaTable* t : weakTables) {
        u8 wm = getWeakMode(t);
        bool wk = (wm & 1) != 0, wv = (wm & 2) != 0;
        if (wv && !(t->flags & (TF_NUM_MODE | TF_BOOL_MODE | TF_INT_MODE)) && t->boxArr) {
          for (u32 i = 0; i < t->arrLen; i++)
            if (!isMarkedOrImmortal(t->boxArr[i]))
              t->boxArr[i] = TAG_NIL;
        }
        if (wv && t->slots && t->shapeId != SHAPE_DICT) {
          u32 ns = shapes[t->shapeId].nslots;
          for (u32 i = 0; i < ns; i++)
            if (!isMarkedOrImmortal(t->slots[i])) {
              t->slots[i] = TAG_NIL;
              markShapeNonNum(t->shapeId);
            }
        }
        if (t->extra) {
          for (auto it = t->extra->map.begin(); it != t->extra->map.end();)
            it = ((wk && !isMarkedOrImmortal(it->first)) || (wv && !isMarkedOrImmortal(it->second)))
                     ? t->extra->map.erase(it)
                     : std::next(it);
          t->extra->iterValid = false;
        }
      }
      weakTables.clear();
    }
    // Sweep tables: recycle completely dead chunks directly into bump-pointer pool!
    tblPool.sweepBumpable(TF_ALIVE, TF_MARKED, TF_MARKED, [](LuaTable& t) { freeTableContents(&t); });
    // Prune dead metatable pointers from Shape transitions so freed addresses never alias new metatables
    for (Shape& sh : shapes) {
      if (sh.metatable && !(sh.metatable->flags & TF_ALIVE))
        sh.metatable = nullptr;
      for (auto it = sh.metaTrans.begin(); it != sh.metaTrans.end();)
        it = (it->first && !(it->first->flags & TF_ALIVE)) ? sh.metaTrans.erase(it) : std::next(it);
    }
    // Sweep closures & upvalues
    clPool.sweep(2u, 1u, 1u, [](LuaClosure& cl) {
      if (cl.upvals && cl.upvals != cl.inlineUpvals)
        std::free(cl.upvals);
      cl.upvals = nullptr;
      cl.env = nullptr;
    });
    uvPool.sweep(2u, 1u, 1u, [](Upval&) {});
    // Sweep threads
    for (LuaThread** pp = &allThreads; *pp;) {
      LuaThread* th = *pp;
      if (th->flags & 1u) {
        th->flags &= ~1u;
        pp = &th->nextAll;
      } else {
        *pp = th->nextAll;
        delete th;
      }
    }
    // Sweep files (closing unclosed non-standard handles)
    for (LuaFile** pp = &allFiles; *pp;) {
      LuaFile* f = *pp;
      if (f->flags & 1u) {
        f->flags &= ~1u;
        pp = &f->nextAll;
      } else {
        *pp = f->nextAll;
        if (!f->closed && !f->isStd && f->fp) {
          if (f->isPipe)
            ::pclose(f->fp);
          else
            std::fclose(f->fp);
        }
        delete f;
      }
    }
    // Sweep string buffers
    for (LuaBuffer** pp = &allBuffers; *pp;) {
      LuaBuffer* b = *pp;
      if (b->flags & 1u) {
        b->flags &= ~1u;
        pp = &b->nextAll;
      } else {
        *pp = b->nextAll;
        delete b;
      }
    }
    // Sweep FFI cdata objects
    for (LuaCData** pp = &allCData; *pp;) {
      LuaCData* cd = *pp;
      if (cd->flags & 1u) {
        cd->flags &= ~1u;
        pp = &cd->nextAll;
      } else {
        *pp = cd->nextAll;
        if (cd->cb)
          delete cd->cb;
        if (cd->ownsMem && cd->ptr)
          std::free(cd->ptr);
        delete cd;
      }
    }
    // Sweep full userdata objects
    for (LuaUserdata** pp = &allUserdata; *pp;) {
      LuaUserdata* ud = *pp;
      if (ud->flags & 1u) {
        ud->flags &= ~1u;
        pp = &ud->nextAll;
      } else {
        *pp = ud->nextAll;
        if (ud->data)
          std::free(ud->data);
        delete ud;
      }
    }
    // Sweep C-API closures
    for (LuaCClosure** pp = &allCClosures; *pp;) {
      LuaCClosure* ccl = *pp;
      if (ccl->flags & 1u) {
        ccl->flags &= ~1u;
        pp = &ccl->nextAll;
      } else {
        *pp = ccl->nextAll;
        delete ccl;
      }
    }
    // Sweep unreachable temporary strings (keep immortal & interned property strings)
    for (LuaString** pp = &allStrings; *pp;) {
      LuaString* ls = *pp;
      if ((ls->flags & 3u) != 0 || ls->propId != 0) {
        ls->flags &= ~1u;
        pp = &ls->nextAll;
      } else {
        *pp = ls->nextAll;
        internStr.erase(std::string_view(ls->s));
        strCount--;
        strBytes -= sizeof(LuaString) + ls->s.size();
        delete ls;
      }
    }
    size_t minThresh = gcPause < 200 ? 4096 : 262144;
    size_t padThresh = gcPause < 200 ? 4096 : 131072;
    gcThreshold = std::max<size_t>(minThresh, (gcLive() * (size_t)gcPause) / 50 + padThresh);
    strGcThreshold = std::max<size_t>(4 * 1024 * 1024, strBytes * 2 + 1024 * 1024);
    gcStepWork = 0;
    // Run __gc finalizers after sweep completes, with objects rooted
    if (!pendingFin.empty())
      runPendingFinalizers(pendingFin);
  }

  void callFinalizerProtected(u64 tv) {
    u64 mm = TAG_NIL;
    if (isCData(tv)) {
      LuaCData* cd = asCData(tv);
      mm = cd->gcFin != TAG_NIL ? cd->gcFin : getMetaEvent(tv, sGc);
    } else {
      mm = getMetaEvent(tv, sGc);
    }
    if (mm == TAG_NIL)
      return;
    ErrFrame ef;
    initErrFrame(ef);
    if (setjmp(ef.env) == 0) {
      u64 a[1] = {tv};
      call(mm, a, 1, 0);
      errTop = ef.prev;
    } else if (warnOn && !silentPrint) {
      std::fprintf(stderr, "Lua warning: error in __gc metamethod (%s)\n", toString(errVal).c_str());
    }
  }

  void runPendingFinalizers(std::vector<u64>& pendingFin) {
    VmGcFrame gf{gcTop, pendingFin.data(), (u64)pendingFin.size()};
    gcTop = &gf;
    u32 savedNret = nret;
    std::vector<u64> savedRets(retBuf.begin(), retBuf.begin() + std::min<size_t>(savedNret, retBuf.size()));
    for (u64 tv : pendingFin)
      callFinalizerProtected(tv);
    ensureRet(savedRets.size());
    for (size_t i = 0; i < savedRets.size(); i++)
      retBuf[i] = savedRets[i];
    nret = savedNret;
    gcTop = gf.prev;
  }

  LuaTable* makeTable() {
    LuaTable* t = allocTableFast();
    t->boxArr = nullptr;
    t->arrLen = t->arrCap = 0;
    t->slots = nullptr;
    t->shapeId = SHAPE_EMPTY;
    t->flags = TF_ALIVE;
    t->metatable = nullptr;
    t->extra = nullptr;
    t->slotCap = 0;
    return t;
  }
  LuaTable* makeArr1(u64 v0) {
    LuaTable* t;
    if (tblBump < tblBumpEnd) {
      t = tblBump++;
    } else {
      VmGcFrame gf{gcTop, &v0, 1};
      gcTop = &gf;
      t = allocTableSlow();
      gcTop = gf.prev;
    }
    t->boxArr = t->inlineArr;
    t->arrLen = 1;
    t->arrCap = 4;
    t->inlineArr[0] = v0;
    t->slots = nullptr;
    t->shapeId = SHAPE_EMPTY;
    t->flags = TF_ALIVE;
    t->metatable = nullptr;
    t->extra = nullptr;
    t->slotCap = 0;
    return t;
  }
  LuaTable* makeArr3(u64 v0, u64 v1, u64 v2) {
    LuaTable* t;
    if (tblBump < tblBumpEnd) {
      t = tblBump++;
    } else {
      u64 tmp[3] = {v0, v1, v2};
      VmGcFrame gf{gcTop, tmp, 3};
      gcTop = &gf;
      t = allocTableSlow();
      gcTop = gf.prev;
    }
    t->boxArr = t->inlineArr;
    t->arrLen = 3;
    t->arrCap = 4;
    t->inlineArr[0] = v0;
    t->inlineArr[1] = v1;
    t->inlineArr[2] = v2;
    t->slots = nullptr;
    t->shapeId = SHAPE_EMPTY;
    t->flags = TF_ALIVE;
    t->metatable = nullptr;
    t->extra = nullptr;
    t->slotCap = 0;
    return t;
  }
  Upval* makeUpval(u64* loc) {
    if (!gcInhibit && !gcStopped && gcLive() >= gcThreshold)
      runGC();
    Upval* uv = uvPool.alloc();
    uv->loc = loc;
    uv->closed = TAG_NIL;
    uv->nextOpen = nullptr;
    uv->flags = 2u;  // alive
    return uv;
  }
  static void rebaseOpenUpvals(Upval* head, u64* oldData, u64* newData) {
    if (oldData == newData)
      return;
    for (Upval* uv = head; uv; uv = uv->nextOpen)
      uv->loc = newData + (uv->loc - oldData);
  }
  Upval* findOrAddOpenUpvalIn(Upval*& head, u64* loc) {
    Upval** pp = &head;
    while (*pp && (*pp)->loc > loc)
      pp = &(*pp)->nextOpen;
    if (*pp && (*pp)->loc == loc)
      return *pp;
    Upval* uv = makeUpval(loc);
    uv->nextOpen = *pp;
    *pp = uv;
    return uv;
  }
  static void closeUpvalsIn(Upval*& head, u64* level) {
    while (head && head->loc >= level) {
      Upval* uv = head;
      head = uv->nextOpen;
      uv->closed = *uv->loc;
      uv->loc = &uv->closed;
      uv->nextOpen = nullptr;
    }
  }
  Upval* findOrAddOpenUpval(u64* loc) { return findOrAddOpenUpvalIn(openUpvals, loc); }
  void closeUpvals(u64* level) { closeUpvalsIn(openUpvals, level); }
  Upval* makeClosedUpval(u64 val) {
    VmGcFrame gf{gcTop, &val, 1};
    gcTop = &gf;
    Upval* uv = makeUpval(nullptr);
    gcTop = gf.prev;
    uv->closed = val;
    uv->loc = &uv->closed;
    return uv;
  }
  LuaThread* makeThread(LuaClosure* entry) {
    LuaThread* th = new LuaThread();
    th->vstack.resize(256, TAG_NIL);
    th->entryFn = entry;
    th->status = CORO_SUSPENDED;
    th->flags = 2u;  // alive
    th->nextAll = allThreads;
    allThreads = th;
    return th;
  }
  LuaFile* makeFile(FILE* fp, bool isStd) {
    LuaFile* f = new LuaFile();
    f->fp = fp;
    f->closed = (fp == nullptr);
    f->isStd = isStd;
    f->flags = 2u;  // alive
    f->nextAll = allFiles;
    allFiles = f;
    return f;
  }
  LuaBuffer* makeBuffer(size_t reserveBytes = 0) {
    LuaBuffer* b = new LuaBuffer();
    if (reserveBytes > 0)
      b->data.reserve(reserveBytes);
    b->flags = 2u;  // alive
    b->nextAll = allBuffers;
    allBuffers = b;
    return b;
  }
  u8 computeCDataElemKind(u32 ctid) const {
    if (ctid >= ctypes.size())
      return 0;
    const CType& ct = ctypes[ctid];
    if (ct.kind != CT_ARRAY || ct.elemType >= ctypes.size())
      return 0;
    CTypeKind ek = ctypes[ct.elemType].kind;
    if (ek == CT_F64)
      return EK_CDATA_F64;
    if (ek == CT_I32)
      return EK_CDATA_I32;
    if (ek == CT_U8)
      return EK_CDATA_U8;
    return 0;
  }
  LuaCData* allocCData(u32 ctid, CDataKind kind = CD_VALUE) {
    if (ctypes.empty())
      initFfiBuiltins();
    markAnyCData();
    LuaCData* cd = new LuaCData{};
    cd->ptr = &cd->inlineVal;
    cd->inlineVal = 0;
    cd->ctypeId = ctid;
    cd->kind = kind;
    cd->elemKind = (kind == CD_VALUE) ? computeCDataElemKind(ctid) : 0;
    cd->flags = 2u;  // alive
    cd->gcFin = TAG_NIL;
    cd->nextAll = allCData;
    allCData = cd;
    if (kind == CD_VALUE && ctid < ctypes.size() && ctypes[ctid].metatype &&
        rawGetStr(ctypes[ctid].metatype, sGc) != TAG_NIL) {
      cd->flags |= 8u;
      cdataFinList.push_back(cd);
    }
    return cd;
  }
  LuaCData* makeCDataI64(i64 v) {
    LuaCData* cd = allocCData(CTID_I64, CD_VALUE);
    cd->inlineVal = (u64)v;
    cd->byteSize = 8;
    return cd;
  }
  LuaCData* makeCDataU64(u64 v) {
    LuaCData* cd = allocCData(CTID_U64, CD_VALUE);
    cd->inlineVal = v;
    cd->byteSize = 8;
    return cd;
  }
  LuaCData* makeCDataComplex(double re, double im, bool isF32 = false) {
    u32 ctid = isF32 ? CTID_COMPLEX_F32 : CTID_COMPLEX_F64;
    LuaCData* cd = allocCData(ctid, CD_VALUE);
    cd->byteSize = isF32 ? 8 : 16;
    cd->ptr = std::calloc(1, cd->byteSize);
    cd->ownsMem = 1;
    if (isF32) {
      float f[2] = {(float)re, (float)im};
      std::memcpy(cd->ptr, f, 8);
    } else {
      double d[2] = {re, im};
      std::memcpy(cd->ptr, d, 16);
    }
    return cd;
  }
  LuaCData* makeCDataPtr(u32 ptrTypeId, void* p, LuaCData* anchor = nullptr) {
    LuaCData* cd = allocCData(ptrTypeId, CD_VALUE);
    cd->inlineVal = (u64)(uintptr_t)p;
    cd->byteSize = sizeof(void*);
    cd->anchor = anchor;
    return cd;
  }
  LuaCData* makeCTypeObj(u32 ctid) {
    return allocCData(ctid, CD_CTYPE);
  }
  LuaUserdata* allocUserdata(size_t sz) {
    LuaUserdata* ud = new LuaUserdata();
    ud->size = sz;
    ud->data = sz > 0 ? std::calloc(1, sz) : nullptr;
    ud->flags = 2u;  // alive
    ud->nextAll = allUserdata;
    allUserdata = ud;
    return ud;
  }
  LuaCClosure* makeCClosure(lua_CFunction fn, const u64* uvs = nullptr, size_t nuvs = 0) {
    LuaCClosure* ccl = new LuaCClosure();
    ccl->fn = fn;
    if (nuvs > 0 && uvs)
      ccl->upvals.assign(uvs, uvs + nuvs);
    ccl->flags = 2u;  // alive
    ccl->nextAll = allCClosures;
    allCClosures = ccl;
    return ccl;
  }
  lua_State* getCState() {
    if (!cState) {
      cState = std::make_unique<lua_State>();
      cState->vm = this;
    }
    return cState.get();
  }
  size_t gcTotalBytes() {
    syncTblBump();
    size_t extraBytes = 0;
    for (LuaBuffer* b = allBuffers; b; b = b->nextAll)
      extraBytes += sizeof(LuaBuffer) + b->data.capacity();
    for (LuaUserdata* u = allUserdata; u; u = u->nextAll)
      extraBytes += sizeof(LuaUserdata) + u->size;
    for (LuaCData* c = allCData; c; c = c->nextAll)
      extraBytes += sizeof(LuaCData) + (c->ownsMem ? c->byteSize : 0);
    return tblPool.live * sizeof(LuaTable) + clPool.live * sizeof(LuaClosure) + uvPool.live * sizeof(Upval) +
           strBytes + extraBytes;
  }
  LuaClosure* makeClosure(LuaProto* proto) {
    if (!gcInhibit && !gcStopped && gcLive() >= gcThreshold)
      runGC();
    LuaClosure* cl = clPool.alloc();
    cl->proto = proto;
    cl->nupvals = (u32)proto->upvalDescs.size();
    cl->flags = 2u;  // alive
    cl->env = nullptr;
    if (cl->nupvals <= 4)
      cl->upvals = cl->inlineUpvals;
    else
      cl->upvals = (Upval**)std::calloc(cl->nupvals, sizeof(Upval*));
    for (u32 i = 0; i < cl->nupvals; i++)
      cl->upvals[i] = nullptr;
    proto->closureCount++;
    if (proto->closureCount == 1) {
      proto->singleClosure = cl;
    } else {
      if (proto->singleClosure && !proto->upvalDescs.empty() && proto->jitEntry) {
        proto->jitEntry = nullptr;
        proto->jitTried = false;
      }
      proto->singleClosure = nullptr;
    }
    return cl;
  }
  LuaProto* makeProto(const std::string& name) {
    protos.push_back(std::make_unique<LuaProto>());
    protos.back()->name = name;
    return protos.back().get();
  }
  u32 internGlobal(const std::string& name) {
    if (auto it = globalIdx.find(name); it != globalIdx.end())
      return it->second;
    u32 id = (u32)globalVals.size();
    globalIdx[name] = id;
    globalVals.push_back(TAG_NIL);
    globalNames.push_back(makeStr(name));
    return id;
  }

  // ── Error Handling & To-Be-Closed (<close>) Unwinding ─────────────────────
  void markTBCVal(u64 val) {
    if (!isTruthy(val) || isFile(val))
      return;
    if (getMetaEvent(val, sClose) == TAG_NIL)
      raiseError("variable got a non-closable value");
  }
  void callCloseVal(u64 val, u64 err) {
    if (!isTruthy(val))
      return;
    if (isFile(val)) {
      LuaFile* f = asFile(val);
      if (!f->closed && f->fp && !f->isStd) {
        if (f->isPipe)
          ::pclose(f->fp);
        else
          std::fclose(f->fp);
        f->fp = nullptr;
        f->closed = true;
      }
      return;
    }
    u64 mm = getMetaEvent(val, sClose);
    if (mm == TAG_NIL)
      return;
    u32 savedNret = nret;
    std::vector<u64> savedRets(retBuf.begin(), retBuf.begin() + std::min<size_t>(savedNret, retBuf.size()));
    VmGcFrame gf{gcTop, savedRets.data(), (u64)savedRets.size()};
    if (!savedRets.empty())
      gcTop = &gf;
    u64 a[2] = {val, err};
    call(mm, a, 2, 0);
    if (!savedRets.empty())
      gcTop = gf.prev;
    ensureRet(savedRets.size());
    for (size_t i = 0; i < savedRets.size(); i++)
      retBuf[i] = savedRets[i];
    nret = savedNret;
  }
  void callCloseProtected(u64 val) {
    ErrFrame ef;
    initErrFrame(ef);
    if (setjmp(ef.env) == 0) {
      callCloseVal(val, errVal);
      errTop = ef.prev;
    }
  }
  void closeTBCLevel(LuaThread* th, size_t level, bool isErr) {
    if (th) {
      while (!th->tbcList.empty() && th->tbcList.back() >= level) {
        size_t idx = th->tbcList.back();
        th->tbcList.pop_back();
        u64 val = idx < th->vstack.size() ? th->vstack[idx] : TAG_NIL;
        if (!isErr)
          callCloseVal(val, TAG_NIL);
        else
          callCloseProtected(val);
      }
      return;
    }
    while (!tbcList.empty()) {
      const TbcSlot& ts = tbcList.back();
      if (ts.ptr != nullptr || ts.idx < level)
        break;
      u64 val = ts.idx < vstack.size() ? vstack[ts.idx] : TAG_NIL;
      tbcList.pop_back();
      if (!isErr)
        callCloseVal(val, TAG_NIL);
      else
        callCloseProtected(val);
    }
  }
  void closeTBCUnwind(size_t targetSize) {
    while (tbcList.size() > targetSize) {
      TbcSlot ts = tbcList.back();
      tbcList.pop_back();
      u64 val = ts.ptr ? *ts.ptr : (ts.idx < vstack.size() ? vstack[ts.idx] : TAG_NIL);
      callCloseProtected(val);
    }
  }
  void initErrFrame(ErrFrame& ef) {
    ef.prev = errTop;
    ef.savedGcTop = gcTop;
    ef.savedGcInhibit = gcInhibit;
    ef.savedCallDepth = callDepth;
    ef.savedVTop = vtop;
    ef.savedTbcSize = tbcList.size();
    ef.savedThread = threadStack.empty() ? nullptr : threadStack.back();
    ef.savedThVTop = ef.savedThread ? ef.savedThread->vtop : 0;
    ef.savedThFrames = ef.savedThread ? ef.savedThread->frames.size() : 0;
    ef.savedThTbcSize = ef.savedThread ? ef.savedThread->tbcList.size() : 0;
    ef.savedThNonYield = ef.savedThread ? ef.savedThread->nonYieldableDepth : 0;
    ef.savedThreadStackSize = threadStack.size();
    ef.savedInterpStackSize = interpStack.size();
    ef.savedCStackSize = cState ? cState->stack.size() : 0;
    ef.savedCFramesSize = cState ? cState->frames.size() : 0;
    errTop = &ef;
  }
  u64 callErrHandlerProtected(u64 handler, u64 val) {
    ErrFrame hef;
    initErrFrame(hef);
    int savedC = activeErrCFrames;
    activeErrCFrames++;
    if (setjmp(hef.env) == 0) {
      u64 ea[1] = {val};
      u64 res = call(handler, ea, 1, 1);
      activeErrCFrames = savedC;
      errTop = hef.prev;
      return res;
    }
    activeErrCFrames = savedC;
    return valStr(makeStr("error in error handling"));
  }
  std::string whereStr(int level) const {
    if (level <= 0)
      return "";
    LuaClosure* fcl = nullptr;
    size_t fpc = 0;
    if (!threadStack.empty()) {
      const auto& frs = threadStack.back()->frames;
      if ((size_t)level > frs.size())
        return "";
      const CallFrame& fr = frs[frs.size() - (size_t)level];
      fcl = fr.cl;
      fpc = fr.pc > 0 ? fr.pc - 1 : 0;
    } else {
      if ((size_t)level > interpStack.size())
        return "";
      const InterpFrame& fr = interpStack[interpStack.size() - (size_t)level];
      fcl = fr.cl;
      fpc = fr.pc;
    }
    if (!fcl)
      return "";
    LuaProto* fp = fcl->proto;
    std::string src = fp->source.empty() ? fp->name : fp->source;
    if (!src.empty() && (src[0] == '@' || src[0] == '='))
      src.erase(src.begin());
    if (src.size() > 60)
      src = src.substr(0, 57) + "...";
    u32 ln = (fpc < fp->lines.size()) ? fp->lines[fpc] : fp->lineDefined;
    return src + ":" + std::to_string(ln) + ": ";
  }
  [[noreturn]] void raiseError(u64 val) {
    errVal = val;
    if (errTop) {
      ErrFrame* ef = errTop;
      // Check if an active coroutine resumed by ef has an inner resumable pcall/xpcall frame
      if (ef->isResumeFrame && ef->savedThreadStackSize < threadStack.size()) {
        LuaThread* th = threadStack[ef->savedThreadStackSize];
        i64 pi = -1;
        for (i64 i = (i64)th->frames.size() - 1; i >= 0; i--) {
          if (th->frames[(size_t)i].isPcall) {
            pi = i;
            break;
          }
        }
        if (pi >= 0) {
          errTop = ef->prev;
          // Close any nested child coroutines above th
          while (threadStack.size() > ef->savedThreadStackSize + 1) {
            LuaThread* dead = threadStack.back();
            closeTBCLevel(dead, 0, true);
            threadStack.pop_back();
            closeUpvalsIn(dead->openUpvals, dead->vstack.data());
            dead->frames.clear();
            dead->vtop = 0;
            dead->status = CORO_DEAD;
          }
          // Run xpcall message handler while th's full call stack is still intact
          u64 pHandler = th->frames[(size_t)pi].pcallHandler;
          if (pHandler != TAG_NIL)
            errVal = callErrHandlerProtected(pHandler, errVal);
          // Unwind th's <close> variables down to pcall entry
          size_t targetTbc = th->frames[(size_t)pi].pcallTbcSize;
          size_t targetVTop = th->frames[(size_t)pi].pcallBaseVTop;
          while (th->tbcList.size() > targetTbc) {
            size_t idx = th->tbcList.back();
            th->tbcList.pop_back();
            u64 tv = idx < th->vstack.size() ? th->vstack[idx] : TAG_NIL;
            callCloseProtected(tv);
          }
          closeUpvalsIn(th->openUpvals, th->vstack.data() + targetVTop);
          th->vtop = targetVTop;
          th->frames.resize((size_t)pi);
          th->nonYieldableDepth = 0;
          th->status = CORO_RUNNING;
          closeTBCUnwind(ef->savedTbcSize);
          closeUpvals(vstack.data() + ef->savedVTop);
          vtop = ef->savedVTop;
          gcTop = ef->savedGcTop;
          gcInhibit = ef->savedGcInhibit;
          callDepth = ef->savedCallDepth;
          interpStack.resize(ef->savedInterpStackSize);
          if (cState) {
            cState->stack.resize(ef->savedCStackSize);
            cState->frames.resize(ef->savedCFramesSize);
          }
          setRet2(VAL_FALSE, errVal);
          ef->caughtByThreadPcall = true;
          std::longjmp(ef->env, 1);
        }
      }
      errTop = ef->prev;
      if (ef->errHandler != TAG_NIL)
        errVal = callErrHandlerProtected(ef->errHandler, errVal);
      // Close <close> variables in LIFO order BEFORE longjmp (so JIT stack slots are still live!)
      while (threadStack.size() > ef->savedThreadStackSize) {
        LuaThread* dead = threadStack.back();
        closeTBCLevel(dead, 0, true);
        threadStack.pop_back();
        closeUpvalsIn(dead->openUpvals, dead->vstack.data());
        dead->frames.clear();
        dead->vtop = 0;
        dead->status = CORO_DEAD;
      }
      if (ef->savedThread) {
        while (ef->savedThread->tbcList.size() > ef->savedThTbcSize) {
          size_t idx = ef->savedThread->tbcList.back();
          ef->savedThread->tbcList.pop_back();
          u64 tv = idx < ef->savedThread->vstack.size() ? ef->savedThread->vstack[idx] : TAG_NIL;
          callCloseProtected(tv);
        }
        closeUpvalsIn(ef->savedThread->openUpvals, ef->savedThread->vstack.data() + ef->savedThVTop);
        ef->savedThread->vtop = ef->savedThVTop;
        ef->savedThread->frames.resize(ef->savedThFrames);
        ef->savedThread->nonYieldableDepth = ef->savedThNonYield;
        ef->savedThread->status = CORO_RUNNING;
      }
      closeTBCUnwind(ef->savedTbcSize);
      closeUpvals(vstack.data() + ef->savedVTop);
      vtop = ef->savedVTop;
      gcTop = ef->savedGcTop;
      gcInhibit = ef->savedGcInhibit;
      callDepth = ef->savedCallDepth;
      interpStack.resize(ef->savedInterpStackSize);
      if (cState) {
        cState->stack.resize(ef->savedCStackSize);
        cState->frames.resize(ef->savedCFramesSize);
      }
      std::longjmp(ef->env, 1);
    }
    std::fprintf(stderr, "luajit: %s\n", toString(val).c_str());
    std::exit(1);
  }
  [[noreturn]] void raiseError(const std::string& msg) {
    std::string w = whereStr(1);
    raiseError(valStr(makeStr(w + msg)));
  }

  // ── Table Storage Operations ──────────────────────────────────────────────
  void tblDemoteNum(LuaTable* t) {
    if (!(t->flags & TF_NUM_MODE))
      return;
    double* oldArr = t->numArr;
    u32 len = t->arrLen, oldCap = t->arrCap;
    if (len <= 4) {
      t->boxArr = t->inlineArr;
      t->arrCap = 4;
    } else {
      t->arrCap = oldCap;
      t->boxArr = (u64*)std::malloc((size_t)oldCap * sizeof(u64));
    }
    for (u32 i = 0; i < len; i++)
      t->boxArr[i] = valNum(oldArr[i]);
    t->arrLen = len;
    std::free(oldArr);
    t->flags &= ~TF_NUM_MODE;
  }
  void tblGrowBool(LuaTable* t, i64 need) {
    if (need <= (i64)t->arrCap)
      return;
    i64 ncap = t->arrCap ? (i64)t->arrCap * 2 : 16;
    while (ncap < need)
      ncap *= 2;
    u8* nb = (u8*)std::malloc((size_t)ncap);
    if (t->arrLen > 0)
      std::memcpy(nb, t->boolArr, (size_t)t->arrLen);
    if (t->boolArr)
      std::free(t->boolArr);
    t->boolArr = nb;
    t->arrCap = (u32)ncap;
  }
  void tblDemoteBool(LuaTable* t) {
    if (!(t->flags & TF_BOOL_MODE))
      return;
    u8* oldArr = t->boolArr;
    u32 len = t->arrLen, oldCap = t->arrCap;
    if (len <= 4) {
      t->boxArr = t->inlineArr;
      t->arrCap = 4;
    } else {
      t->arrCap = oldCap;
      t->boxArr = (u64*)std::malloc((size_t)oldCap * sizeof(u64));
    }
    for (u32 i = 0; i < len; i++) {
      u8 b = oldArr[i];
      t->boxArr[i] = b == 0 ? TAG_NIL : (b == 1 ? VAL_FALSE : VAL_TRUE);
    }
    t->arrLen = len;
    std::free(oldArr);
    t->flags &= ~TF_BOOL_MODE;
  }
  void tblGrowBox(LuaTable* t, i64 need) {
    if (need <= (i64)t->arrCap)
      return;
    if (!t->boxArr && need <= 4) {
      t->boxArr = t->inlineArr;
      t->arrCap = 4;
      return;
    }
    i64 ncap = t->arrCap ? (i64)t->arrCap * 2 : 8;
    while (ncap < need)
      ncap *= 2;
    u64* nb = (u64*)std::malloc((size_t)ncap * sizeof(u64));
    if (t->arrLen > 0)
      std::memcpy(nb, t->boxArr, (size_t)t->arrLen * sizeof(u64));
    if (t->boxArr && t->boxArr != t->inlineArr)
      std::free(t->boxArr);
    t->boxArr = nb;
    t->arrCap = (u32)ncap;
  }
  void tblPushNum(LuaTable* t, double d) {
    if (t->arrLen == t->arrCap) {
      t->arrCap = t->arrCap ? t->arrCap * 2 : 16;
      t->numArr = (double*)std::realloc(t->numArr, (size_t)t->arrCap * sizeof(double));
    }
    t->numArr[t->arrLen++] = d;
  }
  void tblDemoteDict(LuaTable* t) {
    if (t->shapeId == SHAPE_DICT)
      return;
    if (!t->extra)
      t->extra = new TableExtra();
    const Shape& sh = shapes[t->shapeId];
    for (u32 i = 0; i < sh.nslots; i++)
      if (t->slots[i] != TAG_NIL)
        t->extra->set(valStr(propStrs[sh.slotProp[i]]), t->slots[i]);
    std::free(t->slots);
    t->slots = nullptr;
    t->slotCap = 0;
    t->shapeId = SHAPE_DICT;
  }

  u64 rawGetStr(LuaTable* t, LuaString* key) {
    if (t->shapeId != SHAPE_DICT) {
      u32 pid = key->propId;
      if (!pid)
        return TAG_NIL;
      auto it = shapes[t->shapeId].propSlot.find(pid);
      return it != shapes[t->shapeId].propSlot.end() ? t->slots[it->second] : TAG_NIL;
    }
    if (t->flags & TF_GLOBAL) {
      auto it = globalIdx.find(key->s);
      return it != globalIdx.end() ? globalVals[it->second] : TAG_NIL;
    }
    return t->extra ? t->extra->get(valStr(key)) : TAG_NIL;
  }
  bool isArithMetaKey(LuaString* key) const {
    return key == sAdd || key == sSub || key == sMul || key == sDiv || key == sMod || key == sPow || key == sUnm ||
           key == sIdiv || key == sBand || key == sBor || key == sBxor || key == sBnot || key == sShl || key == sShr;
  }
  void rawSetStr(LuaTable* t, LuaString* key, u64 val) {
    if (t->flags & TF_PROTO) {
      protoEpoch++;
      if (isArithMetaKey(key))
        anyArithMeta = true;
    }
    if (t->shapeId == SHAPE_DICT) {
      if (t->flags & TF_GLOBAL) {
        globalVals[internGlobal(key->s)] = val;
        return;
      }
      if (!t->extra)
        t->extra = new TableExtra();
      t->extra->set(valStr(key), val);
      return;
    }
    u32 pid = internProp(key);
    auto it = shapes[t->shapeId].propSlot.find(pid);
    if (it != shapes[t->shapeId].propSlot.end()) {
      if (!isNum(val))
        markShapeNonNum(t->shapeId);
      t->slots[it->second] = val;
      return;
    }
    u32 nsid = transitionShape(t->shapeId, pid);
    if (nsid == SHAPE_DICT) {
      tblDemoteDict(t);
      if (val != TAG_NIL)
        t->extra->set(valStr(key), val);
      return;
    }
    u32 slot = shapes[nsid].nslots - 1;
    if (slot >= t->slotCap) {
      u32 ncap = t->slotCap ? t->slotCap * 2 : 8;
      t->slots = (u64*)std::realloc(t->slots, (size_t)ncap * sizeof(u64));
      for (u32 i = t->slotCap; i < ncap; i++)
        t->slots[i] = TAG_NIL;
      t->slotCap = ncap;
    }
    t->slots[slot] = val;
    t->shapeId = nsid;
    if (!isNum(val))
      markShapeNonNum(nsid);
  }

  void tblDemoteInt(LuaTable* t) {
    if (!(t->flags & TF_INT_MODE))
      return;
    for (u32 i = 0; i < t->arrLen; i++)
      t->numArr[i] = (double)t->intArr[i];
    t->flags = (t->flags & ~TF_INT_MODE) | TF_NUM_MODE;
  }

  u64 rawGet(LuaTable* t, u64 key) {
    if (isNum(key)) {
      double d = asNum(key);
      i64 k = (i64)d;
      if ((double)k == d && k >= 1 && k <= (i64)t->arrLen) {
        if (t->flags & TF_NUM_MODE)
          return valNum(t->numArr[k - 1]);
        if (t->flags & TF_INT_MODE)
          return valNum((double)t->intArr[k - 1]);
        if (t->flags & TF_BOOL_MODE) {
          u8 b = t->boolArr[k - 1];
          return b == 0 ? TAG_NIL : (b == 1 ? VAL_FALSE : VAL_TRUE);
        }
        if (t->boxArr)
          return t->boxArr[k - 1];
      }
      return t->extra ? t->extra->get(canonKey(key)) : TAG_NIL;
    }
    if (isStr(key))
      return rawGetStr(t, asStr(key));
    if (isNil(key) || !t->extra)
      return TAG_NIL;
    return t->extra->get(key);
  }

  void rawSet(LuaTable* t, u64 key, u64 val) {
    if (isNil(key))
      raiseError("table index is nil");
    if (t->flags & TF_PROTO)
      protoEpoch++;
    if (isNum(key)) {
      if (t->flags & TF_INT_MODE)
        tblDemoteInt(t);
      double d = asNum(key);
      if (std::isnan(d))
        raiseError("table index is NaN");
      i64 k = (i64)d;
      if ((double)k == d && k >= 1 && k <= 0x7fffffffLL) {
        auto migrateExtraToBox = [&](u32 oldLen, u32 newLen) {
          if (!t->extra || t->extra->map.empty())
            return;
          u32 span = newLen - oldLen;
          if (span <= t->extra->map.size()) {
            for (u32 i = oldLen + 1; i <= newLen; i++) {
              auto it = t->extra->map.find(valNum((double)i));
              if (it != t->extra->map.end()) {
                if (i < newLen)
                  t->boxArr[i - 1] = it->second;
                t->extra->eraseIt(it);
              }
            }
          } else {
            for (auto it = t->extra->map.begin(); it != t->extra->map.end();) {
              if (isNum(it->first)) {
                double kd = asNum(it->first);
                i64 ki = (i64)kd;
                if ((double)ki == kd && ki > (i64)oldLen && ki <= (i64)newLen) {
                  if (ki < (i64)newLen)
                    t->boxArr[ki - 1] = it->second;
                  auto cur = it++;
                  t->extra->eraseIt(cur);
                  continue;
                }
              }
              ++it;
            }
          }
        };
        auto extraCanBoolRange = [&](u32 oldLen, u32 newLen) -> bool {
          if (!t->extra || t->extra->map.empty())
            return true;
          u32 span = newLen - oldLen;
          if (span <= t->extra->map.size()) {
            for (u32 i = oldLen + 1; i < newLen; i++) {
              auto it = t->extra->map.find(valNum((double)i));
              if (it != t->extra->map.end() && !isBool(it->second) && !isNil(it->second))
                return false;
            }
          } else {
            for (const auto& kv : t->extra->map) {
              if (isNum(kv.first)) {
                double kd = asNum(kv.first);
                i64 ki = (i64)kd;
                if ((double)ki == kd && ki > (i64)oldLen && ki < (i64)newLen && !isBool(kv.second) && !isNil(kv.second))
                  return false;
              }
            }
          }
          return true;
        };
        auto migrateExtraToBool = [&](u32 oldLen, u32 newLen) {
          if (!t->extra || t->extra->map.empty())
            return;
          u32 span = newLen - oldLen;
          if (span <= t->extra->map.size()) {
            for (u32 i = oldLen + 1; i <= newLen; i++) {
              auto it = t->extra->map.find(valNum((double)i));
              if (it != t->extra->map.end()) {
                if (i < newLen)
                  t->boolArr[i - 1] = isNil(it->second) ? 0 : (it->second == VAL_TRUE ? 2 : 1);
                t->extra->eraseIt(it);
              }
            }
          } else {
            for (auto it = t->extra->map.begin(); it != t->extra->map.end();) {
              if (isNum(it->first)) {
                double kd = asNum(it->first);
                i64 ki = (i64)kd;
                if ((double)ki == kd && ki > (i64)oldLen && ki <= (i64)newLen) {
                  if (ki < (i64)newLen)
                    t->boolArr[ki - 1] = isNil(it->second) ? 0 : (it->second == VAL_TRUE ? 2 : 1);
                  auto cur = it++;
                  t->extra->eraseIt(cur);
                  continue;
                }
              }
              ++it;
            }
          }
        };
        // Fresh table: commit to numArr if k==1 and numeric, or boolArr if k<=16 and boolean
        if (!(t->flags & (TF_NUM_MODE | TF_BOOL_MODE)) && !t->boxArr) {
          if (k == 1 && isNum(val)) {
            t->flags |= TF_NUM_MODE;
            if (t->extra) {
              auto it0 = t->extra->map.find(valNum(1.0));
              if (it0 != t->extra->map.end())
                t->extra->eraseIt(it0);
            }
            tblPushNum(t, asNum(val));
            if (t->extra) {
              for (auto it = t->extra->map.find(valNum((double)(t->arrLen + 1)));
                   it != t->extra->map.end() && isNum(it->second);
                   it = t->extra->map.find(valNum((double)(t->arrLen + 1)))) {
                tblPushNum(t, asNum(it->second));
                t->extra->eraseIt(it);
              }
            }
            return;
          }
          if (k <= 16 && isBool(val) && extraCanBoolRange(0, (u32)k)) {
            t->flags |= TF_BOOL_MODE;
            tblGrowBool(t, k);
            if (k > 1)
              std::memset(t->boolArr, 0, (size_t)(k - 1));
            migrateExtraToBool(0, (u32)k);
            t->boolArr[k - 1] = (val == VAL_TRUE) ? 2 : 1;
            t->arrLen = (u32)k;
            if (t->extra && !t->extra->map.empty()) {
              for (auto it = t->extra->map.find(valNum((double)(t->arrLen + 1)));
                   it != t->extra->map.end() && (isBool(it->second) || isNil(it->second));
                   it = t->extra->map.find(valNum((double)(t->arrLen + 1)))) {
                tblGrowBool(t, (i64)t->arrLen + 1);
                t->boolArr[t->arrLen++] = isNil(it->second) ? 0 : (it->second == VAL_TRUE ? 2 : 1);
                t->extra->eraseIt(it);
              }
            }
            return;
          }
          if (k <= 16) {
            tblGrowBox(t, k);
            for (i64 i = 0; i < k - 1; i++)
              t->boxArr[i] = TAG_NIL;
            migrateExtraToBox(0, (u32)k);
            t->boxArr[k - 1] = val;
            t->arrLen = (u32)k;
            if (t->extra && !t->extra->map.empty()) {
              for (auto it = t->extra->map.find(valNum((double)(t->arrLen + 1)));
                   it != t->extra->map.end();
                   it = t->extra->map.find(valNum((double)(t->arrLen + 1)))) {
                tblGrowBox(t, (i64)t->arrLen + 1);
                t->boxArr[t->arrLen++] = it->second;
                t->extra->eraseIt(it);
              }
            }
            return;
          }
        }
        if (t->flags & TF_BOOL_MODE) {
          if (isBool(val) || isNil(val)) {
            u8 enc = isNil(val) ? 0 : (val == VAL_TRUE ? 2 : 1);
            if (k <= (i64)t->arrLen) {
              t->boolArr[k - 1] = enc;
              return;
            }
            if (k <= (i64)t->arrLen * 2 + 16) {
              if (!extraCanBoolRange(t->arrLen, (u32)k)) {
                tblDemoteBool(t);
              } else {
                u32 oldLen = t->arrLen;
                tblGrowBool(t, k);
                if (k - 1 > (i64)oldLen)
                  std::memset(t->boolArr + oldLen, 0, (size_t)(k - 1 - (i64)oldLen));
                migrateExtraToBool(oldLen, (u32)k);
                t->boolArr[k - 1] = enc;
                t->arrLen = (u32)k;
                if (t->extra && !t->extra->map.empty()) {
                  for (auto it = t->extra->map.find(valNum((double)(t->arrLen + 1)));
                       it != t->extra->map.end() && (isBool(it->second) || isNil(it->second));
                       it = t->extra->map.find(valNum((double)(t->arrLen + 1)))) {
                    tblGrowBool(t, (i64)t->arrLen + 1);
                    t->boolArr[t->arrLen++] = isNil(it->second) ? 0 : (it->second == VAL_TRUE ? 2 : 1);
                    t->extra->eraseIt(it);
                  }
                }
                return;
              }
            } else {
              if (!t->extra)
                t->extra = new TableExtra();
              t->extra->set(canonKey(key), val);
              return;
            }
          } else {
            tblDemoteBool(t);
          }
        }
        if (t->flags & TF_NUM_MODE) {
          if (k <= (i64)t->arrLen) {
            if (isNum(val)) {
              t->numArr[k - 1] = asNum(val);
              return;
            }
            tblDemoteNum(t);
          } else if (k == (i64)t->arrLen + 1) {
            if (isNum(val)) {
              if (t->extra) {
                auto it0 = t->extra->map.find(valNum((double)k));
                if (it0 != t->extra->map.end())
                  t->extra->eraseIt(it0);
              }
              tblPushNum(t, asNum(val));
              if (t->extra) {
                for (auto it = t->extra->map.find(valNum((double)(t->arrLen + 1)));
                     it != t->extra->map.end() && isNum(it->second);
                     it = t->extra->map.find(valNum((double)(t->arrLen + 1)))) {
                  tblPushNum(t, asNum(it->second));
                  t->extra->eraseIt(it);
                }
              }
              return;
            }
            tblDemoteNum(t);
          } else if (k <= (i64)t->arrLen * 2 + 16) {
            tblDemoteNum(t);
          } else {
            if (!t->extra)
              t->extra = new TableExtra();
            t->extra->set(canonKey(key), val);
            return;
          }
        }
        if (t->boxArr) {
          if (k <= (i64)t->arrLen) {
            t->boxArr[k - 1] = val;
            return;
          }
          if (k <= (i64)t->arrLen * 2 + 16) {
            u32 oldLen = t->arrLen;
            tblGrowBox(t, k);
            for (i64 i = oldLen; i < k - 1; i++)
              t->boxArr[i] = TAG_NIL;
            migrateExtraToBox(oldLen, (u32)k);
            t->boxArr[k - 1] = val;
            t->arrLen = (u32)k;
            if (t->extra && !t->extra->map.empty()) {
              for (auto it = t->extra->map.find(valNum((double)(t->arrLen + 1)));
                   it != t->extra->map.end();
                   it = t->extra->map.find(valNum((double)(t->arrLen + 1)))) {
                tblGrowBox(t, (i64)t->arrLen + 1);
                t->boxArr[t->arrLen++] = it->second;
                t->extra->eraseIt(it);
              }
            }
            return;
          }
        }
      }
      if (!t->extra)
        t->extra = new TableExtra();
      t->extra->set(canonKey(key), val);
      return;
    }
    if (isStr(key)) {
      rawSetStr(t, asStr(key), val);
      return;
    }
    if (!t->extra)
      t->extra = new TableExtra();
    t->extra->set(key, val);
  }

  i64 rawTblLen(LuaTable* t) {
    auto extendExtra = [&](i64 n) {
      if (t->extra)
        while (t->extra->map.count(valNum((double)(n + 1))))
          n++;
      return n;
    };
    if (t->flags & (TF_NUM_MODE | TF_INT_MODE))
      return extendExtra(t->arrLen);
    if ((t->flags & TF_BOOL_MODE) && t->boolArr && t->arrLen > 0) {
      if (t->boolArr[t->arrLen - 1] != 0)
        return extendExtra(t->arrLen);
      i64 lo = 0, hi = t->arrLen;
      while (hi - lo > 1) {
        i64 mid = (lo + hi) / 2;
        if (t->boolArr[mid - 1] == 0)
          hi = mid;
        else
          lo = mid;
      }
      return lo;
    }
    if (t->boxArr && t->arrLen > 0) {
      if (t->boxArr[t->arrLen - 1] != TAG_NIL)
        return extendExtra(t->arrLen);
      // Binary search for a border i where boxArr[i-1] ~= nil and boxArr[i] == nil
      i64 lo = 0, hi = t->arrLen;
      while (hi - lo > 1) {
        i64 mid = (lo + hi) / 2;
        if (t->boxArr[mid - 1] == TAG_NIL)
          hi = mid;
        else
          lo = mid;
      }
      return lo;
    }
    return extendExtra(0);
  }

  // ── Metatables, IC Recording, and Semantic Operations ─────────────────────
  LuaTable* getMetatable(u64 v) const {
    if (isTbl(v))
      return asTbl(v)->metatable;
    if (isUserdata(v))
      return asUserdata(v)->metatable;
    if (isLightUD(v))
      return lightUdMeta;
    if (isStr(v))
      return strMeta;
    if (isFile(v))
      return fileMeta;
    if (isBuffer(v))
      return bufMeta;
    if (isNil(v))
      return nilMeta;
    if (isBool(v))
      return boolMeta;
    if (isNum(v))
      return numMeta;
    if (isFunc(v) || isCFunc(v) || isCClosure(v))
      return funcMeta;
    if (isThread(v))
      return threadMeta;
    if (isCData(v)) {
      LuaCData* cd = asCData(v);
      if (cd->kind == CD_VALUE && cd->ctypeId < ctypes.size()) {
        const CType& ct = ctypes[cd->ctypeId];
        if (ct.metatype)
          return ct.metatype;
        if (ct.kind == CT_PTR && ct.elemType < ctypes.size())
          return ctypes[ct.elemType].metatype;
      }
    }
    return nullptr;
  }
  std::string typeNameOf(u64 v) {
    if (LuaTable* mt = getMetatable(v)) {
      u64 nm = rawGetStr(mt, sName);
      if (isStr(nm))
        return asStr(nm)->s;
    }
    if (isNil(v))
      return "nil";
    if (isBool(v))
      return "boolean";
    if (isNum(v))
      return "number";
    if (isStr(v))
      return "string";
    if (isTbl(v))
      return "table";
    if (isThread(v))
      return "thread";
    if (isFile(v) || isBuffer(v) || isUserdata(v) || isLightUD(v))
      return "userdata";
    if (isCData(v))
      return "cdata";
    return "function";
  }
  u64 getMetaEvent(u64 v, LuaString* ev) {
    LuaTable* mt = getMetatable(v);
    return mt ? rawGetStr(mt, ev) : TAG_NIL;
  }
  static u8 classifyVal(u64 v) { return isNum(v) ? 1 : isTbl(v) ? 2
                                                   : isBool(v)  ? 3
                                                                : 4; }
  static void recordElemIC(ElemIC* ic, LuaTable* t, u64 v) {
    if (!ic)
      return;
    u8 ek = (t->flags & TF_NUM_MODE) ? EK_NUM : (t->boxArr ? EK_BOX : EK_MIXED);
    if (ic->kind == EK_NONE)
      ic->kind = ek;
    else if (ic->kind != ek)
      ic->kind = EK_MIXED;
    u8 vk = classifyVal(v);
    if (ic->valKind == 0)
      ic->valKind = vk;
    else if (ic->valKind != vk)
      ic->valKind = 4;
  }
  static void recordCallIC(CallIC* ic, u64 target) {
    if (!ic || ic->mega)
      return;
    for (u8 i = 0; i < ic->count; i++)
      if (ic->targets[i] == target)
        return;
    if (ic->count < MAX_PIC)
      ic->targets[ic->count++] = target;
    else
      ic->mega = true;
  }

  u64 callMeta(u64 mm, const char* mmName, u64* args, u64 nargs, u16 nwant) {
    pendingCallName = mmName;
    pendingCallNameWhat = "metamethod";
    u64 r = call(mm, args, nargs, nwant);
    pendingCallName = nullptr;
    pendingCallNameWhat = nullptr;
    return r;
  }
  u64 getTable(u64 obj, u64 key, ElemIC* ic = nullptr) {
    if (isCData(obj))
      return cdataGet(asCData(obj), key, ic);
    for (int depth = 0; depth < 100; depth++) {
      if (isTbl(obj)) {
        LuaTable* t = asTbl(obj);
        u64 v = rawGet(t, key);
        if (v != TAG_NIL) {
          recordElemIC(ic, t, v);
          return v;
        }
        if (!(t->flags & TF_HAS_META)) {
          recordElemIC(ic, t, v);
          return TAG_NIL;
        }
      }
      u64 mm = getMetaEvent(obj, sIdx);
      if (mm == TAG_NIL) {
        if (isTbl(obj))
          return TAG_NIL;
        raiseError("attempt to index a " + typeNameOf(obj) + " value");
      }
      if (isTbl(mm)) {
        obj = mm;
        continue;
      }
      u64 args[2] = {obj, key};
      return callMeta(mm, "__index", args, 2, 1);
    }
    raiseError("loop in gettable");
  }

  void setTable(u64 obj, u64 key, u64 val, ElemIC* ic = nullptr) {
    if (isCData(obj)) {
      cdataSet(asCData(obj), key, val, ic);
      return;
    }
    for (int depth = 0; depth < 100; depth++) {
      if (isTbl(obj)) {
        LuaTable* t = asTbl(obj);
        if (!(t->flags & TF_HAS_META) || rawGet(t, key) != TAG_NIL) {
          rawSet(t, key, val);
          recordElemIC(ic, t, val);
          return;
        }
      }
      u64 mm = getMetaEvent(obj, sNewIdx);
      if (mm == TAG_NIL) {
        if (isTbl(obj)) {
          rawSet(asTbl(obj), key, val);
          recordElemIC(ic, asTbl(obj), val);
          return;
        }
        raiseError("attempt to index a " + typeNameOf(obj) + " value");
      }
      if (isTbl(mm)) {
        obj = mm;
        continue;
      }
      u64 args[3] = {obj, key, val};
      callMeta(mm, "__newindex", args, 3, 0);
      return;
    }
    raiseError("loop in settable");
  }

  // Record a PropIC entry for getField / setField
  void recordPropOwn(PropIC* ic, LuaTable* t, u32 slot, u64 val, bool isSet) {
    if (!ic || ic->mega || t->shapeId == SHAPE_DICT || (t->flags & TF_PROTO))
      return;
    LuaTable* mt = t->metatable;
    if (mt) {
      if (isSet) {
        if (rawGetStr(mt, sNewIdx) != TAG_NIL)
          return;
      } else {
        u64 idx = rawGetStr(mt, sIdx);
        if (idx != TAG_NIL) {
          if (!isTbl(idx))
            return;
          if (rawGetStr(asTbl(idx), ic->key) != TAG_NIL)
            return;
          if (asTbl(idx)->metatable)
            return;
        }
      }
    }
    u8 vk = classifyVal(val);
    for (u8 i = 0; i < ic->count; i++) {
      PropICEntry& e = ic->entries[i];
      if (e.kind == PK_OWN && e.shapeId == t->shapeId) {
        if (e.valKind == 0)
          e.valKind = vk;
        else if (e.valKind != vk)
          e.valKind = 4;
        e.epoch = protoEpoch;
        return;
      }
    }
    if (ic->count < MAX_PIC) {
      PropICEntry& e = ic->entries[ic->count++];
      e.kind = PK_OWN;
      e.shapeId = t->shapeId;
      e.slot = slot;
      e.hasMeta = mt ? 1 : 0;
      e.epoch = protoEpoch;
      e.cachedVal = TAG_NIL;
      e.valKind = vk;
    } else {
      ic->mega = true;
    }
  }

  void recordPropProto(PropIC* ic, LuaTable* t, u64 val) {
    if (!ic || ic->mega || t->shapeId == SHAPE_DICT)
      return;
    for (u8 i = 0; i < ic->count; i++) {
      PropICEntry& e = ic->entries[i];
      if (e.kind == PK_PROTO && e.shapeId == t->shapeId) {
        e.epoch = protoEpoch;
        e.cachedVal = val;
        return;
      }
    }
    if (ic->count < MAX_PIC) {
      PropICEntry& e = ic->entries[ic->count++];
      e.kind = PK_PROTO;
      e.shapeId = t->shapeId;
      e.slot = 0;
      e.hasMeta = t->metatable ? 1 : 0;
      e.epoch = protoEpoch;
      e.cachedVal = val;
      e.valKind = classifyVal(val);
    } else {
      ic->mega = true;
    }
  }

  u64 getField(u64 obj, PropIC* ic) {
    if (isTbl(obj)) {
      LuaTable* t = asTbl(obj);
      if (ic->count > 0) {
        PropICEntry& e = ic->entries[0];
        if (e.shapeId == t->shapeId && (!e.hasMeta || e.epoch == protoEpoch)) {
          if (e.kind == PK_OWN) {
            u64 v = t->slots[e.slot];
            if (v != TAG_NIL || !e.hasMeta) {
              u8 vk = classifyVal(v);
              if (e.valKind != vk)
                e.valKind = e.valKind == 0 ? vk : 4;
              return v;
            }
          } else if (e.kind == PK_PROTO) {
            return e.cachedVal;
          }
        }
      }
      if (t->shapeId != SHAPE_DICT) {
        auto it = shapes[t->shapeId].propSlot.find(ic->propId);
        if (it != shapes[t->shapeId].propSlot.end()) {
          u64 v = t->slots[it->second];
          if (v != TAG_NIL || !(t->flags & TF_HAS_META)) {
            recordPropOwn(ic, t, it->second, v, false);
            return v;
          }
          // Own slot is nil, check metatable __index
          u64 mm = getMetaEvent(obj, sIdx);
          if (mm == TAG_NIL) {
            recordPropOwn(ic, t, it->second, TAG_NIL, false);
            return TAG_NIL;
          }
          if (isTbl(mm)) {
            u64 pv = getTable(mm, valStr(ic->key));
            if (pv == TAG_NIL && !asTbl(mm)->metatable)
              recordPropOwn(ic, t, it->second, TAG_NIL, false);
            return pv;
          }
          u64 args[2] = {obj, valStr(ic->key)};
          return callMeta(mm, "__index", args, 2, 1);
        }
        // Not an own property: check metatable __index table (or negative cache if absent)
        if (!t->metatable) {
          recordPropProto(ic, t, TAG_NIL);
          return TAG_NIL;
        }
        u64 mm = rawGetStr(t->metatable, sIdx);
        if (mm == TAG_NIL) {
          recordPropProto(ic, t, TAG_NIL);
          return TAG_NIL;
        }
        if (isTbl(mm)) {
          u64 pv = rawGetStr(asTbl(mm), ic->key);
          if (pv != TAG_NIL || !asTbl(mm)->metatable) {
            recordPropProto(ic, t, pv);
            return pv;
          }
        }
      }
    }
    return getTable(obj, valStr(ic->key));
  }

  void setField(u64 obj, PropIC* ic, u64 val) {
    if (isTbl(obj)) {
      LuaTable* t = asTbl(obj);
      if (ic->count > 0) {
        PropICEntry& e = ic->entries[0];
        if (e.kind == PK_OWN && e.shapeId == t->shapeId && (!e.hasMeta || e.epoch == protoEpoch)) {
          if (!isNum(val))
            markShapeNonNum(t->shapeId);
          t->slots[e.slot] = val;
          u8 vk = classifyVal(val);
          if (e.valKind != vk)
            e.valKind = e.valKind == 0 ? vk : 4;
          return;
        }
      }
      if (t->shapeId != SHAPE_DICT) {
        auto it = shapes[t->shapeId].propSlot.find(ic->propId);
        if (it != shapes[t->shapeId].propSlot.end()) {
          if (t->slots[it->second] != TAG_NIL || !(t->flags & TF_HAS_META) || rawGetStr(t->metatable, sNewIdx) == TAG_NIL) {
            if (t->flags & TF_PROTO) {
              protoEpoch++;
              if (isArithMetaKey(ic->key))
                anyArithMeta = true;
            }
            if (!isNum(val))
              markShapeNonNum(t->shapeId);
            t->slots[it->second] = val;
            recordPropOwn(ic, t, it->second, val, true);
            return;
          }
        }
      }
    }
    setTable(obj, valStr(ic->key), val);
  }

  bool toNumberVal(u64 v, double& out) const {
    if (isNum(v)) {
      out = asNum(v);
      return true;
    }
    if (isStr(v))
      return parseNumberStr(asStr(v)->s, out);
    return false;
  }

  u64 doArith(u8 op, u64 a, u64 b) {
    if (op >= OP_BAND && op <= OP_SHR)
      return doBitBin(op, a, b);
    if (isCData(a) || isCData(b))
      return cdataArith(op, a, b);
    double x = 0, y = 0;
    if (toNumberVal(a, x) && toNumberVal(b, y)) {
      double r = op == OP_ADD ? x + y : op == OP_SUB ? x - y
                                    : op == OP_MUL   ? x * y
                                    : op == OP_DIV   ? x / y
                                    : op == OP_IDIV  ? std::floor(x / y)
                                    : op == OP_MOD   ? luaMod(x, y)
                                                     : std::pow(x, y);
      return valNum(r);
    }
    LuaString* ev = op == OP_ADD ? sAdd : op == OP_SUB ? sSub
                                      : op == OP_MUL   ? sMul
                                      : op == OP_DIV   ? sDiv
                                      : op == OP_IDIV  ? sIdiv
                                      : op == OP_MOD   ? sMod
                                                       : sPow;
    u64 mm = getMetaEvent(a, ev);
    if (mm == TAG_NIL)
      mm = getMetaEvent(b, ev);
    if (mm != TAG_NIL) {
      u64 args[2] = {a, b};
      return callMeta(mm, ev->s.c_str(), args, 2, 1);
    }
    u64 bad = toNumberVal(a, x) ? b : a;
    raiseError("attempt to perform arithmetic on a " + typeNameOf(bad) + " value");
  }

  static i64 evalBitBinI64(u8 op, i64 ia, i64 ib) {
    u64 ua = (u64)ia, ub = (u64)ib;
    if (op == OP_BAND)
      return (i64)(ua & ub);
    if (op == OP_BOR)
      return (i64)(ua | ub);
    if (op == OP_BXOR)
      return (i64)(ua ^ ub);
    if (op == OP_SHL) {
      if (ib < 0) {
        u64 sh = (u64)(-(ib + 1)) + 1ull;
        return sh >= 64 ? 0 : (i64)(ua >> sh);
      }
      return ub >= 64 ? 0 : (i64)(ua << ub);
    }
    // OP_SHR (logical right shift per Lua 5.3+)
    if (ib < 0) {
      u64 sh = (u64)(-(ib + 1)) + 1ull;
      return sh >= 64 ? 0 : (i64)(ua << sh);
    }
    return ub >= 64 ? 0 : (i64)(ua >> ub);
  }

  u64 doBitBin(u8 op, u64 a, u64 b) {
    double dx = 0, dy = 0;
    bool okx = toNumberVal(a, dx), oky = toNumberVal(b, dy);
    if (okx && oky) {
      i64 ia = 0, ib = 0;
      if (!dblToInt64(dx, ia) || !dblToInt64(dy, ib))
        raiseError("number has no integer representation");
      return valNum((double)evalBitBinI64(op, ia, ib));
    }
    LuaString* ev = op == OP_BAND ? sBand : op == OP_BOR ? sBor
                                        : op == OP_BXOR  ? sBxor
                                        : op == OP_SHL   ? sShl
                                                         : sShr;
    u64 mm = getMetaEvent(a, ev);
    if (mm == TAG_NIL)
      mm = getMetaEvent(b, ev);
    if (mm != TAG_NIL) {
      u64 args[2] = {a, b};
      return callMeta(mm, ev->s.c_str(), args, 2, 1);
    }
    u64 bad = okx ? b : a;
    raiseError("attempt to perform bitwise operation on a " + typeNameOf(bad) + " value");
  }

  u64 doBitNot(u64 a) {
    double dx = 0;
    if (toNumberVal(a, dx)) {
      i64 ia = 0;
      if (!dblToInt64(dx, ia))
        raiseError("number has no integer representation");
      return valNum((double)(i64)(~(u64)ia));
    }
    u64 mm = getMetaEvent(a, sBnot);
    if (mm != TAG_NIL) {
      u64 args[2] = {a, a};
      return callMeta(mm, "__bnot", args, 2, 1);
    }
    raiseError("attempt to perform bitwise operation on a " + typeNameOf(a) + " value");
  }

  u64 doNeg(u64 a) {
    if (isCData(a))
      return cdataNeg(a);
    double x = 0;
    if (toNumberVal(a, x))
      return valNum(-x);
    u64 mm = getMetaEvent(a, sUnm);
    if (mm != TAG_NIL) {
      u64 args[2] = {a, a};
      return callMeta(mm, "__unm", args, 2, 1);
    }
    raiseError("attempt to perform arithmetic on a " + typeNameOf(a) + " value");
  }

  u64 doLen(u64 a) {
    if (isStr(a))
      return valNum((double)asStr(a)->s.size());
    if (isTbl(a)) {
      u64 mm = getMetaEvent(a, sLen);
      if (mm != TAG_NIL) {
        u64 args[2] = {a, a};
        return callMeta(mm, "__len", args, 2, 1);
      }
      return valNum((double)rawTblLen(asTbl(a)));
    }
    u64 mm = getMetaEvent(a, sLen);
    if (mm != TAG_NIL) {
      u64 args[2] = {a, a};
      return callMeta(mm, "__len", args, 2, 1);
    }
    raiseError("attempt to get length of a " + typeNameOf(a) + " value");
  }

  u64 doConcat(u64 a, u64 b) {
    if ((isStr(a) || isNum(a)) && (isStr(b) || isNum(b)))
      return valStr(makeStr(toString(a) + toString(b)));
    u64 mm = getMetaEvent(a, sConcat);
    if (mm == TAG_NIL)
      mm = getMetaEvent(b, sConcat);
    if (mm != TAG_NIL) {
      u64 args[2] = {a, b};
      return callMeta(mm, "__concat", args, 2, 1);
    }
    u64 bad = (isStr(a) || isNum(a)) ? b : a;
    raiseError("attempt to concatenate a " + typeNameOf(bad) + " value");
  }

  bool doEq(u64 a, u64 b) {
    if (isCData(a) || isCData(b))
      return cdataEq(a, b);
    if (rawLuaEq(a, b))
      return true;
    if ((isTbl(a) && isTbl(b)) || (isUserdata(a) && isUserdata(b))) {
      u64 mm1 = getMetaEvent(a, sEq), mm2 = getMetaEvent(b, sEq);
      if (mm1 != TAG_NIL && mm1 == mm2) {
        u64 args[2] = {a, b};
        return isTruthy(callMeta(mm1, "__eq", args, 2, 1));
      }
    }
    return false;
  }

  bool doLt(u64 a, u64 b) {
    if (isCData(a) || isCData(b))
      return cdataLt(a, b);
    if (isNum(a) && isNum(b))
      return asNum(a) < asNum(b);
    if (isStr(a) && isStr(b))
      return asStr(a)->s < asStr(b)->s;
    u64 mm = getMetaEvent(a, sLt);
    if (mm == TAG_NIL)
      mm = getMetaEvent(b, sLt);
    if (mm != TAG_NIL) {
      u64 args[2] = {a, b};
      return isTruthy(callMeta(mm, "__lt", args, 2, 1));
    }
    raiseError("attempt to compare " + typeNameOf(a) + " with " + typeNameOf(b));
  }

  bool doLe(u64 a, u64 b) {
    if (isCData(a) || isCData(b))
      return cdataLe(a, b);
    if (isNum(a) && isNum(b))
      return asNum(a) <= asNum(b);
    if (isStr(a) && isStr(b))
      return asStr(a)->s <= asStr(b)->s;
    u64 mm = getMetaEvent(a, sLe);
    if (mm == TAG_NIL)
      mm = getMetaEvent(b, sLe);
    if (mm != TAG_NIL) {
      u64 args[2] = {a, b};
      return isTruthy(callMeta(mm, "__le", args, 2, 1));
    }
    mm = getMetaEvent(a, sLt);
    if (mm == TAG_NIL)
      mm = getMetaEvent(b, sLt);
    if (mm != TAG_NIL) {
      u64 args[2] = {b, a};
      return !isTruthy(callMeta(mm, "__lt", args, 2, 1));
    }
    raiseError("attempt to compare " + typeNameOf(a) + " with " + typeNameOf(b));
  }

  std::string toString(u64 v) {
    if (isCData(v))
      return cdataToString(asCData(v));
    if (isTbl(v) || isFile(v) || isBuffer(v) || isUserdata(v) || isLightUD(v)) {
      u64 mm = getMetaEvent(v, sToStr);
      if (mm != TAG_NIL) {
        u64 args[1] = {v};
        u64 r = call(mm, args, 1, 1);
        if (isStr(r))
          return asStr(r)->s;
        if (isNum(r))
          v = r;
      }
    }
    if (isNum(v)) {
      char buf[64];
      std::snprintf(buf, sizeof(buf), "%.14g", asNum(v));
      return buf;
    }
    if (isNil(v))
      return "nil";
    if (isBool(v))
      return (v & 1) ? "true" : "false";
    if (isStr(v))
      return asStr(v)->s;
    char buf[128];
    if (isTbl(v)) {
      std::string tn = typeNameOf(v);
      std::snprintf(buf, sizeof(buf), "%s: %p", tn.c_str(), (void*)asTbl(v));
      return buf;
    }
    if (isThread(v)) {
      std::snprintf(buf, sizeof(buf), "thread: %p", (void*)asThread(v));
      return buf;
    }
    if (isFile(v)) {
      LuaFile* f = asFile(v);
      if (f->closed)
        return "file (closed)";
      std::snprintf(buf, sizeof(buf), "file (%p)", (void*)f->fp);
      return buf;
    }
    if (isBuffer(v)) {
      LuaBuffer* b = asBuffer(v);
      return b->data.substr(b->rpos);
    }
    if (isUserdata(v)) {
      std::string tn = typeNameOf(v);
      LuaUserdata* u = asUserdata(v);
      std::snprintf(buf, sizeof(buf), "%s: %p", tn.c_str(), u->data ? u->data : (void*)u);
      return buf;
    }
    if (isLightUD(v)) {
      std::snprintf(buf, sizeof(buf), "userdata: %p", asLightUD(v));
      return buf;
    }
    if (isCClosure(v)) {
      std::snprintf(buf, sizeof(buf), "function: %p", (void*)asCClosure(v));
      return buf;
    }
    if (isFunc(v)) {
      std::snprintf(buf, sizeof(buf), "function: %p", (void*)asClosure(v));
      return buf;
    }
    std::snprintf(buf, sizeof(buf), "function: 0x%llx", (unsigned long long)asCFunc(v));
    return buf;
  }

  void setRet(u64 v) {
    nret = 1;
    retBuf[0] = v;
  }
  void setRet2(u64 a, u64 b) {
    nret = 2;
    retBuf[0] = a;
    retBuf[1] = b;
  }
  void ensureRet(size_t n) {
    if (retBuf.size() < n) {
      retBuf.resize(n, TAG_NIL);
      retBufData = retBuf.data();
    }
  }

  void initFfiBuiltins();
  u32 ffiMakePtrType(u32 elemType, bool isConst = false, bool isPtrConst = false);
  u32 ffiMakeArrayType(u32 elemType, u32 nelem, bool isVla = false);
  std::string ffiFormatType(u32 ctid) const;
  u32 ffiResolveType(u64 v, const char* fnName, const u64* params = nullptr, u64 nparams = 0);
  void ffiCdef(const std::string& decl, const u64* params = nullptr, u64 nparams = 0);
  u64 ffiNew(u32 ctid, const u64* args, u64 nargs);
  u64 ffiCast(u32 ctid, u64 val);
  u64 ffiReadAt(u32 ctid, void* addr, LuaCData* anchor);
  void ffiWriteAt(u32 ctid, void* addr, u64 val);
  u64 ffiReadField(const CField& f, void* structBase, LuaCData* anchor);
  void ffiWriteField(const CField& f, void* structBase, u64 val);
  LuaCData* ffiCreateCallback(u32 ptrTypeId, u64 luaFn);
  void* ffiToRawPtr(u64 v, const char* fnName, bool allowStr = false, size_t* outStrLen = nullptr);
  u64 callCClosure(LuaCClosure* ccl, const u64* args, u64 nargs);
  bool cdataToNumber(LuaCData* cd, double& out) const;
  u64 cdataGet(LuaCData* cd, u64 key, ElemIC* ic);
  void cdataSet(LuaCData* cd, u64 key, u64 val, ElemIC* ic);
  u64 cdataCall(LuaCData* cd, u64* args, u64 nargs, u16 nwant);
  u64 cdataArith(u8 op, u64 a, u64 b);
  u64 cdataNeg(u64 a);
  bool cdataEq(u64 a, u64 b);
  bool cdataLt(u64 a, u64 b);
  bool cdataLe(u64 a, u64 b);
  std::string cdataToString(LuaCData* cd);
  void fireHook(HookState& hs, const char* ev, i64 line = -1);
  std::string dumpProto(LuaProto* fn, bool strip);
  LuaProto* undumpProto(const std::string& data, std::string& errOut);

  void initStdLib();
  u64 callCFunc(u64 id, const u64* args, u64 nargs);
  u64 call(u64 callee, u64* args, u64 nargs, u16 nwant = 1);
  u64 execBytecode(LuaThread* th, LuaClosure* cl, const u64* args, u64 nargs, const u64* deoptRegs, size_t startPc);
  u64 execInterp(LuaClosure* cl, const u64* args, u64 nargs, const u64* deoptRegs = nullptr, size_t startPc = 0) {
    return execBytecode(nullptr, cl, args, nargs, deoptRegs, startPc);
  }
  bool execThread(LuaThread* th, const u64* resumeArgs, u64 nResumeArgs) {
    execBytecode(th, nullptr, resumeArgs, nResumeArgs, nullptr, 0);
    return true;
  }
  bool resumeThread(LuaThread* th, const u64* args, u64 nargs);
  LuaProto* compileStringChunk(const std::string& src, const std::string& name, std::string& errOut);
  LuaFile* checkOpenFile(u64 v, const char* fnName);
  LuaBuffer* checkBuffer(u64 v, const char* fnName);
  std::string formatStringImpl(const std::string& fmt, const u64* args, u64 nargs, u64 startArg);
  u64 readFileImpl(LuaFile* f, const u64* fmts, u64 nfmts);
  JitEntryFn jitCompile(LuaProto* root, i32 osrHeadPc = -1);
  JitEntryFn jitCompileForOsr(LuaProto* fn, LuaClosure* cl, size_t lpc, u64* R);
};

// ── Lua 5.1 Pattern Matching (find / match / gmatch / gsub) ─────────────────
namespace LuaPat {
static constexpr int MAX_CAPS = 32;
static constexpr int MAX_DEPTH = 200;

struct MatchState {
  const char *src = nullptr, *srcEnd = nullptr, *pEnd = nullptr;
  int level = 0, depth = 0;
  std::string err;
  struct Cap {
    const char* init = nullptr;
    ptrdiff_t len = 0;  // -1 = unfinished, -2 = position capture
  } caps[MAX_CAPS];
};

static bool matchClass(unsigned char c, char cl) {
  bool res = false;
  switch (std::tolower((unsigned char)cl)) {
  case 'a': res = std::isalpha(c) != 0; break;
  case 'c': res = std::iscntrl(c) != 0; break;
  case 'd': res = std::isdigit(c) != 0; break;
  case 'l': res = std::islower(c) != 0; break;
  case 'p': res = std::ispunct(c) != 0; break;
  case 's': res = std::isspace(c) != 0; break;
  case 'u': res = std::isupper(c) != 0; break;
  case 'w': res = std::isalnum(c) != 0; break;
  case 'x': res = std::isxdigit(c) != 0; break;
  case 'z': res = (c == 0); break;
  default: return (unsigned char)cl == c;
  }
  return std::islower((unsigned char)cl) ? res : !res;
}

static const char* classEnd(MatchState& ms, const char* p) {
  if (*p == '%') {
    if (p + 1 >= ms.pEnd) {
      ms.err = "malformed pattern (ends with '%')";
      return ms.pEnd;
    }
    return p + 2;
  }
  if (*p == '[') {
    p++;
    if (p < ms.pEnd && *p == '^')
      p++;
    do {
      if (p >= ms.pEnd) {
        ms.err = "malformed pattern (missing ']')";
        return ms.pEnd;
      }
      if (*p == '%' && p + 1 < ms.pEnd)
        p++;
      p++;
    } while (p < ms.pEnd && *p != ']');
    if (p >= ms.pEnd) {
      ms.err = "malformed pattern (missing ']')";
      return ms.pEnd;
    }
    return p + 1;
  }
  return p + 1;
}

static bool matchBracket(unsigned char c, const char* p, const char* ec) {
  bool sig = true;
  if (*(p + 1) == '^') {
    sig = false;
    p++;
  }
  while (++p < ec - 1) {
    if (*p == '%' && p + 1 < ec - 1) {
      p++;
      if (matchClass(c, *p))
        return sig;
    } else if (p + 2 < ec - 1 && *(p + 1) == '-') {
      p += 2;
      if ((unsigned char)*(p - 2) <= c && c <= (unsigned char)*p)
        return sig;
    } else if ((unsigned char)*p == c)
      return sig;
  }
  return !sig;
}

static bool singleMatch(unsigned char c, const char* p, const char* ep) {
  switch (*p) {
  case '.': return true;
  case '%': return matchClass(c, *(p + 1));
  case '[': return matchBracket(c, p, ep);
  default: return (unsigned char)*p == c;
  }
}

static const char* match(MatchState& ms, const char* s, const char* p) {
  if (ms.depth >= MAX_DEPTH) {
    ms.err = "pattern too complex";
    return nullptr;
  }
  ms.depth++;
  const char* result = nullptr;
init:
  if (p >= ms.pEnd) {
    result = s;
    goto done;
  }
  switch (*p) {
  case '(': {
    int l = ms.level;
    if (l >= MAX_CAPS) {
      ms.err = "too many captures";
      goto done;
    }
    ms.caps[l].init = s;
    ms.caps[l].len = (p + 1 < ms.pEnd && *(p + 1) == ')') ? -2 : -1;
    ms.level = l + 1;
    result = match(ms, s, (ms.caps[l].len == -2) ? p + 2 : p + 1);
    if (!result)
      ms.level = l;
    goto done;
  }
  case ')': {
    int l = ms.level - 1;
    while (l >= 0 && ms.caps[l].len != -1)
      l--;
    if (l < 0) {
      ms.err = "invalid pattern capture";
      goto done;
    }
    ms.caps[l].len = s - ms.caps[l].init;
    result = match(ms, s, p + 1);
    if (!result)
      ms.caps[l].len = -1;
    goto done;
  }
  case '%':
    if (p + 1 >= ms.pEnd) {
      ms.err = "malformed pattern (ends with '%')";
      goto done;
    }
    if (p[1] == 'b') {
      if (p + 3 >= ms.pEnd) {
        ms.err = "malformed pattern (missing arguments to '%b')";
        goto done;
      }
      if (s < ms.srcEnd && *s == p[2]) {
        char b = p[2], e = p[3];
        int cont = 1;
        while (++s < ms.srcEnd) {
          if (*s == e) {
            if (--cont == 0) {
              s++;
              p += 4;
              goto init;
            }
          } else if (*s == b) {
            cont++;
          }
        }
      }
      goto done;
    }
    if (p[1] == 'f') {
      p += 2;
      if (p >= ms.pEnd || *p != '[') {
        ms.err = "missing '[' after '%f' in pattern";
        goto done;
      }
      const char* ep = classEnd(ms, p);
      if (!ms.err.empty())
        goto done;
      unsigned char prev = (s == ms.src) ? '\0' : (unsigned char)s[-1];
      unsigned char curr = (s < ms.srcEnd) ? (unsigned char)*s : '\0';
      if (!matchBracket(prev, p, ep) && matchBracket(curr, p, ep)) {
        p = ep;
        goto init;
      }
      goto done;
    }
    if (p[1] >= '0' && p[1] <= '9') {
      int l = p[1] - '1';
      if (l < 0 || l >= ms.level || ms.caps[l].len < 0) {
        ms.err = "invalid capture index";
        goto done;
      }
      size_t clen = (size_t)ms.caps[l].len;
      if ((size_t)(ms.srcEnd - s) >= clen && std::memcmp(ms.caps[l].init, s, clen) == 0) {
        s += clen;
        p += 2;
        goto init;
      }
      goto done;
    }
    break;
  case '$':
    if (p + 1 == ms.pEnd) {
      result = (s == ms.srcEnd) ? s : nullptr;
      goto done;
    }
    break;
  default: break;
  }
  {
    const char* ep = classEnd(ms, p);
    if (!ms.err.empty())
      goto done;
    bool m = (s < ms.srcEnd) && singleMatch((unsigned char)*s, p, ep);
    if (ep < ms.pEnd) {
      char q = *ep;
      if (q == '?') {
        if (m)
          if (const char* res = match(ms, s + 1, ep + 1)) {
            result = res;
            goto done;
          }
        if (!ms.err.empty())
          goto done;
        p = ep + 1;
        goto init;
      }
      if (q == '*' || q == '+') {
        if (q == '+' && !m)
          goto done;
        const char* start = (q == '+') ? s + 1 : s;
        ptrdiff_t i = 0;
        while (start + i < ms.srcEnd && singleMatch((unsigned char)start[i], p, ep))
          i++;
        while (i >= 0) {
          if (const char* res = match(ms, start + i, ep + 1)) {
            result = res;
            goto done;
          }
          if (!ms.err.empty())
            goto done;
          i--;
        }
        goto done;
      }
      if (q == '-') {
        for (;;) {
          if (const char* res = match(ms, s, ep + 1)) {
            result = res;
            goto done;
          }
          if (!ms.err.empty())
            goto done;
          if (s < ms.srcEnd && singleMatch((unsigned char)*s, p, ep))
            s++;
          else
            goto done;
        }
      }
    }
    if (!m)
      goto done;
    s++;
    p = ep;
    goto init;
  }
done:
  ms.depth--;
  return result;
}
}  // namespace LuaPat

// ── Lua 5.3+ Binary Struct Pack / Unpack (string.pack / unpack / packsize) ─
namespace LuaPack {
static constexpr size_t MAX_INTSIZE = 16;

static bool hostLittleEndian() {
  u16 x = 1;
  return *(const u8*)&x == 1;
}

struct Header {
  bool little = hostLittleEndian();
  size_t maxAlign = 1;
};

enum OptKind : u8 {
  K_INT,
  K_UINT,
  K_FLOAT,
  K_DOUBLE,
  K_CHAR,
  K_STRING,
  K_ZSTR,
  K_PADDING,
  K_PADDALIGN,
  K_NOP,
};

static size_t parseOptNum(const char*& p, size_t def, VM& vm) {
  if (!std::isdigit((unsigned char)*p))
    return def;
  size_t v = 0;
  while (std::isdigit((unsigned char)*p)) {
    size_t d = (size_t)(*p++ - '0');
    if (v > (std::numeric_limits<size_t>::max() - d) / 10)
      vm.raiseError("integral size overflow in format");
    v = v * 10 + d;
  }
  return v;
}

static OptKind getOption(Header& h, const char*& fmt, size_t& size, VM& vm) {
  char c = *fmt++;
  size = 0;
  switch (c) {
  case 'b': size = 1; return K_INT;
  case 'B': size = 1; return K_UINT;
  case 'h': size = sizeof(short); return K_INT;
  case 'H': size = sizeof(short); return K_UINT;
  case 'l': size = sizeof(long); return K_INT;
  case 'L': size = sizeof(long); return K_UINT;
  case 'j': size = sizeof(i64); return K_INT;
  case 'J': size = sizeof(u64); return K_UINT;
  case 'T': size = sizeof(size_t); return K_UINT;
  case 'f': size = sizeof(float); return K_FLOAT;
  case 'd':
  case 'n': size = sizeof(double); return K_DOUBLE;
  case 'i':
  case 'I': {
    size = parseOptNum(fmt, sizeof(int), vm);
    if (size < 1 || size > MAX_INTSIZE)
      vm.raiseError("integral size out of limits [1,16]");
    return c == 'i' ? K_INT : K_UINT;
  }
  case 's': {
    size = parseOptNum(fmt, sizeof(size_t), vm);
    if (size < 1 || size > MAX_INTSIZE)
      vm.raiseError("integral size out of limits [1,16]");
    return K_STRING;
  }
  case 'c': {
    if (!std::isdigit((unsigned char)*fmt))
      vm.raiseError("missing size for format option 'c'");
    size = parseOptNum(fmt, 0, vm);
    return K_CHAR;
  }
  case 'z': return K_ZSTR;
  case 'x': size = 1; return K_PADDING;
  case 'X': return K_PADDALIGN;
  case ' ': return K_NOP;
  case '<': h.little = true; return K_NOP;
  case '>': h.little = false; return K_NOP;
  case '=': h.little = hostLittleEndian(); return K_NOP;
  case '!': {
    size_t a = parseOptNum(fmt, alignof(max_align_t), vm);
    if (a < 1 || a > MAX_INTSIZE || (a & (a - 1)) != 0)
      vm.raiseError("alignment out of limits or not power of 2");
    h.maxAlign = a;
    return K_NOP;
  }
  default: vm.raiseError(std::string("invalid format option '") + c + "'");
  }
}

static OptKind getDetails(Header& h, size_t totalPos, const char*& fmt, size_t& size, size_t& nPad, VM& vm) {
  OptKind opt = getOption(h, fmt, size, vm);
  size_t align = size;
  if (opt == K_PADDALIGN) {
    if (*fmt == '\0' || getOption(h, fmt, align, vm) == K_CHAR || align == 0)
      vm.raiseError("invalid next option for option 'X'");
  }
  if (align <= 1 || opt == K_CHAR) {
    nPad = 0;
  } else {
    if (align > h.maxAlign)
      align = h.maxAlign;
    if ((align & (align - 1)) != 0)
      vm.raiseError("format asks for alignment not power of 2");
    nPad = (align - (totalPos & (align - 1))) & (align - 1);
  }
  return opt;
}

static void packInt(std::string& out, u64 val, bool isSigned, bool little, size_t size, VM& vm) {
  if (size < 8) {
    u64 lim = 1ull << (size * 8);
    if (isSigned) {
      i64 sv = (i64)val;
      i64 half = (i64)(lim >> 1);
      if (sv < -half || sv >= half)
        vm.raiseError("integer overflow");
    } else if (val >= lim) {
      vm.raiseError("unsigned overflow");
    }
  }
  u8 fill = (isSigned && (i64)val < 0) ? 0xFFu : 0x00u;
  u8 buf[MAX_INTSIZE];
  for (size_t i = 0; i < size; i++) {
    u8 b = (i < 8) ? (u8)((val >> (i * 8)) & 0xFFu) : fill;
    buf[little ? i : (size - 1 - i)] = b;
  }
  out.append((const char*)buf, size);
}

static u64 unpackInt(const char* data, bool isSigned, bool little, size_t size, VM& vm) {
  u64 res = 0;
  size_t limit = std::min<size_t>(size, 8);
  for (size_t i = limit; i-- > 0;) {
    u8 b = (u8)data[little ? i : (size - 1 - i)];
    res = (res << 8) | b;
  }
  if (size < 8) {
    if (isSigned) {
      u64 mask = 1ull << (size * 8 - 1);
      res = (res ^ mask) - mask;
    }
  } else if (size > 8) {
    u8 signByte = (isSigned && (i64)res < 0) ? 0xFFu : 0x00u;
    for (size_t i = 8; i < size; i++) {
      u8 b = (u8)data[little ? i : (size - 1 - i)];
      if (b != signByte)
        vm.raiseError("integer does not fit into Lua Integer");
    }
  }
  return res;
}

static void copyBytesEndian(void* dst, const void* src, size_t n, bool little) {
  if (little == hostLittleEndian()) {
    std::memcpy(dst, src, n);
  } else {
    const u8* s = (const u8*)src;
    u8* d = (u8*)dst;
    for (size_t i = 0; i < n; i++)
      d[i] = s[n - 1 - i];
  }
}
}  // namespace LuaPack

// ── Binary Serializer for LuaJIT string.buffer encode/decode ────────────────
namespace LuaSer {
static constexpr u8 T_NIL = 0, T_FALSE = 1, T_TRUE = 2, T_NUM = 3, T_STR = 4, T_TBL = 5;
static constexpr int MAX_DEPTH = 64;

static void writeVarU64(std::string& out, u64 v) {
  while (v >= 0x80u) {
    out.push_back((char)((v & 0x7Fu) | 0x80u));
    v >>= 7;
  }
  out.push_back((char)v);
}

static bool readVarU64(const char*& p, const char* end, u64& out) {
  out = 0;
  int shift = 0;
  while (p < end && shift < 64) {
    u8 b = (u8)*p++;
    out |= (u64)(b & 0x7Fu) << shift;
    if ((b & 0x80u) == 0)
      return true;
    shift += 7;
  }
  return false;
}

static void encodeVal(VM& vm, std::string& out, u64 v, int depth) {
  if (depth > MAX_DEPTH)
    vm.raiseError("cannot serialize deeply nested or cyclic table");
  if (isNil(v)) {
    out.push_back((char)T_NIL);
  } else if (isBool(v)) {
    out.push_back((char)(v == VAL_TRUE ? T_TRUE : T_FALSE));
  } else if (isNum(v)) {
    out.push_back((char)T_NUM);
    double d = asNum(v);
    char b[8];
    std::memcpy(b, &d, 8);
    out.append(b, 8);
  } else if (isStr(v)) {
    const std::string& s = asStr(v)->s;
    out.push_back((char)T_STR);
    writeVarU64(out, s.size());
    out.append(s);
  } else if (isTbl(v)) {
    LuaTable* t = asTbl(v);
    out.push_back((char)T_TBL);
    std::vector<std::pair<u64, u64>> entries;
    if (t->flags & TF_NUM_MODE) {
      for (u32 i = 0; i < t->arrLen; i++)
        entries.push_back({valNum((double)(i + 1)), valNum(t->numArr[i])});
    } else if (t->flags & TF_INT_MODE) {
      for (u32 i = 0; i < t->arrLen; i++)
        entries.push_back({valNum((double)(i + 1)), valNum((double)t->intArr[i])});
    } else if (t->flags & TF_BOOL_MODE) {
      for (u32 i = 0; i < t->arrLen; i++)
        if (t->boolArr[i] != 0)
          entries.push_back({valNum((double)(i + 1)), t->boolArr[i] == 2 ? VAL_TRUE : VAL_FALSE});
    } else if (t->boxArr) {
      for (u32 i = 0; i < t->arrLen; i++)
        if (t->boxArr[i] != TAG_NIL)
          entries.push_back({valNum((double)(i + 1)), t->boxArr[i]});
    }
    if (t->slots && t->shapeId != SHAPE_DICT) {
      const Shape& sh = vm.shapes[t->shapeId];
      for (u32 i = 0; i < sh.nslots; i++)
        if (t->slots[i] != TAG_NIL)
          entries.push_back({valStr(vm.propStrs[sh.slotProp[i]]), t->slots[i]});
    }
    if (t->extra)
      for (auto& kv : t->extra->map)
        entries.push_back({kv.first, kv.second});
    writeVarU64(out, entries.size());
    for (auto& kv : entries) {
      encodeVal(vm, out, kv.first, depth + 1);
      encodeVal(vm, out, kv.second, depth + 1);
    }
  } else {
    vm.raiseError("cannot serialize " + vm.typeNameOf(v));
  }
}

static u64 decodeVal(VM& vm, const char*& p, const char* end, int depth) {
  if (depth > MAX_DEPTH || p >= end)
    vm.raiseError("truncated or invalid encoded buffer");
  u8 tag = (u8)*p++;
  if (tag == T_NIL)
    return TAG_NIL;
  if (tag == T_FALSE)
    return VAL_FALSE;
  if (tag == T_TRUE)
    return VAL_TRUE;
  if (tag == T_NUM) {
    if ((size_t)(end - p) < 8)
      vm.raiseError("truncated number in buffer");
    double d = 0;
    std::memcpy(&d, p, 8);
    p += 8;
    return valNum(d);
  }
  if (tag == T_STR) {
    u64 len = 0;
    if (!readVarU64(p, end, len) || len > (u64)(end - p))
      vm.raiseError("truncated string in buffer");
    std::string s(p, (size_t)len);
    p += len;
    return valStr(vm.makeStr(s));
  }
  if (tag == T_TBL) {
    u64 cnt = 0;
    if (!readVarU64(p, end, cnt))
      vm.raiseError("truncated table in buffer");
    LuaTable* t = vm.makeTable();
    u64 tv = valTbl(t);
    VmGcFrame gf{vm.gcTop, &tv, 1};
    vm.gcTop = &gf;
    for (u64 i = 0; i < cnt; i++) {
      u64 k = decodeVal(vm, p, end, depth + 1);
      u64 v = decodeVal(vm, p, end, depth + 1);
      vm.rawSet(t, k, v);
    }
    vm.gcTop = gf.prev;
    return tv;
  }
  vm.raiseError("invalid tag in encoded buffer");
}
}  // namespace LuaSer

// ── LuaJIT FFI: C Type System, Declaration Parser, CData Ops & Dynamic Calls ─
static const char* hostOsName() {
#if defined(_WIN32)
  return "Windows";
#elif defined(__APPLE__)
  return "OSX";
#elif defined(__FreeBSD__)
  return "BSD";
#else
  return "Linux";
#endif
}

static const char* hostArchName() {
#if defined(__x86_64__) || defined(_M_X64)
  return "x64";
#elif defined(__i386__) || defined(_M_IX86)
  return "x86";
#elif defined(__aarch64__) || defined(_M_ARM64)
  return "arm64";
#elif defined(__arm__)
  return "arm";
#elif defined(__powerpc64__)
  return "ppc64";
#elif defined(__powerpc__)
  return "ppc";
#elif defined(__riscv) && (__riscv_xlen == 64)
  return "riscv64";
#elif defined(__riscv)
  return "riscv32";
#else
  return "unknown";
#endif
}

static bool hostIsLittleEndian() {
  u16 x = 1;
  u8 b = 0;
  std::memcpy(&b, &x, 1);
  return b == 1;
}

void VM::initFfiBuiltins() {
  ctypes.clear();
  auto addPrim = [&](CTypeKind k, const char* name, u32 sz, u32 al) -> u32 {
    u32 id = (u32)ctypes.size();
    CType ct;
    ct.kind = k;
    ct.name = name;
    ct.size = sz;
    ct.align = al;
    ct.isComplete = (k != CT_VOID);
    ctypes.push_back(std::move(ct));
    return id;
  };
  addPrim(CT_VOID, "void", 0, 1);
  addPrim(CT_BOOL, "bool", 1, 1);
  addPrim(CT_I8, "int8_t", 1, 1);
  addPrim(CT_U8, "uint8_t", 1, 1);
  addPrim(CT_I16, "int16_t", 2, 2);
  addPrim(CT_U16, "uint16_t", 2, 2);
  addPrim(CT_I32, "int32_t", 4, 4);
  addPrim(CT_U32, "uint32_t", 4, 4);
  addPrim(CT_I64, "int64_t", 8, 8);
  addPrim(CT_U64, "uint64_t", 8, 8);
  addPrim(CT_F32, "float", 4, 4);
  addPrim(CT_F64, "double", 8, 8);
  ffiMakePtrType(CTID_VOID, false);
  ffiMakePtrType(CTID_I8, false);
  ffiMakePtrType(CTID_I8, true);
  addPrim(CT_COMPLEX_F32, "complex float", 8, 4);
  addPrim(CT_COMPLEX_F64, "complex", 16, 8);

  ffiTypedefs["int8_t"] = CTID_I8;
  ffiTypedefs["uint8_t"] = CTID_U8;
  ffiTypedefs["int16_t"] = CTID_I16;
  ffiTypedefs["uint16_t"] = CTID_U16;
  ffiTypedefs["int32_t"] = CTID_I32;
  ffiTypedefs["uint32_t"] = CTID_U32;
  ffiTypedefs["int64_t"] = CTID_I64;
  ffiTypedefs["uint64_t"] = CTID_U64;
  ffiTypedefs["bool"] = CTID_BOOL;
  ffiTypedefs["_Bool"] = CTID_BOOL;
  ffiTypedefs["wchar_t"] = CTID_I32;
  u32 szU = sizeof(size_t) == 8 ? CTID_U64 : CTID_U32;
  u32 szI = sizeof(ptrdiff_t) == 8 ? CTID_I64 : CTID_I32;
  ffiTypedefs["size_t"] = szU;
  ffiTypedefs["ssize_t"] = szI;
  ffiTypedefs["ptrdiff_t"] = szI;
  ffiTypedefs["intptr_t"] = szI;
  ffiTypedefs["uintptr_t"] = szU;
}

u32 VM::ffiMakePtrType(u32 elemType, bool isConst, bool isPtrConst) {
  u64 key = ((u64)elemType << 2) | ((u64)(isConst ? 1 : 0)) | ((u64)(isPtrConst ? 2 : 0));
  if (auto it = ffiPtrCache.find(key); it != ffiPtrCache.end())
    return it->second;
  u32 id = (u32)ctypes.size();
  CType ct;
  ct.kind = CT_PTR;
  ct.elemType = elemType;
  ct.size = (u32)sizeof(void*);
  ct.align = (u32)alignof(void*);
  ct.isConst = isConst;
  ct.isPtrConst = isPtrConst;
  std::string baseName = elemType < ctypes.size() ? ctypes[elemType].name : "void";
  ct.name = (isConst ? "const " : "") + baseName + " *" + (isPtrConst ? "const" : "");
  ctypes.push_back(std::move(ct));
  ffiPtrCache[key] = id;
  return id;
}

std::string VM::ffiFormatType(u32 ctid) const {
  if (ctid >= ctypes.size())
    return "void";
  auto fmt = [&](auto&& self, u32 id, std::string inner, bool needParenForPtr) -> std::string {
    const CType& ct = ctypes[id];
    if (ct.kind == CT_PTR) {
      std::string p = "*";
      if (ct.isPtrConst)
        p += "const";
      if (!inner.empty()) {
        if (ct.isPtrConst && inner[0] != '(' && inner[0] != '[' && inner[0] != '*')
          p += " ";
        p += inner;
      }
      if (needParenForPtr)
        p = "(" + p + ")";
      const CType& et = ctypes[ct.elemType];
      if (et.kind == CT_ARRAY || et.kind == CT_FUNC) {
        if (!needParenForPtr)
          p = "(" + p + ")";
        return self(self, ct.elemType, p, false);
      }
      std::string base = self(self, ct.elemType, "", false);
      if (ct.isConst)
        base = "const " + base;
      return base + " " + p;
    }
    if (ct.kind == CT_ARRAY) {
      std::string suf = "[" + (ct.isVla ? std::string("?") : std::to_string(ct.nelem)) + "]";
      std::string nextInner = inner + suf;
      const CType& et = ctypes[ct.elemType];
      if (et.kind == CT_ARRAY || et.kind == CT_PTR || et.kind == CT_FUNC)
        return self(self, ct.elemType, nextInner, et.kind == CT_PTR);
      return self(self, ct.elemType, "", false) + (nextInner.empty() ? "" : " " + nextInner);
    }
    if (ct.kind == CT_FUNC) {
      std::string args = "(";
      for (size_t i = 0; i < ct.paramTypes.size(); i++) {
        if (i > 0)
          args += ", ";
        args += ffiFormatType(ct.paramTypes[i]);
      }
      if (ct.isVararg) {
        if (!ct.paramTypes.empty())
          args += ", ";
        args += "...";
      }
      args += ")";
      std::string nextInner = inner + args;
      const CType& rt = ctypes[ct.elemType];
      if (rt.kind == CT_ARRAY || rt.kind == CT_PTR || rt.kind == CT_FUNC)
        return self(self, ct.elemType, nextInner, false);
      return self(self, ct.elemType, "", false) + " " + nextInner;
    }
    std::string nm = ct.name;
    if (ct.kind == CT_I32)
      nm = "int";
    if (!inner.empty())
      return nm + " " + inner;
    return nm;
  };
  return fmt(fmt, ctid, "", false);
}

u32 VM::ffiMakeArrayType(u32 elemType, u32 nelem, bool isVla) {
  u32 id = (u32)ctypes.size();
  CType ct;
  ct.kind = CT_ARRAY;
  ct.elemType = elemType;
  ct.nelem = nelem;
  ct.isVla = isVla;
  ct.align = elemType < ctypes.size() ? ctypes[elemType].align : 1;
  ct.size = isVla ? 0 : (elemType < ctypes.size() ? ctypes[elemType].size * nelem : 0);
  ct.isComplete = !isVla && (nelem > 0);
  std::string baseName = elemType < ctypes.size() ? ctypes[elemType].name : "void";
  ct.name = baseName + "[" + (isVla ? "?" : std::to_string(nelem)) + "]";
  ctypes.push_back(std::move(ct));
  return id;
}

namespace LuaFfi {
static inline u32 alignUp(u32 off, u32 al) { return al <= 1 ? off : (off + al - 1) & ~(al - 1); }

struct CTok {
  enum Kind : u8 { EOF_,
                   ID,
                   NUM,
                   STR,
                   DOTS,
                   PUNCT } kind = EOF_;
  std::string text;
  i64 num = 0;
};

struct CParser {
  VM& vm;
  const char* src;
  size_t pos = 0, len = 0;
  const u64* params = nullptr;
  u64 nparams = 0, paramIdx = 0;
  CTok tok;

  CParser(VM& v, const std::string& s, const u64* p = nullptr, u64 np = 0)
      : vm(v), src(s.data()), len(s.size()), params(p), nparams(np) { next(); }

  static bool isId0(char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_' || (unsigned char)c >= 0x80; }
  static bool isDig(char c) { return c >= '0' && c <= '9'; }

  void skipWs() {
    while (pos < len) {
      char c = src[pos];
      if (c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\f' || c == '\v') {
        pos++;
      } else if (c == '/' && pos + 1 < len && src[pos + 1] == '/') {
        pos += 2;
        while (pos < len && src[pos] != '\n')
          pos++;
      } else if (c == '/' && pos + 1 < len && src[pos + 1] == '*') {
        pos += 2;
        while (pos + 1 < len && !(src[pos] == '*' && src[pos + 1] == '/'))
          pos++;
        pos = std::min(len, pos + 2);
      } else if (c == '#') {
        while (pos < len && src[pos] != '\n')
          pos++;
      } else {
        break;
      }
    }
  }

  void next() {
    skipWs();
    if (pos >= len) {
      tok = {CTok::EOF_, "", 0};
      return;
    }
    char c = src[pos];
    if (c == '.' && pos + 2 < len && src[pos + 1] == '.' && src[pos + 2] == '.') {
      pos += 3;
      tok = {CTok::DOTS, "...", 0};
      return;
    }
    if (isId0(c)) {
      size_t s = pos;
      while (pos < len && (isId0(src[pos]) || isDig(src[pos])))
        pos++;
      tok = {CTok::ID, std::string(src + s, pos - s), 0};
      return;
    }
    if (isDig(c)) {
      char* end = nullptr;
      unsigned long long u = std::strtoull(src + pos, &end, 0);
      pos = (size_t)(end - src);
      while (pos < len && (src[pos] == 'u' || src[pos] == 'U' || src[pos] == 'l' || src[pos] == 'L'))
        pos++;
      tok = {CTok::NUM, "", (i64)u};
      return;
    }
    if (c == '"') {
      pos++;
      std::string s;
      while (pos < len && src[pos] != '"') {
        if (src[pos] == '\\' && pos + 1 < len)
          pos++;
        s.push_back(src[pos++]);
      }
      if (pos < len && src[pos] == '"')
        pos++;
      tok = {CTok::STR, std::move(s), 0};
      return;
    }
    pos++;
    tok = {CTok::PUNCT, std::string(1, c), 0};
  }

  bool isP(char c) const { return tok.kind == CTok::PUNCT && tok.text.size() == 1 && tok.text[0] == c; }
  bool isId(const char* s) const { return tok.kind == CTok::ID && tok.text == s; }
  bool acceptP(char c) {
    if (!isP(c))
      return false;
    next();
    return true;
  }
  void expectP(char c) {
    if (!acceptP(c))
      vm.raiseError(std::string("ffi.cdef: expected '") + c + "'");
  }

  void skipAttribute() {
    while (isId("__attribute__") || isId("__attribute") || isId("__declspec") || isId("__asm__") || isId("__asm")) {
      next();
      if (acceptP('(')) {
        int depth = 1;
        while (tok.kind != CTok::EOF_ && depth > 0) {
          if (isP('('))
            depth++;
          else if (isP(')'))
            depth--;
          next();
        }
      }
    }
  }

  i64 parseConstExpr() {
    i64 v = parseConstTerm();
    while (isP('+') || isP('-') || isP('|')) {
      char op = tok.text[0];
      next();
      i64 r = parseConstTerm();
      v = op == '+' ? v + r : op == '-' ? v - r
                                        : (v | r);
    }
    return v;
  }
  i64 parseConstTerm() {
    if (acceptP('-'))
      return -parseConstTerm();
    if (acceptP('+'))
      return parseConstTerm();
    if (acceptP('~'))
      return ~parseConstTerm();
    if (acceptP('(')) {
      i64 v = parseConstExpr();
      expectP(')');
      return v;
    }
    if (tok.kind == CTok::NUM) {
      i64 v = tok.num;
      next();
      return v;
    }
    if (tok.kind == CTok::ID) {
      auto it = vm.ffiEnums.find(tok.text);
      if (it == vm.ffiEnums.end())
        vm.raiseError("ffi.cdef: unknown constant '" + tok.text + "'");
      i64 v = it->second;
      next();
      return v;
    }
    vm.raiseError("ffi.cdef: expected integer constant");
  }

  u32 parseRecord(bool isUnion) {
    std::string tag;
    if (tok.kind == CTok::ID) {
      tag = tok.text;
      next();
    }
    std::string tagKey = (isUnion ? "union " : "struct ") + tag;
    u32 id = ~0u;
    if (!tag.empty()) {
      if (auto it = vm.ffiTags.find(tagKey); it != vm.ffiTags.end())
        id = it->second;
    }
    if (id == ~0u) {
      id = (u32)vm.ctypes.size();
      CType ct;
      ct.kind = isUnion ? CT_UNION : CT_STRUCT;
      ct.name = tag.empty() ? (isUnion ? "union" : "struct") : tagKey;
      ct.isComplete = false;
      vm.ctypes.push_back(std::move(ct));
      if (!tag.empty())
        vm.ffiTags[tagKey] = id;
    }
    if (!acceptP('{'))
      return id;
    u32 off = 0, bitPos = 0, maxAl = 1, maxSz = 0;
    std::vector<CField> fields;
    while (tok.kind != CTok::EOF_ && !isP('}')) {
      if (acceptP(';'))
        continue;
      bool fConst = false;
      u32 base = parseBaseType(fConst);
      bool anyDecl = false;
      for (;;) {
        std::string fname;
        u32 ftid = base;
        if (!isP(';') && !isP(':')) {
          ftid = parseDeclarator(base, fConst, fname, true);
          anyDecl = true;
        }
        const CType& fct = vm.ctypes[ftid];
        u32 fal = std::max<u32>(1, fct.align);
        u32 fsz = fct.size;
        if (acceptP(':')) {
          i64 bw = parseConstExpr();
          if (fsz == 0 || fsz > 8)
            vm.raiseError("ffi.cdef: invalid bitfield base type");
          u32 unitBits = fsz * 8;
          if (bw < 0 || (u32)bw > unitBits)
            vm.raiseError("ffi.cdef: bitfield width out of range");
          if (bw == 0) {
            if (!isUnion) {
              off = alignUp((bitPos + 7) / 8, fal);
              bitPos = off * 8;
            }
          } else {
            maxAl = std::max(maxAl, fal);
            u32 unitOff = 0, bitOff = 0;
            if (isUnion) {
              maxSz = std::max(maxSz, fsz);
            } else {
              u32 uIdx = bitPos / unitBits;
              u32 uRem = bitPos % unitBits;
              if (uRem + (u32)bw > unitBits) {
                uIdx++;
                uRem = 0;
                bitPos = uIdx * unitBits;
              }
              unitOff = uIdx * fsz;
              bitOff = uRem;
              bitPos += (u32)bw;
              off = (bitPos + 7) / 8;
            }
            if (!fname.empty())
              fields.push_back({fname, ftid, unitOff, (u8)bitOff, (u8)bw});
          }
        } else {
          maxAl = std::max(maxAl, fal);
          u32 foff = isUnion ? 0 : alignUp(off, fal);
          if (fname.empty() && (fct.kind == CT_STRUCT || fct.kind == CT_UNION))
            for (const CField& sub : fct.fields)
              fields.push_back({sub.name, sub.ctypeId, foff + sub.offset, sub.bitOffset, sub.bitWidth});
          else if (!fname.empty())
            fields.push_back({fname, ftid, foff, 0, 0});
          if (isUnion)
            maxSz = std::max(maxSz, fsz);
          else {
            off = foff + fsz;
            bitPos = off * 8;
          }
        }
        if (!acceptP(','))
          break;
      }
      (void)anyDecl;
      expectP(';');
    }
    expectP('}');
    CType& rec = vm.ctypes[id];
    rec.fields = std::move(fields);
    rec.align = maxAl;
    rec.size = alignUp(isUnion ? maxSz : off, maxAl);
    rec.isComplete = true;
    return id;
  }

  u32 parseEnum() {
    std::string tag;
    if (tok.kind == CTok::ID) {
      tag = tok.text;
      next();
    }
    std::string tagKey = "enum " + tag;
    u32 id = ~0u;
    if (!tag.empty()) {
      if (auto it = vm.ffiTags.find(tagKey); it != vm.ffiTags.end())
        id = it->second;
    }
    if (id == ~0u) {
      id = (u32)vm.ctypes.size();
      CType ct;
      ct.kind = CT_ENUM;
      ct.name = tag.empty() ? "enum" : tagKey;
      ct.size = 4;
      ct.align = 4;
      vm.ctypes.push_back(std::move(ct));
      if (!tag.empty())
        vm.ffiTags[tagKey] = id;
    }
    if (acceptP('{')) {
      i64 val = 0;
      bool hasNeg = false;
      while (tok.kind != CTok::EOF_ && !isP('}')) {
        if (tok.kind != CTok::ID)
          vm.raiseError("ffi.cdef: expected enumerator name");
        std::string ename = tok.text;
        next();
        if (acceptP('='))
          val = parseConstExpr();
        if (val < 0)
          hasNeg = true;
        vm.ffiEnums[ename] = val++;
        if (!acceptP(','))
          break;
      }
      expectP('}');
      vm.ctypes[id].elemType = hasNeg ? CTID_I32 : CTID_U32;
    }
    return id;
  }

  u32 parseBaseType(bool& isConstOut) {
    isConstOut = false;
    bool hasSigned = false, hasUnsigned = false, hasShort = false, hasChar = false, hasInt = false;
    bool hasVoid = false, hasBool = false, hasFloat = false, hasDouble = false, hasComplex = false;
    int longCount = 0;
    u32 resolved = ~0u;

    for (;;) {
      skipAttribute();
      if (isP('$') && resolved == ~0u && !hasSigned && !hasUnsigned && !hasShort && !hasChar && !hasInt &&
          !hasVoid && !hasBool && !hasFloat && !hasDouble && !hasComplex && longCount == 0) {
        if (paramIdx >= nparams)
          vm.raiseError("ffi: missing type parameter for '$'");
        resolved = vm.ffiResolveType(params[paramIdx++], "typeof");
        next();
        continue;
      }
      if (tok.kind != CTok::ID)
        break;
      const std::string& w = tok.text;
      if (w == "const") {
        isConstOut = true;
        next();
      } else if (w == "volatile" || w == "restrict" || w == "__restrict" || w == "__restrict__" ||
                 w == "extern" || w == "static" || w == "inline" || w == "__inline" || w == "__extension__") {
        next();
      } else if (w == "signed") {
        hasSigned = true;
        next();
      } else if (w == "unsigned") {
        hasUnsigned = true;
        next();
      } else if (w == "short") {
        hasShort = true;
        next();
      } else if (w == "long") {
        longCount++;
        next();
      } else if (w == "char") {
        hasChar = true;
        next();
      } else if (w == "int") {
        hasInt = true;
        next();
      } else if (w == "void") {
        hasVoid = true;
        next();
      } else if (w == "bool" || w == "_Bool") {
        hasBool = true;
        next();
      } else if (w == "float") {
        hasFloat = true;
        next();
      } else if (w == "double") {
        hasDouble = true;
        next();
      } else if (w == "complex" || w == "_Complex" || w == "__complex" || w == "__complex__") {
        hasComplex = true;
        next();
      } else if (w == "struct" || w == "union") {
        bool isU = (w == "union");
        next();
        resolved = parseRecord(isU);
      } else if (w == "enum") {
        next();
        resolved = parseEnum();
      } else if (resolved == ~0u && !hasSigned && !hasUnsigned && !hasShort && !hasChar && !hasInt &&
                 !hasVoid && !hasBool && !hasFloat && !hasDouble && !hasComplex && longCount == 0) {
        auto it = vm.ffiTypedefs.find(w);
        if (it == vm.ffiTypedefs.end())
          break;
        resolved = it->second;
        next();
      } else {
        break;
      }
    }
    if (resolved != ~0u)
      return resolved;
    if (hasComplex)
      return hasFloat ? CTID_COMPLEX_F32 : CTID_COMPLEX_F64;
    if (hasVoid)
      return CTID_VOID;
    if (hasBool)
      return CTID_BOOL;
    if (hasFloat)
      return CTID_F32;
    if (hasDouble)
      return CTID_F64;
    if (hasChar)
      return hasUnsigned ? CTID_U8 : CTID_I8;
    if (hasShort)
      return hasUnsigned ? CTID_U16 : CTID_I16;
    if (longCount >= 2)
      return hasUnsigned ? CTID_U64 : CTID_I64;
    if (longCount == 1)
      return sizeof(long) == 8 ? (hasUnsigned ? CTID_U64 : CTID_I64) : (hasUnsigned ? CTID_U32 : CTID_I32);
    if (hasSigned || hasUnsigned || hasInt)
      return hasUnsigned ? CTID_U32 : CTID_I32;
    vm.raiseError("ffi.cdef: unknown type '" + tok.text + "'");
  }

  struct DeclOp {
    enum Kind : u8 { PTR,
                     ARR,
                     FUNC } kind = PTR;
    bool isConst = false;
    bool isPtrConst = false;
    u32 arrLen = 0;
    bool vla = false;
    std::vector<u32> paramTypes;
    bool isVararg = false;
  };

  bool isParamListStart() const {
    if (isP(')') || tok.kind == CTok::DOTS || isP('$'))
      return true;
    if (tok.kind != CTok::ID)
      return false;
    const std::string& w = tok.text;
    if (w == "void" || w == "char" || w == "short" || w == "int" || w == "long" || w == "float" ||
        w == "double" || w == "signed" || w == "unsigned" || w == "bool" || w == "_Bool" ||
        w == "complex" || w == "_Complex" || w == "const" || w == "volatile" || w == "struct" ||
        w == "union" || w == "enum")
      return true;
    return vm.ffiTypedefs.find(w) != vm.ffiTypedefs.end();
  }

  void parseDeclOps(std::vector<DeclOp>& outOps, bool& pointeeConst, std::string& outName, bool allowAbstract) {
    std::vector<DeclOp> localPtrs;
    while (acceptP('*')) {
      bool pConst = false;
      while (tok.kind == CTok::ID && (tok.text == "const" || tok.text == "volatile" || tok.text == "restrict" ||
                                      tok.text == "__restrict" || tok.text == "__restrict__")) {
        if (tok.text == "const")
          pConst = true;
        next();
      }
      DeclOp op;
      op.kind = DeclOp::PTR;
      op.isConst = pointeeConst;
      op.isPtrConst = pConst;
      pointeeConst = false;
      localPtrs.push_back(op);
    }

    std::vector<DeclOp> innerOps;
    if (isP('(')) {
      size_t savePos = pos;
      CTok saveTok = tok;
      next();
      if (!isParamListStart()) {
        bool innerConst = false;
        parseDeclOps(innerOps, innerConst, outName, allowAbstract);
        expectP(')');
      } else {
        pos = savePos;
        tok = saveTok;
      }
    } else if (tok.kind == CTok::ID) {
      outName = tok.text;
      next();
    } else if (!allowAbstract) {
      vm.raiseError("ffi.cdef: expected identifier");
    }

    std::vector<DeclOp> localSuffixes;
    while (isP('[') || isP('(')) {
      if (isP('[')) {
        std::vector<DeclOp> arrGroup;
        while (acceptP('[')) {
          DeclOp op;
          op.kind = DeclOp::ARR;
          if (acceptP('?') || isP(']')) {
            op.vla = true;
          } else if (acceptP('$')) {
            if (paramIdx >= nparams)
              vm.raiseError("ffi: missing array length parameter for '$'");
            double d = 0;
            if (!vm.toNumberVal(params[paramIdx++], d) || d < 0)
              vm.raiseError("ffi: invalid array size parameter");
            op.arrLen = (u32)d;
          } else {
            i64 n = parseConstExpr();
            if (n < 0)
              vm.raiseError("ffi.cdef: negative array size");
            op.arrLen = (u32)n;
          }
          expectP(']');
          arrGroup.push_back(op);
        }
        for (size_t i = arrGroup.size(); i-- > 0;)
          localSuffixes.push_back(arrGroup[i]);
      } else {
        next();  // consume '('
        DeclOp op;
        op.kind = DeclOp::FUNC;
        if (!isP(')')) {
          for (;;) {
            if (tok.kind == CTok::DOTS) {
              op.isVararg = true;
              next();
              break;
            }
            bool pc = false;
            u32 pb = parseBaseType(pc);
            std::string pn;
            u32 pt = parseDeclarator(pb, pc, pn, true);
            if (op.paramTypes.empty() && pt == CTID_VOID && pn.empty() && isP(')'))
              break;
            if (vm.ctypes[pt].kind == CT_ARRAY)
              pt = vm.ffiMakePtrType(vm.ctypes[pt].elemType, pc);
            else if (vm.ctypes[pt].kind == CT_FUNC)
              pt = vm.ffiMakePtrType(pt, false);
            op.paramTypes.push_back(pt);
            if (!acceptP(','))
              break;
          }
        }
        expectP(')');
        localSuffixes.push_back(std::move(op));
      }
    }

    for (const DeclOp& p : localPtrs)
      outOps.push_back(p);
    for (DeclOp& s : localSuffixes)
      outOps.push_back(std::move(s));
    for (DeclOp& in : innerOps)
      outOps.push_back(std::move(in));
  }

  u32 parseDeclarator(u32 baseType, bool baseConst, std::string& outName, bool allowAbstract) {
    std::vector<DeclOp> ops;
    bool pc = baseConst;
    parseDeclOps(ops, pc, outName, allowAbstract);
    u32 ty = baseType;
    for (const DeclOp& op : ops) {
      if (op.kind == DeclOp::PTR) {
        ty = vm.ffiMakePtrType(ty, op.isConst, op.isPtrConst);
      } else if (op.kind == DeclOp::ARR) {
        ty = vm.ffiMakeArrayType(ty, op.arrLen, op.vla);
      } else {
        CType ft;
        ft.kind = CT_FUNC;
        ft.elemType = ty;
        ft.size = (u32)sizeof(void*);
        ft.align = (u32)alignof(void*);
        ft.paramTypes = op.paramTypes;
        ft.isVararg = op.isVararg;
        ft.name = vm.ctypes[ty].name + "(*)()";
        u32 fid = (u32)vm.ctypes.size();
        vm.ctypes.push_back(std::move(ft));
        ty = fid;
      }
    }
    skipAttribute();
    return ty;
  }

  void parseCdef() {
    while (tok.kind != CTok::EOF_) {
      if (acceptP(';'))
        continue;
      bool isTypedef = isId("typedef");
      if (isTypedef)
        next();
      bool baseConst = false;
      u32 base = parseBaseType(baseConst);
      if (!isTypedef && acceptP(';'))
        continue;
      for (;;) {
        std::string name;
        u32 tid = parseDeclarator(base, baseConst, name, false);
        std::string asmSym;
        if (tok.kind == CTok::ID && (tok.text == "asm" || tok.text == "__asm" || tok.text == "__asm__")) {
          next();
          expectP('(');
          if (tok.kind != CTok::STR)
            vm.raiseError("ffi.cdef: expected string literal in asm(...)");
          asmSym = tok.text;
          next();
          expectP(')');
        }
        if (isTypedef) {
          vm.ffiTypedefs[name] = tid;
        } else if (vm.ctypes[tid].kind == CT_FUNC) {
          vm.ffiFuncs[name] = tid;
          if (!asmSym.empty())
            vm.ffiAsmRedir[name] = asmSym;
        } else if (!name.empty()) {
          vm.ffiVars[name] = tid;
          if (!asmSym.empty())
            vm.ffiAsmRedir[name] = asmSym;
        }
        if (!acceptP(','))
          break;
      }
      expectP(';');
    }
  }

  u32 parseTypeOnly() {
    bool bc = false;
    u32 base = parseBaseType(bc);
    std::string dummy;
    u32 tid = parseDeclarator(base, bc, dummy, true);
    if (tok.kind != CTok::EOF_)
      vm.raiseError("ffi: unexpected trailing tokens in type declaration");
    return tid;
  }
};

static bool extractI64OrU64(VM& vm, u64 v, u64& outBits, bool& outUnsigned) {
  if (isNum(v)) {
    double d = asNum(v);
    outUnsigned = false;
    outBits = d < 0 ? (u64)(i64)d : (u64)d;
    return true;
  }
  if (isCData(v)) {
    LuaCData* cd = asCData(v);
    if (cd->kind != CD_VALUE || cd->ctypeId >= vm.ctypes.size())
      return false;
    const CType& ct = vm.ctypes[cd->ctypeId];
    switch (ct.kind) {
    case CT_BOOL:
      outBits = *(u8*)cd->ptr != 0;
      outUnsigned = false;
      return true;
    case CT_I8:
      outBits = (u64)(i64) * (i8*)cd->ptr;
      outUnsigned = false;
      return true;
    case CT_U8:
      outBits = *(u8*)cd->ptr;
      outUnsigned = false;
      return true;
    case CT_I16:
      outBits = (u64)(i64) * (i16*)cd->ptr;
      outUnsigned = false;
      return true;
    case CT_U16:
      outBits = *(u16*)cd->ptr;
      outUnsigned = false;
      return true;
    case CT_I32:
    case CT_ENUM:
      outBits = (u64)(i64) * (i32*)cd->ptr;
      outUnsigned = false;
      return true;
    case CT_U32:
      outBits = *(u32*)cd->ptr;
      outUnsigned = false;
      return true;
    case CT_I64:
      std::memcpy(&outBits, cd->ptr, 8);
      outUnsigned = false;
      return true;
    case CT_U64:
      std::memcpy(&outBits, cd->ptr, 8);
      outUnsigned = true;
      return true;
    case CT_F32: {
      float f = 0;
      std::memcpy(&f, cd->ptr, 4);
      outBits = f < 0 ? (u64)(i64)f : (u64)f;
      outUnsigned = false;
      return true;
    }
    case CT_F64: {
      double d = 0;
      std::memcpy(&d, cd->ptr, 8);
      outBits = d < 0 ? (u64)(i64)d : (u64)d;
      outUnsigned = false;
      return true;
    }
    default:
      return false;
    }
  }
  return false;
}

static bool extractPtrVal(VM& vm, u64 v, void*& outPtr, u32& outElemType) {
  outElemType = CTID_VOID;
  if (isNil(v)) {
    outPtr = nullptr;
    return true;
  }
  if (isStr(v)) {
    outPtr = (void*)asStr(v)->s.c_str();
    outElemType = CTID_I8;
    return true;
  }
  if (isCData(v)) {
    LuaCData* cd = asCData(v);
    if (cd->kind != CD_VALUE || cd->ctypeId >= vm.ctypes.size())
      return false;
    const CType& ct = vm.ctypes[cd->ctypeId];
    if (ct.kind == CT_PTR) {
      std::memcpy(&outPtr, cd->ptr, sizeof(void*));
      outElemType = ct.elemType;
      return true;
    }
    if (ct.kind == CT_ARRAY) {
      outPtr = cd->ptr;
      outElemType = ct.elemType;
      return true;
    }
    if (ct.kind == CT_STRUCT || ct.kind == CT_UNION) {
      outPtr = cd->ptr;
      outElemType = cd->ctypeId;
      return true;
    }
  }
  return false;
}

// System V / AAPCS64 / RV64 eightbyte class for <= 16-byte struct-by-value ABI:
// 0 = none, 1 = SSE/FP, 2 = INTEGER
static u8 classifyEightbyte(const VM& vm, u32 ctid, u32 baseOff, u32 lo, u32 hi) {
  if (ctid >= vm.ctypes.size())
    return 0;
  const CType& ct = vm.ctypes[ctid];
  if (baseOff >= hi || baseOff + ct.size <= lo)
    return 0;
  if (ct.kind == CT_F32 || ct.kind == CT_F64)
    return 1;
  if (ct.kind == CT_ARRAY) {
    u32 esz = vm.ctypes[ct.elemType].size;
    u8 cls = 0;
    for (u32 i = 0; i < ct.nelem; i++)
      cls = std::max(cls, classifyEightbyte(vm, ct.elemType, baseOff + i * esz, lo, hi));
    return cls;
  }
  if (ct.kind == CT_STRUCT || ct.kind == CT_UNION) {
    u8 cls = 0;
    for (const CField& f : ct.fields) {
      if (f.bitWidth > 0) {
        u32 flo = baseOff + f.offset;
        u32 fhi = flo + vm.ctypes[f.ctypeId].size;
        if (flo < hi && fhi > lo)
          cls = std::max<u8>(cls, 2);
      } else {
        cls = std::max(cls, classifyEightbyte(vm, f.ctypeId, baseOff + f.offset, lo, hi));
      }
    }
    return cls ? cls : 2;
  }
  return 2;
}

struct SRetI16 {
  u64 a, b;
};
struct SRetD16 {
  double a, b;
};
struct SRetID16 {
  u64 a;
  double b;
};
struct SRetDI16 {
  double a;
  u64 b;
};

template <typename Ret>
static Ret invokeVariadic(void* fn, const u64* ia, const double* da, int nd) {
  using F = Ret (*)(u64, u64, u64, u64, u64, u64, ...);
  F f = (F)fn;
  switch (nd) {
  case 0: return f(ia[0], ia[1], ia[2], ia[3], ia[4], ia[5]);
  case 1: return f(ia[0], ia[1], ia[2], ia[3], ia[4], ia[5], da[0]);
  case 2: return f(ia[0], ia[1], ia[2], ia[3], ia[4], ia[5], da[0], da[1]);
  case 3: return f(ia[0], ia[1], ia[2], ia[3], ia[4], ia[5], da[0], da[1], da[2]);
  case 4: return f(ia[0], ia[1], ia[2], ia[3], ia[4], ia[5], da[0], da[1], da[2], da[3]);
  case 5: return f(ia[0], ia[1], ia[2], ia[3], ia[4], ia[5], da[0], da[1], da[2], da[3], da[4]);
  case 6: return f(ia[0], ia[1], ia[2], ia[3], ia[4], ia[5], da[0], da[1], da[2], da[3], da[4], da[5]);
  case 7: return f(ia[0], ia[1], ia[2], ia[3], ia[4], ia[5], da[0], da[1], da[2], da[3], da[4], da[5], da[6]);
  default: return f(ia[0], ia[1], ia[2], ia[3], ia[4], ia[5], da[0], da[1], da[2], da[3], da[4], da[5], da[6], da[7]);
  }
}

template <typename Ret>
static Ret invokeFixed(void* fn, const u64* ia, int ni, const double* da, int nd, const float* fa, int nf) {
  if (nf > 0 && nd == 0) {
    if (nf == 1)
      return ((Ret (*)(u64, u64, u64, u64, u64, u64, float))fn)(ia[0], ia[1], ia[2], ia[3], ia[4], ia[5], fa[0]);
    if (nf == 2)
      return ((Ret (*)(u64, u64, u64, u64, u64, u64, float, float))fn)(ia[0], ia[1], ia[2], ia[3], ia[4], ia[5], fa[0], fa[1]);
    if (nf == 3)
      return ((Ret (*)(u64, u64, u64, u64, u64, u64, float, float, float))fn)(ia[0], ia[1], ia[2], ia[3], ia[4], ia[5], fa[0], fa[1], fa[2]);
    return ((Ret (*)(u64, u64, u64, u64, u64, u64, float, float, float, float))fn)(ia[0], ia[1], ia[2], ia[3], ia[4], ia[5], fa[0], fa[1], fa[2], fa[3]);
  }
  if (ni <= 6) {
    using F = Ret (*)(u64, u64, u64, u64, u64, u64, double, double, double, double, double, double, double, double);
    return ((F)fn)(ia[0], ia[1], ia[2], ia[3], ia[4], ia[5],
                   da[0], da[1], da[2], da[3], da[4], da[5], da[6], da[7]);
  }
  if (ni <= 8) {
    using F8 = Ret (*)(u64, u64, u64, u64, u64, u64, u64, u64, double, double, double, double, double, double, double, double);
    return ((F8)fn)(ia[0], ia[1], ia[2], ia[3], ia[4], ia[5], ia[6], ia[7],
                    da[0], da[1], da[2], da[3], da[4], da[5], da[6], da[7]);
  }
  using F16 = Ret (*)(u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64,
                      double, double, double, double, double, double, double, double);
  return ((F16)fn)(ia[0], ia[1], ia[2], ia[3], ia[4], ia[5], ia[6], ia[7],
                   ia[8], ia[9], ia[10], ia[11], ia[12], ia[13], ia[14], ia[15],
                   da[0], da[1], da[2], da[3], da[4], da[5], da[6], da[7]);
}

static u64 callCFunc(VM& vm, void* fn, u32 funcTypeId, u64* args, u64 nargs) {
  const CType& ft = vm.ctypes[funcTypeId];
  size_t nFixed = ft.paramTypes.size();
  if (!ft.isVararg && nargs < nFixed)
    vm.raiseError("ffi: wrong number of arguments for C function call");
  if (ft.isVararg && nargs < nFixed)
    vm.raiseError("ffi: too few arguments for variadic C function call");

  u64 ia[16] = {};
  double da[8] = {};
  float fa[8] = {};
  int ni = 0, nd = 0, nf = 0;
  std::vector<u64> tempRoots;

  auto pushIntArg = [&](u64 v) {
    if (ni >= (ft.isVararg ? 6 : 16))
      vm.raiseError("ffi: too many integer/pointer arguments (max 16; 6 for variadic)");
    ia[ni++] = v;
  };
  auto packF32ToDbl = [](float f) -> double {
    u32 fb = 0;
    std::memcpy(&fb, &f, 4);
#if defined(__riscv)
    u64 bits = 0xffffffff00000000ull | (u64)fb;
#else
    u64 bits = (u64)fb;
#endif
    double d = 0.0;
    std::memcpy(&d, &bits, 8);
    return d;
  };
  auto pushDblArg = [&](double d) {
    if (nf > 0) {
      if (nd + nf >= 8)
        vm.raiseError("ffi: too many floating-point arguments (max 8)");
      for (int k = 0; k < nf; k++)
        da[nd++] = packF32ToDbl(fa[k]);
      nf = 0;
    }
    if (nd >= 8)
      vm.raiseError("ffi: too many floating-point arguments (max 8)");
    da[nd++] = d;
  };
  auto pushFltArg = [&](float f) {
    if (nd > 0) {
      if (nd >= 8)
        vm.raiseError("ffi: too many floating-point arguments (max 8)");
      da[nd++] = packF32ToDbl(f);
      return;
    }
    if (nf >= 4) {
      for (int k = 0; k < nf; k++)
        da[nd++] = packF32ToDbl(fa[k]);
      nf = 0;
      da[nd++] = packF32ToDbl(f);
      return;
    }
    fa[nf++] = f;
  };

  for (size_t i = 0; i < nargs; i++) {
    u64 av = args[i];
    if (i < nFixed) {
      u32 ptid = ft.paramTypes[i];
      const CType& pt = vm.ctypes[ptid];
      if (pt.kind == CT_F64) {
        double d = 0;
        if (isCData(av))
          vm.cdataToNumber(asCData(av), d);
        else if (!vm.toNumberVal(av, d))
          vm.raiseError("ffi: bad argument (number expected)");
        pushDblArg(d);
      } else if (pt.kind == CT_F32) {
        double d = 0;
        if (isCData(av))
          vm.cdataToNumber(asCData(av), d);
        else if (!vm.toNumberVal(av, d))
          vm.raiseError("ffi: bad argument (number expected)");
        pushFltArg((float)d);
      } else if (pt.kind == CT_PTR) {
        void* p = nullptr;
        u32 et = 0;
        if (pt.elemType < vm.ctypes.size() && vm.ctypes[pt.elemType].kind == CT_FUNC &&
            (isFunc(av) || isCFunc(av) || isCClosure(av))) {
          LuaCData* cbCd = vm.ffiCreateCallback(ptid, av);
          tempRoots.push_back(valCData(cbCd));
          p = cbCd->cb->codePtr;
        } else if (!extractPtrVal(vm, av, p, et)) {
          vm.raiseError("ffi: cannot convert argument to pointer");
        }
        pushIntArg((u64)(uintptr_t)p);
      } else if (pt.kind == CT_STRUCT || pt.kind == CT_UNION) {
        if (pt.size > 16)
          vm.raiseError("ffi: struct-by-value argument larger than 16 bytes");
        u8 sbuf[16] = {};
        if (isCData(av) && asCData(av)->kind == CD_VALUE)
          std::memcpy(sbuf, asCData(av)->ptr, std::min<u32>(pt.size, asCData(av)->byteSize));
        else if (isTbl(av))
          vm.ffiWriteAt(ptid, sbuf, av);
        else
          vm.raiseError("ffi: cannot convert argument to struct '" + pt.name + "'");
        u8 c0 = classifyEightbyte(vm, ptid, 0, 0, std::min<u32>(8, pt.size));
        if (c0 == 1) {
          if (pt.size == 4) {
            float f0 = 0;
            std::memcpy(&f0, sbuf, 4);
            pushFltArg(f0);
          } else {
            double d0 = 0;
            std::memcpy(&d0, sbuf, 8);
            pushDblArg(d0);
          }
        } else {
          u64 w0 = 0;
          std::memcpy(&w0, sbuf, std::min<u32>(8, pt.size));
          pushIntArg(w0);
        }
        if (pt.size > 8) {
          u8 c1 = classifyEightbyte(vm, ptid, 0, 8, pt.size);
          if (c1 == 1) {
            double d1 = 0;
            std::memcpy(&d1, sbuf + 8, pt.size - 8);
            pushDblArg(d1);
          } else {
            u64 w1 = 0;
            std::memcpy(&w1, sbuf + 8, pt.size - 8);
            pushIntArg(w1);
          }
        }
      } else {
        u64 bits = 0;
        bool uns = false;
        if (isBool(av))
          bits = isTruthy(av) ? 1 : 0;
        else if (!extractI64OrU64(vm, av, bits, uns))
          vm.raiseError("ffi: cannot convert argument to integer");
        pushIntArg(bits);
      }
    } else {
      // Variadic argument: C default promotions (float -> double, small ints -> int)
      if (isNum(av)) {
        pushDblArg(asNum(av));
      } else if (isNil(av)) {
        pushIntArg(0);
      } else if (isBool(av)) {
        pushIntArg(isTruthy(av) ? 1 : 0);
      } else if (isStr(av)) {
        pushIntArg((u64)(uintptr_t)asStr(av)->s.c_str());
      } else if (isCData(av)) {
        LuaCData* cd = asCData(av);
        const CType& ct = vm.ctypes[cd->ctypeId];
        if (ct.kind == CT_F32 || ct.kind == CT_F64) {
          double d = 0;
          vm.cdataToNumber(cd, d);
          pushDblArg(d);
        } else if (ct.kind == CT_PTR || ct.kind == CT_ARRAY) {
          void* p = nullptr;
          u32 et = 0;
          extractPtrVal(vm, av, p, et);
          pushIntArg((u64)(uintptr_t)p);
        } else {
          u64 bits = 0;
          bool uns = false;
          extractI64OrU64(vm, av, bits, uns);
          pushIntArg(bits);
        }
      } else {
        vm.raiseError("ffi: unsupported variadic argument type");
      }
    }
  }

  VmGcFrame cbGf{vm.gcTop, tempRoots.data(), (u64)tempRoots.size()};
  if (!tempRoots.empty())
    vm.gcTop = &cbGf;
  auto popTempRoots = [&]() {
    if (!tempRoots.empty())
      vm.gcTop = cbGf.prev;
  };

  u32 retTid = ft.elemType;
  const CType& rt = vm.ctypes[retTid];
  if (rt.kind == CT_VOID) {
    if (ft.isVararg)
      invokeVariadic<void>(fn, ia, da, nd);
    else
      invokeFixed<void>(fn, ia, ni, da, nd, fa, nf);
    popTempRoots();
    vm.nret = 0;
    return TAG_NIL;
  }
  if (rt.kind == CT_F64) {
    double r = ft.isVararg ? invokeVariadic<double>(fn, ia, da, nd) : invokeFixed<double>(fn, ia, ni, da, nd, fa, nf);
    popTempRoots();
    u64 rv = valNum(r);
    vm.setRet(rv);
    return rv;
  }
  if (rt.kind == CT_F32) {
    float r = ft.isVararg ? invokeVariadic<float>(fn, ia, da, nd) : invokeFixed<float>(fn, ia, ni, da, nd, fa, nf);
    popTempRoots();
    u64 rv = valNum((double)r);
    vm.setRet(rv);
    return rv;
  }
  if (rt.kind == CT_STRUCT || rt.kind == CT_UNION) {
    if (rt.size > 16) {
      popTempRoots();
      vm.raiseError("ffi: struct-by-value return larger than 16 bytes");
    }
    u8 rbuf[16] = {};
    u8 c0 = classifyEightbyte(vm, retTid, 0, 0, std::min<u32>(8, rt.size));
    u8 c1 = rt.size > 8 ? classifyEightbyte(vm, retTid, 0, 8, rt.size) : 0;
    if (rt.size <= 8) {
      if (c0 == 1) {
        if (rt.size == 4) {
          float r = ft.isVararg ? invokeVariadic<float>(fn, ia, da, nd) : invokeFixed<float>(fn, ia, ni, da, nd, fa, nf);
          std::memcpy(rbuf, &r, 4);
        } else {
          double r = ft.isVararg ? invokeVariadic<double>(fn, ia, da, nd) : invokeFixed<double>(fn, ia, ni, da, nd, fa, nf);
          std::memcpy(rbuf, &r, rt.size);
        }
      } else {
        u64 r = ft.isVararg ? invokeVariadic<u64>(fn, ia, da, nd) : invokeFixed<u64>(fn, ia, ni, da, nd, fa, nf);
        std::memcpy(rbuf, &r, rt.size);
      }
    } else if (c0 == 1 && c1 == 1) {
      SRetD16 r = ft.isVararg ? invokeVariadic<SRetD16>(fn, ia, da, nd) : invokeFixed<SRetD16>(fn, ia, ni, da, nd, fa, nf);
      std::memcpy(rbuf, &r, rt.size);
    } else if (c0 == 2 && c1 == 1) {
      SRetID16 r = ft.isVararg ? invokeVariadic<SRetID16>(fn, ia, da, nd) : invokeFixed<SRetID16>(fn, ia, ni, da, nd, fa, nf);
      std::memcpy(rbuf, &r, rt.size);
    } else if (c0 == 1 && c1 == 2) {
      SRetDI16 r = ft.isVararg ? invokeVariadic<SRetDI16>(fn, ia, da, nd) : invokeFixed<SRetDI16>(fn, ia, ni, da, nd, fa, nf);
      std::memcpy(rbuf, &r, rt.size);
    } else {
      SRetI16 r = ft.isVararg ? invokeVariadic<SRetI16>(fn, ia, da, nd) : invokeFixed<SRetI16>(fn, ia, ni, da, nd, fa, nf);
      std::memcpy(rbuf, &r, rt.size);
    }
    popTempRoots();
    LuaCData* resCd = vm.allocCData(retTid, CD_VALUE);
    resCd->byteSize = rt.size;
    resCd->ptr = std::calloc(1, std::max<u32>(1, rt.size));
    resCd->ownsMem = 1;
    std::memcpy(resCd->ptr, rbuf, rt.size);
    u64 rv = valCData(resCd);
    vm.setRet(rv);
    return rv;
  }
  u64 r = ft.isVararg ? invokeVariadic<u64>(fn, ia, da, nd) : invokeFixed<u64>(fn, ia, ni, da, nd, fa, nf);
  popTempRoots();
  u64 rv = TAG_NIL;
  switch (rt.kind) {
  case CT_BOOL: rv = valBool((r & 0xffu) != 0); break;
  case CT_I8: rv = valNum((double)(i8)r); break;
  case CT_U8: rv = valNum((double)(u8)r); break;
  case CT_I16: rv = valNum((double)(i16)r); break;
  case CT_U16: rv = valNum((double)(u16)r); break;
  case CT_I32:
  case CT_ENUM: rv = valNum((double)(i32)r); break;
  case CT_U32: rv = valNum((double)(u32)r); break;
  case CT_I64: rv = valCData(vm.makeCDataI64((i64)r)); break;
  case CT_U64: rv = valCData(vm.makeCDataU64(r)); break;
  case CT_PTR: rv = valCData(vm.makeCDataPtr(retTid, (void*)(uintptr_t)r)); break;
  default: rv = valNum((double)(i64)r); break;
  }
  vm.setRet(rv);
  return rv;
}

static u64 hostFfiCallbackInvokeW(LuaCData* cd, const u64* argsBuf) {
  if (!cd || !cd->cb || cd->cb->freed || !cd->cb->vm || cd->cb->luaFn == TAG_NIL)
    return 0;
  FfiCallback* cb = cd->cb;
  VM& vm = *cb->vm;
  const CType& ft = vm.ctypes[cb->funcTypeId];
  size_t nparams = ft.paramTypes.size();
  std::vector<u64> luaArgs(nparams, TAG_NIL);
  size_t slot = 0;
  for (size_t i = 0; i < nparams; i++) {
    u32 ptid = ft.paramTypes[i];
    const CType& pt = vm.ctypes[ptid];
    if (pt.kind == CT_STRUCT || pt.kind == CT_UNION) {
      LuaCData* scd = vm.allocCData(ptid, CD_VALUE);
      scd->byteSize = pt.size;
      scd->ptr = std::calloc(1, std::max<u32>(1, pt.size));
      scd->ownsMem = 1;
      size_t nslots = pt.size > 8 ? 2 : 1;
      std::memcpy(scd->ptr, &argsBuf[slot], pt.size);
      slot += nslots;
      luaArgs[i] = valCData(scd);
      continue;
    }
    u64 raw = argsBuf[slot++];
    switch (pt.kind) {
    case CT_BOOL: luaArgs[i] = valBool((raw & 0xffu) != 0); break;
    case CT_I8: luaArgs[i] = valNum((double)(i8)raw); break;
    case CT_U8: luaArgs[i] = valNum((double)(u8)raw); break;
    case CT_I16: luaArgs[i] = valNum((double)(i16)raw); break;
    case CT_U16: luaArgs[i] = valNum((double)(u16)raw); break;
    case CT_I32:
    case CT_ENUM: luaArgs[i] = valNum((double)(i32)raw); break;
    case CT_U32: luaArgs[i] = valNum((double)(u32)raw); break;
    case CT_I64: luaArgs[i] = valCData(vm.makeCDataI64((i64)raw)); break;
    case CT_U64: luaArgs[i] = valCData(vm.makeCDataU64(raw)); break;
    case CT_F32: {
      float fv = 0;
      std::memcpy(&fv, &raw, 4);
      luaArgs[i] = valNum((double)fv);
      break;
    }
    case CT_F64: {
      double dv = 0;
      std::memcpy(&dv, &raw, 8);
      luaArgs[i] = valNum(dv);
      break;
    }
    case CT_PTR: luaArgs[i] = valCData(vm.makeCDataPtr(ptid, (void*)(uintptr_t)raw)); break;
    default: luaArgs[i] = valNum((double)(i64)raw); break;
    }
  }
  VmGcFrame gf{vm.gcTop, luaArgs.data(), (u64)luaArgs.size()};
  if (!luaArgs.empty())
    vm.gcTop = &gf;
  u32 savedNret = vm.nret;
  std::vector<u64> savedRets(vm.retBuf.begin(), vm.retBuf.begin() + std::min<size_t>(savedNret, vm.retBuf.size()));
  u64 res = vm.call(cb->luaFn, luaArgs.data(), luaArgs.size(), 1);
  if (!luaArgs.empty())
    vm.gcTop = gf.prev;
  vm.ensureRet(savedRets.size());
  for (size_t i = 0; i < savedRets.size(); i++)
    vm.retBuf[i] = savedRets[i];
  vm.nret = savedNret;

  const CType& rt = vm.ctypes[ft.elemType];
  if (rt.kind == CT_VOID)
    return 0;
  if (rt.kind == CT_F64) {
    double d = 0;
    if (isCData(res))
      vm.cdataToNumber(asCData(res), d);
    else
      vm.toNumberVal(res, d);
    return vmF64Bits(d);
  }
  if (rt.kind == CT_F32) {
    double d = 0;
    if (isCData(res))
      vm.cdataToNumber(asCData(res), d);
    else
      vm.toNumberVal(res, d);
    float fv = (float)d;
    u32 bits = 0;
    std::memcpy(&bits, &fv, 4);
    return (u64)bits;
  }
  if (rt.kind == CT_PTR) {
    void* p = nullptr;
    u32 et = 0;
    if (!extractPtrVal(vm, res, p, et)) {
      u64 bits = 0;
      bool uns = false;
      if (extractI64OrU64(vm, res, bits, uns))
        p = (void*)(uintptr_t)bits;
    }
    return (u64)(uintptr_t)p;
  }
  if (rt.kind == CT_BOOL)
    return isTruthy(res) ? 1ull : 0ull;
  u64 bits = 0;
  bool uns = false;
  if (isBool(res))
    bits = isTruthy(res) ? 1ull : 0ull;
  else
    extractI64OrU64(vm, res, bits, uns);
  switch (rt.kind) {
  case CT_I8: return (u64)(i64)(i8)bits;
  case CT_U8: return (u64)(u8)bits;
  case CT_I16: return (u64)(i64)(i16)bits;
  case CT_U16: return (u64)(u16)bits;
  case CT_I32:
  case CT_ENUM: return (u64)(i64)(i32)bits;
  case CT_U32: return (u64)(u32)bits;
  default: return bits;
  }
}

static double hostFfiCallbackInvokeF64(LuaCData* cd, const u64* argsBuf) {
  return vmBitsToF64(hostFfiCallbackInvokeW(cd, argsBuf));
}

static float hostFfiCallbackInvokeF32(LuaCData* cd, const u64* argsBuf) {
  u32 bits = (u32)hostFfiCallbackInvokeW(cd, argsBuf);
  float fv = 0;
  std::memcpy(&fv, &bits, 4);
  return fv;
}
}  // namespace LuaFfi

u32 VM::ffiResolveType(u64 v, const char* fnName, const u64* params, u64 nparams) {
  if (isStr(v)) {
    LuaFfi::CParser cp(*this, asStr(v)->s, params, nparams);
    return cp.parseTypeOnly();
  }
  if (isCData(v)) {
    LuaCData* cd = asCData(v);
    if (cd->ctypeId < ctypes.size())
      return cd->ctypeId;
  }
  raiseError(std::string("bad argument to 'ffi.") + fnName + "' (C type expected)");
}

void VM::ffiCdef(const std::string& decl, const u64* params, u64 nparams) {
  LuaFfi::CParser cp(*this, decl, params, nparams);
  cp.parseCdef();
}

u64 VM::ffiReadAt(u32 ctid, void* addr, LuaCData* anchor) {
  const CType& ct = ctypes[ctid];
  switch (ct.kind) {
  case CT_BOOL: return valBool(*(u8*)addr != 0);
  case CT_I8: return valNum((double)*(i8*)addr);
  case CT_U8: return valNum((double)*(u8*)addr);
  case CT_I16: {
    i16 v = 0;
    std::memcpy(&v, addr, 2);
    return valNum((double)v);
  }
  case CT_U16: {
    u16 v = 0;
    std::memcpy(&v, addr, 2);
    return valNum((double)v);
  }
  case CT_I32:
  case CT_ENUM: {
    i32 v = 0;
    std::memcpy(&v, addr, 4);
    return valNum((double)v);
  }
  case CT_U32: {
    u32 v = 0;
    std::memcpy(&v, addr, 4);
    return valNum((double)v);
  }
  case CT_I64: {
    i64 v = 0;
    std::memcpy(&v, addr, 8);
    return valCData(makeCDataI64(v));
  }
  case CT_U64: {
    u64 v = 0;
    std::memcpy(&v, addr, 8);
    return valCData(makeCDataU64(v));
  }
  case CT_F32: {
    float v = 0;
    std::memcpy(&v, addr, 4);
    return valNum((double)v);
  }
  case CT_F64: {
    double v = 0;
    std::memcpy(&v, addr, 8);
    return valNum(v);
  }
  case CT_COMPLEX_F32: {
    float f[2] = {0, 0};
    std::memcpy(f, addr, 8);
    return valCData(makeCDataComplex(f[0], f[1], true));
  }
  case CT_COMPLEX_F64: {
    double d[2] = {0, 0};
    std::memcpy(d, addr, 16);
    return valCData(makeCDataComplex(d[0], d[1], false));
  }
  case CT_PTR: {
    void* p = nullptr;
    std::memcpy(&p, addr, sizeof(void*));
    return valCData(makeCDataPtr(ctid, p, anchor));
  }
  case CT_ARRAY:
  case CT_STRUCT:
  case CT_UNION: {
    LuaCData* view = allocCData(ctid, CD_VALUE);
    view->ptr = addr;
    view->nelem = ct.kind == CT_ARRAY ? ct.nelem : 0;
    view->byteSize = ct.size;
    view->ownsMem = 0;
    view->anchor = anchor;
    return valCData(view);
  }
  default:
    raiseError("ffi: cannot read value of type '" + ct.name + "'");
  }
}

u64 VM::ffiReadField(const CField& f, void* structBase, LuaCData* anchor) {
  if (f.bitWidth == 0)
    return ffiReadAt(f.ctypeId, (u8*)structBase + f.offset, anchor);
  const CType& ct = ctypes[f.ctypeId];
  u64 raw = 0;
  std::memcpy(&raw, (u8*)structBase + f.offset, std::min<u32>(8, ct.size));
  u64 shift = hostIsLittleEndian() ? (u64)f.bitOffset : (u64)(ct.size * 8 - f.bitOffset - f.bitWidth);
  u64 mask = (f.bitWidth == 64) ? ~0ull : ((1ull << f.bitWidth) - 1ull);
  u64 bits = (raw >> shift) & mask;
  bool isSigned = (ct.kind == CT_I8 || ct.kind == CT_I16 || ct.kind == CT_I32 || ct.kind == CT_I64 || ct.kind == CT_ENUM);
  if (isSigned && f.bitWidth < 64 && (bits & (1ull << (f.bitWidth - 1))))
    bits |= ~mask;
  if (ct.kind == CT_BOOL)
    return valBool(bits != 0);
  if (ct.kind == CT_I64)
    return valCData(makeCDataI64((i64)bits));
  if (ct.kind == CT_U64)
    return valCData(makeCDataU64(bits));
  return isSigned ? valNum((double)(i64)bits) : valNum((double)bits);
}

void VM::ffiWriteField(const CField& f, void* structBase, u64 val) {
  if (f.bitWidth == 0) {
    ffiWriteAt(f.ctypeId, (u8*)structBase + f.offset, val);
    return;
  }
  const CType& ct = ctypes[f.ctypeId];
  u64 bits = 0;
  bool uns = false;
  if (isBool(val))
    bits = isTruthy(val) ? 1 : 0;
  else if (!LuaFfi::extractI64OrU64(*this, val, bits, uns))
    raiseError("ffi: cannot convert value to bitfield '" + f.name + "'");
  u64 raw = 0;
  u32 nbytes = std::min<u32>(8, ct.size);
  std::memcpy(&raw, (u8*)structBase + f.offset, nbytes);
  u64 shift = hostIsLittleEndian() ? (u64)f.bitOffset : (u64)(ct.size * 8 - f.bitOffset - f.bitWidth);
  u64 mask = (f.bitWidth == 64) ? ~0ull : ((1ull << f.bitWidth) - 1ull);
  raw = (raw & ~(mask << shift)) | ((bits & mask) << shift);
  std::memcpy((u8*)structBase + f.offset, &raw, nbytes);
}

LuaCData* VM::ffiCreateCallback(u32 ptrTypeId, u64 luaFn) {
  if (!target)
    raiseError("ffi: callbacks require a JIT target");
  const CType& pt = ctypes[ptrTypeId];
  u32 funcTypeId = (pt.kind == CT_PTR) ? pt.elemType : ptrTypeId;
  if (funcTypeId >= ctypes.size() || ctypes[funcTypeId].kind != CT_FUNC)
    raiseError("ffi: callback requires a C function pointer type");
  u32 cdataTid = (pt.kind == CT_PTR) ? ptrTypeId : ffiMakePtrType(funcTypeId, false);
  const CType& ft = ctypes[funcTypeId];
  const CType& rt = ctypes[ft.elemType];

  std::vector<u8> irParams;
  for (u32 ptid : ft.paramTypes) {
    const CType& pct = ctypes[ptid];
    if (pct.kind == CT_F64) {
      irParams.push_back(IT_F64);
    } else if (pct.kind == CT_F32) {
      irParams.push_back(IT_F32);
    } else if (pct.kind == CT_STRUCT || pct.kind == CT_UNION) {
      if (pct.size > 16)
        raiseError("ffi: callback struct parameter > 16 bytes unsupported");
      u8 c0 = LuaFfi::classifyEightbyte(*this, ptid, 0, 0, std::min<u32>(8, pct.size));
      irParams.push_back(c0 == 1 ? (pct.size == 4 ? IT_F32 : IT_F64) : IT_W);
      if (pct.size > 8) {
        u8 c1 = LuaFfi::classifyEightbyte(*this, ptid, 0, 8, pct.size);
        irParams.push_back(c1 == 1 ? IT_F64 : IT_W);
      }
    } else {
      irParams.push_back(IT_W);
    }
  }
  u8 retIrTy = rt.kind == CT_VOID ? IT_VOID : rt.kind == CT_F64 ? IT_F64
                                          : rt.kind == CT_F32   ? IT_F32
                                                                : IT_W;

  LuaCData* cd = allocCData(cdataTid, CD_VALUE);
  cd->byteSize = sizeof(void*);
  FfiCallback* cb = new FfiCallback();
  cb->vm = this;
  cb->funcTypeId = funcTypeId;
  cb->luaFn = luaFn;
  cb->img = std::make_unique<JitImage>();
  cd->cb = cb;

  IRModule M;
  vmInitModule(M, *target);
  Vec<JitSym> syms;
  u32 bridgeIdx = 0;
  if (retIrTy == IT_F64)
    bridgeIdx = vmRegHost(M, syms, "ffi_cb_f64", (void*)&LuaFfi::hostFfiCallbackInvokeF64, IT_F64, {IT_W, IT_W});
  else if (retIrTy == IT_F32)
    bridgeIdx = vmRegHost(M, syms, "ffi_cb_f32", (void*)&LuaFfi::hostFfiCallbackInvokeF32, IT_F32, {IT_W, IT_W});
  else
    bridgeIdx = vmRegHost(M, syms, "ffi_cb_w", (void*)&LuaFfi::hostFfiCallbackInvokeW, IT_W, {IT_W, IT_W});

  IRFunc* f = vmAddIRFunc(M, "ffi_cb", retIrTy, {}, true);
  for (u8 ty : irParams)
    f->paramTy.push(ty);
  f->nparams = f->paramTy.n;
  Block* entry = f->newBlock(nullptr);
  VmIRBuilder B{f};
  u32 bufBytes = std::max<u32>(8, (u32)irParams.size() * 8);
  Inst* buf = B.slot(entry, bufBytes, 8);
  for (size_t i = 0; i < irParams.size(); i++) {
    Inst* a = B.arg(entry, (u32)i, irParams[i]);
    Inst* dst = i ? B.bin(entry, Op::Add, IT_W, buf, B.cW(entry, (i64)(i * 8))) : buf;
    B.st(entry, dst, a, TC_ANY, irParams[i] == IT_F32 ? 4 : 8);
  }
  Inst* cbPtr = B.cW(entry, (i64)(uintptr_t)cd);
  if (retIrTy == IT_VOID) {
    B.call(entry, bridgeIdx, IT_W, {cbPtr, buf});
    B.ret(entry);
  } else {
    Inst* rv = B.call(entry, bridgeIdx, retIrTy, {cbPtr, buf});
    B.ret(entry, rv);
  }

  CompileOptions opt;
  opt.optLevel = 2;
  opt.verifyIr = verifyIr;
  opt.dumpIr = dumpIr;
  Obj o;
  StrBuf err;
  if (!jitCompileIR(M, *target, opt, *cb->img, o, &err, &syms)) {
    cb->freed = true;
    cb->img.reset();
    raiseError(std::string("ffi: callback JIT failed: ") + err.c_str());
  }
  cb->codePtr = cb->img->lookup(o, "ffi_cb");
  if (!cb->codePtr)
    raiseError("ffi: callback symbol lookup failed");
  cd->inlineVal = (u64)(uintptr_t)cb->codePtr;
  cd->ptr = &cd->inlineVal;
  return cd;
}

void VM::ffiWriteAt(u32 ctid, void* addr, u64 val) {
  const CType& ct = ctypes[ctid];
  if (ct.kind == CT_STRUCT || ct.kind == CT_UNION) {
    if (isCData(val) && asCData(val)->kind == CD_VALUE && asCData(val)->ctypeId == ctid) {
      std::memcpy(addr, asCData(val)->ptr, ct.size);
      return;
    }
    if (isTbl(val)) {
      LuaTable* t = asTbl(val);
      for (size_t i = 0; i < ct.fields.size(); i++) {
        const CField& f = ct.fields[i];
        u64 fv = rawGetStr(t, makeStr(f.name));
        if (isNil(fv))
          fv = rawGet(t, valNum((double)(i + 1)));
        if (!isNil(fv))
          ffiWriteField(f, addr, fv);
      }
      return;
    }
    raiseError("ffi: cannot convert value to '" + ct.name + "'");
  }
  if (ct.kind == CT_ARRAY) {
    u32 esz = ctypes[ct.elemType].size;
    if (isStr(val) && (ct.elemType == CTID_I8 || ct.elemType == CTID_U8)) {
      const std::string& s = asStr(val)->s;
      size_t n = std::min<size_t>(s.size(), ct.size);
      std::memcpy(addr, s.data(), n);
      if (n < ct.size)
        ((u8*)addr)[n] = 0;
      return;
    }
    if (isTbl(val)) {
      LuaTable* t = asTbl(val);
      bool zeroBased = !isNil(rawGet(t, valNum(0.0)));
      for (u32 i = 0; i < ct.nelem; i++) {
        u64 ev = rawGet(t, valNum((double)(zeroBased ? i : i + 1)));
        if (isNil(ev))
          break;
        ffiWriteAt(ct.elemType, (u8*)addr + (size_t)i * esz, ev);
      }
      return;
    }
    if (isCData(val) && asCData(val)->kind == CD_VALUE) {
      LuaCData* src = asCData(val);
      std::memcpy(addr, src->ptr, std::min<u32>(ct.size, src->byteSize));
      return;
    }
    raiseError("ffi: cannot convert value to array '" + ct.name + "'");
  }
  if (ct.kind == CT_PTR) {
    if (ct.elemType < ctypes.size() && ctypes[ct.elemType].kind == CT_FUNC &&
        (isFunc(val) || isCFunc(val) || isCClosure(val))) {
      LuaCData* cbCd = ffiCreateCallback(ctid, val);
      ffiPinnedCbs.push_back(cbCd);
      void* p = cbCd->cb->codePtr;
      std::memcpy(addr, &p, sizeof(void*));
      return;
    }
    void* p = nullptr;
    u32 et = 0;
    if (!LuaFfi::extractPtrVal(*this, val, p, et)) {
      u64 bits = 0;
      bool uns = false;
      if (LuaFfi::extractI64OrU64(*this, val, bits, uns))
        p = (void*)(uintptr_t)bits;
      else
        raiseError("ffi: cannot convert value to pointer '" + ct.name + "'");
    }
    std::memcpy(addr, &p, sizeof(void*));
    return;
  }
  if (ct.kind == CT_BOOL) {
    u8 b = isTruthy(val) ? 1 : 0;
    if (isNum(val))
      b = asNum(val) != 0.0 ? 1 : 0;
    *(u8*)addr = b;
    return;
  }
  if (ct.kind == CT_F32) {
    double d = 0;
    if (isCData(val)) {
      if (!cdataToNumber(asCData(val), d))
        raiseError("ffi: cannot convert cdata to float");
    } else if (!toNumberVal(val, d))
      raiseError("ffi: cannot convert value to float");
    float f = (float)d;
    std::memcpy(addr, &f, 4);
    return;
  }
  if (ct.kind == CT_COMPLEX_F32 || ct.kind == CT_COMPLEX_F64) {
    double re = 0.0, im = 0.0;
    if (isCData(val) && asCData(val)->kind == CD_VALUE && asCData(val)->ctypeId < ctypes.size()) {
      LuaCData* src = asCData(val);
      const CType& sct = ctypes[src->ctypeId];
      if (sct.kind == CT_COMPLEX_F64) {
        double d[2];
        std::memcpy(d, src->ptr, 16);
        re = d[0];
        im = d[1];
      } else if (sct.kind == CT_COMPLEX_F32) {
        float f[2];
        std::memcpy(f, src->ptr, 8);
        re = f[0];
        im = f[1];
      } else if (!cdataToNumber(src, re)) {
        raiseError("ffi: cannot convert value to '" + ct.name + "'");
      }
    } else if (isTbl(val)) {
      LuaTable* t = asTbl(val);
      u64 v0 = rawGetStr(t, makeStr("re"));
      u64 v1 = rawGetStr(t, makeStr("im"));
      if (isNil(v0) && isNil(v1)) {
        v0 = rawGet(t, valNum(1.0));
        v1 = rawGet(t, valNum(2.0));
      }
      if (!isNil(v0))
        toNumberVal(v0, re);
      if (!isNil(v1))
        toNumberVal(v1, im);
    } else if (!toNumberVal(val, re)) {
      raiseError("ffi: cannot convert value to '" + ct.name + "'");
    }
    if (ct.kind == CT_COMPLEX_F32) {
      float f[2] = {(float)re, (float)im};
      std::memcpy(addr, f, 8);
    } else {
      double d[2] = {re, im};
      std::memcpy(addr, d, 16);
    }
    return;
  }
  if (ct.kind == CT_F64) {
    double d = 0;
    if (isCData(val)) {
      if (!cdataToNumber(asCData(val), d))
        raiseError("ffi: cannot convert cdata to double");
    } else if (!toNumberVal(val, d))
      raiseError("ffi: cannot convert value to double");
    std::memcpy(addr, &d, 8);
    return;
  }
  u64 bits = 0;
  bool uns = false;
  if (isBool(val))
    bits = isTruthy(val) ? 1 : 0;
  else if (!LuaFfi::extractI64OrU64(*this, val, bits, uns))
    raiseError("ffi: cannot convert value to '" + ct.name + "'");
  switch (ct.kind) {
  case CT_I8:
  case CT_U8: *(u8*)addr = (u8)bits; break;
  case CT_I16:
  case CT_U16: {
    u16 v = (u16)bits;
    std::memcpy(addr, &v, 2);
    break;
  }
  case CT_I32:
  case CT_U32:
  case CT_ENUM: {
    u32 v = (u32)bits;
    std::memcpy(addr, &v, 4);
    break;
  }
  case CT_I64:
  case CT_U64: std::memcpy(addr, &bits, 8); break;
  default: raiseError("ffi: cannot write value of type '" + ct.name + "'");
  }
}

u64 VM::ffiNew(u32 ctid, const u64* args, u64 nargs) {
  const CType& ct = ctypes[ctid];
  u32 nelem = ct.kind == CT_ARRAY ? ct.nelem : 0;
  u32 totalSize = ct.size;
  u64 initIdx = 0;
  bool hasFamVla = false;
  u32 famElemSz = 0;

  if (ct.kind == CT_ARRAY && ct.isVla) {
    if (nargs < 1)
      raiseError("ffi.new: VLA requires element count");
    double nd = 0;
    if (!toNumberVal(args[0], nd) || nd < 0)
      raiseError("ffi.new: invalid VLA element count");
    nelem = (u32)nd;
    totalSize = nelem * ctypes[ct.elemType].size;
    initIdx = 1;
  } else if (ct.kind == CT_STRUCT && !ct.fields.empty()) {
    const CType& lastFt = ctypes[ct.fields.back().ctypeId];
    if (lastFt.kind == CT_ARRAY && lastFt.isVla) {
      if (nargs < 1)
        raiseError("ffi.new: flexible array struct requires element count");
      double nd = 0;
      if (!toNumberVal(args[0], nd) || nd < 0)
        raiseError("ffi.new: invalid flexible array count");
      hasFamVla = true;
      famElemSz = ctypes[lastFt.elemType].size;
      totalSize = ct.size + (u32)nd * famElemSz;
      initIdx = 1;
    }
  } else if (ct.kind == CT_VOID || (!ct.isComplete && !hasFamVla)) {
    raiseError("ffi.new: cannot instantiate incomplete type '" + ct.name + "'");
  }

  LuaCData* cd = allocCData(ctid, CD_VALUE);
  cd->nelem = nelem;
  cd->byteSize = totalSize;
  bool useInline = (ct.kind != CT_ARRAY && ct.kind != CT_STRUCT && ct.kind != CT_UNION && totalSize <= 8);
  if (useInline) {
    cd->inlineVal = 0;
    cd->ptr = &cd->inlineVal;
    cd->ownsMem = 0;
  } else {
    cd->ptr = std::calloc(1, std::max<u32>(1, totalSize));
    if (!cd->ptr)
      raiseError("ffi.new: out of memory");
    cd->ownsMem = 1;
  }

  u64 nInit = nargs > initIdx ? nargs - initIdx : 0;
  const u64* initArgs = args + initIdx;
  if (nInit > 0) {
    if (ct.kind == CT_ARRAY) {
      u32 esz = ctypes[ct.elemType].size;
      if (nInit == 1 && isTbl(initArgs[0])) {
        LuaTable* t = asTbl(initArgs[0]);
        bool zeroBased = !isNil(rawGet(t, valNum(0.0)));
        u32 written = 0;
        for (u32 i = 0; i < nelem; i++) {
          u64 ev = rawGet(t, valNum((double)(zeroBased ? i : i + 1)));
          if (isNil(ev))
            break;
          ffiWriteAt(ct.elemType, (u8*)cd->ptr + (size_t)i * esz, ev);
          written++;
        }
        if (written == 1 && nelem > 1)
          for (u32 i = 1; i < nelem; i++)
            std::memcpy((u8*)cd->ptr + (size_t)i * esz, cd->ptr, esz);
      } else if (nInit == 1 && isStr(initArgs[0]) && (ct.elemType == CTID_I8 || ct.elemType == CTID_U8)) {
        const std::string& s = asStr(initArgs[0])->s;
        size_t n = std::min<size_t>(s.size(), totalSize);
        std::memcpy(cd->ptr, s.data(), n);
      } else if (nInit == 1 && nelem > 0) {
        ffiWriteAt(ct.elemType, cd->ptr, initArgs[0]);
        for (u32 i = 1; i < nelem; i++)
          std::memcpy((u8*)cd->ptr + (size_t)i * esz, cd->ptr, esz);
      } else {
        for (u64 i = 0; i < nInit && i < nelem; i++)
          ffiWriteAt(ct.elemType, (u8*)cd->ptr + (size_t)i * esz, initArgs[i]);
      }
    } else if (ct.kind == CT_STRUCT || ct.kind == CT_UNION) {
      if (nInit == 1 && (isTbl(initArgs[0]) || (isCData(initArgs[0]) && asCData(initArgs[0])->kind == CD_VALUE && asCData(initArgs[0])->ctypeId == ctid)))
        ffiWriteAt(ctid, cd->ptr, initArgs[0]);
      else
        for (u64 i = 0; i < nInit && i < ct.fields.size(); i++)
          ffiWriteField(ct.fields[i], cd->ptr, initArgs[i]);
    } else if (ct.kind == CT_COMPLEX_F32 || ct.kind == CT_COMPLEX_F64) {
      if (nInit >= 2) {
        double re = 0.0, im = 0.0;
        if (isCData(initArgs[0]))
          cdataToNumber(asCData(initArgs[0]), re);
        else if (!toNumberVal(initArgs[0], re))
          raiseError("ffi: cannot convert value to '" + ct.name + "'");
        if (isCData(initArgs[1]))
          cdataToNumber(asCData(initArgs[1]), im);
        else if (!toNumberVal(initArgs[1], im))
          raiseError("ffi: cannot convert value to '" + ct.name + "'");
        if (ct.kind == CT_COMPLEX_F32) {
          float f[2] = {(float)re, (float)im};
          std::memcpy(cd->ptr, f, 8);
        } else {
          double d[2] = {re, im};
          std::memcpy(cd->ptr, d, 16);
        }
      } else {
        ffiWriteAt(ctid, cd->ptr, initArgs[0]);
      }
    } else {
      ffiWriteAt(ctid, cd->ptr, initArgs[0]);
    }
  }
  return valCData(cd);
}

u64 VM::ffiCast(u32 ctid, u64 val) {
  const CType& ct = ctypes[ctid];
  if (ct.kind == CT_PTR && ct.elemType < ctypes.size() && ctypes[ct.elemType].kind == CT_FUNC &&
      (isFunc(val) || isCFunc(val) || isCClosure(val)))
    return valCData(ffiCreateCallback(ctid, val));
  if (ct.kind == CT_STRUCT || ct.kind == CT_UNION || ct.kind == CT_ARRAY || ct.kind == CT_VOID)
    raiseError("ffi.cast: cannot cast to '" + ct.name + "'");
  LuaCData* cd = allocCData(ctid, CD_VALUE);
  cd->byteSize = ct.size;
  if (ct.kind >= CT_BOOL && ct.kind <= CT_U64) {
    void* p = nullptr;
    u32 et = 0;
    if (LuaFfi::extractPtrVal(*this, val, p, et)) {
      u64 bits = (u64)(uintptr_t)p;
      switch (ct.kind) {
      case CT_BOOL: *(u8*)cd->ptr = bits ? 1 : 0; break;
      case CT_I8:
      case CT_U8: *(u8*)cd->ptr = (u8)bits; break;
      case CT_I16:
      case CT_U16: {
        u16 v = (u16)bits;
        std::memcpy(cd->ptr, &v, 2);
        break;
      }
      case CT_I32:
      case CT_U32:
      case CT_ENUM: {
        u32 v = (u32)bits;
        std::memcpy(cd->ptr, &v, 4);
        break;
      }
      case CT_I64:
      case CT_U64: std::memcpy(cd->ptr, &bits, 8); break;
      default: break;
      }
      return valCData(cd);
    }
  }
  if (ct.kind == CT_COMPLEX_F32 || ct.kind == CT_COMPLEX_F64) {
    cd->ptr = std::calloc(1, ct.size);
    cd->ownsMem = 1;
  }
  ffiWriteAt(ctid, cd->ptr, val);
  return valCData(cd);
}

void* VM::ffiToRawPtr(u64 v, const char* fnName, bool allowStr, size_t* outStrLen) {
  if (allowStr && isStr(v)) {
    const std::string& s = asStr(v)->s;
    if (outStrLen)
      *outStrLen = s.size();
    return (void*)s.c_str();
  }
  void* p = nullptr;
  u32 et = 0;
  if (LuaFfi::extractPtrVal(*this, v, p, et))
    return p;
  if (isCData(v) && asCData(v)->kind == CD_VALUE)
    return asCData(v)->ptr;
  raiseError(std::string("bad argument to 'ffi.") + fnName + "' (pointer/cdata expected)");
}

bool VM::cdataToNumber(LuaCData* cd, double& out) const {
  if (cd->kind != CD_VALUE || cd->ctypeId >= ctypes.size())
    return false;
  const CType& ct = ctypes[cd->ctypeId];
  switch (ct.kind) {
  case CT_BOOL: out = *(u8*)cd->ptr ? 1.0 : 0.0; return true;
  case CT_I8: out = (double)*(i8*)cd->ptr; return true;
  case CT_U8: out = (double)*(u8*)cd->ptr; return true;
  case CT_I16: {
    i16 v = 0;
    std::memcpy(&v, cd->ptr, 2);
    out = (double)v;
    return true;
  }
  case CT_U16: {
    u16 v = 0;
    std::memcpy(&v, cd->ptr, 2);
    out = (double)v;
    return true;
  }
  case CT_I32:
  case CT_ENUM: {
    i32 v = 0;
    std::memcpy(&v, cd->ptr, 4);
    out = (double)v;
    return true;
  }
  case CT_U32: {
    u32 v = 0;
    std::memcpy(&v, cd->ptr, 4);
    out = (double)v;
    return true;
  }
  case CT_I64: {
    i64 v = 0;
    std::memcpy(&v, cd->ptr, 8);
    out = (double)v;
    return true;
  }
  case CT_U64: {
    u64 v = 0;
    std::memcpy(&v, cd->ptr, 8);
    out = (double)v;
    return true;
  }
  case CT_F32: {
    float v = 0;
    std::memcpy(&v, cd->ptr, 4);
    out = (double)v;
    return true;
  }
  case CT_F64: {
    double v = 0;
    std::memcpy(&v, cd->ptr, 8);
    out = v;
    return true;
  }
  default: return false;
  }
}

static void recordCDataElemIC(ElemIC* ic, LuaCData* cd) {
  if (!ic)
    return;
  u8 ek = cd->elemKind ? cd->elemKind : (u8)EK_MIXED;
  if (ic->kind == EK_NONE)
    ic->kind = ek;
  else if (ic->kind != ek)
    ic->kind = EK_MIXED;
}

u64 VM::cdataGet(LuaCData* cd, u64 key, ElemIC* ic) {
  if (cd->kind == CD_CLIB) {
    if (!isStr(key))
      raiseError("ffi: C library index must be a string");
    const std::string& nm = asStr(key)->s;
    if (auto eit = ffiEnums.find(nm); eit != ffiEnums.end())
      return valNum((double)eit->second);
    auto rit = ffiAsmRedir.find(nm);
    const std::string& symNm = (rit != ffiAsmRedir.end()) ? rit->second : nm;
    auto fit = ffiFuncs.find(nm);
    if (fit != ffiFuncs.end()) {
      void* sym = nullptr;
#ifndef RIVR_NO_DLOPEN
      sym = ::dlsym(cd->ptr ? cd->ptr : RTLD_DEFAULT, symNm.c_str());
#endif
      if (!sym)
        raiseError("ffi: undefined C symbol '" + nm + "'");
      LuaCData* fnCd = allocCData(fit->second, CD_CFUNC);
      fnCd->ptr = sym;
      return valCData(fnCd);
    }
    auto vit = ffiVars.find(nm);
    if (vit != ffiVars.end()) {
      if (symNm == "errno")
        return ffiReadAt(vit->second, &errno, nullptr);
      void* sym = nullptr;
#ifndef RIVR_NO_DLOPEN
      sym = ::dlsym(cd->ptr ? cd->ptr : RTLD_DEFAULT, symNm.c_str());
#endif
      if (!sym)
        raiseError("ffi: undefined C symbol '" + nm + "'");
      return ffiReadAt(vit->second, sym, nullptr);
    }
    raiseError("ffi: missing declaration for symbol '" + nm + "'");
  }
  if (cd->kind != CD_VALUE || cd->ctypeId >= ctypes.size())
    raiseError("ffi: cannot index cdata");
  const CType& ct = ctypes[cd->ctypeId];

  auto extractIdx = [&](u64 k, i64& outIdx) -> bool {
    if (isNum(k)) {
      outIdx = (i64)asNum(k);
      return true;
    }
    if (isCData(k)) {
      u64 bits = 0;
      bool uns = false;
      if (LuaFfi::extractI64OrU64(*this, k, bits, uns)) {
        outIdx = (i64)bits;
        return true;
      }
    }
    return false;
  };

  // Complex field / index access: .re / .im / [0] / [1] (OOB integer index returns nil)
  if (ct.kind == CT_COMPLEX_F32 || ct.kind == CT_COMPLEX_F64) {
    bool isF32 = (ct.kind == CT_COMPLEX_F32);
    auto rdPart = [&](int p) -> u64 {
      if (isF32) {
        float f[2];
        std::memcpy(f, cd->ptr, 8);
        return valNum((double)f[p]);
      }
      double d[2];
      std::memcpy(d, cd->ptr, 16);
      return valNum(d[p]);
    };
    if (isStr(key)) {
      const std::string& fnm = asStr(key)->s;
      if (fnm == "re")
        return rdPart(0);
      if (fnm == "im")
        return rdPart(1);
    }
    i64 idx = 0;
    if (extractIdx(key, idx)) {
      if (idx == 0)
        return rdPart(0);
      if (idx == 1)
        return rdPart(1);
      return TAG_NIL;
    }
  }

  // 0-based C array or pointer indexing: arr[i] / ptr[i]
  i64 idx = 0;
  if ((ct.kind == CT_ARRAY || ct.kind == CT_PTR) && extractIdx(key, idx)) {
    u32 elemTid = ct.elemType;
    const CType& et = ctypes[elemTid];
    if (et.kind == CT_VOID)
      raiseError("ffi: cannot dereference void*");
    u8* base = nullptr;
    if (ct.kind == CT_ARRAY) {
      base = (u8*)cd->ptr;
      recordCDataElemIC(ic, cd);
    } else {
      std::memcpy(&base, cd->ptr, sizeof(void*));
    }
    if (!base)
      raiseError("ffi: null pointer dereference");
    return ffiReadAt(elemTid, base + idx * (ptrdiff_t)et.size, cd->anchor ? cd->anchor : cd);
  }

  // Callback methods :free() and :set(fn)
  if (cd->cb && isStr(key)) {
    const std::string& m = asStr(key)->s;
    if (m == "free")
      return valCFunc(CF_FFI_CB_FREE);
    if (m == "set")
      return valCFunc(CF_FFI_CB_SET);
  }

  // Struct / union field access (and auto-deref pointer to struct/union: ptr.field)
  if (isStr(key)) {
    u32 recTid = cd->ctypeId;
    u8* base = (u8*)cd->ptr;
    if (ct.kind == CT_PTR && ct.elemType < ctypes.size()) {
      const CType& pt = ctypes[ct.elemType];
      if (pt.kind == CT_STRUCT || pt.kind == CT_UNION) {
        recTid = ct.elemType;
        std::memcpy(&base, cd->ptr, sizeof(void*));
      }
    }
    const CType& rct = ctypes[recTid];
    if (rct.kind == CT_STRUCT || rct.kind == CT_UNION) {
      const std::string& fnm = asStr(key)->s;
      for (const CField& f : rct.fields) {
        if (f.name == fnm) {
          if (!base)
            raiseError("ffi: null pointer dereference");
          return ffiReadField(f, base, cd->anchor ? cd->anchor : cd);
        }
      }
    }
  }

  // Metatype __index fallback
  u64 obj = valCData(cd);
  u64 mm = getMetaEvent(obj, sIdx);
  if (mm != TAG_NIL) {
    if (isTbl(mm))
      return getTable(mm, key);
    u64 a[2] = {obj, key};
    return call(mm, a, 2, 1);
  }
  raiseError("ffi: '" + ct.name + "' has no member '" + toString(key) + "'");
}

void VM::cdataSet(LuaCData* cd, u64 key, u64 val, ElemIC* ic) {
  if (cd->kind == CD_CLIB) {
    if (!isStr(key))
      raiseError("ffi: C library index must be a string");
    const std::string& nm = asStr(key)->s;
    auto vit = ffiVars.find(nm);
    if (vit == ffiVars.end())
      raiseError("ffi: missing variable declaration for '" + nm + "'");
    auto rit = ffiAsmRedir.find(nm);
    const std::string& symNm = (rit != ffiAsmRedir.end()) ? rit->second : nm;
    if (symNm == "errno") {
      ffiWriteAt(vit->second, &errno, val);
      return;
    }
    void* sym = nullptr;
#ifndef RIVR_NO_DLOPEN
    sym = ::dlsym(cd->ptr ? cd->ptr : RTLD_DEFAULT, symNm.c_str());
#endif
    if (!sym)
      raiseError("ffi: undefined C symbol '" + nm + "'");
    ffiWriteAt(vit->second, sym, val);
    return;
  }
  if (cd->kind != CD_VALUE || cd->ctypeId >= ctypes.size())
    raiseError("ffi: cannot write to cdata");
  const CType& ct = ctypes[cd->ctypeId];

  auto extractIdx = [&](u64 k, i64& outIdx) -> bool {
    if (isNum(k)) {
      outIdx = (i64)asNum(k);
      return true;
    }
    if (isCData(k)) {
      u64 bits = 0;
      bool uns = false;
      if (LuaFfi::extractI64OrU64(*this, k, bits, uns)) {
        outIdx = (i64)bits;
        return true;
      }
    }
    return false;
  };

  i64 idx = 0;
  if ((ct.kind == CT_ARRAY || ct.kind == CT_PTR) && extractIdx(key, idx)) {
    u32 elemTid = ct.elemType;
    const CType& et = ctypes[elemTid];
    if (et.kind == CT_VOID)
      raiseError("ffi: cannot dereference void*");
    u8* base = nullptr;
    if (ct.kind == CT_ARRAY) {
      base = (u8*)cd->ptr;
      recordCDataElemIC(ic, cd);
    } else {
      std::memcpy(&base, cd->ptr, sizeof(void*));
    }
    if (!base)
      raiseError("ffi: null pointer dereference");
    ffiWriteAt(elemTid, base + idx * (ptrdiff_t)et.size, val);
    return;
  }

  if (isStr(key)) {
    u32 recTid = cd->ctypeId;
    u8* base = (u8*)cd->ptr;
    if (ct.kind == CT_PTR && ct.elemType < ctypes.size()) {
      const CType& pt = ctypes[ct.elemType];
      if (pt.kind == CT_STRUCT || pt.kind == CT_UNION) {
        recTid = ct.elemType;
        std::memcpy(&base, cd->ptr, sizeof(void*));
      }
    }
    const CType& rct = ctypes[recTid];
    if (rct.kind == CT_STRUCT || rct.kind == CT_UNION) {
      const std::string& fnm = asStr(key)->s;
      for (const CField& f : rct.fields) {
        if (f.name == fnm) {
          if (!base)
            raiseError("ffi: null pointer dereference");
          ffiWriteField(f, base, val);
          return;
        }
      }
    }
  }

  u64 obj = valCData(cd);
  u64 mm = getMetaEvent(obj, sNewIdx);
  if (mm != TAG_NIL) {
    if (isTbl(mm)) {
      setTable(mm, key, val);
      return;
    }
    u64 a[3] = {obj, key, val};
    call(mm, a, 3, 0);
    return;
  }
  raiseError("ffi: '" + ct.name + "' has no writable member '" + toString(key) + "'");
}

u64 VM::cdataCall(LuaCData* cd, u64* args, u64 nargs, u16 nwant) {
  (void)nwant;
  if (cd->kind == CD_CFUNC)
    return LuaFfi::callCFunc(*this, cd->ptr, cd->ctypeId, args, nargs);
  if (cd->kind == CD_CTYPE) {
    u64 r = ffiNew(cd->ctypeId, args, nargs);
    setRet(r);
    return r;
  }
  if (cd->kind == CD_VALUE && cd->ctypeId < ctypes.size()) {
    const CType& ct = ctypes[cd->ctypeId];
    if (ct.kind == CT_PTR && ct.elemType < ctypes.size() && ctypes[ct.elemType].kind == CT_FUNC) {
      void* fp = nullptr;
      std::memcpy(&fp, cd->ptr, sizeof(void*));
      if (!fp)
        raiseError("ffi: attempt to call null function pointer");
      return LuaFfi::callCFunc(*this, fp, ct.elemType, args, nargs);
    }
  }
  u64 obj = valCData(cd);
  u64 mm = getMetaEvent(obj, sCall);
  if (mm != TAG_NIL) {
    std::vector<u64> ca(nargs + 1);
    ca[0] = obj;
    for (u64 i = 0; i < nargs; i++)
      ca[i + 1] = args[i];
    return call(mm, ca.data(), ca.size(), nwant);
  }
  raiseError("attempt to call a cdata value");
}

u64 VM::cdataArith(u8 op, u64 a, u64 b) {
  // Check metatype metamethods first for structs/unions
  LuaString* ev = op == OP_ADD ? sAdd : op == OP_SUB ? sSub
                                    : op == OP_MUL   ? sMul
                                    : op == OP_DIV   ? sDiv
                                    : op == OP_IDIV  ? sIdiv
                                    : op == OP_MOD   ? sMod
                                                     : sPow;
  u64 mm = getMetaEvent(a, ev);
  if (mm == TAG_NIL)
    mm = getMetaEvent(b, ev);
  if (mm != TAG_NIL) {
    u64 args[2] = {a, b};
    return call(mm, args, 2, 1);
  }

  // Pointer arithmetic: ptr + n, n + ptr, ptr - n, ptr1 - ptr2
  auto ptrInfo = [&](u64 v, u8*& base, u32& elemTid, LuaCData*& anchor) -> bool {
    if (!isCData(v))
      return false;
    LuaCData* cd = asCData(v);
    if (cd->kind != CD_VALUE || cd->ctypeId >= ctypes.size())
      return false;
    const CType& ct = ctypes[cd->ctypeId];
    if (ct.kind == CT_PTR) {
      std::memcpy(&base, cd->ptr, sizeof(void*));
      elemTid = ct.elemType;
      anchor = cd->anchor;
      return true;
    }
    if (ct.kind == CT_ARRAY) {
      base = (u8*)cd->ptr;
      elemTid = ct.elemType;
      anchor = cd->anchor ? cd->anchor : cd;
      return true;
    }
    return false;
  };
  u8 *p1 = nullptr, *p2 = nullptr;
  u32 et1 = 0, et2 = 0;
  LuaCData *an1 = nullptr, *an2 = nullptr;
  bool isP1 = ptrInfo(a, p1, et1, an1), isP2 = ptrInfo(b, p2, et2, an2);
  if (op == OP_ADD && (isP1 ^ isP2)) {
    u64 idxBits = 0;
    bool uns = false;
    u64 idxVal = isP1 ? b : a;
    if (LuaFfi::extractI64OrU64(*this, idxVal, idxBits, uns)) {
      u32 et = isP1 ? et1 : et2;
      u32 esz = std::max<u32>(1, ctypes[et].size);
      u8* np = (isP1 ? p1 : p2) + (i64)idxBits * (ptrdiff_t)esz;
      return valCData(makeCDataPtr(ffiMakePtrType(et, false), np, isP1 ? an1 : an2));
    }
  }
  if (op == OP_SUB && isP1 && !isP2) {
    u64 idxBits = 0;
    bool uns = false;
    if (LuaFfi::extractI64OrU64(*this, b, idxBits, uns)) {
      u32 esz = std::max<u32>(1, ctypes[et1].size);
      u8* np = p1 - (i64)idxBits * (ptrdiff_t)esz;
      return valCData(makeCDataPtr(ffiMakePtrType(et1, false), np, an1));
    }
  }
  if (op == OP_SUB && isP1 && isP2) {
    u32 esz = std::max<u32>(1, ctypes[et1].size);
    return valNum((double)((ptrdiff_t)(p1 - p2) / (ptrdiff_t)esz));
  }

  // Complex arithmetic
  auto getComplex = [&](u64 v, double& re, double& im, bool& isCx) -> bool {
    if (isCData(v) && asCData(v)->kind == CD_VALUE && asCData(v)->ctypeId < ctypes.size()) {
      LuaCData* cd = asCData(v);
      const CType& ct = ctypes[cd->ctypeId];
      if (ct.kind == CT_COMPLEX_F64) {
        double d[2];
        std::memcpy(d, cd->ptr, 16);
        re = d[0];
        im = d[1];
        isCx = true;
        return true;
      }
      if (ct.kind == CT_COMPLEX_F32) {
        float f[2];
        std::memcpy(f, cd->ptr, 8);
        re = f[0];
        im = f[1];
        isCx = true;
        return true;
      }
      if (cdataToNumber(cd, re)) {
        im = 0.0;
        isCx = false;
        return true;
      }
      return false;
    }
    if (toNumberVal(v, re)) {
      im = 0.0;
      isCx = false;
      return true;
    }
    return false;
  };
  {
    double ra = 0, ia = 0, rb = 0, ib = 0;
    bool ca = false, cb = false;
    if (getComplex(a, ra, ia, ca) && getComplex(b, rb, ib, cb) && (ca || cb)) {
      if (op == OP_ADD)
        return valCData(makeCDataComplex(ra + rb, ia + ib));
      if (op == OP_SUB)
        return valCData(makeCDataComplex(ra - rb, ia - ib));
      if (op == OP_MUL)
        return valCData(makeCDataComplex(ra * rb - ia * ib, ra * ib + ia * rb));
      if (op == OP_DIV) {
        double denom = rb * rb + ib * ib;
        return valCData(makeCDataComplex((ra * rb + ia * ib) / denom, (ia * rb - ra * ib) / denom));
      }
    }
  }

  // 64-bit integer arithmetic (int64_t / uint64_t)
  u64 ua = 0, ub = 0;
  bool unA = false, unB = false;
  if (LuaFfi::extractI64OrU64(*this, a, ua, unA) && LuaFfi::extractI64OrU64(*this, b, ub, unB)) {
    bool isUns = unA || unB;
    u64 res = 0;
    if (op == OP_ADD)
      res = ua + ub;
    else if (op == OP_SUB)
      res = ua - ub;
    else if (op == OP_MUL)
      res = ua * ub;
    else if (op == OP_DIV || op == OP_IDIV) {
      if (ub == 0)
        raiseError("ffi: integer division by zero");
      res = isUns ? (ua / ub) : (u64)((i64)ua / (i64)ub);
    } else if (op == OP_MOD) {
      if (ub == 0)
        raiseError("ffi: integer modulo by zero");
      res = isUns ? (ua % ub) : (u64)((i64)ua % (i64)ub);
    } else if (op == OP_POW) {
      u64 base = ua, exp = ub, acc = 1;
      if (!isUns && (i64)exp < 0)
        acc = 0;
      else
        while (exp > 0) {
          if (exp & 1)
            acc *= base;
          base *= base;
          exp >>= 1;
        }
      res = acc;
    }
    return isUns ? valCData(makeCDataU64(res)) : valCData(makeCDataI64((i64)res));
  }
  raiseError("attempt to perform arithmetic on cdata");
}

u64 VM::cdataNeg(u64 a) {
  u64 mm = getMetaEvent(a, sUnm);
  if (mm != TAG_NIL) {
    u64 args[2] = {a, a};
    return call(mm, args, 2, 1);
  }
  if (isCData(a) && asCData(a)->kind == CD_VALUE && asCData(a)->ctypeId < ctypes.size()) {
    LuaCData* cd = asCData(a);
    const CType& ct = ctypes[cd->ctypeId];
    if (ct.kind == CT_COMPLEX_F64) {
      double d[2];
      std::memcpy(d, cd->ptr, 16);
      return valCData(makeCDataComplex(-d[0], -d[1], false));
    }
    if (ct.kind == CT_COMPLEX_F32) {
      float f[2];
      std::memcpy(f, cd->ptr, 8);
      return valCData(makeCDataComplex(-f[0], -f[1], true));
    }
  }
  u64 ua = 0;
  bool uns = false;
  if (LuaFfi::extractI64OrU64(*this, a, ua, uns)) {
    u64 r = 0ull - ua;
    return uns ? valCData(makeCDataU64(r)) : valCData(makeCDataI64((i64)r));
  }
  raiseError("attempt to negate cdata");
}

bool VM::cdataEq(u64 a, u64 b) {
  if (a == b)
    return true;
  // Metatype __eq
  if (isCData(a) && isCData(b)) {
    u64 mm1 = getMetaEvent(a, sEq), mm2 = getMetaEvent(b, sEq);
    if (mm1 != TAG_NIL && mm1 == mm2) {
      u64 args[2] = {a, b};
      return isTruthy(call(mm1, args, 2, 1));
    }
  }
  // NULL pointer == nil
  auto isNullPtr = [&](u64 v) -> bool {
    if (!isCData(v))
      return false;
    LuaCData* cd = asCData(v);
    if (cd->kind != CD_VALUE || cd->ctypeId >= ctypes.size())
      return false;
    if (ctypes[cd->ctypeId].kind != CT_PTR)
      return false;
    void* p = nullptr;
    std::memcpy(&p, cd->ptr, sizeof(void*));
    return p == nullptr;
  };
  if ((isNil(a) && isNullPtr(b)) || (isNil(b) && isNullPtr(a)))
    return true;
  if (isCData(a) && isCData(b)) {
    LuaCData *ca = asCData(a), *cb = asCData(b);
    if (ca->kind == CD_CTYPE && cb->kind == CD_CTYPE)
      return ca->ctypeId == cb->ctypeId;
    void *pa = nullptr, *pb = nullptr;
    u32 eta = 0, etb = 0;
    if (LuaFfi::extractPtrVal(*this, a, pa, eta) && LuaFfi::extractPtrVal(*this, b, pb, etb))
      return pa == pb;
  }
  u64 ua = 0, ub = 0;
  bool unA = false, unB = false;
  if (LuaFfi::extractI64OrU64(*this, a, ua, unA) && LuaFfi::extractI64OrU64(*this, b, ub, unB)) {
    if (isNum(a) || isNum(b)) {
      double d = isNum(a) ? asNum(a) : asNum(b);
      if (!std::isfinite(d) || std::trunc(d) != d)
        return false;
      bool otherUns = isNum(a) ? unB : unA;
      u64 otherBits = isNum(a) ? ub : ua;
      if (otherUns)
        return d >= 0.0 && d < 18446744073709551616.0 && (u64)d == otherBits;
      return d >= -9223372036854775808.0 && d < 9223372036854775808.0 && (i64)d == (i64)otherBits;
    }
    return ua == ub;
  }
  return false;
}

bool VM::cdataLt(u64 a, u64 b) {
  u64 mm1 = getMetaEvent(a, sLt), mm2 = getMetaEvent(b, sLt);
  if (mm1 != TAG_NIL && mm1 == mm2) {
    u64 args[2] = {a, b};
    return isTruthy(call(mm1, args, 2, 1));
  }
  void *pa = nullptr, *pb = nullptr;
  u32 eta = 0, etb = 0;
  if (isCData(a) && isCData(b) && LuaFfi::extractPtrVal(*this, a, pa, eta) && LuaFfi::extractPtrVal(*this, b, pb, etb))
    return (uintptr_t)pa < (uintptr_t)pb;
  u64 ua = 0, ub = 0;
  bool unA = false, unB = false;
  if (LuaFfi::extractI64OrU64(*this, a, ua, unA) && LuaFfi::extractI64OrU64(*this, b, ub, unB))
    return (unA || unB) ? (ua < ub) : ((i64)ua < (i64)ub);
  raiseError("attempt to compare " + typeNameOf(a) + " with " + typeNameOf(b));
}

bool VM::cdataLe(u64 a, u64 b) {
  u64 mm1 = getMetaEvent(a, sLe), mm2 = getMetaEvent(b, sLe);
  if (mm1 != TAG_NIL && mm1 == mm2) {
    u64 args[2] = {a, b};
    return isTruthy(call(mm1, args, 2, 1));
  }
  mm1 = getMetaEvent(a, sLt);
  mm2 = getMetaEvent(b, sLt);
  if (mm1 != TAG_NIL && mm1 == mm2) {
    u64 args[2] = {b, a};
    return !isTruthy(call(mm1, args, 2, 1));
  }
  void *pa = nullptr, *pb = nullptr;
  u32 eta = 0, etb = 0;
  if (isCData(a) && isCData(b) && LuaFfi::extractPtrVal(*this, a, pa, eta) && LuaFfi::extractPtrVal(*this, b, pb, etb))
    return (uintptr_t)pa <= (uintptr_t)pb;
  u64 ua = 0, ub = 0;
  bool unA = false, unB = false;
  if (LuaFfi::extractI64OrU64(*this, a, ua, unA) && LuaFfi::extractI64OrU64(*this, b, ub, unB))
    return (unA || unB) ? (ua <= ub) : ((i64)ua <= (i64)ub);
  raiseError("attempt to compare " + typeNameOf(a) + " with " + typeNameOf(b));
}

std::string VM::cdataToString(LuaCData* cd) {
  u64 obj = valCData(cd);
  u64 mm = getMetaEvent(obj, sToStr);
  if (mm != TAG_NIL) {
    u64 a[1] = {obj};
    u64 r = call(mm, a, 1, 1);
    if (isStr(r))
      return asStr(r)->s;
  }
  if (cd->kind == CD_CTYPE && cd->ctypeId < ctypes.size())
    return "ctype<" + ffiFormatType(cd->ctypeId) + ">";
  if (cd->kind == CD_CLIB) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "clib: %p", cd->ptr);
    return buf;
  }
  if (cd->kind == CD_VALUE && cd->ctypeId < ctypes.size()) {
    const CType& ct = ctypes[cd->ctypeId];
    if (ct.kind == CT_I64) {
      i64 v = 0;
      std::memcpy(&v, cd->ptr, 8);
      return std::to_string(v) + "LL";
    }
    if (ct.kind == CT_U64) {
      u64 v = 0;
      std::memcpy(&v, cd->ptr, 8);
      return std::to_string(v) + "ULL";
    }
    if (ct.kind == CT_COMPLEX_F64 || ct.kind == CT_COMPLEX_F32) {
      double re = 0, im = 0;
      if (ct.kind == CT_COMPLEX_F64) {
        double d[2];
        std::memcpy(d, cd->ptr, 16);
        re = d[0];
        im = d[1];
      } else {
        float f[2];
        std::memcpy(f, cd->ptr, 8);
        re = f[0];
        im = f[1];
      }
      auto fmtPart = [](double v, bool forcePlus) -> std::string {
        if (std::isnan(v))
          return forcePlus ? "+nan" : "nan";
        if (std::isinf(v))
          return std::signbit(v) ? "-inf" : (forcePlus ? "+inf" : "inf");
        char b[64];
        if (v == 0.0)
          return std::signbit(v) ? "-0" : (forcePlus ? "+0" : "0");
        std::snprintf(b, sizeof(b), "%.14g", v);
        std::string s = b;
        if (forcePlus && !s.empty() && s[0] != '-')
          s.insert(s.begin(), '+');
        return s;
      };
      std::string out = fmtPart(re, false) + fmtPart(im, true);
      out.push_back(std::isfinite(im) ? 'i' : 'I');
      return out;
    }
    char buf[128];
    void* disp = cd->ptr;
    if (ct.kind == CT_PTR)
      std::memcpy(&disp, cd->ptr, sizeof(void*));
    std::snprintf(buf, sizeof(buf), "cdata<%s>: %p", ct.name.c_str(), disp);
    return buf;
  }
  char buf[64];
  std::snprintf(buf, sizeof(buf), "cdata: %p", (void*)cd);
  return buf;
}

// ── Debug Hook Dispatcher ───────────────────────────────────────────────────
static bool callHookProtected(VM& vm, HookState& hs, u64 evStr, i64 line) {
  ErrFrame ef;
  vm.initErrFrame(ef);
  if (setjmp(ef.env) == 0) {
    u64 a[2] = {evStr, line >= 0 ? valNum((double)line) : TAG_NIL};
    vm.call(hs.fn, a, line >= 0 ? 2 : 1, 0);
    vm.errTop = ef.prev;
    return true;
  }
  return false;
}

void VM::fireHook(HookState& hs, const char* ev, i64 line) {
  if (hs.active || hs.fn == TAG_NIL)
    return;
  u32 savedNret = nret;
  std::vector<u64> savedRets(retBuf.begin(), retBuf.begin() + std::min<size_t>(savedNret, retBuf.size()));
  VmGcFrame gf{gcTop, savedRets.data(), (u64)savedRets.size()};
  if (!savedRets.empty())
    gcTop = &gf;
  hs.active = true;
  bool ok = callHookProtected(*this, hs, valStr(makeStr(ev)), line);
  hs.active = false;
  if (!savedRets.empty())
    gcTop = gf.prev;
  if (!ok)
    raiseError(errVal);
  ensureRet(savedRets.size());
  for (size_t i = 0; i < savedRets.size(); i++)
    retBuf[i] = savedRets[i];
  nret = savedNret;
}

// ── Binary Bytecode Serialization (string.dump / load) ──────────────────────
namespace LuaDump {
static constexpr char MAGIC[] = "\x1bRivrLua\x01";
static constexpr size_t MAGIC_LEN = 9;

static void putU8(std::string& out, u8 v) { out.push_back((char)v); }
static void putU16(std::string& out, u16 v) { out.append((const char*)&v, 2); }
static void putU32(std::string& out, u32 v) { out.append((const char*)&v, 4); }
static void putI32(std::string& out, i32 v) { out.append((const char*)&v, 4); }
static void putU64(std::string& out, u64 v) { out.append((const char*)&v, 8); }
static void putStr(std::string& out, const std::string& s) {
  putU32(out, (u32)s.size());
  out.append(s.data(), s.size());
}

static void dumpFn(VM& vm, LuaProto* fn, bool strip, std::string& out) {
  putStr(out, strip ? "" : fn->name);
  putStr(out, strip ? "" : fn->source);
  putU32(out, strip ? 0 : fn->lineDefined);
  putU32(out, strip ? 0 : fn->lastLineDefined);
  putU32(out, fn->nparams);
  putU32(out, fn->nregs);
  u8 flags = (fn->isVararg ? 1u : 0u) | (fn->hasLoops ? 2u : 0u) | (fn->hasFieldOpsInLoop ? 4u : 0u) |
             (fn->capturesOwnLocals ? 8u : 0u) | (fn->hasCustomEnv ? 16u : 0u) | (fn->hasTailCall ? 32u : 0u) |
             (fn->hasTBC ? 64u : 0u);
  putU8(out, flags);

  // Collect global names referenced by OP_GETGLOBAL/OP_SETGLOBAL for VM-independent remapping
  std::unordered_map<u16, u16> gRemap;
  std::vector<std::string> gNames;
  for (const BC& bc : fn->code) {
    if (bc.op == OP_GETGLOBAL || bc.op == OP_SETGLOBAL) {
      if (gRemap.find(bc.b) == gRemap.end()) {
        u16 nid = (u16)gNames.size();
        gRemap[bc.b] = nid;
        gNames.push_back(bc.b < vm.globalNames.size() ? vm.globalNames[bc.b]->s : "");
      }
    }
  }
  putU32(out, (u32)gNames.size());
  for (const std::string& gn : gNames)
    putStr(out, gn);

  putU32(out, (u32)fn->code.size());
  for (const BC& bc : fn->code) {
    putU8(out, bc.op);
    putU8(out, bc.a);
    u16 b = (bc.op == OP_GETGLOBAL || bc.op == OP_SETGLOBAL) ? gRemap[bc.b] : bc.b;
    putU16(out, b);
    putI32(out, bc.c);
  }

  putU32(out, (u32)fn->consts.size());
  for (u64 k : fn->consts) {
    if (isNil(k)) {
      putU8(out, 0);
    } else if (isBool(k)) {
      putU8(out, 1);
      putU8(out, (u8)(k & 1));
    } else if (isNum(k)) {
      putU8(out, 2);
      putU64(out, k);
    } else if (isStr(k)) {
      putU8(out, 3);
      putStr(out, asStr(k)->s);
    } else if (isCData(k) && asCData(k)->kind == CD_VALUE) {
      LuaCData* cd = asCData(k);
      if (cd->ctypeId == CTID_I64) {
        putU8(out, 4);
        putU64(out, cd->inlineVal);
      } else if (cd->ctypeId == CTID_U64) {
        putU8(out, 5);
        putU64(out, cd->inlineVal);
      } else {
        putU8(out, 0);
      }
    } else {
      putU8(out, 0);
    }
  }

  putU32(out, (u32)fn->propICs.size());
  for (const PropIC& ic : fn->propICs)
    putStr(out, ic.key ? ic.key->s : "");

  putU32(out, (u32)fn->callICs.size());
  for (const CallIC& ic : fn->callICs) {
    putU16(out, ic.nwant);
    putU8(out, ic.hasMultArg ? 1 : 0);
  }

  putU32(out, (u32)fn->upvalDescs.size());
  for (const UpvalDesc& d : fn->upvalDescs) {
    putU8(out, (d.inStack ? 1u : 0u) | (d.mutated ? 2u : 0u));
    putU32(out, d.idx);
  }

  putU32(out, (u32)fn->subProtos.size());
  for (LuaProto* sp : fn->subProtos)
    dumpFn(vm, sp, strip, out);

  if (strip) {
    putU8(out, 0);
  } else {
    putU8(out, 1);
    putU32(out, (u32)fn->lines.size());
    for (u32 ln : fn->lines)
      putU32(out, ln);
    putU32(out, (u32)fn->upvalNames.size());
    for (const std::string& un : fn->upvalNames)
      putStr(out, un);
    putU32(out, (u32)fn->localVars.size());
    for (const LocalVarInfo& lv : fn->localVars) {
      putStr(out, lv.name);
      putU32(out, lv.reg);
      putU32(out, lv.startPc);
      putU32(out, lv.endPc);
    }
  }
}

struct Reader {
  const char* p;
  const char* end;
  bool ok = true;
  bool need(size_t n) {
    if ((size_t)(end - p) < n) {
      ok = false;
      return false;
    }
    return true;
  }
  u8 getU8() { return need(1) ? (u8)*p++ : 0; }
  u16 getU16() {
    u16 v = 0;
    if (need(2)) {
      std::memcpy(&v, p, 2);
      p += 2;
    }
    return v;
  }
  u32 getU32() {
    u32 v = 0;
    if (need(4)) {
      std::memcpy(&v, p, 4);
      p += 4;
    }
    return v;
  }
  i32 getI32() {
    i32 v = 0;
    if (need(4)) {
      std::memcpy(&v, p, 4);
      p += 4;
    }
    return v;
  }
  u64 getU64() {
    u64 v = 0;
    if (need(8)) {
      std::memcpy(&v, p, 8);
      p += 8;
    }
    return v;
  }
  std::string getStr() {
    u32 n = getU32();
    if (!ok || !need(n))
      return {};
    std::string s(p, n);
    p += n;
    return s;
  }
};

static LuaProto* undumpFn(VM& vm, Reader& rd, int depth) {
  if (!rd.ok || depth > 64) {
    rd.ok = false;
    return nullptr;
  }
  std::string name = rd.getStr();
  std::string source = rd.getStr();
  LuaProto* fn = vm.makeProto(name);
  fn->source = source;
  fn->lineDefined = rd.getU32();
  fn->lastLineDefined = rd.getU32();
  fn->nparams = rd.getU32();
  fn->nregs = rd.getU32();
  u8 flags = rd.getU8();
  fn->isVararg = (flags & 1u) != 0;
  fn->hasLoops = (flags & 2u) != 0;
  fn->hasFieldOpsInLoop = (flags & 4u) != 0;
  fn->capturesOwnLocals = (flags & 8u) != 0;
  fn->hasCustomEnv = (flags & 16u) != 0;
  fn->hasTailCall = (flags & 32u) != 0;
  fn->hasTBC = (flags & 64u) != 0;

  u32 ng = rd.getU32();
  std::vector<u16> gMap(ng);
  for (u32 i = 0; i < ng && rd.ok; i++)
    gMap[i] = (u16)vm.internGlobal(rd.getStr());

  u32 nc = rd.getU32();
  fn->code.reserve(nc);
  for (u32 i = 0; i < nc && rd.ok; i++) {
    BC bc;
    bc.op = rd.getU8();
    bc.a = rd.getU8();
    bc.b = rd.getU16();
    bc.c = rd.getI32();
    if (bc.op == OP_GETGLOBAL || bc.op == OP_SETGLOBAL) {
      if (bc.b >= ng) {
        rd.ok = false;
        return nullptr;
      }
      bc.b = gMap[bc.b];
    }
    fn->code.push_back(bc);
  }

  u32 nk = rd.getU32();
  fn->consts.reserve(nk);
  for (u32 i = 0; i < nk && rd.ok; i++) {
    u8 tag = rd.getU8();
    if (tag == 0)
      fn->consts.push_back(TAG_NIL);
    else if (tag == 1)
      fn->consts.push_back(valBool(rd.getU8() != 0));
    else if (tag == 2)
      fn->consts.push_back(rd.getU64());
    else if (tag == 3)
      fn->consts.push_back(valStr(vm.makeStr(rd.getStr())));
    else if (tag == 4)
      fn->consts.push_back(valCData(vm.makeCDataI64((i64)rd.getU64())));
    else if (tag == 5)
      fn->consts.push_back(valCData(vm.makeCDataU64(rd.getU64())));
    else
      rd.ok = false;
  }

  u32 npic = rd.getU32();
  fn->propICs.resize(npic);
  for (u32 i = 0; i < npic && rd.ok; i++) {
    LuaString* ks = vm.makeStr(rd.getStr());
    fn->propICs[i].key = ks;
    fn->propICs[i].propId = vm.internProp(ks);
  }

  u32 ncic = rd.getU32();
  fn->callICs.resize(ncic);
  for (u32 i = 0; i < ncic && rd.ok; i++) {
    fn->callICs[i].nwant = rd.getU16();
    fn->callICs[i].hasMultArg = rd.getU8() != 0;
  }

  u32 nuv = rd.getU32();
  fn->upvalDescs.resize(nuv);
  for (u32 i = 0; i < nuv && rd.ok; i++) {
    u8 uf = rd.getU8();
    fn->upvalDescs[i] = {(uf & 1u) != 0, (uf & 2u) != 0, rd.getU32()};
  }

  u32 nsub = rd.getU32();
  fn->subProtos.reserve(nsub);
  for (u32 i = 0; i < nsub && rd.ok; i++)
    fn->subProtos.push_back(undumpFn(vm, rd, depth + 1));

  u8 hasDbg = rd.getU8();
  if (hasDbg && rd.ok) {
    u32 nln = rd.getU32();
    fn->lines.resize(nln);
    for (u32 i = 0; i < nln && rd.ok; i++)
      fn->lines[i] = rd.getU32();
    u32 nun = rd.getU32();
    fn->upvalNames.resize(nun);
    for (u32 i = 0; i < nun && rd.ok; i++)
      fn->upvalNames[i] = rd.getStr();
    u32 nlv = rd.getU32();
    fn->localVars.resize(nlv);
    for (u32 i = 0; i < nlv && rd.ok; i++) {
      fn->localVars[i].name = rd.getStr();
      fn->localVars[i].reg = rd.getU32();
      fn->localVars[i].startPc = rd.getU32();
      fn->localVars[i].endPc = rd.getU32();
    }
  }
  return rd.ok ? fn : nullptr;
}
}  // namespace LuaDump

std::string VM::dumpProto(LuaProto* fn, bool strip) {
  std::string out(LuaDump::MAGIC, LuaDump::MAGIC_LEN);
  LuaDump::dumpFn(*this, fn, strip, out);
  return out;
}

LuaProto* VM::undumpProto(const std::string& data, std::string& errOut) {
  if (data.size() < LuaDump::MAGIC_LEN || std::memcmp(data.data(), LuaDump::MAGIC, LuaDump::MAGIC_LEN) != 0) {
    errOut = "bad binary chunk header";
    return nullptr;
  }
  LuaDump::Reader rd{data.data() + LuaDump::MAGIC_LEN, data.data() + data.size(), true};
  LuaProto* fn = LuaDump::undumpFn(*this, rd, 0);
  if (!fn || !rd.ok) {
    errOut = "truncated or corrupt binary chunk";
    return nullptr;
  }
  return fn;
}

// ── Core Lua 5.1/5.4 C API Compatibility Layer ──────────────────────────────
static std::string expandLuaPath(const char* envPrimary, const char* envFallback, const std::string& defPath) {
  const char* val = std::getenv(envPrimary);
  if (!val)
    val = std::getenv(envFallback);
  if (!val)
    return defPath;
  std::string s(val);
  std::string out;
  for (size_t i = 0; i < s.size();) {
    if (s[i] == ';' && i + 1 < s.size() && s[i + 1] == ';') {
      if (i > 0)
        out.push_back(';');
      out += defPath;
      if (i + 2 < s.size())
        out.push_back(';');
      i += 2;
    } else {
      out.push_back(s[i++]);
    }
  }
  return out;
}

u64 VM::callCClosure(LuaCClosure* ccl, const u64* args, u64 nargs) {
  lua_State* L = getCState();
  size_t prevTop = L->stack.size();
  L->frames.push_back({prevTop, ccl});
  L->stack.insert(L->stack.end(), args, args + nargs);
  LuaThread* activeTh = threadStack.empty() ? nullptr : threadStack.back();
  if (activeTh)
    activeTh->nonYieldableDepth++;
  int nres = ccl->fn(L);
  if (activeTh)
    activeTh->nonYieldableDepth--;
  if (nres < 0)
    nres = 0;
  size_t curTop = L->stack.size();
  size_t avail = curTop >= prevTop ? (curTop - prevTop) : 0;
  size_t cnt = std::min<size_t>((size_t)nres, avail);
  ensureRet(cnt);
  for (size_t i = 0; i < cnt; i++)
    retBuf[i] = L->stack[curTop - cnt + i];
  nret = (u32)cnt;
  L->frames.pop_back();
  L->stack.resize(prevTop);
  return cnt > 0 ? retBuf[0] : TAG_NIL;
}

static bool capiResolvePos(lua_State* L, int idx, size_t& outPos) {
  size_t b = L->base();
  if (idx > 0) {
    size_t p = b + (size_t)(idx - 1);
    if (p < L->stack.size()) {
      outPos = p;
      return true;
    }
    return false;
  }
  if (idx < 0 && idx > LUA_REGISTRYINDEX) {
    size_t top = L->stack.size() - b;
    size_t back = (size_t)(-idx);
    if (back <= top) {
      outPos = L->stack.size() - back;
      return true;
    }
    return false;
  }
  return false;
}

static bool capiGetSlot(lua_State* L, int idx, u64& outVal) {
  size_t pos = 0;
  if (capiResolvePos(L, idx, pos)) {
    outVal = L->stack[pos];
    return true;
  }
  if (idx == LUA_REGISTRYINDEX) {
    outVal = valTbl(L->vm->registryTbl);
    return true;
  }
  if (idx == LUA_GLOBALSINDEX) {
    outVal = valTbl(L->vm->globalTbl);
    return true;
  }
  if (idx == LUA_ENVIRONINDEX) {
    LuaTable* env = (!L->frames.empty() && L->frames.back().cl && L->frames.back().cl->env) ? L->frames.back().cl->env
                                                                                            : L->vm->globalTbl;
    outVal = valTbl(env);
    return true;
  }
  if (idx < LUA_GLOBALSINDEX) {
    size_t u = (size_t)(LUA_GLOBALSINDEX - idx);
    if (!L->frames.empty() && L->frames.back().cl && u >= 1 && u <= L->frames.back().cl->upvals.size()) {
      outVal = L->frames.back().cl->upvals[u - 1];
      return true;
    }
  }
  return false;
}

static u64 capiGetVal(lua_State* L, int idx) {
  u64 v = TAG_NIL;
  capiGetSlot(L, idx, v);
  return v;
}

static std::string capiFormatVA(const char* fmt, va_list ap) {
  std::string out;
  for (const char* p = fmt; *p; p++) {
    if (*p != '%') {
      out.push_back(*p);
      continue;
    }
    p++;
    if (!*p)
      break;
    char buf[128];
    switch (*p) {
    case '%': out.push_back('%'); break;
    case 's': {
      const char* s = va_arg(ap, const char*);
      out += s ? s : "(null)";
      break;
    }
    case 'c': out.push_back((char)va_arg(ap, int)); break;
    case 'd': {
      int n = std::snprintf(buf, sizeof(buf), "%d", va_arg(ap, int));
      out.append(buf, (size_t)std::max(0, n));
      break;
    }
    case 'I': {
      int n = std::snprintf(buf, sizeof(buf), "%lld", (long long)va_arg(ap, lua_Integer));
      out.append(buf, (size_t)std::max(0, n));
      break;
    }
    case 'f': {
      int n = std::snprintf(buf, sizeof(buf), "%.14g", va_arg(ap, double));
      out.append(buf, (size_t)std::max(0, n));
      break;
    }
    case 'p': {
      int n = std::snprintf(buf, sizeof(buf), "%p", va_arg(ap, void*));
      out.append(buf, (size_t)std::max(0, n));
      break;
    }
    default:
      out.push_back('%');
      out.push_back(*p);
      break;
    }
  }
  return out;
}

#define RIVR_LUA_API extern "C" __attribute__((visibility("default")))

RIVR_LUA_API int lua_gettop(lua_State* L) { return (int)(L->stack.size() - L->base()); }

RIVR_LUA_API void lua_settop(lua_State* L, int idx) {
  size_t b = L->base();
  if (idx >= 0) {
    size_t target = b + (size_t)idx;
    if (target > L->stack.size())
      L->stack.resize(target, TAG_NIL);
    else
      L->stack.resize(target);
  } else {
    size_t pop = (size_t)(-(idx + 1));
    size_t cur = L->stack.size() - b;
    L->stack.resize(b + (pop >= cur ? 0 : cur - pop));
  }
}

RIVR_LUA_API int lua_checkstack(lua_State* L, int extra) {
  if (extra > 0)
    L->stack.reserve(L->stack.size() + (size_t)extra);
  return 1;
}

RIVR_LUA_API void lua_pushvalue(lua_State* L, int idx) { L->stack.push_back(capiGetVal(L, idx)); }

RIVR_LUA_API void lua_remove(lua_State* L, int idx) {
  size_t pos = 0;
  if (capiResolvePos(L, idx, pos))
    L->stack.erase(L->stack.begin() + (ptrdiff_t)pos);
}

RIVR_LUA_API void lua_insert(lua_State* L, int idx) {
  size_t pos = 0;
  if (capiResolvePos(L, idx, pos) && !L->stack.empty()) {
    u64 v = L->stack.back();
    L->stack.pop_back();
    L->stack.insert(L->stack.begin() + (ptrdiff_t)pos, v);
  }
}

RIVR_LUA_API void lua_replace(lua_State* L, int idx) {
  if (L->stack.empty())
    return;
  u64 v = L->stack.back();
  L->stack.pop_back();
  size_t pos = 0;
  if (capiResolvePos(L, idx, pos)) {
    L->stack[pos] = v;
  } else if (idx == LUA_ENVIRONINDEX && isTbl(v) && !L->frames.empty() && L->frames.back().cl) {
    L->frames.back().cl->env = asTbl(v);
  } else if (idx < LUA_GLOBALSINDEX && !L->frames.empty() && L->frames.back().cl) {
    size_t u = (size_t)(LUA_GLOBALSINDEX - idx);
    if (u >= 1 && u <= L->frames.back().cl->upvals.size())
      L->frames.back().cl->upvals[u - 1] = v;
  }
}

RIVR_LUA_API int lua_type(lua_State* L, int idx) {
  u64 v = TAG_NIL;
  if (!capiGetSlot(L, idx, v))
    return LUA_TNONE;
  if (isNil(v))
    return LUA_TNIL;
  if (isBool(v))
    return LUA_TBOOLEAN;
  if (isLightUD(v))
    return LUA_TLIGHTUSERDATA;
  if (isNum(v))
    return LUA_TNUMBER;
  if (isStr(v))
    return LUA_TSTRING;
  if (isTbl(v))
    return LUA_TTABLE;
  if (isFunc(v) || isCFunc(v) || isCClosure(v))
    return LUA_TFUNCTION;
  if (isThread(v))
    return LUA_TTHREAD;
  return LUA_TUSERDATA;
}

RIVR_LUA_API const char* lua_typename(lua_State* L, int tp) {
  (void)L;
  switch (tp) {
  case LUA_TNONE: return "no value";
  case LUA_TNIL: return "nil";
  case LUA_TBOOLEAN: return "boolean";
  case LUA_TLIGHTUSERDATA: return "userdata";
  case LUA_TNUMBER: return "number";
  case LUA_TSTRING: return "string";
  case LUA_TTABLE: return "table";
  case LUA_TFUNCTION: return "function";
  case LUA_TUSERDATA: return "userdata";
  case LUA_TTHREAD: return "thread";
  default: return "no value";
  }
}

RIVR_LUA_API int lua_isnumber(lua_State* L, int idx) {
  u64 v = TAG_NIL;
  if (!capiGetSlot(L, idx, v))
    return 0;
  double d = 0;
  return L->vm->toNumberVal(v, d) ? 1 : 0;
}

RIVR_LUA_API int lua_isstring(lua_State* L, int idx) {
  int t = lua_type(L, idx);
  return (t == LUA_TSTRING || t == LUA_TNUMBER) ? 1 : 0;
}

RIVR_LUA_API int lua_istable(lua_State* L, int idx) { return lua_type(L, idx) == LUA_TTABLE; }
RIVR_LUA_API int lua_isfunction(lua_State* L, int idx) { return lua_type(L, idx) == LUA_TFUNCTION; }
RIVR_LUA_API int lua_iscfunction(lua_State* L, int idx) {
  u64 v = TAG_NIL;
  return capiGetSlot(L, idx, v) && (isCFunc(v) || isCClosure(v));
}
RIVR_LUA_API int lua_isnil(lua_State* L, int idx) { return lua_type(L, idx) == LUA_TNIL; }
RIVR_LUA_API int lua_isboolean(lua_State* L, int idx) { return lua_type(L, idx) == LUA_TBOOLEAN; }
RIVR_LUA_API int lua_islightuserdata(lua_State* L, int idx) { return lua_type(L, idx) == LUA_TLIGHTUSERDATA; }
RIVR_LUA_API int lua_isuserdata(lua_State* L, int idx) {
  int t = lua_type(L, idx);
  return (t == LUA_TUSERDATA || t == LUA_TLIGHTUSERDATA) ? 1 : 0;
}

RIVR_LUA_API int lua_rawequal(lua_State* L, int idx1, int idx2) {
  u64 a = TAG_NIL, b = TAG_NIL;
  if (!capiGetSlot(L, idx1, a) || !capiGetSlot(L, idx2, b))
    return 0;
  return rawLuaEq(a, b) ? 1 : 0;
}

RIVR_LUA_API int lua_equal(lua_State* L, int idx1, int idx2) {
  u64 a = TAG_NIL, b = TAG_NIL;
  if (!capiGetSlot(L, idx1, a) || !capiGetSlot(L, idx2, b))
    return 0;
  return L->vm->doEq(a, b) ? 1 : 0;
}

RIVR_LUA_API int lua_lessthan(lua_State* L, int idx1, int idx2) {
  u64 a = TAG_NIL, b = TAG_NIL;
  if (!capiGetSlot(L, idx1, a) || !capiGetSlot(L, idx2, b))
    return 0;
  return L->vm->doLt(a, b) ? 1 : 0;
}

RIVR_LUA_API lua_Number lua_tonumber(lua_State* L, int idx) {
  double d = 0.0;
  u64 v = TAG_NIL;
  if (capiGetSlot(L, idx, v))
    L->vm->toNumberVal(v, d);
  return d;
}

RIVR_LUA_API lua_Integer lua_tointeger(lua_State* L, int idx) { return (lua_Integer)lua_tonumber(L, idx); }

RIVR_LUA_API int lua_toboolean(lua_State* L, int idx) {
  u64 v = TAG_NIL;
  return capiGetSlot(L, idx, v) && isTruthy(v) ? 1 : 0;
}

RIVR_LUA_API const char* lua_tolstring(lua_State* L, int idx, size_t* len) {
  u64 v = TAG_NIL;
  if (!capiGetSlot(L, idx, v)) {
    if (len)
      *len = 0;
    return nullptr;
  }
  if (isStr(v)) {
    LuaString* ls = asStr(v);
    if (len)
      *len = ls->s.size();
    return ls->s.c_str();
  }
  if (isNum(v)) {
    LuaString* ls = L->vm->makeStr(L->vm->toString(v));
    size_t pos = 0;
    if (capiResolvePos(L, idx, pos))
      L->stack[pos] = valStr(ls);
    if (len)
      *len = ls->s.size();
    return ls->s.c_str();
  }
  if (len)
    *len = 0;
  return nullptr;
}

RIVR_LUA_API size_t lua_objlen(lua_State* L, int idx) {
  u64 v = TAG_NIL;
  if (!capiGetSlot(L, idx, v))
    return 0;
  if (isStr(v))
    return asStr(v)->s.size();
  if (isTbl(v))
    return (size_t)L->vm->rawTblLen(asTbl(v));
  if (isUserdata(v))
    return asUserdata(v)->size;
  if (isNum(v)) {
    size_t n = 0;
    lua_tolstring(L, idx, &n);
    return n;
  }
  return 0;
}

RIVR_LUA_API void* lua_touserdata(lua_State* L, int idx) {
  u64 v = TAG_NIL;
  if (!capiGetSlot(L, idx, v))
    return nullptr;
  if (isUserdata(v))
    return asUserdata(v)->data;
  if (isLightUD(v))
    return asLightUD(v);
  if (isFile(v))
    return asFile(v);
  if (isBuffer(v))
    return asBuffer(v);
  return nullptr;
}

RIVR_LUA_API void lua_pushnil(lua_State* L) { L->stack.push_back(TAG_NIL); }
RIVR_LUA_API void lua_pushnumber(lua_State* L, lua_Number n) { L->stack.push_back(valNum(n)); }
RIVR_LUA_API void lua_pushinteger(lua_State* L, lua_Integer n) { L->stack.push_back(valNum((double)n)); }
RIVR_LUA_API void lua_pushboolean(lua_State* L, int b) { L->stack.push_back(valBool(b != 0)); }
RIVR_LUA_API void lua_pushlightuserdata(lua_State* L, void* p) { L->stack.push_back(valLightUD(p)); }

RIVR_LUA_API void lua_pushlstring(lua_State* L, const char* s, size_t len) {
  L->stack.push_back(valStr(L->vm->makeStr(std::string(s ? s : "", len))));
}

RIVR_LUA_API void lua_pushstring(lua_State* L, const char* s) {
  if (!s)
    L->stack.push_back(TAG_NIL);
  else
    L->stack.push_back(valStr(L->vm->makeStr(std::string(s))));
}

RIVR_LUA_API const char* lua_pushfstring(lua_State* L, const char* fmt, ...) {
  va_list ap;
  va_start(ap, fmt);
  std::string res = capiFormatVA(fmt, ap);
  va_end(ap);
  LuaString* ls = L->vm->makeStr(res);
  L->stack.push_back(valStr(ls));
  return ls->s.c_str();
}

RIVR_LUA_API void lua_pushcclosure(lua_State* L, lua_CFunction fn, int n) {
  size_t b = L->base();
  size_t avail = L->stack.size() - b;
  size_t cnt = (n > 0) ? std::min<size_t>((size_t)n, avail) : 0;
  const u64* uvs = cnt ? &L->stack[L->stack.size() - cnt] : nullptr;
  LuaCClosure* ccl = L->vm->makeCClosure(fn, uvs, cnt);
  L->stack.resize(L->stack.size() - cnt);
  L->stack.push_back(valCClosure(ccl));
}

RIVR_LUA_API void lua_pushcfunction(lua_State* L, lua_CFunction fn) { lua_pushcclosure(L, fn, 0); }

RIVR_LUA_API void lua_gettable(lua_State* L, int idx) {
  u64 t = capiGetVal(L, idx);
  u64 k = L->stack.back();
  L->stack.pop_back();
  L->stack.push_back(L->vm->getTable(t, k));
}

RIVR_LUA_API void lua_getfield(lua_State* L, int idx, const char* k) {
  u64 t = capiGetVal(L, idx);
  L->stack.push_back(L->vm->getTable(t, valStr(L->vm->makeStr(k))));
}

RIVR_LUA_API void lua_rawget(lua_State* L, int idx) {
  u64 t = capiGetVal(L, idx);
  u64 k = L->stack.back();
  L->stack.pop_back();
  L->stack.push_back(isTbl(t) ? L->vm->rawGet(asTbl(t), k) : TAG_NIL);
}

RIVR_LUA_API void lua_rawgeti(lua_State* L, int idx, int n) {
  u64 t = capiGetVal(L, idx);
  L->stack.push_back(isTbl(t) ? L->vm->rawGet(asTbl(t), valNum((double)n)) : TAG_NIL);
}

RIVR_LUA_API void lua_createtable(lua_State* L, int narr, int nrec) {
  (void)narr;
  LuaTable* t = L->vm->makeTable();
  if (nrec > 0) {
    t->extra = new TableExtra();
    t->extra->map.reserve((size_t)nrec);
    t->shapeId = SHAPE_DICT;
  }
  L->stack.push_back(valTbl(t));
}

RIVR_LUA_API void* lua_newuserdata(lua_State* L, size_t sz) {
  LuaUserdata* ud = L->vm->allocUserdata(sz);
  L->stack.push_back(valUserdata(ud));
  return ud->data;
}

RIVR_LUA_API int lua_getmetatable(lua_State* L, int idx) {
  LuaTable* mt = L->vm->getMetatable(capiGetVal(L, idx));
  if (!mt)
    return 0;
  L->stack.push_back(valTbl(mt));
  return 1;
}

RIVR_LUA_API void lua_settable(lua_State* L, int idx) {
  u64 t = capiGetVal(L, idx);
  u64 v = L->stack.back();
  L->stack.pop_back();
  u64 k = L->stack.back();
  L->stack.pop_back();
  L->vm->setTable(t, k, v);
}

RIVR_LUA_API void lua_setfield(lua_State* L, int idx, const char* k) {
  u64 t = capiGetVal(L, idx);
  u64 v = L->stack.back();
  L->stack.pop_back();
  L->vm->setTable(t, valStr(L->vm->makeStr(k)), v);
}

RIVR_LUA_API void lua_rawset(lua_State* L, int idx) {
  u64 t = capiGetVal(L, idx);
  u64 v = L->stack.back();
  L->stack.pop_back();
  u64 k = L->stack.back();
  L->stack.pop_back();
  if (isTbl(t))
    L->vm->rawSet(asTbl(t), k, v);
}

RIVR_LUA_API void lua_rawseti(lua_State* L, int idx, int n) {
  u64 t = capiGetVal(L, idx);
  u64 v = L->stack.back();
  L->stack.pop_back();
  if (isTbl(t))
    L->vm->rawSet(asTbl(t), valNum((double)n), v);
}

RIVR_LUA_API int lua_setmetatable(lua_State* L, int idx) {
  u64 obj = capiGetVal(L, idx);
  u64 mv = L->stack.back();
  L->stack.pop_back();
  LuaTable* mt = isTbl(mv) ? asTbl(mv) : nullptr;
  VM& vm = *L->vm;
  if (mt) {
    vm.markProtoTable(mt);
    if (vm.rawGetStr(mt, vm.sAdd) != TAG_NIL || vm.rawGetStr(mt, vm.sSub) != TAG_NIL ||
        vm.rawGetStr(mt, vm.sMul) != TAG_NIL || vm.rawGetStr(mt, vm.sDiv) != TAG_NIL ||
        vm.rawGetStr(mt, vm.sMod) != TAG_NIL || vm.rawGetStr(mt, vm.sPow) != TAG_NIL ||
        vm.rawGetStr(mt, vm.sUnm) != TAG_NIL)
      vm.anyArithMeta = true;
  }
  if (isTbl(obj)) {
    LuaTable* t = asTbl(obj);
    t->metatable = mt;
    if (mt) {
      t->flags |= TF_HAS_META;
      vm.anyTblMeta = true;
      if (vm.rawGetStr(mt, vm.sGc) != TAG_NIL && !(t->flags & TF_HAS_GC)) {
        t->flags |= TF_HAS_GC;
        vm.gcFinList.push_back(t);
      }
    } else {
      t->flags &= ~TF_HAS_META;
    }
    t->shapeId = vm.transitionMeta(t->shapeId, mt);
    vm.protoEpoch++;
  } else if (isUserdata(obj)) {
    asUserdata(obj)->metatable = mt;
    vm.protoEpoch++;
  } else if (isLightUD(obj)) {
    vm.lightUdMeta = mt;
    vm.protoEpoch++;
  } else if (isStr(obj)) {
    vm.strMeta = mt;
    vm.protoEpoch++;
  } else if (isFile(obj)) {
    vm.fileMeta = mt;
    vm.protoEpoch++;
  } else if (isBuffer(obj)) {
    vm.bufMeta = mt;
    vm.protoEpoch++;
  }
  return 1;
}

RIVR_LUA_API void lua_getglobal(lua_State* L, const char* name) { lua_getfield(L, LUA_GLOBALSINDEX, name); }
RIVR_LUA_API void lua_setglobal(lua_State* L, const char* name) { lua_setfield(L, LUA_GLOBALSINDEX, name); }

RIVR_LUA_API void lua_call(lua_State* L, int nargs, int nresults) {
  size_t funcPos = L->stack.size() - (size_t)nargs - 1;
  u64 fn = L->stack[funcPos];
  std::vector<u64> ca((size_t)nargs);
  for (int i = 0; i < nargs; i++)
    ca[(size_t)i] = L->stack[funcPos + 1 + (size_t)i];
  L->stack.resize(funcPos);
  u64 first = L->vm->call(fn, ca.data(), ca.size(), nresults == LUA_MULTRET ? MULTRET : (u16)nresults);
  u32 nr = L->vm->nret;
  u32 pushN = (nresults == LUA_MULTRET) ? nr : (u32)nresults;
  for (u32 i = 0; i < pushN; i++)
    L->stack.push_back(i < nr ? (i == 0 && nr == 1 ? first : L->vm->retBuf[i]) : TAG_NIL);
}

static int capiPcallExec(lua_State* L, u64 fn, u64 eh, u64* ca, size_t nargs, int nresults) {
  ErrFrame ef;
  L->vm->initErrFrame(ef);
  ef.errHandler = eh;
  if (setjmp(ef.env) == 0) {
    u64 first = L->vm->call(fn, ca, nargs, nresults == LUA_MULTRET ? MULTRET : (u16)nresults);
    L->vm->errTop = ef.prev;
    u32 nr = L->vm->nret;
    u32 pushN = (nresults == LUA_MULTRET) ? nr : (u32)nresults;
    for (u32 i = 0; i < pushN; i++)
      L->stack.push_back(i < nr ? (i == 0 && nr == 1 ? first : L->vm->retBuf[i]) : TAG_NIL);
    return LUA_OK;
  }
  L->stack.push_back(L->vm->errVal);
  return LUA_ERRRUN;
}

RIVR_LUA_API int lua_pcall(lua_State* L, int nargs, int nresults, int errfunc) {
  u64 eh = (errfunc != 0) ? capiGetVal(L, errfunc) : TAG_NIL;
  size_t funcPos = L->stack.size() - (size_t)nargs - 1;
  u64 fn = L->stack[funcPos];
  std::vector<u64> ca((size_t)nargs);
  for (int i = 0; i < nargs; i++)
    ca[(size_t)i] = L->stack[funcPos + 1 + (size_t)i];
  L->stack.resize(funcPos);
  return capiPcallExec(L, fn, eh, ca.data(), ca.size(), nresults);
}

RIVR_LUA_API int lua_error(lua_State* L) {
  u64 err = !L->stack.empty() ? L->stack.back() : TAG_NIL;
  if (!L->stack.empty())
    L->stack.pop_back();
  L->vm->raiseError(err);
}

RIVR_LUA_API int lua_next(lua_State* L, int idx) {
  u64 t = capiGetVal(L, idx);
  u64 k = L->stack.back();
  L->stack.pop_back();
  u64 na[2] = {t, k};
  L->vm->callCFunc(CF_NEXT, na, 2);
  if (L->vm->nret >= 2 && !isNil(L->vm->retBuf[0])) {
    L->stack.push_back(L->vm->retBuf[0]);
    L->stack.push_back(L->vm->retBuf[1]);
    return 1;
  }
  return 0;
}

RIVR_LUA_API void lua_concat(lua_State* L, int n) {
  if (n <= 0) {
    lua_pushlstring(L, "", 0);
    return;
  }
  for (int i = 1; i < n && L->stack.size() >= 2; i++) {
    u64 b = L->stack.back();
    L->stack.pop_back();
    L->stack.back() = L->vm->doConcat(L->stack.back(), b);
  }
}

RIVR_LUA_API int luaL_error(lua_State* L, const char* fmt, ...) {
  va_list ap;
  va_start(ap, fmt);
  std::string msg = capiFormatVA(fmt, ap);
  va_end(ap);
  L->vm->raiseError(msg);
}

RIVR_LUA_API int luaL_newmetatable(lua_State* L, const char* tname) {
  lua_getfield(L, LUA_REGISTRYINDEX, tname);
  if (!lua_isnil(L, -1))
    return 0;
  lua_settop(L, -2);
  lua_createtable(L, 0, 4);
  lua_pushstring(L, tname);
  lua_setfield(L, -2, "__name");
  lua_pushvalue(L, -1);
  lua_setfield(L, LUA_REGISTRYINDEX, tname);
  return 1;
}

RIVR_LUA_API void luaL_getmetatable(lua_State* L, const char* tname) { lua_getfield(L, LUA_REGISTRYINDEX, tname); }

RIVR_LUA_API const char* luaL_checklstring(lua_State* L, int narg, size_t* l) {
  const char* s = lua_tolstring(L, narg, l);
  if (!s)
    luaL_error(L, "bad argument #%d (string expected, got %s)", narg, lua_typename(L, lua_type(L, narg)));
  return s;
}

RIVR_LUA_API const char* luaL_optlstring(lua_State* L, int narg, const char* def, size_t* l) {
  if (lua_type(L, narg) <= LUA_TNIL) {
    if (l)
      *l = def ? std::strlen(def) : 0;
    return def;
  }
  return luaL_checklstring(L, narg, l);
}

RIVR_LUA_API lua_Number luaL_checknumber(lua_State* L, int narg) {
  if (!lua_isnumber(L, narg))
    luaL_error(L, "bad argument #%d (number expected, got %s)", narg, lua_typename(L, lua_type(L, narg)));
  return lua_tonumber(L, narg);
}

RIVR_LUA_API lua_Number luaL_optnumber(lua_State* L, int narg, lua_Number def) {
  return lua_type(L, narg) <= LUA_TNIL ? def : luaL_checknumber(L, narg);
}

RIVR_LUA_API lua_Integer luaL_checkinteger(lua_State* L, int narg) {
  if (!lua_isnumber(L, narg))
    luaL_error(L, "bad argument #%d (number expected, got %s)", narg, lua_typename(L, lua_type(L, narg)));
  return lua_tointeger(L, narg);
}

RIVR_LUA_API lua_Integer luaL_optinteger(lua_State* L, int narg, lua_Integer def) {
  return lua_type(L, narg) <= LUA_TNIL ? def : luaL_checkinteger(L, narg);
}

RIVR_LUA_API void* luaL_checkudata(lua_State* L, int narg, const char* tname) {
  u64 v = capiGetVal(L, narg);
  if (isUserdata(v)) {
    LuaUserdata* ud = asUserdata(v);
    u64 expected = L->vm->rawGetStr(L->vm->registryTbl, L->vm->makeStr(tname));
    if (ud->metatable && isTbl(expected) && ud->metatable == asTbl(expected))
      return ud->data;
  }
  luaL_error(L, "bad argument #%d (%s expected, got %s)", narg, tname, lua_typename(L, lua_type(L, narg)));
  return nullptr;
}

RIVR_LUA_API void luaL_setfuncs(lua_State* L, const luaL_Reg* l, int nup) {
  if (!l)
    return;
  for (; l->name; l++) {
    for (int i = 0; i < nup; i++)
      lua_pushvalue(L, -nup);
    lua_pushcclosure(L, l->func, nup);
    lua_setfield(L, -(nup + 2), l->name);
  }
  lua_settop(L, -nup - 1);
}

RIVR_LUA_API void luaL_register(lua_State* L, const char* libname, const luaL_Reg* l) {
  if (libname) {
    LuaString* nm = L->vm->makeStr(libname);
    u64 cur = L->vm->rawGetStr(L->vm->packageLoaded, nm);
    if (!isTbl(cur)) {
      cur = valTbl(L->vm->makeTable());
      L->vm->rawSetStr(L->vm->packageLoaded, nm, cur);
      L->vm->rawSetStr(L->vm->globalTbl, nm, cur);
    }
    L->stack.push_back(cur);
  }
  luaL_setfuncs(L, l, 0);
}

// ── Standard Library Implementation ─────────────────────────────────────────
void VM::initStdLib() {
  auto setG = [&](const char* name, u64 v) { globalVals[internGlobal(name)] = v; };
  auto setF = [&](LuaTable* t, const char* k, u64 v) { rawSetStr(t, makeStr(k), v); };

  // Global environment table _G backed by globalVals
  globalTbl = makeTable();
  globalTbl->shapeId = SHAPE_DICT;
  globalTbl->flags |= TF_GLOBAL;
  setG("_G", valTbl(globalTbl));

  setG("_VERSION", valStr(makeStr("Lua 5.1")));
  setG("print", valCFunc(CF_PRINT));
  setG("type", valCFunc(CF_TYPE));
  setG("tonumber", valCFunc(CF_TONUMBER));
  setG("tostring", valCFunc(CF_TOSTRING));
  setG("assert", valCFunc(CF_ASSERT));
  setG("error", valCFunc(CF_ERROR));
  setG("pcall", valCFunc(CF_PCALL));
  setG("xpcall", valCFunc(CF_XPCALL));
  setG("load", valCFunc(CF_LOAD));
  setG("loadstring", valCFunc(CF_LOADSTRING));
  setG("loadfile", valCFunc(CF_LOADFILE));
  setG("dofile", valCFunc(CF_DOFILE));
  setG("require", valCFunc(CF_REQUIRE));
  setG("setfenv", valCFunc(CF_SETFENV));
  setG("getfenv", valCFunc(CF_GETFENV));
  setG("collectgarbage", valCFunc(CF_COLLECTGARBAGE));
  setG("warn", valCFunc(CF_WARN));
  setG("pairs", valCFunc(CF_PAIRS));
  setG("ipairs", valCFunc(CF_IPAIRS));
  setG("next", valCFunc(CF_NEXT));
  setG("select", valCFunc(CF_SELECT));
  setG("unpack", valCFunc(CF_UNPACK));
  setG("rawget", valCFunc(CF_RAWGET));
  setG("rawset", valCFunc(CF_RAWSET));
  setG("rawequal", valCFunc(CF_RAWEQUAL));
  setG("rawlen", valCFunc(CF_RAWLEN));
  setG("setmetatable", valCFunc(CF_SETMETATABLE));
  setG("getmetatable", valCFunc(CF_GETMETATABLE));
  setG("newproxy", valCFunc(CF_NEWPROXY));
  setG("gcinfo", valCFunc(CF_GCINFO));
  setG("module", valCFunc(CF_MODULE));

  // coroutine
  LuaTable* coT = makeTable();
  setF(coT, "create", valCFunc(CF_CORO_CREATE));
  setF(coT, "resume", valCFunc(CF_CORO_RESUME));
  setF(coT, "yield", valCFunc(CF_CORO_YIELD));
  setF(coT, "status", valCFunc(CF_CORO_STATUS));
  setF(coT, "wrap", valCFunc(CF_CORO_WRAP));
  setF(coT, "running", valCFunc(CF_CORO_RUNNING));
  setF(coT, "isyieldable", valCFunc(CF_CORO_ISYIELDABLE));
  setF(coT, "close", valCFunc(CF_CORO_CLOSE));
  setG("coroutine", valTbl(coT));

  // math
  LuaTable* m = makeTable();
  setF(m, "pi", valNum(3.14159265358979323846));
  setF(m, "huge", valNum(HUGE_VAL));
  setF(m, "maxinteger", valNum(9007199254740991.0));
  setF(m, "mininteger", valNum(-9007199254740992.0));
  setF(m, "abs", valCFunc(CF_MATH_ABS));
  setF(m, "acos", valCFunc(CF_MATH_ACOS));
  setF(m, "asin", valCFunc(CF_MATH_ASIN));
  setF(m, "atan", valCFunc(CF_MATH_ATAN));
  setF(m, "atan2", valCFunc(CF_MATH_ATAN2));
  setF(m, "ceil", valCFunc(CF_MATH_CEIL));
  setF(m, "cos", valCFunc(CF_MATH_COS));
  setF(m, "cosh", valCFunc(CF_MATH_COSH));
  setF(m, "deg", valCFunc(CF_MATH_DEG));
  setF(m, "exp", valCFunc(CF_MATH_EXP));
  setF(m, "floor", valCFunc(CF_MATH_FLOOR));
  setF(m, "fmod", valCFunc(CF_MATH_FMOD));
  setF(m, "frexp", valCFunc(CF_MATH_FREXP));
  setF(m, "ldexp", valCFunc(CF_MATH_LDEXP));
  setF(m, "log", valCFunc(CF_MATH_LOG));
  setF(m, "log10", valCFunc(CF_MATH_LOG10));
  setF(m, "max", valCFunc(CF_MATH_MAX));
  setF(m, "min", valCFunc(CF_MATH_MIN));
  setF(m, "modf", valCFunc(CF_MATH_MODF));
  setF(m, "pow", valCFunc(CF_MATH_POW));
  setF(m, "rad", valCFunc(CF_MATH_RAD));
  setF(m, "random", valCFunc(CF_MATH_RANDOM));
  setF(m, "randomseed", valCFunc(CF_MATH_RANDOMSEED));
  setF(m, "sin", valCFunc(CF_MATH_SIN));
  setF(m, "sinh", valCFunc(CF_MATH_SINH));
  setF(m, "sqrt", valCFunc(CF_MATH_SQRT));
  setF(m, "tan", valCFunc(CF_MATH_TAN));
  setF(m, "tanh", valCFunc(CF_MATH_TANH));
  setF(m, "type", valCFunc(CF_MATH_TYPE));
  setF(m, "tointeger", valCFunc(CF_MATH_TOINTEGER));
  setF(m, "ult", valCFunc(CF_MATH_ULT));
  setG("math", valTbl(m));

  // table
  LuaTable* tb = makeTable();
  setF(tb, "insert", valCFunc(CF_TBL_INSERT));
  setF(tb, "remove", valCFunc(CF_TBL_REMOVE));
  setF(tb, "concat", valCFunc(CF_TBL_CONCAT));
  setF(tb, "sort", valCFunc(CF_TBL_SORT));
  setF(tb, "maxn", valCFunc(CF_TBL_MAXN));
  setF(tb, "foreach", valCFunc(CF_TBL_FOREACH));
  setF(tb, "foreachi", valCFunc(CF_TBL_FOREACHI));
  setF(tb, "getn", valCFunc(CF_TBL_GETN));
  setF(tb, "move", valCFunc(CF_TBL_MOVE));
  setF(tb, "pack", valCFunc(CF_TBL_PACK));
  setF(tb, "unpack", valCFunc(CF_TBL_UNPACK));
  setF(tb, "new", valCFunc(CF_TBL_NEW));
  setF(tb, "clear", valCFunc(CF_TBL_CLEAR));
  setF(tb, "isempty", valCFunc(CF_TBL_ISEMPTY));
  setF(tb, "nkeys", valCFunc(CF_TBL_NKEYS));
  setG("table", valTbl(tb));

  // string
  LuaTable* st = makeTable();
  setF(st, "len", valCFunc(CF_STR_LEN));
  setF(st, "sub", valCFunc(CF_STR_SUB));
  setF(st, "byte", valCFunc(CF_STR_BYTE));
  setF(st, "char", valCFunc(CF_STR_CHAR));
  setF(st, "rep", valCFunc(CF_STR_REP));
  setF(st, "reverse", valCFunc(CF_STR_REVERSE));
  setF(st, "lower", valCFunc(CF_STR_LOWER));
  setF(st, "upper", valCFunc(CF_STR_UPPER));
  setF(st, "format", valCFunc(CF_STR_FORMAT));
  setF(st, "find", valCFunc(CF_STR_FIND));
  setF(st, "match", valCFunc(CF_STR_MATCH));
  setF(st, "gmatch", valCFunc(CF_STR_GMATCH));
  setF(st, "gsub", valCFunc(CF_STR_GSUB));
  setF(st, "pack", valCFunc(CF_STR_PACK));
  setF(st, "unpack", valCFunc(CF_STR_UNPACK));
  setF(st, "packsize", valCFunc(CF_STR_PACKSIZE));
  setF(st, "dump", valCFunc(CF_STR_DUMP));
  setG("string", valTbl(st));
  strMeta = makeTable();
  markProtoTable(strMeta);
  markProtoTable(st);
  rawSetStr(strMeta, sIdx, valTbl(st));

  // utf8
  LuaTable* u8T = makeTable();
  setF(u8T, "char", valCFunc(CF_UTF8_CHAR));
  setF(u8T, "charpattern", valStr(makeStr(std::string("[\0-\x7F\xC2-\xFD][\x80-\xBF]*", 14))));
  setF(u8T, "codes", valCFunc(CF_UTF8_CODES));
  setF(u8T, "codepoint", valCFunc(CF_UTF8_CODEPOINT));
  setF(u8T, "len", valCFunc(CF_UTF8_LEN));
  setF(u8T, "offset", valCFunc(CF_UTF8_OFFSET));
  setG("utf8", valTbl(u8T));

  // string.buffer (LuaJIT)
  LuaTable* bufT = makeTable();
  setF(bufT, "new", valCFunc(CF_BUF_NEW));
  setF(bufT, "put", valCFunc(CF_BUF_PUT));
  setF(bufT, "putf", valCFunc(CF_BUF_PUTF));
  setF(bufT, "get", valCFunc(CF_BUF_GET));
  setF(bufT, "set", valCFunc(CF_BUF_SET));
  setF(bufT, "reset", valCFunc(CF_BUF_RESET));
  setF(bufT, "skip", valCFunc(CF_BUF_SKIP));
  setF(bufT, "tostring", valCFunc(CF_BUF_TOSTRING));
  setF(bufT, "encode", valCFunc(CF_BUF_ENCODE));
  setF(bufT, "decode", valCFunc(CF_BUF_DECODE));
  bufMeta = makeTable();
  markProtoTable(bufMeta);
  markProtoTable(bufT);
  rawSetStr(bufMeta, sIdx, valTbl(bufT));
  rawSetStr(bufMeta, sLen, valCFunc(CF_BUF_LEN));
  rawSetStr(bufMeta, sToStr, valCFunc(CF_BUF_TOSTRING));
  rawSetStr(bufMeta, sName, valStr(makeStr("buffer")));
  bufModTbl = bufT;

  // file handle metatable & io
  fileMeta = makeTable();
  markProtoTable(fileMeta);
  setF(fileMeta, "read", valCFunc(CF_FILE_READ));
  setF(fileMeta, "write", valCFunc(CF_FILE_WRITE));
  setF(fileMeta, "close", valCFunc(CF_FILE_CLOSE));
  setF(fileMeta, "flush", valCFunc(CF_FILE_FLUSH));
  setF(fileMeta, "seek", valCFunc(CF_FILE_SEEK));
  setF(fileMeta, "lines", valCFunc(CF_FILE_LINES));
  setF(fileMeta, "setvbuf", valCFunc(CF_FILE_SETVBUF));
  rawSetStr(fileMeta, sIdx, valTbl(fileMeta));
  rawSetStr(fileMeta, sGc, valCFunc(CF_FILE_CLOSE));
  rawSetStr(fileMeta, sToStr, valCFunc(CF_FILE_TOSTRING));

  ioStdin = makeFile(stdin, true);
  ioStdout = makeFile(stdout, true);
  ioStderr = makeFile(stderr, true);
  ioDefaultIn = ioStdin;
  ioDefaultOut = ioStdout;

  LuaTable* ioT = makeTable();
  setF(ioT, "open", valCFunc(CF_IO_OPEN));
  setF(ioT, "popen", valCFunc(CF_IO_POPEN));
  setF(ioT, "close", valCFunc(CF_IO_CLOSE));
  setF(ioT, "read", valCFunc(CF_IO_READ));
  setF(ioT, "write", valCFunc(CF_IO_WRITE));
  setF(ioT, "flush", valCFunc(CF_IO_FLUSH));
  setF(ioT, "lines", valCFunc(CF_IO_LINES));
  setF(ioT, "tmpfile", valCFunc(CF_IO_TMPFILE));
  setF(ioT, "type", valCFunc(CF_IO_TYPE));
  setF(ioT, "input", valCFunc(CF_IO_INPUT));
  setF(ioT, "output", valCFunc(CF_IO_OUTPUT));
  setF(ioT, "stdin", valFile(ioStdin));
  setF(ioT, "stdout", valFile(ioStdout));
  setF(ioT, "stderr", valFile(ioStderr));
  setG("io", valTbl(ioT));

  // os
  LuaTable* osT = makeTable();
  setF(osT, "clock", valCFunc(CF_OS_CLOCK));
  setF(osT, "time", valCFunc(CF_OS_TIME));
  setF(osT, "exit", valCFunc(CF_OS_EXIT));
  setF(osT, "getenv", valCFunc(CF_OS_GETENV));
  setF(osT, "remove", valCFunc(CF_OS_REMOVE));
  setF(osT, "rename", valCFunc(CF_OS_RENAME));
  setF(osT, "tmpname", valCFunc(CF_OS_TMPNAME));
  setF(osT, "date", valCFunc(CF_OS_DATE));
  setF(osT, "difftime", valCFunc(CF_OS_DIFFTIME));
  setF(osT, "execute", valCFunc(CF_OS_EXECUTE));
  setF(osT, "setlocale", valCFunc(CF_OS_SETLOCALE));
  setG("os", valTbl(osT));

  // bit (LuaJIT)
  LuaTable* bt = makeTable();
  setF(bt, "band", valCFunc(CF_BIT_BAND));
  setF(bt, "bor", valCFunc(CF_BIT_BOR));
  setF(bt, "bxor", valCFunc(CF_BIT_BXOR));
  setF(bt, "bnot", valCFunc(CF_BIT_BNOT));
  setF(bt, "lshift", valCFunc(CF_BIT_LSHIFT));
  setF(bt, "rshift", valCFunc(CF_BIT_RSHIFT));
  setF(bt, "arshift", valCFunc(CF_BIT_ARSHIFT));
  setF(bt, "rol", valCFunc(CF_BIT_ROL));
  setF(bt, "ror", valCFunc(CF_BIT_ROR));
  setF(bt, "tobit", valCFunc(CF_BIT_TOBIT));
  setF(bt, "tohex", valCFunc(CF_BIT_TOHEX));
  setF(bt, "bswap", valCFunc(CF_BIT_BSWAP));
  setG("bit", valTbl(bt));

  // bit32 (Lua 5.2)
  LuaTable* b32 = makeTable();
  setF(b32, "band", valCFunc(CF_BIT32_BAND));
  setF(b32, "bor", valCFunc(CF_BIT32_BOR));
  setF(b32, "bxor", valCFunc(CF_BIT32_BXOR));
  setF(b32, "bnot", valCFunc(CF_BIT32_BNOT));
  setF(b32, "btest", valCFunc(CF_BIT32_BTEST));
  setF(b32, "lshift", valCFunc(CF_BIT32_LSHIFT));
  setF(b32, "rshift", valCFunc(CF_BIT32_RSHIFT));
  setF(b32, "arshift", valCFunc(CF_BIT32_ARSHIFT));
  setF(b32, "lrotate", valCFunc(CF_BIT32_LROTATE));
  setF(b32, "rrotate", valCFunc(CF_BIT32_RROTATE));
  setF(b32, "extract", valCFunc(CF_BIT32_EXTRACT));
  setF(b32, "replace", valCFunc(CF_BIT32_REPLACE));
  setG("bit32", valTbl(b32));

  // debug
  registryTbl = makeTable();
  rawSet(registryTbl, valNum(2.0), valTbl(globalTbl));  // LUA_RIDX_GLOBALS
  LuaTable* dbgT = makeTable();
  setF(dbgT, "debug", valCFunc(CF_DBG_DEBUG));
  setF(dbgT, "traceback", valCFunc(CF_DBG_TRACEBACK));
  setF(dbgT, "getinfo", valCFunc(CF_DBG_GETINFO));
  setF(dbgT, "getupvalue", valCFunc(CF_DBG_GETUPVALUE));
  setF(dbgT, "setupvalue", valCFunc(CF_DBG_SETUPVALUE));
  setF(dbgT, "getmetatable", valCFunc(CF_DBG_GETMETATABLE));
  setF(dbgT, "setmetatable", valCFunc(CF_DBG_SETMETATABLE));
  setF(dbgT, "getfenv", valCFunc(CF_DBG_GETFENV));
  setF(dbgT, "setfenv", valCFunc(CF_DBG_SETFENV));
  setF(dbgT, "getlocal", valCFunc(CF_DBG_GETLOCAL));
  setF(dbgT, "setlocal", valCFunc(CF_DBG_SETLOCAL));
  setF(dbgT, "sethook", valCFunc(CF_DBG_SETHOOK));
  setF(dbgT, "gethook", valCFunc(CF_DBG_GETHOOK));
  setF(dbgT, "upvalueid", valCFunc(CF_DBG_UPVALUEID));
  setF(dbgT, "upvaluejoin", valCFunc(CF_DBG_UPVALUEJOIN));
  setF(dbgT, "getregistry", valCFunc(CF_DBG_GETREGISTRY));
  setG("debug", valTbl(dbgT));

  // jit (LuaJIT control table)
  jitTbl = makeTable();
  setF(jitTbl, "version", valStr(makeStr("LuaJIT 2.1.0-rivr")));
  setF(jitTbl, "version_num", valNum(20100.0));
  setF(jitTbl, "os", valStr(makeStr(hostOsName())));
  setF(jitTbl, "arch", valStr(makeStr(hostArchName())));
  setF(jitTbl, "on", valCFunc(CF_JIT_ON));
  setF(jitTbl, "off", valCFunc(CF_JIT_OFF));
  setF(jitTbl, "status", valCFunc(CF_JIT_STATUS));
  setF(jitTbl, "flush", valCFunc(CF_JIT_FLUSH));
  LuaTable* jitOptTbl = makeTable();
  setF(jitOptTbl, "start", valCFunc(CF_JIT_OPT_START));
  setF(jitTbl, "opt", valTbl(jitOptTbl));
  setG("jit", valTbl(jitTbl));

  // package
  packageTbl = makeTable();
  packageLoaded = makeTable();
  packagePreload = makeTable();
  packageSearchers = makeTable();
  rawSet(packageSearchers, valNum(1.0), valCFunc(CF_PKG_SEARCH_PRELOAD));
  rawSet(packageSearchers, valNum(2.0), valCFunc(CF_PKG_SEARCH_LUA));
  rawSet(packageSearchers, valNum(3.0), valCFunc(CF_PKG_SEARCH_C));
  rawSet(packageSearchers, valNum(4.0), valCFunc(CF_PKG_SEARCH_CROOT));
  setF(packageLoaded, "_G", valTbl(globalTbl));
  setF(packageLoaded, "coroutine", valTbl(coT));
  setF(packageLoaded, "math", valTbl(m));
  setF(packageLoaded, "table", valTbl(tb));
  setF(packageLoaded, "table.new", valCFunc(CF_TBL_NEW));
  setF(packagePreload, "table.clear", valCFunc(CF_PRELOAD_TBL_CLEAR));
  setF(packagePreload, "table.isempty", valCFunc(CF_PRELOAD_TBL_ISEMPTY));
  setF(packagePreload, "table.nkeys", valCFunc(CF_PRELOAD_TBL_NKEYS));
  setF(packageLoaded, "string", valTbl(st));
  setF(packagePreload, "string.buffer", valCFunc(CF_PRELOAD_BUF));
  setF(packageLoaded, "io", valTbl(ioT));
  setF(packageLoaded, "os", valTbl(osT));
  setF(packageLoaded, "bit", valTbl(bt));
  setF(packageLoaded, "bit32", valTbl(b32));
  setF(packageLoaded, "debug", valTbl(dbgT));
  setF(packageLoaded, "jit", valTbl(jitTbl));
  setF(packageLoaded, "package", valTbl(packageTbl));
  setF(packagePreload, "ffi", valCFunc(CF_FFI_OPEN));
  setF(packageTbl, "loaded", valTbl(packageLoaded));
  setF(packageTbl, "preload", valTbl(packagePreload));
  setF(packageTbl, "searchers", valTbl(packageSearchers));
  setF(packageTbl, "loaders", valTbl(packageSearchers));
  setF(packageTbl, "seeall", valCFunc(CF_PKG_SEEALL));
  setF(packageTbl, "searchpath", valCFunc(CF_PKG_SEARCHPATH));
  setF(packageTbl, "loadlib", valCFunc(CF_PKG_LOADLIB));
  setF(packageTbl, "config", valStr(makeStr("/\n;\n?\n!\n-\n")));
  setF(packageTbl, "path", valStr(makeStr(expandLuaPath("LUA_PATH_5_4", "LUA_PATH", "./?.lua;./?/init.lua;?.lua"))));
  setF(packageTbl, "cpath", valStr(makeStr(expandLuaPath("LUA_CPATH_5_4", "LUA_CPATH", "./?.so"))));
  setG("package", valTbl(packageTbl));

  argTbl = makeTable();
  setG("arg", valTbl(argTbl));

  // Helper protos for C-backed closures (coroutine.wrap, string.gmatch, io.lines / f:lines)
  wrapProto = makeProto("<coro_wrap>");
  wrapProto->isVararg = true;
  wrapProto->nregs = 3;
  wrapProto->jitTried = true;
  wrapProto->upvalDescs.push_back({false, false, 0});
  wrapProto->consts.push_back(valCFunc(CF_CORO_WRAP_RESUME));
  wrapProto->callICs.push_back(CallIC{MULTRET, true, 0, false, false, {0, 0, 0, 0}});
  wrapProto->code.push_back({OP_LOADK, 0, 0, 0});
  wrapProto->code.push_back({OP_GETUPVAL, 1, 0, 0});
  wrapProto->code.push_back({OP_VARARG, 2, MULTRET, 0});
  wrapProto->code.push_back({OP_TAILCALL, 0, 1, 0});

  gmatchProto = makeProto("<gmatch>");
  gmatchProto->nregs = 2;
  gmatchProto->jitTried = true;
  gmatchProto->upvalDescs.push_back({false, false, 0});
  gmatchProto->consts.push_back(valCFunc(CF_STR_GMATCH_ITER));
  gmatchProto->callICs.push_back(CallIC{MULTRET, false, 0, false, false, {0, 0, 0, 0}});
  gmatchProto->code.push_back({OP_LOADK, 0, 0, 0});
  gmatchProto->code.push_back({OP_GETUPVAL, 1, 0, 0});
  gmatchProto->code.push_back({OP_TAILCALL, 0, 1, 0});

  linesProto = makeProto("<io_lines>");
  linesProto->nregs = 3;
  linesProto->jitTried = true;
  linesProto->upvalDescs.push_back({false, false, 0});
  linesProto->upvalDescs.push_back({false, false, 1});
  linesProto->consts.push_back(valCFunc(CF_FILE_LINES_ITER));
  linesProto->callICs.push_back(CallIC{MULTRET, false, 0, false, false, {0, 0, 0, 0}});
  linesProto->code.push_back({OP_LOADK, 0, 0, 0});
  linesProto->code.push_back({OP_GETUPVAL, 1, 0, 0});
  linesProto->code.push_back({OP_GETUPVAL, 2, 1, 0});
  linesProto->code.push_back({OP_TAILCALL, 0, 2, 0});
}

LuaFile* VM::checkOpenFile(u64 v, const char* fnName) {
  if (!isFile(v))
    raiseError(std::string("bad argument #1 to '") + fnName + "' (FILE* expected, got " + typeNameOf(v) + ")");
  LuaFile* f = asFile(v);
  if (f->closed || !f->fp)
    raiseError("attempt to use a closed file");
  return f;
}

LuaBuffer* VM::checkBuffer(u64 v, const char* fnName) {
  if (!isBuffer(v))
    raiseError(std::string("bad argument #1 to '") + fnName + "' (buffer expected, got " + typeNameOf(v) + ")");
  return asBuffer(v);
}

std::string VM::formatStringImpl(const std::string& fmt, const u64* args, u64 nargs, u64 startArg) {
  auto argAt = [&](u64 i) -> u64 { return i < nargs ? args[i] : TAG_NIL; };
  auto numAt = [&](u64 i) -> double {
    double d = 0;
    if (i < nargs && toNumberVal(args[i], d))
      return d;
    raiseError("bad argument to 'format' (number expected)");
  };
  std::string out;
  u64 ai = startArg;
  for (size_t i = 0; i < fmt.size();) {
    if (fmt[i] != '%') {
      out.push_back(fmt[i++]);
      continue;
    }
    if (i + 1 < fmt.size() && fmt[i + 1] == '%') {
      out.push_back('%');
      i += 2;
      continue;
    }
    size_t start = i++;
    while (i < fmt.size() && (fmt[i] == '-' || fmt[i] == '+' || fmt[i] == ' ' || fmt[i] == '#' || fmt[i] == '0'))
      i++;
    while (i < fmt.size() && std::isdigit((unsigned char)fmt[i]))
      i++;
    if (i < fmt.size() && fmt[i] == '.') {
      i++;
      while (i < fmt.size() && std::isdigit((unsigned char)fmt[i]))
        i++;
    }
    if (i >= fmt.size())
      raiseError("invalid option in 'format'");
    char spec = fmt[i++];
    std::string fspec = fmt.substr(start, i - start);
    char buf[512];
    if (spec == 'd' || spec == 'i') {
      std::string cf = fspec.substr(0, fspec.size() - 1) + "ll" + spec;
      int n = std::snprintf(buf, sizeof(buf), cf.c_str(), (long long)numAt(ai++));
      out.append(buf, (size_t)std::max(0, n));
    } else if (spec == 'u' || spec == 'x' || spec == 'X' || spec == 'o') {
      std::string cf = fspec.substr(0, fspec.size() - 1) + "ll" + spec;
      double d = numAt(ai++);
      unsigned long long uv = d < 0 ? (unsigned long long)(long long)d : (unsigned long long)d;
      int n = std::snprintf(buf, sizeof(buf), cf.c_str(), uv);
      out.append(buf, (size_t)std::max(0, n));
    } else if (spec == 'f' || spec == 'F' || spec == 'e' || spec == 'E' || spec == 'g' || spec == 'G' || spec == 'a' || spec == 'A') {
      double dv = numAt(ai++);
      int n = std::snprintf(buf, sizeof(buf), fspec.c_str(), dv);
      if (n >= 0 && (size_t)n < sizeof(buf)) {
        out.append(buf, (size_t)n);
      } else if (n > 0) {
        std::string tmp((size_t)n + 1, '\0');
        std::snprintf(tmp.data(), tmp.size(), fspec.c_str(), dv);
        out.append(tmp.data(), (size_t)n);
      }
    } else if (spec == 'p') {
      u64 pv = argAt(ai++);
      const void* ptr = isTbl(pv)        ? (void*)asTbl(pv)
                        : isStr(pv)      ? (void*)asStr(pv)->s.c_str()
                        : isFunc(pv)     ? (void*)asClosure(pv)
                        : isCClosure(pv) ? (void*)asCClosure(pv)
                        : isThread(pv)   ? (void*)asThread(pv)
                        : isUserdata(pv) ? (asUserdata(pv)->data ? asUserdata(pv)->data : (void*)asUserdata(pv))
                        : isLightUD(pv)  ? asLightUD(pv)
                        : isCData(pv)    ? asCData(pv)->ptr
                                         : nullptr;
      int n = ptr ? std::snprintf(buf, sizeof(buf), "%p", ptr) : std::snprintf(buf, sizeof(buf), "(null)");
      out.append(buf, (size_t)std::max(0, n));
    } else if (spec == 'c') {
      out.push_back((char)(unsigned char)(int)numAt(ai++));
    } else if (spec == 's') {
      std::string sv = toString(argAt(ai++));
      if (fspec == "%s") {
        out += sv;
      } else {
        int n = std::snprintf(buf, sizeof(buf), fspec.c_str(), sv.c_str());
        if (n >= 0 && (size_t)n < sizeof(buf))
          out.append(buf, (size_t)n);
        else if (n > 0) {
          std::string tmp((size_t)n + 1, '\0');
          std::snprintf(tmp.data(), tmp.size(), fspec.c_str(), sv.c_str());
          out.append(tmp.data(), (size_t)n);
        }
      }
    } else if (spec == 'q') {
      if (fspec != "%q")
        raiseError("specifier '%q' cannot have modifiers");
      u64 qv = argAt(ai++);
      if (isNil(qv) || isBool(qv)) {
        out += toString(qv);
      } else if (isNum(qv)) {
        double d = asNum(qv);
        i64 iv = 0;
        if (std::isnan(d)) {
          out += "(0/0)";
        } else if (std::isinf(d)) {
          out += d > 0 ? "1e9999" : "-1e9999";
        } else if (dblToInt64(d, iv) && !(d == 0.0 && std::signbit(d))) {
          out += std::to_string(iv);
        } else {
          int n = std::snprintf(buf, sizeof(buf), "%a", d);
          out.append(buf, (size_t)std::max(0, n));
        }
      } else if (isStr(qv)) {
        const std::string& sv = asStr(qv)->s;
        out.push_back('"');
        for (size_t k = 0; k < sv.size(); k++) {
          unsigned char uc = (unsigned char)sv[k];
          if (uc == '"' || uc == '\\' || uc == '\n') {
            out.push_back('\\');
            out.push_back((char)uc);
          } else if (std::iscntrl(uc)) {
            bool nextDig = (k + 1 < sv.size() && std::isdigit((unsigned char)sv[k + 1]));
            int n = std::snprintf(buf, sizeof(buf), nextDig ? "\\%03d" : "\\%d", (int)uc);
            out.append(buf, (size_t)std::max(0, n));
          } else {
            out.push_back((char)uc);
          }
        }
        out.push_back('"');
      } else {
        raiseError("bad argument to 'format' (value has no literal form)");
      }
    } else {
      raiseError(std::string("invalid option '%") + spec + "' to 'format'");
    }
  }
  return out;
}

u64 VM::readFileImpl(LuaFile* f, const u64* fmts, u64 nfmts) {
  FILE* fp = f->fp;
  u64 defaultFmt = valStr(makeStr("*l"));
  if (nfmts == 0) {
    fmts = &defaultFmt;
    nfmts = 1;
  }
  std::vector<u64> results;
  results.reserve((size_t)nfmts);
  bool ok = true;
  for (u64 i = 0; i < nfmts && ok; i++) {
    u64 fmt = fmts[i];
    if (isNum(fmt)) {
      i64 n = (i64)asNum(fmt);
      if (n == 0) {
        int c = std::fgetc(fp);
        if (c == EOF) {
          results.push_back(TAG_NIL);
          ok = false;
        } else {
          std::ungetc(c, fp);
          results.push_back(valStr(makeStr("")));
        }
      } else if (n > 0) {
        std::string buf((size_t)n, '\0');
        size_t got = std::fread(buf.data(), 1, (size_t)n, fp);
        if (got == 0) {
          results.push_back(TAG_NIL);
          ok = false;
        } else {
          buf.resize(got);
          results.push_back(valStr(makeStr(buf)));
        }
      } else {
        results.push_back(TAG_NIL);
        ok = false;
      }
    } else if (isStr(fmt)) {
      const std::string& fs = asStr(fmt)->s;
      const char* p = fs.c_str();
      if (*p == '*')
        p++;
      if (*p == 'n') {
        double d = 0.0;
        if (std::fscanf(fp, "%lf", &d) == 1)
          results.push_back(valNum(d));
        else {
          results.push_back(TAG_NIL);
          ok = false;
        }
      } else if (*p == 'a') {
        std::string all;
        char chunk[4096];
        for (;;) {
          size_t got = std::fread(chunk, 1, sizeof(chunk), fp);
          if (got > 0)
            all.append(chunk, got);
          if (got < sizeof(chunk))
            break;
        }
        results.push_back(valStr(makeStr(all)));
      } else if (*p == 'l' || *p == 'L') {
        bool keepNl = (*p == 'L');
        std::string line;
        int c = 0;
        bool any = false;
        while ((c = std::fgetc(fp)) != EOF) {
          any = true;
          if (c == '\n') {
            if (keepNl)
              line.push_back('\n');
            break;
          }
          line.push_back((char)c);
        }
        if (!any && c == EOF) {
          results.push_back(TAG_NIL);
          ok = false;
        } else {
          results.push_back(valStr(makeStr(line)));
        }
      } else {
        raiseError("invalid format to 'read'");
      }
    } else {
      raiseError("invalid format to 'read'");
    }
  }
  ensureRet(results.size());
  for (size_t i = 0; i < results.size(); i++)
    retBuf[i] = results[i];
  nret = (u32)results.size();
  return results.empty() ? TAG_NIL : results[0];
}

static i32 luaToBit(double d) {
  if (!std::isfinite(d))
    return 0;
  double t = std::fmod(std::trunc(d), 4294967296.0);
  return (i32)(u32)(t < 0.0 ? t + 4294967296.0 : t);
}

static i64 luaRelPos(i64 pos, i64 len) { return pos < 0 ? pos + len + 1 : pos; }

static const char* cfuncShortName(u64 id) {
  switch (id) {
  case CF_MATH_ABS: return "abs";
  case CF_MATH_ACOS: return "acos";
  case CF_MATH_ASIN: return "asin";
  case CF_MATH_ATAN: return "atan";
  case CF_MATH_ATAN2: return "atan2";
  case CF_MATH_CEIL: return "ceil";
  case CF_MATH_COS: return "cos";
  case CF_MATH_COSH: return "cosh";
  case CF_MATH_DEG: return "deg";
  case CF_MATH_EXP: return "exp";
  case CF_MATH_FLOOR: return "floor";
  case CF_MATH_FMOD: return "fmod";
  case CF_MATH_FREXP: return "frexp";
  case CF_MATH_LDEXP: return "ldexp";
  case CF_MATH_LOG: return "log";
  case CF_MATH_LOG10: return "log10";
  case CF_MATH_MAX: return "max";
  case CF_MATH_MIN: return "min";
  case CF_MATH_MODF: return "modf";
  case CF_MATH_POW: return "pow";
  case CF_MATH_RAD: return "rad";
  case CF_MATH_RANDOM: return "random";
  case CF_MATH_RANDOMSEED: return "randomseed";
  case CF_MATH_SIN: return "sin";
  case CF_MATH_SINH: return "sinh";
  case CF_MATH_SQRT: return "sqrt";
  case CF_MATH_TAN: return "tan";
  case CF_MATH_TANH: return "tanh";
  case CF_STR_LEN: return "len";
  case CF_STR_SUB: return "sub";
  case CF_STR_BYTE: return "byte";
  case CF_STR_CHAR: return "char";
  case CF_STR_REP: return "rep";
  case CF_STR_REVERSE: return "reverse";
  case CF_STR_LOWER: return "lower";
  case CF_STR_UPPER: return "upper";
  case CF_STR_FORMAT: return "format";
  case CF_STR_FIND: return "find";
  case CF_STR_MATCH: return "match";
  case CF_STR_GMATCH: return "gmatch";
  case CF_STR_GSUB: return "gsub";
  case CF_STR_DUMP: return "dump";
  case CF_BIT_TOBIT: return "tobit";
  case CF_BIT_BNOT: return "bnot";
  case CF_BIT_BAND: return "band";
  case CF_BIT_BOR: return "bor";
  case CF_BIT_BXOR: return "bxor";
  case CF_BIT_LSHIFT: return "lshift";
  case CF_BIT_RSHIFT: return "rshift";
  case CF_BIT_ARSHIFT: return "arshift";
  case CF_BIT_ROL: return "rol";
  case CF_BIT_ROR: return "ror";
  case CF_BIT_TOHEX: return "tohex";
  case CF_BIT_BSWAP: return "bswap";
  default: return nullptr;
  }
}

u64 VM::callCFunc(u64 id, const u64* args, u64 nargs) {
  bool isMethodCall = curCallIsMethod;
  curCallIsMethod = false;
  auto arg = [&](u64 i) -> u64 { return i < nargs ? args[i] : TAG_NIL; };
  auto badArg = [&](u64 i, const char* expected) -> void {
    const char* fn = cfuncShortName(id);
    std::string got = (i >= nargs) ? "no value" : typeNameOf(args[i]);
    u64 idx = (isMethodCall && i >= 1) ? i : (i + 1);
    if (fn)
      raiseError("bad argument #" + std::to_string(idx) + " to '" + fn + "' (" + expected + " expected, got " + got + ")");
    raiseError("bad argument #" + std::to_string(idx) + " (" + expected + " expected, got " + got + ")");
  };
  auto numArg = [&](u64 i) -> double {
    if (i >= nargs)
      badArg(i, "number");
    double d = 0;
    if (toNumberVal(args[i], d))
      return d;
    badArg(i, "number");
    return 0.0;
  };
  auto strArg = [&](u64 i) -> std::string {
    if (i >= nargs)
      badArg(i, "string");
    u64 v = args[i];
    if (isStr(v))
      return asStr(v)->s;
    if (isNum(v))
      return toString(v);
    badArg(i, "string");
    return "";
  };
  auto strViewArg = [&](u64 i, std::string& scratch) -> std::string_view {
    if (i >= nargs)
      badArg(i, "string");
    u64 v = args[i];
    if (isStr(v))
      return asStr(v)->s;
    if (isNum(v)) {
      scratch = toString(v);
      return scratch;
    }
    badArg(i, "string");
    return {};
  };

  switch (id) {
  case CF_PRINT: {
    LuaTable* envTbl = (!threadStack.empty() && threadStack.back()->env) ? threadStack.back()->env : globalTbl;
    u64 tsFn = getTable(valTbl(envTbl), valStr(makeStr("tostring")));
    bool customTs = (tsFn != valCFunc(CF_TOSTRING));
    std::vector<std::string> parts;
    parts.reserve(nargs);
    for (u64 i = 0; i < nargs; i++) {
      if (customTs) {
        u64 a = args[i];
        u64 r = call(tsFn, &a, 1, 1);
        if (!silentPrint)
          parts.push_back(isStr(r) ? asStr(r)->s : toString(r));
      } else if (!silentPrint) {
        parts.push_back(toString(args[i]));
      }
    }
    if (!silentPrint) {
      for (size_t i = 0; i < parts.size(); i++)
        std::printf("%s%s", i ? "\t" : "", parts[i].c_str());
      std::printf("\n");
    }
    nret = 0;
    return TAG_NIL;
  }

  case CF_TYPE: {
    u64 v = arg(0);
    const char* s = isNil(v) ? "nil" : isBool(v)                                                 ? "boolean"
                                   : isNum(v)                                                    ? "number"
                                   : isStr(v)                                                    ? "string"
                                   : isTbl(v)                                                    ? "table"
                                   : isThread(v)                                                 ? "thread"
                                   : (isFile(v) || isBuffer(v) || isUserdata(v) || isLightUD(v)) ? "userdata"
                                   : isCData(v)                                                  ? "cdata"
                                                                                                 : "function";
    u64 r = valStr(makeStr(s));
    setRet(r);
    return r;
  }

  case CF_TONUMBER: {
    u64 v = arg(0);
    if (nargs >= 2 && !isNil(args[1])) {
      double bd = numArg(1);
      i64 baseI = 0;
      if (!dblToInt64(bd, baseI) || baseI < 2 || baseI > 36)
        raiseError("base out of range");
      int base = (int)baseI;
      if (!isStr(v) && !isNum(v))
        raiseError("bad argument #1 to 'tonumber' (string expected, got " + typeNameOf(v) + ")");
      std::string s = isStr(v) ? asStr(v)->s : toString(v);
      size_t pos = 0, len = s.size();
      while (pos < len && std::isspace((unsigned char)s[pos]))
        pos++;
      bool neg = false;
      if (pos < len && (s[pos] == '+' || s[pos] == '-'))
        neg = (s[pos++] == '-');
      bool anyDig = false;
      double acc = 0.0;
      u64 uacc = 0;
      bool overflow = false;
      while (pos < len) {
        unsigned char ch = (unsigned char)s[pos];
        int d = (ch >= '0' && ch <= '9') ? (ch - '0') : (ch >= 'a' && ch <= 'z') ? (ch - 'a' + 10)
                                                    : (ch >= 'A' && ch <= 'Z')   ? (ch - 'A' + 10)
                                                                                 : -1;
        if (d < 0 || d >= base)
          break;
        anyDig = true;
        if (!overflow && uacc <= (std::numeric_limits<u64>::max() - (u64)d) / (u64)base)
          uacc = uacc * (u64)base + (u64)d;
        else
          overflow = true;
        acc = acc * (double)base + (double)d;
        pos++;
      }
      while (pos < len && std::isspace((unsigned char)s[pos]))
        pos++;
      if (!anyDig || pos != len) {
        setRet(TAG_NIL);
        return TAG_NIL;
      }
      double res = overflow ? (neg ? -acc : acc) : (neg ? -(double)uacc : (double)uacc);
      u64 r = valNum(res);
      setRet(r);
      return r;
    }
    double d = 0;
    bool ok = isCData(v) ? cdataToNumber(asCData(v), d) : toNumberVal(v, d);
    u64 r = ok ? valNum(d) : TAG_NIL;
    setRet(r);
    return r;
  }

  case CF_TOSTRING: {
    u64 r = valStr(makeStr(toString(arg(0))));
    setRet(r);
    return r;
  }

  case CF_ASSERT:
    if (nargs < 1)
      raiseError("bad argument #1 to 'assert' (value expected)");
    if (!isTruthy(args[0]))
      raiseError(nargs >= 2 ? args[1] : valStr(makeStr("assertion failed!")));
    ensureRet(nargs);
    for (u64 i = 0; i < nargs; i++)
      retBuf[i] = args[i];
    nret = (u32)nargs;
    return args[0];

  case CF_ERROR: {
    int level = 1;
    if (nargs >= 2 && !isNil(args[1]))
      level = (int)numArg(1);
    u64 msg = nargs ? args[0] : TAG_NIL;
    bool fromPcall = directFromPcall;
    directFromPcall = false;
    if (level > 0 && isStr(msg) && !(fromPcall && level == 1)) {
      int luaLvl = fromPcall ? level - 1 : level;
      std::string w = whereStr(luaLvl);
      if (!w.empty())
        msg = valStr(makeStr(w + asStr(msg)->s));
    }
    raiseError(msg);
  }

  case CF_PCALL: {
    if (!nargs)
      raiseError("bad argument #1 to 'pcall' (value expected)");
    ErrFrame ef;
    initErrFrame(ef);
    if (setjmp(ef.env) == 0) {
      std::vector<u64> cargs(nargs > 1 ? nargs - 1 : 0);
      for (u64 i = 1; i < nargs; i++)
        cargs[i - 1] = args[i];
      bool prevP = directFromPcall;
      directFromPcall = (args[0] == valCFunc(CF_ERROR));
      u64 first = call(args[0], cargs.data(), cargs.size(), MULTRET);
      directFromPcall = prevP;
      errTop = ef.prev;
      u32 nr = nret;
      ensureRet(nr + 1);
      for (u32 i = nr; i > 0; i--)
        retBuf[i] = (i == 1 && nr >= 1) ? first : retBuf[i - 1];
      retBuf[0] = VAL_TRUE;
      nret = nr + 1;
      return VAL_TRUE;
    } else {
      directFromPcall = false;
      setRet2(VAL_FALSE, errVal);
      return VAL_FALSE;
    }
  }

  case CF_XPCALL: {
    if (nargs < 2)
      raiseError("bad argument #2 to 'xpcall' (value expected)");
    u64 roots[2] = {args[0], args[1]};
    VmGcFrame gf{gcTop, roots, 2};
    gcTop = &gf;
    ErrFrame ef;
    initErrFrame(ef);
    ef.errHandler = roots[1];
    if (setjmp(ef.env) == 0) {
      std::vector<u64> cargs(nargs > 2 ? nargs - 2 : 0);
      for (u64 i = 2; i < nargs; i++)
        cargs[i - 2] = args[i];
      u64 first = call(roots[0], cargs.data(), cargs.size(), MULTRET);
      errTop = ef.prev;
      gcTop = gf.prev;
      u32 nr = nret;
      ensureRet(nr + 1);
      for (u32 i = nr; i > 0; i--)
        retBuf[i] = (i == 1 && nr >= 1) ? first : retBuf[i - 1];
      retBuf[0] = VAL_TRUE;
      nret = nr + 1;
      return VAL_TRUE;
    } else {
      gcTop = gf.prev;
      setRet2(VAL_FALSE, errVal);
      return VAL_FALSE;
    }
  }

  case CF_LOAD: {
    u64 chunk = arg(0);
    std::string src;
    std::string name;
    if (isStr(chunk) || isNum(chunk)) {
      src = isStr(chunk) ? asStr(chunk)->s : toString(chunk);
      name = (nargs >= 2 && !isNil(args[1])) ? strArg(1) : src;
    } else if (isFunc(chunk) || isCFunc(chunk) || isCClosure(chunk) || isTbl(chunk)) {
      name = (nargs >= 2 && !isNil(args[1])) ? strArg(1) : "=(load)";
      u64 reader = chunk;
      VmGcFrame gf{gcTop, &reader, 1};
      gcTop = &gf;
      ErrFrame ef;
      initErrFrame(ef);
      if (setjmp(ef.env) == 0) {
        for (;;) {
          u64 piece = call(reader, nullptr, 0, 1);
          if (isNil(piece))
            break;
          if (isStr(piece)) {
            const std::string& ps = asStr(piece)->s;
            if (ps.empty())
              break;
            src += ps;
          } else if (isNum(piece)) {
            src += toString(piece);
          } else {
            errTop = ef.prev;
            gcTop = gf.prev;
            setRet2(TAG_NIL, valStr(makeStr("reader function must return a string")));
            return TAG_NIL;
          }
        }
        errTop = ef.prev;
        gcTop = gf.prev;
      } else {
        gcTop = gf.prev;
        setRet2(TAG_NIL, errVal);
        return TAG_NIL;
      }
    } else {
      raiseError("bad argument #1 to 'load' (string or function expected, got " + typeNameOf(chunk) + ")");
    }
    bool isBin = (!src.empty() && src[0] == '\x1b');
    if (nargs >= 3 && !isNil(args[2])) {
      std::string mode = strArg(2);
      if (isBin && mode.find('b') == std::string::npos) {
        setRet2(TAG_NIL, valStr(makeStr("attempt to load a binary chunk (mode is '" + mode + "')")));
        return TAG_NIL;
      }
      if (!isBin && mode.find('t') == std::string::npos) {
        setRet2(TAG_NIL, valStr(makeStr("attempt to load a text chunk (mode is '" + mode + "')")));
        return TAG_NIL;
      }
    }
    std::string err;
    LuaProto* fn = isBin ? undumpProto(src, err) : compileStringChunk(src, name, err);
    if (!fn) {
      setRet2(TAG_NIL, valStr(makeStr(err)));
      return TAG_NIL;
    }
    LuaClosure* cl = makeClosure(fn);
    if (nargs >= 4) {
      if (isTbl(args[3])) {
        LuaTable* env = asTbl(args[3]);
        cl->env = (env == globalTbl) ? nullptr : env;
        if (cl->env) {
          fn->hasCustomEnv = true;
          fn->jitEntry = nullptr;
        }
      }
    }
    u64 r = valClosure(cl);
    setRet(r);
    return r;
  }

  case CF_LOADSTRING: {
    std::string src = strArg(0);
    std::string name = (nargs >= 2 && !isNil(args[1])) ? strArg(1) : src;
    bool isBin = (!src.empty() && src[0] == '\x1b');
    std::string err;
    LuaProto* fn = isBin ? undumpProto(src, err) : compileStringChunk(src, name, err);
    if (!fn) {
      setRet2(TAG_NIL, valStr(makeStr(err)));
      return TAG_NIL;
    }
    u64 r = valClosure(makeClosure(fn));
    setRet(r);
    return r;
  }

  case CF_LOADFILE: {
    std::string src, name;
    if (nargs >= 1 && !isNil(args[0])) {
      std::string path = strArg(0);
      name = "@" + path;
      FILE* fp = std::fopen(path.c_str(), "rb");
      if (!fp) {
        std::string msg = "cannot open " + path + ": " + std::strerror(errno);
        setRet2(TAG_NIL, valStr(makeStr(msg)));
        return TAG_NIL;
      }
      char chunk[4096];
      for (;;) {
        size_t got = std::fread(chunk, 1, sizeof(chunk), fp);
        if (got > 0)
          src.append(chunk, got);
        if (got < sizeof(chunk))
          break;
      }
      std::fclose(fp);
    } else {
      name = "=stdin";
      char chunk[4096];
      for (;;) {
        size_t got = std::fread(chunk, 1, sizeof(chunk), stdin);
        if (got > 0)
          src.append(chunk, got);
        if (got < sizeof(chunk))
          break;
      }
    }
    bool isBin = (!src.empty() && src[0] == '\x1b');
    if (nargs >= 2 && !isNil(args[1])) {
      std::string mode = strArg(1);
      if (isBin && mode.find('b') == std::string::npos) {
        setRet2(TAG_NIL, valStr(makeStr("attempt to load a binary chunk (mode is '" + mode + "')")));
        return TAG_NIL;
      }
      if (!isBin && mode.find('t') == std::string::npos) {
        setRet2(TAG_NIL, valStr(makeStr("attempt to load a text chunk (mode is '" + mode + "')")));
        return TAG_NIL;
      }
    }
    std::string err;
    LuaProto* fn = isBin ? undumpProto(src, err) : compileStringChunk(src, name, err);
    if (!fn) {
      setRet2(TAG_NIL, valStr(makeStr(err)));
      return TAG_NIL;
    }
    LuaClosure* cl = makeClosure(fn);
    if (nargs >= 3 && isTbl(args[2])) {
      LuaTable* env = asTbl(args[2]);
      cl->env = (env == globalTbl) ? nullptr : env;
      if (cl->env) {
        fn->hasCustomEnv = true;
        fn->jitEntry = nullptr;
      }
    }
    u64 r = valClosure(cl);
    setRet(r);
    return r;
  }

  case CF_DOFILE: {
    u64 loaded = callCFunc(CF_LOADFILE, args, nargs);
    if (isNil(loaded))
      raiseError(nret >= 2 ? retBuf[1] : valStr(makeStr("dofile failed")));
    return call(loaded, nullptr, 0, MULTRET);
  }

  case CF_PKG_SEARCHPATH: {
    std::string name = strArg(0);
    std::string path = strArg(1);
    std::string sep = (nargs >= 3 && !isNil(args[2])) ? strArg(2) : ".";
    std::string rep = (nargs >= 4 && !isNil(args[3])) ? strArg(3) : "/";
    std::string modPath;
    if (!sep.empty()) {
      size_t pos = 0;
      while (pos < name.size()) {
        size_t hit = name.find(sep, pos);
        if (hit == std::string::npos) {
          modPath += name.substr(pos);
          break;
        }
        modPath += name.substr(pos, hit - pos);
        modPath += rep;
        pos = hit + sep.size();
      }
    } else {
      modPath = name;
    }
    std::string tried;
    size_t pos = 0;
    while (pos <= path.size()) {
      size_t semi = path.find(';', pos);
      std::string tmpl = (semi == std::string::npos) ? path.substr(pos) : path.substr(pos, semi - pos);
      std::string fname;
      for (char c : tmpl)
        if (c == '?')
          fname += modPath;
        else
          fname.push_back(c);
      if (!fname.empty()) {
        if (FILE* fp = std::fopen(fname.c_str(), "r")) {
          std::fclose(fp);
          u64 r = valStr(makeStr(fname));
          setRet(r);
          return r;
        }
        tried += "\n\tno file '" + fname + "'";
      }
      if (semi == std::string::npos)
        break;
      pos = semi + 1;
    }
    setRet2(TAG_NIL, valStr(makeStr(tried)));
    return TAG_NIL;
  }

  case CF_PKG_SEARCH_PRELOAD: {
    std::string modname = strArg(0);
    LuaString* ms = makeStr(modname);
    u64 loader = rawGetStr(packagePreload, ms);
    if (!isNil(loader)) {
      setRet2(loader, valStr(makeStr(":preload:")));
      return loader;
    }
    u64 msg = valStr(makeStr("\n\tno field package.preload['" + modname + "']"));
    setRet(msg);
    return msg;
  }

  case CF_PKG_SEARCH_LUA: {
    std::string modname = strArg(0);
    u64 pathVal = rawGetStr(packageTbl, makeStr("path"));
    if (!isStr(pathVal)) {
      u64 msg = valStr(makeStr("\n\t'package.path' must be a string"));
      setRet(msg);
      return msg;
    }
    u64 spArgs[2] = {valStr(makeStr(modname)), pathVal};
    u64 fnameVal = callCFunc(CF_PKG_SEARCHPATH, spArgs, 2);
    if (isNil(fnameVal)) {
      u64 msg = nret >= 2 ? retBuf[1] : valStr(makeStr(""));
      setRet(msg);
      return msg;
    }
    std::string fname = asStr(fnameVal)->s;
    FILE* fp = std::fopen(fname.c_str(), "rb");
    if (!fp)
      raiseError("cannot open '" + fname + "'");
    std::string src;
    char chunk[4096];
    for (;;) {
      size_t got = std::fread(chunk, 1, sizeof(chunk), fp);
      if (got > 0)
        src.append(chunk, got);
      if (got < sizeof(chunk))
        break;
    }
    std::fclose(fp);
    bool isBin = (!src.empty() && src[0] == '\x1b');
    std::string err;
    LuaProto* fn = isBin ? undumpProto(src, err) : compileStringChunk(src, "@" + fname, err);
    if (!fn)
      raiseError("error loading module '" + modname + "' from file '" + fname + "':\n\t" + err);
    u64 clv = valClosure(makeClosure(fn));
    setRet2(clv, fnameVal);
    return clv;
  }

  case CF_PKG_SEARCH_CROOT: {
    std::string name = strArg(0);
    size_t dot = name.find('.');
    if (dot == std::string::npos) {
      setRet(TAG_NIL);
      return TAG_NIL;
    }
    std::string root = name.substr(0, dot);
    u64 cpathv = rawGetStr(packageTbl, makeStr("cpath"));
    if (!isStr(cpathv)) {
      setRet(valStr(makeStr("\n\t'package.cpath' must be a string")));
      return retBuf[0];
    }
    u64 spArgs[2] = {valStr(makeStr(root)), cpathv};
    u64 found = callCFunc(CF_PKG_SEARCHPATH, spArgs, 2);
    if (isNil(found)) {
      u64 err = (nret >= 2) ? retBuf[1] : valStr(makeStr(""));
      setRet(err);
      return err;
    }
    std::string sym = "luaopen_";
    for (char c : name)
      sym.push_back(c == '.' ? '_' : c);
    u64 llArgs[2] = {found, valStr(makeStr(sym))};
    u64 fn = callCFunc(CF_PKG_LOADLIB, llArgs, 2);
    if (!isNil(fn)) {
      setRet2(fn, found);
      return fn;
    }
    u64 err = valStr(makeStr("\n\tno module '" + name + "' in file '" + asStr(found)->s + "'"));
    setRet(err);
    return err;
  }

  case CF_PKG_SEEALL: {
    u64 mv = arg(0);
    if (!isTbl(mv))
      raiseError("bad argument #1 to 'seeall' (table expected)");
    LuaTable* m = asTbl(mv);
    LuaTable* mt = m->metatable;
    if (!mt) {
      mt = makeTable();
      m->metatable = mt;
      m->flags |= TF_HAS_META;
      anyTblMeta = true;
      m->shapeId = transitionMeta(m->shapeId, mt);
      protoEpoch++;
    }
    rawSetStr(mt, sIdx, valTbl(globalTbl));
    nret = 0;
    return TAG_NIL;
  }

  case CF_PRELOAD_BUF: {
    u64 r = valTbl(bufModTbl);
    setRet(r);
    return r;
  }
  case CF_PRELOAD_TBL_CLEAR: {
    u64 r = valCFunc(CF_TBL_CLEAR);
    setRet(r);
    return r;
  }
  case CF_PRELOAD_TBL_ISEMPTY: {
    u64 r = valCFunc(CF_TBL_ISEMPTY);
    setRet(r);
    return r;
  }
  case CF_PRELOAD_TBL_NKEYS: {
    u64 r = valCFunc(CF_TBL_NKEYS);
    setRet(r);
    return r;
  }

  case CF_GCINFO: {
    u64 r = valNum(std::floor((double)gcTotalBytes() / 1024.0));
    setRet(r);
    return r;
  }

  case CF_MODULE: {
    std::string modname = strArg(0);
    u64 mv = rawGetStr(packageLoaded, makeStr(modname));
    if (!isTbl(mv)) {
      LuaTable* t = makeTable();
      mv = valTbl(t);
      rawSetStr(packageLoaded, makeStr(modname), mv);
      rawSetStr(t, makeStr("_NAME"), valStr(makeStr(modname)));
      rawSetStr(t, makeStr("_M"), mv);
      size_t dot = modname.rfind('.');
      std::string pkg = (dot == std::string::npos) ? "" : modname.substr(0, dot + 1);
      rawSetStr(t, makeStr("_PACKAGE"), valStr(makeStr(pkg)));
      rawSetStr(globalTbl, makeStr(modname), mv);
    }
    for (u64 i = 1; i < nargs; i++) {
      u64 a = mv;
      call(args[i], &a, 1, 0);
    }
    LuaClosure* caller = nullptr;
    if (!threadStack.empty() && !threadStack.back()->frames.empty())
      caller = threadStack.back()->frames.back().cl;
    else if (!interpStack.empty())
      caller = interpStack.back().cl;
    if (caller) {
      caller->env = asTbl(mv);
      caller->proto->hasCustomEnv = true;
      caller->proto->jitEntry = nullptr;
    }
    nret = 0;
    return TAG_NIL;
  }

  case CF_PKG_LOADLIB: {
    std::string path = strArg(0), init = strArg(1);
#ifndef RIVR_NO_DLOPEN
    if (init == "*") {
      void* h = ::dlopen(path.c_str(), RTLD_NOW | RTLD_GLOBAL);
      if (!h) {
        const char* e = ::dlerror();
        ensureRet(3);
        retBuf[0] = TAG_NIL;
        retBuf[1] = valStr(makeStr(e ? e : "dlopen failed"));
        retBuf[2] = valStr(makeStr("open"));
        nret = 3;
        return TAG_NIL;
      }
      ffiDlHandles.push_back(h);
      setRet(VAL_TRUE);
      return VAL_TRUE;
    }
    void* h = ::dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!h) {
      const char* e = ::dlerror();
      ensureRet(3);
      retBuf[0] = TAG_NIL;
      retBuf[1] = valStr(makeStr(e ? e : "dlopen failed"));
      retBuf[2] = valStr(makeStr("open"));
      nret = 3;
      return TAG_NIL;
    }
    ffiDlHandles.push_back(h);
    void* sym = ::dlsym(h, init.c_str());
    if (!sym) {
      const char* e = ::dlerror();
      ensureRet(3);
      retBuf[0] = TAG_NIL;
      retBuf[1] = valStr(makeStr(e ? e : "symbol not found"));
      retBuf[2] = valStr(makeStr("init"));
      nret = 3;
      return TAG_NIL;
    }
    u64 fnv = valCClosure(makeCClosure((lua_CFunction)sym));
    setRet(fnv);
    return fnv;
#else
    (void)path;
    (void)init;
    ensureRet(3);
    retBuf[0] = TAG_NIL;
    retBuf[1] = valStr(makeStr("dynamic libraries not enabled"));
    retBuf[2] = valStr(makeStr("absent"));
    nret = 3;
    return TAG_NIL;
#endif
  }

  case CF_PKG_SEARCH_C: {
    std::string modname = strArg(0);
    u64 cpathVal = rawGetStr(packageTbl, makeStr("cpath"));
    if (!isStr(cpathVal)) {
      u64 msg = valStr(makeStr("\n\t'package.cpath' must be a string"));
      setRet(msg);
      return msg;
    }
    u64 spArgs[2] = {valStr(makeStr(modname)), cpathVal};
    u64 fnameVal = callCFunc(CF_PKG_SEARCHPATH, spArgs, 2);
    if (isNil(fnameVal)) {
      u64 msg = nret >= 2 ? retBuf[1] : valStr(makeStr(""));
      setRet(msg);
      return msg;
    }
    std::string sym = "luaopen_";
    size_t dash = modname.find('-');
    std::string base = dash == std::string::npos ? modname : modname.substr(dash + 1);
    for (char c : base)
      sym.push_back(c == '.' ? '_' : c);
    u64 llArgs[2] = {fnameVal, valStr(makeStr(sym))};
    u64 fn = callCFunc(CF_PKG_LOADLIB, llArgs, 2);
    if (isNil(fn))
      raiseError("error loading module '" + modname + "' from file '" + asStr(fnameVal)->s + "':\n\t" +
                 (nret >= 2 ? toString(retBuf[1]) : std::string("loadlib failed")));
    setRet2(fn, fnameVal);
    return fn;
  }

  case CF_REQUIRE: {
    std::string modname = strArg(0);
    LuaString* ms = makeStr(modname);
    u64 existing = rawGetStr(packageLoaded, ms);
    if (isTruthy(existing)) {
      setRet(existing);
      return existing;
    }
    u64 searchersVal = rawGetStr(packageTbl, makeStr("searchers"));
    if (!isTbl(searchersVal))
      searchersVal = rawGetStr(packageTbl, makeStr("loaders"));
    if (!isTbl(searchersVal))
      raiseError("'package.searchers' must be a table");
    LuaTable* stbl = asTbl(searchersVal);
    std::string tried;
    u64 loader = TAG_NIL, extra = TAG_NIL;
    for (i64 i = 1;; i++) {
      u64 searcher = rawGet(stbl, valNum((double)i));
      if (isNil(searcher))
        break;
      u64 sa[1] = {valStr(ms)};
      u64 res = call(searcher, sa, 1, 2);
      if (isFunc(res) || isCFunc(res) || isCClosure(res)) {
        loader = res;
        extra = nret >= 2 ? retBuf[1] : TAG_NIL;
        break;
      }
      if (isStr(res))
        tried += asStr(res)->s;
    }
    if (isNil(loader))
      raiseError("module '" + modname + "' not found:" + tried);
    u64 ma[2] = {valStr(ms), extra};
    u64 res = call(loader, ma, isNil(extra) ? 1 : 2, 1);
    if (!isNil(res))
      rawSetStr(packageLoaded, ms, res);
    else if (isNil(rawGetStr(packageLoaded, ms)))
      rawSetStr(packageLoaded, ms, VAL_TRUE);
    u64 fin = rawGetStr(packageLoaded, ms);
    setRet2(fin, extra);
    nret = isNil(extra) ? 1 : 2;
    return fin;
  }

  case CF_GETFENV: {
    u64 f = (nargs >= 1 && !isNil(args[0])) ? args[0] : valNum(1.0);
    if (isFunc(f)) {
      LuaClosure* cl = asClosure(f);
      u64 r = valTbl(cl->env ? cl->env : globalTbl);
      setRet(r);
      return r;
    }
    if (isCFunc(f) || isCClosure(f)) {
      LuaTable* env = (isCClosure(f) && asCClosure(f)->env) ? asCClosure(f)->env : globalTbl;
      u64 r = valTbl(env);
      setRet(r);
      return r;
    }
    double ld = 0;
    if (!toNumberVal(f, ld) || ld < 0)
      raiseError("bad argument #1 to 'getfenv' (level must be non-negative)");
    int level = (int)ld;
    if (level == 0) {
      LuaTable* env = (!threadStack.empty() && threadStack.back()->env) ? threadStack.back()->env : globalTbl;
      u64 r = valTbl(env);
      setRet(r);
      return r;
    }
    LuaClosure* targetCl = nullptr;
    if (!threadStack.empty()) {
      const auto& frs = threadStack.back()->frames;
      if ((size_t)level <= frs.size())
        targetCl = frs[frs.size() - (size_t)level].cl;
    } else if ((size_t)level <= interpStack.size()) {
      targetCl = interpStack[interpStack.size() - (size_t)level].cl;
    }
    if (!targetCl)
      raiseError("bad argument #1 to 'getfenv' (invalid level)");
    u64 r = valTbl(targetCl->env ? targetCl->env : globalTbl);
    setRet(r);
    return r;
  }

  case CF_SETFENV: {
    if (nargs < 2 || !isTbl(args[1]))
      raiseError("bad argument #2 to 'setfenv' (table expected)");
    LuaTable* tbl = asTbl(args[1]);
    LuaTable* newEnv = (tbl == globalTbl) ? nullptr : tbl;
    u64 f = arg(0);
    if (isFunc(f)) {
      LuaClosure* cl = asClosure(f);
      cl->env = newEnv;
      if (newEnv) {
        cl->proto->hasCustomEnv = true;
        cl->proto->jitEntry = nullptr;
      }
      setRet(f);
      return f;
    }
    double ld = 0;
    if (!toNumberVal(f, ld) || ld < 0)
      raiseError("bad argument #1 to 'setfenv' (level must be non-negative)");
    int level = (int)ld;
    if (level == 0) {
      if (!threadStack.empty())
        threadStack.back()->env = newEnv;
      nret = 0;
      return TAG_NIL;
    }
    LuaClosure* targetCl = nullptr;
    if (!threadStack.empty()) {
      const auto& frs = threadStack.back()->frames;
      if ((size_t)level <= frs.size())
        targetCl = frs[frs.size() - (size_t)level].cl;
    } else if ((size_t)level <= interpStack.size()) {
      targetCl = interpStack[interpStack.size() - (size_t)level].cl;
    }
    if (!targetCl)
      raiseError("bad argument #1 to 'setfenv' (invalid level)");
    targetCl->env = newEnv;
    if (newEnv) {
      targetCl->proto->hasCustomEnv = true;
      targetCl->proto->jitEntry = nullptr;
    }
    u64 r = valClosure(targetCl);
    setRet(r);
    return r;
  }

  case CF_COLLECTGARBAGE: {
    std::string opt = (nargs >= 1 && !isNil(args[0])) ? strArg(0) : "collect";
    if (opt == "collect") {
      runGC();
      setRet(valNum(0.0));
      return valNum(0.0);
    }
    if (opt == "step") {
      i64 stepKb = (nargs >= 2 && !isNil(args[1])) ? (i64)numArg(1) : 0;
      size_t heapBytes = gcTotalBytes();
      size_t cycleBytes = std::max<size_t>(4096, heapBytes);
      size_t work = (stepKb <= 0)
                        ? (size_t)std::max<u64>(1024, (u64)gcStepMul * 32)
                        : (size_t)(((u64)stepKb * 1024ull * (u64)std::max<u32>(1, gcStepMul)) / 100ull);
      gcStepWork += work;
      if (gcStepWork >= cycleBytes) {
        gcStepWork = 0;
        runGC();
        setRet(VAL_TRUE);
        return VAL_TRUE;
      }
      setRet(VAL_FALSE);
      return VAL_FALSE;
    }
    if (opt == "count") {
      double kb = (double)gcTotalBytes() / 1024.0;
      u64 r = valNum(kb);
      setRet(r);
      return r;
    }
    if (opt == "stop") {
      gcStopped = true;
      setRet(valNum(0.0));
      return valNum(0.0);
    }
    if (opt == "restart") {
      gcStopped = false;
      setRet(valNum(0.0));
      return valNum(0.0);
    }
    if (opt == "setpause") {
      u32 old = gcPause;
      if (nargs >= 2 && !isNil(args[1])) {
        int np = (int)numArg(1);
        gcPause = (u32)std::max(100, np);
        size_t minThresh = gcPause < 200 ? 4096 : 262144;
        size_t padThresh = gcPause < 200 ? 4096 : 131072;
        gcThreshold = std::max<size_t>(minThresh, (gcLive() * (size_t)gcPause) / 50 + padThresh);
      }
      u64 r = valNum((double)old);
      setRet(r);
      return r;
    }
    if (opt == "setstepmul") {
      u32 old = gcStepMul;
      if (nargs >= 2 && !isNil(args[1])) {
        int ns = (int)numArg(1);
        gcStepMul = (u32)std::max(1, ns);
      }
      u64 r = valNum((double)old);
      setRet(r);
      return r;
    }
    if (opt == "isrunning") {
      u64 r = valBool(!gcStopped);
      setRet(r);
      return r;
    }
    if (opt == "incremental" || opt == "generational") {
      u64 r = valStr(makeStr("incremental"));
      setRet(r);
      return r;
    }
    raiseError("bad argument #1 to 'collectgarbage' (invalid option '" + opt + "')");
  }

  case CF_WARN: {
    if (nargs == 0)
      raiseError("bad argument #1 to 'warn' (string expected)");
    std::string msg;
    for (u64 i = 0; i < nargs; i++)
      msg += strArg(i);
    if (nargs == 1 && !msg.empty() && msg[0] == '@') {
      if (msg == "@on")
        warnOn = true;
      else if (msg == "@off")
        warnOn = false;
    } else if (warnOn && !silentPrint) {
      std::fprintf(stderr, "Lua warning: %s\n", msg.c_str());
    }
    nret = 0;
    return TAG_NIL;
  }

  // ── coroutine ─────────────────────────────────────────────────────────────
  case CF_CORO_CREATE: {
    u64 fn = arg(0);
    if (!isFunc(fn))
      raiseError("bad argument #1 to 'create' (Lua function expected)");
    u64 r = valThread(makeThread(asClosure(fn)));
    setRet(r);
    return r;
  }

  case CF_CORO_RESUME: {
    u64 tv = arg(0);
    if (!isThread(tv))
      raiseError("bad argument #1 to 'resume' (coroutine expected)");
    LuaThread* th = asThread(tv);
    bool ok = resumeThread(th, nargs > 1 ? args + 1 : nullptr, nargs > 1 ? nargs - 1 : 0);
    u32 nr = nret;
    ensureRet(nr + 1);
    for (u32 i = nr; i > 0; i--)
      retBuf[i] = retBuf[i - 1];
    retBuf[0] = valBool(ok);
    nret = nr + 1;
    return retBuf[0];
  }

  case CF_CORO_YIELD:
    if (threadStack.empty())
      raiseError("attempt to yield from outside a coroutine");
    raiseError("attempt to yield across metamethod/C-call boundary");

  case CF_CORO_STATUS: {
    u64 tv = arg(0);
    if (!isThread(tv))
      raiseError("bad argument #1 to 'status' (coroutine expected)");
    LuaThread* th = asThread(tv);
    const char* s = th->status == CORO_SUSPENDED ? "suspended"
                    : th->status == CORO_RUNNING ? "running"
                    : th->status == CORO_NORMAL  ? "normal"
                                                 : "dead";
    u64 r = valStr(makeStr(s));
    setRet(r);
    return r;
  }

  case CF_CORO_WRAP: {
    u64 fn = arg(0);
    if (!isFunc(fn))
      raiseError("bad argument #1 to 'wrap' (Lua function expected)");
    LuaThread* th = makeThread(asClosure(fn));
    u64 roots[2] = {valThread(th), TAG_NIL};
    VmGcFrame gf{gcTop, roots, 2};
    gcTop = &gf;
    LuaClosure* wcl = makeClosure(wrapProto);
    roots[1] = valClosure(wcl);
    wcl->upvals[0] = makeClosedUpval(roots[0]);
    gcTop = gf.prev;
    u64 r = roots[1];
    setRet(r);
    return r;
  }

  case CF_CORO_WRAP_RESUME: {
    if (!nargs || !isThread(args[0]))
      raiseError("coroutine expected");
    LuaThread* th = asThread(args[0]);
    bool ok = resumeThread(th, nargs > 1 ? args + 1 : nullptr, nargs > 1 ? nargs - 1 : 0);
    if (!ok)
      raiseError(nret > 0 ? retBuf[0] : valStr(makeStr("coroutine error")));
    return nret > 0 ? retBuf[0] : TAG_NIL;
  }

  case CF_CORO_RUNNING: {
    bool isMain = threadStack.empty();
    u64 r = isMain ? TAG_NIL : valThread(threadStack.back());
    setRet2(r, valBool(isMain));
    return r;
  }

  case CF_CORO_ISYIELDABLE: {
    bool y = false;
    if (nargs >= 1 && !isNil(args[0])) {
      if (!isThread(args[0]))
        raiseError("bad argument #1 to 'isyieldable' (thread expected)");
      y = asThread(args[0])->nonYieldableDepth == 0;
    } else {
      y = !threadStack.empty() && threadStack.back()->nonYieldableDepth == 0;
    }
    u64 r = valBool(y);
    setRet(r);
    return r;
  }

  case CF_CORO_CLOSE: {
    u64 tv = arg(0);
    if (!isThread(tv))
      raiseError("bad argument #1 to 'close' (thread expected)");
    LuaThread* th = asThread(tv);
    if (th->status == CORO_RUNNING)
      raiseError("cannot close a running coroutine");
    if (th->status == CORO_NORMAL)
      raiseError("cannot close a normal coroutine");
    if (th->status == CORO_DEAD) {
      if (th->hasDeadErr) {
        u64 e = th->deadErr;
        th->hasDeadErr = false;
        th->deadErr = TAG_NIL;
        setRet2(VAL_FALSE, e);
        return VAL_FALSE;
      }
      setRet(VAL_TRUE);
      return VAL_TRUE;
    }
    // CORO_SUSPENDED: close all <close> variables and upvalues, mark dead
    ErrFrame ef;
    initErrFrame(ef);
    if (setjmp(ef.env) == 0) {
      closeTBCLevel(th, 0, false);
      errTop = ef.prev;
      closeUpvalsIn(th->openUpvals, th->vstack.data());
      th->frames.clear();
      th->vtop = 0;
      th->status = CORO_DEAD;
      setRet(VAL_TRUE);
      return VAL_TRUE;
    } else {
      closeTBCLevel(th, 0, true);
      closeUpvalsIn(th->openUpvals, th->vstack.data());
      th->frames.clear();
      th->vtop = 0;
      th->status = CORO_DEAD;
      setRet2(VAL_FALSE, errVal);
      return VAL_FALSE;
    }
  }

  case CF_NEXT: {
    u64 tv = arg(0);
    if (!isTbl(tv))
      raiseError("bad argument #1 to 'next' (table expected)");
    LuaTable* t = asTbl(tv);
    u64 k = arg(1);
    auto finishNext = [&](u64 rk, u64 rv) -> u64 {
      setRet2(rk, rv);
      return rk;
    };
    auto fromExtra = [&](auto it) -> u64 {
      if (t->extra && it != t->extra->map.end()) {
        t->extra->iterKey = it->first;
        t->extra->iterNext = std::next(it);
        t->extra->iterValid = true;
        return finishNext(it->first, it->second);
      }
      if (t->extra)
        t->extra->iterValid = false;
      setRet(TAG_NIL);
      return TAG_NIL;
    };
    auto fromSlots = [&](u32 start) -> u64 {
      if (t->slots && t->shapeId != SHAPE_DICT) {
        const Shape& sh = shapes[t->shapeId];
        for (u32 i = start; i < sh.nslots; i++)
          if (t->slots[i] != TAG_NIL)
            return finishNext(valStr(propStrs[sh.slotProp[i]]), t->slots[i]);
      }
      return t->extra ? fromExtra(t->extra->map.begin()) : (setRet(TAG_NIL), TAG_NIL);
    };
    auto fromGlobal = [&](size_t start) -> u64 {
      if (t->flags & TF_GLOBAL) {
        for (size_t i = start; i < globalVals.size(); i++)
          if (globalVals[i] != TAG_NIL)
            return finishNext(valStr(globalNames[i]), globalVals[i]);
      }
      return fromSlots(0);
    };
    auto fromArr = [&](u32 start) -> u64 {
      if (t->flags & TF_NUM_MODE) {
        if (start < t->arrLen)
          return finishNext(valNum((double)(start + 1)), valNum(t->numArr[start]));
      } else if (t->flags & TF_INT_MODE) {
        if (start < t->arrLen)
          return finishNext(valNum((double)(start + 1)), valNum((double)t->intArr[start]));
      } else if (t->flags & TF_BOOL_MODE) {
        for (u32 i = start; i < t->arrLen; i++)
          if (t->boolArr[i] != 0)
            return finishNext(valNum((double)(i + 1)), t->boolArr[i] == 1 ? VAL_FALSE : VAL_TRUE);
      } else if (t->boxArr) {
        for (u32 i = start; i < t->arrLen; i++)
          if (t->boxArr[i] != TAG_NIL)
            return finishNext(valNum((double)(i + 1)), t->boxArr[i]);
      }
      return fromGlobal(0);
    };

    if (isNil(k))
      return fromArr(0);
    if (isNum(k)) {
      double d = asNum(k);
      i64 idx = (i64)d;
      if ((double)idx == d && idx >= 1 && idx <= (i64)t->arrLen)
        return fromArr((u32)idx);
    } else if (isStr(k)) {
      LuaString* ls = asStr(k);
      if (t->flags & TF_GLOBAL) {
        auto it = globalIdx.find(ls->s);
        if (it != globalIdx.end())
          return fromGlobal((size_t)it->second + 1);
      } else if (t->slots && t->shapeId != SHAPE_DICT && ls->propId) {
        auto it = shapes[t->shapeId].propSlot.find(ls->propId);
        if (it != shapes[t->shapeId].propSlot.end())
          return fromSlots(it->second + 1);
      }
    }
    if (t->extra) {
      u64 ck = canonKey(k);
      if (t->extra->iterValid && t->extra->iterKey == ck)
        return fromExtra(t->extra->iterNext);
      auto it = t->extra->map.find(ck);
      if (it != t->extra->map.end())
        return fromExtra(std::next(it));
    }
    raiseError("invalid key to 'next'");
  }

  case CF_PAIRS: {
    u64 t = arg(0);
    u64 mm = getMetaEvent(t, sPairs);
    if (mm != TAG_NIL) {
      u64 a[1] = {t};
      u64 first = call(mm, a, 1, MULTRET);
      if (nret < 3) {
        ensureRet(3);
        for (u32 i = nret; i < 3; i++)
          retBuf[i] = TAG_NIL;
        nret = 3;
      }
      return first;
    }
    ensureRet(3);
    retBuf[0] = valCFunc(CF_NEXT);
    retBuf[1] = t;
    retBuf[2] = TAG_NIL;
    nret = 3;
    return retBuf[0];
  }

  case CF_IPAIRS: {
    u64 t = arg(0);
    u64 mm = getMetaEvent(t, sIpairs);
    if (mm != TAG_NIL) {
      u64 a[1] = {t};
      u64 first = call(mm, a, 1, MULTRET);
      if (nret < 3) {
        ensureRet(3);
        for (u32 i = nret; i < 3; i++)
          retBuf[i] = TAG_NIL;
        nret = 3;
      }
      return first;
    }
    ensureRet(3);
    retBuf[0] = valCFunc(CF_IPAIRS_ITER);
    retBuf[1] = t;
    retBuf[2] = valNum(0.0);
    nret = 3;
    return retBuf[0];
  }

  case CF_IPAIRS_ITER: {
    u64 t = arg(0);
    i64 i = (i64)numArg(1) + 1;
    u64 v = (isTbl(t) && !(asTbl(t)->flags & TF_HAS_META)) ? rawGet(asTbl(t), valNum((double)i))
                                                           : getTable(t, valNum((double)i));
    if (isNil(v)) {
      setRet(TAG_NIL);
      return TAG_NIL;
    }
    setRet2(valNum((double)i), v);
    return valNum((double)i);
  }

  case CF_SELECT: {
    u64 idx = arg(0);
    if (isStr(idx) && asStr(idx)->s == "#") {
      u64 r = valNum((double)(nargs > 0 ? nargs - 1 : 0));
      setRet(r);
      return r;
    }
    i64 n = (i64)(nargs > 0 ? nargs - 1 : 0);
    i64 i = 0;
    if (!dblToInt64(numArg(0), i))
      raiseError("bad argument #1 to 'select' (number has no integer representation)");
    if (i < 0)
      i = n + i + 1;
    if (i < 1)
      raiseError("bad argument #1 to 'select' (index out of range)");
    if (i > n) {
      nret = 0;
      return TAG_NIL;
    }
    u32 cnt = (u32)(n - i + 1);
    ensureRet(cnt);
    for (u32 k = 0; k < cnt; k++)
      retBuf[k] = args[(size_t)(i + k)];
    nret = cnt;
    return retBuf[0];
  }

  case CF_UNPACK:
  case CF_TBL_UNPACK: {
    u64 tv = arg(0);
    if (!isTbl(tv))
      raiseError("bad argument #1 to 'unpack' (table expected, got " + typeNameOf(tv) + ")");
    LuaTable* t = asTbl(tv);
    i64 i = nargs >= 2 && !isNil(args[1]) ? (i64)numArg(1) : 1;
    i64 j = nargs >= 3 && !isNil(args[2]) ? (i64)numArg(2)
            : (t->flags & TF_HAS_META)    ? (i64)asNum(doLen(tv))
                                          : rawTblLen(t);
    if (i > j) {
      nret = 0;
      return TAG_NIL;
    }
    if (j - i + 1 > 8000)
      raiseError("too many results to unpack");
    u32 cnt = (u32)(j - i + 1);
    ensureRet(cnt);
    bool hasMeta = (t->flags & TF_HAS_META) != 0;
    for (i64 k = i; k <= j; k++)
      retBuf[(size_t)(k - i)] = hasMeta ? getTable(tv, valNum((double)k)) : rawGet(t, valNum((double)k));
    nret = cnt;
    return retBuf[0];
  }

  case CF_RAWGET: {
    u64 tv = arg(0);
    if (!isTbl(tv))
      raiseError("bad argument #1 to 'rawget' (table expected)");
    if (nargs < 2)
      raiseError("bad argument #2 to 'rawget' (value expected)");
    u64 r = rawGet(asTbl(tv), args[1]);
    setRet(r);
    return r;
  }

  case CF_RAWSET: {
    u64 tv = arg(0);
    if (!isTbl(tv))
      raiseError("bad argument #1 to 'rawset' (table expected)");
    if (nargs < 3)
      raiseError("bad argument #3 to 'rawset' (value expected)");
    rawSet(asTbl(tv), args[1], args[2]);
    setRet(tv);
    return tv;
  }

  case CF_RAWEQUAL: {
    if (nargs < 2)
      raiseError("bad argument #2 to 'rawequal' (value expected)");
    u64 r = valBool(rawLuaEq(args[0], args[1]));
    setRet(r);
    return r;
  }

  case CF_RAWLEN: {
    u64 v = arg(0);
    if (isStr(v)) {
      u64 r = valNum((double)asStr(v)->s.size());
      setRet(r);
      return r;
    }
    if (isTbl(v)) {
      u64 r = valNum((double)rawTblLen(asTbl(v)));
      setRet(r);
      return r;
    }
    raiseError("bad argument #1 to 'rawlen' (table or string expected, got " + typeNameOf(v) + ")");
  }

  case CF_SETMETATABLE: {
    u64 tv = arg(0), mv = arg(1);
    if (!isTbl(tv))
      raiseError("bad argument #1 to 'setmetatable' (table expected, got " + typeNameOf(tv) + ")");
    LuaTable* t = asTbl(tv);
    if (t->metatable && rawGetStr(t->metatable, sMetatable) != TAG_NIL)
      raiseError("cannot change a protected metatable");
    if (isNil(mv)) {
      t->metatable = nullptr;
      t->flags &= ~TF_HAS_META;
      t->shapeId = transitionMeta(t->shapeId, nullptr);
      if (t->flags & TF_PROTO)
        protoEpoch++;
    } else if (isTbl(mv)) {
      LuaTable* mt = asTbl(mv);
      bool wasProto = (t->flags & TF_PROTO) != 0;
      bool mtNewProto = !(mt->flags & TF_PROTO);
      t->metatable = mt;
      t->flags |= TF_HAS_META;
      anyTblMeta = true;
      t->shapeId = transitionMeta(t->shapeId, mt);
      markProtoTable(mt);
      u64 idx = rawGetStr(mt, sIdx);
      if (isTbl(idx))
        markProtoTable(asTbl(idx));
      if (rawGetStr(mt, sAdd) != TAG_NIL || rawGetStr(mt, sSub) != TAG_NIL || rawGetStr(mt, sMul) != TAG_NIL ||
          rawGetStr(mt, sDiv) != TAG_NIL || rawGetStr(mt, sMod) != TAG_NIL || rawGetStr(mt, sPow) != TAG_NIL ||
          rawGetStr(mt, sUnm) != TAG_NIL || rawGetStr(mt, sIdiv) != TAG_NIL || rawGetStr(mt, sBand) != TAG_NIL ||
          rawGetStr(mt, sBor) != TAG_NIL || rawGetStr(mt, sBxor) != TAG_NIL || rawGetStr(mt, sBnot) != TAG_NIL ||
          rawGetStr(mt, sShl) != TAG_NIL || rawGetStr(mt, sShr) != TAG_NIL)
        anyArithMeta = true;
      if (rawGetStr(mt, sGc) != TAG_NIL && !(t->flags & TF_HAS_GC)) {
        t->flags |= TF_HAS_GC;
        gcFinList.push_back(t);
      }
      if (wasProto || mtNewProto)
        protoEpoch++;
    } else
      raiseError("bad argument #2 to 'setmetatable' (nil or table expected)");
    setRet(tv);
    return tv;
  }

  case CF_GETMETATABLE: {
    LuaTable* mt = getMetatable(arg(0));
    if (!mt) {
      setRet(TAG_NIL);
      return TAG_NIL;
    }
    u64 prot = rawGetStr(mt, sMetatable);
    u64 r = prot != TAG_NIL ? prot : valTbl(mt);
    setRet(r);
    return r;
  }

  case CF_NEWPROXY: {
    LuaUserdata* ud = allocUserdata(0);
    ud->flags |= 16u;  // created by newproxy
    if (nargs >= 1 && !isNil(args[0])) {
      if (isBool(args[0])) {
        if (isTruthy(args[0])) {
          LuaTable* mt = makeTable();
          markProtoTable(mt);
          ud->metatable = mt;
          anyArithMeta = true;
        }
      } else if (isUserdata(args[0]) && (asUserdata(args[0])->flags & 16u)) {
        ud->metatable = asUserdata(args[0])->metatable;
      } else {
        raiseError("bad argument #1 to 'newproxy' (boolean or proxy expected)");
      }
    }
    u64 r = valUserdata(ud);
    setRet(r);
    return r;
  }

  // ── math ──────────────────────────────────────────────────────────────────
  case CF_MATH_ABS: {
    u64 r = valNum(std::fabs(numArg(0)));
    setRet(r);
    return r;
  }
  case CF_MATH_ACOS: {
    u64 r = valNum(std::acos(numArg(0)));
    setRet(r);
    return r;
  }
  case CF_MATH_ASIN: {
    u64 r = valNum(std::asin(numArg(0)));
    setRet(r);
    return r;
  }
  case CF_MATH_ATAN: {
    double y = numArg(0);
    double r = (nargs >= 2 && !isNil(args[1])) ? std::atan2(y, numArg(1)) : std::atan(y);
    u64 rv = valNum(r);
    setRet(rv);
    return rv;
  }
  case CF_MATH_ATAN2: {
    u64 r = valNum(std::atan2(numArg(0), numArg(1)));
    setRet(r);
    return r;
  }
  case CF_MATH_CEIL: {
    u64 r = valNum(std::ceil(numArg(0)));
    setRet(r);
    return r;
  }
  case CF_MATH_COS: {
    u64 r = valNum(std::cos(numArg(0)));
    setRet(r);
    return r;
  }
  case CF_MATH_COSH: {
    u64 r = valNum(std::cosh(numArg(0)));
    setRet(r);
    return r;
  }
  case CF_MATH_DEG: {
    u64 r = valNum(numArg(0) * (180.0 / 3.14159265358979323846));
    setRet(r);
    return r;
  }
  case CF_MATH_EXP: {
    u64 r = valNum(std::exp(numArg(0)));
    setRet(r);
    return r;
  }
  case CF_MATH_FLOOR: {
    u64 r = valNum(std::floor(numArg(0)));
    setRet(r);
    return r;
  }
  case CF_MATH_FMOD: {
    u64 r = valNum(std::fmod(numArg(0), numArg(1)));
    setRet(r);
    return r;
  }
  case CF_MATH_FREXP: {
    int e = 0;
    double m = std::frexp(numArg(0), &e);
    setRet2(valNum(m), valNum((double)e));
    return valNum(m);
  }
  case CF_MATH_LDEXP: {
    u64 r = valNum(std::ldexp(numArg(0), (int)numArg(1)));
    setRet(r);
    return r;
  }
  case CF_MATH_LOG: {
    double x = numArg(0);
    double r = (nargs >= 2 && !isNil(args[1])) ? (std::log(x) / std::log(numArg(1))) : std::log(x);
    u64 rv = valNum(r);
    setRet(rv);
    return rv;
  }
  case CF_MATH_LOG10: {
    u64 r = valNum(std::log10(numArg(0)));
    setRet(r);
    return r;
  }
  case CF_MATH_MAX:
  case CF_MATH_MIN: {
    double r = numArg(0);
    for (u64 i = 1; i < nargs; i++) {
      double x = numArg(i);
      if (id == CF_MATH_MIN ? x < r : x > r)
        r = x;
    }
    u64 rv = valNum(r);
    setRet(rv);
    return rv;
  }
  case CF_MATH_MODF: {
    double ip = 0, fp = std::modf(numArg(0), &ip);
    setRet2(valNum(ip), valNum(fp));
    return valNum(ip);
  }
  case CF_MATH_POW: {
    u64 r = valNum(std::pow(numArg(0), numArg(1)));
    setRet(r);
    return r;
  }
  case CF_MATH_RAD: {
    u64 r = valNum(numArg(0) * (3.14159265358979323846 / 180.0));
    setRet(r);
    return r;
  }
  case CF_MATH_RANDOM: {
    auto projectRange = [&](u64 range) -> u64 {
      if (range == 0)
        return 0;
      u64 lim = range;
      // Unbiased rejection sampling over [0, range] (Lemire / Lua 5.4 style)
      u64 mask = lim;
      mask |= mask >> 1;
      mask |= mask >> 2;
      mask |= mask >> 4;
      mask |= mask >> 8;
      mask |= mask >> 16;
      mask |= mask >> 32;
      u64 x = 0;
      do {
        x = nextRand() & mask;
      } while (x > lim);
      return x;
    };
    if (nargs == 0) {
      double u = (double)(nextRand() >> 11) * (1.0 / 9007199254740992.0);
      u64 rv = valNum(u);
      setRet(rv);
      return rv;
    }
    i64 lo = 1, hi = 0;
    if (nargs == 1) {
      hi = (i64)numArg(0);
      if (hi == 0) {
        u64 rv = valNum((double)(i64)(nextRand() >> 11));
        setRet(rv);
        return rv;
      }
      if (hi < 1)
        raiseError("bad argument #1 to 'random' (interval is empty)");
    } else {
      lo = (i64)numArg(0);
      hi = (i64)numArg(1);
      if (lo > hi)
        raiseError("bad argument #1 to 'random' (interval is empty)");
    }
    u64 rv = valNum((double)(lo + (i64)projectRange((u64)(hi - lo))));
    setRet(rv);
    return rv;
  }
  case CF_MATH_RANDOMSEED: {
    u64 s1 = 0, s2 = 0;
    if (nargs == 0 || (isNil(args[0]) && (nargs < 2 || isNil(args[1])))) {
      s1 = (u64)std::time(nullptr) ^ ((u64)(uintptr_t)this >> 3);
      s2 = nextRand();
    } else {
      s1 = (u64)(i64)numArg(0);
      s2 = (nargs >= 2 && !isNil(args[1])) ? (u64)(i64)numArg(1) : 0ull;
    }
    seedRand(s1, s2);
    setRet2(valNum((double)(i64)s1), valNum((double)(i64)s2));
    return retBuf[0];
  }
  case CF_MATH_SIN: {
    u64 r = valNum(std::sin(numArg(0)));
    setRet(r);
    return r;
  }
  case CF_MATH_SINH: {
    u64 r = valNum(std::sinh(numArg(0)));
    setRet(r);
    return r;
  }
  case CF_MATH_SQRT: {
    u64 r = valNum(std::sqrt(numArg(0)));
    setRet(r);
    return r;
  }
  case CF_MATH_TAN: {
    u64 r = valNum(std::tan(numArg(0)));
    setRet(r);
    return r;
  }
  case CF_MATH_TANH: {
    u64 r = valNum(std::tanh(numArg(0)));
    setRet(r);
    return r;
  }
  case CF_MATH_TYPE: {
    u64 v = arg(0);
    if (!isNum(v)) {
      setRet(TAG_NIL);
      return TAG_NIL;
    }
    double d = asNum(v);
    i64 iv = 0;
    const char* k = (dblToInt64(d, iv) && d >= -9007199254740992.0 && d <= 9007199254740992.0) ? "integer" : "float";
    u64 r = valStr(makeStr(k));
    setRet(r);
    return r;
  }
  case CF_MATH_TOINTEGER: {
    double d = 0;
    i64 iv = 0;
    u64 r = (toNumberVal(arg(0), d) && dblToInt64(d, iv)) ? valNum((double)iv) : TAG_NIL;
    setRet(r);
    return r;
  }
  case CF_MATH_ULT: {
    double a = numArg(0), b = numArg(1);
    i64 ia = 0, ib = 0;
    if (!dblToInt64(a, ia) || !dblToInt64(b, ib))
      raiseError("bad argument to 'ult' (number has no integer representation)");
    u64 r = valBool((u64)ia < (u64)ib);
    setRet(r);
    return r;
  }

  // ── table ─────────────────────────────────────────────────────────────────
  case CF_TBL_INSERT: {
    u64 tv = arg(0);
    if (!isTbl(tv))
      raiseError("bad argument #1 to 'insert' (table expected)");
    LuaTable* t = asTbl(tv);
    i64 e = rawTblLen(t) + 1;
    i64 pos = e;
    u64 val = TAG_NIL;
    if (nargs == 2) {
      val = args[1];
    } else if (nargs >= 3) {
      pos = (i64)numArg(1);
      val = args[2];
      for (i64 i = e; i > pos; i--)
        rawSet(t, valNum((double)i), rawGet(t, valNum((double)(i - 1))));
    } else
      raiseError("wrong number of arguments to 'insert'");
    rawSet(t, valNum((double)pos), val);
    nret = 0;
    return TAG_NIL;
  }

  case CF_TBL_REMOVE: {
    u64 tv = arg(0);
    if (!isTbl(tv))
      raiseError("bad argument #1 to 'remove' (table expected)");
    LuaTable* t = asTbl(tv);
    if (t->flags & TF_INT_MODE)
      tblDemoteInt(t);
    i64 e = rawTblLen(t);
    i64 pos = (nargs >= 2 && !isNil(args[1])) ? (i64)numArg(1) : e;
    if (e == 0 || pos < 1 || pos > e) {
      setRet(TAG_NIL);
      return TAG_NIL;
    }
    u64 res = rawGet(t, valNum((double)pos));
    if ((t->flags & TF_NUM_MODE) && e == (i64)t->arrLen) {
      if (t->flags & TF_PROTO)
        protoEpoch++;
      if (pos < e)
        std::memmove(t->numArr + (pos - 1), t->numArr + pos, (size_t)(e - pos) * sizeof(double));
      t->arrLen--;
      setRet(res);
      return res;
    }
    for (i64 i = pos; i < e; i++)
      rawSet(t, valNum((double)i), rawGet(t, valNum((double)(i + 1))));
    rawSet(t, valNum((double)e), TAG_NIL);
    setRet(res);
    return res;
  }

  case CF_TBL_CONCAT: {
    u64 tv = arg(0);
    if (!isTbl(tv))
      raiseError("bad argument #1 to 'concat' (table expected)");
    LuaTable* t = asTbl(tv);
    bool hasMeta = (t->flags & TF_HAS_META) != 0;
    std::string sep = (nargs >= 2 && !isNil(args[1])) ? strArg(1) : "";
    i64 i = (nargs >= 3 && !isNil(args[2])) ? (i64)numArg(2) : 1;
    i64 j = (nargs >= 4 && !isNil(args[3])) ? (i64)numArg(3) : (hasMeta ? (i64)asNum(doLen(tv)) : rawTblLen(t));
    std::string out;
    for (i64 k = i; k <= j; k++) {
      if (k > i)
        out += sep;
      u64 v = hasMeta ? getTable(tv, valNum((double)k)) : rawGet(t, valNum((double)k));
      if (!isStr(v) && !isNum(v))
        raiseError("invalid value (" + typeNameOf(v) + ") at index " + std::to_string(k) + " in table for 'concat'");
      out += isStr(v) ? asStr(v)->s : toString(v);
    }
    u64 r = valStr(makeStr(out));
    setRet(r);
    return r;
  }

  case CF_TBL_SORT: {
    u64 tv = arg(0);
    if (!isTbl(tv))
      raiseError("bad argument #1 to 'sort' (table expected)");
    LuaTable* t = asTbl(tv);
    i64 n = rawTblLen(t);
    u64 comp = (nargs >= 2 && !isNil(args[1])) ? args[1] : TAG_NIL;
    if (n > 1) {
      std::vector<u64> tmp((size_t)n);
      for (i64 i = 0; i < n; i++)
        tmp[(size_t)i] = rawGet(t, valNum((double)(i + 1)));
      VmGcFrame gf{gcTop, tmp.data(), (u64)tmp.size()};
      gcTop = &gf;
      std::sort(tmp.begin(), tmp.end(), [&](u64 a, u64 b) {
        if (comp != TAG_NIL) {
          u64 ca[2] = {a, b};
          return isTruthy(call(comp, ca, 2, 1));
        }
        return doLt(a, b);
      });
      gcTop = gf.prev;
      for (i64 i = 0; i < n; i++)
        rawSet(t, valNum((double)(i + 1)), tmp[(size_t)i]);
    }
    nret = 0;
    return TAG_NIL;
  }

  case CF_TBL_MAXN: {
    u64 tv = arg(0);
    if (!isTbl(tv))
      raiseError("bad argument #1 to 'maxn' (table expected)");
    LuaTable* t = asTbl(tv);
    double mx = 0.0;
    if (t->flags & (TF_NUM_MODE | TF_INT_MODE))
      mx = (double)t->arrLen;
    else if (t->flags & TF_BOOL_MODE) {
      for (i64 i = t->arrLen; i >= 1; i--)
        if (t->boolArr[i - 1] != 0) {
          mx = (double)i;
          break;
        }
    } else if (t->boxArr) {
      for (i64 i = t->arrLen; i >= 1; i--)
        if (t->boxArr[i - 1] != TAG_NIL) {
          mx = (double)i;
          break;
        }
    }
    if (t->extra) {
      for (auto& kv : t->extra->map)
        if (isNum(kv.first) && asNum(kv.first) > mx)
          mx = asNum(kv.first);
    }
    u64 r = valNum(mx);
    setRet(r);
    return r;
  }

  case CF_TBL_FOREACH: {
    u64 tv = arg(0), fnv = arg(1);
    if (!isTbl(tv))
      raiseError("bad argument #1 to 'foreach' (table expected)");
    u64 k = TAG_NIL;
    for (;;) {
      u64 na[2] = {tv, k};
      u64 nk = callCFunc(CF_NEXT, na, 2);
      if (isNil(nk))
        break;
      u64 nv = nret >= 2 ? retBuf[1] : TAG_NIL;
      u64 ca[2] = {nk, nv};
      u64 res = call(fnv, ca, 2, 1);
      if (!isNil(res)) {
        setRet(res);
        return res;
      }
      k = nk;
    }
    setRet(TAG_NIL);
    return TAG_NIL;
  }

  case CF_TBL_FOREACHI: {
    u64 tv = arg(0), fnv = arg(1);
    if (!isTbl(tv))
      raiseError("bad argument #1 to 'foreachi' (table expected)");
    i64 len = rawTblLen(asTbl(tv));
    for (i64 i = 1; i <= len; i++) {
      u64 iv = valNum((double)i);
      u64 v = rawGet(asTbl(tv), iv);
      u64 ca[2] = {iv, v};
      u64 res = call(fnv, ca, 2, 1);
      if (!isNil(res)) {
        setRet(res);
        return res;
      }
    }
    setRet(TAG_NIL);
    return TAG_NIL;
  }

  case CF_TBL_GETN: {
    u64 tv = arg(0);
    if (!isTbl(tv))
      raiseError("bad argument #1 to 'getn' (table expected)");
    u64 r = valNum((double)rawTblLen(asTbl(tv)));
    setRet(r);
    return r;
  }

  case CF_TBL_MOVE: {
    u64 a1 = arg(0);
    if (!isTbl(a1))
      raiseError("bad argument #1 to 'move' (table expected, got " + typeNameOf(a1) + ")");
    i64 f = (i64)numArg(1), e = (i64)numArg(2), t = (i64)numArg(3);
    u64 a2 = (nargs >= 5 && !isNil(args[4])) ? args[4] : a1;
    if (!isTbl(a2))
      raiseError("bad argument #5 to 'move' (table expected, got " + typeNameOf(a2) + ")");
    if (e >= f) {
      i64 n = e - f + 1;
      if (a1 == a2 && t > f && t <= e)
        for (i64 i = n - 1; i >= 0; i--)
          setTable(a2, valNum((double)(t + i)), getTable(a1, valNum((double)(f + i))));
      else
        for (i64 i = 0; i < n; i++)
          setTable(a2, valNum((double)(t + i)), getTable(a1, valNum((double)(f + i))));
    }
    setRet(a2);
    return a2;
  }

  case CF_TBL_PACK: {
    LuaTable* t = makeTable();
    u64 tv = valTbl(t);
    VmGcFrame gf{gcTop, &tv, 1};
    gcTop = &gf;
    for (u64 i = 0; i < nargs; i++)
      rawSet(t, valNum((double)(i + 1)), args[i]);
    rawSetStr(t, makeStr("n"), valNum((double)nargs));
    gcTop = gf.prev;
    setRet(tv);
    return tv;
  }

  case CF_TBL_NEW: {
    i64 narr = nargs >= 1 && !isNil(args[0]) ? std::max<i64>(0, (i64)numArg(0)) : 0;
    i64 nrec = nargs >= 2 && !isNil(args[1]) ? std::max<i64>(0, (i64)numArg(1)) : 0;
    LuaTable* t = makeTable();
    (void)narr;
    if (nrec > 0) {
      t->extra = new TableExtra();
      t->extra->map.reserve((size_t)nrec);
      t->shapeId = SHAPE_DICT;
    }
    u64 r = valTbl(t);
    setRet(r);
    return r;
  }

  case CF_TBL_CLEAR: {
    u64 tv = arg(0);
    if (!isTbl(tv))
      raiseError("bad argument #1 to 'clear' (table expected, got " + typeNameOf(tv) + ")");
    LuaTable* t = asTbl(tv);
    if (t->flags & TF_PROTO)
      protoEpoch++;
    t->arrLen = 0;
    if (t->slots && t->shapeId != SHAPE_DICT) {
      u32 ns = shapes[t->shapeId].nslots;
      for (u32 i = 0; i < ns; i++)
        t->slots[i] = TAG_NIL;
      t->shapeId = transitionMeta(SHAPE_EMPTY, t->metatable);
    }
    if (t->extra) {
      t->extra->map.clear();
      t->extra->iterValid = false;
    }
    if (t->flags & TF_GLOBAL)
      for (u64& gv : globalVals)
        gv = TAG_NIL;
    nret = 0;
    return TAG_NIL;
  }

  case CF_TBL_ISEMPTY: {
    u64 tv = arg(0);
    if (!isTbl(tv))
      raiseError("bad argument #1 to 'isempty' (table expected, got " + typeNameOf(tv) + ")");
    LuaTable* t = asTbl(tv);
    bool empty = true;
    if (t->flags & (TF_NUM_MODE | TF_INT_MODE)) {
      if (t->arrLen > 0)
        empty = false;
    } else if (t->flags & TF_BOOL_MODE) {
      for (u32 i = 0; i < t->arrLen && empty; i++)
        if (t->boolArr[i] != 0)
          empty = false;
    } else if (t->boxArr) {
      for (u32 i = 0; i < t->arrLen && empty; i++)
        if (t->boxArr[i] != TAG_NIL)
          empty = false;
    }
    if (empty && t->slots && t->shapeId != SHAPE_DICT) {
      u32 ns = shapes[t->shapeId].nslots;
      for (u32 i = 0; i < ns && empty; i++)
        if (t->slots[i] != TAG_NIL)
          empty = false;
    }
    if (empty && t->extra && !t->extra->map.empty())
      empty = false;
    if (empty && (t->flags & TF_GLOBAL)) {
      for (u64 gv : globalVals)
        if (gv != TAG_NIL) {
          empty = false;
          break;
        }
    }
    u64 r = valBool(empty);
    setRet(r);
    return r;
  }

  case CF_TBL_NKEYS: {
    u64 tv = arg(0);
    if (!isTbl(tv))
      raiseError("bad argument #1 to 'nkeys' (table expected, got " + typeNameOf(tv) + ")");
    LuaTable* t = asTbl(tv);
    size_t cnt = 0;
    if (t->flags & (TF_NUM_MODE | TF_INT_MODE))
      cnt += t->arrLen;
    else if (t->flags & TF_BOOL_MODE) {
      for (u32 i = 0; i < t->arrLen; i++)
        if (t->boolArr[i] != 0)
          cnt++;
    } else if (t->boxArr) {
      for (u32 i = 0; i < t->arrLen; i++)
        if (t->boxArr[i] != TAG_NIL)
          cnt++;
    }
    if (t->slots && t->shapeId != SHAPE_DICT) {
      u32 ns = shapes[t->shapeId].nslots;
      for (u32 i = 0; i < ns; i++)
        if (t->slots[i] != TAG_NIL)
          cnt++;
    }
    if (t->extra)
      cnt += t->extra->map.size();
    if (t->flags & TF_GLOBAL)
      for (u64 gv : globalVals)
        if (gv != TAG_NIL)
          cnt++;
    u64 r = valNum((double)cnt);
    setRet(r);
    return r;
  }

  // ── string ────────────────────────────────────────────────────────────────
  case CF_STR_LEN: {
    std::string tmp;
    std::string_view sv = strViewArg(0, tmp);
    u64 r = valNum((double)sv.size());
    setRet(r);
    return r;
  }

  case CF_STR_SUB: {
    std::string tmp;
    std::string_view s = strViewArg(0, tmp);
    i64 len = (i64)s.size();
    i64 i = luaRelPos((i64)numArg(1), len);
    i64 j = (nargs >= 3 && !isNil(args[2])) ? luaRelPos((i64)numArg(2), len) : len;
    if (i < 1)
      i = 1;
    if (j > len)
      j = len;
    u64 r = (i <= j) ? valStr(makeStr(std::string(s.substr((size_t)(i - 1), (size_t)(j - i + 1))))) : valStr(makeStr(""));
    setRet(r);
    return r;
  }

  case CF_STR_BYTE: {
    std::string tmp;
    std::string_view s = strViewArg(0, tmp);
    i64 len = (i64)s.size();
    i64 i = (nargs >= 2 && !isNil(args[1])) ? luaRelPos((i64)numArg(1), len) : 1;
    i64 j = (nargs >= 3 && !isNil(args[2])) ? luaRelPos((i64)numArg(2), len) : i;
    if (i < 1)
      i = 1;
    if (j > len)
      j = len;
    if (i > j) {
      nret = 0;
      return TAG_NIL;
    }
    u32 cnt = (u32)(j - i + 1);
    ensureRet(cnt);
    for (i64 k = i; k <= j; k++)
      retBuf[(size_t)(k - i)] = valNum((double)(unsigned char)s[(size_t)(k - 1)]);
    nret = cnt;
    return retBuf[0];
  }

  case CF_STR_CHAR: {
    std::string out;
    out.reserve(nargs);
    for (u64 i = 0; i < nargs; i++) {
      double d = numArg(i);
      i64 v = (i64)d;
      if (v < 0 || v > 255)
        raiseError("bad argument #" + std::to_string(i + 1) + " to 'char' (invalid value)");
      out.push_back((char)(unsigned char)v);
    }
    u64 r = valStr(makeStr(out));
    setRet(r);
    return r;
  }

  case CF_STR_REP: {
    std::string s = strArg(0);
    i64 n = (i64)numArg(1);
    std::string sep = (nargs >= 3 && !isNil(args[2])) ? strArg(2) : "";
    std::string out;
    if (n > 0) {
      size_t total = s.size() * (size_t)n + (n > 1 ? sep.size() * (size_t)(n - 1) : 0);
      out.reserve(total);
      for (i64 i = 0; i < n; i++) {
        if (i > 0 && !sep.empty())
          out += sep;
        out += s;
      }
    }
    u64 r = valStr(makeStr(out));
    setRet(r);
    return r;
  }

  case CF_STR_REVERSE: {
    std::string s = strArg(0);
    std::reverse(s.begin(), s.end());
    u64 r = valStr(makeStr(s));
    setRet(r);
    return r;
  }

  case CF_STR_LOWER: {
    std::string s = strArg(0);
    for (char& c : s)
      c = (char)std::tolower((unsigned char)c);
    u64 r = valStr(makeStr(s));
    setRet(r);
    return r;
  }

  case CF_STR_UPPER: {
    std::string s = strArg(0);
    for (char& c : s)
      c = (char)std::toupper((unsigned char)c);
    u64 r = valStr(makeStr(s));
    setRet(r);
    return r;
  }

  case CF_STR_FORMAT: {
    std::string out = formatStringImpl(strArg(0), args, nargs, 1);
    u64 r = valStr(makeStr(out));
    setRet(r);
    if (!gcInhibit && !gcStopped && strBytes >= strGcThreshold)
      runGC();
    return r;
  }

  case CF_STR_PACK: {
    std::string fmtStr = strArg(0);
    const char* fmt = fmtStr.c_str();
    LuaPack::Header h;
    std::string out;
    u64 ai = 1;
    while (*fmt) {
      size_t sz = 0, pad = 0;
      LuaPack::OptKind opt = LuaPack::getDetails(h, out.size(), fmt, sz, pad, *this);
      out.append(pad, '\0');
      switch (opt) {
      case LuaPack::K_INT: {
        i64 iv = 0;
        if (!dblToInt64(numArg(ai++), iv))
          raiseError("bad argument to 'pack' (number has no integer representation)");
        LuaPack::packInt(out, (u64)iv, true, h.little, sz, *this);
        break;
      }
      case LuaPack::K_UINT: {
        double d = numArg(ai++);
        i64 iv = 0;
        if (!dblToInt64(d, iv))
          raiseError("bad argument to 'pack' (number has no integer representation)");
        LuaPack::packInt(out, (u64)iv, false, h.little, sz, *this);
        break;
      }
      case LuaPack::K_FLOAT: {
        float fv = (float)numArg(ai++);
        char b[sizeof(float)];
        LuaPack::copyBytesEndian(b, &fv, sizeof(float), h.little);
        out.append(b, sizeof(float));
        break;
      }
      case LuaPack::K_DOUBLE: {
        double dv = numArg(ai++);
        char b[sizeof(double)];
        LuaPack::copyBytesEndian(b, &dv, sizeof(double), h.little);
        out.append(b, sizeof(double));
        break;
      }
      case LuaPack::K_CHAR: {
        std::string s = strArg(ai++);
        if (s.size() > sz)
          raiseError("string longer than given size in 'pack'");
        out.append(s);
        out.append(sz - s.size(), '\0');
        break;
      }
      case LuaPack::K_STRING: {
        std::string s = strArg(ai++);
        LuaPack::packInt(out, (u64)s.size(), false, h.little, sz, *this);
        out.append(s);
        break;
      }
      case LuaPack::K_ZSTR: {
        std::string s = strArg(ai++);
        if (s.find('\0') != std::string::npos)
          raiseError("string contains zeros in 'pack'");
        out.append(s);
        out.push_back('\0');
        break;
      }
      case LuaPack::K_PADDING:
        out.push_back('\0');
        break;
      case LuaPack::K_PADDALIGN:
      case LuaPack::K_NOP:
        break;
      }
    }
    u64 r = valStr(makeStr(out));
    setRet(r);
    return r;
  }

  case CF_STR_UNPACK: {
    std::string fmtStr = strArg(0), data = strArg(1);
    i64 len = (i64)data.size();
    i64 init = (nargs >= 3 && !isNil(args[2])) ? luaRelPos((i64)numArg(2), len) : 1;
    if (init < 1 || init > len + 1)
      raiseError("initial position out of string in 'unpack'");
    size_t pos = (size_t)(init - 1);
    const char* fmt = fmtStr.c_str();
    LuaPack::Header h;
    std::vector<u64> res;
    while (*fmt) {
      size_t sz = 0, pad = 0;
      LuaPack::OptKind opt = LuaPack::getDetails(h, pos, fmt, sz, pad, *this);
      if (pad + sz > data.size() - pos)
        raiseError("data string too short in 'unpack'");
      pos += pad;
      switch (opt) {
      case LuaPack::K_INT: {
        i64 v = (i64)LuaPack::unpackInt(data.data() + pos, true, h.little, sz, *this);
        res.push_back(valNum((double)v));
        pos += sz;
        break;
      }
      case LuaPack::K_UINT: {
        u64 v = LuaPack::unpackInt(data.data() + pos, false, h.little, sz, *this);
        res.push_back(valNum((double)v));
        pos += sz;
        break;
      }
      case LuaPack::K_FLOAT: {
        float fv = 0;
        LuaPack::copyBytesEndian(&fv, data.data() + pos, sizeof(float), h.little);
        res.push_back(valNum((double)fv));
        pos += sz;
        break;
      }
      case LuaPack::K_DOUBLE: {
        double dv = 0;
        LuaPack::copyBytesEndian(&dv, data.data() + pos, sizeof(double), h.little);
        res.push_back(valNum(dv));
        pos += sz;
        break;
      }
      case LuaPack::K_CHAR: {
        res.push_back(valStr(makeStr(data.substr(pos, sz))));
        pos += sz;
        break;
      }
      case LuaPack::K_STRING: {
        u64 slen = LuaPack::unpackInt(data.data() + pos, false, h.little, sz, *this);
        pos += sz;
        if (slen > data.size() - pos)
          raiseError("data string too short in 'unpack'");
        res.push_back(valStr(makeStr(data.substr(pos, (size_t)slen))));
        pos += (size_t)slen;
        break;
      }
      case LuaPack::K_ZSTR: {
        size_t nul = data.find('\0', pos);
        if (nul == std::string::npos)
          raiseError("unfinished string for format 'z'");
        res.push_back(valStr(makeStr(data.substr(pos, nul - pos))));
        pos = nul + 1;
        break;
      }
      case LuaPack::K_PADDING:
        pos += 1;
        break;
      case LuaPack::K_PADDALIGN:
      case LuaPack::K_NOP:
        break;
      }
    }
    res.push_back(valNum((double)(pos + 1)));
    ensureRet(res.size());
    for (size_t i = 0; i < res.size(); i++)
      retBuf[i] = res[i];
    nret = (u32)res.size();
    return retBuf[0];
  }

  case CF_STR_PACKSIZE: {
    std::string fmtStr = strArg(0);
    const char* fmt = fmtStr.c_str();
    LuaPack::Header h;
    size_t total = 0;
    while (*fmt) {
      size_t sz = 0, pad = 0;
      LuaPack::OptKind opt = LuaPack::getDetails(h, total, fmt, sz, pad, *this);
      if (opt == LuaPack::K_STRING || opt == LuaPack::K_ZSTR)
        raiseError("variable-length format in 'packsize'");
      total += pad + sz;
    }
    u64 r = valNum((double)total);
    setRet(r);
    return r;
  }

  // ── utf8 (Lua 5.3/5.4) ────────────────────────────────────────────────────
  case CF_UTF8_CHAR: {
    std::string out;
    for (u64 i = 0; i < nargs; i++) {
      i64 cp = 0;
      if (!dblToInt64(numArg(i), cp) || cp < 0 || cp > 0x7FFFFFFFLL)
        raiseError("bad argument to 'utf8.char' (value out of range)");
      if (!utf8Encode((u32)cp, out, true))
        raiseError("bad argument to 'utf8.char' (value out of range)");
    }
    u64 r = valStr(makeStr(out));
    setRet(r);
    return r;
  }

  case CF_UTF8_CODES: {
    u64 s = valStr(makeStr(strArg(0)));
    bool lax = nargs >= 2 && isTruthy(args[1]);
    ensureRet(3);
    retBuf[0] = valCFunc(lax ? CF_UTF8_CODES_ITER_LAX : CF_UTF8_CODES_ITER);
    retBuf[1] = s;
    retBuf[2] = valNum(0.0);
    nret = 3;
    return retBuf[0];
  }

  case CF_UTF8_CODES_ITER:
  case CF_UTF8_CODES_ITER_LAX: {
    std::string s = strArg(0);
    bool lax = (id == CF_UTF8_CODES_ITER_LAX);
    i64 prev = (i64)numArg(1);
    size_t p = 0;
    if (prev > 0) {
      p = (size_t)prev;
      while (p < s.size() && ((u8)s[p] & 0xC0u) == 0x80u)
        p++;
    }
    if (p >= s.size()) {
      setRet(TAG_NIL);
      return TAG_NIL;
    }
    u32 cp = 0;
    size_t nxt = 0;
    if (!utf8Decode(s.data(), s.size(), p, cp, nxt, lax))
      raiseError("invalid UTF-8 code");
    setRet2(valNum((double)(p + 1)), valNum((double)cp));
    return retBuf[0];
  }

  case CF_UTF8_CODEPOINT: {
    std::string s = strArg(0);
    i64 len = (i64)s.size();
    i64 i = (nargs >= 2 && !isNil(args[1])) ? luaRelPos((i64)numArg(1), len) : 1;
    i64 j = (nargs >= 3 && !isNil(args[2])) ? luaRelPos((i64)numArg(2), len) : i;
    bool lax = nargs >= 4 && isTruthy(args[3]);
    if (i < 1)
      raiseError("out of bounds");
    if (j > len)
      raiseError("out of bounds");
    if (i > j) {
      nret = 0;
      return TAG_NIL;
    }
    std::vector<u64> cps;
    size_t pos = (size_t)(i - 1);
    while (pos < (size_t)j) {
      u32 cp = 0;
      size_t nxt = 0;
      if (!utf8Decode(s.data(), s.size(), pos, cp, nxt, lax))
        raiseError("invalid UTF-8 code");
      cps.push_back(valNum((double)cp));
      pos = nxt;
    }
    ensureRet(cps.size());
    for (size_t k = 0; k < cps.size(); k++)
      retBuf[k] = cps[k];
    nret = (u32)cps.size();
    return cps.empty() ? TAG_NIL : retBuf[0];
  }

  case CF_UTF8_LEN: {
    std::string s = strArg(0);
    i64 len = (i64)s.size();
    i64 i = (nargs >= 2 && !isNil(args[1])) ? luaRelPos((i64)numArg(1), len) : 1;
    i64 j = (nargs >= 3 && !isNil(args[2])) ? luaRelPos((i64)numArg(2), len) : len;
    bool lax = nargs >= 4 && isTruthy(args[3]);
    if (i < 1 || i > len + 1)
      raiseError("initial position out of bounds");
    if (j > len)
      raiseError("final position out of bounds");
    i64 cnt = 0;
    size_t pos = (size_t)(i - 1);
    size_t endPos = j < 0 ? 0 : (size_t)j;
    while (pos < endPos) {
      u32 cp = 0;
      size_t nxt = 0;
      if (!utf8Decode(s.data(), endPos, pos, cp, nxt, lax)) {
        setRet2(TAG_NIL, valNum((double)(pos + 1)));
        return TAG_NIL;
      }
      cnt++;
      pos = nxt;
    }
    u64 r = valNum((double)cnt);
    setRet(r);
    return r;
  }

  case CF_UTF8_OFFSET: {
    std::string s = strArg(0);
    i64 len = (i64)s.size();
    i64 n = (i64)numArg(1);
    i64 i = (nargs >= 3 && !isNil(args[2])) ? luaRelPos((i64)numArg(2), len) : (n >= 0 ? 1 : len + 1);
    if (i < 1 || i > len + 1)
      raiseError("position out of bounds");
    auto isCont = [](char ch) { return ((u8)ch & 0xC0u) == 0x80u; };
    size_t pos = (size_t)(i - 1);
    if (n == 0) {
      while (pos > 0 && pos < s.size() && isCont(s[pos]))
        pos--;
      u64 r = valNum((double)(pos + 1));
      setRet(r);
      return r;
    }
    if (pos < s.size() && isCont(s[pos]))
      raiseError("initial position is a continuation byte");
    if (n < 0) {
      while (n < 0 && pos > 0) {
        do {
          pos--;
        } while (pos > 0 && isCont(s[pos]));
        n++;
      }
    } else {
      n--;
      while (n > 0 && pos < s.size()) {
        do {
          pos++;
        } while (pos < s.size() && isCont(s[pos]));
        n--;
      }
    }
    if (n == 0) {
      u64 r = valNum((double)(pos + 1));
      setRet(r);
      return r;
    }
    setRet(TAG_NIL);
    return TAG_NIL;
  }

  // ── string.buffer (LuaJIT) ────────────────────────────────────────────────
  case CF_BUF_NEW: {
    size_t cap = (nargs >= 1 && isNum(args[0])) ? (size_t)std::max<i64>(0, (i64)asNum(args[0])) : 0;
    u64 r = valBuffer(makeBuffer(cap));
    setRet(r);
    return r;
  }

  case CF_BUF_PUT: {
    LuaBuffer* b = checkBuffer(arg(0), "put");
    for (u64 i = 1; i < nargs; i++) {
      u64 v = args[i];
      if (isStr(v))
        b->data.append(asStr(v)->s);
      else if (isBuffer(v)) {
        LuaBuffer* src = asBuffer(v);
        if (src == b)
          b->data.append(b->data.substr(b->rpos));
        else
          b->data.append(src->data.data() + src->rpos, src->len());
      } else if (isNum(v))
        b->data.append(toString(v));
      else if (!isNil(v))
        b->data.append(toString(v));
    }
    setRet(args[0]);
    return args[0];
  }

  case CF_BUF_PUTF: {
    LuaBuffer* b = checkBuffer(arg(0), "putf");
    b->data.append(formatStringImpl(strArg(1), args, nargs, 2));
    setRet(args[0]);
    return args[0];
  }

  case CF_BUF_GET: {
    LuaBuffer* b = checkBuffer(arg(0), "get");
    if (nargs <= 1) {
      u64 r = valStr(makeStr(b->data.substr(b->rpos)));
      b->data.clear();
      b->rpos = 0;
      setRet(r);
      return r;
    }
    std::vector<u64> outs;
    outs.reserve((size_t)(nargs - 1));
    for (u64 i = 1; i < nargs; i++) {
      size_t rem = b->len();
      size_t take = rem;
      if (!isNil(args[i])) {
        i64 req = (i64)numArg(i);
        take = req <= 0 ? 0 : std::min<size_t>((size_t)req, rem);
      }
      outs.push_back(valStr(makeStr(b->data.substr(b->rpos, take))));
      b->rpos += take;
      b->compact();
    }
    ensureRet(outs.size());
    for (size_t i = 0; i < outs.size(); i++)
      retBuf[i] = outs[i];
    nret = (u32)outs.size();
    return outs.empty() ? TAG_NIL : retBuf[0];
  }

  case CF_BUF_SET: {
    LuaBuffer* b = checkBuffer(arg(0), "set");
    std::string s = strArg(1);
    if (nargs >= 3 && !isNil(args[2])) {
      size_t lim = (size_t)std::max<i64>(0, (i64)numArg(2));
      if (lim < s.size())
        s.resize(lim);
    }
    b->data = std::move(s);
    b->rpos = 0;
    setRet(args[0]);
    return args[0];
  }

  case CF_BUF_RESET: {
    LuaBuffer* b = checkBuffer(arg(0), "reset");
    b->data.clear();
    b->rpos = 0;
    setRet(args[0]);
    return args[0];
  }

  case CF_BUF_SKIP: {
    LuaBuffer* b = checkBuffer(arg(0), "skip");
    i64 n = (i64)numArg(1);
    if (n > 0) {
      b->rpos += std::min<size_t>((size_t)n, b->len());
      b->compact();
    }
    setRet(args[0]);
    return args[0];
  }

  case CF_BUF_TOSTRING: {
    LuaBuffer* b = checkBuffer(arg(0), "tostring");
    u64 r = valStr(makeStr(b->data.substr(b->rpos)));
    setRet(r);
    return r;
  }

  case CF_BUF_LEN: {
    LuaBuffer* b = checkBuffer(arg(0), "__len");
    u64 r = valNum((double)b->len());
    setRet(r);
    return r;
  }

  case CF_BUF_ENCODE: {
    if (nargs >= 1 && isBuffer(args[0])) {
      LuaBuffer* b = asBuffer(args[0]);
      LuaSer::encodeVal(*this, b->data, arg(1), 0);
      setRet(args[0]);
      return args[0];
    }
    std::string out;
    LuaSer::encodeVal(*this, out, arg(0), 0);
    u64 r = valStr(makeStr(out));
    setRet(r);
    return r;
  }

  case CF_BUF_DECODE: {
    if (nargs >= 1 && isBuffer(args[0])) {
      LuaBuffer* b = asBuffer(args[0]);
      const char* p = b->data.data() + b->rpos;
      const char* end = b->data.data() + b->data.size();
      u64 v = LuaSer::decodeVal(*this, p, end, 0);
      b->rpos = (size_t)(p - b->data.data());
      b->compact();
      setRet(v);
      return v;
    }
    std::string s = strArg(0);
    const char* p = s.data();
    const char* end = s.data() + s.size();
    u64 v = LuaSer::decodeVal(*this, p, end, 0);
    setRet(v);
    return v;
  }

  // ── debug ─────────────────────────────────────────────────────────────────
  case CF_DBG_DEBUG: {
    nret = 0;
    return TAG_NIL;
  }

  case CF_DBG_TRACEBACK: {
    u64 ai = 0;
    LuaThread* targetTh = nullptr;
    bool hasThreadArg = false;
    if (nargs >= 1 && isThread(args[0])) {
      targetTh = asThread(args[0]);
      hasThreadArg = true;
      ai = 1;
    }
    u64 msgv = ai < nargs ? args[ai] : TAG_NIL;
    if (!isNil(msgv) && !isStr(msgv) && !isNum(msgv)) {
      setRet(msgv);
      return msgv;
    }
    int level = (ai + 1 < nargs && !isNil(args[ai + 1])) ? (int)numArg(ai + 1) : (hasThreadArg ? 0 : 1);
    std::string out;
    if (!isNil(msgv)) {
      out += toString(msgv);
      out.push_back('\n');
    }
    out += "stack traceback:";
    auto appendFrame = [&](LuaClosure* fcl, size_t fpc, const char* callName) {
      LuaProto* fp = fcl->proto;
      std::string src = fp->source.empty() ? fp->name : fp->source;
      if (!src.empty() && (src[0] == '@' || src[0] == '='))
        src.erase(src.begin());
      u32 ln = (fpc < fp->lines.size()) ? fp->lines[fpc] : fp->lineDefined;
      std::string fname = (callName && *callName) ? std::string(callName) : fp->name;
      std::string who = (fp->lineDefined == 0 && (fp->name == "<chunk>" || (!fp->name.empty() && (fp->name[0] == '@' || fp->name[0] == '='))))
                            ? "main chunk"
                            : ("function '" + fname + "'");
      out += "\n\t" + src + ":" + std::to_string(ln) + ": in " + who;
    };
    if (hasThreadArg) {
      int nfr = (int)targetTh->frames.size();
      for (int i = nfr - 1 - std::max(0, level); i >= 0; i--) {
        const CallFrame& fr = targetTh->frames[(size_t)i];
        appendFrame(fr.cl, fr.pc > 0 ? fr.pc - 1 : 0, fr.callName);
      }
    } else if (!threadStack.empty()) {
      LuaThread* curTh = threadStack.back();
      int nfr = (int)curTh->frames.size();
      for (int i = nfr - std::max(1, level); i >= 0; i--) {
        const CallFrame& fr = curTh->frames[(size_t)i];
        appendFrame(fr.cl, fr.pc > 0 ? fr.pc - 1 : 0, fr.callName);
      }
    } else {
      int nfr = (int)interpStack.size();
      int startIdx = nfr - std::max(1, level);
      int count = startIdx + 1;
      if (count > 22) {
        for (int i = startIdx; i > startIdx - 11; i--) {
          const InterpFrame& fr = interpStack[(size_t)i];
          appendFrame(fr.cl, fr.pc, fr.callName);
        }
        out += "\n\t...";
        for (int i = 9; i >= 0; i--) {
          const InterpFrame& fr = interpStack[(size_t)i];
          appendFrame(fr.cl, fr.pc, fr.callName);
        }
      } else {
        for (int i = startIdx; i >= 0; i--) {
          const InterpFrame& fr = interpStack[(size_t)i];
          appendFrame(fr.cl, fr.pc, fr.callName);
        }
      }
    }
    u64 r = valStr(makeStr(out));
    setRet(r);
    return r;
  }

  case CF_DBG_GETINFO: {
    u64 ai = 0;
    LuaThread* targetTh = nullptr;
    if (nargs >= 1 && isThread(args[0])) {
      targetTh = asThread(args[0]);
      ai = 1;
    }
    u64 fv = ai < nargs ? args[ai] : TAG_NIL;
    std::string what = (ai + 1 < nargs && !isNil(args[ai + 1])) ? strArg(ai + 1) : "flnStu";
    LuaClosure* fcl = nullptr;
    u64 funcVal = TAG_NIL;
    i64 curLine = -1;
    const char* frName = nullptr;
    const char* frNameWhat = nullptr;
    if (isFunc(fv)) {
      fcl = asClosure(fv);
      funcVal = fv;
    } else if (isCFunc(fv) || isCClosure(fv)) {
      funcVal = fv;
    } else if (isNum(fv)) {
      int lvl = (int)asNum(fv);
      if (lvl < 0) {
        setRet(TAG_NIL);
        return TAG_NIL;
      }
      if (lvl == 0 && !targetTh) {
        funcVal = valCFunc(CF_DBG_GETINFO);
      } else if (targetTh) {
        size_t idx = targetTh->frames.size();
        if ((size_t)lvl >= idx) {
          setRet(TAG_NIL);
          return TAG_NIL;
        }
        const CallFrame& fr = targetTh->frames[idx - 1 - (size_t)lvl];
        fcl = fr.cl;
        funcVal = valClosure(fcl);
        frName = fr.callName;
        frNameWhat = fr.callNameWhat;
        size_t epc = fr.pc > 0 ? fr.pc - 1 : 0;
        curLine = epc < fcl->proto->lines.size() ? (i64)fcl->proto->lines[epc] : (i64)fcl->proto->lineDefined;
      } else if (!threadStack.empty()) {
        const auto& frs = threadStack.back()->frames;
        if ((size_t)lvl > frs.size()) {
          setRet(TAG_NIL);
          return TAG_NIL;
        }
        const CallFrame& fr = frs[frs.size() - (size_t)lvl];
        fcl = fr.cl;
        funcVal = valClosure(fcl);
        frName = fr.callName;
        frNameWhat = fr.callNameWhat;
        size_t epc = fr.pc > 0 ? fr.pc - 1 : 0;
        curLine = epc < fcl->proto->lines.size() ? (i64)fcl->proto->lines[epc] : (i64)fcl->proto->lineDefined;
      } else {
        if ((size_t)lvl > interpStack.size()) {
          setRet(TAG_NIL);
          return TAG_NIL;
        }
        const InterpFrame& fr = interpStack[interpStack.size() - (size_t)lvl];
        fcl = fr.cl;
        funcVal = valClosure(fcl);
        frName = fr.callName;
        frNameWhat = fr.callNameWhat;
        curLine = fr.pc < fcl->proto->lines.size() ? (i64)fcl->proto->lines[fr.pc] : (i64)fcl->proto->lineDefined;
      }
    } else {
      raiseError("bad argument to 'getinfo' (function or level expected)");
    }
    LuaTable* info = makeTable();
    u64 iv = valTbl(info);
    VmGcFrame gf{gcTop, &iv, 1};
    gcTop = &gf;
    for (char c : what) {
      if (c == 'S') {
        if (fcl) {
          LuaProto* fp = fcl->proto;
          std::string src = fp->source.empty() ? fp->name : fp->source;
          std::string ssrc = src;
          if (!ssrc.empty() && (ssrc[0] == '@' || ssrc[0] == '='))
            ssrc.erase(ssrc.begin());
          if (ssrc.size() > 60)
            ssrc = ssrc.substr(0, 57) + "...";
          bool isMain = (fp->lineDefined == 0);
          rawSetStr(info, makeStr("source"), valStr(makeStr(src)));
          rawSetStr(info, makeStr("short_src"), valStr(makeStr(ssrc)));
          rawSetStr(info, makeStr("linedefined"), valNum((double)fp->lineDefined));
          rawSetStr(info, makeStr("lastlinedefined"), valNum((double)fp->lastLineDefined));
          rawSetStr(info, makeStr("what"), valStr(makeStr(isMain ? "main" : "Lua")));
        } else {
          rawSetStr(info, makeStr("source"), valStr(makeStr("=[C]")));
          rawSetStr(info, makeStr("short_src"), valStr(makeStr("[C]")));
          rawSetStr(info, makeStr("linedefined"), valNum(-1.0));
          rawSetStr(info, makeStr("lastlinedefined"), valNum(-1.0));
          rawSetStr(info, makeStr("what"), valStr(makeStr("C")));
        }
      } else if (c == 'l') {
        rawSetStr(info, makeStr("currentline"), valNum((double)curLine));
      } else if (c == 'u') {
        if (fcl) {
          rawSetStr(info, makeStr("nups"), valNum((double)fcl->nupvals));
          rawSetStr(info, makeStr("nparams"), valNum((double)fcl->proto->nparams));
          rawSetStr(info, makeStr("isvararg"), valBool(fcl->proto->isVararg));
        } else {
          rawSetStr(info, makeStr("nups"), valNum(0.0));
          rawSetStr(info, makeStr("nparams"), valNum(0.0));
          rawSetStr(info, makeStr("isvararg"), VAL_TRUE);
        }
      } else if (c == 'n') {
        if (frName && frNameWhat) {
          rawSetStr(info, makeStr("name"), valStr(makeStr(frName)));
          rawSetStr(info, makeStr("namewhat"), valStr(makeStr(frNameWhat)));
        } else if (fcl && !fcl->proto->name.empty()) {
          rawSetStr(info, makeStr("name"), valStr(makeStr(fcl->proto->name)));
          rawSetStr(info, makeStr("namewhat"), valStr(makeStr("global")));
        } else {
          rawSetStr(info, makeStr("namewhat"), valStr(makeStr("")));
        }
      } else if (c == 'f') {
        rawSetStr(info, makeStr("func"), funcVal);
      }
    }
    gcTop = gf.prev;
    setRet(iv);
    return iv;
  }

  case CF_DBG_GETUPVALUE: {
    u64 fv = arg(0);
    i64 up = (i64)numArg(1);
    if (!isFunc(fv)) {
      if (isCFunc(fv)) {
        setRet(TAG_NIL);
        return TAG_NIL;
      }
      if (isCClosure(fv)) {
        LuaCClosure* ccl = asCClosure(fv);
        if (up < 1 || up > (i64)ccl->upvals.size()) {
          setRet(TAG_NIL);
          return TAG_NIL;
        }
        setRet2(valStr(makeStr("")), ccl->upvals[(size_t)(up - 1)]);
        return retBuf[0];
      }
      raiseError("bad argument #1 to 'getupvalue' (function expected)");
    }
    LuaClosure* cl = asClosure(fv);
    if (up < 1 || up > (i64)cl->nupvals) {
      setRet(TAG_NIL);
      return TAG_NIL;
    }
    std::string nm = ((size_t)(up - 1) < cl->proto->upvalNames.size()) ? cl->proto->upvalNames[(size_t)(up - 1)] : "";
    u64 val = *cl->upvals[(size_t)(up - 1)]->loc;
    setRet2(valStr(makeStr(nm)), val);
    return retBuf[0];
  }

  case CF_DBG_SETUPVALUE: {
    u64 fv = arg(0);
    i64 up = (i64)numArg(1);
    u64 nv = arg(2);
    if (!isFunc(fv)) {
      if (isCFunc(fv)) {
        setRet(TAG_NIL);
        return TAG_NIL;
      }
      if (isCClosure(fv)) {
        LuaCClosure* ccl = asCClosure(fv);
        if (up < 1 || up > (i64)ccl->upvals.size()) {
          setRet(TAG_NIL);
          return TAG_NIL;
        }
        ccl->upvals[(size_t)(up - 1)] = nv;
        u64 r = valStr(makeStr(""));
        setRet(r);
        return r;
      }
      raiseError("bad argument #1 to 'setupvalue' (function expected)");
    }
    LuaClosure* cl = asClosure(fv);
    if (up < 1 || up > (i64)cl->nupvals) {
      setRet(TAG_NIL);
      return TAG_NIL;
    }
    *cl->upvals[(size_t)(up - 1)]->loc = nv;
    cl->proto->upvalDescs[(size_t)(up - 1)].mutated = true;
    std::string nm = ((size_t)(up - 1) < cl->proto->upvalNames.size()) ? cl->proto->upvalNames[(size_t)(up - 1)] : "";
    u64 r = valStr(makeStr(nm));
    setRet(r);
    return r;
  }

  case CF_DBG_GETMETATABLE: {
    LuaTable* mt = getMetatable(arg(0));
    u64 r = mt ? valTbl(mt) : TAG_NIL;
    setRet(r);
    return r;
  }

  case CF_DBG_SETMETATABLE: {
    u64 obj = arg(0), mv = arg(1);
    if (!isNil(mv) && !isTbl(mv))
      raiseError("bad argument #2 to 'setmetatable' (nil or table expected)");
    LuaTable* mt = isTbl(mv) ? asTbl(mv) : nullptr;
    if (mt) {
      markProtoTable(mt);
      if (rawGetStr(mt, sAdd) != TAG_NIL || rawGetStr(mt, sSub) != TAG_NIL || rawGetStr(mt, sMul) != TAG_NIL ||
          rawGetStr(mt, sDiv) != TAG_NIL || rawGetStr(mt, sMod) != TAG_NIL || rawGetStr(mt, sPow) != TAG_NIL ||
          rawGetStr(mt, sUnm) != TAG_NIL || rawGetStr(mt, sIdiv) != TAG_NIL || rawGetStr(mt, sBand) != TAG_NIL ||
          rawGetStr(mt, sBor) != TAG_NIL || rawGetStr(mt, sBxor) != TAG_NIL || rawGetStr(mt, sBnot) != TAG_NIL ||
          rawGetStr(mt, sShl) != TAG_NIL || rawGetStr(mt, sShr) != TAG_NIL)
        anyArithMeta = true;
    }
    if (isTbl(obj)) {
      LuaTable* t = asTbl(obj);
      t->metatable = mt;
      if (mt) {
        t->flags |= TF_HAS_META;
        anyTblMeta = true;
        if (rawGetStr(mt, sGc) != TAG_NIL && !(t->flags & TF_HAS_GC)) {
          t->flags |= TF_HAS_GC;
          gcFinList.push_back(t);
        }
      } else {
        t->flags &= ~TF_HAS_META;
      }
      t->shapeId = transitionMeta(t->shapeId, mt);
      protoEpoch++;
    } else if (isStr(obj)) {
      strMeta = mt;
      protoEpoch++;
    } else if (isFile(obj)) {
      fileMeta = mt;
      protoEpoch++;
    } else if (isBuffer(obj)) {
      bufMeta = mt;
      protoEpoch++;
    } else if (isUserdata(obj)) {
      asUserdata(obj)->metatable = mt;
      protoEpoch++;
    } else if (isLightUD(obj)) {
      lightUdMeta = mt;
      protoEpoch++;
    } else if (isNil(obj)) {
      nilMeta = mt;
      protoEpoch++;
    } else if (isBool(obj)) {
      boolMeta = mt;
      protoEpoch++;
    } else if (isNum(obj)) {
      numMeta = mt;
      protoEpoch++;
    } else if (isFunc(obj) || isCFunc(obj) || isCClosure(obj)) {
      funcMeta = mt;
      protoEpoch++;
    } else if (isThread(obj)) {
      threadMeta = mt;
      protoEpoch++;
    }
    setRet(obj);
    return obj;
  }

  case CF_DBG_GETFENV: {
    u64 v = arg(0);
    if (isFunc(v)) {
      LuaClosure* cl = asClosure(v);
      u64 r = valTbl(cl->env ? cl->env : globalTbl);
      setRet(r);
      return r;
    }
    if (isCClosure(v)) {
      LuaCClosure* ccl = asCClosure(v);
      u64 r = valTbl(ccl->env ? ccl->env : globalTbl);
      setRet(r);
      return r;
    }
    if (isUserdata(v)) {
      LuaUserdata* u = asUserdata(v);
      u64 r = valTbl(u->env ? u->env : globalTbl);
      setRet(r);
      return r;
    }
    if (isThread(v)) {
      LuaThread* th = asThread(v);
      u64 r = valTbl(th->env ? th->env : globalTbl);
      setRet(r);
      return r;
    }
    u64 r = valTbl(globalTbl);
    setRet(r);
    return r;
  }

  case CF_DBG_SETFENV: {
    u64 v = arg(0), ev = arg(1);
    if (!isTbl(ev))
      raiseError("bad argument #2 to 'setfenv' (table expected)");
    LuaTable* newEnv = (asTbl(ev) == globalTbl) ? nullptr : asTbl(ev);
    if (isFunc(v)) {
      LuaClosure* cl = asClosure(v);
      cl->env = newEnv;
      if (newEnv) {
        cl->proto->hasCustomEnv = true;
        cl->proto->jitEntry = nullptr;
      }
      setRet(v);
      return v;
    }
    if (isCClosure(v)) {
      asCClosure(v)->env = newEnv;
      setRet(v);
      return v;
    }
    if (isUserdata(v)) {
      asUserdata(v)->env = newEnv;
      setRet(v);
      return v;
    }
    if (isThread(v)) {
      asThread(v)->env = newEnv;
      setRet(v);
      return v;
    }
    setRet(VAL_FALSE);
    return VAL_FALSE;
  }

  case CF_DBG_GETLOCAL:
  case CF_DBG_SETLOCAL: {
    bool isSet = (id == CF_DBG_SETLOCAL);
    u64 ai = 0;
    LuaThread* targetTh = nullptr;
    if (nargs >= 1 && isThread(args[0])) {
      targetTh = asThread(args[0]);
      ai = 1;
    }
    u64 lv = ai < nargs ? args[ai] : TAG_NIL;
    i64 idx = (i64)numArg(ai + 1);
    if (!isSet && isFunc(lv)) {
      LuaProto* fp = asClosure(lv)->proto;
      if (idx >= 1 && (u32)idx <= fp->nparams) {
        for (const LocalVarInfo& lvi : fp->localVars)
          if (lvi.reg == (u32)(idx - 1) && lvi.startPc == 0) {
            u64 r = valStr(makeStr(lvi.name));
            setRet(r);
            return r;
          }
      }
      setRet(TAG_NIL);
      return TAG_NIL;
    }
    double ld = 0;
    if (!toNumberVal(lv, ld) || ld < 0)
      raiseError(isSet ? "bad argument to 'setlocal' (level expected)" : "bad argument to 'getlocal' (level or function expected)");
    int lvl = (int)ld;
    LuaProto* fp = nullptr;
    size_t epc = 0;
    u64* frameBase = nullptr;
    const u64* vaPtr = nullptr;
    u64 nva = 0;
    bool writableVa = false;
    std::vector<u64>* thVaVec = nullptr;
    if (targetTh) {
      if ((size_t)lvl >= targetTh->frames.size()) {
        setRet(TAG_NIL);
        return TAG_NIL;
      }
      CallFrame& fr = targetTh->frames[targetTh->frames.size() - 1 - (size_t)lvl];
      fp = fr.cl->proto;
      epc = fr.pc > 0 ? fr.pc - 1 : 0;
      frameBase = targetTh->vstack.data() + fr.base;
      vaPtr = fr.varargs.data();
      nva = fr.varargs.size();
      thVaVec = &fr.varargs;
      writableVa = true;
    } else if (!threadStack.empty()) {
      LuaThread* curTh = threadStack.back();
      if (lvl == 0 || (size_t)lvl > curTh->frames.size()) {
        setRet(TAG_NIL);
        return TAG_NIL;
      }
      CallFrame& fr = curTh->frames[curTh->frames.size() - (size_t)lvl];
      fp = fr.cl->proto;
      epc = fr.pc > 0 ? fr.pc - 1 : 0;
      frameBase = curTh->vstack.data() + fr.base;
      vaPtr = fr.varargs.data();
      nva = fr.varargs.size();
      thVaVec = &fr.varargs;
      writableVa = true;
    } else {
      int effLvl = (activeErrCFrames > 0 && lvl >= 2) ? (lvl - activeErrCFrames) : lvl;
      if (effLvl <= 0 || (size_t)effLvl > interpStack.size()) {
        setRet(TAG_NIL);
        return TAG_NIL;
      }
      const InterpFrame& fr = interpStack[interpStack.size() - (size_t)effLvl];
      fp = fr.cl->proto;
      epc = fr.pc;
      frameBase = vstack.data() + fr.base;
      vaPtr = fr.varargPtr;
      nva = fr.nvarargs;
    }
    if (idx < 0) {
      u64 vi = (u64)(-idx - 1);
      if (vi >= nva) {
        setRet(TAG_NIL);
        return TAG_NIL;
      }
      if (isSet) {
        u64 nv = ai + 2 < nargs ? args[ai + 2] : TAG_NIL;
        if (writableVa && thVaVec)
          (*thVaVec)[vi] = nv;
        u64 r = valStr(makeStr("(*vararg)"));
        setRet(r);
        return r;
      }
      setRet2(valStr(makeStr("(*vararg)")), vaPtr[vi]);
      return retBuf[0];
    }
    if (idx == 0) {
      setRet(TAG_NIL);
      return TAG_NIL;
    }
    i64 seen = 0;
    for (const LocalVarInfo& lvi : fp->localVars) {
      if (lvi.startPc <= epc && epc < lvi.endPc) {
        seen++;
        if (seen == idx) {
          u64 nm = valStr(makeStr(lvi.name));
          if (isSet) {
            frameBase[lvi.reg] = ai + 2 < nargs ? args[ai + 2] : TAG_NIL;
            setRet(nm);
            return nm;
          }
          setRet2(nm, frameBase[lvi.reg]);
          return nm;
        }
      }
    }
    setRet(TAG_NIL);
    return TAG_NIL;
  }

  case CF_DBG_SETHOOK: {
    u64 ai = 0;
    HookState* hs = &hook;
    if (nargs >= 1 && isThread(args[0])) {
      hs = &asThread(args[0])->hook;
      ai = 1;
    }
    if (ai >= nargs || isNil(args[ai])) {
      hs->fn = TAG_NIL;
      hs->mask = 0;
      hs->count = hs->counter = 0;
      hs->lastLine = 0;
      nret = 0;
      return TAG_NIL;
    }
    u64 fn = args[ai];
    std::string maskStr = (ai + 1 < nargs && !isNil(args[ai + 1])) ? strArg(ai + 1) : "";
    i64 cnt = (ai + 2 < nargs && !isNil(args[ai + 2])) ? (i64)numArg(ai + 2) : 0;
    u8 m = 0;
    for (char c : maskStr)
      if (c == 'c')
        m |= HOOK_CALL;
      else if (c == 'r')
        m |= HOOK_RET;
      else if (c == 'l')
        m |= HOOK_LINE;
    if (cnt > 0)
      m |= HOOK_COUNT;
    hs->fn = fn;
    hs->mask = m;
    hs->count = cnt > 0 ? (u32)cnt : 0;
    hs->counter = hs->count;
    hs->lastLine = 0;
    nret = 0;
    return TAG_NIL;
  }

  case CF_DBG_GETHOOK: {
    HookState* hs = &hook;
    if (nargs >= 1 && isThread(args[0]))
      hs = &asThread(args[0])->hook;
    std::string m;
    if (hs->mask & HOOK_CALL)
      m.push_back('c');
    if (hs->mask & HOOK_RET)
      m.push_back('r');
    if (hs->mask & HOOK_LINE)
      m.push_back('l');
    ensureRet(3);
    retBuf[0] = hs->fn;
    retBuf[1] = valStr(makeStr(m));
    retBuf[2] = valNum((double)hs->count);
    nret = 3;
    return retBuf[0];
  }

  case CF_DBG_UPVALUEID: {
    u64 fv = arg(0);
    i64 up = (i64)numArg(1);
    if (!isFunc(fv))
      raiseError("bad argument #1 to 'upvalueid' (Lua function expected)");
    LuaClosure* cl = asClosure(fv);
    if (up < 1 || up > (i64)cl->nupvals)
      raiseError("bad argument #2 to 'upvalueid' (invalid upvalue index)");
    u64 r = valCData(makeCDataPtr(CTID_VOID_PTR, (void*)cl->upvals[(size_t)(up - 1)]));
    setRet(r);
    return r;
  }

  case CF_DBG_UPVALUEJOIN: {
    u64 f1 = arg(0), f2 = arg(2);
    i64 n1 = (i64)numArg(1), n2 = (i64)numArg(3);
    if (!isFunc(f1) || !isFunc(f2))
      raiseError("bad argument to 'upvaluejoin' (Lua function expected)");
    LuaClosure *c1 = asClosure(f1), *c2 = asClosure(f2);
    if (n1 < 1 || n1 > (i64)c1->nupvals || n2 < 1 || n2 > (i64)c2->nupvals)
      raiseError("bad argument to 'upvaluejoin' (invalid upvalue index)");
    c1->upvals[(size_t)(n1 - 1)] = c2->upvals[(size_t)(n2 - 1)];
    c1->proto->upvalDescs[(size_t)(n1 - 1)].mutated = true;
    c2->proto->upvalDescs[(size_t)(n2 - 1)].mutated = true;
    c1->proto->jitEntry = nullptr;
    c2->proto->jitEntry = nullptr;
    nret = 0;
    return TAG_NIL;
  }

  case CF_DBG_GETREGISTRY: {
    u64 r = valTbl(registryTbl);
    setRet(r);
    return r;
  }

  case CF_STR_DUMP: {
    u64 fv = arg(0);
    if (!isFunc(fv))
      raiseError("bad argument #1 to 'dump' (Lua function expected)");
    bool strip = nargs >= 2 && isTruthy(args[1]);
    std::string bin = dumpProto(asClosure(fv)->proto, strip);
    u64 r = valStr(makeStr(bin));
    setRet(r);
    return r;
  }

  case CF_STR_FIND: {
    std::string tmpS, tmpP;
    std::string_view s = strViewArg(0, tmpS), p = strViewArg(1, tmpP);
    i64 len = (i64)s.size();
    i64 init = (nargs >= 3 && !isNil(args[2])) ? luaRelPos((i64)numArg(2), len) : 1;
    if (init < 1)
      init = 1;
    if (init > len + 1) {
      setRet(TAG_NIL);
      return TAG_NIL;
    }
    bool plain = nargs >= 4 && isTruthy(args[3]);
    if (plain || p.find_first_of("^$*+?.([%-") == std::string_view::npos) {
      size_t pos = s.find(p, (size_t)(init - 1));
      if (pos == std::string_view::npos) {
        setRet(TAG_NIL);
        return TAG_NIL;
      }
      setRet2(valNum((double)(pos + 1)), valNum((double)(pos + p.size())));
      return valNum((double)(pos + 1));
    }
    LuaPat::MatchState ms;
    ms.src = s.data();
    ms.srcEnd = s.data() + s.size();
    bool anchor = (!p.empty() && p[0] == '^');
    const char* pat = p.data() + (anchor ? 1 : 0);
    ms.pEnd = p.data() + p.size();
    const char* s1 = s.data() + (init - 1);
    do {
      ms.level = 0;
      ms.depth = 0;
      const char* res = LuaPat::match(ms, s1, pat);
      if (!ms.err.empty())
        raiseError(ms.err);
      if (res) {
        for (int i = 0; i < ms.level; i++)
          if (ms.caps[i].len == -1)
            raiseError("unfinished capture");
        u32 nr = 2 + (u32)ms.level;
        ensureRet(nr);
        retBuf[0] = valNum((double)((s1 - ms.src) + 1));
        retBuf[1] = valNum((double)(res - ms.src));
        for (int i = 0; i < ms.level; i++)
          if (ms.caps[i].len == -2)
            retBuf[2 + i] = valNum((double)((ms.caps[i].init - ms.src) + 1));
          else
            retBuf[2 + i] = valStr(makeStr(std::string(ms.caps[i].init, (size_t)ms.caps[i].len)));
        nret = nr;
        return retBuf[0];
      }
    } while (s1++ < ms.srcEnd && !anchor);
    setRet(TAG_NIL);
    return TAG_NIL;
  }

  case CF_STR_MATCH: {
    std::string tmpS, tmpP;
    std::string_view s = strViewArg(0, tmpS), p = strViewArg(1, tmpP);
    i64 len = (i64)s.size();
    i64 init = (nargs >= 3 && !isNil(args[2])) ? luaRelPos((i64)numArg(2), len) : 1;
    if (init < 1)
      init = 1;
    if (init > len + 1) {
      setRet(TAG_NIL);
      return TAG_NIL;
    }
    LuaPat::MatchState ms;
    ms.src = s.data();
    ms.srcEnd = s.data() + s.size();
    bool anchor = (!p.empty() && p[0] == '^');
    const char* pat = p.data() + (anchor ? 1 : 0);
    ms.pEnd = p.data() + p.size();
    const char* s1 = s.data() + (init - 1);
    do {
      ms.level = 0;
      ms.depth = 0;
      const char* res = LuaPat::match(ms, s1, pat);
      if (!ms.err.empty())
        raiseError(ms.err);
      if (res) {
        for (int i = 0; i < ms.level; i++)
          if (ms.caps[i].len == -1)
            raiseError("unfinished capture");
        if (ms.level == 0) {
          u64 r = valStr(makeStr(std::string(s1, (size_t)(res - s1))));
          setRet(r);
          return r;
        }
        ensureRet((size_t)ms.level);
        for (int i = 0; i < ms.level; i++)
          if (ms.caps[i].len == -2)
            retBuf[i] = valNum((double)((ms.caps[i].init - ms.src) + 1));
          else
            retBuf[i] = valStr(makeStr(std::string(ms.caps[i].init, (size_t)ms.caps[i].len)));
        nret = (u32)ms.level;
        return retBuf[0];
      }
    } while (s1++ < ms.srcEnd && !anchor);
    setRet(TAG_NIL);
    return TAG_NIL;
  }

  case CF_STR_GMATCH: {
    std::string s = strArg(0);
    u64 sv = valStr(makeStr(s)), pv = valStr(makeStr(strArg(1)));
    i64 len = (i64)s.size();
    i64 init = (nargs >= 3 && !isNil(args[2])) ? luaRelPos((i64)numArg(2), len) : 1;
    if (init < 1)
      init = 1;
    size_t startPos = (size_t)(init - 1);
    LuaTable* state = makeArr3(sv, pv, valNum((double)startPos));
    u64 roots[2] = {valTbl(state), TAG_NIL};
    VmGcFrame gf{gcTop, roots, 2};
    gcTop = &gf;
    LuaClosure* gcl = makeClosure(gmatchProto);
    roots[1] = valClosure(gcl);
    gcl->upvals[0] = makeClosedUpval(roots[0]);
    gcTop = gf.prev;
    u64 r = roots[1];
    setRet(r);
    return r;
  }

  case CF_STR_GMATCH_ITER: {
    if (!nargs || !isTbl(args[0]))
      raiseError("bad gmatch state");
    LuaTable* st = asTbl(args[0]);
    const std::string& s = asStr(rawGet(st, valNum(1.0)))->s;
    const std::string& p = asStr(rawGet(st, valNum(2.0)))->s;
    size_t pos = (size_t)(i64)asNum(rawGet(st, valNum(3.0)));
    LuaPat::MatchState ms;
    ms.src = s.data();
    ms.srcEnd = s.data() + s.size();
    ms.pEnd = p.data() + p.size();
    for (const char* src = ms.src + pos; src <= ms.srcEnd; src++) {
      ms.level = 0;
      ms.depth = 0;
      const char* e = LuaPat::match(ms, src, p.data());
      if (!ms.err.empty())
        raiseError(ms.err);
      if (e) {
        for (int i = 0; i < ms.level; i++)
          if (ms.caps[i].len == -1)
            raiseError("unfinished capture");
        size_t newPos = (size_t)(e - ms.src);
        if (e == src)
          newPos++;
        rawSet(st, valNum(3.0), valNum((double)newPos));
        if (ms.level == 0) {
          u64 r = valStr(makeStr(std::string(src, (size_t)(e - src))));
          setRet(r);
          return r;
        }
        ensureRet((size_t)ms.level);
        for (int i = 0; i < ms.level; i++)
          if (ms.caps[i].len == -2)
            retBuf[i] = valNum((double)((ms.caps[i].init - ms.src) + 1));
          else
            retBuf[i] = valStr(makeStr(std::string(ms.caps[i].init, (size_t)ms.caps[i].len)));
        nret = (u32)ms.level;
        return retBuf[0];
      }
    }
    setRet(TAG_NIL);
    return TAG_NIL;
  }

  case CF_STR_GSUB: {
    std::string s = strArg(0), p = strArg(1);
    u64 repl = arg(2);
    if (!isStr(repl) && !isNum(repl) && !isTbl(repl) && !isFunc(repl) && !isCFunc(repl) && !isCClosure(repl))
      raiseError("bad argument #3 to 'gsub' (string/function/table expected)");
    i64 maxS = (nargs >= 4 && !isNil(args[3])) ? (i64)numArg(3) : (i64)s.size() + 1;
    bool anchor = (!p.empty() && p[0] == '^');
    const char* pat = p.data() + (anchor ? 1 : 0);
    LuaPat::MatchState ms;
    ms.src = s.data();
    ms.srcEnd = s.data() + s.size();
    ms.pEnd = p.data() + p.size();
    VmGcFrame gf{gcTop, &repl, 1};
    gcTop = &gf;
    std::string out;
    const char* cur = ms.src;
    i64 n = 0;
    while (n < maxS) {
      ms.level = 0;
      ms.depth = 0;
      const char* e = LuaPat::match(ms, cur, pat);
      if (!ms.err.empty()) {
        gcTop = gf.prev;
        raiseError(ms.err);
      }
      if (e) {
        for (int i = 0; i < ms.level; i++)
          if (ms.caps[i].len == -1) {
            gcTop = gf.prev;
            raiseError("unfinished capture");
          }
        n++;
        std::string whole(cur, (size_t)(e - cur));
        if (isStr(repl) || isNum(repl)) {
          std::string rs = isStr(repl) ? asStr(repl)->s : toString(repl);
          for (size_t i = 0; i < rs.size(); i++) {
            if (rs[i] == '%' && i + 1 < rs.size()) {
              char c = rs[++i];
              if (c == '%')
                out.push_back('%');
              else if (c == '0')
                out += whole;
              else if (c >= '1' && c <= '9') {
                int idx = c - '1';
                if (idx == 0 && ms.level == 0) {
                  out += whole;
                } else if (idx < ms.level) {
                  if (ms.caps[idx].len == -2)
                    out += toString(valNum((double)((ms.caps[idx].init - ms.src) + 1)));
                  else
                    out.append(ms.caps[idx].init, (size_t)ms.caps[idx].len);
                } else {
                  gcTop = gf.prev;
                  raiseError("invalid capture index");
                }
              } else
                out.push_back(c);
            } else
              out.push_back(rs[i]);
          }
        } else if (isTbl(repl)) {
          u64 key = (ms.level == 0)          ? valStr(makeStr(whole))
                    : (ms.caps[0].len == -2) ? valNum((double)((ms.caps[0].init - ms.src) + 1))
                                             : valStr(makeStr(std::string(ms.caps[0].init, (size_t)ms.caps[0].len)));
          u64 rv = getTable(repl, key);
          out += isTruthy(rv) ? toString(rv) : whole;
        } else {
          std::vector<u64> ca;
          if (ms.level == 0)
            ca.push_back(valStr(makeStr(whole)));
          else
            for (int i = 0; i < ms.level; i++)
              ca.push_back(ms.caps[i].len == -2 ? valNum((double)((ms.caps[i].init - ms.src) + 1))
                                                : valStr(makeStr(std::string(ms.caps[i].init, (size_t)ms.caps[i].len))));
          u64 rv = call(repl, ca.data(), ca.size(), 1);
          out += isTruthy(rv) ? toString(rv) : whole;
        }
      }
      if (e && e > cur)
        cur = e;
      else if (cur < ms.srcEnd)
        out.push_back(*cur++);
      else
        break;
      if (anchor)
        break;
    }
    gcTop = gf.prev;
    out.append(cur, (size_t)(ms.srcEnd - cur));
    u64 r = valStr(makeStr(out));
    setRet2(r, valNum((double)n));
    return r;
  }

  // ── io / file / os ────────────────────────────────────────────────────────
  case CF_IO_OPEN: {
    std::string path = strArg(0);
    std::string mode = (nargs >= 2 && !isNil(args[1])) ? strArg(1) : "r";
    FILE* fp = std::fopen(path.c_str(), mode.c_str());
    if (!fp) {
      int en = errno;
      ensureRet(3);
      retBuf[0] = TAG_NIL;
      retBuf[1] = valStr(makeStr(path + ": " + std::strerror(en)));
      retBuf[2] = valNum((double)en);
      nret = 3;
      return TAG_NIL;
    }
    u64 r = valFile(makeFile(fp, false));
    setRet(r);
    return r;
  }

  case CF_IO_POPEN: {
    std::string cmd = strArg(0);
    std::string mode = (nargs >= 2 && !isNil(args[1])) ? strArg(1) : "r";
    if (mode != "r" && mode != "w")
      raiseError("bad argument #2 to 'popen' (invalid mode)");
    FILE* fp = ::popen(cmd.c_str(), mode.c_str());
    if (!fp) {
      int en = errno;
      ensureRet(3);
      retBuf[0] = TAG_NIL;
      retBuf[1] = valStr(makeStr(std::strerror(en)));
      retBuf[2] = valNum((double)en);
      nret = 3;
      return TAG_NIL;
    }
    LuaFile* f = makeFile(fp, false);
    f->isPipe = true;
    u64 r = valFile(f);
    setRet(r);
    return r;
  }

  case CF_IO_CLOSE: {
    LuaFile* f = (nargs >= 1 && !isNil(args[0])) ? checkOpenFile(args[0], "close") : ioDefaultOut;
    if (f->isStd) {
      setRet2(TAG_NIL, valStr(makeStr("cannot close standard file")));
      return TAG_NIL;
    }
    bool pipe = f->isPipe;
    int rc = pipe ? ::pclose(f->fp) : std::fclose(f->fp);
    f->fp = nullptr;
    f->closed = true;
    if (pipe) {
      if (rc == -1) {
        int en = errno;
        ensureRet(3);
        retBuf[0] = TAG_NIL;
        retBuf[1] = valStr(makeStr(std::strerror(en)));
        retBuf[2] = valNum((double)en);
        nret = 3;
        return TAG_NIL;
      }
      ensureRet(3);
      if (WIFEXITED(rc)) {
        int code = WEXITSTATUS(rc);
        retBuf[0] = code == 0 ? VAL_TRUE : TAG_NIL;
        retBuf[1] = valStr(makeStr("exit"));
        retBuf[2] = valNum((double)code);
      } else if (WIFSIGNALED(rc)) {
        retBuf[0] = TAG_NIL;
        retBuf[1] = valStr(makeStr("signal"));
        retBuf[2] = valNum((double)WTERMSIG(rc));
      } else {
        retBuf[0] = TAG_NIL;
        retBuf[1] = valStr(makeStr("exit"));
        retBuf[2] = valNum((double)rc);
      }
      nret = 3;
      return retBuf[0];
    }
    if (rc == 0) {
      setRet(VAL_TRUE);
      return VAL_TRUE;
    }
    int en = errno;
    ensureRet(3);
    retBuf[0] = TAG_NIL;
    retBuf[1] = valStr(makeStr(std::strerror(en)));
    retBuf[2] = valNum((double)en);
    nret = 3;
    return TAG_NIL;
  }

  case CF_IO_READ:
    if (ioDefaultIn->closed || !ioDefaultIn->fp)
      raiseError("standard input file is closed");
    return readFileImpl(ioDefaultIn, args, nargs);

  case CF_IO_WRITE:
    if (ioDefaultOut->closed || !ioDefaultOut->fp)
      raiseError("standard output file is closed");
    if (!silentPrint || ioDefaultOut != ioStdout)
      for (u64 i = 0; i < nargs; i++) {
        std::string s = strArg(i);
        if (std::fwrite(s.data(), 1, s.size(), ioDefaultOut->fp) != s.size()) {
          int en = errno;
          setRet2(TAG_NIL, valStr(makeStr(std::strerror(en))));
          return TAG_NIL;
        }
      }
    setRet(VAL_TRUE);
    return VAL_TRUE;

  case CF_IO_FLUSH:
    if (!ioDefaultOut->closed && ioDefaultOut->fp)
      std::fflush(ioDefaultOut->fp);
    setRet(VAL_TRUE);
    return VAL_TRUE;

  case CF_IO_LINES: {
    LuaFile* f = ioDefaultIn;
    bool closeOnEof = false;
    if (nargs >= 1 && !isNil(args[0])) {
      std::string path = strArg(0);
      FILE* fp = std::fopen(path.c_str(), "r");
      if (!fp)
        raiseError("cannot open file '" + path + "' (" + std::strerror(errno) + ")");
      f = makeFile(fp, false);
      closeOnEof = true;
    }
    u64 roots[2] = {valFile(f), TAG_NIL};
    VmGcFrame gf{gcTop, roots, 2};
    gcTop = &gf;
    LuaClosure* lcl = makeClosure(linesProto);
    roots[1] = valClosure(lcl);
    lcl->upvals[0] = makeClosedUpval(roots[0]);
    lcl->upvals[1] = makeClosedUpval(valBool(closeOnEof));
    gcTop = gf.prev;
    u64 r = roots[1];
    setRet(r);
    return r;
  }

  case CF_IO_TMPFILE: {
    FILE* fp = std::tmpfile();
    if (!fp) {
      int en = errno;
      setRet2(TAG_NIL, valStr(makeStr(std::strerror(en))));
      return TAG_NIL;
    }
    u64 r = valFile(makeFile(fp, false));
    setRet(r);
    return r;
  }

  case CF_IO_TYPE: {
    u64 v = arg(0);
    if (!isFile(v)) {
      setRet(TAG_NIL);
      return TAG_NIL;
    }
    u64 r = valStr(makeStr(asFile(v)->closed ? "closed file" : "file"));
    setRet(r);
    return r;
  }

  case CF_IO_INPUT:
  case CF_IO_OUTPUT: {
    LuaFile*& def = (id == CF_IO_INPUT) ? ioDefaultIn : ioDefaultOut;
    if (nargs >= 1 && !isNil(args[0])) {
      if (isFile(args[0])) {
        def = checkOpenFile(args[0], id == CF_IO_INPUT ? "input" : "output");
      } else {
        std::string path = strArg(0);
        FILE* fp = std::fopen(path.c_str(), id == CF_IO_INPUT ? "r" : "w");
        if (!fp)
          raiseError("cannot open file '" + path + "' (" + std::strerror(errno) + ")");
        def = makeFile(fp, false);
      }
    }
    u64 r = valFile(def);
    setRet(r);
    return r;
  }

  case CF_FILE_READ: {
    LuaFile* f = checkOpenFile(arg(0), "read");
    return readFileImpl(f, nargs > 1 ? args + 1 : nullptr, nargs > 1 ? nargs - 1 : 0);
  }

  case CF_FILE_WRITE: {
    LuaFile* f = checkOpenFile(arg(0), "write");
    if (!silentPrint || f != ioStdout)
      for (u64 i = 1; i < nargs; i++) {
        std::string s = strArg(i);
        if (std::fwrite(s.data(), 1, s.size(), f->fp) != s.size()) {
          int en = errno;
          setRet2(TAG_NIL, valStr(makeStr(std::strerror(en))));
          return TAG_NIL;
        }
      }
    setRet(VAL_TRUE);
    return VAL_TRUE;
  }

  case CF_FILE_CLOSE: {
    u64 fv = arg(0);
    if (!isFile(fv))
      raiseError("bad argument #1 to 'close' (FILE* expected, got " + typeNameOf(fv) + ")");
    LuaFile* f = asFile(fv);
    if (f->closed || !f->fp) {
      if (nargs >= 2) {  // invoked as __close metamethod on already-closed file
        setRet(VAL_TRUE);
        return VAL_TRUE;
      }
      raiseError("attempt to use a closed file");
    }
    if (f->isStd) {
      setRet2(TAG_NIL, valStr(makeStr("cannot close standard file")));
      return TAG_NIL;
    }
    bool pipe = f->isPipe;
    int rc = pipe ? ::pclose(f->fp) : std::fclose(f->fp);
    f->fp = nullptr;
    f->closed = true;
    if (pipe) {
      if (rc == -1) {
        int en = errno;
        ensureRet(3);
        retBuf[0] = TAG_NIL;
        retBuf[1] = valStr(makeStr(std::strerror(en)));
        retBuf[2] = valNum((double)en);
        nret = 3;
        return TAG_NIL;
      }
      ensureRet(3);
      if (WIFEXITED(rc)) {
        int code = WEXITSTATUS(rc);
        retBuf[0] = code == 0 ? VAL_TRUE : TAG_NIL;
        retBuf[1] = valStr(makeStr("exit"));
        retBuf[2] = valNum((double)code);
      } else if (WIFSIGNALED(rc)) {
        retBuf[0] = TAG_NIL;
        retBuf[1] = valStr(makeStr("signal"));
        retBuf[2] = valNum((double)WTERMSIG(rc));
      } else {
        retBuf[0] = TAG_NIL;
        retBuf[1] = valStr(makeStr("exit"));
        retBuf[2] = valNum((double)rc);
      }
      nret = 3;
      return retBuf[0];
    }
    if (rc == 0) {
      setRet(VAL_TRUE);
      return VAL_TRUE;
    }
    int en = errno;
    ensureRet(3);
    retBuf[0] = TAG_NIL;
    retBuf[1] = valStr(makeStr(std::strerror(en)));
    retBuf[2] = valNum((double)en);
    nret = 3;
    return TAG_NIL;
  }

  case CF_FILE_FLUSH: {
    LuaFile* f = checkOpenFile(arg(0), "flush");
    if (std::fflush(f->fp) == 0) {
      setRet(VAL_TRUE);
      return VAL_TRUE;
    }
    int en = errno;
    setRet2(TAG_NIL, valStr(makeStr(std::strerror(en))));
    return TAG_NIL;
  }

  case CF_FILE_SEEK: {
    LuaFile* f = checkOpenFile(arg(0), "seek");
    int whence = SEEK_CUR;
    if (nargs >= 2 && !isNil(args[1])) {
      std::string w = strArg(1);
      if (w == "set")
        whence = SEEK_SET;
      else if (w == "cur")
        whence = SEEK_CUR;
      else if (w == "end")
        whence = SEEK_END;
      else
        raiseError("bad argument #2 to 'seek' (invalid option '" + w + "')");
    }
    long off = (nargs >= 3 && !isNil(args[2])) ? (long)numArg(2) : 0L;
    if (std::fseek(f->fp, off, whence) != 0) {
      int en = errno;
      setRet2(TAG_NIL, valStr(makeStr(std::strerror(en))));
      return TAG_NIL;
    }
    long pos = std::ftell(f->fp);
    u64 r = valNum((double)pos);
    setRet(r);
    return r;
  }

  case CF_FILE_LINES: {
    LuaFile* f = checkOpenFile(arg(0), "lines");
    u64 roots[2] = {valFile(f), TAG_NIL};
    VmGcFrame gf{gcTop, roots, 2};
    gcTop = &gf;
    LuaClosure* lcl = makeClosure(linesProto);
    roots[1] = valClosure(lcl);
    lcl->upvals[0] = makeClosedUpval(roots[0]);
    lcl->upvals[1] = makeClosedUpval(VAL_FALSE);
    gcTop = gf.prev;
    u64 r = roots[1];
    setRet(r);
    return r;
  }

  case CF_FILE_LINES_ITER: {
    LuaFile* f = checkOpenFile(arg(0), "lines");
    bool closeOnEof = isTruthy(arg(1));
    u64 fmt = valStr(makeStr("*l"));
    u64 r = readFileImpl(f, &fmt, 1);
    if (isNil(r) && closeOnEof && !f->isStd && !f->closed) {
      std::fclose(f->fp);
      f->fp = nullptr;
      f->closed = true;
    }
    return r;
  }

  case CF_FILE_TOSTRING: {
    if (!isFile(arg(0)))
      raiseError("bad argument #1 to '__tostring' (FILE* expected)");
    LuaFile* f = asFile(arg(0));
    char buf[64];
    if (f->closed || !f->fp)
      std::snprintf(buf, sizeof(buf), "file (closed)");
    else
      std::snprintf(buf, sizeof(buf), "file (%p)", (void*)f->fp);
    u64 r = valStr(makeStr(buf));
    setRet(r);
    return r;
  }

  case CF_FILE_SETVBUF: {
    LuaFile* f = checkOpenFile(arg(0), "setvbuf");
    std::string mode = strArg(1);
    int m = mode == "no" ? _IONBF : mode == "full" ? _IOFBF
                                : mode == "line"   ? _IOLBF
                                                   : -1;
    if (m < 0)
      raiseError("bad argument #2 to 'setvbuf' (invalid option)");
    size_t sz = (nargs >= 3 && !isNil(args[2])) ? (size_t)numArg(2) : BUFSIZ;
    if (std::setvbuf(f->fp, nullptr, m, sz) == 0) {
      setRet(VAL_TRUE);
      return VAL_TRUE;
    }
    setRet2(TAG_NIL, valStr(makeStr(std::strerror(errno))));
    return TAG_NIL;
  }

  case CF_OS_CLOCK: {
    u64 r = valNum((vmNowMs() - startTimeMs) * 1e-3);
    setRet(r);
    return r;
  }

  case CF_OS_TIME: {
    time_t t = 0;
    if (nargs >= 1 && !isNil(args[0])) {
      if (!isTbl(args[0]))
        raiseError("bad argument #1 to 'time' (table expected)");
      LuaTable* tbl = asTbl(args[0]);
      auto getInt = [&](const char* k, int def, bool req) -> int {
        u64 v = rawGetStr(tbl, makeStr(k));
        if (isNil(v)) {
          if (req)
            raiseError(std::string("field '") + k + "' missing in date table");
          return def;
        }
        double d = 0;
        if (!toNumberVal(v, d))
          raiseError(std::string("field '") + k + "' is not an integer");
        return (int)d;
      };
      struct tm ts{};
      ts.tm_year = getInt("year", 0, true) - 1900;
      ts.tm_mon = getInt("month", 0, true) - 1;
      ts.tm_mday = getInt("day", 0, true);
      ts.tm_hour = getInt("hour", 12, false);
      ts.tm_min = getInt("min", 0, false);
      ts.tm_sec = getInt("sec", 0, false);
      u64 dstv = rawGetStr(tbl, makeStr("isdst"));
      ts.tm_isdst = isNil(dstv) ? -1 : (isTruthy(dstv) ? 1 : 0);
      t = std::mktime(&ts);
      if (t == (time_t)-1) {
        setRet(TAG_NIL);
        return TAG_NIL;
      }
    } else {
      t = std::time(nullptr);
    }
    u64 r = valNum((double)t);
    setRet(r);
    return r;
  }

  case CF_OS_EXIT:
    std::exit(nargs >= 1 ? (int)numArg(0) : 0);

  case CF_OS_GETENV: {
    const char* val = std::getenv(strArg(0).c_str());
    u64 r = val ? valStr(makeStr(val)) : TAG_NIL;
    setRet(r);
    return r;
  }

  case CF_OS_REMOVE: {
    std::string path = strArg(0);
    if (std::remove(path.c_str()) == 0) {
      setRet(VAL_TRUE);
      return VAL_TRUE;
    }
    int en = errno;
    ensureRet(3);
    retBuf[0] = TAG_NIL;
    retBuf[1] = valStr(makeStr(path + ": " + std::strerror(en)));
    retBuf[2] = valNum((double)en);
    nret = 3;
    return TAG_NIL;
  }

  case CF_OS_RENAME: {
    std::string oldp = strArg(0), newp = strArg(1);
    if (std::rename(oldp.c_str(), newp.c_str()) == 0) {
      setRet(VAL_TRUE);
      return VAL_TRUE;
    }
    int en = errno;
    ensureRet(3);
    retBuf[0] = TAG_NIL;
    retBuf[1] = valStr(makeStr(std::strerror(en)));
    retBuf[2] = valNum((double)en);
    nret = 3;
    return TAG_NIL;
  }

  case CF_OS_TMPNAME: {
    char buf[] = "/tmp/lua_XXXXXX";
    int fd = ::mkstemp(buf);
    if (fd < 0)
      raiseError("unable to generate a unique filename");
    ::close(fd);
    u64 r = valStr(makeStr(buf));
    setRet(r);
    return r;
  }

  case CF_OS_DATE: {
    std::string fmt = (nargs >= 1 && !isNil(args[0])) ? strArg(0) : "%c";
    time_t t = (nargs >= 2 && !isNil(args[1])) ? (time_t)numArg(1) : std::time(nullptr);
    struct tm stm{};
    bool utc = (!fmt.empty() && fmt[0] == '!');
    if (utc)
      fmt.erase(fmt.begin());
    struct tm* tp = utc ? ::gmtime_r(&t, &stm) : ::localtime_r(&t, &stm);
    if (!tp) {
      setRet(TAG_NIL);
      return TAG_NIL;
    }
    if (fmt == "*t") {
      LuaTable* dt = makeTable();
      rawSetStr(dt, makeStr("year"), valNum((double)(tp->tm_year + 1900)));
      rawSetStr(dt, makeStr("month"), valNum((double)(tp->tm_mon + 1)));
      rawSetStr(dt, makeStr("day"), valNum((double)tp->tm_mday));
      rawSetStr(dt, makeStr("hour"), valNum((double)tp->tm_hour));
      rawSetStr(dt, makeStr("min"), valNum((double)tp->tm_min));
      rawSetStr(dt, makeStr("sec"), valNum((double)tp->tm_sec));
      rawSetStr(dt, makeStr("wday"), valNum((double)(tp->tm_wday + 1)));
      rawSetStr(dt, makeStr("yday"), valNum((double)(tp->tm_yday + 1)));
      rawSetStr(dt, makeStr("isdst"), valBool(tp->tm_isdst > 0));
      u64 r = valTbl(dt);
      setRet(r);
      return r;
    }
    if (fmt.empty()) {
      u64 r = valStr(makeStr(""));
      setRet(r);
      return r;
    }
    std::string out(std::max<size_t>(fmt.size() * 4 + 64, 256), '\0');
    for (;;) {
      size_t n = std::strftime(out.data(), out.size(), fmt.c_str(), tp);
      if (n > 0) {
        out.resize(n);
        break;
      }
      if (out.size() > 65536) {
        out.clear();
        break;
      }
      out.resize(out.size() * 2, '\0');
    }
    u64 r = valStr(makeStr(out));
    setRet(r);
    return r;
  }

  case CF_OS_DIFFTIME: {
    u64 r = valNum(std::difftime((time_t)numArg(0), (time_t)numArg(1)));
    setRet(r);
    return r;
  }

  case CF_OS_EXECUTE: {
    if (nargs == 0 || isNil(args[0])) {
      u64 r = valBool(std::system(nullptr) != 0);
      setRet(r);
      return r;
    }
    std::string cmd = strArg(0);
    int stat = std::system(cmd.c_str());
    if (stat == -1) {
      int en = errno;
      ensureRet(3);
      retBuf[0] = TAG_NIL;
      retBuf[1] = valStr(makeStr(std::strerror(en)));
      retBuf[2] = valNum((double)en);
      nret = 3;
      return TAG_NIL;
    }
    ensureRet(3);
    if (WIFEXITED(stat)) {
      int code = WEXITSTATUS(stat);
      retBuf[0] = code == 0 ? VAL_TRUE : TAG_NIL;
      retBuf[1] = valStr(makeStr("exit"));
      retBuf[2] = valNum((double)code);
    } else if (WIFSIGNALED(stat)) {
      retBuf[0] = TAG_NIL;
      retBuf[1] = valStr(makeStr("signal"));
      retBuf[2] = valNum((double)WTERMSIG(stat));
    } else {
      retBuf[0] = TAG_NIL;
      retBuf[1] = valStr(makeStr("exit"));
      retBuf[2] = valNum((double)stat);
    }
    nret = 3;
    return retBuf[0];
  }

  case CF_OS_SETLOCALE: {
    int cat = LC_ALL;
    if (nargs >= 2 && !isNil(args[1])) {
      std::string cs = strArg(1);
      if (cs == "all")
        cat = LC_ALL;
      else if (cs == "collate")
        cat = LC_COLLATE;
      else if (cs == "ctype")
        cat = LC_CTYPE;
      else if (cs == "monetary")
        cat = LC_MONETARY;
      else if (cs == "numeric")
        cat = LC_NUMERIC;
      else if (cs == "time")
        cat = LC_TIME;
      else
        raiseError("bad argument #2 to 'setlocale' (invalid option '" + cs + "')");
    }
    std::string loc;
    const char* lp = nullptr;
    if (nargs >= 1 && !isNil(args[0])) {
      loc = strArg(0);
      lp = loc.c_str();
    }
    const char* res = std::setlocale(cat, lp);
    u64 r = res ? valStr(makeStr(res)) : TAG_NIL;
    setRet(r);
    return r;
  }

  // ── jit (LuaJIT control) ──────────────────────────────────────────────────
  case CF_JIT_OPT_START:
    nret = 0;
    return TAG_NIL;

  case CF_JIT_ON:
  case CF_JIT_OFF: {
    bool en = (id == CF_JIT_ON);
    if (nargs == 0 || isNil(args[0])) {
      jitEnabled = en;
    } else if (isFunc(args[0])) {
      bool rec = nargs >= 2 && isTruthy(args[1]);
      auto applyProto = [&](auto&& self, LuaProto* p) -> void {
        if (en) {
          p->jitTried = false;
        } else {
          p->jitEntry = nullptr;
          p->jitTried = true;
          p->forOsr.clear();
        }
        if (rec)
          for (LuaProto* sp : p->subProtos)
            self(self, sp);
      };
      applyProto(applyProto, asClosure(args[0])->proto);
    }
    nret = 0;
    return TAG_NIL;
  }

  case CF_JIT_STATUS: {
    bool active = jitEnabled && target != nullptr;
    if (active) {
      static const char* const kFlags[] = {"fold", "cse", "dce", "fwd", "dse", "narrow", "loop", "abc", "sink", "fuse"};
      u32 n = 1 + (u32)(sizeof(kFlags) / sizeof(kFlags[0]));
      ensureRet(n);
      retBuf[0] = VAL_TRUE;
      for (u32 i = 0; i < (u32)(sizeof(kFlags) / sizeof(kFlags[0])); i++)
        retBuf[1 + i] = valStr(makeStr(kFlags[i]));
      nret = n;
      return VAL_TRUE;
    }
    setRet(VAL_FALSE);
    return VAL_FALSE;
  }

  case CF_JIT_FLUSH: {
    auto flushProto = [&](auto&& self, LuaProto* p, bool rec) -> void {
      p->jitEntry = nullptr;
      p->jitTried = false;
      p->forOsr.clear();
      p->backEdgeCount.clear();
      if (rec)
        for (LuaProto* sp : p->subProtos)
          self(self, sp, true);
    };
    if (nargs >= 1 && isFunc(args[0])) {
      bool rec = nargs >= 2 && isTruthy(args[1]);
      flushProto(flushProto, asClosure(args[0])->proto, rec);
    } else {
      for (auto& p : protos)
        flushProto(flushProto, p.get(), false);
    }
    nret = 0;
    return TAG_NIL;
  }

  // ── ffi (LuaJIT FFI) ──────────────────────────────────────────────────────
  case CF_FFI_OPEN: {
    if (ctypes.empty())
      initFfiBuiltins();
    if (!ffiTbl) {
      ffiTbl = makeTable();
      auto setF = [&](const char* k, u64 v) { rawSetStr(ffiTbl, makeStr(k), v); };
      ffiC = allocCData(CTID_VOID, CD_CLIB);
      ffiC->ptr = nullptr;
      setF("C", valCData(ffiC));
      setF("cdef", valCFunc(CF_FFI_CDEF));
      setF("new", valCFunc(CF_FFI_NEW));
      setF("typeof", valCFunc(CF_FFI_TYPEOF));
      setF("cast", valCFunc(CF_FFI_CAST));
      setF("sizeof", valCFunc(CF_FFI_SIZEOF));
      setF("alignof", valCFunc(CF_FFI_ALIGNOF));
      setF("offsetof", valCFunc(CF_FFI_OFFSETOF));
      setF("istype", valCFunc(CF_FFI_ISTYPE));
      setF("metatype", valCFunc(CF_FFI_METATYPE));
      setF("copy", valCFunc(CF_FFI_COPY));
      setF("fill", valCFunc(CF_FFI_FILL));
      setF("string", valCFunc(CF_FFI_STRING));
      setF("gc", valCFunc(CF_FFI_GC));
      setF("errno", valCFunc(CF_FFI_ERRNO));
      setF("abi", valCFunc(CF_FFI_ABI));
      setF("load", valCFunc(CF_FFI_LOAD));
      setF("os", valStr(makeStr(hostOsName())));
      setF("arch", valStr(makeStr(hostArchName())));
    }
    u64 r = valTbl(ffiTbl);
    setRet(r);
    return r;
  }

  case CF_FFI_CDEF:
    ffiCdef(strArg(0), nargs > 1 ? args + 1 : nullptr, nargs > 1 ? nargs - 1 : 0);
    nret = 0;
    return TAG_NIL;

  case CF_FFI_NEW: {
    u32 tid = ffiResolveType(arg(0), "new");
    u64 r = ffiNew(tid, nargs > 1 ? args + 1 : nullptr, nargs > 1 ? nargs - 1 : 0);
    setRet(r);
    return r;
  }

  case CF_FFI_TYPEOF: {
    u32 tid = ffiResolveType(arg(0), "typeof", nargs > 1 ? args + 1 : nullptr, nargs > 1 ? nargs - 1 : 0);
    u64 r = valCData(makeCTypeObj(tid));
    setRet(r);
    return r;
  }

  case CF_FFI_CAST: {
    u32 tid = ffiResolveType(arg(0), "cast");
    u64 r = ffiCast(tid, arg(1));
    setRet(r);
    return r;
  }

  case CF_FFI_SIZEOF: {
    u64 v = arg(0);
    if (isCData(v) && asCData(v)->kind == CD_VALUE) {
      u64 r = valNum((double)asCData(v)->byteSize);
      setRet(r);
      return r;
    }
    u32 tid = ffiResolveType(v, "sizeof");
    const CType& ct = ctypes[tid];
    if (ct.kind == CT_ARRAY && ct.isVla) {
      if (nargs < 2 || isNil(args[1])) {
        setRet(TAG_NIL);
        return TAG_NIL;
      }
      u64 r = valNum((double)((u64)numArg(1) * ctypes[ct.elemType].size));
      setRet(r);
      return r;
    }
    if (ct.kind == CT_VOID || !ct.isComplete) {
      setRet(TAG_NIL);
      return TAG_NIL;
    }
    u64 r = valNum((double)ct.size);
    setRet(r);
    return r;
  }

  case CF_FFI_ALIGNOF: {
    u32 tid = ffiResolveType(arg(0), "alignof");
    u64 r = valNum((double)ctypes[tid].align);
    setRet(r);
    return r;
  }

  case CF_FFI_OFFSETOF: {
    u32 tid = ffiResolveType(arg(0), "offsetof");
    std::string field = strArg(1);
    const CType& ct = ctypes[tid];
    if (ct.kind == CT_STRUCT || ct.kind == CT_UNION) {
      for (const CField& f : ct.fields) {
        if (f.name == field) {
          if (f.bitWidth > 0) {
            ensureRet(3);
            retBuf[0] = valNum((double)f.offset);
            retBuf[1] = valNum((double)f.bitOffset);
            retBuf[2] = valNum((double)f.bitWidth);
            nret = 3;
            return retBuf[0];
          }
          u64 r = valNum((double)f.offset);
          setRet(r);
          return r;
        }
      }
    }
    setRet(TAG_NIL);
    return TAG_NIL;
  }

  case CF_FFI_ISTYPE: {
    u32 tid = ffiResolveType(arg(0), "istype");
    u64 obj = arg(1);
    bool match = false;
    auto isSamePointee = [&](u32 ea, u32 eb) -> bool {
      if (ea == eb)
        return true;
      if (ea >= ctypes.size() || eb >= ctypes.size())
        return false;
      const CType &ca = ctypes[ea], &cb = ctypes[eb];
      if (ca.kind == CT_PTR && cb.kind == CT_PTR)
        return ca.elemType == cb.elemType;
      auto isIntKind = [](CTypeKind k) {
        return k >= CT_I8 && k <= CT_U64;
      };
      if (isIntKind(ca.kind) && isIntKind(cb.kind) && ca.size == cb.size)
        return true;
      return false;
    };
    if (isCData(obj)) {
      u32 otid = asCData(obj)->ctypeId;
      if (otid == tid) {
        match = true;
      } else if (otid < ctypes.size() && tid < ctypes.size()) {
        const CType &a = ctypes[tid], &b = ctypes[otid];
        if (a.kind == CT_PTR && b.kind == CT_PTR && isSamePointee(a.elemType, b.elemType))
          match = true;
        else if (a.kind == CT_ARRAY && b.kind == CT_ARRAY && a.elemType == b.elemType && !a.isVla && !b.isVla && a.nelem == b.nelem)
          match = true;
        else if ((a.kind == CT_STRUCT || a.kind == CT_UNION) && b.kind == CT_PTR && b.elemType == tid)
          match = true;
      }
    }
    u64 r = valBool(match);
    setRet(r);
    return r;
  }

  case CF_FFI_METATYPE: {
    u32 tid = ffiResolveType(arg(0), "metatype");
    if (nargs < 2 || !isTbl(args[1]))
      raiseError("bad argument #2 to 'ffi.metatype' (table expected)");
    CType& ct = ctypes[tid];
    if (ct.kind != CT_STRUCT && ct.kind != CT_UNION)
      raiseError("ffi.metatype: only struct/union types support metatypes");
    if (ct.metatype)
      raiseError("ffi.metatype: cannot change a protected metatable");
    LuaTable* mt = asTbl(args[1]);
    ct.metatype = mt;
    markProtoTable(mt);
    u64 idx = rawGetStr(mt, sIdx);
    if (isTbl(idx))
      markProtoTable(asTbl(idx));
    u64 r = valCData(makeCTypeObj(tid));
    setRet(r);
    return r;
  }

  case CF_FFI_COPY: {
    void* dst = ffiToRawPtr(arg(0), "copy");
    size_t srcLen = 0;
    bool srcIsStr = isStr(arg(1));
    void* src = ffiToRawPtr(arg(1), "copy", true, &srcLen);
    size_t len = 0;
    if (nargs >= 3 && !isNil(args[2]))
      len = (size_t)numArg(2);
    else if (srcIsStr)
      len = srcLen + 1;
    else
      raiseError("bad argument #3 to 'ffi.copy' (length expected)");
    if (len > 0)
      std::memcpy(dst, src, len);
    nret = 0;
    return TAG_NIL;
  }

  case CF_FFI_FILL: {
    void* dst = ffiToRawPtr(arg(0), "fill");
    size_t len = (size_t)numArg(1);
    int byte = (nargs >= 3 && !isNil(args[2])) ? ((int)numArg(2) & 0xff) : 0;
    if (len > 0)
      std::memset(dst, byte, len);
    nret = 0;
    return TAG_NIL;
  }

  case CF_FFI_STRING: {
    const char* p = (const char*)ffiToRawPtr(arg(0), "string", true);
    if (!p)
      raiseError("ffi.string: null pointer");
    std::string out;
    if (nargs >= 2 && !isNil(args[1])) {
      size_t len = (size_t)numArg(1);
      out.assign(p, len);
    } else {
      out.assign(p);
    }
    u64 r = valStr(makeStr(out));
    setRet(r);
    return r;
  }

  case CF_FFI_GC: {
    u64 v = arg(0);
    if (!isCData(v))
      raiseError("bad argument #1 to 'ffi.gc' (cdata expected)");
    LuaCData* cd = asCData(v);
    u64 fin = arg(1);
    cd->gcFin = fin;
    if (!isNil(fin) && !(cd->flags & 8u)) {
      cd->flags |= 8u;
      cd->flags &= ~4u;
      cdataFinList.push_back(cd);
    }
    setRet(v);
    return v;
  }

  case CF_FFI_ERRNO: {
    int prev = errno;
    if (nargs >= 1 && !isNil(args[0]))
      errno = (int)numArg(0);
    u64 r = valNum((double)prev);
    setRet(r);
    return r;
  }

  case CF_FFI_ABI: {
    std::string p = strArg(0);
    bool res = false;
    if (p == "64bit")
      res = sizeof(void*) == 8;
    else if (p == "32bit")
      res = sizeof(void*) == 4;
    else if (p == "le")
      res = hostIsLittleEndian();
    else if (p == "be")
      res = !hostIsLittleEndian();
    else if (p == "fpu" || p == "hardfp" || p == "gc64")
      res = true;
    u64 r = valBool(res);
    setRet(r);
    return r;
  }

  case CF_FFI_LOAD: {
    std::string name = strArg(0);
    bool global = nargs >= 2 && isTruthy(args[1]);
    void* handle = nullptr;
#ifndef RIVR_NO_DLOPEN
    int flags = RTLD_LAZY | (global ? RTLD_GLOBAL : RTLD_LOCAL);
    handle = ::dlopen(name.c_str(), flags);
    if (!handle && name.find('/') == std::string::npos && name.find(".so") == std::string::npos) {
      std::string alt = "lib" + name + ".so";
      handle = ::dlopen(alt.c_str(), flags);
      if (!handle && name == "m")
        handle = ::dlopen("libm.so.6", flags);
      if (!handle && name == "c")
        handle = ::dlopen("libc.so.6", flags);
    }
    if (!handle) {
      const char* err = ::dlerror();
      raiseError(std::string("ffi.load: cannot load '") + name + "': " + (err ? err : "unknown error"));
    }
    ffiDlHandles.push_back(handle);
#else
    (void)global;
    raiseError("ffi.load: dynamic loading disabled");
#endif
    LuaCData* clib = allocCData(CTID_VOID, CD_CLIB);
    clib->ptr = handle;
    u64 r = valCData(clib);
    setRet(r);
    return r;
  }

  case CF_FFI_CB_FREE: {
    if (!nargs || !isCData(args[0]) || !asCData(args[0])->cb)
      raiseError("bad argument #1 to 'cb:free' (callback cdata expected)");
    LuaCData* cd = asCData(args[0]);
    cd->cb->freed = true;
    cd->cb->luaFn = TAG_NIL;
    cd->cb->codePtr = nullptr;
    cd->cb->img.reset();
    cd->inlineVal = 0;
    nret = 0;
    return TAG_NIL;
  }

  case CF_FFI_CB_SET: {
    if (nargs < 2 || !isCData(args[0]) || !asCData(args[0])->cb)
      raiseError("bad argument #1 to 'cb:set' (callback cdata expected)");
    LuaCData* cd = asCData(args[0]);
    if (cd->cb->freed)
      raiseError("ffi: cannot set a freed callback");
    if (!isFunc(args[1]) && !isCFunc(args[1]) && !isCClosure(args[1]))
      raiseError("bad argument #2 to 'cb:set' (function expected)");
    cd->cb->luaFn = args[1];
    nret = 0;
    return TAG_NIL;
  }

  // ── bit (32-bit Lua numbers + 64-bit FFI cdata) ───────────────────────────
  case CF_BIT_TOBIT:
  case CF_BIT_BNOT:
  case CF_BIT_BAND:
  case CF_BIT_BOR:
  case CF_BIT_BXOR:
  case CF_BIT_LSHIFT:
  case CF_BIT_RSHIFT:
  case CF_BIT_ARSHIFT:
  case CF_BIT_ROL:
  case CF_BIT_ROR:
  case CF_BIT_TOHEX:
  case CF_BIT_BSWAP: {
    auto extractBit = [&](u64 i, u64& bitsOut, bool& isCdOut, bool& isUnsOut) {
      if (i >= nargs)
        badArg(i, "number");
      u64 v = args[i];
      if (isCData(v)) {
        LuaCData* cd = asCData(v);
        if (cd->kind != CD_VALUE || cd->ctypeId >= ctypes.size())
          badArg(i, "number");
        const CType& ct = ctypes[cd->ctypeId];
        u8* p = (u8*)cd->ptr;
        isCdOut = true;
        isUnsOut = false;
        switch (ct.kind) {
        case CT_BOOL:
          bitsOut = p[0] ? 1ull : 0ull;
          isUnsOut = true;
          return;
        case CT_I8: bitsOut = (u64)(i64)(i8)p[0]; return;
        case CT_U8:
          bitsOut = (u64)p[0];
          isUnsOut = true;
          return;
        case CT_I16: {
          i16 x;
          std::memcpy(&x, p, 2);
          bitsOut = (u64)(i64)x;
          return;
        }
        case CT_U16: {
          u16 x;
          std::memcpy(&x, p, 2);
          bitsOut = (u64)x;
          isUnsOut = true;
          return;
        }
        case CT_I32: {
          i32 x;
          std::memcpy(&x, p, 4);
          bitsOut = (u64)(i64)x;
          return;
        }
        case CT_U32: {
          u32 x;
          std::memcpy(&x, p, 4);
          bitsOut = (u64)x;
          isUnsOut = true;
          return;
        }
        case CT_ENUM: {
          if (ct.elemType == CTID_U32) {
            u32 x;
            std::memcpy(&x, p, 4);
            bitsOut = (u64)x;
            isUnsOut = true;
          } else {
            i32 x;
            std::memcpy(&x, p, 4);
            bitsOut = (u64)(i64)x;
          }
          return;
        }
        case CT_I64: {
          i64 x;
          std::memcpy(&x, p, 8);
          bitsOut = (u64)x;
          return;
        }
        case CT_U64: {
          u64 x;
          std::memcpy(&x, p, 8);
          bitsOut = x;
          isUnsOut = true;
          return;
        }
        default: badArg(i, "number");
        }
      }
      double d = 0;
      if (!toNumberVal(v, d))
        badArg(i, "number");
      isCdOut = false;
      isUnsOut = false;
      bitsOut = (u64)(i64)luaToBit(d);
    };
    if (id == CF_BIT_TOBIT) {
      u64 b = 0;
      bool ic = false, iu = false;
      extractBit(0, b, ic, iu);
      u64 r = valNum((double)(i32)(u32)b);
      setRet(r);
      return r;
    }
    if (id == CF_BIT_BNOT) {
      u64 b = 0;
      bool ic = false, iu = false;
      extractBit(0, b, ic, iu);
      u64 r = ic ? (iu ? valCData(makeCDataU64(~b)) : valCData(makeCDataI64((i64)(~b)))) : valNum((double)(~(i32)(u32)b));
      setRet(r);
      return r;
    }
    if (id == CF_BIT_BSWAP) {
      u64 b = 0;
      bool ic = false, iu = false;
      extractBit(0, b, ic, iu);
      u64 r = TAG_NIL;
      if (ic) {
        u64 sw = __builtin_bswap64(b);
        r = iu ? valCData(makeCDataU64(sw)) : valCData(makeCDataI64((i64)sw));
      } else {
        u32 v = (u32)b;
        u32 sw = __builtin_bswap32(v);
        r = valNum((double)(i32)sw);
      }
      setRet(r);
      return r;
    }
    if (id == CF_BIT_BAND || id == CF_BIT_BOR || id == CF_BIT_BXOR) {
      u64 acc = 0;
      bool anyCd = false, anyUns = false;
      extractBit(0, acc, anyCd, anyUns);
      for (u64 i = 1; i < nargs; i++) {
        u64 bi = 0;
        bool ic = false, iu = false;
        extractBit(i, bi, ic, iu);
        anyCd |= ic;
        anyUns |= iu;
        if (id == CF_BIT_BAND)
          acc &= bi;
        else if (id == CF_BIT_BOR)
          acc |= bi;
        else
          acc ^= bi;
      }
      u64 r = anyCd ? (anyUns ? valCData(makeCDataU64(acc)) : valCData(makeCDataI64((i64)acc)))
                    : valNum((double)(i32)(u32)acc);
      setRet(r);
      return r;
    }
    if (id == CF_BIT_TOHEX) {
      u64 b = 0;
      bool ic = false, iu = false;
      extractBit(0, b, ic, iu);
      int defN = ic ? 16 : 8;
      int n = defN;
      if (nargs >= 2 && !isNil(args[1])) {
        u64 nb = 0;
        bool nic = false, niu = false;
        extractBit(1, nb, nic, niu);
        n = (int)(i32)(u32)nb;
      }
      const char* digits = "0123456789abcdef";
      if (n < 0) {
        digits = "0123456789ABCDEF";
        n = -n;
      }
      if (n > 16)
        n = 16;
      std::string out((size_t)n, '0');
      u64 v = b;
      for (int i = n - 1; i >= 0; i--) {
        out[(size_t)i] = digits[v & 0xFu];
        v >>= 4;
      }
      u64 r = valStr(makeStr(out));
      setRet(r);
      return r;
    }
    // Shift / rotate ops
    u64 a0 = 0, a1 = 0;
    bool ic0 = false, iu0 = false, ic1 = false, iu1 = false;
    extractBit(0, a0, ic0, iu0);
    extractBit(1, a1, ic1, iu1);
    u64 r = TAG_NIL;
    if (ic0) {
      u32 sh = (u32)a1 & 63u;
      u64 res = 0;
      if (id == CF_BIT_LSHIFT)
        res = a0 << sh;
      else if (id == CF_BIT_RSHIFT)
        res = a0 >> sh;
      else if (id == CF_BIT_ARSHIFT)
        res = (u64)((i64)a0 >> sh);
      else if (id == CF_BIT_ROL)
        res = sh ? ((a0 << sh) | (a0 >> (64 - sh))) : a0;
      else
        res = sh ? ((a0 >> sh) | (a0 << (64 - sh))) : a0;
      r = iu0 ? valCData(makeCDataU64(res)) : valCData(makeCDataI64((i64)res));
    } else {
      u32 v = (u32)a0, sh = (u32)a1 & 31u;
      u32 res = 0;
      if (id == CF_BIT_LSHIFT)
        res = v << sh;
      else if (id == CF_BIT_RSHIFT)
        res = v >> sh;
      else if (id == CF_BIT_ARSHIFT)
        res = (u32)((i32)v >> sh);
      else if (id == CF_BIT_ROL)
        res = sh ? ((v << sh) | (v >> (32 - sh))) : v;
      else
        res = sh ? ((v >> sh) | (v << (32 - sh))) : v;
      r = valNum((double)(i32)res);
    }
    setRet(r);
    return r;
  }

  // ── bit32 (Lua 5.2, unsigned 32-bit results) ──────────────────────────────
  case CF_BIT32_BAND: {
    u32 v = 0xFFFFFFFFu;
    for (u64 i = 0; i < nargs; i++)
      v &= (u32)luaToBit(numArg(i));
    u64 r = valNum((double)v);
    setRet(r);
    return r;
  }
  case CF_BIT32_BOR: {
    u32 v = 0;
    for (u64 i = 0; i < nargs; i++)
      v |= (u32)luaToBit(numArg(i));
    u64 r = valNum((double)v);
    setRet(r);
    return r;
  }
  case CF_BIT32_BXOR: {
    u32 v = 0;
    for (u64 i = 0; i < nargs; i++)
      v ^= (u32)luaToBit(numArg(i));
    u64 r = valNum((double)v);
    setRet(r);
    return r;
  }
  case CF_BIT32_BNOT: {
    u32 v = ~(u32)luaToBit(numArg(0));
    u64 r = valNum((double)v);
    setRet(r);
    return r;
  }
  case CF_BIT32_BTEST: {
    u32 v = 0xFFFFFFFFu;
    for (u64 i = 0; i < nargs; i++)
      v &= (u32)luaToBit(numArg(i));
    u64 r = valBool(v != 0);
    setRet(r);
    return r;
  }
  case CF_BIT32_LSHIFT: {
    u32 v = (u32)luaToBit(numArg(0));
    i64 disp = (i64)numArg(1);
    u32 res = 0;
    if (disp >= 0)
      res = disp >= 32 ? 0u : (v << (u32)disp);
    else
      res = (-disp) >= 32 ? 0u : (v >> (u32)(-disp));
    u64 r = valNum((double)res);
    setRet(r);
    return r;
  }
  case CF_BIT32_RSHIFT: {
    u32 v = (u32)luaToBit(numArg(0));
    i64 disp = (i64)numArg(1);
    u32 res = 0;
    if (disp >= 0)
      res = disp >= 32 ? 0u : (v >> (u32)disp);
    else
      res = (-disp) >= 32 ? 0u : (v << (u32)(-disp));
    u64 r = valNum((double)res);
    setRet(r);
    return r;
  }
  case CF_BIT32_ARSHIFT: {
    u32 v = (u32)luaToBit(numArg(0));
    i64 disp = (i64)numArg(1);
    u32 res = 0;
    if (disp < 0)
      res = (-disp) >= 32 ? 0u : (v << (u32)(-disp));
    else if (disp >= 32)
      res = ((i32)v < 0) ? 0xFFFFFFFFu : 0u;
    else
      res = (u32)((i32)v >> (u32)disp);
    u64 r = valNum((double)res);
    setRet(r);
    return r;
  }
  case CF_BIT32_LROTATE: {
    u32 v = (u32)luaToBit(numArg(0));
    u32 d = (u32)(i32)numArg(1) & 31u;
    u32 res = d ? ((v << d) | (v >> (32 - d))) : v;
    u64 r = valNum((double)res);
    setRet(r);
    return r;
  }
  case CF_BIT32_RROTATE: {
    u32 v = (u32)luaToBit(numArg(0));
    u32 d = (u32)(i32)numArg(1) & 31u;
    u32 res = d ? ((v >> d) | (v << (32 - d))) : v;
    u64 r = valNum((double)res);
    setRet(r);
    return r;
  }
  case CF_BIT32_EXTRACT: {
    u32 v = (u32)luaToBit(numArg(0));
    i64 field = (i64)numArg(1);
    i64 width = (nargs >= 3 && !isNil(args[2])) ? (i64)numArg(2) : 1;
    if (field < 0)
      raiseError("field cannot be negative");
    if (width <= 0)
      raiseError("width must be positive");
    if (field + width > 32)
      raiseError("trying to access non-existent bits");
    u32 mask = (width == 32) ? 0xFFFFFFFFu : ((1u << (u32)width) - 1u);
    u64 r = valNum((double)((v >> (u32)field) & mask));
    setRet(r);
    return r;
  }
  case CF_BIT32_REPLACE: {
    u32 n = (u32)luaToBit(numArg(0));
    u32 v = (u32)luaToBit(numArg(1));
    i64 field = (i64)numArg(2);
    i64 width = (nargs >= 4 && !isNil(args[3])) ? (i64)numArg(3) : 1;
    if (field < 0)
      raiseError("field cannot be negative");
    if (width <= 0)
      raiseError("width must be positive");
    if (field + width > 32)
      raiseError("trying to access non-existent bits");
    u32 mask = (width == 32) ? 0xFFFFFFFFu : ((1u << (u32)width) - 1u);
    u32 res = (n & ~(mask << (u32)field)) | ((v & mask) << (u32)field);
    u64 r = valNum((double)res);
    setRet(r);
    return r;
  }
  }
  setRet(TAG_NIL);
  return TAG_NIL;
}

// ── Lexer ───────────────────────────────────────────────────────────────────
enum TokKind : u8 {
  TK_EOF = 128,
  TK_NUM,
  TK_INT64,
  TK_UINT64,
  TK_IMAG,
  TK_STR,
  TK_IDENT,
  TK_AND,
  TK_BREAK,
  TK_DO,
  TK_ELSE,
  TK_ELSEIF,
  TK_END,
  TK_FALSE,
  TK_FOR,
  TK_FUNCTION,
  TK_GOTO,
  TK_IF,
  TK_IN,
  TK_LOCAL,
  TK_NIL,
  TK_NOT,
  TK_OR,
  TK_REPEAT,
  TK_RETURN,
  TK_THEN,
  TK_TRUE,
  TK_UNTIL,
  TK_WHILE,
  TK_EQ,
  TK_NE,
  TK_LE,
  TK_GE,
  TK_CONCAT,
  TK_DOTS,
  TK_IDIV,
  TK_SHL,
  TK_SHR,
  TK_DBCOLON,
  TK_PLUS = '+',
  TK_MINUS = '-',
  TK_STAR = '*',
  TK_SLASH = '/',
  TK_MOD = '%',
  TK_POW = '^',
  TK_HASH = '#',
  TK_BAND = '&',
  TK_BOR = '|',
  TK_BXOR = '~',
  TK_LT = '<',
  TK_GT = '>',
  TK_ASSIGN = '=',
  TK_LPAREN = '(',
  TK_RPAREN = ')',
  TK_LBRACE = '{',
  TK_RBRACE = '}',
  TK_LBRACK = '[',
  TK_RBRACK = ']',
  TK_COMMA = ',',
  TK_DOT = '.',
  TK_COLON = ':',
  TK_SEMI = ';',
};

struct Lexer {
  const char* src;
  size_t pos = 0, len = 0;
  u32 line = 1;
  TokKind tok = TK_EOF;
  double num = 0;
  u64 intVal = 0;
  std::string text;
  std::string err;

  Lexer(const char* s, size_t n) : src(s), len(n) {
    // Skip shebang line
    if (len >= 2 && src[0] == '#' && src[1] == '!')
      while (pos < len && src[pos] != '\n')
        pos++;
    next();
  }
  static bool isId0(char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_' || (unsigned char)c >= 0x80; }
  static bool isDig(char c) { return c >= '0' && c <= '9'; }
  static int hexVal(char c) {
    if (c >= '0' && c <= '9')
      return c - '0';
    if (c >= 'a' && c <= 'f')
      return c - 'a' + 10;
    if (c >= 'A' && c <= 'F')
      return c - 'A' + 10;
    return -1;
  }

  // Check if src[pos..] starts a long bracket `[=[` and return # of '=' (>= 0), or -1
  int checkLongBracket() const {
    if (pos >= len || src[pos] != '[')
      return -1;
    size_t p = pos + 1;
    while (p < len && src[p] == '=')
      p++;
    if (p < len && src[p] == '[')
      return (int)(p - pos - 1);
    return -1;
  }

  bool readLongString(int eqs, std::string* out) {
    pos += (size_t)eqs + 2;  // skip `[=[`
    if (pos < len && src[pos] == '\r') {
      pos++;
      if (pos < len && src[pos] == '\n')
        pos++;
      line++;
    } else if (pos < len && src[pos] == '\n') {
      pos++;
      line++;
    }
    if (out)
      out->clear();
    while (pos < len) {
      if (src[pos] == ']') {
        size_t p = pos + 1;
        int n = 0;
        while (p < len && src[p] == '=' && n < eqs) {
          p++;
          n++;
        }
        if (n == eqs && p < len && src[p] == ']') {
          pos = p + 1;
          return true;
        }
      }
      char c = src[pos++];
      if (c == '\n')
        line++;
      if (out)
        out->push_back(c);
    }
    return false;
  }

  void next() {
    while (pos < len) {
      char c = src[pos];
      if (c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\f' || c == '\v') {
        line += (c == '\n');
        pos++;
      } else if (c == '-' && pos + 1 < len && src[pos + 1] == '-') {
        pos += 2;
        int eqs = checkLongBracket();
        if (eqs >= 0)
          readLongString(eqs, nullptr);
        else
          while (pos < len && src[pos] != '\n')
            pos++;
      } else
        break;
    }
    if (pos >= len) {
      tok = TK_EOF;
      return;
    }
    char c = src[pos];
    if (c == '[') {
      int eqs = checkLongBracket();
      if (eqs >= 0) {
        readLongString(eqs, &text);
        tok = TK_STR;
        return;
      }
    }
    if (isDig(c) || (c == '.' && pos + 1 < len && isDig(src[pos + 1]))) {
      auto checkLLSuffix = [&](size_t p, u64 val, bool canBeInt) -> bool {
        if (!canBeInt || p + 2 > len)
          return false;
        auto isL = [](char ch) { return ch == 'l' || ch == 'L'; };
        auto isU = [](char ch) { return ch == 'u' || ch == 'U'; };
        if (isL(src[p]) && isL(src[p + 1])) {
          if (p + 2 < len && isU(src[p + 2])) {
            pos = p + 3;
            intVal = val;
            tok = TK_UINT64;
            return true;
          }
          pos = p + 2;
          intVal = val;
          tok = TK_INT64;
          return true;
        }
        if (p + 3 <= len && isU(src[p]) && isL(src[p + 1]) && isL(src[p + 2])) {
          pos = p + 3;
          intVal = val;
          tok = TK_UINT64;
          return true;
        }
        return false;
      };
      if (c == '0' && pos + 1 < len && (src[pos + 1] == 'b' || src[pos + 1] == 'B')) {
        size_t p = pos + 2;
        u64 v = 0;
        bool hasDig = false;
        while (p < len && (src[p] == '0' || src[p] == '1')) {
          v = (v << 1) | (u64)(src[p++] - '0');
          hasDig = true;
        }
        if (!hasDig) {
          err = "malformed binary number";
          tok = TK_EOF;
          return;
        }
        if (checkLLSuffix(p, v, true))
          return;
        num = (double)v;
        pos = p;
        if (pos < len && (src[pos] == 'i' || src[pos] == 'I')) {
          pos++;
          tok = TK_IMAG;
          return;
        }
        tok = TK_NUM;
        return;
      }
      char* end = nullptr;
      if (c == '0' && pos + 1 < len && (src[pos + 1] == 'x' || src[pos + 1] == 'X')) {
        size_t p = pos + 2;
        bool hasDig = false, isInt = true;
        u64 iv = 0;
        while (p < len && hexVal(src[p]) >= 0) {
          hasDig = true;
          iv = (iv << 4) | (u64)hexVal(src[p]);
          p++;
        }
        if (p < len && src[p] == '.') {
          isInt = false;
          p++;
          while (p < len && hexVal(src[p]) >= 0) {
            hasDig = true;
            p++;
          }
        }
        if (!hasDig) {
          err = "malformed hexadecimal number";
          tok = TK_EOF;
          return;
        }
        if (p < len && (src[p] == 'p' || src[p] == 'P'))
          isInt = false;
        if (checkLLSuffix(p, iv, isInt))
          return;
        num = std::strtod(src + pos, &end);
      } else {
        size_t p = pos;
        bool isInt = (c != '.');
        u64 iv = 0;
        if (isInt) {
          while (p < len && isDig(src[p]))
            iv = iv * 10ull + (u64)(src[p++] - '0');
          if (p < len && (src[p] == '.' || src[p] == 'e' || src[p] == 'E'))
            isInt = false;
          if (checkLLSuffix(p, iv, isInt))
            return;
        }
        num = std::strtod(src + pos, &end);
      }
      pos = (size_t)(end - src);
      if (pos < len && (src[pos] == 'i' || src[pos] == 'I')) {
        pos++;
        tok = TK_IMAG;
        return;
      }
      tok = TK_NUM;
      return;
    }
    if (c == '"' || c == '\'') {
      pos++;
      text.clear();
      while (pos < len && src[pos] != c) {
        if (src[pos] == '\\' && pos + 1 < len) {
          pos++;
          char e = src[pos++];
          if (e == 'a')
            text.push_back('\a');
          else if (e == 'b')
            text.push_back('\b');
          else if (e == 'f')
            text.push_back('\f');
          else if (e == 'n')
            text.push_back('\n');
          else if (e == 'r')
            text.push_back('\r');
          else if (e == 't')
            text.push_back('\t');
          else if (e == 'v')
            text.push_back('\v');
          else if (e == 'z') {
            while (pos < len && (src[pos] == ' ' || src[pos] == '\t' || src[pos] == '\r' ||
                                 src[pos] == '\n' || src[pos] == '\f' || src[pos] == '\v')) {
              if (src[pos] == '\n')
                line++;
              pos++;
            }
          } else if (e == 'x') {
            if (pos + 1 >= len || hexVal(src[pos]) < 0 || hexVal(src[pos + 1]) < 0) {
              err = "hexadecimal digit expected in \\x escape";
              tok = TK_EOF;
              return;
            }
            int v = (hexVal(src[pos]) << 4) | hexVal(src[pos + 1]);
            pos += 2;
            text.push_back((char)(unsigned char)v);
          } else if (e == 'u') {
            if (pos >= len || src[pos] != '{') {
              err = "missing '{' in \\u escape";
              tok = TK_EOF;
              return;
            }
            pos++;
            u32 cp = 0;
            bool any = false;
            while (pos < len && src[pos] != '}') {
              int hv = hexVal(src[pos++]);
              if (hv < 0) {
                err = "hexadecimal digit expected in \\u escape";
                tok = TK_EOF;
                return;
              }
              any = true;
              if (cp > 0x07FFFFFFu) {
                err = "UTF-8 value too large in \\u escape";
                tok = TK_EOF;
                return;
              }
              cp = (cp << 4) | (u32)hv;
            }
            if (!any || pos >= len || src[pos] != '}') {
              err = "missing '}' in \\u escape";
              tok = TK_EOF;
              return;
            }
            pos++;
            if (!utf8Encode(cp, text, true)) {
              err = "UTF-8 value too large in \\u escape";
              tok = TK_EOF;
              return;
            }
          } else if (e == '\n') {
            line++;
            text.push_back('\n');
          } else if (e == '\r') {
            if (pos < len && src[pos] == '\n')
              pos++;
            line++;
            text.push_back('\n');
          } else if (isDig(e)) {
            int val = e - '0';
            for (int k = 0; k < 2 && pos < len && isDig(src[pos]); k++)
              val = val * 10 + (src[pos++] - '0');
            if (val > 255) {
              err = "decimal escape too large";
              tok = TK_EOF;
              return;
            }
            text.push_back((char)(unsigned char)val);
          } else
            text.push_back(e);
        } else {
          if (src[pos] == '\n')
            line++;
          text.push_back(src[pos++]);
        }
      }
      pos += (pos < len);
      tok = TK_STR;
      return;
    }
    if (isId0(c)) {
      size_t s = pos;
      while (pos < len && (isId0(src[pos]) || isDig(src[pos])))
        pos++;
      text.assign(src + s, pos - s);
      static const struct {
        const char* k;
        TokKind t;
      } kws[] = {
          {"and", TK_AND},
          {"break", TK_BREAK},
          {"do", TK_DO},
          {"else", TK_ELSE},
          {"elseif", TK_ELSEIF},
          {"end", TK_END},
          {"false", TK_FALSE},
          {"for", TK_FOR},
          {"function", TK_FUNCTION},
          {"goto", TK_GOTO},
          {"if", TK_IF},
          {"in", TK_IN},
          {"local", TK_LOCAL},
          {"nil", TK_NIL},
          {"not", TK_NOT},
          {"or", TK_OR},
          {"repeat", TK_REPEAT},
          {"return", TK_RETURN},
          {"then", TK_THEN},
          {"true", TK_TRUE},
          {"until", TK_UNTIL},
          {"while", TK_WHILE},
      };
      tok = TK_IDENT;
      for (auto& kw : kws)
        if (text == kw.k) {
          tok = kw.t;
          break;
        }
      return;
    }
    if (c == '.' && pos + 2 < len && src[pos + 1] == '.' && src[pos + 2] == '.') {
      pos += 3;
      tok = TK_DOTS;
      return;
    }
    if (pos + 1 < len) {
      char n = src[pos + 1];
      TokKind two = (c == '=' && n == '=')   ? TK_EQ
                    : (c == '~' && n == '=') ? TK_NE
                    : (c == '<' && n == '=') ? TK_LE
                    : (c == '>' && n == '=') ? TK_GE
                    : (c == '.' && n == '.') ? TK_CONCAT
                    : (c == '/' && n == '/') ? TK_IDIV
                    : (c == '<' && n == '<') ? TK_SHL
                    : (c == '>' && n == '>') ? TK_SHR
                    : (c == ':' && n == ':') ? TK_DBCOLON
                                             : TK_EOF;
      if (two != TK_EOF) {
        pos += 2;
        tok = two;
        return;
      }
    }
    tok = (TokKind)(u8)src[pos++];
  }
};

// ── Recursive-Descent Parser & Bytecode Compiler ────────────────────────────
struct Parser {
  VM& vm;
  Lexer lex;
  bool ok = true;
  std::string error;
  std::string sourceName;

  struct UvRef {
    LuaProto* proto;
    u32 uvIdx;
  };
  struct Local {
    std::string name;
    u32 reg, scope;
    bool captured = false, mutated = false, isConst = false, isClose = false;
    std::vector<UvRef> uvRefs;
    u32 infoIdx = ~0u;
  };
  struct BreakDesc {
    u32 jmpPc, closePc;
  };
  struct LoopInfo {
    u32 scope;
    std::vector<BreakDesc> breaks;
  };
  struct LabelDesc {
    std::string name;
    u32 pc, nactvar, scope, line;
  };
  struct GotoDesc {
    std::string name;
    u32 jmpPc, closePc, nactvar, scope, closeReg, line;
  };
  struct FnCtx {
    LuaProto* fn = nullptr;
    FnCtx* parent = nullptr;
    std::vector<Local> locals;
    std::vector<std::string> upvalNames;
    std::vector<u8> upvalConst;
    std::vector<std::vector<UvRef>> upvalChildRefs;
    std::vector<LoopInfo> loops;
    std::vector<LabelDesc> labels;
    std::vector<GotoDesc> pendingGotos;
    u32 freeReg = 0, scope = 0;
  };
  struct LVal {
    enum Kind : u8 { REG,
                     UPVAL,
                     GLOBAL,
                     INDEX,
                     INDEX_INT,
                     FIELD } kind = REG;
    u32 reg = 0, keyReg = 0;
    i32 localIdx = -1;
    i32 intKey = 0;
    LuaString* field = nullptr;
  };
  struct ExprRes {
    u32 reg = 0;
    bool isMult = false;
    u32 multPc = 0;  // PC of OP_CALL or OP_VARARG that can be patched for nwant
  };
  FnCtx* cur = nullptr;

  Parser(VM& v, const char* s, size_t n) : vm(v), lex(s, n) {
    if (!lex.err.empty())
      fail(lex.err);
  }
  void fail(const std::string& msg) {
    if (ok) {
      ok = false;
      error = "line " + std::to_string(lex.line) + ": " + msg;
    }
  }
  void advance() {
    lex.next();
    if (!lex.err.empty())
      fail(lex.err);
  }
  bool accept(TokKind k) {
    if (lex.tok != k)
      return false;
    advance();
    return true;
  }
  void expect(TokKind k, const char* what) {
    if (!accept(k))
      fail(std::string("expected ") + what);
  }
  u32 allocReg() {
    u32 r = cur->freeReg++;
    if (cur->freeReg > cur->fn->nregs)
      cur->fn->nregs = cur->freeReg;
    return r;
  }
  u32 allocRegs(u32 n) {
    u32 r = cur->freeReg;
    cur->freeReg += n;
    if (cur->freeReg > cur->fn->nregs)
      cur->fn->nregs = cur->freeReg;
    return r;
  }
  u16 addConst(u64 v) {
    auto& cs = cur->fn->consts;
    for (size_t i = 0; i < cs.size(); i++)
      if (cs[i] == v)
        return (u16)i;
    cs.push_back(v);
    return (u16)(cs.size() - 1);
  }
  u32 addPropIC(LuaString* key) {
    u32 id = (u32)cur->fn->propICs.size();
    PropIC ic;
    ic.key = key;
    ic.propId = vm.internProp(key);
    cur->fn->propICs.push_back(ic);
    if (!cur->loops.empty())
      cur->fn->hasFieldOpsInLoop = true;
    return id;
  }
  u32 addCallIC(u16 nwant, bool multArg = false, bool isMethod = false) {
    u32 id = (u32)cur->fn->callICs.size();
    CallIC ic;
    ic.nwant = nwant;
    ic.hasMultArg = multArg;
    ic.isMethod = isMethod;
    cur->fn->callICs.push_back(ic);
    return id;
  }
  u32 emit(u8 op, u32 a, u32 b = 0, i32 c = 0) {
    u32 pc = (u32)cur->fn->code.size();
    cur->fn->code.push_back(BC{op, (u8)a, (u16)b, c});
    cur->fn->lines.push_back(lex.line);
    if (op == OP_SETFIELD || op == OP_SELF)
      cur->fn->hasFieldOpsInLoop = true;
    if (op == OP_CALL || op == OP_TAILCALL || op == OP_TFORLOOP)
      cur->fn->hasCalls = true;
    return pc;
  }
  void patchJmp(u32 pc, u32 tgt) { cur->fn->code[pc].c = (i32)tgt - (i32)(pc + 1); }
  void patchBreaks(u32 endPc) {
    u32 lscope = cur->loops.back().scope;
    u32 minCloseReg = ~0u;
    for (const Local& loc : cur->locals)
      if (loc.scope >= lscope && (loc.captured || loc.isClose) && loc.reg < minCloseReg)
        minCloseReg = loc.reg;
    for (const BreakDesc& b : cur->loops.back().breaks) {
      if (minCloseReg != ~0u)
        cur->fn->code[b.closePc] = BC{OP_CLOSE, (u8)minCloseReg, 0, 0};
      patchJmp(b.jmpPc, endPc);
    }
    cur->loops.pop_back();
  }
  i32 findLocalIdx(FnCtx* ctx, const std::string& name) {
    for (int i = (int)ctx->locals.size() - 1; i >= 0; i--)
      if (ctx->locals[(size_t)i].name == name)
        return i;
    return -1;
  }
  void propagateMutated(LuaProto* p, u32 uvIdx) {
    p->upvalDescs[uvIdx].mutated = true;
  }
  void markLocalMutated(FnCtx* ctx, i32 li) {
    Local& loc = ctx->locals[(size_t)li];
    loc.mutated = true;
    for (const UvRef& r : loc.uvRefs)
      r.proto->upvalDescs[r.uvIdx].mutated = true;
  }
  void markUpvalMutated(FnCtx* ctx, u32 uv) {
    ctx->fn->upvalDescs[uv].mutated = true;
    for (const UvRef& r : ctx->upvalChildRefs[uv])
      r.proto->upvalDescs[r.uvIdx].mutated = true;
    if (!ctx->parent)
      return;
    const UpvalDesc& d = ctx->fn->upvalDescs[uv];
    if (d.inStack) {
      for (int i = (int)ctx->parent->locals.size() - 1; i >= 0; i--)
        if (ctx->parent->locals[(size_t)i].reg == d.idx) {
          markLocalMutated(ctx->parent, i);
          break;
        }
    } else {
      markUpvalMutated(ctx->parent, d.idx);
    }
  }
  i32 resolveUpval(FnCtx* ctx, const std::string& name) {
    if (!ctx->parent)
      return -1;
    for (size_t i = 0; i < ctx->upvalNames.size(); i++)
      if (ctx->upvalNames[i] == name)
        return (i32)i;
    i32 li = findLocalIdx(ctx->parent, name);
    if (li >= 0) {
      Local& loc = ctx->parent->locals[(size_t)li];
      loc.captured = true;
      ctx->parent->fn->capturesOwnLocals = true;
      u32 uv = (u32)ctx->fn->upvalDescs.size();
      ctx->fn->upvalDescs.push_back(UpvalDesc{true, loc.mutated, loc.reg});
      ctx->upvalNames.push_back(name);
      ctx->upvalConst.push_back(loc.isConst ? 1 : 0);
      ctx->upvalChildRefs.push_back({});
      loc.uvRefs.push_back({ctx->fn, uv});
      return (i32)uv;
    }
    i32 puv = resolveUpval(ctx->parent, name);
    if (puv >= 0) {
      bool mut = ctx->parent->fn->upvalDescs[(size_t)puv].mutated;
      u32 uv = (u32)ctx->fn->upvalDescs.size();
      ctx->fn->upvalDescs.push_back(UpvalDesc{false, mut, (u32)puv});
      ctx->upvalNames.push_back(name);
      ctx->upvalConst.push_back(ctx->parent->upvalConst[(size_t)puv]);
      ctx->upvalChildRefs.push_back({});
      ctx->parent->upvalChildRefs[(size_t)puv].push_back({ctx->fn, uv});
      // Register on originating Local so later mutations of it propagate to nested closures
      FnCtx* anc = ctx->parent;
      u32 aidx = (u32)puv;
      while (anc && anc->parent) {
        const UpvalDesc& ad = anc->fn->upvalDescs[aidx];
        if (ad.inStack) {
          for (int i = (int)anc->parent->locals.size() - 1; i >= 0; i--)
            if (anc->parent->locals[(size_t)i].reg == ad.idx) {
              anc->parent->locals[(size_t)i].uvRefs.push_back({ctx->fn, uv});
              break;
            }
          break;
        }
        aidx = ad.idx;
        anc = anc->parent;
      }
      return (i32)uv;
    }
    return -1;
  }
  u32 addLocal(const std::string& name, bool isConst = false, bool isClose = false) {
    u32 r = allocReg();
    u32 infoIdx = (u32)cur->fn->localVars.size();
    cur->fn->localVars.push_back(LocalVarInfo{name, r, (u32)cur->fn->code.size(), ~0u});
    cur->locals.push_back(Local{name, r, cur->scope, false, false, isConst || isClose, isClose, {}, infoIdx});
    return r;
  }
  void finishOpenLocalVars(u32 endPc) {
    for (const Local& loc : cur->locals)
      if (loc.infoIdx < cur->fn->localVars.size() && cur->fn->localVars[loc.infoIdx].endPc == ~0u)
        cur->fn->localVars[loc.infoIdx].endPc = endPc;
  }
  i32 resolveLexicalEnv() {
    if (i32 li = findLocalIdx(cur, "_ENV"); li >= 0)
      return (i32)cur->locals[(size_t)li].reg;
    if (i32 uv = resolveUpval(cur, "_ENV"); uv >= 0) {
      u32 r = allocReg();
      emit(OP_GETUPVAL, r, (u32)uv);
      return (i32)r;
    }
    return -1;
  }
  bool hasLexicalEnv() { return findLocalIdx(cur, "_ENV") >= 0 || resolveUpval(cur, "_ENV") >= 0; }
  bool hasActiveTBC() const {
    for (const Local& loc : cur->locals)
      if (loc.isClose)
        return true;
    return false;
  }
  void closeScopeUpvals(u32 minScope) {
    u32 minReg = ~0u;
    for (int i = (int)cur->locals.size() - 1; i >= 0 && cur->locals[(size_t)i].scope >= minScope; i--)
      if ((cur->locals[(size_t)i].captured || cur->locals[(size_t)i].isClose) && cur->locals[(size_t)i].reg < minReg)
        minReg = cur->locals[(size_t)i].reg;
    if (minReg != ~0u)
      emit(OP_CLOSE, minReg);
  }
  void leaveScopeLocals() {
    u32 minCloseReg = ~0u;
    u32 endPc = (u32)cur->fn->code.size();
    while (!cur->locals.empty() && cur->locals.back().scope == cur->scope) {
      const Local& loc = cur->locals.back();
      if (loc.infoIdx < cur->fn->localVars.size())
        cur->fn->localVars[loc.infoIdx].endPc = endPc;
      if ((loc.captured || loc.isClose) && loc.reg < minCloseReg)
        minCloseReg = loc.reg;
      cur->locals.pop_back();
    }
    while (!cur->labels.empty() && cur->labels.back().scope == cur->scope)
      cur->labels.pop_back();
    u32 newScope = cur->scope > 0 ? cur->scope - 1 : 0;
    for (size_t i = 0; i < cur->pendingGotos.size();) {
      GotoDesc& g = cur->pendingGotos[i];
      if (g.scope == cur->scope) {
        if (minCloseReg < g.closeReg)
          g.closeReg = minCloseReg;
        g.nactvar = (u32)cur->locals.size();
        g.scope = newScope;
        bool resolved = false;
        for (int li = (int)cur->labels.size() - 1; li >= 0; li--) {
          const LabelDesc& lb = cur->labels[(size_t)li];
          if (lb.scope == newScope && lb.name == g.name) {
            u32 closeR = g.closeReg;
            for (size_t k = lb.nactvar; k < cur->locals.size(); k++)
              if ((cur->locals[k].captured || cur->locals[k].isClose) && cur->locals[k].reg < closeR)
                closeR = cur->locals[k].reg;
            if (closeR != ~0u)
              cur->fn->code[g.closePc] = BC{OP_CLOSE, (u8)closeR, 0, 0};
            patchJmp(g.jmpPc, lb.pc);
            cur->fn->hasLoops = true;
            cur->pendingGotos.erase(cur->pendingGotos.begin() + (ptrdiff_t)i);
            resolved = true;
            break;
          }
        }
        if (resolved)
          continue;
      }
      i++;
    }
    cur->scope--;
    cur->freeReg = cur->locals.empty() ? 0 : cur->locals.back().reg + 1;
  }
  void popScope() {
    closeScopeUpvals(cur->scope);
    leaveScopeLocals();
  }
  bool isBlockEndAhead() const {
    Lexer probe = lex;
    while (probe.tok == TK_SEMI || probe.tok == TK_DBCOLON) {
      if (probe.tok == TK_SEMI) {
        probe.next();
      } else {
        probe.next();
        if (probe.tok != TK_IDENT)
          return false;
        probe.next();
        if (probe.tok != TK_DBCOLON)
          return false;
        probe.next();
      }
    }
    return probe.tok == TK_END || probe.tok == TK_ELSE || probe.tok == TK_ELSEIF ||
           probe.tok == TK_EOF;
  }
  void checkUnresolvedGotos() {
    if (!cur->pendingGotos.empty())
      fail("no visible label '" + cur->pendingGotos[0].name + "' for <goto>");
  }
  void patchMultWant(const ExprRes& er, u16 nwant) {
    if (!er.isMult)
      return;
    BC& bc = cur->fn->code[er.multPc];
    if (bc.op == OP_CALL || bc.op == OP_TAILCALL)
      cur->fn->callICs[(size_t)bc.c].nwant = nwant;
    else if (bc.op == OP_VARARG)
      bc.b = nwant;
    if (nwant != MULTRET && (u32)bc.a + (u32)nwant > cur->fn->nregs)
      cur->fn->nregs = (u32)bc.a + (u32)nwant;
  }
  u32 exprTo(u32 dst) {
    ExprRes er = parseExprEx();
    if (er.reg != dst)
      emit(OP_MOVE, dst, er.reg);
    return dst;
  }

  LuaProto* parseFuncBody(const std::string& name, bool isMethod) {
    LuaProto* fn = vm.makeProto(name);
    fn->source = sourceName;
    fn->lineDefined = lex.line;
    FnCtx ctx;
    ctx.fn = fn;
    ctx.parent = cur;
    cur = &ctx;
    if (isMethod) {
      addLocal("self");
      fn->nparams++;
    }
    expect(TK_LPAREN, "'('");
    if (lex.tok != TK_RPAREN)
      do {
        if (accept(TK_DOTS)) {
          fn->isVararg = true;
          break;
        }
        if (lex.tok != TK_IDENT) {
          fail("expected param");
          break;
        }
        addLocal(lex.text);
        fn->nparams++;
        advance();
      } while (accept(TK_COMMA));
    expect(TK_RPAREN, "')'");
    parseBlock();
    fn->lastLineDefined = lex.line;
    expect(TK_END, "'end'");
    checkUnresolvedGotos();
    closeScopeUpvals(0);
    emit(OP_RET, 0, 0);
    finishOpenLocalVars((u32)fn->code.size());
    fn->upvalNames = ctx.upvalNames;
    threadCondJumps(fn);
    cur = ctx.parent;
    return fn;
  }

  static void threadCondJumps(LuaProto* fn) {
    size_t nc = fn->code.size();
    for (size_t pc = 0; pc < nc; pc++) {
      BC& bc = fn->code[pc];
      if (bc.op != OP_JMPF && bc.op != OP_JMPT)
        continue;
      ptrdiff_t tgt = (ptrdiff_t)pc + 1 + bc.c;
      for (int hop = 0; hop < 8 && tgt >= 0 && (size_t)tgt < nc; hop++) {
        const BC& tb = fn->code[(size_t)tgt];
        if ((tb.op == OP_JMPF || tb.op == OP_JMPT) && tb.a == bc.a) {
          ptrdiff_t next = (tb.op == bc.op) ? (tgt + 1 + tb.c) : (tgt + 1);
          if (next == tgt)
            break;
          tgt = next;
        } else
          break;
      }
      bc.c = (i32)(tgt - (ptrdiff_t)pc - 1);
    }
  }

  u32 emitClosure(LuaProto* sub) {
    u32 idx = (u32)cur->fn->subProtos.size();
    cur->fn->subProtos.push_back(sub);
    u32 r = allocReg();
    emit(OP_CLOSURE, r, idx);
    return r;
  }

  u32 parseTableCtor() {
    expect(TK_LBRACE, "'{'");
    // Fast-path detection for pure small positional array constructors `{ e1, ..., ek }` (1..4 elems)
    // Emit elements first if pure positional, or fall back to NEWTABLE + SETI/SETFIELD/SETTABLE.
    // To keep parser single-pass and simple: check if we can detect pure small array on the fly.
    u32 t = allocReg();
    u32 newTblPc = emit(OP_NEWTABLE, t);
    i64 arrIdx = 1;
    bool pureSmallArr = true;
    std::vector<u32> arrElemRegs;
    u32 savedStart = cur->freeReg;
    while (ok && lex.tok != TK_RBRACE && lex.tok != TK_EOF) {
      if (accept(TK_LBRACK)) {
        pureSmallArr = false;
        u32 saved = cur->freeReg;
        u32 kr = parseExpr();
        expect(TK_RBRACK, "']'");
        expect(TK_ASSIGN, "'='");
        u32 vr = parseExpr();
        emit(OP_SETTABLE, t, kr, (i32)vr);
        cur->freeReg = saved;
      } else {
        Lexer snap = lex;
        std::string key = lex.text;
        if (lex.tok == TK_IDENT && (lex.next(), accept(TK_ASSIGN))) {
          pureSmallArr = false;
          u32 saved = cur->freeReg;
          u32 vr = parseExpr();
          u32 ic = addPropIC(vm.makeStr(key));
          emit(OP_SETFIELD, t, ic, (i32)vr);
          cur->freeReg = saved;
        } else {
          lex = snap;
          u32 saved = cur->freeReg;
          ExprRes er = parseExprEx();
          bool isLast = !(lex.tok == TK_COMMA || lex.tok == TK_SEMI) ||
                        (lex.tok == TK_COMMA && false);  // check after comma below
          bool hasSep = accept(TK_COMMA) || accept(TK_SEMI);
          isLast = (lex.tok == TK_RBRACE);
          if (isLast && er.isMult) {
            patchMultWant(er, MULTRET);
            if (pureSmallArr && !arrElemRegs.empty()) {
              cur->fn->code[newTblPc] = BC{OP_LOADK, (u8)t, addConst(TAG_NIL), 0};
              emit(OP_NEWARR, t, (u32)arrElemRegs.size(), (i32)savedStart);
              arrElemRegs.clear();
            }
            pureSmallArr = false;
            emit(OP_SETLIST, t, (u32)arrIdx, 0);  // 0 = MULTRET starting at arrIdx
            cur->freeReg = savedStart;
            break;
          }
          if (pureSmallArr && arrIdx <= 4) {
            u32 slotReg = savedStart + (u32)(arrIdx - 1);
            if (cur->freeReg <= slotReg)
              cur->freeReg = slotReg + 1;
            if (cur->freeReg > cur->fn->nregs)
              cur->fn->nregs = cur->freeReg;
            if (er.reg != slotReg)
              emit(OP_MOVE, slotReg, er.reg);
            cur->freeReg = slotReg + 1;
            arrElemRegs.push_back(slotReg);
            arrIdx++;
            if (!hasSep)
              break;
            continue;
          }
          if (pureSmallArr && !arrElemRegs.empty()) {
            // Exceeded 4 elems: flush previous elements with OP_SETI
            for (size_t i = 0; i < arrElemRegs.size(); i++)
              emit(OP_SETI, t, (u32)(i + 1), (i32)arrElemRegs[i]);
            arrElemRegs.clear();
            pureSmallArr = false;
          }
          emit(OP_SETI, t, (u32)arrIdx++, (i32)er.reg);
          cur->freeReg = saved;
          if (!hasSep)
            break;
          continue;
        }
      }
      if (!accept(TK_COMMA) && !accept(TK_SEMI))
        break;
    }
    expect(TK_RBRACE, "'}'");
    if (pureSmallArr && !arrElemRegs.empty()) {
      // Replace the initial OP_NEWTABLE with a NOP (MOVE t, t? No, erase it if nothing jumps to it, or rewrite!)
      // Wait: code between newTblPc and end has evaluated expressions into savedStart..savedStart+k-1.
      // Replacing newTblPc with LOADK/NOP is safe because no branch targets inside an expression jump to newTblPc!
      // Actually emit OP_NEWARR at the end and change newTblPc to OP_MOVE t, t (eliminated by SSA) or OP_LOADK nil!
      cur->fn->code[newTblPc] = BC{OP_LOADK, (u8)t, addConst(TAG_NIL), 0};
      emit(OP_NEWARR, t, (u32)arrElemRegs.size(), (i32)savedStart);
      cur->freeReg = savedStart;
    } else if (!arrElemRegs.empty()) {
      // Shouldn't happen since pureSmallArr handles it, but just in case:
      for (size_t i = 0; i < arrElemRegs.size(); i++)
        emit(OP_SETI, t, (u32)(i + 1), (i32)arrElemRegs[i]);
      cur->freeReg = savedStart;
    }
    return t;
  }

  bool isCallStart() const { return lex.tok == TK_LPAREN || lex.tok == TK_STR || lex.tok == TK_LBRACE; }

  ExprRes parseCallArgs(u32 base, bool hasSelf) {
    u32 nargs = hasSelf ? 1 : 0;
    bool multArg = false;
    u32 callLine = lex.line;
    if (accept(TK_LPAREN)) {
      if (lex.tok != TK_RPAREN) {
        for (;;) {
          u32 ar = allocReg(), saved = cur->freeReg;
          ExprRes er = parseExprEx();
          bool more = accept(TK_COMMA);
          if (!more && er.isMult) {
            patchMultWant(er, MULTRET);
            multArg = true;
            cur->freeReg = saved;
            break;
          }
          if (er.reg != ar)
            emit(OP_MOVE, ar, er.reg);
          cur->freeReg = saved;
          nargs++;
          if (!more)
            break;
        }
      }
      callLine = lex.line;
      expect(TK_RPAREN, "')'");
    } else if (lex.tok == TK_STR) {
      callLine = lex.line;
      u32 ar = allocReg();
      emit(OP_LOADK, ar, addConst(valStr(vm.makeStr(lex.text))));
      lex.next();
      nargs++;
    } else if (lex.tok == TK_LBRACE) {
      callLine = lex.line;
      u32 ar = allocReg(), saved = cur->freeReg;
      u32 tr = parseTableCtor();
      if (tr != ar)
        emit(OP_MOVE, ar, tr);
      cur->freeReg = saved;
      nargs++;
    } else {
      fail("expected function arguments");
    }
    u32 ic = addCallIC(1, multArg, hasSelf);
    u32 pc = emit(OP_CALL, base, nargs, (i32)ic);
    cur->fn->lines[pc] = callLine;
    cur->freeReg = base + 1;
    return {base, true, pc};
  }

  ExprRes parsePostfix(LVal* outLv, bool* isCall) {
    if (isCall)
      *isCall = false;
    // Direct math.* / bit.* intrinsic recognition when global (not shadowed, no lexical _ENV)
    if (!outLv && lex.tok == TK_IDENT && (lex.text == "math" || lex.text == "bit") &&
        findLocalIdx(cur, lex.text) < 0 && resolveUpval(cur, lex.text) < 0 && !hasLexicalEnv()) {
      std::string mod = lex.text;
      Lexer snap = lex;
      advance();
      if (accept(TK_DOT) && lex.tok == TK_IDENT) {
        std::string m = lex.text;
        advance();
        int iid = -1;
        if (mod == "math")
          iid = m == "sqrt" ? IN_SQRT : m == "abs" ? IN_ABS
                                    : m == "floor" ? IN_FLOOR
                                    : m == "min"   ? IN_MIN
                                    : m == "max"   ? IN_MAX
                                                   : -1;
        else
          iid = m == "tobit" ? IN_BIT_TOBIT : m == "bnot"  ? IN_BIT_BNOT
                                          : m == "bswap"   ? IN_BIT_BSWAP
                                          : m == "band"    ? IN_BIT_BAND
                                          : m == "bor"     ? IN_BIT_BOR
                                          : m == "bxor"    ? IN_BIT_BXOR
                                          : m == "lshift"  ? IN_BIT_LSHIFT
                                          : m == "rshift"  ? IN_BIT_RSHIFT
                                          : m == "arshift" ? IN_BIT_ARSHIFT
                                          : m == "rol"     ? IN_BIT_ROL
                                          : m == "ror"     ? IN_BIT_ROR
                                                           : -1;
        if (iid >= 0 && accept(TK_LPAREN)) {
          u32 want = intrinArity(iid), base = cur->freeReg, n = 0;
          bool anyMult = false;
          if (lex.tok != TK_RPAREN)
            do {
              u32 ar = allocReg(), saved = cur->freeReg;
              ExprRes er = parseExprEx();
              if (er.isMult && lex.tok == TK_RPAREN)
                anyMult = true;
              if (er.reg != ar)
                emit(OP_MOVE, ar, er.reg);
              cur->freeReg = saved;
              n++;
            } while (accept(TK_COMMA));
          if (!anyMult && n == want && accept(TK_RPAREN)) {
            cur->freeReg = base;
            u32 dst = allocReg();
            emit(OP_INTRIN, dst, base, iid);
            if (isCall)
              *isCall = true;
            return {dst, false, 0};
          }
        }
      }
      lex = snap;
    }

    ExprRes res{0, false, 0};
    LVal lv;
    bool hasLv = false;
    bool isPrefix = false;
    if (lex.tok == TK_NUM) {
      res.reg = allocReg();
      emit(OP_LOADK, res.reg, addConst(valNum(lex.num)));
      lex.next();
    } else if (lex.tok == TK_INT64 || lex.tok == TK_UINT64) {
      u64 cv = (lex.tok == TK_UINT64) ? valCData(vm.makeCDataU64(lex.intVal)) : valCData(vm.makeCDataI64((i64)lex.intVal));
      res.reg = allocReg();
      emit(OP_LOADK, res.reg, addConst(cv));
      lex.next();
    } else if (lex.tok == TK_IMAG) {
      u64 cv = valCData(vm.makeCDataComplex(0.0, lex.num));
      res.reg = allocReg();
      emit(OP_LOADK, res.reg, addConst(cv));
      lex.next();
    } else if (lex.tok == TK_STR) {
      res.reg = allocReg();
      emit(OP_LOADK, res.reg, addConst(valStr(vm.makeStr(lex.text))));
      lex.next();
    } else if (lex.tok == TK_NIL || lex.tok == TK_TRUE || lex.tok == TK_FALSE) {
      u64 v = lex.tok == TK_NIL ? TAG_NIL : valBool(lex.tok == TK_TRUE);
      lex.next();
      res.reg = allocReg();
      emit(OP_LOADK, res.reg, addConst(v));
    } else if (accept(TK_DOTS)) {
      res.reg = allocReg();
      res.multPc = emit(OP_VARARG, res.reg, 1);
      res.isMult = true;
    } else if (lex.tok == TK_LBRACE) {
      res.reg = parseTableCtor();
    } else if (accept(TK_FUNCTION)) {
      res.reg = emitClosure(parseFuncBody("<anon>", false));
    } else if (accept(TK_LPAREN)) {
      isPrefix = true;
      ExprRes inner = parseExprEx();
      expect(TK_RPAREN, "')'");
      // Parentheses adjust multi-return to 1 value!
      res = {inner.reg, false, 0};
    } else if (lex.tok == TK_IDENT) {
      isPrefix = true;
      std::string name = lex.text;
      lex.next();
      if (i32 li = findLocalIdx(cur, name); li >= 0) {
        res.reg = cur->locals[(size_t)li].reg;
        lv = {LVal::REG, res.reg, 0, li, 0, nullptr};
        hasLv = true;
      } else if (i32 uv = resolveUpval(cur, name); uv >= 0) {
        lv = {LVal::UPVAL, (u32)uv, 0, -1, 0, nullptr};
        hasLv = true;
        if (!outLv || lex.tok == TK_DOT || lex.tok == TK_LBRACK || lex.tok == TK_COLON || isCallStart()) {
          res.reg = allocReg();
          emit(OP_GETUPVAL, res.reg, (u32)uv);
        }
      } else if (name == "_ENV") {
        res.reg = allocReg();
        emit(OP_GETENV, res.reg);
        lv = {LVal::REG, res.reg, 0, -1, 0, nullptr};
        hasLv = true;
      } else if (i32 envReg = resolveLexicalEnv(); envReg >= 0) {
        LuaString* fld = vm.makeStr(name);
        lv = {LVal::FIELD, (u32)envReg, 0, -1, 0, fld};
        hasLv = true;
        if (!outLv || lex.tok == TK_DOT || lex.tok == TK_LBRACK || lex.tok == TK_COLON || isCallStart()) {
          res.reg = allocReg();
          u32 ic = addPropIC(fld);
          emit(OP_GETFIELD, res.reg, (u32)envReg, (i32)ic);
          hasLv = false;
        }
      } else {
        u32 gid = vm.internGlobal(name);
        if (name == "setfenv" || name == "getfenv" || name == "debug")
          cur->fn->hasCustomEnv = true;
        lv = {LVal::GLOBAL, gid, 0, -1, 0, nullptr};
        hasLv = true;
        if (!outLv || lex.tok == TK_DOT || lex.tok == TK_LBRACK || lex.tok == TK_COLON || isCallStart()) {
          res.reg = allocReg();
          emit(OP_GETGLOBAL, res.reg, gid);
        }
      }
    } else {
      fail("unexpected token in expression");
      return {allocReg(), false, 0};
    }

    auto materializeLv = [&]() {
      if (!hasLv)
        return;
      if (lv.kind == LVal::INDEX) {
        u32 r = allocReg();
        emit(OP_GETTABLE, r, lv.reg, (i32)lv.keyReg);
        res = {r, false, 0};
      } else if (lv.kind == LVal::INDEX_INT) {
        u32 r = allocReg();
        emit(OP_GETI, r, lv.reg, lv.intKey);
        res = {r, false, 0};
      } else if (lv.kind == LVal::FIELD) {
        u32 r = allocReg();
        u32 ic = addPropIC(lv.field);
        emit(OP_GETFIELD, r, lv.reg, (i32)ic);
        res = {r, false, 0};
      }
      hasLv = false;
    };

    while (ok && isPrefix && (lex.tok == TK_DOT || lex.tok == TK_LBRACK || lex.tok == TK_COLON || isCallStart())) {
      materializeLv();
      if (accept(TK_DOT)) {
        if (lex.tok != TK_IDENT) {
          fail("expected field");
          break;
        }
        LuaString* fld = vm.makeStr(lex.text);
        lex.next();
        if (outLv && lex.tok != TK_DOT && lex.tok != TK_LBRACK && lex.tok != TK_COLON && !isCallStart()) {
          lv = {LVal::FIELD, res.reg, 0, -1, 0, fld};
          hasLv = true;
          break;
        }
        u32 dst = allocReg();
        u32 ic = addPropIC(fld);
        emit(OP_GETFIELD, dst, res.reg, (i32)ic);
        res = {dst, false, 0};
        if (isCall)
          *isCall = false;
      } else if (accept(TK_LBRACK)) {
        // Check for constant positive integer literal index `[1]`, `[2]`, `[3]`
        Lexer snap = lex;
        i32 constInt = 0;
        if (lex.tok == TK_NUM && lex.num >= 1.0 && lex.num <= 32767.0 && (double)(i32)lex.num == lex.num) {
          i32 k = (i32)lex.num;
          lex.next();
          if (accept(TK_RBRACK))
            constInt = k;
          else
            lex = snap;
        }
        if (constInt > 0) {
          if (outLv && lex.tok != TK_DOT && lex.tok != TK_LBRACK && lex.tok != TK_COLON && !isCallStart()) {
            lv = {LVal::INDEX_INT, res.reg, 0, -1, constInt, nullptr};
            hasLv = true;
            break;
          }
          u32 dst = allocReg();
          emit(OP_GETI, dst, res.reg, constInt);
          res = {dst, false, 0};
        } else {
          u32 kr = parseExpr();
          expect(TK_RBRACK, "']'");
          if (outLv && lex.tok != TK_DOT && lex.tok != TK_LBRACK && lex.tok != TK_COLON && !isCallStart()) {
            lv = {LVal::INDEX, res.reg, kr, -1, 0, nullptr};
            hasLv = true;
            break;
          }
          u32 dst = allocReg();
          emit(OP_GETTABLE, dst, res.reg, (i32)kr);
          res = {dst, false, 0};
        }
        if (isCall)
          *isCall = false;
      } else if (accept(TK_COLON)) {
        if (lex.tok != TK_IDENT) {
          fail("expected method name");
          break;
        }
        LuaString* mname = vm.makeStr(lex.text);
        lex.next();
        u32 base = allocRegs(2);  // base = fn, base+1 = self
        u32 ic = addPropIC(mname);
        emit(OP_SELF, base, res.reg, (i32)ic);
        res = parseCallArgs(base, true);
        if (isCall)
          *isCall = true;
      } else {
        u32 base = allocReg();
        emit(OP_MOVE, base, res.reg);
        res = parseCallArgs(base, false);
        if (isCall)
          *isCall = true;
      }
    }
    if (outLv)
      *outLv = hasLv ? lv : LVal{LVal::REG, res.reg, 0, -1, 0, nullptr};
    return res;
  }

  ExprRes parsePow() {
    u32 saved = cur->freeReg;
    ExprRes lhs = parsePostfix(nullptr, nullptr);
    if (accept(TK_POW)) {
      ExprRes rhs = parseUnary();  // right-associative, higher precedence than unary -!
      cur->freeReg = saved;
      u32 dst = allocReg();
      emit(OP_POW, dst, lhs.reg, (i32)rhs.reg);
      return {dst, false, 0};
    }
    return lhs;
  }

  ExprRes parseUnary() {
    u8 uop = accept(TK_MINUS) ? OP_NEG : accept(TK_NOT) ? OP_NOT
                                     : accept(TK_HASH)  ? OP_LEN
                                     : accept(TK_BXOR)  ? OP_BNOT
                                                        : 255;
    if (uop != 255) {
      u32 saved = cur->freeReg;
      ExprRes r = parseUnary();
      cur->freeReg = saved;
      u32 dst = allocReg();
      emit(uop, dst, r.reg);
      return {dst, false, 0};
    }
    return parsePow();
  }

  static int binPrec(TokKind k) {
    if (k == TK_OR)
      return 1;
    if (k == TK_AND)
      return 2;
    if (k == TK_EQ || k == TK_NE || k == TK_LT || k == TK_LE || k == TK_GT || k == TK_GE)
      return 3;
    if (k == TK_BOR)
      return 4;
    if (k == TK_BXOR)
      return 5;
    if (k == TK_BAND)
      return 6;
    if (k == TK_SHL || k == TK_SHR)
      return 7;
    if (k == TK_CONCAT)
      return 8;
    if (k == TK_PLUS || k == TK_MINUS)
      return 9;
    if (k == TK_STAR || k == TK_SLASH || k == TK_IDIV || k == TK_MOD)
      return 10;
    return 0;
  }

  ExprRes parseBin(int minPrec) {
    u32 saved = cur->freeReg;
    ExprRes lhs = parseUnary();
    while (ok) {
      TokKind op = lex.tok;
      int prec = binPrec(op);
      if (prec < minPrec)
        break;
      u32 opLine = lex.line;
      advance();
      if (op == TK_AND || op == TK_OR) {
        u32 res = (lhs.reg >= saved) ? lhs.reg : allocReg();
        if (res != lhs.reg)
          emit(OP_MOVE, res, lhs.reg);
        u32 jpc = emit(op == TK_AND ? OP_JMPF : OP_JMPT, res, 0, 0), rhsSaved = cur->freeReg;
        ExprRes rhs = parseBin(prec + 1);
        if (rhs.reg != res)
          emit(OP_MOVE, res, rhs.reg);
        cur->freeReg = rhsSaved;
        patchJmp(jpc, (u32)cur->fn->code.size());
        lhs = {res, false, 0};
        continue;
      }
      ExprRes rhs = parseBin(op == TK_CONCAT ? prec : prec + 1);
      cur->freeReg = saved;
      u32 dst = allocReg();
      u32 opPc = 0;
      if (op == TK_GT)
        opPc = emit(OP_LT, dst, rhs.reg, (i32)lhs.reg);
      else if (op == TK_GE)
        opPc = emit(OP_LE, dst, rhs.reg, (i32)lhs.reg);
      else {
        u8 b = op == TK_PLUS ? OP_ADD : op == TK_MINUS ? OP_SUB
                                    : op == TK_STAR    ? OP_MUL
                                    : op == TK_SLASH   ? OP_DIV
                                    : op == TK_IDIV    ? OP_IDIV
                                    : op == TK_MOD     ? OP_MOD
                                    : op == TK_BAND    ? OP_BAND
                                    : op == TK_BOR     ? OP_BOR
                                    : op == TK_BXOR    ? OP_BXOR
                                    : op == TK_SHL     ? OP_SHL
                                    : op == TK_SHR     ? OP_SHR
                                    : op == TK_CONCAT  ? OP_CONCAT
                                    : op == TK_EQ      ? OP_EQ
                                    : op == TK_NE      ? OP_NE
                                    : op == TK_LT      ? OP_LT
                                                       : OP_LE;
        opPc = emit(b, dst, lhs.reg, (i32)rhs.reg);
      }
      cur->fn->lines[opPc] = opLine;
      lhs = {dst, false, 0};
    }
    return lhs;
  }

  ExprRes parseExprEx() { return parseBin(1); }
  u32 parseExpr() { return parseBin(1).reg; }

  // Evaluate a comma-separated explist into contiguous registers `[base .. base + nwant - 1]`
  void parseExplistTo(u32 base, u32 nwant) {
    u32 count = 0;
    for (;;) {
      u32 dst = base + count;
      if (cur->freeReg <= dst)
        cur->freeReg = dst + 1;
      if (cur->freeReg > cur->fn->nregs)
        cur->fn->nregs = cur->freeReg;
      u32 saved = cur->freeReg;
      ExprRes er = parseExprEx();
      bool more = accept(TK_COMMA);
      if (!more && er.isMult && count < nwant) {
        u16 want = (u16)(nwant - count);
        patchMultWant(er, want);
        if (er.reg != dst)
          for (u16 k = 0; k < want; k++)
            emit(OP_MOVE, dst + k, er.reg + k);
        cur->freeReg = base + nwant;
        if (cur->freeReg > cur->fn->nregs)
          cur->fn->nregs = cur->freeReg;
        return;
      }
      if (count < nwant && er.reg != dst)
        emit(OP_MOVE, dst, er.reg);
      cur->freeReg = saved;
      count++;
      if (!more)
        break;
    }
    while (count < nwant) {
      emit(OP_LOADK, base + count, addConst(TAG_NIL));
      count++;
    }
    cur->freeReg = base + nwant;
    if (cur->freeReg > cur->fn->nregs)
      cur->fn->nregs = cur->freeReg;
  }

  void parseStmt() {
    u32 baseFree = cur->locals.empty() ? 0 : cur->locals.back().reg + 1;
    cur->freeReg = baseFree;
    if (accept(TK_SEMI))
      return;
    if (accept(TK_DBCOLON)) {
      if (lex.tok != TK_IDENT) {
        fail("expected label name");
        return;
      }
      std::string lname = lex.text;
      u32 lline = lex.line;
      advance();
      expect(TK_DBCOLON, "'::'");
      for (const LabelDesc& ex : cur->labels)
        if (ex.scope == cur->scope && ex.name == lname) {
          fail("label '" + lname + "' already defined on line " + std::to_string(ex.line));
          return;
        }
      LabelDesc lb{lname, (u32)cur->fn->code.size(), (u32)cur->locals.size(), cur->scope, lline};
      cur->labels.push_back(lb);
      bool endAhead = isBlockEndAhead();
      for (size_t i = 0; i < cur->pendingGotos.size();) {
        const GotoDesc& g = cur->pendingGotos[i];
        if (g.scope == cur->scope && g.name == lname) {
          if (g.nactvar < lb.nactvar && !endAhead) {
            fail("<goto " + lname + "> jumps into the scope of local '" + cur->locals[g.nactvar].name + "'");
            return;
          }
          if (g.closeReg != ~0u)
            cur->fn->code[g.closePc] = BC{OP_CLOSE, (u8)g.closeReg, 0, 0};
          patchJmp(g.jmpPc, lb.pc);
          cur->pendingGotos.erase(cur->pendingGotos.begin() + (ptrdiff_t)i);
        } else {
          i++;
        }
      }
      return;
    }
    if (accept(TK_GOTO)) {
      if (lex.tok != TK_IDENT) {
        fail("<name> expected after 'goto'");
        return;
      }
      std::string lname = lex.text;
      u32 gline = lex.line;
      advance();
      for (int i = (int)cur->labels.size() - 1; i >= 0; i--) {
        const LabelDesc& lb = cur->labels[(size_t)i];
        if (lb.scope == cur->scope && lb.name == lname) {
          u32 minCloseReg = ~0u;
          for (size_t k = lb.nactvar; k < cur->locals.size(); k++)
            if ((cur->locals[k].captured || cur->locals[k].isClose) && cur->locals[k].reg < minCloseReg)
              minCloseReg = cur->locals[k].reg;
          if (minCloseReg != ~0u)
            emit(OP_CLOSE, minCloseReg);
          patchJmp(emit(OP_JMP, 0, 0, 0), lb.pc);
          cur->fn->hasLoops = true;
          return;
        }
      }
      u32 closePc = emit(OP_CLOSE, 0, 1);  // b=1 => NOP unless patched when crossing scope with upvals/<close>
      u32 jmpPc = emit(OP_JMP, 0, 0, 0);
      cur->pendingGotos.push_back(GotoDesc{lname, jmpPc, closePc, (u32)cur->locals.size(), cur->scope, ~0u, gline});
      return;
    }
    if (accept(TK_DO)) {
      cur->scope++;
      parseBlock();
      expect(TK_END, "'end'");
      popScope();
      return;
    }
    if (accept(TK_IF)) {
      std::vector<u32> ends;
      do {
        u32 cond = parseExpr();
        cur->freeReg = baseFree;
        expect(TK_THEN, "'then'");
        u32 jf = emit(OP_JMPF, cond, 0, 0);
        cur->scope++;
        parseBlock();
        popScope();
        if (lex.tok == TK_ELSEIF || lex.tok == TK_ELSE)
          ends.push_back(emit(OP_JMP, 0, 0, 0));
        patchJmp(jf, (u32)cur->fn->code.size());
      } while (accept(TK_ELSEIF));
      if (accept(TK_ELSE)) {
        cur->scope++;
        parseBlock();
        popScope();
      }
      expect(TK_END, "'end'");
      for (u32 j : ends)
        patchJmp(j, (u32)cur->fn->code.size());
      return;
    }
    if (accept(TK_WHILE)) {
      cur->fn->hasLoops = true;
      u32 start = (u32)cur->fn->code.size(), cond = parseExpr();
      cur->freeReg = baseFree;
      expect(TK_DO, "'do'");
      u32 jf = emit(OP_JMPF, cond, 0, 0);
      cur->scope++;
      cur->loops.push_back({cur->scope, {}});
      parseBlock();
      popScope();
      expect(TK_END, "'end'");
      patchJmp(emit(OP_JMP, 0, 0, 0), start);
      u32 endPc = (u32)cur->fn->code.size();
      patchJmp(jf, endPc);
      patchBreaks(endPc);
      return;
    }
    if (accept(TK_REPEAT)) {
      cur->fn->hasLoops = true;
      u32 start = (u32)cur->fn->code.size();
      cur->scope++;
      cur->loops.push_back({cur->scope, {}});
      parseBlock();
      expect(TK_UNTIL, "'until'");
      u32 cond = parseExpr();
      closeScopeUpvals(cur->scope);
      patchJmp(emit(OP_JMPF, cond, 0, 0), start);
      patchBreaks((u32)cur->fn->code.size());
      // Pop locals without emitting a second OP_CLOSE
      leaveScopeLocals();
      return;
    }
    if (accept(TK_FOR)) {
      cur->fn->hasLoops = true;
      if (lex.tok != TK_IDENT) {
        fail("expected loop var");
        return;
      }
      std::string firstVar = lex.text;
      advance();
      if (accept(TK_ASSIGN)) {
        // Numeric for: `for var = start, lim [, step] do ... end`
        cur->scope++;
        u32 base = allocReg(), rLim = allocReg(), rStep = allocReg(), saved = cur->freeReg;
        exprTo(base);
        cur->freeReg = saved;
        expect(TK_COMMA, "','");
        exprTo(rLim);
        cur->freeReg = saved;
        if (accept(TK_COMMA)) {
          exprTo(rStep);
          cur->freeReg = saved;
        } else
          emit(OP_LOADK, rStep, addConst(valNum(1.0)));
        expect(TK_DO, "'do'");
        u32 fvInfo = (u32)cur->fn->localVars.size();
        cur->fn->localVars.push_back(LocalVarInfo{firstVar, base, (u32)cur->fn->code.size(), ~0u});
        cur->locals.push_back({firstVar, base, cur->scope, false, true, false, false, {}, fvInfo});
        cur->locals.push_back({"(l)", rLim, cur->scope, false, false, false, false, {}, ~0u});
        cur->locals.push_back({"(s)", rStep, cur->scope, false, false, false, false, {}, ~0u});
        u32 prep = emit(OP_FORPREP, base, 0, 0), body = (u32)cur->fn->code.size();
        cur->loops.push_back({cur->scope, {}});
        parseBlock();
        expect(TK_END, "'end'");
        closeScopeUpvals(cur->scope);
        patchJmp(emit(OP_FORLOOP, base, 0, 0), body);
        u32 endPc = (u32)cur->fn->code.size();
        patchJmp(prep, endPc);
        patchBreaks(endPc);
        leaveScopeLocals();
      } else {
        // Generic for: `for v1, v2, ... in explist do ... end`
        std::vector<std::string> vars = {firstVar};
        while (accept(TK_COMMA)) {
          if (lex.tok != TK_IDENT) {
            fail("expected loop var");
            return;
          }
          vars.push_back(lex.text);
          advance();
        }
        expect(TK_IN, "'in'");
        cur->scope++;
        u32 base = allocRegs(3);  // f, s, var
        parseExplistTo(base, 3);
        expect(TK_DO, "'do'");
        cur->locals.push_back({"(f)", base, cur->scope, false, false, false, false, {}, ~0u});
        cur->locals.push_back({"(s)", base + 1, cur->scope, false, false, false, false, {}, ~0u});
        cur->locals.push_back({"(v)", base + 2, cur->scope, false, true, false, false, {}, ~0u});
        for (const std::string& vn : vars)
          addLocal(vn);
        u32 jmpToLoop = emit(OP_JMP, 0, 0, 0);
        u32 bodyPc = (u32)cur->fn->code.size();
        cur->loops.push_back({cur->scope, {}});
        parseBlock();
        expect(TK_END, "'end'");
        closeScopeUpvals(cur->scope);
        patchJmp(jmpToLoop, (u32)cur->fn->code.size());
        u32 tforPc = emit(OP_TFORLOOP, base, (u32)vars.size(), 0);
        patchJmp(tforPc, bodyPc);
        u32 endPc = (u32)cur->fn->code.size();
        patchBreaks(endPc);
        leaveScopeLocals();
      }
      return;
    }
    if (accept(TK_BREAK)) {
      if (cur->loops.empty()) {
        fail("'break' outside loop");
        return;
      }
      u32 closePc = emit(OP_CLOSE, 0, 1);
      u32 jmpPc = emit(OP_JMP, 0, 0, 0);
      cur->loops.back().breaks.push_back(BreakDesc{jmpPc, closePc});
      return;
    }
    if (accept(TK_RETURN)) {
      if (lex.tok == TK_END || lex.tok == TK_ELSE || lex.tok == TK_ELSEIF || lex.tok == TK_UNTIL || lex.tok == TK_EOF || lex.tok == TK_SEMI) {
        closeScopeUpvals(0);
        emit(OP_RET, 0, 0);
      } else {
        u32 base = cur->freeReg;
        u32 cnt = 0;
        bool isMult = false;
        bool isTailCall = false;
        for (;;) {
          u32 dst = base + cnt;
          if (cur->freeReg <= dst)
            cur->freeReg = dst + 1;
          if (cur->freeReg > cur->fn->nregs)
            cur->fn->nregs = cur->freeReg;
          u32 saved = cur->freeReg;
          ExprRes er = parseExprEx();
          bool more = accept(TK_COMMA);
          if (!more && er.isMult) {
            patchMultWant(er, MULTRET);
            if (cnt == 0 && cur->fn->code[er.multPc].op == OP_CALL && !hasActiveTBC()) {
              cur->fn->code[er.multPc].op = OP_TAILCALL;
              cur->fn->hasTailCall = true;
              isTailCall = true;
            }
            isMult = true;
            cur->freeReg = saved;
            break;
          }
          if (er.reg != dst)
            emit(OP_MOVE, dst, er.reg);
          cur->freeReg = saved;
          cnt++;
          if (!more)
            break;
        }
        if (!isTailCall) {
          closeScopeUpvals(0);
          if (isMult)
            emit(OP_RET, base, MULTRET, (i32)cnt);
          else
            emit(OP_RET, base, cnt);
        }
      }
      accept(TK_SEMI);
      return;
    }
    if (accept(TK_FUNCTION)) {
      if (lex.tok != TK_IDENT) {
        fail("expected function name");
        return;
      }
      std::string rootName = lex.text, fullName = rootName;
      lex.next();
      std::vector<std::string> fields;
      bool isMethod = false;
      while (accept(TK_DOT)) {
        if (lex.tok != TK_IDENT) {
          fail("expected field name");
          return;
        }
        fields.push_back(lex.text);
        fullName += "." + lex.text;
        lex.next();
      }
      if (accept(TK_COLON)) {
        if (lex.tok != TK_IDENT) {
          fail("expected method name");
          return;
        }
        fields.push_back(lex.text);
        fullName += ":" + lex.text;
        isMethod = true;
        lex.next();
      }
      LuaProto* fn = parseFuncBody(fullName, isMethod);
      u32 fr = emitClosure(fn);
      if (fields.empty()) {
        if (i32 li = findLocalIdx(cur, rootName); li >= 0) {
          if (cur->locals[(size_t)li].isConst) {
            fail("attempt to assign to const variable '" + rootName + "'");
            return;
          }
          markLocalMutated(cur, li);
          emit(OP_MOVE, cur->locals[(size_t)li].reg, fr);
        } else if (i32 uv = resolveUpval(cur, rootName); uv >= 0) {
          if (cur->upvalConst[(size_t)uv]) {
            fail("attempt to assign to const variable '" + rootName + "'");
            return;
          }
          markUpvalMutated(cur, (u32)uv);
          emit(OP_SETUPVAL, fr, (u32)uv);
        } else if (i32 envReg = resolveLexicalEnv(); envReg >= 0) {
          u32 ic = addPropIC(vm.makeStr(rootName));
          emit(OP_SETFIELD, (u32)envReg, ic, (i32)fr);
        } else {
          emit(OP_SETGLOBAL, fr, vm.internGlobal(rootName));
        }
      } else {
        u32 tr = allocReg();
        if (i32 li = findLocalIdx(cur, rootName); li >= 0)
          emit(OP_MOVE, tr, cur->locals[(size_t)li].reg);
        else if (i32 uv = resolveUpval(cur, rootName); uv >= 0)
          emit(OP_GETUPVAL, tr, (u32)uv);
        else if (i32 envReg = resolveLexicalEnv(); envReg >= 0) {
          u32 ic = addPropIC(vm.makeStr(rootName));
          emit(OP_GETFIELD, tr, (u32)envReg, (i32)ic);
        } else
          emit(OP_GETGLOBAL, tr, vm.internGlobal(rootName));
        for (size_t i = 0; i + 1 < fields.size(); i++) {
          u32 ic = addPropIC(vm.makeStr(fields[i]));
          emit(OP_GETFIELD, tr, tr, (i32)ic);
        }
        u32 ic = addPropIC(vm.makeStr(fields.back()));
        emit(OP_SETFIELD, tr, ic, (i32)fr);
      }
      return;
    }
    if (accept(TK_LOCAL)) {
      if (accept(TK_FUNCTION)) {
        if (lex.tok != TK_IDENT) {
          fail("expected function name");
          return;
        }
        std::string name = lex.text;
        lex.next();
        u32 reg = addLocal(name);
        LuaProto* fn = parseFuncBody(name, false);
        u32 idx = (u32)cur->fn->subProtos.size();
        cur->fn->subProtos.push_back(fn);
        emit(OP_CLOSURE, reg, idx);
        return;
      }
      struct DeclVar {
        std::string name;
        bool isConst = false;
        bool isClose = false;
      };
      std::vector<DeclVar> decls;
      do {
        if (lex.tok != TK_IDENT) {
          fail("expected local name");
          return;
        }
        DeclVar dv{lex.text, false, false};
        advance();
        if (accept(TK_LT)) {
          if (lex.tok != TK_IDENT) {
            fail("expected variable attribute name");
            return;
          }
          std::string attr = lex.text;
          advance();
          expect(TK_GT, "'>'");
          if (attr == "const")
            dv.isConst = true;
          else if (attr == "close") {
            dv.isConst = true;
            dv.isClose = true;
          } else {
            fail("unknown attribute '" + attr + "'");
            return;
          }
        }
        decls.push_back(std::move(dv));
      } while (accept(TK_COMMA));
      u32 dstBase = baseFree;
      if (accept(TK_ASSIGN))
        parseExplistTo(dstBase, (u32)decls.size());
      else
        for (size_t i = 0; i < decls.size(); i++)
          emit(OP_LOADK, dstBase + (u32)i, addConst(TAG_NIL));
      cur->freeReg = dstBase;
      for (const DeclVar& dv : decls) {
        u32 r = addLocal(dv.name, dv.isConst, dv.isClose);
        if (dv.isClose) {
          cur->fn->hasTBC = true;
          emit(OP_TBC, r);
        }
      }
      return;
    }

    // Call statement or multi-assignment
    LVal firstLv;
    bool isCall = false;
    ExprRes firstRes = parsePostfix(&firstLv, &isCall);
    if (isCall && lex.tok != TK_ASSIGN && lex.tok != TK_COMMA) {
      patchMultWant(firstRes, 0);
      return;
    }
    std::vector<LVal> lvs = {firstLv};
    while (accept(TK_COMMA)) {
      LVal lv;
      parsePostfix(&lv, nullptr);
      lvs.push_back(lv);
    }
    expect(TK_ASSIGN, "'='");
    auto emitStoreLv = [&](const LVal& lv, u32 vr) {
      if (lv.kind == LVal::REG) {
        if (lv.localIdx >= 0) {
          if (cur->locals[(size_t)lv.localIdx].isConst) {
            fail("attempt to assign to const variable '" + cur->locals[(size_t)lv.localIdx].name + "'");
            return;
          }
          markLocalMutated(cur, lv.localIdx);
        }
        if (lv.reg != vr)
          emit(OP_MOVE, lv.reg, vr);
      } else if (lv.kind == LVal::UPVAL) {
        if (cur->upvalConst[lv.reg]) {
          fail("attempt to assign to const variable '" + cur->upvalNames[lv.reg] + "'");
          return;
        }
        markUpvalMutated(cur, lv.reg);
        emit(OP_SETUPVAL, vr, lv.reg);
      } else if (lv.kind == LVal::GLOBAL) {
        emit(OP_SETGLOBAL, vr, lv.reg);
      } else if (lv.kind == LVal::INDEX_INT) {
        emit(OP_SETI, lv.reg, (u32)lv.intKey, (i32)vr);
      } else if (lv.kind == LVal::FIELD) {
        u32 ic = addPropIC(lv.field);
        emit(OP_SETFIELD, lv.reg, ic, (i32)vr);
      } else {
        emit(OP_SETTABLE, lv.reg, lv.keyReg, (i32)vr);
      }
    };
    if (lvs.size() == 1) {
      u32 saved = cur->freeReg;
      ExprRes er = parseExprEx();
      u32 vr = er.reg;
      if (lex.tok == TK_COMMA) {
        if (vr < saved) {
          u32 tmp = allocReg();
          emit(OP_MOVE, tmp, vr);
          vr = tmp;
        }
        u32 keep = std::max(cur->freeReg, vr + 1);
        cur->freeReg = keep;
        if (cur->freeReg > cur->fn->nregs)
          cur->fn->nregs = cur->freeReg;
        while (accept(TK_COMMA)) {
          parseExprEx();
          cur->freeReg = keep;
        }
      }
      emitStoreLv(lvs[0], vr);
      cur->freeReg = saved;
      return;
    }
    u32 rhsBase = cur->freeReg;
    parseExplistTo(rhsBase, (u32)lvs.size());
    for (int i = (int)lvs.size() - 1; i >= 0; i--)
      emitStoreLv(lvs[(size_t)i], rhsBase + (u32)i);
  }

  void parseBlock() {
    while (ok && lex.tok != TK_EOF && lex.tok != TK_END && lex.tok != TK_ELSE && lex.tok != TK_ELSEIF && lex.tok != TK_UNTIL)
      parseStmt();
  }

  LuaProto* compileChunk(const std::string& name) {
    sourceName = name;
    LuaProto* fn = vm.makeProto(name);
    fn->source = name;
    fn->lineDefined = 0;
    fn->isVararg = true;
    FnCtx ctx;
    ctx.fn = fn;
    cur = &ctx;
    parseBlock();
    fn->lastLineDefined = lex.line;
    if (lex.tok != TK_EOF)
      fail("unexpected trailing token");
    checkUnresolvedGotos();
    closeScopeUpvals(0);
    emit(OP_RET, 0, 0);
    finishOpenLocalVars((u32)fn->code.size());
    threadCondJumps(fn);
    cur = nullptr;
    return ok ? fn : nullptr;
  }
};

LuaProto* VM::compileStringChunk(const std::string& src, const std::string& name, std::string& errOut) {
  Parser P(*this, src.data(), src.size());
  LuaProto* chunk = P.compileChunk(name);
  if (!chunk)
    errOut = P.error;
  return chunk;
}

// ── Unified Bytecode Interpreter (Normal & Stackful Coroutine) ──────────────
u64 VM::execBytecode(LuaThread* th, LuaClosure* cl, const u64* args, u64 nargs, const u64* deoptRegs, size_t startPc) {
  std::vector<u64>& stk = th ? th->vstack : vstack;
  size_t& top = th ? th->vtop : vtop;
  Upval*& uvHead = th ? th->openUpvals : openUpvals;
  HookState& hs = th ? th->hook : hook;

  auto ensureStack = [&](size_t need) {
    if (need > stk.size()) {
      u64* oldData = stk.data();
      stk.resize(std::max(stk.size() * 2, need + 256), TAG_NIL);
      rebaseOpenUpvals(uvHead, oldData, stk.data());
    }
  };
  auto pushThreadFrame = [&](LuaClosure* fcl, const u64* a, u64 na) {
    LuaProto* ffn = fcl->proto;
    size_t fbase = th->vtop;
    ensureStack(fbase + ffn->nregs + 2);
    u64* fR = th->vstack.data() + fbase;
    th->vtop = fbase + ffn->nregs;
    for (u32 i = 0; i < ffn->nregs; i++)
      fR[i] = TAG_NIL;
    for (u32 i = 0; i < ffn->nparams && i < na; i++)
      fR[i] = a[i];
    if (ffn->elemICs.size() < ffn->code.size())
      ffn->elemICs.resize(ffn->code.size());
    CallFrame cf;
    cf.cl = fcl;
    cf.base = fbase;
    cf.pc = 0;
    if (ffn->isVararg && na > ffn->nparams)
      cf.varargs.assign(a + ffn->nparams, a + na);
    th->frames.push_back(std::move(cf));
  };
  auto deliverToTop = [&](const u64* vals, u64 nv) {
    CallFrame& caller = th->frames.back();
    u64* cR = th->vstack.data() + caller.base;
    if (caller.callKind == 1) {
      caller.callKind = 0;
      u64 first = nv > 0 ? vals[0] : TAG_NIL;
      if (!isNil(first)) {
        cR[caller.retDst + 2] = first;
        cR[caller.retDst + 3] = first;
        for (u16 k = 1; k < caller.nwant; k++)
          cR[caller.retDst + 3 + k] = k < nv ? vals[k] : TAG_NIL;
        caller.pc = (size_t)((ptrdiff_t)caller.pc + caller.tforOff);
      }
      return;
    }
    if (caller.callKind == 2 || caller.callKind == 3) {
      bool neg = (caller.callKind == 3);
      caller.callKind = 0;
      bool b = nv > 0 && isTruthy(vals[0]);
      cR[caller.retDst] = valBool(neg ? !b : b);
      return;
    }
    if (caller.callKind == 4) {
      caller.callKind = 0;
      u64 r = nv > 0 ? vals[0] : TAG_NIL;
      if (isNum(r))
        r = valStr(makeStr(toString(r)));
      if (caller.nwant == MULTRET) {
        setRet(r);
      } else if (caller.nwant >= 1) {
        cR[caller.retDst] = r;
        for (u16 k = 1; k < caller.nwant; k++)
          cR[caller.retDst + k] = TAG_NIL;
      }
      return;
    }
    if (caller.callKind == 5) {
      caller.callKind = 0;
      if (caller.nwant == MULTRET) {
        size_t cnt = std::max<size_t>(3, nv);
        ensureRet(cnt);
        for (size_t k = 0; k < cnt; k++)
          retBuf[k] = k < nv ? vals[k] : TAG_NIL;
        nret = (u32)cnt;
      } else if (caller.nwant >= 1) {
        for (u16 k = 0; k < caller.nwant; k++)
          cR[caller.retDst + k] = k < nv ? vals[k] : TAG_NIL;
      }
      return;
    }
    if (caller.callKind == 6) {
      caller.callKind = 0;
      u32 total = (u32)nv + 1;
      ensureRet(total);
      retBuf[0] = VAL_TRUE;
      for (u64 k = 0; k < nv; k++)
        retBuf[1 + k] = vals[k];
      nret = total;
      if (caller.nwant == 1)
        cR[caller.retDst] = VAL_TRUE;
      else if (caller.nwant > 1 && caller.nwant != MULTRET) {
        cR[caller.retDst] = VAL_TRUE;
        for (u16 k = 1; k < caller.nwant; k++)
          cR[caller.retDst + k] = k < total ? retBuf[k] : TAG_NIL;
      }
      return;
    }
    if (caller.nwant == MULTRET) {
      ensureRet(nv);
      for (u64 k = 0; k < nv; k++)
        retBuf[k] = vals[k];
      nret = (u32)nv;
    } else if (caller.nwant == 1) {
      cR[caller.retDst] = nv > 0 ? vals[0] : TAG_NIL;
    } else if (caller.nwant > 1) {
      for (u16 k = 0; k < caller.nwant; k++)
        cR[caller.retDst + k] = k < nv ? vals[k] : TAG_NIL;
    }
  };

  LuaProto* fn = nullptr;
  size_t base = 0, pc = 0, n = 0;
  const BC* code = nullptr;
  const u64* K = nullptr;
  std::vector<u64> tailVarargs;
  const u64* varargPtr = nullptr;
  u64 nvarargs = 0;
  bool warmingLoop = false;

  auto syncThreadFrame = [&]() {
    const CallFrame& fr = th->frames.back();
    cl = fr.cl;
    fn = cl->proto;
    base = fr.base;
    pc = fr.pc;
    n = fn->code.size();
    code = fn->code.data();
    K = fn->consts.data();
    varargPtr = fr.varargs.empty() ? nullptr : fr.varargs.data();
    nvarargs = fr.varargs.size();
  };
  auto pushMetaCall = [&](u64 mm, const u64* margs, u64 mnargs, u16 dst, u16 nwant, u8 ckind = 0, bool isTail = false) -> bool {
    std::vector<u64> wargs;
    const u64* ap = margs;
    u64 na = mnargs;
    while (isTbl(mm) || isUserdata(mm) || (isCData(mm) && asCData(mm)->kind == CD_VALUE && getMetaEvent(mm, sCall) != TAG_NIL)) {
      u64 cm = getMetaEvent(mm, sCall);
      if (cm == TAG_NIL)
        return false;
      std::vector<u64> nw(na + 1);
      nw[0] = mm;
      for (u64 k = 0; k < na; k++)
        nw[k + 1] = ap[k];
      wargs = std::move(nw);
      ap = wargs.data();
      na = wargs.size();
      mm = cm;
    }
    if (!isFunc(mm))
      return false;
    if (isTail) {
      closeUpvalsIn(th->openUpvals, th->vstack.data() + base);
      th->vtop = base;
      th->frames.pop_back();
    } else {
      CallFrame& fr = th->frames.back();
      fr.pc = pc;
      fr.callKind = ckind;
      fr.retDst = dst;
      fr.nwant = nwant;
    }
    pushThreadFrame(asClosure(mm), ap, na);
    syncThreadFrame();
    if (__builtin_expect((hs.mask & HOOK_CALL) != 0, 0))
      fireHook(hs, isTail ? "tail call" : "call");
    return true;
  };
  auto threadGetTable = [&](u64 obj, u64 key, u16 dst, ElemIC* eic) {
    if (isCData(obj)) {
      stk[base + dst] = cdataGet(asCData(obj), key, eic);
      return;
    }
    for (int depth = 0; depth < 100; depth++) {
      if (isTbl(obj)) {
        LuaTable* t = asTbl(obj);
        u64 v = rawGet(t, key);
        if (v != TAG_NIL || !(t->flags & TF_HAS_META)) {
          stk[base + dst] = v;
          return;
        }
      }
      u64 mm = getMetaEvent(obj, sIdx);
      if (mm == TAG_NIL) {
        if (isTbl(obj)) {
          stk[base + dst] = TAG_NIL;
          return;
        }
        raiseError("attempt to index a " + typeNameOf(obj) + " value");
      }
      if (isTbl(mm)) {
        obj = mm;
        continue;
      }
      u64 a[2] = {obj, key};
      if (pushMetaCall(mm, a, 2, dst, 1))
        return;
      th->frames.back().pc = pc;
      stk[base + dst] = call(mm, a, 2, 1);
      return;
    }
    raiseError("loop in gettable");
  };
  auto threadSetTable = [&](u64 obj, u64 key, u64 val, ElemIC* eic) {
    if (isCData(obj)) {
      cdataSet(asCData(obj), key, val, eic);
      return;
    }
    for (int depth = 0; depth < 100; depth++) {
      if (isTbl(obj)) {
        LuaTable* t = asTbl(obj);
        if (!(t->flags & TF_HAS_META) || rawGet(t, key) != TAG_NIL) {
          rawSet(t, key, val);
          return;
        }
      }
      u64 mm = getMetaEvent(obj, sNewIdx);
      if (mm == TAG_NIL) {
        if (isTbl(obj)) {
          rawSet(asTbl(obj), key, val);
          return;
        }
        raiseError("attempt to index a " + typeNameOf(obj) + " value");
      }
      if (isTbl(mm)) {
        obj = mm;
        continue;
      }
      u64 a[3] = {obj, key, val};
      if (pushMetaCall(mm, a, 3, 0, 0))
        return;
      th->frames.back().pc = pc;
      call(mm, a, 3, 0);
      return;
    }
    raiseError("loop in settable");
  };

  if (th) {
    if (!th->started) {
      th->started = true;
      pushThreadFrame(th->entryFn, args, nargs);
    } else {
      if (th->frames.empty()) {
        ensureRet(nargs);
        for (u64 k = 0; k < nargs; k++)
          retBuf[k] = args[k];
        nret = (u32)nargs;
        th->status = CORO_DEAD;
        return TAG_NIL;
      }
      deliverToTop(args, nargs);
    }
    if (th->frames.empty()) {
      th->status = CORO_DEAD;
      return TAG_NIL;
    }
    syncThreadFrame();
  } else {
    fn = cl->proto;
    base = top;
    ensureStack(base + fn->nregs + 2);
    u64* R0 = stk.data() + base;
    top = base + fn->nregs;
    if (deoptRegs) {
      for (u32 i = 0; i < fn->nregs; i++)
        R0[i] = deoptRegs[i];
    } else {
      for (u32 i = 0; i < fn->nregs; i++)
        R0[i] = TAG_NIL;
      for (u32 i = 0; i < fn->nparams && i < nargs; i++)
        R0[i] = args[i];
    }
    varargPtr = (nargs > fn->nparams) ? (args + fn->nparams) : nullptr;
    nvarargs = (nargs > fn->nparams) ? (nargs - fn->nparams) : 0;
    if (fn->elemICs.size() < fn->code.size())
      fn->elemICs.resize(fn->code.size());
    code = fn->code.data();
    K = fn->consts.data();
    pc = startPc;
    n = fn->code.size();
    bool isTopChunk = (fn->name == "<chunk>" || (!fn->name.empty() && fn->name[0] == '@'));
    warmingLoop = (!isTopChunk && fn->hasLoops && fn->hasFieldOpsInLoop && !fn->jitEntry && !fn->jitTried);
    if (warmingLoop)
      interpWarmupDepth++;
    const char* cn = pendingCallName;
    const char* cnw = pendingCallNameWhat;
    pendingCallName = nullptr;
    pendingCallNameWhat = nullptr;
    interpStack.push_back({cl, pc, base, varargPtr, nvarargs, cn, cnw});
    if (__builtin_expect((hs.mask & HOOK_CALL) != 0, 0) && !deoptRegs)
      fireHook(hs, "call");
  }

  auto finishInterp = [&](u64 rv) -> u64 {
    if (__builtin_expect((hs.mask & HOOK_RET) != 0, 0))
      fireHook(hs, "return");
    closeTBCLevel(nullptr, base, false);
    interpStack.pop_back();
    if (warmingLoop)
      interpWarmupDepth--;
    closeUpvalsIn(uvHead, stk.data() + base);
    top = base;
    return rv;
  };
  auto popThreadFrame = [&]() -> bool {
    if (__builtin_expect((hs.mask & HOOK_RET) != 0, 0))
      fireHook(hs, "return");
    bool wasPcall = th->frames.back().isPcall;
    closeTBCLevel(th, base, false);
    closeUpvalsIn(th->openUpvals, th->vstack.data() + base);
    th->vtop = base;
    th->frames.pop_back();
    if (wasPcall) {
      u32 nr = nret;
      ensureRet(nr + 1);
      for (u32 k = nr; k > 0; k--)
        retBuf[k] = retBuf[k - 1];
      retBuf[0] = VAL_TRUE;
      nret = nr + 1;
    }
    if (th->frames.empty()) {
      th->status = CORO_DEAD;
      return false;
    }
    deliverToTop(retBuf.data(), nret);
    syncThreadFrame();
    return true;
  };

  for (;;) {
    if (pc >= n) {
      nret = 0;
      if (!th)
        return finishInterp(TAG_NIL);
      if (!popThreadFrame())
        return TAG_NIL;
      continue;
    }
    if (__builtin_expect((hs.mask & (HOOK_LINE | HOOK_COUNT)) != 0, 0)) {
      if (th)
        th->frames.back().pc = pc + 1;
      else
        interpStack.back().pc = pc;
      if ((hs.mask & HOOK_COUNT) && --hs.counter == 0) {
        hs.counter = hs.count;
        fireHook(hs, "count");
      }
      if (hs.mask & HOOK_LINE) {
        u32 curLine = pc < fn->lines.size() ? fn->lines[pc] : 0;
        if (curLine != 0 && curLine != hs.lastLine) {
          hs.lastLine = curLine;
          fireHook(hs, "line", (i64)curLine);
        }
      }
    }
    const BC bc = code[pc++];
    u64* R = stk.data() + base;
    switch (bc.op) {
    case OP_LOADK: R[bc.a] = K[bc.b]; break;
    case OP_MOVE: R[bc.a] = R[bc.b]; break;
    case OP_GETENV: {
      LuaTable* env = cl->env ? cl->env : globalTbl;
      R[bc.a] = valTbl(env);
      break;
    }
    case OP_GETGLOBAL: {
      LuaTable* env = cl->env;
      if (!env)
        R[bc.a] = globalVals[bc.b];
      else if (th)
        threadGetTable(valTbl(env), valStr(globalNames[bc.b]), bc.a, nullptr);
      else
        R[bc.a] = getTable(valTbl(env), valStr(globalNames[bc.b]));
      break;
    }
    case OP_SETGLOBAL: {
      LuaTable* env = cl->env;
      if (!env)
        globalVals[bc.b] = R[bc.a];
      else if (th)
        threadSetTable(valTbl(env), valStr(globalNames[bc.b]), R[bc.a], nullptr);
      else
        setTable(valTbl(env), valStr(globalNames[bc.b]), R[bc.a]);
      break;
    }
    case OP_GETUPVAL: R[bc.a] = *cl->upvals[bc.b]->loc; break;
    case OP_SETUPVAL: *cl->upvals[bc.b]->loc = R[bc.a]; break;
    case OP_CLOSE:
      if (bc.b == 0) {
        closeTBCLevel(th, base + bc.a, false);
        R = stk.data() + base;
        closeUpvalsIn(uvHead, R + bc.a);
      }
      break;
    case OP_TBC: {
      u64 tv = R[bc.a];
      markTBCVal(tv);
      if (isTruthy(tv)) {
        if (th)
          th->tbcList.push_back(base + bc.a);
        else
          tbcList.push_back(TbcSlot{base + bc.a, nullptr, bc.a});
      }
      break;
    }
    case OP_CLOSURE: {
      LuaProto* sub = fn->subProtos[bc.b];
      LuaClosure* nc = makeClosure(sub);
      nc->env = cl->env;
      u64 ncVal = valClosure(nc);
      VmGcFrame gf{gcTop, &ncVal, 1};
      gcTop = &gf;
      R = stk.data() + base;
      for (size_t i = 0; i < sub->upvalDescs.size(); i++) {
        const UpvalDesc& d = sub->upvalDescs[i];
        nc->upvals[i] = d.inStack ? findOrAddOpenUpvalIn(uvHead, R + d.idx) : cl->upvals[d.idx];
      }
      gcTop = gf.prev;
      R[bc.a] = ncVal;
      break;
    }
    case OP_NEWTABLE: R[bc.a] = valTbl(makeTable()); break;
    case OP_NEWARR: {
      u32 cnt = bc.b, src = (u32)bc.c;
      if (cnt == 1)
        R[bc.a] = valTbl(makeArr1(R[src]));
      else if (cnt == 3)
        R[bc.a] = valTbl(makeArr3(R[src], R[src + 1], R[src + 2]));
      else {
        LuaTable* t = makeTable();
        for (u32 k = 0; k < cnt; k++)
          rawSet(t, valNum((double)(k + 1)), R[src + k]);
        R[bc.a] = valTbl(t);
      }
      break;
    }
    case OP_GETTABLE:
      if (th)
        threadGetTable(R[bc.b], R[(u32)bc.c], bc.a, &fn->elemICs[pc - 1]);
      else {
        interpStack.back().pc = pc - 1;
        R[bc.a] = getTable(R[bc.b], R[(u32)bc.c], &fn->elemICs[pc - 1]);
      }
      break;
    case OP_SETTABLE:
      if (th)
        threadSetTable(R[bc.a], R[bc.b], R[(u32)bc.c], &fn->elemICs[pc - 1]);
      else {
        interpStack.back().pc = pc - 1;
        setTable(R[bc.a], R[bc.b], R[(u32)bc.c], &fn->elemICs[pc - 1]);
      }
      break;
    case OP_GETI:
      if (th)
        threadGetTable(R[bc.b], valNum((double)bc.c), bc.a, &fn->elemICs[pc - 1]);
      else {
        interpStack.back().pc = pc - 1;
        R[bc.a] = getTable(R[bc.b], valNum((double)bc.c), &fn->elemICs[pc - 1]);
      }
      break;
    case OP_SETI:
      if (th)
        threadSetTable(R[bc.a], valNum((double)bc.b), R[(u32)bc.c], &fn->elemICs[pc - 1]);
      else {
        interpStack.back().pc = pc - 1;
        setTable(R[bc.a], valNum((double)bc.b), R[(u32)bc.c], &fn->elemICs[pc - 1]);
      }
      break;
    case OP_GETFIELD:
      if (th)
        threadGetTable(R[bc.b], valStr(fn->propICs[(size_t)bc.c].key), bc.a, nullptr);
      else {
        interpStack.back().pc = pc - 1;
        R[bc.a] = getField(R[bc.b], &fn->propICs[(size_t)bc.c]);
      }
      break;
    case OP_SETFIELD:
      if (th)
        threadSetTable(R[bc.a], valStr(fn->propICs[bc.b].key), R[(u32)bc.c], nullptr);
      else {
        interpStack.back().pc = pc - 1;
        setField(R[bc.a], &fn->propICs[bc.b], R[(u32)bc.c]);
      }
      break;
    case OP_SELF: {
      u64 obj = R[bc.b];
      R[bc.a + 1] = obj;
      if (th)
        threadGetTable(obj, valStr(fn->propICs[(size_t)bc.c].key), bc.a, nullptr);
      else {
        interpStack.back().pc = pc - 1;
        R[bc.a] = getField(obj, &fn->propICs[(size_t)bc.c]);
      }
      break;
    }
    case OP_SETLIST: {
      if (isTbl(R[bc.a])) {
        LuaTable* t = asTbl(R[bc.a]);
        i64 idx = bc.b;
        for (u32 k = 0; k < nret; k++)
          rawSet(t, valNum((double)(idx + k)), retBuf[k]);
      }
      break;
    }
    case OP_LEN: {
      u64 v = R[bc.b];
      if (th && !isStr(v)) {
        u64 mm = getMetaEvent(v, sLen);
        if (mm != TAG_NIL && pushMetaCall(mm, &v, 1, bc.a, 1))
          break;
      }
      if (!th)
        interpStack.back().pc = pc - 1;
      R[bc.a] = doLen(v);
      break;
    }
    case OP_ADD:
    case OP_SUB:
    case OP_MUL:
    case OP_DIV:
    case OP_IDIV:
    case OP_MOD:
    case OP_POW: {
      u64 x = R[bc.b], y = R[(u32)bc.c];
      if (isNum(x) && isNum(y)) {
        double a = asNum(x), b = asNum(y);
        R[bc.a] = valNum(bc.op == OP_ADD ? a + b : bc.op == OP_SUB ? a - b
                                               : bc.op == OP_MUL   ? a * b
                                               : bc.op == OP_DIV   ? a / b
                                               : bc.op == OP_IDIV  ? std::floor(a / b)
                                               : bc.op == OP_MOD   ? luaMod(a, b)
                                                                   : std::pow(a, b));
      } else {
        if (th) {
          double dx = 0, dy = 0;
          if (!toNumberVal(x, dx) || !toNumberVal(y, dy)) {
            LuaString* ev = bc.op == OP_ADD ? sAdd : bc.op == OP_SUB ? sSub
                                                 : bc.op == OP_MUL   ? sMul
                                                 : bc.op == OP_DIV   ? sDiv
                                                 : bc.op == OP_IDIV  ? sIdiv
                                                 : bc.op == OP_MOD   ? sMod
                                                                     : sPow;
            u64 mm = getMetaEvent(x, ev);
            if (mm == TAG_NIL)
              mm = getMetaEvent(y, ev);
            u64 a[2] = {x, y};
            if (mm != TAG_NIL && pushMetaCall(mm, a, 2, bc.a, 1))
              break;
          }
        }
        if (!th)
          interpStack.back().pc = pc - 1;
        R[bc.a] = doArith(bc.op, x, y);
      }
      break;
    }
    case OP_BAND:
    case OP_BOR:
    case OP_BXOR:
    case OP_SHL:
    case OP_SHR: {
      u64 x = R[bc.b], y = R[(u32)bc.c];
      if (isNum(x) && isNum(y)) {
        i64 ia = 0, ib = 0;
        if (dblToInt64(asNum(x), ia) && dblToInt64(asNum(y), ib)) {
          R[bc.a] = valNum((double)evalBitBinI64(bc.op, ia, ib));
          break;
        }
      }
      if (th) {
        double dx = 0, dy = 0;
        if (!toNumberVal(x, dx) || !toNumberVal(y, dy)) {
          LuaString* ev = bc.op == OP_BAND ? sBand : bc.op == OP_BOR ? sBor
                                                 : bc.op == OP_BXOR  ? sBxor
                                                 : bc.op == OP_SHL   ? sShl
                                                                     : sShr;
          u64 mm = getMetaEvent(x, ev);
          if (mm == TAG_NIL)
            mm = getMetaEvent(y, ev);
          u64 a[2] = {x, y};
          if (mm != TAG_NIL && pushMetaCall(mm, a, 2, bc.a, 1))
            break;
        }
      }
      if (!th)
        interpStack.back().pc = pc - 1;
      R[bc.a] = doBitBin(bc.op, x, y);
      break;
    }
    case OP_CONCAT: {
      u64 x = R[bc.b], y = R[(u32)bc.c];
      if (th && !((isStr(x) || isNum(x)) && (isStr(y) || isNum(y)))) {
        u64 mm = getMetaEvent(x, sConcat);
        if (mm == TAG_NIL)
          mm = getMetaEvent(y, sConcat);
        u64 a[2] = {x, y};
        if (mm != TAG_NIL && pushMetaCall(mm, a, 2, bc.a, 1))
          break;
      }
      if (!th)
        interpStack.back().pc = pc - 1;
      R[bc.a] = doConcat(x, y);
      if (!gcInhibit && !gcStopped && strBytes >= strGcThreshold)
        runGC();
      break;
    }
    case OP_NEG: {
      u64 x = R[bc.b];
      if (isNum(x)) {
        R[bc.a] = valNum(-asNum(x));
      } else {
        if (th) {
          double dx = 0;
          if (!toNumberVal(x, dx)) {
            u64 mm = getMetaEvent(x, sUnm);
            u64 a[2] = {x, x};
            if (mm != TAG_NIL && pushMetaCall(mm, a, 2, bc.a, 1))
              break;
          }
        }
        if (!th)
          interpStack.back().pc = pc - 1;
        R[bc.a] = doNeg(x);
      }
      break;
    }
    case OP_BNOT: {
      u64 x = R[bc.b];
      if (isNum(x)) {
        i64 ia = 0;
        if (dblToInt64(asNum(x), ia)) {
          R[bc.a] = valNum((double)(i64)(~(u64)ia));
          break;
        }
      }
      if (th) {
        double dx = 0;
        if (!toNumberVal(x, dx)) {
          u64 mm = getMetaEvent(x, sBnot);
          u64 a[2] = {x, x};
          if (mm != TAG_NIL && pushMetaCall(mm, a, 2, bc.a, 1))
            break;
        }
      }
      if (!th)
        interpStack.back().pc = pc - 1;
      R[bc.a] = doBitNot(x);
      break;
    }
    case OP_NOT: R[bc.a] = valBool(!isTruthy(R[bc.b])); break;
    case OP_EQ:
    case OP_NE: {
      u64 x = R[bc.b], y = R[(u32)bc.c];
      if (th && !rawLuaEq(x, y) &&
          ((isTbl(x) && isTbl(y)) || (isUserdata(x) && isUserdata(y)) || (isCData(x) && isCData(y)))) {
        u64 mm1 = getMetaEvent(x, sEq), mm2 = getMetaEvent(y, sEq);
        if (mm1 != TAG_NIL && mm1 == mm2) {
          u64 a[2] = {x, y};
          if (pushMetaCall(mm1, a, 2, bc.a, 1, bc.op == OP_EQ ? 2 : 3))
            break;
        }
      }
      if (!th)
        interpStack.back().pc = pc - 1;
      bool eq = doEq(x, y);
      R[bc.a] = valBool(bc.op == OP_EQ ? eq : !eq);
      break;
    }
    case OP_LT: {
      u64 x = R[bc.b], y = R[(u32)bc.c];
      if (th && !(isNum(x) && isNum(y)) && !(isStr(x) && isStr(y))) {
        u64 mm1 = getMetaEvent(x, sLt), mm2 = getMetaEvent(y, sLt);
        if (mm1 != TAG_NIL && mm1 == mm2) {
          u64 a[2] = {x, y};
          if (pushMetaCall(mm1, a, 2, bc.a, 1, 2))
            break;
        }
      }
      if (!th)
        interpStack.back().pc = pc - 1;
      R[bc.a] = valBool(doLt(x, y));
      break;
    }
    case OP_LE: {
      u64 x = R[bc.b], y = R[(u32)bc.c];
      if (th && !(isNum(x) && isNum(y)) && !(isStr(x) && isStr(y))) {
        u64 mm1 = getMetaEvent(x, sLe), mm2 = getMetaEvent(y, sLe);
        if (mm1 != TAG_NIL && mm1 == mm2) {
          u64 a[2] = {x, y};
          if (pushMetaCall(mm1, a, 2, bc.a, 1, 2))
            break;
        }
        mm1 = getMetaEvent(x, sLt);
        mm2 = getMetaEvent(y, sLt);
        if (mm1 != TAG_NIL && mm1 == mm2) {
          u64 a[2] = {y, x};
          if (pushMetaCall(mm1, a, 2, bc.a, 1, 3))
            break;
        }
      }
      if (!th)
        interpStack.back().pc = pc - 1;
      R[bc.a] = valBool(doLe(x, y));
      break;
    }
    case OP_JMP:
      if (bc.c < 0 && __builtin_expect((hs.mask & HOOK_LINE) != 0, 0))
        hs.lastLine = 0;
      if (!th && bc.c < 0 && jitEnabled && !hook.mask && target && !cl->env && !fn->hasCustomEnv && !fn->jitEntry && !fn->jitTried && !fn->capturesOwnLocals && !fn->isVararg) {
        size_t jpc = pc - 1;
        ptrdiff_t head = (ptrdiff_t)pc + bc.c;
        if (head >= 0 && ++fn->backEdgeCount[(u32)jpc] == 256) {
          if (JitEntryFn osr = jitCompile(fn, (i32)head)) {
            u64 rv = osr(this, cl, R, fn->nregs);
            if (nret == 1)
              retBuf[0] = rv;
            return finishInterp(rv);
          }
        }
      }
      pc = (size_t)((ptrdiff_t)pc + bc.c);
      break;
    case OP_JMPF:
      if (!isTruthy(R[bc.a]))
        pc = (size_t)((ptrdiff_t)pc + bc.c);
      break;
    case OP_JMPT:
      if (isTruthy(R[bc.a]))
        pc = (size_t)((ptrdiff_t)pc + bc.c);
      break;
    case OP_FORPREP: {
      double i = 0, lim = 0, st = 0;
      if (!toNumberVal(R[bc.a], i) || !toNumberVal(R[bc.a + 1], lim) || !toNumberVal(R[bc.a + 2], st))
        raiseError("'for' initial/limit/step value must be a number");
      R[bc.a] = valNum(i);
      R[bc.a + 1] = valNum(lim);
      R[bc.a + 2] = valNum(st);
      if (!(st > 0 ? i <= lim : i >= lim))
        pc = (size_t)((ptrdiff_t)pc + bc.c);
      break;
    }
    case OP_FORLOOP: {
      double st = asNum(R[bc.a + 2]), i = asNum(R[bc.a]) + st, lim = asNum(R[bc.a + 1]);
      R[bc.a] = valNum(i);
      if (st > 0 ? i <= lim : i >= lim) {
        if (__builtin_expect((hs.mask & HOOK_LINE) != 0, 0))
          hs.lastLine = 0;
        if (!th && jitEnabled && !hook.mask && target && !cl->env && !fn->hasCustomEnv && st != 0.0) {
          size_t lpc = pc - 1;
          double rem = st > 0 ? (lim - i) / st : (i - lim) / (-st);
          auto& oe = fn->forOsr[(u32)lpc];
          if (!oe.tried && rem >= 8.0 && (rem >= 2000.0 || ++fn->backEdgeCount[(u32)lpc] >= 500)) {
            oe.tried = true;
            oe.fn = jitCompileForOsr(fn, cl, lpc, R);
          }
          if (oe.fn) {
            u64 ok = oe.fn(this, cl, R, fn->nregs);
            R = stk.data() + base;
            if (ok)
              break;
          }
        }
        pc = (size_t)((ptrdiff_t)pc + bc.c);
      }
      break;
    }
    case OP_TFORLOOP: {
      u64 iter = R[bc.a];
      u64 args2[2] = {R[bc.a + 1], R[bc.a + 2]};
      if (th) {
        std::vector<u64> wargs;
        const u64* ap = args2;
        u64 na = 2;
        u64 fnIter = iter;
        while (isTbl(fnIter) || isUserdata(fnIter)) {
          u64 cm = getMetaEvent(fnIter, sCall);
          if (cm == TAG_NIL)
            break;
          std::vector<u64> nw(na + 1);
          nw[0] = fnIter;
          for (u64 k = 0; k < na; k++)
            nw[k + 1] = ap[k];
          wargs = std::move(nw);
          ap = wargs.data();
          na = wargs.size();
          fnIter = cm;
        }
        if (isFunc(fnIter)) {
          CallFrame& fr = th->frames.back();
          fr.pc = pc;
          fr.callKind = 1;
          fr.retDst = bc.a;
          fr.nwant = bc.b;
          fr.tforOff = bc.c;
          pushThreadFrame(asClosure(fnIter), ap, na);
          syncThreadFrame();
          break;
        }
      }
      if (th)
        th->frames.back().pc = pc;
      u64 first = call(iter, args2, 2, bc.b);
      R = stk.data() + base;
      if (!isNil(first)) {
        R[bc.a + 2] = first;
        R[bc.a + 3] = first;
        for (u16 k = 1; k < bc.b; k++)
          R[bc.a + 3 + k] = k < nret ? retBuf[k] : TAG_NIL;
        pc = (size_t)((ptrdiff_t)pc + bc.c);
      }
      break;
    }
    case OP_CALL:
    case OP_TAILCALL: {
      bool isTail = (bc.op == OP_TAILCALL);
      CallIC& ic = fn->callICs[(size_t)bc.c];
      u64 callee = R[bc.a];
      if (!th)
        recordCallIC(&ic, callee);
      if (!th && !isTail) {
        size_t callPc = pc - 1;
        interpStack.back().pc = callPc;
        u64 totalArgs = bc.b;
        u64* argPtr = &R[bc.a + 1];
        std::vector<u64> tmpArgs;
        if (ic.hasMultArg) {
          tmpArgs.resize(bc.b + nret);
          for (u32 k = 0; k < bc.b; k++)
            tmpArgs[k] = R[bc.a + 1 + k];
          for (u32 k = 0; k < nret; k++)
            tmpArgs[bc.b + k] = retBuf[k];
          argPtr = tmpArgs.data();
          totalArgs = tmpArgs.size();
        }
        // Derive local variable call name for `t()` / `u()` debug.getinfo
        const char* callNm = nullptr;
        const char* callNw = nullptr;
        if (callPc > 0 && code[callPc - 1].op == OP_MOVE && code[callPc - 1].a == bc.a) {
          u32 srcReg = code[callPc - 1].b;
          for (int li = (int)fn->localVars.size() - 1; li >= 0; li--) {
            const LocalVarInfo& lvi = fn->localVars[(size_t)li];
            if (lvi.reg == srcReg && lvi.startPc <= callPc && callPc <= lvi.endPc) {
              callNm = lvi.name.c_str();
              callNw = "local";
              break;
            }
          }
        }
        pendingCallName = callNm;
        pendingCallNameWhat = callNw;
        curCallIsMethod = ic.isMethod;
        u64 first = call(callee, argPtr, totalArgs, ic.nwant);
        pendingCallName = nullptr;
        pendingCallNameWhat = nullptr;
        curCallIsMethod = false;
        R = stk.data() + base;
        if (ic.nwant == 1) {
          R[bc.a] = first;
        } else if (ic.nwant > 1 && ic.nwant != MULTRET) {
          R[bc.a] = nret > 0 ? first : TAG_NIL;
          for (u16 k = 1; k < ic.nwant; k++)
            R[bc.a + k] = k < nret ? retBuf[k] : TAG_NIL;
        }
        break;
      }
      u64 smallArgs[16];
      std::vector<u64> bigArgs;
      u64 totalArgs = ic.hasMultArg ? (u64)bc.b + nret : (u64)bc.b;
      u64* argPtr = smallArgs;
      if (totalArgs > 16) {
        bigArgs.resize(totalArgs);
        argPtr = bigArgs.data();
      }
      for (u32 k = 0; k < bc.b; k++)
        argPtr[k] = R[bc.a + 1 + k];
      if (ic.hasMultArg)
        for (u32 k = 0; k < nret; k++)
          argPtr[bc.b + k] = retBuf[k];
      while (!isFunc(callee) && !isCFunc(callee) && !isCClosure(callee) &&
             !(isCData(callee) && asCData(callee)->kind != CD_VALUE)) {
        u64 mm = getMetaEvent(callee, sCall);
        if (mm == TAG_NIL) {
          if (isCData(callee))
            break;
          raiseError("attempt to call a " + typeNameOf(callee) + " value");
        }
        std::vector<u64> wrapped(totalArgs + 1);
        wrapped[0] = callee;
        for (u64 k = 0; k < totalArgs; k++)
          wrapped[k + 1] = argPtr[k];
        bigArgs = std::move(wrapped);
        argPtr = bigArgs.data();
        totalArgs = bigArgs.size();
        callee = mm;
      }
      if (th) {
        if (isCFunc(callee) && asCFunc(callee) == CF_CORO_YIELD) {
          ensureRet(totalArgs);
          for (u64 k = 0; k < totalArgs; k++)
            retBuf[k] = argPtr[k];
          nret = (u32)totalArgs;
          if (isTail) {
            closeUpvalsIn(th->openUpvals, th->vstack.data() + base);
            th->vtop = base;
            th->frames.pop_back();
          } else {
            CallFrame& fr = th->frames.back();
            fr.pc = pc;
            fr.callKind = 0;
            fr.retDst = bc.a;
            fr.nwant = ic.nwant;
          }
          th->status = CORO_SUSPENDED;
          return TAG_NIL;
        }
        if (isCFunc(callee) && asCFunc(callee) == CF_TOSTRING && totalArgs >= 1) {
          u64 mm = getMetaEvent(argPtr[0], sToStr);
          if (mm != TAG_NIL && pushMetaCall(mm, argPtr, 1, bc.a, ic.nwant, 4, isTail))
            break;
        }
        if (isCFunc(callee) && (asCFunc(callee) == CF_PAIRS || asCFunc(callee) == CF_IPAIRS) && totalArgs >= 1) {
          u64 mm = getMetaEvent(argPtr[0], asCFunc(callee) == CF_PAIRS ? sPairs : sIpairs);
          if (mm != TAG_NIL && pushMetaCall(mm, argPtr, 1, bc.a, ic.nwant, 5, isTail))
            break;
        }
        if (isCFunc(callee) && (asCFunc(callee) == CF_PCALL || asCFunc(callee) == CF_XPCALL)) {
          bool isXp = (asCFunc(callee) == CF_XPCALL);
          if (totalArgs < (isXp ? 2u : 1u))
            raiseError(isXp ? "bad argument #2 to 'xpcall' (value expected)" : "bad argument #1 to 'pcall' (value expected)");
          u64 pfn = argPtr[0];
          u64 pmsgh = isXp ? argPtr[1] : TAG_NIL;
          u64 pArgOff = isXp ? 2u : 1u;
          u64* pArgs = argPtr + pArgOff;
          u64 pNargs = totalArgs - pArgOff;
          std::vector<u64> pWrapArgs;
          while (isTbl(pfn)) {
            u64 mm = getMetaEvent(pfn, sCall);
            if (mm == TAG_NIL)
              break;
            std::vector<u64> w(pNargs + 1);
            w[0] = pfn;
            for (u64 k = 0; k < pNargs; k++)
              w[k + 1] = pArgs[k];
            pWrapArgs = std::move(w);
            pArgs = pWrapArgs.data();
            pNargs = pWrapArgs.size();
            pfn = mm;
          }
          if (isCFunc(pfn) && asCFunc(pfn) == CF_CORO_YIELD) {
            if (th->nonYieldableDepth > 0)
              raiseError("attempt to yield across metamethod/C-call boundary");
            ensureRet(pNargs);
            for (u64 k = 0; k < pNargs; k++)
              retBuf[k] = pArgs[k];
            nret = (u32)pNargs;
            CallFrame& fr = th->frames.back();
            fr.pc = pc;
            fr.callKind = 6;
            fr.retDst = bc.a;
            fr.nwant = ic.nwant;
            th->status = CORO_SUSPENDED;
            return TAG_NIL;
          }
          if (isFunc(pfn)) {
            LuaClosure* nextCl = asClosure(pfn);
            if (isTail) {
              closeUpvalsIn(th->openUpvals, th->vstack.data() + base);
              th->vtop = base;
              th->frames.pop_back();
            } else {
              CallFrame& fr = th->frames.back();
              fr.pc = pc;
              fr.callKind = 0;
              fr.retDst = bc.a;
              fr.nwant = ic.nwant;
            }
            size_t savedBaseVTop = th->vtop;
            size_t savedTbc = th->tbcList.size();
            pushThreadFrame(nextCl, pArgs, pNargs);
            CallFrame& pf = th->frames.back();
            pf.isPcall = true;
            pf.pcallTail = isTail;
            pf.pcallHandler = pmsgh;
            pf.pcallBaseVTop = savedBaseVTop;
            pf.pcallTbcSize = savedTbc;
            syncThreadFrame();
            if (__builtin_expect((hs.mask & HOOK_CALL) != 0, 0))
              fireHook(hs, "call");
            break;
          }
        }
        if (isFunc(callee)) {
          LuaClosure* nextCl = asClosure(callee);
          LuaProto* nextFn = nextCl->proto;
          if (!nextFn->hasCalls && !anyTblMeta && !anyArithMeta && jitEnabled && !hook.mask && target &&
              !nextCl->env && !nextFn->hasCustomEnv && !nextFn->capturesOwnLocals) {
            if (!nextFn->jitEntry && !nextFn->jitTried && ++nextFn->callCount >= jitThreshold)
              jitCompile(nextFn);
            if (nextFn->jitEntry) {
              th->frames.back().pc = pc;
              u64 first = nextFn->jitEntry(this, nextCl, argPtr, totalArgs);
              if (isTail) {
                if (nret == 1)
                  retBuf[0] = first;
                if (!popThreadFrame())
                  return TAG_NIL;
              } else {
                R = th->vstack.data() + base;
                if (ic.nwant == 1) {
                  R[bc.a] = first;
                } else if (ic.nwant > 1 && ic.nwant != MULTRET) {
                  R[bc.a] = nret > 0 ? first : TAG_NIL;
                  for (u16 k = 1; k < ic.nwant; k++)
                    R[bc.a + k] = k < nret ? retBuf[k] : TAG_NIL;
                }
              }
              break;
            }
          }
          if (isTail) {
            closeUpvalsIn(th->openUpvals, th->vstack.data() + base);
            th->vtop = base;
            th->frames.pop_back();
          } else {
            CallFrame& fr = th->frames.back();
            fr.pc = pc;
            fr.callKind = 0;
            fr.retDst = bc.a;
            fr.nwant = ic.nwant;
          }
          pushThreadFrame(nextCl, argPtr, totalArgs);
          syncThreadFrame();
          if (__builtin_expect((hs.mask & HOOK_CALL) != 0, 0))
            fireHook(hs, isTail ? "tail call" : "call");
        } else if (isCFunc(callee) || isCClosure(callee) || isCData(callee)) {
          th->frames.back().pc = pc;
          u64 first = isCFunc(callee)      ? callCFunc(asCFunc(callee), argPtr, totalArgs)
                      : isCClosure(callee) ? callCClosure(asCClosure(callee), argPtr, totalArgs)
                                           : cdataCall(asCData(callee), argPtr, totalArgs, ic.nwant);
          if (isTail) {
            if (nret == 1)
              retBuf[0] = first;
            if (!popThreadFrame())
              return TAG_NIL;
          } else {
            R = th->vstack.data() + base;
            if (ic.nwant == 1) {
              R[bc.a] = first;
            } else if (ic.nwant > 1 && ic.nwant != MULTRET) {
              R[bc.a] = nret > 0 ? first : TAG_NIL;
              for (u16 k = 1; k < ic.nwant; k++)
                R[bc.a + k] = k < nret ? retBuf[k] : TAG_NIL;
            }
          }
        } else {
          raiseError("attempt to call a non-function value");
        }
        break;
      }
      // !th && isTail: O(1)-stack tail call reuse
      if (isCFunc(callee) || isCClosure(callee) || isCData(callee)) {
        interpStack.back().pc = pc - 1;
        curCallIsMethod = ic.isMethod;
        u64 rv = isCFunc(callee)      ? callCFunc(asCFunc(callee), argPtr, totalArgs)
                 : isCClosure(callee) ? callCClosure(asCClosure(callee), argPtr, totalArgs)
                                      : cdataCall(asCData(callee), argPtr, totalArgs, MULTRET);
        curCallIsMethod = false;
        return finishInterp(rv);
      }
      if (!isFunc(callee))
        raiseError("attempt to call a non-function value");
      LuaClosure* nextCl = asClosure(callee);
      LuaProto* nextFn = nextCl->proto;
      closeUpvalsIn(uvHead, stk.data() + base);
      if (warmingLoop) {
        interpWarmupDepth--;
        warmingLoop = false;
      }
      if (jitEnabled && !hook.mask && target && !nextCl->env && !nextFn->hasCustomEnv) {
        nextFn->callCount++;
        if (!nextFn->jitEntry && !nextFn->jitTried && !nextFn->capturesOwnLocals) {
          bool isTop = (nextFn->name == "<chunk>" || (!nextFn->name.empty() && nextFn->name[0] == '@'));
          if (!isTop) {
            bool ready = forceJit || (nextFn->hasLoops && !nextFn->hasFieldOpsInLoop) ||
                         (interpWarmupDepth == 0 && ((nextFn->hasLoops && nextFn->callCount >= jitThreshold) || nextFn->callCount >= 2500));
            if (ready)
              jitCompile(nextFn);
          }
        }
        if (nextFn->jitEntry) {
          interpStack.pop_back();
          top = base;
          u64 rv = nextFn->jitEntry(this, nextCl, argPtr, totalArgs);
          if (nret == 1)
            retBuf[0] = rv;
          return rv;
        }
      }
      cl = nextCl;
      fn = nextFn;
      ensureStack(base + fn->nregs + 2);
      R = stk.data() + base;
      top = base + fn->nregs;
      u32 np = std::min<u32>(fn->nparams, (u32)totalArgs);
      for (u32 k = 0; k < np; k++)
        R[k] = argPtr[k];
      for (u32 k = np; k < fn->nregs; k++)
        R[k] = TAG_NIL;
      if (fn->isVararg && totalArgs > fn->nparams) {
        tailVarargs.assign(argPtr + fn->nparams, argPtr + totalArgs);
        varargPtr = tailVarargs.data();
        nvarargs = tailVarargs.size();
      } else {
        tailVarargs.clear();
        varargPtr = nullptr;
        nvarargs = 0;
      }
      interpStack.back() = {cl, 0, base, varargPtr, nvarargs};
      if (fn->elemICs.size() < fn->code.size())
        fn->elemICs.resize(fn->code.size());
      code = fn->code.data();
      K = fn->consts.data();
      pc = 0;
      n = fn->code.size();
      if (__builtin_expect((hs.mask & HOOK_CALL) != 0, 0))
        fireHook(hs, "tail call");
      break;
    }
    case OP_VARARG: {
      if (bc.b == MULTRET) {
        ensureRet(nvarargs);
        for (u64 k = 0; k < nvarargs; k++)
          retBuf[k] = varargPtr[k];
        nret = (u32)nvarargs;
      } else {
        for (u16 k = 0; k < bc.b; k++)
          R[bc.a + k] = k < nvarargs ? varargPtr[k] : TAG_NIL;
      }
      break;
    }
    case OP_INTRIN: {
      u32 ar = intrinArity(bc.c);
      if (bc.c >= IN_BIT_TOBIT && (isCData(R[bc.b]) || (ar == 2 && isCData(R[bc.b + 1])))) {
        static const u64 kBitCF[] = {CF_BIT_TOBIT, CF_BIT_BNOT, CF_BIT_BSWAP, CF_BIT_BAND, CF_BIT_BOR,
                                     CF_BIT_BXOR, CF_BIT_LSHIFT, CF_BIT_RSHIFT, CF_BIT_ARSHIFT, CF_BIT_ROL, CF_BIT_ROR};
        u64 bargs[2] = {R[bc.b], ar == 2 ? R[bc.b + 1] : TAG_NIL};
        R[bc.a] = callCFunc(kBitCF[bc.c - IN_BIT_TOBIT], bargs, ar);
        break;
      }
      double x = 0, y = 0;
      if (!toNumberVal(R[bc.b], x) || (ar == 2 && !toNumberVal(R[bc.b + 1], y)))
        raiseError("bad argument to intrinsic");
      double r = 0.0;
      if (bc.c >= IN_BIT_TOBIT) {
        i32 ix = luaToBit(x), iy = ar == 2 ? luaToBit(y) : 0;
        u32 ux = (u32)ix, sh = (u32)iy & 31u;
        r = bc.c == IN_BIT_TOBIT     ? (double)ix
            : bc.c == IN_BIT_BNOT    ? (double)(~ix)
            : bc.c == IN_BIT_BSWAP   ? (double)(i32)(((ux & 0xffu) << 24) | ((ux & 0xff00u) << 8) | ((ux & 0xff0000u) >> 8) | ((ux & 0xff000000u) >> 24))
            : bc.c == IN_BIT_BAND    ? (double)(ix & iy)
            : bc.c == IN_BIT_BOR     ? (double)(ix | iy)
            : bc.c == IN_BIT_BXOR    ? (double)(ix ^ iy)
            : bc.c == IN_BIT_LSHIFT  ? (double)(i32)(ux << sh)
            : bc.c == IN_BIT_RSHIFT  ? (double)(i32)(ux >> sh)
            : bc.c == IN_BIT_ARSHIFT ? (double)(ix >> sh)
            : bc.c == IN_BIT_ROL     ? (double)(i32)(sh ? (ux << sh) | (ux >> (32 - sh)) : ux)
                                     : (double)(i32)(sh ? (ux >> sh) | (ux << (32 - sh)) : ux);
      } else {
        r = bc.c == IN_SQRT ? std::sqrt(x) : bc.c == IN_ABS ? std::fabs(x)
                                         : bc.c == IN_FLOOR ? std::floor(x)
                                         : bc.c == IN_SIN   ? std::sin(x)
                                         : bc.c == IN_COS   ? std::cos(x)
                                         : bc.c == IN_MIN   ? (x < y ? x : y)
                                                            : (x > y ? x : y);
      }
      R[bc.a] = valNum(r);
      break;
    }
    case OP_RET: {
      u64 rv = TAG_NIL;
      if (bc.b == 0) {
        nret = 0;
      } else if (bc.b == 1) {
        rv = R[bc.a];
        setRet(rv);
      } else if (bc.b == MULTRET) {
        u32 prefix = (u32)bc.c;
        u32 total = prefix + nret;
        ensureRet(total);
        if (prefix > 0) {
          for (i64 k = (i64)nret - 1; k >= 0; k--)
            retBuf[(size_t)(prefix + k)] = retBuf[(size_t)k];
          for (u32 k = 0; k < prefix; k++)
            retBuf[k] = R[bc.a + k];
        }
        nret = total;
        rv = total ? retBuf[0] : TAG_NIL;
      } else {
        ensureRet(bc.b);
        for (u16 k = 0; k < bc.b; k++)
          retBuf[k] = R[bc.a + k];
        nret = bc.b;
        rv = retBuf[0];
      }
      if (!th)
        return finishInterp(rv);
      if (!popThreadFrame())
        return TAG_NIL;
      break;
    }
    }
  }
}

// Returns: 1 = finished/yielded normally, 2 = caught by inner resumable pcall, 0 = unhandled error
static int resumeThreadOnce(VM& vm, LuaThread* th, LuaThread* prev, const u64* args, u64 nargs) {
  ErrFrame ef;
  vm.initErrFrame(ef);
  ef.savedThreadStackSize = vm.threadStack.size() - 1;
  ef.savedThread = prev;
  ef.savedThVTop = prev ? prev->vtop : 0;
  ef.savedThFrames = prev ? prev->frames.size() : 0;
  ef.isResumeFrame = true;
  if (setjmp(ef.env) == 0) {
    vm.execThread(th, args, nargs);
    vm.errTop = ef.prev;
    return 1;
  }
  return ef.caughtByThreadPcall ? 2 : 0;
}

bool VM::resumeThread(LuaThread* th, const u64* args, u64 nargs) {
  if (th->status == CORO_DEAD) {
    setRet(valStr(makeStr("cannot resume dead coroutine")));
    return false;
  }
  if (th->status != CORO_SUSPENDED) {
    setRet(valStr(makeStr("cannot resume non-suspended coroutine")));
    return false;
  }
  LuaThread* prev = threadStack.empty() ? nullptr : threadStack.back();
  if (prev)
    prev->status = CORO_NORMAL;
  th->status = CORO_RUNNING;
  threadStack.push_back(th);

  const u64* curArgs = args;
  u64 curNargs = nargs;
  std::vector<u64> pcallRetTmp;
  for (;;) {
    int st = resumeThreadOnce(*this, th, prev, curArgs, curNargs);
    if (st == 1) {
      threadStack.pop_back();
      if (prev)
        prev->status = CORO_RUNNING;
      return true;
    }
    if (st == 2) {
      pcallRetTmp.assign(retBuf.begin(), retBuf.begin() + std::min<size_t>(nret, retBuf.size()));
      curArgs = pcallRetTmp.data();
      curNargs = pcallRetTmp.size();
      continue;
    }
    th->hasDeadErr = true;
    th->deadErr = errVal;
    setRet(errVal);
    return false;
  }
}

u64 VM::call(u64 callee, u64* args, u64 nargs, u16 nwant) {
  (void)nwant;
  if (isCFunc(callee))
    return callCFunc(asCFunc(callee), args, nargs);
  if (isCClosure(callee))
    return callCClosure(asCClosure(callee), args, nargs);
  if (isCData(callee))
    return cdataCall(asCData(callee), args, nargs, nwant);
  if (!isFunc(callee)) {
    u64 mm = getMetaEvent(callee, sCall);
    if (mm == TAG_NIL)
      raiseError("attempt to call a " + typeNameOf(callee) + " value");
    std::vector<u64> ca(nargs + 1);
    ca[0] = callee;
    for (u64 i = 0; i < nargs; i++)
      ca[i + 1] = args[i];
    return call(mm, ca.data(), ca.size(), nwant);
  }
  if (callDepth >= 800)
    raiseError("stack overflow");
  struct CallDepthGuard {
    u32& d;
    CallDepthGuard(u32& x) : d(x) { d++; }
    ~CallDepthGuard() { d--; }
  } cdg(callDepth);
  LuaClosure* cl = asClosure(callee);
  LuaProto* fn = cl->proto;
  fn->callCount++;
  if (jitEnabled && !hook.mask && target && !cl->env && !fn->hasCustomEnv && !fn->jitEntry && !fn->jitTried && !fn->capturesOwnLocals) {
    // Smart tier-up:
    // - Loop functions without GETFIELD/SETFIELD (fannkuch, mandelbrot, nsieve, spectralnorm) JIT on call #1!
    // - Functions with GETFIELD/SETFIELD or calls warm up ICs on call #1, JIT on call #2!
    // - Top-level chunk (`<chunk>` / script) stays interpreted (runs once).
    bool isTopChunk = (fn->name == "<chunk>" || (!fn->name.empty() && fn->name[0] == '@'));
    if (!isTopChunk) {
      bool callsHotLoop = false;
      if (!fn->hasLoops && !fn->hasFieldOpsInLoop && fn->code.size() <= 32) {
        for (const BC& bc : fn->code) {
          u64 v = TAG_NIL;
          if (bc.op == OP_GETUPVAL && bc.b < cl->nupvals && !fn->upvalDescs[bc.b].mutated)
            v = *cl->upvals[bc.b]->loc;
          else if (bc.op == OP_GETGLOBAL)
            v = globalVals[bc.b];
          if (isFunc(v) && asClosure(v)->proto->hasLoops && !asClosure(v)->proto->hasFieldOpsInLoop) {
            callsHotLoop = true;
            break;
          }
        }
      }
      bool hasCDataArg = false;
      if (anyCData)
        for (u64 i = 0; i < nargs; i++)
          if (isCData(args[i]))
            hasCDataArg = true;
      bool ready = hasCDataArg ? (fn->callCount >= jitThreshold)
                               : (forceJit || (fn->hasLoops && !fn->hasFieldOpsInLoop) || callsHotLoop ||
                                  (interpWarmupDepth == 0 && ((fn->hasLoops && fn->callCount >= jitThreshold) || fn->callCount >= 2500)) ||
                                  (interpWarmupDepth > 0 && fn->callCount >= 20000));
      if (ready)
        jitCompile(fn);
    }
  }
  LuaThread* activeTh = threadStack.empty() ? nullptr : threadStack.back();
  if (activeTh)
    activeTh->nonYieldableDepth++;
  u64 rv = TAG_NIL;
  if (jitEnabled && !hook.mask && fn->jitEntry && !cl->env) {
    rv = fn->jitEntry(this, cl, args, nargs);
    if (nret == 1)
      retBuf[0] = rv;
  } else {
    rv = execInterp(cl, args, nargs);
  }
  if (activeTh)
    activeTh->nonYieldableDepth--;
  return rv;
}

// ── Host Callbacks for JIT Code ─────────────────────────────────────────────
static VmGcFrame* hostPushGc(VM* vm, VmGcFrame* gf, u64* slots, u64 count) {
  VmGcFrame* prev = vm->gcTop;
  gf->prev = prev;
  gf->slots = slots;
  gf->count = count;
  vm->gcTop = gf;
  return prev;
}
static u8* hostEnsureBoolLen(VM* vm, u64 tv, i64 sI, i64 lI) {
  if (!isTbl(tv) || sI < 1 || lI < sI || lI > 0x7fffffffLL)
    return nullptr;
  LuaTable* t = asTbl(tv);
  if ((t->flags & (TF_HAS_META | TF_NUM_MODE | TF_INT_MODE | TF_PROTO)) || (!(t->flags & TF_BOOL_MODE) && t->boxArr) || t->extra)
    return nullptr;
  t->flags |= TF_BOOL_MODE;
  if (lI > (i64)t->arrLen) {
    vm->tblGrowBool(t, lI);
    std::memset(t->boolArr + t->arrLen, 0, (size_t)(lI - (i64)t->arrLen));
    t->arrLen = (u32)lI;
  }
  return t->boolArr;
}
static double hostCallNum0(VM* vm, u64 callee) {
  if (isFunc(callee)) {
    LuaClosure* cl = asClosure(callee);
    if (cl->proto->jitEntry) {
      u64 r = cl->proto->jitEntry(vm, cl, nullptr, 0);
      if (isNum(r))
        return asNum(r);
    }
  }
  u64 r = vm->call(callee, nullptr, 0, 1);
  double d = 0.0;
  return vm->toNumberVal(r, d) ? d : 0.0;
}
static double hostCallNum(VM* vm, u64 callee, u64* a, u64 n, CallIC* ic) {
  if (ic)
    VM::recordCallIC(ic, callee);
  u64 r = vm->call(callee, a, n, 1);
  double d = 0.0;
  return vm->toNumberVal(r, d) ? d : 0.0;
}
static double hostFloor(double x) { return std::floor(x); }
static double hostPow(double a, double b) { return std::pow(a, b); }
static double hostSin(double x) { return std::sin(x); }
static double hostCos(double x) { return std::cos(x); }
static double hostToNum(VM* vm, u64 v) {
  double d = 0.0;
  if (!vm->toNumberVal(v, d))
    vm->raiseError("attempt to perform arithmetic on a non-number value");
  return d;
}

static double hostGetTblNum(VM* vm, u64 t, double k) {
  u64 v = vm->getTable(t, valNum(k));
  double d = 0.0;
  return vm->toNumberVal(v, d) ? d : 0.0;
}
static void hostSetTblNum(VM* vm, u64 t, double k, double v) { vm->setTable(t, valNum(k), valNum(v)); }
static void hostSetTblInt(VM* vm, u64 tv, double kf, double vf) {
  if (isTbl(tv)) {
    LuaTable* t = asTbl(tv);
    i64 k = (i64)kf, v = (i64)vf;
    if ((double)k == kf && k >= 1 && k <= 0x7fffffffLL && (double)v == vf && v >= -(1LL << 48) && v <= (1LL << 48) &&
        !(t->flags & (TF_NUM_MODE | TF_BOOL_MODE | TF_HAS_META | TF_PROTO)) && !t->extra) {
      if ((t->flags & TF_INT_MODE) || !t->boxArr) {
        if (k <= (i64)t->arrLen) {
          t->intArr[k - 1] = v;
          return;
        }
        if (k == (i64)t->arrLen + 1) {
          t->flags |= TF_INT_MODE;
          if (t->arrLen == t->arrCap) {
            u32 nc = t->arrCap ? t->arrCap * 2 : 16;
            t->intArr = (i64*)std::realloc(t->intArr, (size_t)nc * sizeof(i64));
            t->arrCap = nc;
          }
          t->intArr[t->arrLen++] = v;
          return;
        }
      }
    }
    if (t->flags & TF_INT_MODE)
      vm->tblDemoteInt(t);
  }
  vm->setTable(tv, valNum(kf), valNum(vf));
}
static u64 hostGetTblVal(VM* vm, u64 t, double k) { return vm->getTable(t, valNum(k)); }
static void hostSetTblVal(VM* vm, u64 t, double k, u64 v) { vm->setTable(t, valNum(k), v); }
static double hostGetFieldNum(VM* vm, u64 t, PropIC* ic) {
  u64 v = vm->getField(t, ic);
  double d = 0.0;
  if (!vm->toNumberVal(v, d))
    vm->raiseError("attempt to perform arithmetic on a non-number field");
  return d;
}
static void hostSetFieldNum(VM* vm, u64 t, PropIC* ic, double v) { vm->setField(t, ic, valNum(v)); }
static double hostLenNum(VM* vm, u64 t) {
  u64 v = vm->doLen(t);
  return isNum(v) ? asNum(v) : 0.0;
}
static u64 hostCallInterp(VM* vm, LuaClosure* cl, u64* a, u64 n) { return vm->execInterp(cl, a, n); }
static u64 hostNewTbl(VM* vm) { return valTbl(vm->makeTable()); }
static u64 hostNewArr1(VM* vm, u64 a) { return valTbl(vm->makeArr1(a)); }
static u64 hostNewArr3(VM* vm, u64 a, u64 b, u64 c) { return valTbl(vm->makeArr3(a, b, c)); }
static u64 hostNewArrN(VM* vm, u64* src, u64 n) {
  VmGcFrame gf{vm->gcTop, src, n};
  vm->gcTop = &gf;
  LuaTable* t = vm->makeTable();
  vm->gcTop = gf.prev;
  if (n <= 4) {
    t->boxArr = t->inlineArr;
    t->arrLen = (u32)n;
    t->arrCap = 4;
    for (u64 k = 0; k < n; k++)
      t->inlineArr[k] = src[k];
  } else {
    for (u64 k = 0; k < n; k++)
      vm->rawSet(t, valNum((double)(k + 1)), src[k]);
  }
  return valTbl(t);
}
static u64 hostGetTbl(VM* vm, u64 t, u64 k, ElemIC* ic) { return vm->getTable(t, k, ic); }
static void hostSetTbl(VM* vm, u64 t, u64 k, u64 v, ElemIC* ic) { vm->setTable(t, k, v, ic); }
static u64 hostGetField(VM* vm, u64 t, PropIC* ic) { return vm->getField(t, ic); }
static void hostSetField(VM* vm, u64 t, PropIC* ic, u64 v) { vm->setField(t, ic, v); }
static void hostSetList(VM* vm, u64 t, u64 startIdx) {
  if (isTbl(t)) {
    LuaTable* tbl = asTbl(t);
    for (u32 k = 0; k < vm->nret; k++)
      vm->rawSet(tbl, valNum((double)(startIdx + k)), vm->retBuf[k]);
  }
}
static u64 hostLen(VM* vm, u64 v) { return vm->doLen(v); }
static u64 hostConcat(VM* vm, u64 a, u64 b) { return vm->doConcat(a, b); }
static u64 hostCall(VM* vm, u64 c, u64* a, u64 n, CallIC* ic) {
  if (ic)
    VM::recordCallIC(ic, c);
  return vm->call(c, a, n, ic ? ic->nwant : 1);
}
static u64 hostCallMult(VM* vm, u64 c, u64* fixed, u64 nfixed, CallIC* ic) {
  if (ic)
    VM::recordCallIC(ic, c);
  std::vector<u64> tmp(nfixed + vm->nret);
  for (u64 k = 0; k < nfixed; k++)
    tmp[k] = fixed[k];
  for (u32 k = 0; k < vm->nret; k++)
    tmp[nfixed + k] = vm->retBuf[k];
  return vm->call(c, tmp.data(), tmp.size(), ic ? ic->nwant : 1);
}
static void hostCopyRets(VM* vm, u64* dst, u64 nwant) {
  for (u64 k = 0; k < nwant; k++)
    dst[k] = k < vm->nret ? vm->retBuf[k] : TAG_NIL;
}
static void hostStoreRets(VM* vm, u64* src, u64 nres) {
  vm->ensureRet(nres);
  for (u64 k = 0; k < nres; k++)
    vm->retBuf[k] = src[k];
  vm->nret = (u32)nres;
}
static u64 hostStoreRetsMult(VM* vm, u64* src, u64 nprefix) {
  u32 total = (u32)nprefix + vm->nret;
  vm->ensureRet(total);
  if (nprefix > 0) {
    for (i64 k = (i64)vm->nret - 1; k >= 0; k--)
      vm->retBuf[(size_t)(nprefix + (u64)k)] = vm->retBuf[(size_t)k];
    for (u64 k = 0; k < nprefix; k++)
      vm->retBuf[k] = src[k];
  }
  vm->nret = total;
  return total ? vm->retBuf[0] : TAG_NIL;
}
static void hostVararg(VM* vm, u64* args, u64 nargs, u64 nparams, u64* dst, u64 nwant) {
  u64 nva = nargs > nparams ? nargs - nparams : 0;
  const u64* vp = nva ? args + nparams : nullptr;
  if (nwant == MULTRET) {
    vm->ensureRet(nva);
    for (u64 k = 0; k < nva; k++)
      vm->retBuf[k] = vp[k];
    vm->nret = (u32)nva;
  } else {
    for (u64 k = 0; k < nwant; k++)
      dst[k] = k < nva ? vp[k] : TAG_NIL;
  }
}
static u64 hostTForLoop(VM* vm, u64* base, u64 nvars) {
  u64 args2[2] = {base[1], base[2]};
  u64 first = vm->call(base[0], args2, 2, (u16)nvars);
  if (isNil(first))
    return 0;
  base[2] = first;
  base[3] = first;
  for (u64 k = 1; k < nvars; k++)
    base[3 + k] = k < vm->nret ? vm->retBuf[k] : TAG_NIL;
  return 1;
}
static u64 hostClosure(VM* vm, LuaClosure* parent, LuaProto* sub) {
  LuaClosure* nc = vm->makeClosure(sub);
  nc->env = parent->env;
  for (size_t i = 0; i < sub->upvalDescs.size(); i++) {
    const UpvalDesc& d = sub->upvalDescs[i];
    nc->upvals[i] = parent->upvals[d.idx];
  }
  return valClosure(nc);
}
static u64 hostArith(VM* vm, u64 op, u64 a, u64 b) { return vm->doArith((u8)op, a, b); }
static u64 hostNeg(VM* vm, u64 a) { return vm->doNeg(a); }
static u64 hostBnot(VM* vm, u64 a) { return vm->doBitNot(a); }
static double hostBitBinNum(VM* vm, u64 op, double a, double b) {
  i64 ia = 0, ib = 0;
  if (!dblToInt64(a, ia) || !dblToInt64(b, ib))
    vm->raiseError("number has no integer representation");
  return (double)VM::evalBitBinI64((u8)op, ia, ib);
}
static double hostBitNotNum(VM* vm, double a) {
  i64 ia = 0;
  if (!dblToInt64(a, ia))
    vm->raiseError("number has no integer representation");
  return (double)(i64)(~(u64)ia);
}
static double hostBitIntrinNum(VM* vm, u64 id, double a, double b) {
  (void)vm;
  i32 x = luaToBit(a);
  if (id == IN_BIT_TOBIT)
    return (double)x;
  if (id == IN_BIT_BNOT)
    return (double)(~x);
  if (id == IN_BIT_BSWAP) {
    u32 v = (u32)x;
    return (double)(i32)(((v & 0xffu) << 24) | ((v & 0xff00u) << 8) | ((v & 0xff0000u) >> 8) | ((v & 0xff000000u) >> 24));
  }
  i32 y = luaToBit(b);
  if (id == IN_BIT_BAND)
    return (double)(x & y);
  if (id == IN_BIT_BOR)
    return (double)(x | y);
  if (id == IN_BIT_BXOR)
    return (double)(x ^ y);
  u32 n = (u32)y & 31u, ux = (u32)x;
  if (id == IN_BIT_LSHIFT)
    return (double)(i32)(ux << n);
  if (id == IN_BIT_RSHIFT)
    return (double)(i32)(ux >> n);
  if (id == IN_BIT_ARSHIFT)
    return (double)(x >> n);
  if (id == IN_BIT_ROL)
    return (double)(i32)(n ? (ux << n) | (ux >> (32 - n)) : ux);
  return (double)(i32)(n ? (ux >> n) | (ux << (32 - n)) : ux);
}
static u64 hostTbcMark(VM* vm) { return vm->tbcList.size(); }
static void hostTbc(VM* vm, u64* slot, u64 reg) {
  u64 v = *slot;
  vm->markTBCVal(v);
  if (isTruthy(v))
    vm->tbcList.push_back(TbcSlot{0, slot, (u32)reg});
}
static void hostCloseTbc(VM* vm, u64 mark, u64 minReg) {
  while (vm->tbcList.size() > mark && vm->tbcList.back().ptr != nullptr && vm->tbcList.back().reg >= (u32)minReg) {
    TbcSlot ts = vm->tbcList.back();
    vm->tbcList.pop_back();
    vm->callCloseVal(*ts.ptr, TAG_NIL);
  }
}
static u64 hostCmp(VM* vm, u64 op, u64 a, u64 b) {
  if (op == OP_EQ)
    return valBool(vm->doEq(a, b));
  if (op == OP_NE)
    return valBool(!vm->doEq(a, b));
  if (op == OP_LT)
    return valBool(vm->doLt(a, b));
  return valBool(vm->doLe(a, b));
}
static u64 hostIntrin(VM* vm, u64 id, u64 a, u64 b) {
  u32 ar = intrinArity((int)id);
  if (id >= IN_BIT_TOBIT && (isCData(a) || (ar == 2 && isCData(b)))) {
    static const u64 kBitCF[] = {CF_BIT_TOBIT, CF_BIT_BNOT, CF_BIT_BSWAP, CF_BIT_BAND, CF_BIT_BOR,
                                 CF_BIT_BXOR, CF_BIT_LSHIFT, CF_BIT_RSHIFT, CF_BIT_ARSHIFT, CF_BIT_ROL, CF_BIT_ROR};
    u64 bargs[2] = {a, b};
    return vm->callCFunc(kBitCF[id - IN_BIT_TOBIT], bargs, ar);
  }
  double x = 0, y = 0;
  if (!vm->toNumberVal(a, x) || (ar == 2 && !vm->toNumberVal(b, y)))
    vm->raiseError("bad argument to intrinsic");
  if (id >= IN_BIT_TOBIT)
    return valNum(hostBitIntrinNum(vm, id, x, y));
  return valNum(id == IN_SQRT ? std::sqrt(x) : id == IN_ABS ? std::fabs(x)
                                           : id == IN_FLOOR ? std::floor(x)
                                           : id == IN_SIN   ? std::sin(x)
                                           : id == IN_COS   ? std::cos(x)
                                           : id == IN_MIN   ? (x < y ? x : y)
                                                            : (x > y ? x : y));
}
static u64 hostDeopt(VM* vm, LuaClosure* cl, u64* savedRegs, u64 pc, u64 unrooted) {
  LuaProto* fn = cl->proto;
  if (++fn->deoptCount >= 4 && fn->jitEntry) {
    fn->jitEntry = nullptr;
    fn->jitTried = false;
  }
  if (unrooted)
    vm->gcInhibit++;
  u64 rv = vm->execInterp(cl, nullptr, 0, savedRegs, (size_t)pc);
  if (unrooted)
    vm->gcInhibit--;
  return rv;
}
static void hostForPrepCheck(VM* vm, u64* triple) {
  double a = 0, b = 0, c = 0;
  if (!vm->toNumberVal(triple[0], a) || !vm->toNumberVal(triple[1], b) || !vm->toNumberVal(triple[2], c))
    vm->raiseError("'for' initial/limit/step value must be a number");
  triple[0] = valNum(a);
  triple[1] = valNum(b);
  triple[2] = valNum(c);
}

// ── RIR SSA JIT Helpers ─────────────────────────────────────────────────────
// Disjoint TBAA classes for Lua VM heap structures (sound: every memory location
// uses one consistent class across all JIT loads and stores; C calls are barriers).
static constexpr u8 TC_TBL_META = 40;    // TableHdr::{shapeId, flags, metatable, extra, slots, slotCap}
static constexpr u8 TC_TBL_HDR = 41;     // TableHdr::{numArr/boxArr/boolArr, arrLen, arrCap}
static constexpr u8 TC_TBL_SLOT = 42;    // TableHdr::slots[k] (both IT_W and IT_F64)
static constexpr u8 TC_TBL_BOX = 43;     // TableHdr::boxArr[i]
static constexpr u8 TC_TBL_BOOL = 44;    // TableHdr::boolArr[i]
static constexpr u8 TC_TBL_NUM = 50;     // TableHdr::numArr[i] (both IT_F64 and IT_W)
static constexpr u8 TC_VM_EPOCH = 45;    // vm.protoEpoch, vm.numSlotEpoch, vm.anyArithMeta
static constexpr u8 TC_VM_STATE = 46;    // vm.nret, vm.gcTop, vm.globalVals[...]
static constexpr u8 TC_CL_META = 47;     // LuaClosure::{proto, upvals}, upvals[i]
static constexpr u8 TC_UV_LOC = 48;      // Upval::loc
static constexpr u8 TC_UV_VAL = 49;      // *Upval::loc (both IT_W and IT_F64)
static constexpr u8 TC_VM_BUMP = 51;     // vm.tblBump, vm.tblBumpEnd
static constexpr u8 TC_CDATA_META = 52;  // LuaCData::{ptr, elemKind, nelem}
static constexpr u8 TC_CDATA_DATA = 53;  // LuaCData typed array elements

struct IRBuilder : VmIRBuilder {
  explicit IRBuilder(IRFunc* fn) : VmIRBuilder{fn} {}
  static const Loc L;

  Inst* off(Block* b, Inst* base, i64 bytes) const { return bytes ? bin(b, Op::Add, IT_W, base, cW(b, bytes)) : base; }
  Inst* elemPtr(Block* b, Inst* base, Inst* idx, i64 shift = 3) const {
    return bin(b, Op::Add, IT_W, base, shift ? bin(b, Op::Shl, IT_W, idx, cW(b, shift)) : idx);
  }
  Inst* ldOff(Block* b, Inst* base, i64 bytes, u8 ty, u8 tc, u8 sz = 8) const { return ld(b, off(b, base, bytes), ty, tc, sz); }
  void stOff(Block* b, Inst* base, i64 bytes, Inst* v, u8 tc, u8 sz = 8) const { st(b, off(b, base, bytes), v, tc, sz); }
  Inst* isTag(Block* b, Inst* v, u64 tag) const { return cmp(b, Op::Eq, bin(b, Op::And, IT_W, v, cW(b, (i64)TAG_MASK)), cW(b, (i64)tag)); }
  Inst* isNumVal(Block* b, Inst* v) const { return cmp(b, Op::LtU, v, cW(b, (i64)TAG_NIL)); }
  Inst* payload(Block* b, Inst* v) const { return bin(b, Op::And, IT_W, v, cW(b, (i64)PAYLOAD)); }
  Inst* boxBool(Block* b, Inst* c) const { return bin(b, Op::Or, IT_W, cW(b, (i64)TAG_BOOL), c); }
  Inst* truthy(Block* b, Inst* v) const {
    return bin(b, Op::And, IT_W, cmp(b, Op::Ne, v, cW(b, (i64)TAG_NIL)), cmp(b, Op::Ne, v, cW(b, (i64)VAL_FALSE)));
  }
  Inst* bitcastF(Block* b, Inst* w) const { return un(b, Op::Bitcast, IT_F64, w); }
  Inst* bitcastW(Block* b, Inst* fv) const { return un(b, Op::Bitcast, IT_W, fv); }
  Inst* upvalLoc(Block* b, Inst* clPtr, u32 idx) const {
    Inst* uvs = ldOff(b, clPtr, (i64)offsetof(LuaClosure, upvals), IT_W, TC_CL_META);
    Inst* uv = ldOff(b, uvs, (i64)idx * 8, IT_W, TC_CL_META);
    return ldOff(b, uv, (i64)offsetof(Upval, loc), IT_W, TC_UV_LOC);
  }
  std::pair<Inst*, Inst*> exactInt(Block* b, Inst* fv) const {
    Inst* iv = fToI(b, fv);
    Inst* fb = iToF(b, iv);
    return {iv, cmp(b, Op::FEq, fb, fv)};
  }
  Inst* emitIntrinF64(Block* b, int iid, Inst* x, Inst* y = nullptr, u8 ty = IT_F64) const {
    if (iid == IN_SQRT)
      return un(b, Op::FSqrt, ty, x);
    if (iid == IN_ABS)
      return un(b, Op::FAbs, ty, x);
    if (iid == IN_FLOOR) {
      Inst* r = un(b, Op::FRound, ty, x);
      r->imm = FR_FLOOR;
      return r;
    }
    if (iid == IN_MIN || iid == IN_MAX) {
      Inst* r = bin(b, iid == IN_MIN ? Op::FMin : Op::FMax, ty, x, y);
      r->imm = FMM_ORD;
      return r;
    }
    // 32-bit LuaJIT bit.* intrinsics (caller ensures |x|,|y| < 2^62)
    Inst* ix = fToI(b, x);
    if (iid == IN_BIT_TOBIT)
      return iToF(b, ext(b, Op::SExt, ix, 32));
    if (iid == IN_BIT_BNOT)
      return iToF(b, ext(b, Op::SExt, un(b, Op::Not, IT_W, ix), 32));
    if (iid == IN_BIT_BSWAP) {
      Inst* bs = un(b, Op::Bswap, IT_W, ext(b, Op::ZExt, ix, 32));
      bs->imm = 32;
      return iToF(b, ext(b, Op::SExt, bs, 32));
    }
    Inst* iy = fToI(b, y);
    Inst* r = nullptr;
    if (iid == IN_BIT_BAND)
      r = bin(b, Op::And, IT_W, ix, iy);
    else if (iid == IN_BIT_BOR)
      r = bin(b, Op::Or, IT_W, ix, iy);
    else if (iid == IN_BIT_BXOR)
      r = bin(b, Op::Xor, IT_W, ix, iy);
    else {
      Inst* sh = bin(b, Op::And, IT_W, iy, cW(b, 31));
      if (iid == IN_BIT_LSHIFT)
        r = bin(b, Op::Shl, IT_W, ix, sh);
      else if (iid == IN_BIT_RSHIFT)
        r = bin(b, Op::ShrL, IT_W, ext(b, Op::ZExt, ix, 32), sh);
      else if (iid == IN_BIT_ARSHIFT)
        r = bin(b, Op::ShrA, IT_W, ext(b, Op::SExt, ix, 32), sh);
      else if (iid == IN_BIT_ROL) {
        r = bin(b, Op::RotL, IT_W, ext(b, Op::ZExt, ix, 32), sh);
        r->imm = 32;
      } else {
        r = bin(b, Op::RotR, IT_W, ext(b, Op::ZExt, ix, 32), sh);
        r->imm = 32;
      }
    }
    return iToF(b, ext(b, Op::SExt, r, 32));
  }
  Inst* forCond(Block* b, Inst* iv, Inst* lim, Inst* step) const {
    return sel(b, cmp(b, Op::FLt, cF(b, 0.0), step), cmp(b, Op::FLe, iv, lim), cmp(b, Op::FLe, lim, iv));
  }
  Inst* forCondI(Block* b, Inst* iv, Inst* lim, Inst* step) const {
    return sel(b, cmp(b, Op::LtS, cW(b, 0), step), cmp(b, Op::LeS, iv, lim), cmp(b, Op::LeS, lim, iv));
  }
  void guard(Block*& cur, Inst* cond, Block* fail, u32 prob = VM_PROB_LIKELY) const {
    Block* nxt = f->newBlock(nullptr);
    condBr(cur, cond, nxt, fail, prob);
    cur = nxt;
  }
  Inst* guardTbl(Block*& cur, Inst* tv, Block* fail) const {
    guard(cur, isTag(cur, tv, TAG_TBL), fail);
    return payload(cur, tv);
  }
  void initTblHdr(Block* b, Inst* tp, Inst* boxArr, i64 arrLen, i64 arrCap) const {
    Inst* z = cW(b, 0);
    stOff(b, tp, (i64)offsetof(TableHdr, boxArr), boxArr, TC_TBL_HDR);
    stOff(b, tp, (i64)offsetof(TableHdr, arrLen), cW(b, arrLen), TC_TBL_HDR, 4);
    stOff(b, tp, (i64)offsetof(TableHdr, arrCap), cW(b, arrCap), TC_TBL_HDR, 4);
    stOff(b, tp, (i64)offsetof(TableHdr, slots), z, TC_TBL_META);
    stOff(b, tp, (i64)offsetof(TableHdr, shapeId), cW(b, (i64)SHAPE_EMPTY), TC_TBL_META, 4);
    stOff(b, tp, (i64)offsetof(TableHdr, flags), cW(b, (i64)TF_ALIVE), TC_TBL_META, 4);
    stOff(b, tp, (i64)offsetof(TableHdr, metatable), z, TC_TBL_META);
    stOff(b, tp, (i64)offsetof(TableHdr, extra), z, TC_TBL_META);
    stOff(b, tp, (i64)offsetof(LuaTable, slotCap), z, TC_TBL_META, 4);
  }
  bool guardCountedFor1(Block*& cur, Block* fail, Inst* sF, Inst* lF, Inst* stF, bool needGe1, Inst*& outS, Inst*& outL) const {
    auto [sI, exS] = exactInt(cur, sF);
    auto [lI, exL] = exactInt(cur, lF);
    Inst* c1 = cF(cur, 1.0);
    Inst* ok = cmp(cur, Op::FEq, stF, c1);
    if (needGe1)
      ok = bin(cur, Op::And, IT_W, ok, cmp(cur, Op::FLe, c1, sF));
    ok = bin(cur, Op::And, IT_W, ok, cmp(cur, Op::FLe, sF, lF));
    ok = bin(cur, Op::And, IT_W, ok, exS);
    ok = bin(cur, Op::And, IT_W, ok, exL);
    guard(cur, ok, fail);
    outS = sI;
    outL = lI;
    return true;
  }
};
const Loc IRBuilder::L = IRFunc::zeroLoc;

enum HostId : u8 {
  HID_POW,
  HID_SIN,
  HID_COS,
  HID_TO_NUM,
  HID_GET_TBL_NUM,
  HID_SET_TBL_NUM,
  HID_SET_TBL_INT,
  HID_GET_TBL_VAL,
  HID_SET_TBL_VAL,
  HID_GET_FIELD_NUM,
  HID_SET_FIELD_NUM,
  HID_LEN_NUM,
  HID_CALL_NUM0,
  HID_CALL_NUM,
  HID_ENSURE_BOOL_LEN,
  HID_PUSH_GC,
  HID_CALL_INTERP,
  HID_NEW_TBL,
  HID_NEW_ARR1,
  HID_NEW_ARR3,
  HID_NEW_ARRN,
  HID_GET_TBL,
  HID_SET_TBL,
  HID_GET_FIELD,
  HID_SET_FIELD,
  HID_SET_LIST,
  HID_LEN,
  HID_CONCAT,
  HID_CALL,
  HID_CALL_MULT,
  HID_COPY_RETS,
  HID_STORE_RETS,
  HID_STORE_RETS_MULT,
  HID_VARARG,
  HID_TFOR_LOOP,
  HID_CLOSURE,
  HID_ARITH,
  HID_NEG,
  HID_BNOT,
  HID_BIT_BIN_NUM,
  HID_BIT_NOT_NUM,
  HID_BIT_INTRIN_NUM,
  HID_TBC_MARK,
  HID_TBC,
  HID_CLOSE_TBC,
  HID_CMP,
  HID_INTRIN,
  HID_FORPREP_CHECK,
  HID_DEOPT,
  HID_COUNT
};

struct HostDecls {
  IRModule& M;
  Vec<JitSym>& syms;
  u32 ids[HID_COUNT];

  HostDecls(IRModule& m, Vec<JitSym>& s) : M(m), syms(s) {
    for (u32& x : ids)
      x = ~0u;
    syms.push(JitSym{"__rv_floor", (void*)&hostFloor});
  }

  u32 get(HostId id) {
    if (ids[id] != ~0u)
      return ids[id];
    struct Spec {
      const char* name;
      void* fn;
      u8 ret;
      u8 np;
      u8 p[6];
      bool isConst;
    };
    static const Spec kSpecs[HID_COUNT] = {
        {"lua_pow", (void*)&hostPow, IT_F64, 2, {IT_F64, IT_F64}, true},
        {"lua_sin", (void*)&hostSin, IT_F64, 1, {IT_F64}, true},
        {"lua_cos", (void*)&hostCos, IT_F64, 1, {IT_F64}, true},
        {"lua_tonum", (void*)&hostToNum, IT_F64, 2, {IT_W, IT_W}, false},
        {"lua_gettable_num", (void*)&hostGetTblNum, IT_F64, 3, {IT_W, IT_W, IT_F64}, false},
        {"lua_settable_num", (void*)&hostSetTblNum, IT_VOID, 4, {IT_W, IT_W, IT_F64, IT_F64}, false},
        {"lua_settable_int", (void*)&hostSetTblInt, IT_VOID, 4, {IT_W, IT_W, IT_F64, IT_F64}, false},
        {"lua_gettable_val", (void*)&hostGetTblVal, IT_W, 3, {IT_W, IT_W, IT_F64}, false},
        {"lua_settable_val", (void*)&hostSetTblVal, IT_VOID, 4, {IT_W, IT_W, IT_F64, IT_W}, false},
        {"lua_getfield_num", (void*)&hostGetFieldNum, IT_F64, 3, {IT_W, IT_W, IT_W}, false},
        {"lua_setfield_num", (void*)&hostSetFieldNum, IT_VOID, 4, {IT_W, IT_W, IT_W, IT_F64}, false},
        {"lua_len_num", (void*)&hostLenNum, IT_F64, 2, {IT_W, IT_W}, false},
        {"lua_call_num0", (void*)&hostCallNum0, IT_F64, 2, {IT_W, IT_W}, false},
        {"lua_call_num", (void*)&hostCallNum, IT_F64, 5, {IT_W, IT_W, IT_W, IT_W, IT_W}, false},
        {"lua_ensure_boollen", (void*)&hostEnsureBoolLen, IT_W, 4, {IT_W, IT_W, IT_W, IT_W}, false},
        {"lua_push_gc", (void*)&hostPushGc, IT_W, 4, {IT_W, IT_W, IT_W, IT_W}, false},
        {"lua_call_interp", (void*)&hostCallInterp, IT_W, 4, {IT_W, IT_W, IT_W, IT_W}, false},
        {"lua_newtable", (void*)&hostNewTbl, IT_W, 1, {IT_W}, false},
        {"lua_newarr1", (void*)&hostNewArr1, IT_W, 2, {IT_W, IT_W}, false},
        {"lua_newarr3", (void*)&hostNewArr3, IT_W, 4, {IT_W, IT_W, IT_W, IT_W}, false},
        {"lua_newarrn", (void*)&hostNewArrN, IT_W, 3, {IT_W, IT_W, IT_W}, false},
        {"lua_gettable", (void*)&hostGetTbl, IT_W, 4, {IT_W, IT_W, IT_W, IT_W}, false},
        {"lua_settable", (void*)&hostSetTbl, IT_VOID, 5, {IT_W, IT_W, IT_W, IT_W, IT_W}, false},
        {"lua_getfield", (void*)&hostGetField, IT_W, 3, {IT_W, IT_W, IT_W}, false},
        {"lua_setfield", (void*)&hostSetField, IT_VOID, 4, {IT_W, IT_W, IT_W, IT_W}, false},
        {"lua_setlist", (void*)&hostSetList, IT_VOID, 3, {IT_W, IT_W, IT_W}, false},
        {"lua_len", (void*)&hostLen, IT_W, 2, {IT_W, IT_W}, false},
        {"lua_concat", (void*)&hostConcat, IT_W, 3, {IT_W, IT_W, IT_W}, false},
        {"lua_call", (void*)&hostCall, IT_W, 5, {IT_W, IT_W, IT_W, IT_W, IT_W}, false},
        {"lua_call_mult", (void*)&hostCallMult, IT_W, 5, {IT_W, IT_W, IT_W, IT_W, IT_W}, false},
        {"lua_copy_rets", (void*)&hostCopyRets, IT_VOID, 3, {IT_W, IT_W, IT_W}, false},
        {"lua_store_rets", (void*)&hostStoreRets, IT_VOID, 3, {IT_W, IT_W, IT_W}, false},
        {"lua_store_rets_mult", (void*)&hostStoreRetsMult, IT_W, 3, {IT_W, IT_W, IT_W}, false},
        {"lua_vararg", (void*)&hostVararg, IT_VOID, 6, {IT_W, IT_W, IT_W, IT_W, IT_W, IT_W}, false},
        {"lua_tforloop", (void*)&hostTForLoop, IT_W, 3, {IT_W, IT_W, IT_W}, false},
        {"lua_closure", (void*)&hostClosure, IT_W, 3, {IT_W, IT_W, IT_W}, false},
        {"lua_arith", (void*)&hostArith, IT_W, 4, {IT_W, IT_W, IT_W, IT_W}, false},
        {"lua_neg", (void*)&hostNeg, IT_W, 2, {IT_W, IT_W}, false},
        {"lua_bnot", (void*)&hostBnot, IT_W, 2, {IT_W, IT_W}, false},
        {"lua_bit_bin_num", (void*)&hostBitBinNum, IT_F64, 4, {IT_W, IT_W, IT_F64, IT_F64}, false},
        {"lua_bit_not_num", (void*)&hostBitNotNum, IT_F64, 2, {IT_W, IT_F64}, false},
        {"lua_bit_intrin_num", (void*)&hostBitIntrinNum, IT_F64, 4, {IT_W, IT_W, IT_F64, IT_F64}, false},
        {"lua_tbc_mark", (void*)&hostTbcMark, IT_W, 1, {IT_W}, false},
        {"lua_tbc", (void*)&hostTbc, IT_VOID, 3, {IT_W, IT_W, IT_W}, false},
        {"lua_close_tbc", (void*)&hostCloseTbc, IT_VOID, 3, {IT_W, IT_W, IT_W}, false},
        {"lua_cmp", (void*)&hostCmp, IT_W, 4, {IT_W, IT_W, IT_W, IT_W}, false},
        {"lua_intrin", (void*)&hostIntrin, IT_W, 4, {IT_W, IT_W, IT_W, IT_W}, false},
        {"lua_forprep_check", (void*)&hostForPrepCheck, IT_VOID, 2, {IT_W, IT_W}, false},
        {"lua_deopt", (void*)&hostDeopt, IT_W, 5, {IT_W, IT_W, IT_W, IT_W, IT_W}, false},
    };
    const Spec& sp = kSpecs[id];
    syms.push(JitSym{sp.name, sp.fn});
    IRFunc* f = vmAddIRFunc(M, sp.name, sp.ret, {}, false);
    for (u8 i = 0; i < sp.np; i++)
      f->paramTy.push(sp.p[i]);
    f->nparams = f->paramTy.n;
    f->nothrow = true;
    f->isConst = sp.isConst;
    ids[id] = f->index;
    return f->index;
  }
};

static std::vector<Block*> buildBlocks(IRFunc* f, const std::vector<BC>& code) {
  std::vector<u8> ld(code.size() + 1, 0);
  if (!code.empty())
    ld[0] = 1;
  for (size_t pc = 0; pc < code.size(); pc++) {
    const BC& bc = code[pc];
    if (bc.op >= OP_JMP && bc.op <= OP_TFORLOOP) {
      size_t tgt = (size_t)((ptrdiff_t)pc + 1 + bc.c);
      if (tgt <= code.size())
        ld[tgt] = 1;
      ld[pc + 1] = 1;
    } else if ((bc.op == OP_RET || bc.op == OP_TAILCALL) && pc + 1 < code.size())
      ld[pc + 1] = 1;
  }
  std::vector<Block*> bm(code.size() + 1, nullptr);
  for (size_t pc = 0; pc <= code.size(); pc++)
    if (ld[pc])
      bm[pc] = f->newBlock(nullptr);
  return bm;
}

static int cfuncToIntrin(u64 v) {
  if (!isCFunc(v))
    return -1;
  u64 id = asCFunc(v);
  switch (id) {
  case CF_MATH_SQRT: return IN_SQRT;
  case CF_MATH_ABS: return IN_ABS;
  case CF_MATH_FLOOR: return IN_FLOOR;
  case CF_MATH_SIN: return IN_SIN;
  case CF_MATH_COS: return IN_COS;
  case CF_MATH_MIN: return IN_MIN;
  case CF_MATH_MAX: return IN_MAX;
  case CF_BIT_TOBIT: return IN_BIT_TOBIT;
  case CF_BIT_BNOT: return IN_BIT_BNOT;
  case CF_BIT_BSWAP: return IN_BIT_BSWAP;
  case CF_BIT_BAND: return IN_BIT_BAND;
  case CF_BIT_BOR: return IN_BIT_BOR;
  case CF_BIT_BXOR: return IN_BIT_BXOR;
  case CF_BIT_LSHIFT: return IN_BIT_LSHIFT;
  case CF_BIT_RSHIFT: return IN_BIT_RSHIFT;
  case CF_BIT_ARSHIFT: return IN_BIT_ARSHIFT;
  case CF_BIT_ROL: return IN_BIT_ROL;
  case CF_BIT_ROR: return IN_BIT_ROR;
  default: return -1;
  }
}

// ── Unboxed Numeric Analyzer & Emitter ──────────────────────────────────────
enum RegKind : u8 { RK_UNDEF = 0,
                    RK_NUM = 1,
                    RK_TBL = 2,
                    RK_BOOL = 3,
                    RK_FN = 4,
                    RK_ANY = 5,
                    RK_CONFLICT = 6 };
struct NumCallSite {
  u32 pc;
  LuaClosure* calleeCl = nullptr;  // non-null for known numeric Lua call
  LuaProto* specProto = nullptr;   // speculative numeric closure proto for anyCall (e.g., rand() in bench_mc)
  int intrinId = -1;               // >=0 for math/bit intrinsic call
  bool anyCall = false;            // true for general boxed call (e.g. make_rng, rand, print, string.format)
  u8 retKind = RK_NUM;             // RK_UNDEF (discard), RK_NUM, or RK_ANY
  std::vector<u8> argKinds;
  u32 effNargs = 0;           // effective arg count (bc.b + 1 when fused with 1-return MULTRET prev call)
  u32 fusedArgReg = 0;        // register of previous 1-return MULTRET call when hasFusedMult
  bool hasFusedMult = false;  // true when last arg comes from preceding 1-return RK_FN MULTRET call
  bool isTail = false;        // true for OP_TAILCALL
};
struct NumInfo {
  std::vector<u8> paramKind, usedMask, reached, moveKind, getTblKind, setTblKind, getFieldKind;
  std::vector<u8> jmpKind, bKind, cKind, uvIsGuardedFn;
  std::vector<std::pair<u32, u64>> gGuards;
  std::vector<std::pair<Upval*, u64>> uvGuards;
  std::vector<LuaClosure*> callees;
  bool retIsVoid = false, hasMultiRet = false, needsSingleCl = false, allUpvalsRuntime = false, isPureLeaf = true, hasAnyCall = false;
  u32 maxRetRegs = 1, maxAnyArgs = 1;
};

static bool analyzeNumeric(VM& vm, LuaProto* fn, LuaClosure* cl,
                           std::unordered_map<LuaProto*, NumInfo>& allInfo,
                           std::unordered_map<LuaProto*, std::vector<NumCallSite>>& allCalls,
                           const std::vector<u8>* forcedParamKinds = nullptr) {
  if (fn->isVararg || fn->capturesOwnLocals || fn->hasCustomEnv || fn->hasTBC || fn->code.empty() || vm.anyArithMeta)
    return false;
  // Don't force functions whose loops contain field ops without warmed-up numeric PropICs
  u32 n = fn->nregs;
  size_t nc = fn->code.size();
  NumInfo info;
  info.paramKind.assign(fn->nparams, RK_NUM);
  info.usedMask.assign(n, 0);
  info.reached.assign(nc, 0);
  info.moveKind.assign(nc, RK_UNDEF);
  info.getTblKind.assign(nc, RK_NUM);
  info.setTblKind.assign(nc, RK_NUM);
  info.getFieldKind.assign(nc, RK_NUM);
  info.jmpKind.assign(nc, RK_BOOL);
  info.bKind.assign(nc, RK_NUM);
  info.cKind.assign(nc, RK_NUM);
  info.uvIsGuardedFn.assign(fn->upvalDescs.size(), 0);
  std::vector<u8> uvWritten(fn->upvalDescs.size(), 0);
  for (const BC& bc : fn->code)
    if (bc.op == OP_SETUPVAL && bc.b < uvWritten.size())
      uvWritten[bc.b] = 1;

  // Detect table params (directly or transitively via calls to known closures) and pure-leaf property
  auto protoUsesParamAsTbl = [](LuaProto* p, u32 idx) -> bool {
    if (idx >= p->nparams)
      return false;
    for (const BC& bc : p->code) {
      if ((bc.op == OP_GETTABLE || bc.op == OP_GETI || bc.op == OP_LEN || bc.op == OP_GETFIELD) && bc.b == idx)
        return true;
      if ((bc.op == OP_SETTABLE || bc.op == OP_SETI || bc.op == OP_SETFIELD) && bc.a == idx)
        return true;
    }
    return false;
  };
  std::vector<u8> usedAsTbl(n, 0);
  std::vector<i32> paramSrc(n, -1);
  std::vector<LuaProto*> regProto(n, nullptr);
  std::vector<u8> regIsIntrin(n, 0);
  std::vector<u8> callIsIntrin(nc, 0);
  for (u32 p = 0; p < fn->nparams; p++)
    paramSrc[p] = (i32)p;
  for (size_t pc = 0; pc < nc; pc++) {
    const BC& bc = fn->code[pc];
    if (bc.op == OP_GETTABLE || bc.op == OP_GETI || bc.op == OP_LEN)
      usedAsTbl[bc.b] = 1;
    else if (bc.op == OP_GETFIELD && bc.b < fn->nparams)
      usedAsTbl[bc.b] = 1;
    else if (bc.op == OP_SETTABLE || bc.op == OP_SETI || bc.op == OP_SETFIELD)
      usedAsTbl[bc.a] = 1;
    else if (bc.op == OP_MOVE) {
      paramSrc[bc.a] = paramSrc[bc.b];
      regProto[bc.a] = regProto[bc.b];
      regIsIntrin[bc.a] = regIsIntrin[bc.b];
    } else if (bc.op == OP_GETUPVAL && cl && bc.b < cl->nupvals && fn->singleClosure == cl &&
               (!fn->upvalDescs[bc.b].mutated || !uvWritten[bc.b])) {
      u64 v = *cl->upvals[bc.b]->loc;
      regProto[bc.a] = isFunc(v) ? asClosure(v)->proto : nullptr;
      regIsIntrin[bc.a] = (cfuncToIntrin(v) >= 0) ? 1 : 0;
      paramSrc[bc.a] = -1;
    } else if (bc.op == OP_GETGLOBAL) {
      u64 v = vm.globalVals[bc.b];
      regProto[bc.a] = isFunc(v) ? asClosure(v)->proto : nullptr;
      regIsIntrin[bc.a] = (cfuncToIntrin(v) >= 0) ? 1 : 0;
      paramSrc[bc.a] = -1;
    } else if (bc.op == OP_CALL || bc.op == OP_TAILCALL) {
      if (regIsIntrin[bc.a])
        callIsIntrin[pc] = 1;
      if (LuaProto* cp = regProto[bc.a]) {
        for (u32 k = 0; k < bc.b && k < cp->nparams; k++)
          if (paramSrc[bc.a + 1u + k] >= 0 && protoUsesParamAsTbl(cp, k))
            usedAsTbl[(u32)paramSrc[bc.a + 1u + k]] = 1;
      }
      paramSrc[bc.a] = -1;
      regProto[bc.a] = nullptr;
      regIsIntrin[bc.a] = 0;
    } else if (bc.op == OP_LOADK) {
      u64 v = fn->consts[bc.b];
      regProto[bc.a] = isFunc(v) ? asClosure(v)->proto : nullptr;
      regIsIntrin[bc.a] = (cfuncToIntrin(v) >= 0) ? 1 : 0;
      paramSrc[bc.a] = -1;
    } else if (bc.op == OP_NEWTABLE || bc.op == OP_NEWARR || (bc.op >= OP_ADD && bc.op <= OP_LE)) {
      paramSrc[bc.a] = -1;
      regProto[bc.a] = nullptr;
      regIsIntrin[bc.a] = 0;
    }
    if (bc.op == OP_SETTABLE || bc.op == OP_SETI || bc.op == OP_SETFIELD || bc.op == OP_SETGLOBAL ||
        bc.op == OP_SETUPVAL || bc.op == OP_NEWTABLE || bc.op == OP_NEWARR || bc.op == OP_CALL || bc.op == OP_TAILCALL)
      info.isPureLeaf = false;
  }
  for (u32 p = 0; p < fn->nparams; p++)
    if (forcedParamKinds && p < forcedParamKinds->size())
      info.paramKind[p] = (*forcedParamKinds)[p];
    else if (usedAsTbl[p])
      info.paramKind[p] = RK_TBL;

  // Helper: scan ahead to infer how register `reg` written at `pc` is used
  auto inferDstKind = [&](size_t pc, u32 reg, u8 defKind) -> u8 {
    for (size_t j = pc + 1; j < nc; j++) {
      const BC& nb = fn->code[j];
      if ((nb.op == OP_GETTABLE || nb.op == OP_GETI || nb.op == OP_LEN) && nb.b == reg)
        return RK_TBL;
      if (nb.op == OP_GETTABLE && (u32)nb.c == reg)
        return RK_NUM;
      if (nb.op == OP_FORPREP && (nb.a == reg || nb.a + 1u == reg || nb.a + 2u == reg))
        return RK_NUM;
      if (nb.op == OP_INTRIN && (nb.b == reg || (intrinArity(nb.c) == 2 && nb.b + 1u == reg)))
        return RK_NUM;
      if ((nb.op == OP_SETTABLE || nb.op == OP_SETI || nb.op == OP_SETFIELD) && nb.a == reg)
        return RK_TBL;
      if (nb.op == OP_GETFIELD && nb.b == reg) {
        const PropIC& ic = fn->propICs[(size_t)nb.c];
        return (!ic.mega && ic.count == 1 && ic.entries[0].kind == PK_OWN && ic.entries[0].valKind == 1) ? RK_TBL : RK_ANY;
      }
      if ((nb.op == OP_JMPF || nb.op == OP_JMPT) && nb.a == reg)
        return RK_BOOL;
      if (nb.op == OP_NOT && nb.b == reg)
        return RK_BOOL;
      if (nb.op == OP_CALL && nb.a == reg)
        return RK_ANY;
      if ((nb.op == OP_CALL || nb.op == OP_TAILCALL) && callIsIntrin[j]) {
        u32 hi = nb.a + nb.b + (fn->callICs[(size_t)nb.c].hasMultArg ? 1u : 0u);
        if (reg > nb.a && reg <= hi)
          return RK_NUM;
      }
      if (nb.op == OP_MOVE && nb.b == reg) {
        reg = nb.a;
        continue;
      }
      if ((nb.op >= OP_ADD && nb.op <= OP_LE) && (nb.b == reg || (u32)nb.c == reg))
        return RK_NUM;
      if (nb.op == OP_NEG || nb.op == OP_BNOT)
        if (nb.b == reg)
          return RK_NUM;
      if (nb.op == OP_SETTABLE && nb.b == reg)
        return RK_NUM;
      if ((nb.op == OP_SETTABLE || nb.op == OP_SETI) && (u32)nb.c == reg) {
        u8 vk = (j < fn->elemICs.size()) ? fn->elemICs[j].valKind : 0;
        if (vk == 4)
          return defKind;
        if (vk == 2)
          return RK_TBL;
        if (vk == 3)
          return RK_BOOL;
        return (u8)RK_NUM;
      }
      if (nb.op == OP_LOADK || nb.op == OP_MOVE || nb.op == OP_GETTABLE || nb.op == OP_GETI ||
          nb.op == OP_GETFIELD || (nb.op >= OP_ADD && nb.op <= OP_LE)) {
        if (nb.a == reg)
          break;
      }
    }
    return defKind;
  };

  for (const ElemIC& eic : fn->elemICs)
    if (eic.kind >= EK_CDATA_F64)
      return false;
  // Helper: check if table-load result `reg` at `pc` is tested for truthiness (`JMPF`/`JMPT`/`NOT`)
  // and whether it also has a value use (e.g., `local x = cache[j]; if x then j = x + len end`).
  auto checkTblTruthyUse = [&](size_t pc, u32 reg) -> u8 {
    bool hasBranch = false, hasValUse = false;
    for (size_t j = pc + 1; j < nc; j++) {
      const BC& nb = fn->code[j];
      if (nb.op == OP_MOVE && nb.b == reg) {
        if (hasBranch)
          hasValUse = true;
        else {
          reg = nb.a;
          continue;
        }
      }
      if (!hasBranch && nb.op == OP_NOT && nb.b == reg)
        return RK_BOOL;
      if ((nb.op == OP_JMPF || nb.op == OP_JMPT) && nb.a == reg)
        hasBranch = true;
      else if (nb.op == OP_NOT && nb.b == reg)
        hasBranch = true;
      else if (((nb.op >= OP_ADD && nb.op <= OP_LE) && (nb.b == reg || (u32)nb.c == reg)) ||
               ((nb.op == OP_NEG || nb.op == OP_BNOT || nb.op == OP_LEN || nb.op == OP_GETI || nb.op == OP_GETFIELD) && nb.b == reg) ||
               (nb.op == OP_GETTABLE && (nb.b == reg || (u32)nb.c == reg)) ||
               ((nb.op == OP_SETTABLE || nb.op == OP_SETI || nb.op == OP_SETFIELD) && (nb.a == reg || nb.b == reg || (u32)nb.c == reg)) ||
               (nb.op == OP_INTRIN && (nb.b == reg || (intrinArity(nb.c) == 2 && nb.b + 1u == reg))) ||
               ((nb.op == OP_CALL || nb.op == OP_TAILCALL) && reg >= nb.a && reg <= nb.a + nb.b) ||
               (nb.op == OP_RET && nb.b > 0 && nb.b != MULTRET && reg >= nb.a && reg < nb.a + nb.b)) {
        if (!hasBranch)
          return 0;
        hasValUse = true;
      }
      if (nb.a == reg && nb.op != OP_JMPF && nb.op != OP_JMPT && nb.op != OP_SETTABLE && nb.op != OP_SETI &&
          nb.op != OP_SETFIELD && nb.op != OP_SETGLOBAL && nb.op != OP_SETUPVAL && nb.op != OP_JMP && nb.op != OP_RET &&
          nb.op != OP_CLOSE && nb.op != OP_FORPREP && nb.op != OP_FORLOOP)
        break;
    }
    if (!hasBranch)
      return 0;
    return hasValUse ? (u8)RK_ANY : (u8)RK_BOOL;
  };

  std::vector<u8> tblElemIsTbl(n, 0);
  for (size_t pc = 0; pc < nc; pc++) {
    const BC& bc = fn->code[pc];
    if (bc.op == OP_GETTABLE || bc.op == OP_GETI) {
      u8 vk = (pc < fn->elemICs.size()) ? fn->elemICs[pc].valKind : 0;
      u8 tk = checkTblTruthyUse(pc, bc.a);
      if (tk) {
        info.getTblKind[pc] = tk;
      } else if (vk == 4) {
        info.getTblKind[pc] = RK_ANY;
      } else if (vk == 2) {
        info.getTblKind[pc] = RK_TBL;
        tblElemIsTbl[bc.b] = 1;
      } else if (vk == 3) {
        info.getTblKind[pc] = RK_BOOL;
      } else if (vk == 1) {
        info.getTblKind[pc] = RK_NUM;
      } else {
        u8 k = inferDstKind(pc, bc.a, RK_ANY);
        info.getTblKind[pc] = k;
        if (k == RK_TBL)
          tblElemIsTbl[bc.b] = 1;
      }
    }
  }
  // Pass 2: for 2D tables known to hold tables (e.g. `a[j][j]`), row swaps `a[j], a[jp] = a[jp], a[j]`
  // on call #1 (valKind==0) must infer RK_TBL, not RK_NUM!
  for (size_t pc = 0; pc < nc; pc++) {
    const BC& bc = fn->code[pc];
    if ((bc.op == OP_GETTABLE || bc.op == OP_GETI) && tblElemIsTbl[bc.b]) {
      u8 vk = (pc < fn->elemICs.size()) ? fn->elemICs[pc].valKind : 0;
      if (vk == 0 && info.getTblKind[pc] == RK_NUM) {
        bool usedAsNum = false;
        u32 reg = bc.a;
        for (size_t j = pc + 1; j < nc; j++) {
          const BC& nb = fn->code[j];
          if (nb.op == OP_MOVE && nb.b == reg) {
            reg = nb.a;
            continue;
          }
          if (((nb.op >= OP_ADD && nb.op <= OP_LE) && (nb.b == reg || (u32)nb.c == reg)) ||
              ((nb.op == OP_NEG || nb.op == OP_BNOT) && nb.b == reg) ||
              (nb.op == OP_INTRIN && (nb.b == reg || (intrinArity(nb.c) == 2 && nb.b + 1u == reg)))) {
            usedAsNum = true;
            break;
          }
          if ((nb.op == OP_SETTABLE || nb.op == OP_SETI) && (u32)nb.c == reg && tblElemIsTbl[nb.a])
            break;
          if (nb.a == reg && nb.op != OP_SETTABLE && nb.op != OP_SETI && nb.op != OP_SETFIELD)
            break;
        }
        if (!usedAsNum)
          info.getTblKind[pc] = RK_TBL;
      }
    }
  }

  std::vector<std::vector<u8>> st(nc, std::vector<u8>(n, RK_UNDEF));
  std::vector<std::vector<u64>> fnSt(nc, std::vector<u64>(n, 0));
  info.reached[0] = 1;
  for (u32 p = 0; p < fn->nparams; p++)
    st[0][p] = info.paramKind[p];

  auto merge = [&](size_t dst, const std::vector<u8>& cur, const std::vector<u64>& cfn) -> bool {
    if (dst >= nc)
      return false;
    if (!info.reached[dst]) {
      info.reached[dst] = 1;
      st[dst] = cur;
      fnSt[dst] = cfn;
      return true;
    }
    bool chg = false;
    for (u32 r = 0; r < n; r++) {
      if (cur[r] == RK_UNDEF || (st[dst][r] == cur[r] && (cur[r] != RK_FN || fnSt[dst][r] == cfn[r])))
        continue;
      if (st[dst][r] == RK_UNDEF) {
        st[dst][r] = cur[r];
        fnSt[dst][r] = cfn[r];
        chg = true;
      } else if (st[dst][r] != RK_CONFLICT) {
        st[dst][r] = RK_CONFLICT;
        fnSt[dst][r] = 0;
        chg = true;
      }
    }
    return chg;
  };

  for (int it = 0, chg = 1; chg && it < 64; it++) {
    chg = 0;
    for (size_t pc = 0; pc < nc; pc++) {
      if (!info.reached[pc])
        continue;
      auto cur = st[pc];
      auto cfn = fnSt[pc];
      const BC& bc = fn->code[pc];
      if (bc.op == OP_LOADK) {
        u64 v = fn->consts[bc.b];
        if (isNum(v))
          cur[bc.a] = RK_NUM;
        else if (isBool(v))
          cur[bc.a] = RK_BOOL;
        else if ((isFunc(v) && !asClosure(v)->proto->capturesOwnLocals) || cfuncToIntrin(v) >= 0) {
          cur[bc.a] = RK_FN;
          cfn[bc.a] = v;
        } else
          cur[bc.a] = RK_ANY;
        if (cur[bc.a] != RK_FN)
          cfn[bc.a] = 0;
      } else if (bc.op == OP_MOVE) {
        cur[bc.a] = cur[bc.b];
        cfn[bc.a] = cfn[bc.b];
      } else if (bc.op == OP_GETGLOBAL) {
        u64 v = vm.globalVals[bc.b];
        if ((isFunc(v) && !asClosure(v)->proto->capturesOwnLocals) || cfuncToIntrin(v) >= 0) {
          cur[bc.a] = RK_FN;
          cfn[bc.a] = v;
        } else {
          cur[bc.a] = RK_ANY;
          cfn[bc.a] = 0;
        }
      } else if (bc.op == OP_GETUPVAL) {
        if (!cl) {
          if (bc.b >= fn->upvalDescs.size())
            return false;
          info.allUpvalsRuntime = true;
          cur[bc.a] = RK_NUM;
          cfn[bc.a] = 0;
        } else {
          if (bc.b >= cl->nupvals)
            return false;
          const UpvalDesc& ud = fn->upvalDescs[bc.b];
          u64 v = *cl->upvals[bc.b]->loc;
          if (!ud.mutated && fn->singleClosure == cl) {
            info.needsSingleCl = true;
            if (isNum(v)) {
              cur[bc.a] = RK_NUM;
              cfn[bc.a] = 0;
            } else if (isBool(v)) {
              cur[bc.a] = RK_BOOL;
              cfn[bc.a] = 0;
            } else if (isTbl(v)) {
              cur[bc.a] = RK_TBL;
              cfn[bc.a] = 0;
            } else if (cfuncToIntrin(v) >= 0 || (isFunc(v) && !asClosure(v)->proto->capturesOwnLocals)) {
              cur[bc.a] = RK_FN;
              cfn[bc.a] = v;
            } else {
              cur[bc.a] = RK_ANY;
              cfn[bc.a] = 0;
            }
          } else if (fn->singleClosure == cl && !uvWritten[bc.b] &&
                     (cfuncToIntrin(v) >= 0 || (isFunc(v) && !asClosure(v)->proto->capturesOwnLocals))) {
            info.needsSingleCl = true;
            cur[bc.a] = RK_FN;
            cfn[bc.a] = v;
          } else if (isNum(v)) {
            cur[bc.a] = RK_NUM;
            cfn[bc.a] = 0;
          } else
            return false;
        }
      } else if (bc.op == OP_SETUPVAL) {
        // Must store numeric
      } else if (bc.op == OP_NEWTABLE) {
        cur[bc.a] = RK_TBL;
        cfn[bc.a] = 0;
      } else if (bc.op == OP_GETTABLE || bc.op == OP_GETI) {
        cur[bc.a] = info.getTblKind[pc];
        cfn[bc.a] = 0;
      } else if (bc.op == OP_GETFIELD) {
        const PropIC& ic = fn->propICs[(size_t)bc.c];
        if (cur[bc.b] == RK_TBL && !ic.mega && ic.count == 1 && ic.entries[0].kind == PK_OWN && ic.entries[0].valKind == 1)
          cur[bc.a] = RK_NUM;
        else if (cur[bc.b] == RK_ANY)
          cur[bc.a] = RK_ANY;
        else
          return false;
        cfn[bc.a] = 0;
      } else if (isBinNumOp(bc.op) || isUnNumOp(bc.op) || bc.op == OP_INTRIN ||
                 bc.op == OP_LEN || bc.op == OP_FORPREP || bc.op == OP_FORLOOP) {
        cur[bc.a] = RK_NUM;
        cfn[bc.a] = 0;
      } else if (bc.op == OP_CALL || bc.op == OP_TAILCALL) {
        const CallIC& cic = fn->callICs[(size_t)bc.c];
        bool prevIs1RetFn = (pc > 0 && fn->code[pc - 1].op == OP_CALL &&
                             fn->callICs[(size_t)fn->code[pc - 1].c].nwant == MULTRET &&
                             st[pc - 1][fn->code[pc - 1].a] == RK_FN);
        bool nextConsumesMult = (bc.op == OP_CALL && cic.nwant == MULTRET && pc + 1 < nc &&
                                 (((fn->code[pc + 1].op == OP_CALL || fn->code[pc + 1].op == OP_TAILCALL) &&
                                   fn->callICs[(size_t)fn->code[pc + 1].c].hasMultArg) ||
                                  (fn->code[pc + 1].op == OP_RET && fn->code[pc + 1].b == MULTRET)));
        if (cur[bc.a] == RK_FN) {
          if (cic.hasMultArg && !prevIs1RetFn)
            return false;
          if (bc.op == OP_CALL && cic.nwant > 1 && !(cic.nwant == MULTRET && nextConsumesMult))
            return false;
          cur[bc.a] = RK_NUM;
        } else if (bc.op == OP_CALL && cur[bc.a] == RK_ANY) {
          if (cic.nwant > 1 && cic.nwant != MULTRET)
            return false;
          cur[bc.a] = (cic.nwant == 0 || cic.nwant == MULTRET) ? (u8)RK_ANY : inferDstKind(pc, bc.a, RK_ANY);
        } else
          return false;
        cfn[bc.a] = 0;
      } else if ((bc.op >= OP_EQ && bc.op <= OP_LE) || bc.op == OP_NOT) {
        cur[bc.a] = RK_BOOL;
        cfn[bc.a] = 0;
      } else if (bc.op != OP_SETTABLE && bc.op != OP_SETI && bc.op != OP_SETFIELD &&
                 bc.op != OP_JMP && bc.op != OP_JMPF && bc.op != OP_JMPT && bc.op != OP_RET && bc.op != OP_CLOSE)
        return false;

      if (bc.op == OP_JMP)
        chg |= merge((size_t)((ptrdiff_t)pc + 1 + bc.c), cur, cfn);
      else if (bc.op == OP_JMPF || bc.op == OP_JMPT) {
        if (cur[bc.a] == RK_NUM || cur[bc.a] == RK_TBL) {
          chg |= merge(bc.op == OP_JMPT ? (size_t)((ptrdiff_t)pc + 1 + bc.c) : (pc + 1), cur, cfn);
        } else {
          chg |= merge((size_t)((ptrdiff_t)pc + 1 + bc.c), cur, cfn);
          chg |= merge(pc + 1, cur, cfn);
        }
      } else if (bc.op == OP_FORPREP || bc.op == OP_FORLOOP) {
        chg |= merge((size_t)((ptrdiff_t)pc + 1 + bc.c), cur, cfn);
        chg |= merge(pc + 1, cur, cfn);
      } else if (bc.op != OP_RET && bc.op != OP_TAILCALL)
        chg |= merge(pc + 1, cur, cfn);
    }
  }

  std::vector<NumCallSite> calls;
  bool seenVoidRet = false, seenValRet = false;
  for (u32 p = 0; p < fn->nparams; p++)
    info.usedMask[p] |= (u8)(1u << info.paramKind[p]);
  for (size_t pc = 0; pc < nc; pc++) {
    if (!info.reached[pc])
      continue;
    const auto& cur = st[pc];
    const BC& bc = fn->code[pc];
    auto use = [&](u32 r, u8 k) { info.usedMask[r] |= (u8)(1u << k); };
    if (bc.op == OP_LOADK) {
      u64 v = fn->consts[bc.b];
      if (isNum(v))
        use(bc.a, RK_NUM);
      else if (isBool(v))
        use(bc.a, RK_BOOL);
      else if (!((isFunc(v) && !asClosure(v)->proto->capturesOwnLocals) || cfuncToIntrin(v) >= 0))
        use(bc.a, RK_ANY);
    } else if (bc.op == OP_MOVE) {
      u8 k = cur[bc.b];
      if (k < RK_NUM || k > RK_ANY)
        return false;
      info.moveKind[pc] = k;
      if (k != RK_FN) {
        use(bc.a, k);
        use(bc.b, k);
      }
    } else if (bc.op == OP_GETGLOBAL) {
      u64 v = vm.globalVals[bc.b];
      if ((isFunc(v) && !asClosure(v)->proto->capturesOwnLocals) || cfuncToIntrin(v) >= 0)
        info.gGuards.push_back({bc.b, v});
      else
        use(bc.a, RK_ANY);
    } else if (bc.op == OP_GETUPVAL) {
      const UpvalDesc& ud = fn->upvalDescs[bc.b];
      if (!info.allUpvalsRuntime && !ud.mutated && cl && fn->singleClosure == cl) {
        u64 v = *cl->upvals[bc.b]->loc;
        if (isNum(v))
          use(bc.a, RK_NUM);
        else if (isBool(v))
          use(bc.a, RK_BOOL);
        else if (isTbl(v))
          use(bc.a, RK_TBL);
        else if (cfuncToIntrin(v) < 0 && !(isFunc(v) && !asClosure(v)->proto->capturesOwnLocals))
          use(bc.a, RK_ANY);
      } else if (!info.allUpvalsRuntime && cl && fn->singleClosure == cl && !uvWritten[bc.b] && cur[bc.a] == RK_FN) {
        u64 v = *cl->upvals[bc.b]->loc;
        info.uvIsGuardedFn[bc.b] = 1;
        info.uvGuards.push_back({cl->upvals[bc.b], v});
      } else {
        use(bc.a, RK_NUM);
      }
    } else if (bc.op == OP_SETUPVAL) {
      if (cur[bc.a] != RK_NUM)
        return false;
      use(bc.a, RK_NUM);
    } else if (bc.op == OP_NEWTABLE) {
      use(bc.a, RK_TBL);
      info.hasAnyCall = true;  // needs GC frame
    } else if (isBinNumOp(bc.op)) {
      u8 bk = cur[bc.b], ck = cur[(u32)bc.c];
      if ((bk != RK_NUM && bk != RK_ANY) || (ck != RK_NUM && ck != RK_ANY))
        return false;
      info.bKind[pc] = bk;
      info.cKind[pc] = ck;
      if (bk == RK_ANY)
        use(bc.b, RK_ANY);
      if (ck == RK_ANY)
        use((u32)bc.c, RK_ANY);
      use(bc.a, RK_NUM);
    } else if (bc.op >= OP_EQ && bc.op <= OP_LE) {
      if (cur[bc.b] != RK_NUM || cur[(u32)bc.c] != RK_NUM)
        return false;
      use(bc.a, RK_BOOL);
    } else if (isUnNumOp(bc.op)) {
      u8 bk = cur[bc.b];
      if (bk != RK_NUM && bk != RK_ANY)
        return false;
      info.bKind[pc] = bk;
      if (bk == RK_ANY)
        use(bc.b, RK_ANY);
      use(bc.a, RK_NUM);
    } else if (bc.op == OP_NOT) {
      if (cur[bc.b] != RK_BOOL)
        return false;
      use(bc.a, RK_BOOL);
    } else if (bc.op == OP_INTRIN) {
      if (cur[bc.b] != RK_NUM || (intrinArity(bc.c) == 2 && cur[bc.b + 1u] != RK_NUM))
        return false;
      use(bc.a, RK_NUM);
    } else if (bc.op == OP_GETTABLE) {
      if (cur[bc.b] != RK_TBL || cur[(u32)bc.c] != RK_NUM)
        return false;
      use(bc.a, info.getTblKind[pc]);
      use(bc.b, RK_TBL);
    } else if (bc.op == OP_GETI) {
      if (cur[bc.b] != RK_TBL)
        return false;
      use(bc.a, info.getTblKind[pc]);
      use(bc.b, RK_TBL);
    } else if (bc.op == OP_SETTABLE) {
      u8 vk = cur[(u32)bc.c];
      if (cur[bc.a] != RK_TBL || cur[bc.b] != RK_NUM || (vk != RK_NUM && vk != RK_TBL && vk != RK_BOOL))
        return false;
      info.setTblKind[pc] = vk;
      use(bc.a, RK_TBL);
      use((u32)bc.c, vk);
    } else if (bc.op == OP_SETI) {
      u8 vk = cur[(u32)bc.c];
      if (cur[bc.a] != RK_TBL || (vk != RK_NUM && vk != RK_TBL && vk != RK_BOOL))
        return false;
      info.setTblKind[pc] = vk;
      use(bc.a, RK_TBL);
      use((u32)bc.c, vk);
    } else if (bc.op == OP_GETFIELD) {
      if (cur[bc.b] == RK_TBL) {
        info.getFieldKind[pc] = RK_NUM;
        use(bc.a, RK_NUM);
        use(bc.b, RK_TBL);
      } else if (cur[bc.b] == RK_ANY) {
        info.getFieldKind[pc] = RK_ANY;
        use(bc.a, RK_ANY);
        use(bc.b, RK_ANY);
      } else
        return false;
    } else if (bc.op == OP_SETFIELD) {
      const PropIC& ic = fn->propICs[bc.b];
      if (ic.mega || ic.count != 1 || ic.entries[0].kind != PK_OWN)
        return false;
      if (cur[bc.a] != RK_TBL || cur[(u32)bc.c] != RK_NUM)
        return false;
      use(bc.a, RK_TBL);
      use((u32)bc.c, RK_NUM);
    } else if (bc.op == OP_LEN) {
      if (cur[bc.b] != RK_TBL)
        return false;
      use(bc.a, RK_NUM);
      use(bc.b, RK_TBL);
    } else if (bc.op == OP_JMPF || bc.op == OP_JMPT) {
      u8 jk = cur[bc.a];
      if (jk != RK_BOOL && jk != RK_NUM && jk != RK_TBL && jk != RK_ANY)
        return false;
      info.jmpKind[pc] = jk;
      if (jk == RK_ANY)
        use(bc.a, RK_ANY);
    } else if (bc.op == OP_FORPREP || bc.op == OP_FORLOOP) {
      if (cur[bc.a] != RK_NUM || cur[bc.a + 1u] != RK_NUM || cur[bc.a + 2u] != RK_NUM)
        return false;
      use(bc.a, RK_NUM);
      use(bc.a + 1u, RK_NUM);
      use(bc.a + 2u, RK_NUM);
    } else if (bc.op == OP_CALL || bc.op == OP_TAILCALL) {
      bool isTail = (bc.op == OP_TAILCALL);
      const CallIC& cic = fn->callICs[(size_t)bc.c];
      if (cur[bc.a] == RK_FN) {
        bool prevIs1Ret = (cic.hasMultArg && !calls.empty() && calls.back().pc == pc - 1 && !calls.back().anyCall &&
                           fn->code[pc - 1].op == OP_CALL && fn->callICs[(size_t)fn->code[pc - 1].c].nwant == MULTRET);
        u32 effN = cic.hasMultArg ? (prevIs1Ret ? (u32)bc.b + 1u : 0xffffffffu) : (u32)bc.b;
        u32 fReg = prevIs1Ret ? (u32)fn->code[pc - 1].a : 0u;
        if (effN == 0xffffffffu)
          return false;
        auto argR = [&](u32 k) -> u32 { return (prevIs1Ret && k == bc.b) ? fReg : (bc.a + 1u + k); };
        u64 fv = fnSt[pc][bc.a];
        if (!fv)
          return false;
        int iid = cfuncToIntrin(fv);
        if (iid >= 0) {
          bool isVarBit = (iid == IN_BIT_BAND || iid == IN_BIT_BOR || iid == IN_BIT_BXOR);
          u32 want = intrinArity(iid);
          if (isVarBit ? (effN < 2) : (effN != want))
            return false;
          for (u32 k = 0; k < effN; k++)
            if (cur[argR(k)] != RK_NUM)
              return false;
          calls.push_back({(u32)pc, nullptr, nullptr, iid, false, RK_NUM, {}, effN, fReg, prevIs1Ret, isTail});
          use(bc.a, RK_NUM);
          if (isTail)
            seenValRet = true;
        } else if (isFunc(fv)) {
          LuaClosure* ccl = asClosure(fv);
          if (ccl->proto->nparams != effN)
            return false;
          calls.push_back({(u32)pc, ccl, nullptr, -1, false, RK_NUM, {}, effN, fReg, prevIs1Ret, isTail});
          use(bc.a, RK_NUM);
          info.callees.push_back(ccl);
          if (isTail)
            seenValRet = true;
        } else
          return false;
      } else if (!isTail && cur[bc.a] == RK_ANY) {
        if (cic.nwant > 1 && cic.nwant != MULTRET)
          return false;
        NumCallSite cs;
        cs.pc = (u32)pc;
        cs.anyCall = true;
        cs.effNargs = bc.b;
        cs.retKind = (cic.nwant == 0 || cic.nwant == MULTRET) ? (u8)RK_UNDEF : inferDstKind(pc, bc.a, RK_ANY);
        if (cs.retKind != RK_UNDEF && cs.retKind != RK_NUM && cs.retKind != RK_ANY)
          return false;
        for (u32 k = 0; k < bc.b; k++) {
          u8 ak = cur[bc.a + 1u + k];
          if (ak == RK_UNDEF || ak == RK_FN)
            return false;
          cs.argKinds.push_back(ak);
          use(bc.a + 1u + k, ak);
        }
        use(bc.a, RK_ANY);
        if (cs.retKind != RK_UNDEF)
          use(bc.a, cs.retKind);
        if (bc.b > info.maxAnyArgs)
          info.maxAnyArgs = bc.b;
        info.hasAnyCall = true;
        calls.push_back(std::move(cs));
      } else
        return false;
    } else if (bc.op == OP_RET) {
      if (bc.b == MULTRET) {
        bool prevIs1Ret = (!calls.empty() && calls.back().pc == pc - 1 && !calls.back().anyCall &&
                           fn->code[pc - 1].op == OP_CALL && fn->callICs[(size_t)fn->code[pc - 1].c].nwant == MULTRET);
        if (!prevIs1Ret)
          return false;
        u32 tot = (u32)bc.c + 1u;
        seenValRet = true;
        if (tot > 1) {
          info.hasMultiRet = true;
          if (tot > info.maxRetRegs)
            info.maxRetRegs = tot;
        }
        for (u32 k = 0; k < (u32)bc.c; k++)
          if (cur[bc.a + k] != RK_NUM)
            return false;
        if (cur[fn->code[pc - 1].a] != RK_NUM)
          return false;
      } else if (bc.b == 0) {
        seenVoidRet = true;
      } else {
        seenValRet = true;
        if (bc.b > 1) {
          info.hasMultiRet = true;
          if (bc.b > info.maxRetRegs)
            info.maxRetRegs = bc.b;
        }
        for (u16 k = 0; k < bc.b; k++)
          if (cur[bc.a + k] != RK_NUM)
            return false;
      }
    }
  }
  if (seenVoidRet && !seenValRet)
    info.retIsVoid = true;
  if (!info.uvGuards.empty() && info.hasAnyCall)
    return false;

  // Identify speculative numeric closure targets for `anyCall` sites (e.g., `rand = make_rng(...)` in scimark)
  auto factoryReturnedProto = [](LuaProto* fp) -> LuaProto* {
    if (!fp || fp->subProtos.empty())
      return nullptr;
    std::vector<LuaProto*> regCl(fp->nregs, nullptr);
    LuaProto* retP = nullptr;
    for (const BC& bc : fp->code) {
      if (bc.op == OP_CLOSURE && bc.b < fp->subProtos.size())
        regCl[bc.a] = fp->subProtos[bc.b];
      else if (bc.op == OP_MOVE)
        regCl[bc.a] = regCl[bc.b];
      else if (bc.op == OP_RET && bc.b == 1 && regCl[bc.a]) {
        if (retP && retP != regCl[bc.a])
          return nullptr;
        retP = regCl[bc.a];
      }
    }
    return retP;
  };
  std::vector<LuaProto*> regSpec(n, nullptr), regFactory(n, nullptr), specToAnalyze;
  std::unordered_map<u32, size_t> callIdxAt;
  for (size_t i = 0; i < calls.size(); i++)
    callIdxAt[calls[i].pc] = i;
  for (size_t pc = 0; pc < nc; pc++) {
    const BC& bc = fn->code[pc];
    if (bc.op == OP_MOVE) {
      regSpec[bc.a] = regSpec[bc.b];
      regFactory[bc.a] = regFactory[bc.b];
    } else if (bc.op == OP_GETUPVAL && cl && bc.b < cl->nupvals && !fn->upvalDescs[bc.b].mutated && fn->singleClosure == cl) {
      u64 v = *cl->upvals[bc.b]->loc;
      regFactory[bc.a] = isFunc(v) ? asClosure(v)->proto : nullptr;
      regSpec[bc.a] = nullptr;
    } else if (bc.op == OP_GETGLOBAL) {
      u64 v = vm.globalVals[bc.b];
      regFactory[bc.a] = isFunc(v) ? asClosure(v)->proto : nullptr;
      regSpec[bc.a] = nullptr;
    } else if (bc.op == OP_CALL) {
      if (auto it = callIdxAt.find((u32)pc); it != callIdxAt.end()) {
        NumCallSite& cs = calls[it->second];
        if (cs.anyCall && (cs.retKind == RK_NUM || cs.retKind == RK_UNDEF)) {
          const CallIC& cic = fn->callICs[(size_t)bc.c];
          LuaProto* cand = nullptr;
          if (!cic.mega && cic.count > 0 && isFunc(cic.targets[0]))
            cand = asClosure(cic.targets[0])->proto;
          else if (regSpec[bc.a])
            cand = regSpec[bc.a];
          if (cand && cand != fn && !cand->capturesOwnLocals && !cand->isVararg && cand->nparams == bc.b) {
            cs.specProto = cand;
            specToAnalyze.push_back(cand);
          }
        }
      }
      LuaProto* rp = regFactory[bc.a] ? factoryReturnedProto(regFactory[bc.a]) : nullptr;
      regSpec[bc.a] = rp;
      regFactory[bc.a] = nullptr;
    } else if (bc.op == OP_LOADK || bc.op == OP_NEWTABLE || bc.op == OP_NEWARR || bc.op == OP_GETTABLE ||
               bc.op == OP_GETI || bc.op == OP_GETFIELD || (bc.op >= OP_ADD && bc.op <= OP_LE)) {
      regSpec[bc.a] = nullptr;
      regFactory[bc.a] = nullptr;
    }
  }

  allInfo[fn] = info;
  allCalls[fn] = calls;
  for (LuaClosure* ccl : info.callees)
    if (!allInfo.count(ccl->proto) && !analyzeNumeric(vm, ccl->proto, ccl, allInfo, allCalls))
      return false;
  for (LuaProto* sp : specToAnalyze) {
    if (!allInfo.count(sp)) {
      auto savedInfo = allInfo;
      auto savedCalls = allCalls;
      if (!analyzeNumeric(vm, sp, nullptr, allInfo, allCalls)) {
        allInfo = std::move(savedInfo);
        allCalls = std::move(savedCalls);
      }
    }
  }
  for (NumCallSite& cs : allCalls[fn]) {
    if (cs.calleeCl) {
      const BC& bc = fn->code[cs.pc];
      const NumInfo& ci = allInfo[cs.calleeCl->proto];
      if (ci.hasMultiRet)
        return false;
      for (u32 k = 0; k < cs.calleeCl->proto->nparams; k++)
        if (st[cs.pc][bc.a + 1u + k] != ci.paramKind[k])
          return false;
    } else if (cs.specProto) {
      auto it = allInfo.find(cs.specProto);
      if (it == allInfo.end() || it->second.hasMultiRet || it->second.needsSingleCl) {
        cs.specProto = nullptr;
        continue;
      }
      bool okA = true;
      for (u32 k = 0; k < cs.specProto->nparams; k++)
        if (k >= cs.argKinds.size() || cs.argKinds[k] != it->second.paramKind[k])
          okA = false;
      if (!okA)
        cs.specProto = nullptr;
    }
  }
  return true;
}

static std::vector<std::vector<u32>> computeLiveRegs(const LuaProto* fn, bool liveInOnly = false);

static void emitNumericFunc(VM& vm, IRFunc* f, LuaProto* fn, LuaClosure* cl, const NumInfo& info,
                            const std::vector<NumCallSite>& calls,
                            const std::unordered_map<LuaProto*, NumInfo>& allInfo,
                            const std::unordered_map<LuaProto*, u32>& numIdx, HostDecls& H) {
  IRBuilder B{f};
  Block* entry = f->newBlock(nullptr);
  Inst* vmArg = B.arg(entry, 0, IT_W);
  Inst* clArg = B.arg(entry, 1, IT_W);
  u32 bufSz = std::max(info.maxRetRegs, info.maxAnyArgs);
  Inst* retBufSlot = (info.hasMultiRet || info.hasAnyCall) ? B.slot(entry, bufSz * 8) : nullptr;
  Inst* anyNumTmpSlot = B.slot(entry);
  std::vector<Inst*> numS(fn->nregs, nullptr), boolS(fn->nregs, nullptr), tblS(fn->nregs, nullptr), anyS(fn->nregs, nullptr);
  std::vector<u32> gcRootRegs;  // registers that hold tblS or anyS
  for (u32 r = 0; r < fn->nregs; r++) {
    if (info.usedMask[r] & (1u << RK_NUM)) {
      numS[r] = B.slot(entry);
      B.st(entry, numS[r], (r < fn->nparams && info.paramKind[r] == RK_NUM) ? B.arg(entry, r + 2, IT_F64) : B.cF(entry, 0.0), TC_FLOAT + 3);
    }
    if (info.usedMask[r] & (1u << RK_BOOL)) {
      boolS[r] = B.slot(entry);
      B.st(entry, boolS[r], B.cW(entry, 0), TC_INT + 3);
    }
    if (info.usedMask[r] & (1u << RK_TBL)) {
      tblS[r] = B.slot(entry);
      B.st(entry, tblS[r], (r < fn->nparams && info.paramKind[r] == RK_TBL) ? B.arg(entry, r + 2, IT_W) : B.cW(entry, (i64)TAG_NIL), TC_INT + 3);
      gcRootRegs.push_back(r);
    }
    if (info.usedMask[r] & (1u << RK_ANY)) {
      anyS[r] = B.slot(entry);
      B.st(entry, anyS[r], B.cW(entry, (i64)TAG_NIL), TC_INT + 3);
      if (!(info.usedMask[r] & (1u << RK_TBL)))
        gcRootRegs.push_back(r);
    }
  }
  Inst *gcFrameSlot = nullptr, *rootBufSlot = nullptr, *savedGcPrev = nullptr;
  if (info.hasAnyCall && !gcRootRegs.empty()) {
    gcFrameSlot = B.slot(entry, (u32)sizeof(VmGcFrame));
    rootBufSlot = B.slot(entry, (u32)gcRootRegs.size() * 16);
    Inst* gcTopAddr = B.cW(entry, (i64)(uintptr_t)&vm.gcTop);
    savedGcPrev = B.ld(entry, gcTopAddr, IT_W, TC_VM_STATE);
    B.stOff(entry, gcFrameSlot, (i64)offsetof(VmGcFrame, prev), savedGcPrev, TC_INT + 3);
    B.stOff(entry, gcFrameSlot, (i64)offsetof(VmGcFrame, slots), rootBufSlot, TC_INT + 3);
    B.stOff(entry, gcFrameSlot, (i64)offsetof(VmGcFrame, count), B.cW(entry, 0), TC_INT + 3);
    B.st(entry, gcTopAddr, gcFrameSlot, TC_VM_STATE);
  }
  auto bmap = buildBlocks(f, fn->code);
  // Detect private non-escaping local numeric tables anywhere outside loops
  // (e.g., p/q/s in fannkuchredux; x/y/val/col/row in scimark bench_sparse).
  size_t nc = fn->code.size();
  std::vector<u8> inLoop(nc, 0);
  for (size_t pc = 0; pc < nc; pc++) {
    const BC& bc = fn->code[pc];
    if (bc.op == OP_JMP || bc.op == OP_JMPF || bc.op == OP_JMPT || bc.op == OP_FORLOOP || bc.op == OP_TFORLOOP) {
      ptrdiff_t tgt = (ptrdiff_t)pc + 1 + bc.c;
      if (tgt >= 0 && (size_t)tgt <= pc)
        for (size_t j = (size_t)tgt; j <= pc; j++)
          inLoop[j] = 1;
    }
  }
  std::vector<Inst*> privArrS(fn->nregs, nullptr), privLenS(fn->nregs, nullptr);
  for (size_t pc = 0; pc < nc; pc++) {
    if (!info.reached[pc] || inLoop[pc] || fn->code[pc].op != OP_NEWTABLE)
      continue;
    u32 tmp = fn->code[pc].a;
    u32 r = tmp;
    size_t defPc = pc;
    bool viaMove = false;
    if (pc + 1 < nc && info.reached[pc + 1] && !inLoop[pc + 1] && !bmap[pc + 1] &&
        fn->code[pc + 1].op == OP_MOVE && info.moveKind[pc + 1] == RK_TBL && fn->code[pc + 1].b == tmp) {
      r = fn->code[pc + 1].a;
      defPc = pc + 1;
      viaMove = (r != tmp);
    }
    if (r < fn->nparams || !tblS[r] || privArrS[r])
      continue;
    // Check `tmp` does not escape after `defPc` when moved to `r`
    if (viaMove) {
      bool tmpSafe = false, tmpEsc = false;
      for (size_t j = defPc + 1; j < nc; j++) {
        if (bmap[j])
          break;
        const BC& nb = fn->code[j];
        if ((nb.op == OP_MOVE && nb.b == tmp) ||
            ((nb.op == OP_GETTABLE || nb.op == OP_GETI || nb.op == OP_LEN || nb.op == OP_GETFIELD) && nb.b == tmp) ||
            ((nb.op == OP_SETTABLE || nb.op == OP_SETI || nb.op == OP_SETFIELD) && (nb.a == tmp || (u32)nb.c == tmp)) ||
            ((nb.op == OP_SETGLOBAL || nb.op == OP_SETUPVAL) && nb.a == tmp)) {
          tmpEsc = true;
          break;
        }
        if (nb.op == OP_CALL) {
          for (u32 k = 0; k <= nb.b; k++)
            if (nb.a + k == tmp)
              tmpEsc = true;
          if (tmpEsc)
            break;
        }
        if (nb.op == OP_JMP || nb.op == OP_JMPF || nb.op == OP_JMPT || nb.op == OP_FORPREP || nb.op == OP_FORLOOP || nb.op == OP_RET)
          break;
        if (nb.op == OP_NEWTABLE && nb.a == tmp) {
          tmpSafe = true;
          break;
        }
        if (nb.op == OP_MOVE && nb.a == tmp && nb.b != tmp) {
          tmpSafe = true;
          break;
        }
      }
      if (tmpEsc)
        continue;
      if (!tmpSafe) {
        // Verify `tmp` is never read anywhere in the rest of the function
        for (size_t j = defPc + 1; j < nc && !tmpEsc; j++) {
          if (!info.reached[j])
            continue;
          const BC& nb = fn->code[j];
          if ((nb.op == OP_MOVE && nb.b == tmp) ||
              ((nb.op == OP_GETTABLE || nb.op == OP_GETI || nb.op == OP_LEN || nb.op == OP_GETFIELD) && nb.b == tmp) ||
              ((nb.op == OP_SETTABLE || nb.op == OP_SETI || nb.op == OP_SETFIELD) && (nb.a == tmp || (u32)nb.c == tmp)) ||
              ((nb.op == OP_SETGLOBAL || nb.op == OP_SETUPVAL) && nb.a == tmp))
            tmpEsc = true;
          else if (nb.op == OP_CALL)
            for (u32 k = 0; k <= nb.b; k++)
              if (nb.a + k == tmp)
                tmpEsc = true;
        }
        if (tmpEsc)
          continue;
      }
    }
    // Verify `r` is never accessed as a table before `defPc`, and never redefined or escaped after `defPc`
    bool ok = true, usedAfter = false;
    for (size_t j = 0; j < defPc && ok; j++) {
      if (!info.reached[j])
        continue;
      const BC& nb = fn->code[j];
      if (((nb.op == OP_GETTABLE || nb.op == OP_GETI || nb.op == OP_LEN || nb.op == OP_GETFIELD) && nb.b == r) ||
          ((nb.op == OP_SETTABLE || nb.op == OP_SETI || nb.op == OP_SETFIELD) && nb.a == r))
        ok = false;
    }
    for (size_t j = defPc + 1; j < nc && ok; j++) {
      if (!info.reached[j])
        continue;
      const BC& nb = fn->code[j];
      if (nb.op == OP_NEWTABLE) {
        if (nb.a == r)
          ok = false;
      } else if (nb.op == OP_MOVE) {
        if (nb.a == r || (info.moveKind[j] == RK_TBL && nb.b == r))
          ok = false;
      } else if (nb.op == OP_GETTABLE || nb.op == OP_GETI) {
        if (nb.b == r) {
          usedAfter = true;
          if (info.getTblKind[j] != RK_NUM)
            ok = false;
        }
        if (info.getTblKind[j] == RK_TBL && nb.a == r)
          ok = false;
      } else if (nb.op == OP_SETTABLE || nb.op == OP_SETI) {
        if (nb.a == r) {
          usedAfter = true;
          if (info.setTblKind[j] != RK_NUM)
            ok = false;
        }
        if (info.setTblKind[j] == RK_TBL && (u32)nb.c == r)
          ok = false;
      } else if (nb.op == OP_LEN) {
        if (nb.b == r)
          usedAfter = true;
      } else if (nb.op == OP_GETUPVAL || nb.op == OP_GETGLOBAL) {
        if (nb.a == r)
          ok = false;
      } else if (nb.op == OP_GETFIELD) {
        if (nb.b == r || nb.a == r)
          ok = false;
      } else if (nb.op == OP_SETFIELD) {
        if (nb.a == r)
          ok = false;
      } else if (nb.op == OP_CALL) {
        for (u32 k = 0; k <= nb.b; k++)
          if (nb.a + k == r)
            ok = false;
      } else if (nb.op == OP_SETGLOBAL || nb.op == OP_SETUPVAL) {
        if (nb.a == r)
          ok = false;
      }
    }
    if (ok && usedAfter) {
      privArrS[r] = B.slot(entry);
      privLenS[r] = B.slot(entry);
      B.st(entry, privArrS[r], B.cW(entry, 0), TC_INT + 3);
      B.st(entry, privLenS[r], B.cW(entry, 0), TC_INT + 3);
    }
  }
  std::unordered_map<u32, NumCallSite> callAt;
  for (const NumCallSite& cs : calls)
    callAt[cs.pc] = cs;
  // Per-PC dataflow to classify private non-escaping integer tables (`privIsInt`: TF_INT_MODE i64*)
  // and per-PC statically-proven exact integer registers (`pureSt[pc][r]`: 0=float/any, 1=int, 2=small const [-64,64]).
  std::vector<u8> privIsInt(fn->nregs, 0), pureIntTbl(fn->nregs, 0);
  for (u32 r = 0; r < fn->nregs; r++)
    if (privArrS[r])
      privIsInt[r] = 1;
  auto pushSucc = [&](size_t pc, auto&& fnEdge) {
    const BC& bc = fn->code[pc];
    if (bc.op == OP_RET)
      return;
    if (bc.op == OP_JMP) {
      fnEdge((size_t)((ptrdiff_t)pc + 1 + bc.c));
      return;
    }
    if (bc.op == OP_JMPF || bc.op == OP_JMPT || bc.op == OP_FORPREP || bc.op == OP_FORLOOP || bc.op == OP_TFORLOOP)
      fnEdge((size_t)((ptrdiff_t)pc + 1 + bc.c));
    if (pc + 1 < nc)
      fnEdge(pc + 1);
  };
  // 1) Per-PC `flSt[pc][r]` (0=int, 1=may-float) to determine `privIsInt[t]`
  for (int outer = 0, tblChg = 1; tblChg && outer < 8; outer++) {
    tblChg = 0;
    std::vector<std::vector<u8>> flSt(nc, std::vector<u8>(fn->nregs, 0));
    std::vector<u8> flVis(nc, 0);
    flVis[0] = 1;
    for (u32 p = 0; p < fn->nparams; p++)
      flSt[0][p] = 1;
    for (int it = 0, chg = 1; chg && it < 32; it++) {
      chg = 0;
      for (size_t pc = 0; pc < nc; pc++) {
        if (!info.reached[pc] || !flVis[pc])
          continue;
        auto cur = flSt[pc];
        const BC& bc = fn->code[pc];
        if (bc.op == OP_LOADK) {
          u64 v = fn->consts[bc.b];
          u8 mf = 1;
          if (isNum(v)) {
            double d = asNum(v);
            i64 di = (i64)d;
            mf = ((double)di == d && di >= -(1LL << 30) && di <= (1LL << 30)) ? 0 : 1;
          }
          cur[bc.a] = mf;
        } else if (bc.op == OP_MOVE) {
          if (info.moveKind[pc] == RK_NUM)
            cur[bc.a] = cur[bc.b];
        } else if (bc.op == OP_ADD || bc.op == OP_SUB || bc.op == OP_MUL || bc.op == OP_MOD) {
          cur[bc.a] = (info.bKind[pc] == RK_ANY || info.cKind[pc] == RK_ANY) ? 1 : (u8)(cur[bc.b] | cur[(u32)bc.c]);
        } else if (bc.op == OP_NEG) {
          cur[bc.a] = (info.bKind[pc] == RK_ANY) ? 1 : cur[bc.b];
        } else if (bc.op == OP_DIV || bc.op == OP_POW || bc.op == OP_IDIV || (bc.op >= OP_BAND && bc.op <= OP_SHR) ||
                   bc.op == OP_BNOT || bc.op == OP_GETFIELD || bc.op == OP_GETGLOBAL ||
                   bc.op == OP_GETUPVAL || bc.op == OP_LEN) {
          cur[bc.a] = 1;
        } else if (bc.op == OP_INTRIN) {
          cur[bc.a] = (bc.c == IN_FLOOR) ? 0 : 1;
        } else if (bc.op == OP_CALL) {
          auto cit = callAt.find((u32)pc);
          cur[bc.a] = (cit != callAt.end() && cit->second.intrinId == IN_FLOOR) ? 0 : 1;
        } else if (bc.op == OP_FORPREP || bc.op == OP_FORLOOP) {
          cur[bc.a] = (u8)(cur[bc.a] | cur[bc.a + 2u]);
        } else if (bc.op == OP_GETTABLE || bc.op == OP_GETI) {
          if (info.getTblKind[pc] == RK_NUM)
            cur[bc.a] = privIsInt[bc.b] ? 0 : 1;
        } else if (bc.op == OP_SETTABLE || bc.op == OP_SETI) {
          if (privIsInt[bc.a] && cur[(u32)bc.c]) {
            privIsInt[bc.a] = 0;
            tblChg = 1;
          }
        }
        pushSucc(pc, [&](size_t s) {
          if (s >= nc)
            return;
          if (!flVis[s]) {
            flVis[s] = 1;
            flSt[s] = cur;
            chg = 1;
          } else {
            for (u32 r = 0; r < fn->nregs; r++)
              if ((flSt[s][r] | cur[r]) != flSt[s][r]) {
                flSt[s][r] |= cur[r];
                chg = 1;
              }
          }
        });
      }
    }
  }
  // 2) Per-PC `pureSt[pc][r]` (0=float/any, 1=exact i64 in [-2^48,2^48], 2=small const [-64,64])
  // and `pureIntTbl[t]` (`privIsInt` tables whose every store is statically pure int).
  for (u32 r = 0; r < fn->nregs; r++)
    if (privIsInt[r])
      pureIntTbl[r] = 1;
  std::vector<std::vector<u8>> pureSt(nc, std::vector<u8>(fn->nregs, 0)), pureOut(nc, std::vector<u8>(fn->nregs, 0));
  for (int outer = 0, tblChg = 1; tblChg && outer < 8; outer++) {
    tblChg = 0;
    for (size_t pc = 0; pc < nc; pc++) {
      std::fill(pureSt[pc].begin(), pureSt[pc].end(), 0);
      std::fill(pureOut[pc].begin(), pureOut[pc].end(), 0);
    }
    std::vector<u8> pVis(nc, 0);
    pVis[0] = 1;
    for (int it = 0, chg = 1; chg && it < 32; it++) {
      chg = 0;
      for (size_t pc = 0; pc < nc; pc++) {
        if (!info.reached[pc] || !pVis[pc])
          continue;
        auto cur = pureSt[pc];
        const BC& bc = fn->code[pc];
        if (bc.op == OP_LOADK) {
          u64 v = fn->consts[bc.b];
          u8 pk = 0;
          if (isNum(v)) {
            double d = asNum(v);
            i64 di = (i64)d;
            if ((double)di == d) {
              if (di >= -64 && di <= 64)
                pk = 2;
              else if (di >= -(1LL << 24) && di <= (1LL << 24))
                pk = 1;
            }
          }
          cur[bc.a] = pk;
        } else if (bc.op == OP_MOVE) {
          if (info.moveKind[pc] == RK_NUM)
            cur[bc.a] = cur[bc.b];
        } else if (bc.op == OP_ADD || bc.op == OP_SUB) {
          cur[bc.a] = (info.bKind[pc] != RK_ANY && info.cKind[pc] != RK_ANY &&
                       cur[bc.b] > 0 && cur[(u32)bc.c] > 0 && (cur[bc.b] == 2 || cur[(u32)bc.c] == 2))
                          ? 1
                          : 0;
        } else if (bc.op == OP_NEG) {
          cur[bc.a] = (info.bKind[pc] == RK_ANY) ? 0 : cur[bc.b];
        } else if (bc.op == OP_FORPREP || bc.op == OP_FORLOOP) {
          cur[bc.a] = (cur[bc.a] > 0 && cur[bc.a + 2u] == 2) ? 1 : 0;
        } else if (bc.op == OP_GETTABLE || bc.op == OP_GETI) {
          if (info.getTblKind[pc] == RK_NUM)
            cur[bc.a] = pureIntTbl[bc.b] ? 1 : 0;
        } else if (bc.op == OP_SETTABLE || bc.op == OP_SETI) {
          if (pureIntTbl[bc.a] && cur[(u32)bc.c] == 0) {
            pureIntTbl[bc.a] = 0;
            tblChg = 1;
          }
        } else if (bc.op != OP_CLOSE && bc.op != OP_JMP && bc.op != OP_JMPF && bc.op != OP_JMPT &&
                   bc.op != OP_SETFIELD && bc.op != OP_SETGLOBAL && bc.op != OP_SETUPVAL && bc.op != OP_RET) {
          cur[bc.a] = 0;
        }
        pureOut[pc] = cur;
        pushSucc(pc, [&](size_t s) {
          if (s >= nc)
            return;
          if (!pVis[s]) {
            pVis[s] = 1;
            pureSt[s] = cur;
            chg = 1;
          } else {
            for (u32 r = 0; r < fn->nregs; r++) {
              u8 nv = std::min(pureSt[s][r], cur[r]);
              if (nv != pureSt[s][r]) {
                pureSt[s][r] = nv;
                chg = 1;
              }
            }
          }
        });
      }
    }
  }
  std::vector<Inst*> intS(fn->nregs, nullptr);
  for (size_t pc = 0; pc < nc; pc++) {
    if (!info.reached[pc])
      continue;
    for (u32 r = 0; r < fn->nregs; r++) {
      if (!intS[r] && (pureSt[pc][r] > 0 || pureOut[pc][r] > 0)) {
        intS[r] = B.slot(entry);
        B.st(entry, intS[r], B.cW(entry, 0), TC_INT + 3);
      }
    }
  }

  auto syncPrivTbl = [&](Block* b, u32 tR) {
    if (!privArrS[tR])
      return;
    u32 wantFlag = privIsInt[tR] ? TF_INT_MODE : TF_NUM_MODE;
    Inst* tp = B.payload(b, B.ld(b, tblS[tR], IT_W, TC_INT + 3));
    Inst* fl = B.ldOff(b, tp, (i64)offsetof(TableHdr, flags), IT_W, TC_TBL_META, 4);
    Inst* isM = B.cmp(b, Op::Ne, B.bin(b, Op::And, IT_W, fl, B.cW(b, (i64)wantFlag)), B.cW(b, 0));
    Inst* ap = B.ldOff(b, tp, (i64)offsetof(TableHdr, numArr), IT_W, TC_TBL_HDR);
    Inst* al = B.ldOff(b, tp, (i64)offsetof(TableHdr, arrLen), IT_W, TC_TBL_HDR, 4);
    B.st(b, privArrS[tR], B.sel(b, isM, ap, B.cW(b, 0)), TC_INT + 3);
    B.st(b, privLenS[tR], B.sel(b, isM, al, B.cW(b, 0)), TC_INT + 3);
  };

  std::vector<u8> alwaysPureInt(fn->nregs, 0);
  for (u32 r = 0; r < fn->nregs; r++) {
    if (!intS[r] || r < fn->nparams)
      continue;
    bool ok = true;
    for (size_t pc = 0; pc < nc && ok; pc++) {
      if (!info.reached[pc])
        continue;
      const BC& bc = fn->code[pc];
      if (bc.op == OP_FORPREP && (r == bc.a || r == bc.a + 1u || r == bc.a + 2u))
        ok = false;
      bool writesR = (bc.op == OP_LOADK || bc.op == OP_MOVE || bc.op == OP_GETUPVAL || bc.op == OP_GETGLOBAL ||
                      bc.op == OP_GETTABLE || bc.op == OP_GETI || bc.op == OP_GETFIELD || bc.op == OP_LEN ||
                      isBinNumOp(bc.op) || isUnNumOp(bc.op) || bc.op == OP_INTRIN ||
                      bc.op == OP_CALL || bc.op == OP_FORPREP || bc.op == OP_FORLOOP) &&
                     bc.a == r;
      if (writesR && pureOut[pc][r] == 0)
        ok = false;
    }
    alwaysPureInt[r] = ok ? 1 : 0;
  }
  std::vector<std::vector<u32>> numLiveAt;
  if (gcFrameSlot)
    numLiveAt = computeLiveRegs(fn);

  irEmitBr(f, entry, bmap[0], B.L);

  auto ldN = [&](Block* b, u32 r) -> Inst* {
    if (alwaysPureInt[r]) {
      Inst* fv = f->emitEnd(b, Op::IToF, IT_F64, B.L, B.ld(b, intS[r], IT_W, TC_INT + 3));
      fv->sign = true;
      return fv;
    }
    return B.ld(b, numS[r], IT_F64, TC_FLOAT + 3);
  };
  auto stN = [&](Block* b, u32 r, Inst* v) {
    if (alwaysPureInt[r]) {
      Inst* iv = f->emitEnd(b, Op::FToI, IT_W, B.L, v);
      iv->sign = true;
      B.st(b, intS[r], iv, TC_INT + 3);
      return;
    }
    B.st(b, numS[r], v, TC_FLOAT + 3);
  };
  auto ldI = [&](Block* b, u32 r) { return B.ld(b, intS[r], IT_W, TC_INT + 3); };
  auto stI = [&](Block* b, u32 r, Inst* iv) {
    B.st(b, intS[r], iv, TC_INT + 3);
    if (!alwaysPureInt[r]) {
      Inst* fv = f->emitEnd(b, Op::IToF, IT_F64, B.L, iv);
      fv->sign = true;
      B.st(b, numS[r], fv, TC_FLOAT + 3);
    }
  };
  auto ldB = [&](Block* b, u32 r) { return B.ld(b, boolS[r], IT_W, TC_INT + 3); };
  auto stB = [&](Block* b, u32 r, Inst* v) { B.st(b, boolS[r], v, TC_INT + 3); };
  auto ldT = [&](Block* b, u32 r) { return B.ld(b, tblS[r], IT_W, TC_INT + 3); };
  auto stT = [&](Block* b, u32 r, Inst* v) { B.st(b, tblS[r], v, TC_INT + 3); };
  auto ldA = [&](Block* b, u32 r) { return B.ld(b, anyS[r], IT_W, TC_INT + 3); };
  auto stA = [&](Block* b, u32 r, Inst* v) { B.st(b, anyS[r], v, TC_INT + 3); };
  auto flushNumRoots = [&](Block* b, size_t pc) {
    if (!gcFrameSlot)
      return;
    u32 idx = 0;
    const auto& lr = numLiveAt[pc];
    for (u32 r : lr) {
      if (tblS[r])
        B.stOff(b, rootBufSlot, (i64)(idx++) * 8, ldT(b, r), TC_INT + 3);
      if (anyS[r])
        B.stOff(b, rootBufSlot, (i64)(idx++) * 8, ldA(b, r), TC_INT + 3);
    }
    B.stOff(b, gcFrameSlot, (i64)offsetof(VmGcFrame, count), B.cW(b, idx), TC_INT + 3);
  };
  auto emitNumRet = [&](Block* b, Inst* fv) {
    if (gcFrameSlot)
      B.st(b, B.cW(b, (i64)(uintptr_t)&vm.gcTop), savedGcPrev, TC_VM_STATE);
    B.ret(b, fv);
  };

  auto emitIntrinOp = [&](Block*& b, u32 dst, int iid, Inst* x, Inst* y) {
    if (iid == IN_SIN) {
      stN(b, dst, B.call(b, H.get(HID_SIN), IT_F64, {x}));
      return;
    }
    if (iid == IN_COS) {
      stN(b, dst, B.call(b, H.get(HID_COS), IT_F64, {x}));
      return;
    }
    if (iid >= IN_BIT_TOBIT) {
      static constexpr double kLim = 4611686018427387904.0;  // 2^62
      Inst* ok = B.cmp(b, Op::FLt, B.un(b, Op::FAbs, IT_F64, x), B.cF(b, kLim));
      if (intrinArity(iid) == 2)
        ok = B.bin(b, Op::And, IT_W, ok, B.cmp(b, Op::FLt, B.un(b, Op::FAbs, IT_F64, y), B.cF(b, kLim)));
      Block *fast = f->newBlock(nullptr), *slow = f->newBlock(nullptr), *mrg = f->newBlock(nullptr);
      B.condBr(b, ok, fast, slow, VM_PROB_LIKELY);
      stN(fast, dst, B.emitIntrinF64(fast, iid, x, y));
      B.br(fast, mrg);
      stN(slow, dst, B.call(slow, H.get(HID_BIT_INTRIN_NUM), IT_F64, {vmArg, B.cW(slow, iid), x, y ? y : B.cF(slow, 0.0)}));
      B.br(slow, mrg);
      b = mrg;
      return;
    }
    stN(b, dst, B.emitIntrinF64(b, iid, x, y));
  };

  // Per-PC known numeric constants (intra-BB + function-wide single-def constants like `local mod = 2147483647`)
  std::vector<u8> fnConstHas(fn->nregs, 0), fnDefCnt(fn->nregs, 0);
  std::vector<double> fnConstVal(fn->nregs, 0.0);
  for (u32 p = 0; p < fn->nparams; p++)
    fnDefCnt[p] = 2;
  for (size_t pc = 0; pc < nc; pc++) {
    if (!info.reached[pc])
      continue;
    const BC& bc = fn->code[pc];
    if (bc.op == OP_LOADK && isNum(fn->consts[bc.b])) {
      fnDefCnt[bc.a]++;
      fnConstVal[bc.a] = asNum(fn->consts[bc.b]);
      fnConstHas[bc.a] = (fnDefCnt[bc.a] == 1 && !inLoop[pc]) ? 1 : 0;
    } else if (bc.op == OP_MOVE && info.moveKind[pc] == RK_NUM) {
      fnDefCnt[bc.a]++;
      if (fnDefCnt[bc.a] == 1 && !inLoop[pc] && pc > 0 && !bmap[pc] &&
          fn->code[pc - 1].op == OP_LOADK && fn->code[pc - 1].a == bc.b && isNum(fn->consts[fn->code[pc - 1].b])) {
        fnConstHas[bc.a] = 1;
        fnConstVal[bc.a] = asNum(fn->consts[fn->code[pc - 1].b]);
      } else {
        fnConstHas[bc.a] = 0;
      }
    } else if (bc.op == OP_FORPREP || bc.op == OP_FORLOOP) {
      fnDefCnt[bc.a] = 2;
      fnConstHas[bc.a] = 0;
    } else if (bc.op != OP_CLOSE && bc.op != OP_JMP && bc.op != OP_JMPF && bc.op != OP_JMPT &&
               bc.op != OP_SETTABLE && bc.op != OP_SETI && bc.op != OP_SETFIELD &&
               bc.op != OP_SETGLOBAL && bc.op != OP_SETUPVAL && bc.op != OP_RET) {
      fnDefCnt[bc.a] = 2;
      fnConstHas[bc.a] = 0;
    }
  }
  std::vector<std::vector<u8>> hasConstF(nc, std::vector<u8>(fn->nregs, 0));
  std::vector<std::vector<double>> constFVal(nc, std::vector<double>(fn->nregs, 0.0));
  {
    std::vector<u8> curH = fnConstHas;
    std::vector<double> curV = fnConstVal;
    for (size_t pc = 0; pc < nc; pc++) {
      if (bmap[pc]) {
        curH = fnConstHas;
        curV = fnConstVal;
      }
      hasConstF[pc] = curH;
      constFVal[pc] = curV;
      if (!info.reached[pc])
        continue;
      const BC& bc = fn->code[pc];
      if (bc.op == OP_LOADK && isNum(fn->consts[bc.b])) {
        curH[bc.a] = 1;
        curV[bc.a] = asNum(fn->consts[bc.b]);
      } else if (bc.op == OP_MOVE && info.moveKind[pc] == RK_NUM) {
        curH[bc.a] = curH[bc.b];
        curV[bc.a] = curV[bc.b];
      } else if (bc.op == OP_FORPREP || bc.op == OP_FORLOOP) {
        curH[bc.a] = 0;
      } else if (bc.op != OP_CLOSE && bc.op != OP_JMP && bc.op != OP_JMPF && bc.op != OP_JMPT &&
                 bc.op != OP_SETTABLE && bc.op != OP_SETI && bc.op != OP_SETFIELD &&
                 bc.op != OP_SETGLOBAL && bc.op != OP_SETUPVAL && bc.op != OP_RET) {
        curH[bc.a] = 0;
      }
    }
  }
  std::vector<u8> coldHoistPc(nc, 0);

  auto emitMath = [&](Block*& b, size_t pc, const BC& bc, auto&& getN) {
    if (bc.op >= OP_ADD && bc.op <= OP_DIV) {
      Op op = bc.op == OP_ADD ? Op::FAdd : bc.op == OP_SUB ? Op::FSub
                                       : bc.op == OP_MUL   ? Op::FMul
                                                           : Op::FDiv;
      stN(b, bc.a, B.bin(b, op, IT_F64, getN(bc.b), getN((u32)bc.c)));
    } else if (bc.op == OP_MOD) {
      Inst *x = getN(bc.b), *y = getN((u32)bc.c);
      if (hasConstF[pc][(u32)bc.c]) {
        double d = constFVal[pc][(u32)bc.c];
        i64 M = (i64)d;
        if ((double)M == d && M >= 2 && M <= 2147483647LL && (M & (M - 1)) != 0) {
          auto [xi, exX] = B.exactInt(b, x);
          Inst* ok = B.bin(b, Op::And, IT_W, exX, B.cmp(b, Op::LtU, xi, B.cW(b, 1LL << 52)));
          Block *fast = f->newBlock(nullptr), *slow = f->newBlock(nullptr), *mrg = f->newBlock(nullptr);
          B.condBr(b, ok, fast, slow, VM_PROB_LIKELY);
          stN(fast, bc.a, B.iToF(fast, B.bin(fast, Op::RemU, IT_W, xi, B.cW(fast, M))));
          B.br(fast, mrg);
          Inst* q = B.emitIntrinF64(slow, IN_FLOOR, B.bin(slow, Op::FDiv, IT_F64, x, y));
          stN(slow, bc.a, B.bin(slow, Op::FSub, IT_F64, x, B.bin(slow, Op::FMul, IT_F64, q, y)));
          B.br(slow, mrg);
          b = mrg;
          return;
        }
      }
      Inst* q = B.emitIntrinF64(b, IN_FLOOR, B.bin(b, Op::FDiv, IT_F64, x, y));
      stN(b, bc.a, B.bin(b, Op::FSub, IT_F64, x, B.bin(b, Op::FMul, IT_F64, q, y)));
    } else if (bc.op == OP_IDIV) {
      stN(b, bc.a, B.emitIntrinF64(b, IN_FLOOR, B.bin(b, Op::FDiv, IT_F64, getN(bc.b), getN((u32)bc.c))));
    } else if (bc.op >= OP_BAND && bc.op <= OP_SHR) {
      Inst *x = getN(bc.b), *y = getN((u32)bc.c);
      auto [xi, exX] = B.exactInt(b, x);
      auto [yi, exY] = B.exactInt(b, y);
      Inst* ok = B.bin(b, Op::And, IT_W, exX, exY);
      if (bc.op == OP_SHL || bc.op == OP_SHR)
        ok = B.bin(b, Op::And, IT_W, ok, B.cmp(b, Op::LtU, yi, B.cW(b, 64)));
      Block *fast = f->newBlock(nullptr), *slow = f->newBlock(nullptr), *mrg = f->newBlock(nullptr);
      B.condBr(b, ok, fast, slow, VM_PROB_LIKELY);
      Op iop = bc.op == OP_BAND ? Op::And : bc.op == OP_BOR ? Op::Or
                                        : bc.op == OP_BXOR  ? Op::Xor
                                        : bc.op == OP_SHL   ? Op::Shl
                                                            : Op::ShrL;
      stN(fast, bc.a, B.iToF(fast, B.bin(fast, iop, IT_W, xi, yi)));
      B.br(fast, mrg);
      stN(slow, bc.a, B.call(slow, H.get(HID_BIT_BIN_NUM), IT_F64, {vmArg, B.cW(slow, bc.op), x, y}));
      B.br(slow, mrg);
      b = mrg;
    } else if (bc.op == OP_POW) {
      stN(b, bc.a, B.call(b, H.get(HID_POW), IT_F64, {getN(bc.b), getN((u32)bc.c)}));
    } else if (bc.op == OP_NEG) {
      stN(b, bc.a, B.un(b, Op::FNeg, IT_F64, getN(bc.b)));
    } else if (bc.op == OP_BNOT) {
      Inst* x = getN(bc.b);
      auto [xi, exX] = B.exactInt(b, x);
      Block *fast = f->newBlock(nullptr), *slow = f->newBlock(nullptr), *mrg = f->newBlock(nullptr);
      B.condBr(b, exX, fast, slow, VM_PROB_LIKELY);
      stN(fast, bc.a, B.iToF(fast, B.un(fast, Op::Not, IT_W, xi)));
      B.br(fast, mrg);
      stN(slow, bc.a, B.call(slow, H.get(HID_BIT_NOT_NUM), IT_F64, {vmArg, x}));
      B.br(slow, mrg);
      b = mrg;
    } else if (bc.op == OP_INTRIN) {
      emitIntrinOp(b, bc.a, bc.c, getN(bc.b), intrinArity(bc.c) == 2 ? getN(bc.b + 1) : nullptr);
    }
  };

  auto isVecIntrinOk = [&](int iid, u32 vCaps) -> bool {
    if (iid == IN_ABS)
      return true;
    if (iid == IN_SQRT)
      return (vCaps & VC_FSQRT) != 0;
    if (iid == IN_FLOOR)
      return (vm.target->vec.fround[1] & (1u << FR_FLOOR)) != 0;
    if (iid == IN_MIN || iid == IN_MAX)
      return (vCaps & VC_FMIN) != 0;
    return false;
  };

  // Pre-loop table-guard hoisting for read-only `for i = start, lim, 1` loops with invariant `t[i]`
  // Also allows calls to pure numeric leaf functions (e.g., `A(i, j)` in spectralnorm)!
  auto tryHoistFor = [&](Block*& cur, size_t pc) {
    const BC& prep = fn->code[pc];
    size_t after = (size_t)((ptrdiff_t)pc + 1 + prep.c);
    if (after < pc + 2 || after > fn->code.size())
      return;
    size_t lpc = after - 1;
    const BC& lp = fn->code[lpc];
    if (lp.op != OP_FORLOOP || lp.a != prep.a || (size_t)((ptrdiff_t)lpc + 1 + lp.c) != pc + 1)
      return;
    u32 iv = prep.a;
    // Match `for k = ..., ..., ... do t[k] = constBool end` (allowing optional OP_MOVE after OP_LOADK)
    auto matchBoolSetLoop = [&](size_t prepPc, u32& outTbl, u8& outEnc, u64& outRaw, size_t& outAfter) -> bool {
      const BC& pr = fn->code[prepPc];
      if (pr.op != OP_FORPREP)
        return false;
      size_t af = (size_t)((ptrdiff_t)prepPc + 1 + pr.c);
      if (af < prepPc + 4 || af > prepPc + 5 || af > fn->code.size())
        return false;
      const BC& lpB = fn->code[af - 1];
      if (lpB.op != OP_FORLOOP || lpB.a != pr.a || (size_t)((ptrdiff_t)(af - 1) + 1 + lpB.c) != prepPc + 1)
        return false;
      const BC& b1 = fn->code[prepPc + 1];
      if (b1.op != OP_LOADK || !isBool(fn->consts[b1.b]))
        return false;
      u32 valReg = b1.a;
      size_t stPc = prepPc + 2;
      if (af == prepPc + 5) {
        const BC& mv = fn->code[prepPc + 2];
        if (mv.op != OP_MOVE || mv.b != valReg)
          return false;
        valReg = mv.a;
        stPc = prepPc + 3;
      }
      const BC& b2 = fn->code[stPc];
      if (b2.op != OP_SETTABLE || info.setTblKind[stPc] != RK_BOOL || b2.b != pr.a || (u32)b2.c != valReg)
        return false;
      if (b2.a == pr.a || b2.a == pr.a + 1 || b2.a == pr.a + 2 || b2.a == b1.a || b2.a == valReg)
        return false;
      outTbl = b2.a;
      outRaw = fn->consts[b1.b];
      outEnc = (outRaw == VAL_TRUE) ? 2 : 1;
      outAfter = af;
      return true;
    };

    auto guardCounted1 = [&](Block*& b, Block* fail, bool needGe1, Inst*& outS, Inst*& outL) {
      if (pureSt[pc][iv] && pureSt[pc][iv + 1] && pureSt[pc][iv + 2]) {
        outS = ldI(b, iv);
        outL = ldI(b, iv + 1);
        Inst* ok = B.cmp(b, Op::Eq, ldI(b, iv + 2), B.cW(b, 1));
        if (needGe1)
          ok = B.bin(b, Op::And, IT_W, ok, B.cmp(b, Op::LeS, B.cW(b, 1), outS));
        ok = B.bin(b, Op::And, IT_W, ok, B.cmp(b, Op::LeS, outS, outL));
        B.guard(b, ok, fail);
      } else {
        B.guardCountedFor1(b, fail, ldN(b, iv), ldN(b, iv + 1), ldN(b, iv + 2), needGe1, outS, outL);
      }
    };

    // Also try hoisting write-only `for k = start, lim, step do t[k] = constBool end` into compact 1-byte boolArr!
    auto tryHoistBoolWrite = [&]() -> bool {
      u32 tR = 0;
      u8 bEnc = 0;
      u64 rawB = 0;
      size_t afB = 0;
      if (!matchBoolSetLoop(pc, tR, bEnc, rawB, afB))
        return false;
      Block *slowBB = f->newBlock(nullptr), *fPre = f->newBlock(nullptr), *fHead = f->newBlock(nullptr);
      Inst *sF = ldN(cur, iv), *lF = ldN(cur, iv + 1), *stF = ldN(cur, iv + 2), *c1 = B.cF(cur, 1.0);
      auto [sI, exS] = B.exactInt(cur, sF);
      auto [lI, exL] = B.exactInt(cur, lF);
      auto [stI, exSt] = B.exactInt(cur, stF);
      Inst* ok = B.cmp(cur, Op::FLe, c1, stF);
      ok = B.bin(cur, Op::And, IT_W, ok, B.cmp(cur, Op::FLe, c1, sF));
      ok = B.bin(cur, Op::And, IT_W, ok, B.cmp(cur, Op::FLe, sF, lF));
      ok = B.bin(cur, Op::And, IT_W, ok, exS);
      ok = B.bin(cur, Op::And, IT_W, ok, exL);
      ok = B.bin(cur, Op::And, IT_W, ok, exSt);
      B.guard(cur, ok, slowBB);
      Inst* tv = ldT(cur, tR);
      Inst* tp = B.guardTbl(cur, tv, slowBB);
      Inst* fl = B.ldOff(cur, tp, (i64)offsetof(TableHdr, flags), IT_W, TC_TBL_META, 4);
      Inst* ap = B.ldOff(cur, tp, (i64)offsetof(TableHdr, boolArr), IT_W, TC_TBL_HDR);
      Inst* al = B.ldOff(cur, tp, (i64)offsetof(TableHdr, arrLen), IT_W, TC_TBL_HDR, 4);
      Inst* modeOk = B.cmp(cur, Op::Eq, B.bin(cur, Op::And, IT_W, fl, B.cW(cur, (i64)(TF_HAS_META | TF_NUM_MODE | TF_PROTO | TF_BOOL_MODE))),
                           B.cW(cur, (i64)TF_BOOL_MODE));
      Inst* okA = B.bin(cur, Op::And, IT_W, modeOk, B.bin(cur, Op::And, IT_W, B.cmp(cur, Op::Ne, ap, B.cW(cur, 0)), B.cmp(cur, Op::LeS, lI, al)));
      Block *growChk = f->newBlock(nullptr), *gotPtr = f->newBlock(nullptr);
      Inst* apSlot = B.slot(cur);
      B.condBr(cur, okA, gotPtr, growChk, VM_PROB_LIKELY);
      B.st(gotPtr, apSlot, ap, TC_INT + 3);
      B.br(gotPtr, fPre);
      // If step == 1 and table is plain, pre-reserve 1-byte boolArr[1..lI] once (fast init loop in nsieve!)
      Block* doGrow = growChk;
      B.guard(doGrow, B.cmp(doGrow, Op::Eq, stI, B.cW(doGrow, 1)), slowBB);
      Inst* gp = B.call(doGrow, H.get(HID_ENSURE_BOOL_LEN), IT_W, {vmArg, tv, sI, lI});
      B.guard(doGrow, B.cmp(doGrow, Op::Ne, gp, B.cW(doGrow, 0)), slowBB);
      B.st(doGrow, apSlot, gp, TC_INT + 3);
      B.br(doGrow, fPre);
      Inst* idxS = B.slot(fPre);
      Inst* apFinal = B.ld(fPre, apSlot, IT_W, TC_INT + 3);
      B.st(fPre, idxS, B.bin(fPre, Op::Sub, IT_W, sI, B.cW(fPre, 1)), TC_INT + 3);
      B.br(fPre, fHead);
      Inst* idx = B.ld(fHead, idxS, IT_W, TC_INT + 3);
      B.st(fHead, B.elemPtr(fHead, apFinal, idx, 0), B.cW(fHead, bEnc), TC_TBL_BOOL, 1);
      Inst* nxtI = B.bin(fHead, Op::Add, IT_W, idx, stI);
      B.st(fHead, idxS, nxtI, TC_INT + 3);
      B.condBr(fHead, B.cmp(fHead, Op::LtS, nxtI, lI), fHead, bmap[after], VM_PROB_LOOP);
      for (size_t k = pc + 1; k < lpc; k++)
        coldHoistPc[k] = 1;
      cur = slowBB;
      return true;
    };
    if (tryHoistBoolWrite())
      return;

    // Try hoisting outer `for i = start, lim, 1` over a 1-byte boolArr with inner bool-write loops (sieve!)
    auto tryHoistBoolOuter = [&]() -> bool {
      i32 bTbl = -1;
      bool hasInnerBool = false;
      std::vector<u8> wr(fn->nregs, 0);
      for (size_t k = pc + 1; k < lpc; k++) {
        const BC& ib = fn->code[k];
        if (ib.op == OP_GETTABLE && info.getTblKind[k] == RK_BOOL && (u32)ib.c == iv) {
          if (bTbl < 0)
            bTbl = (i32)ib.b;
          else if (bTbl != (i32)ib.b)
            return false;
          wr[ib.a] = 1;
        } else if (ib.op == OP_FORPREP) {
          u32 itR = 0;
          u8 iEnc = 0;
          u64 iRaw = 0;
          size_t iafter = 0;
          if (!matchBoolSetLoop(k, itR, iEnc, iRaw, iafter) || iafter > lpc)
            return false;
          if (bTbl < 0)
            bTbl = (i32)itR;
          else if (bTbl != (i32)itR)
            return false;
          hasInnerBool = true;
          k = iafter - 1;
        } else if (ib.op == OP_JMP || ib.op == OP_JMPF || ib.op == OP_JMPT) {
          ptrdiff_t tgt = (ptrdiff_t)k + 1 + ib.c;
          if (tgt <= (ptrdiff_t)k || tgt > (ptrdiff_t)lpc)
            return false;
        } else if (ib.op == OP_LOADK || ib.op == OP_MOVE || ib.op == OP_ADD || ib.op == OP_SUB || ib.op == OP_MUL || ib.op == OP_NOT || ib.op == OP_CLOSE) {
          if (ib.op != OP_CLOSE)
            wr[ib.a] = 1;
        } else {
          return false;
        }
      }
      if (bTbl < 0 || !hasInnerBool || wr[(u32)bTbl] || wr[iv] || wr[iv + 1] || wr[iv + 2])
        return false;

      Block *slowBB = f->newBlock(nullptr), *fPre = f->newBlock(nullptr);
      Inst *sI = nullptr, *lI = nullptr;
      guardCounted1(cur, slowBB, true, sI, lI);
      B.guard(cur, B.cmp(cur, Op::LeS, lI, B.cW(cur, 1LL << 30)), slowBB);
      Inst* tv = ldT(cur, (u32)bTbl);
      Inst* tp = B.guardTbl(cur, tv, slowBB);
      Inst* fl = B.ldOff(cur, tp, (i64)offsetof(TableHdr, flags), IT_W, TC_TBL_META, 4);
      Inst* ap = B.ldOff(cur, tp, (i64)offsetof(TableHdr, boolArr), IT_W, TC_TBL_HDR);
      Inst* al = B.ldOff(cur, tp, (i64)offsetof(TableHdr, arrLen), IT_W, TC_TBL_HDR, 4);
      Inst* modeOk = B.cmp(cur, Op::Eq, B.bin(cur, Op::And, IT_W, fl, B.cW(cur, (i64)(TF_HAS_META | TF_NUM_MODE | TF_PROTO | TF_BOOL_MODE))),
                           B.cW(cur, (i64)TF_BOOL_MODE));
      Inst* okA = B.bin(cur, Op::And, IT_W, modeOk, B.bin(cur, Op::And, IT_W, B.cmp(cur, Op::Ne, ap, B.cW(cur, 0)), B.cmp(cur, Op::LeS, lI, al)));
      B.condBr(cur, okA, fPre, slowBB, VM_PROB_LIKELY);

      // Build local block map for [pc + 1 .. lpc]
      std::vector<Block*> lb(lpc - pc + 1, nullptr);
      lb[0] = f->newBlock(nullptr);
      lb[lpc - pc - 1] = f->newBlock(nullptr);
      for (size_t k = pc + 1; k < lpc; k++) {
        const BC& ib = fn->code[k];
        if (ib.op == OP_JMP || ib.op == OP_JMPF || ib.op == OP_JMPT) {
          size_t tgt = (size_t)((ptrdiff_t)k + 1 + ib.c);
          if (!lb[tgt - (pc + 1)])
            lb[tgt - (pc + 1)] = f->newBlock(nullptr);
          if (k + 1 <= lpc && !lb[k + 1 - (pc + 1)])
            lb[k + 1 - (pc + 1)] = f->newBlock(nullptr);
        } else if (ib.op == OP_FORPREP) {
          size_t iafter = (size_t)((ptrdiff_t)k + 1 + ib.c);
          k = iafter - 1;
          if (iafter <= lpc && !lb[iafter - (pc + 1)])
            lb[iafter - (pc + 1)] = f->newBlock(nullptr);
        }
      }
      Inst* baseM1 = B.bin(fPre, Op::Sub, IT_W, ap, B.cW(fPre, 1));
      Inst* iSlot = B.slot(fPre);
      B.st(fPre, iSlot, sI, TC_INT + 3);
      B.br(fPre, lb[0]);

      Block* fCur = lb[0];
      Inst* iI = B.ld(fCur, iSlot, IT_W, TC_INT + 3);
      std::vector<Inst*> intV(fn->nregs, nullptr);
      intV[iv] = iI;
      auto getNF = [&](u32 r) -> Inst* { return r == iv ? B.iToF(fCur, iI) : ldN(fCur, r); };
      for (size_t k = pc + 1; k < lpc; k++) {
        size_t rel = k - (pc + 1);
        if (rel > 0 && lb[rel]) {
          if (fCur != lb[rel] && !fCur->term())
            B.br(fCur, lb[rel]);
          fCur = lb[rel];
          std::fill(intV.begin(), intV.end(), nullptr);
          intV[iv] = iI;
        }
        if (fCur->term())
          continue;
        const BC& ib = fn->code[k];
        if (ib.op == OP_CLOSE)
          continue;
        if (ib.op == OP_GETTABLE && (u32)ib.c == iv && ib.b == (u32)bTbl) {
          Inst* bv = B.ld(fCur, B.elemPtr(fCur, baseM1, iI, 0), IT_W, TC_TBL_BOOL, 1);
          stB(fCur, ib.a, B.cmp(fCur, Op::Eq, bv, B.cW(fCur, 2)));
          intV[ib.a] = nullptr;
        } else if (ib.op == OP_JMP) {
          B.br(fCur, lb[(size_t)((ptrdiff_t)k + 1 + ib.c) - (pc + 1)]);
        } else if (ib.op == OP_JMPF || ib.op == OP_JMPT) {
          Block *t = lb[(size_t)((ptrdiff_t)k + 1 + ib.c) - (pc + 1)], *flB = lb[k + 1 - (pc + 1)];
          B.condBr(fCur, ldB(fCur, ib.a), ib.op == OP_JMPT ? t : flB, ib.op == OP_JMPT ? flB : t);
        } else if (ib.op == OP_FORPREP) {
          u32 kiv = ib.a, itR = 0;
          u8 bEnc = 0;
          u64 rawB = 0;
          size_t iafter = 0;
          matchBoolSetLoop(k, itR, bEnc, rawB, iafter);
          Block* kAfter = lb[iafter - (pc + 1)];
          auto toInt = [&](u32 r, Inst*& exactOut) -> Inst* {
            if (intV[r]) {
              exactOut = B.cW(fCur, 1);
              return intV[r];
            }
            auto [ivw, ex] = B.exactInt(fCur, getNF(r));
            exactOut = ex;
            return ivw;
          };
          Inst *exS = nullptr, *exL = nullptr, *exSt = nullptr;
          Inst* ks = toInt(kiv, exS);
          Inst* kl = toInt(kiv + 1, exL);
          Inst* kst = toInt(kiv + 2, exSt);
          Inst* okK = B.bin(fCur, Op::And, IT_W, exS, B.bin(fCur, Op::And, IT_W, exL, exSt));
          okK = B.bin(fCur, Op::And, IT_W, okK,
                      B.bin(fCur, Op::And, IT_W, B.cmp(fCur, Op::LeS, B.cW(fCur, 1), ks),
                            B.bin(fCur, Op::And, IT_W, B.cmp(fCur, Op::LeS, B.cW(fCur, 1), kst), B.cmp(fCur, Op::LeS, kl, al))));
          Block *kChkRun = f->newBlock(nullptr), *kPre = f->newBlock(nullptr), *kHead = f->newBlock(nullptr), *kSlow = f->newBlock(nullptr);
          B.condBr(fCur, okK, kChkRun, kSlow, VM_PROB_LIKELY);
          B.condBr(kChkRun, B.cmp(kChkRun, Op::LeS, ks, kl), kPre, kAfter);
          Inst* kSlot = B.slot(kPre);
          B.st(kPre, kSlot, ks, TC_INT + 3);
          B.br(kPre, kHead);
          Inst* kv = B.ld(kHead, kSlot, IT_W, TC_INT + 3);
          B.st(kHead, B.elemPtr(kHead, baseM1, kv, 0), B.cW(kHead, bEnc), TC_TBL_BOOL, 1);
          Inst* knxt = B.bin(kHead, Op::Add, IT_W, kv, kst);
          B.st(kHead, kSlot, knxt, TC_INT + 3);
          B.condBr(kHead, B.cmp(kHead, Op::LeS, knxt, kl), kHead, kAfter, VM_PROB_LOOP);
          // Cold fallback for non-integer / OOB inner loop
          Block *ksHead = f->newBlock(nullptr), *ksBody = f->newBlock(nullptr);
          auto getKNF = [&](u32 r) -> Inst* { return r == iv ? B.iToF(kSlow, iI) : ldN(kSlow, r); };
          Inst *ksF = getKNF(kiv), *klF = getKNF(kiv + 1), *kstF = getKNF(kiv + 2);
          stN(kSlow, kiv, ksF);
          B.condBr(kSlow, B.forCond(kSlow, ksF, klF, kstF), ksHead, kAfter);
          B.br(ksHead, ksBody);
          B.call(ksBody, H.get(HID_SET_TBL_VAL), IT_VOID, {vmArg, tv, ldN(ksBody, kiv), B.cW(ksBody, (i64)rawB)});
          Inst* ksfN = B.bin(ksBody, Op::FAdd, IT_F64, ldN(ksBody, kiv), kstF);
          stN(ksBody, kiv, ksfN);
          B.condBr(ksBody, B.forCond(ksBody, ksfN, klF, kstF), ksHead, kAfter, VM_PROB_LOOP);
          fCur = kAfter;
          k = iafter - 1;
        } else if (ib.op == OP_LOADK) {
          u64 v = fn->consts[ib.b];
          if (isNum(v)) {
            double d = asNum(v);
            i64 di = (i64)d;
            if (pureOut[k][ib.a])
              stI(fCur, ib.a, B.cW(fCur, di));
            else
              stN(fCur, ib.a, B.cF(fCur, d));
            intV[ib.a] = ((double)di == d && di >= -(1LL << 30) && di <= (1LL << 30)) ? B.cW(fCur, di) : nullptr;
          } else if (isBool(v)) {
            stB(fCur, ib.a, B.cW(fCur, (v & 1) ? 1 : 0));
            intV[ib.a] = nullptr;
          }
        } else if (ib.op == OP_MOVE) {
          if (info.moveKind[k] == RK_NUM) {
            if (pureOut[k][ib.a] && pureSt[k][ib.b])
              stI(fCur, ib.a, ldI(fCur, ib.b));
            else
              stN(fCur, ib.a, getNF(ib.b));
            intV[ib.a] = intV[ib.b];
          } else if (info.moveKind[k] == RK_BOOL) {
            stB(fCur, ib.a, ldB(fCur, ib.b));
            intV[ib.a] = nullptr;
          } else if (info.moveKind[k] == RK_TBL) {
            stT(fCur, ib.a, ldT(fCur, ib.b));
            intV[ib.a] = nullptr;
          }
        } else if (ib.op == OP_NOT) {
          stB(fCur, ib.a, B.cmp(fCur, Op::Eq, ldB(fCur, ib.b), B.cW(fCur, 0)));
          intV[ib.a] = nullptr;
        } else {
          // Track exact integer results for Add/Sub on integer-known operands (e.g. `i + i` in nsieve!)
          if ((ib.op == OP_ADD || ib.op == OP_SUB) && intV[ib.b] && intV[(u32)ib.c]) {
            Inst* ivRes = B.bin(fCur, ib.op == OP_ADD ? Op::Add : Op::Sub, IT_W, intV[ib.b], intV[(u32)ib.c]);
            intV[ib.a] = ivRes;
            if (pureOut[k][ib.a])
              stI(fCur, ib.a, ivRes);
            else
              stN(fCur, ib.a, B.iToF(fCur, ivRes));
          } else if ((ib.op == OP_ADD || ib.op == OP_SUB) && pureOut[k][ib.a] && pureSt[k][ib.b] && pureSt[k][(u32)ib.c]) {
            Inst* ivRes = B.bin(fCur, ib.op == OP_ADD ? Op::Add : Op::Sub, IT_W, ldI(fCur, ib.b), ldI(fCur, (u32)ib.c));
            stI(fCur, ib.a, ivRes);
            intV[ib.a] = ivRes;
          } else {
            emitMath(fCur, k, ib, getNF);
            if (pureOut[k][ib.a])
              B.st(fCur, intS[ib.a], B.fToI(fCur, ldN(fCur, ib.a)), TC_INT + 3);
            intV[ib.a] = nullptr;
          }
        }
      }
      Block* latch = lb[lpc - pc - 1];
      if (fCur != latch && !fCur->term())
        B.br(fCur, latch);
      Inst* nxtI = B.bin(latch, Op::Add, IT_W, iI, B.cW(latch, 1));
      B.st(latch, iSlot, nxtI, TC_INT + 3);
      B.condBr(latch, B.cmp(latch, Op::LeS, nxtI, lI), lb[0], bmap[after], VM_PROB_LOOP);
      for (Block* b : lb)
        if (b && !b->term())
          B.br(b, latch);
      for (size_t k = pc + 1; k < lpc; k++)
        coldHoistPc[k] = 1;
      cur = slowBB;
      return true;
    };
    if (tryHoistBoolOuter())
      return;

    // Try hoisting counted `for j = start, lim, 1` over a boxArr of monomorphic numeric-slot objects
    // (e.g. `bj = bodies[j]`) with optional scalar promotion of loop-invariant object fields (`bi.vx/vy/vz`)!
    auto tryHoistObjFor = [&]() -> bool {
      i32 arrReg = -1, elemReg = -1, invReg = -1;
      size_t elemDefPc = 0;
      u32 elemShape = 0, invShape = 0, elemEpoch = 0, invEpoch = 0;
      bool elemHasMeta = false, invHasMeta = false;
      bool hasElemField = false, elemWritten = false, invWritten = false;
      std::vector<u32> invSlotsList;
      std::vector<u8> invSlotWr(MAX_SHAPE_SLOTS, 0), invSlotSeen(MAX_SHAPE_SLOTS, 0), wr(fn->nregs, 0);
      for (size_t k = pc + 1; k < lpc; k++) {
        const BC& ib = fn->code[k];
        if (ib.op == OP_CLOSE || ib.op == OP_GETGLOBAL)
          continue;
        if (ib.op == OP_GETTABLE) {
          if (info.getTblKind[k] != RK_TBL || (u32)ib.c != iv || arrReg >= 0)
            return false;
          arrReg = (i32)ib.b;
          elemReg = (i32)ib.a;
          elemDefPc = k;
          wr[ib.a] = 1;
          continue;
        }
        if (ib.op == OP_GETFIELD || ib.op == OP_SETFIELD) {
          bool isGet = (ib.op == OP_GETFIELD);
          if (isGet && info.getFieldKind[k] != RK_NUM)
            return false;
          const PropIC& ic = fn->propICs[isGet ? (size_t)ib.c : (size_t)ib.b];
          if (ic.mega || ic.count != 1 || ic.entries[0].kind != PK_OWN)
            return false;
          const PropICEntry& e = ic.entries[0];
          if (vm.shapes[e.shapeId].hasNonNumSlot || e.slot >= MAX_SHAPE_SLOTS)
            return false;
          i32 objR = isGet ? (i32)ib.b : (i32)ib.a;
          if (objR == elemReg) {
            if (!hasElemField) {
              hasElemField = true;
              elemShape = e.shapeId;
              elemHasMeta = e.hasMeta != 0;
              elemEpoch = e.epoch;
            } else if (elemShape != e.shapeId || elemHasMeta != (e.hasMeta != 0)) {
              return false;
            }
            elemWritten |= !isGet;
          } else {
            if (invReg < 0) {
              invReg = objR;
              invShape = e.shapeId;
              invHasMeta = e.hasMeta != 0;
              invEpoch = e.epoch;
            } else if (objR != invReg || invShape != e.shapeId || invHasMeta != (e.hasMeta != 0)) {
              return false;
            }
            if (!invSlotSeen[e.slot]) {
              invSlotSeen[e.slot] = 1;
              invSlotsList.push_back(e.slot);
            }
            if (!isGet) {
              invSlotWr[e.slot] = 1;
              invWritten = true;
            }
          }
          if (isGet) {
            if (pureOut[k][ib.a])
              return false;
            wr[ib.a] = 1;
          }
          continue;
        }
        if (ib.op == OP_CALL) {
          auto it = callAt.find((u32)k);
          if (it == callAt.end() || it->second.intrinId < 0 || it->second.hasFusedMult || it->second.effNargs > 2 || pureOut[k][ib.a])
            return false;
          wr[ib.a] = 1;
          continue;
        }
        if (ib.op == OP_LOADK || ib.op == OP_MOVE || (ib.op >= OP_ADD && ib.op <= OP_MOD) || ib.op == OP_NEG || ib.op == OP_INTRIN ||
            (ib.op == OP_GETUPVAL && !fn->upvalDescs[ib.b].mutated && fn->singleClosure == cl)) {
          if (pureOut[k][ib.a] || (ib.op == OP_MOVE && info.moveKind[k] != RK_NUM))
            return false;
          if ((i32)ib.a == elemReg)
            return false;
          wr[ib.a] = 1;
          continue;
        }
        return false;
      }
      if (arrReg < 0 || !hasElemField || wr[iv] || wr[iv + 1] || wr[iv + 2] || wr[(u32)arrReg])
        return false;
      if (invReg >= 0 && (invReg == arrReg || invReg == elemReg || wr[(u32)invReg]))
        return false;

      Block *slowBB = f->newBlock(nullptr), *fPre = f->newBlock(nullptr), *fHead = f->newBlock(nullptr);
      Inst *sI = nullptr, *lI = nullptr;
      guardCounted1(cur, slowBB, true, sI, lI);

      // Guard array boxArr + arrLen + numSlotEpoch (+ protoEpoch) once before the loop
      Inst* atp = B.guardTbl(cur, ldT(cur, (u32)arrReg), slowBB);
      Inst* afl = B.ldOff(cur, atp, (i64)offsetof(TableHdr, flags), IT_W, TC_TBL_META, 4);
      Inst* boxP = B.ldOff(cur, atp, (i64)offsetof(TableHdr, boxArr), IT_W, TC_TBL_HDR);
      Inst* boxL = B.ldOff(cur, atp, (i64)offsetof(TableHdr, arrLen), IT_W, TC_TBL_HDR, 4);
      Inst* aOk = B.cmp(cur, Op::Eq, B.bin(cur, Op::And, IT_W, afl, B.cW(cur, (i64)(TF_HAS_META | TF_NUM_MODE | TF_BOOL_MODE | TF_INT_MODE))), B.cW(cur, 0));
      aOk = B.bin(cur, Op::And, IT_W, aOk, B.cmp(cur, Op::Ne, boxP, B.cW(cur, 0)));
      aOk = B.bin(cur, Op::And, IT_W, aOk, B.cmp(cur, Op::LeS, lI, boxL));
      Inst* nep = B.ld(cur, B.cW(cur, (i64)(uintptr_t)&vm.numSlotEpoch), IT_W, TC_VM_EPOCH);
      aOk = B.bin(cur, Op::And, IT_W, aOk, B.cmp(cur, Op::Eq, nep, B.cW(cur, (i64)vm.numSlotEpoch)));
      if (elemHasMeta) {
        Inst* ep = B.ld(cur, B.cW(cur, (i64)(uintptr_t)&vm.protoEpoch), IT_W, TC_VM_EPOCH, 4);
        aOk = B.bin(cur, Op::And, IT_W, aOk, B.cmp(cur, Op::Eq, ep, B.cW(cur, (i64)elemEpoch)));
      }
      if (invHasMeta) {
        Inst* ep = B.ld(cur, B.cW(cur, (i64)(uintptr_t)&vm.protoEpoch), IT_W, TC_VM_EPOCH, 4);
        aOk = B.bin(cur, Op::And, IT_W, aOk, B.cmp(cur, Op::Eq, ep, B.cW(cur, (i64)invEpoch)));
      }
      B.guard(cur, aOk, slowBB);

      Inst *invPtr = nullptr, *invSlots = nullptr;
      std::vector<Inst*> promoS(MAX_SHAPE_SLOTS, nullptr);
      if (invReg >= 0) {
        invPtr = B.guardTbl(cur, ldT(cur, (u32)invReg), slowBB);
        Inst* isid = B.ldOff(cur, invPtr, (i64)offsetof(TableHdr, shapeId), IT_W, TC_TBL_META, 4);
        B.condBr(cur, B.cmp(cur, Op::Eq, isid, B.cW(cur, (i64)invShape)), fPre, slowBB, VM_PROB_LIKELY);
        invSlots = B.ldOff(fPre, invPtr, (i64)offsetof(TableHdr, slots), IT_W, TC_TBL_META);
        for (u32 sl : invSlotsList) {
          promoS[sl] = B.slot(fPre);
          B.st(fPre, promoS[sl], B.ldOff(fPre, invSlots, (i64)sl * 8, IT_F64, TC_TBL_SLOT), TC_FLOAT + 3);
        }
      } else {
        B.br(cur, fPre);
      }

      Inst* idxS = B.slot(fPre);
      B.st(fPre, idxS, B.bin(fPre, Op::Sub, IT_W, sI, B.cW(fPre, 1)), TC_INT + 3);
      B.br(fPre, fHead);

      // Loop header: load elem = boxP[idx], guard isTbl + shapeId (+ elemPtr != invPtr)
      Block *fBody = f->newBlock(nullptr), *midSlow = f->newBlock(nullptr), *fExit = f->newBlock(nullptr);
      Inst* idx = B.ld(fHead, idxS, IT_W, TC_INT + 3);
      Inst* ev = B.ld(fHead, B.elemPtr(fHead, boxP, idx), IT_W, TC_TBL_BOX);
      Block* chkElem = fHead;
      Inst* ep = B.guardTbl(chkElem, ev, midSlow);
      Inst* esid = B.ldOff(chkElem, ep, (i64)offsetof(TableHdr, shapeId), IT_W, TC_TBL_META, 4);
      Inst* eOk = B.cmp(chkElem, Op::Eq, esid, B.cW(chkElem, (i64)elemShape));
      if (invReg >= 0 && (invWritten || elemWritten))
        eOk = B.bin(chkElem, Op::And, IT_W, eOk, B.cmp(chkElem, Op::Ne, ep, invPtr));
      B.condBr(chkElem, eOk, fBody, midSlow, VM_PROB_LIKELY);

      // Mid-loop fallback: flush promoted inv fields, advance iv to idx + 1, resume in slowBB
      if (invReg >= 0 && invWritten)
        for (u32 sl : invSlotsList)
          if (invSlotWr[sl])
            B.stOff(midSlow, invSlots, (i64)sl * 8, B.ld(midSlow, promoS[sl], IT_F64, TC_FLOAT + 3), TC_TBL_SLOT);
      Inst* remI = B.bin(midSlow, Op::Add, IT_W, idx, B.cW(midSlow, 1));
      if (intS[iv])
        stI(midSlow, iv, remI);
      else
        stN(midSlow, iv, B.iToF(midSlow, remI));
      B.br(midSlow, slowBB);

      // Emit branchless loop body
      Inst* eSlots = B.ldOff(fBody, ep, (i64)offsetof(TableHdr, slots), IT_W, TC_TBL_META);
      auto getBN = [&](u32 r) -> Inst* {
        return r == iv ? B.iToF(fBody, B.bin(fBody, Op::Add, IT_W, idx, B.cW(fBody, 1))) : ldN(fBody, r);
      };
      for (size_t k = pc + 1; k < lpc; k++) {
        if (k == elemDefPc) {
          stT(fBody, (u32)elemReg, ev);
          continue;
        }
        const BC& ib = fn->code[k];
        if (ib.op == OP_CLOSE || ib.op == OP_GETGLOBAL)
          continue;
        if (ib.op == OP_GETUPVAL) {
          u64 v = *cl->upvals[ib.b]->loc;
          if (isNum(v))
            stN(fBody, ib.a, B.cF(fBody, asNum(v)));
        } else if (ib.op == OP_LOADK) {
          if (isNum(fn->consts[ib.b]))
            stN(fBody, ib.a, B.cF(fBody, asNum(fn->consts[ib.b])));
        } else if (ib.op == OP_MOVE) {
          stN(fBody, ib.a, getBN(ib.b));
        } else if (ib.op == OP_GETFIELD) {
          const PropICEntry& e = fn->propICs[(size_t)ib.c].entries[0];
          if ((i32)ib.b == invReg)
            stN(fBody, ib.a, B.ld(fBody, promoS[e.slot], IT_F64, TC_FLOAT + 3));
          else
            stN(fBody, ib.a, B.ldOff(fBody, eSlots, (i64)e.slot * 8, IT_F64, TC_TBL_SLOT));
        } else if (ib.op == OP_SETFIELD) {
          const PropICEntry& e = fn->propICs[ib.b].entries[0];
          if ((i32)ib.a == invReg)
            B.st(fBody, promoS[e.slot], getBN((u32)ib.c), TC_FLOAT + 3);
          else
            B.stOff(fBody, eSlots, (i64)e.slot * 8, getBN((u32)ib.c), TC_TBL_SLOT);
        } else if (ib.op == OP_CALL) {
          const NumCallSite& cs = callAt.at((u32)k);
          emitIntrinOp(fBody, ib.a, cs.intrinId, getBN(ib.a + 1u),
                       intrinArity(cs.intrinId) == 2 ? getBN(ib.a + 2u) : nullptr);
        } else {
          emitMath(fBody, k, ib, getBN);
        }
      }
      Inst* nxtI = B.bin(fBody, Op::Add, IT_W, idx, B.cW(fBody, 1));
      B.st(fBody, idxS, nxtI, TC_INT + 3);
      B.condBr(fBody, B.cmp(fBody, Op::LtS, nxtI, lI), fHead, fExit, VM_PROB_LOOP);

      // Normal exit: write back modified promoted fields once
      if (invReg >= 0 && invWritten)
        for (u32 sl : invSlotsList)
          if (invSlotWr[sl])
            B.stOff(fExit, invSlots, (i64)sl * 8, B.ld(fExit, promoS[sl], IT_F64, TC_FLOAT + 3), TC_TBL_SLOT);
      B.br(fExit, bmap[after]);

      for (size_t k = pc + 1; k < lpc; k++)
        coldHoistPc[k] = 1;
      cur = slowBB;
      return true;
    };
    if (tryHoistObjFor())
      return;

    // Try hoisting counted `for i = start, lim, 1` calling a pure stateful numeric closure (e.g., LCG PRNG!)
    // Hoists closure proto + upval loc + tag guard before the loop and promotes upvalue state into a register!
    auto tryHoistSpecCallFor = [&]() -> bool {
      i32 clReg = -1;
      LuaProto* sp = nullptr;
      std::vector<u8> wr(fn->nregs, 0);
      for (size_t k = pc + 1; k < lpc; k++) {
        const BC& ib = fn->code[k];
        if (ib.op == OP_CLOSE || ib.op == OP_GETGLOBAL)
          continue;
        if (ib.op == OP_CALL) {
          auto it = callAt.find((u32)k);
          if (it == callAt.end() || it->second.hasFusedMult || it->second.effNargs > 2)
            return false;
          if (it->second.intrinId >= 0) {
            wr[ib.a] = 1;
            continue;
          }
          if (!it->second.anyCall || !it->second.specProto || ib.b != 0 || it->second.retKind != RK_NUM)
            return false;
          i32 src = (i32)ib.a;
          if (k > pc + 1 && fn->code[k - 1].op == OP_MOVE && fn->code[k - 1].a == ib.a && info.moveKind[k - 1] == RK_ANY)
            src = (i32)fn->code[k - 1].b;
          if (clReg < 0) {
            clReg = src;
            sp = it->second.specProto;
          } else if (src != clReg || sp != it->second.specProto) {
            return false;
          }
          wr[ib.a] = 1;
          continue;
        }
        if (ib.op == OP_JMP || ib.op == OP_JMPF || ib.op == OP_JMPT) {
          ptrdiff_t tgt = (ptrdiff_t)k + 1 + ib.c;
          if (tgt <= (ptrdiff_t)k || tgt > (ptrdiff_t)lpc)
            return false;
          continue;
        }
        if (ib.op == OP_LOADK || ib.op == OP_MOVE || (ib.op >= OP_ADD && ib.op <= OP_MOD) || ib.op == OP_NEG ||
            ib.op == OP_NOT || (ib.op >= OP_EQ && ib.op <= OP_LE) || ib.op == OP_INTRIN) {
          wr[ib.a] = 1;
          continue;
        }
        return false;
      }
      if (clReg < 0 || !sp || sp->nparams != 0 || sp->upvalDescs.size() != 1 || wr[(u32)clReg] || wr[iv] || wr[iv + 1] || wr[iv + 2])
        return false;
      // Verify sp is a straight-line pure numeric upvalue state machine
      size_t spRetPc = sp->code.size();
      bool spHasSetupval = false;
      for (size_t sk = 0; sk < sp->code.size(); sk++) {
        const BC& sb = sp->code[sk];
        if (sb.op == OP_RET && sb.b == 1) {
          spRetPc = sk;
          break;
        }
        if (sb.op == OP_CLOSE)
          continue;
        if (sb.op == OP_GETUPVAL || sb.op == OP_SETUPVAL) {
          if (sb.b != 0)
            return false;
          if (sb.op == OP_SETUPVAL)
            spHasSetupval = true;
          continue;
        }
        if (sb.op == OP_LOADK) {
          if (!isNum(sp->consts[sb.b]))
            return false;
          continue;
        }
        if (sb.op == OP_MOVE || (sb.op >= OP_ADD && sb.op <= OP_MOD) || sb.op == OP_NEG || sb.op == OP_INTRIN)
          continue;
        return false;
      }
      if (spRetPc >= sp->code.size() || !spHasSetupval)
        return false;
      // Check if upvalue 0 stays an exact non-negative integer in [0, M-1] via exact < 2^52 integer ops + `% M`!
      i64 modBound = 0;
      {
        std::vector<u8> isInt(sp->nregs, 0), isK(sp->nregs, 0);
        std::vector<i64> kVal(sp->nregs, 0), hiVal(sp->nregs, 0);
        bool okInt = true;
        for (size_t sk = 0; sk < spRetPc && okInt; sk++) {
          const BC& sb = sp->code[sk];
          if (sb.op == OP_GETUPVAL) {
            isInt[sb.a] = 1;
            isK[sb.a] = 0;
            hiVal[sb.a] = 2147483647LL;
          } else if (sb.op == OP_LOADK) {
            double d = asNum(sp->consts[sb.b]);
            i64 di = (i64)d;
            if ((double)di == d && di >= 0 && di <= 2147483647LL) {
              isInt[sb.a] = 1;
              isK[sb.a] = 1;
              kVal[sb.a] = hiVal[sb.a] = di;
            } else {
              isInt[sb.a] = 0;
              isK[sb.a] = 0;
            }
          } else if (sb.op == OP_MOVE) {
            isInt[sb.a] = isInt[sb.b];
            isK[sb.a] = isK[sb.b];
            kVal[sb.a] = kVal[sb.b];
            hiVal[sb.a] = hiVal[sb.b];
          } else if (sb.op == OP_MUL) {
            if (isInt[sb.b] && isInt[(u32)sb.c] && hiVal[sb.b] > 0 && hiVal[(u32)sb.c] <= (1LL << 52) / hiVal[sb.b]) {
              isInt[sb.a] = 1;
              isK[sb.a] = 0;
              hiVal[sb.a] = hiVal[sb.b] * hiVal[(u32)sb.c];
            } else {
              isInt[sb.a] = 0;
              isK[sb.a] = 0;
            }
          } else if (sb.op == OP_ADD) {
            if (isInt[sb.b] && isInt[(u32)sb.c] && hiVal[sb.b] + hiVal[(u32)sb.c] <= (1LL << 52)) {
              isInt[sb.a] = 1;
              isK[sb.a] = 0;
              hiVal[sb.a] = hiVal[sb.b] + hiVal[(u32)sb.c];
            } else {
              isInt[sb.a] = 0;
              isK[sb.a] = 0;
            }
          } else if (sb.op == OP_MOD) {
            if (isInt[sb.b] && isK[(u32)sb.c] && kVal[(u32)sb.c] >= 2 && kVal[(u32)sb.c] <= 2147483647LL) {
              isInt[sb.a] = 2;  // reduced mod M!
              isK[sb.a] = 1;
              kVal[sb.a] = hiVal[sb.a] = kVal[(u32)sb.c];
            } else {
              isInt[sb.a] = 0;
              isK[sb.a] = 0;
            }
          } else if (sb.op == OP_SETUPVAL) {
            if (isInt[sb.a] == 2 && kVal[sb.a] >= 2 && (modBound == 0 || modBound == kVal[sb.a]))
              modBound = kVal[sb.a];
            else
              okInt = false;
          } else if (sb.op != OP_CLOSE) {
            isInt[sb.a] = 0;
            isK[sb.a] = 0;
          }
        }
        if (!okInt || modBound < 2)
          modBound = 0;
      }

      // Emit preheader guards: step == 1, start <= lim, clReg is sp, *uvLoc < TAG_NIL (+ int guard if modBound)
      Block *slowBB = f->newBlock(nullptr), *fPre = f->newBlock(nullptr), *fExit = f->newBlock(nullptr);
      Inst *sI = nullptr, *lI = nullptr;
      guardCounted1(cur, slowBB, false, sI, lI);
      Inst* cv = ldA(cur, (u32)clReg);
      B.guard(cur, B.isTag(cur, cv, TAG_FUNC), slowBB);
      Inst* clp = B.payload(cur, cv);
      Inst* pr = B.ldOff(cur, clp, (i64)offsetof(LuaClosure, proto), IT_W, TC_CL_META);
      B.guard(cur, B.cmp(cur, Op::Eq, pr, B.cW(cur, (i64)(uintptr_t)sp)), slowBB);
      Inst* uvLoc = B.upvalLoc(cur, clp, 0);
      Inst* uvRaw = B.ld(cur, uvLoc, IT_W, TC_UV_VAL);
      Inst* uvInitI = nullptr;
      if (modBound > 0) {
        B.guard(cur, B.isNumVal(cur, uvRaw), slowBB);
        auto [ui, exU] = B.exactInt(cur, B.bitcastF(cur, uvRaw));
        uvInitI = ui;
        B.condBr(cur, B.bin(cur, Op::And, IT_W, exU, B.cmp(cur, Op::LtU, uvInitI, B.cW(cur, modBound))), fPre, slowBB, VM_PROB_LIKELY);
      } else {
        B.condBr(cur, B.isNumVal(cur, uvRaw), fPre, slowBB, VM_PROB_LIKELY);
      }

      Inst* uvSlot = B.slot(fPre);
      if (modBound > 0)
        B.st(fPre, uvSlot, uvInitI, TC_INT + 3);
      else
        B.st(fPre, uvSlot, B.bitcastF(fPre, uvRaw), TC_FLOAT + 3);
      Inst* iSlot = B.slot(fPre);
      B.st(fPre, iSlot, sI, TC_INT + 3);

      size_t bodyLen = lpc - (pc + 1);
      std::vector<Block*> lb(bodyLen + 1, nullptr);
      lb[0] = f->newBlock(nullptr);
      lb[bodyLen] = f->newBlock(nullptr);
      for (size_t k = pc + 1; k < lpc; k++) {
        const BC& ib = fn->code[k];
        if (ib.op == OP_JMP || ib.op == OP_JMPF || ib.op == OP_JMPT) {
          size_t t = (size_t)((ptrdiff_t)k + 1 + ib.c);
          if (!lb[t - (pc + 1)])
            lb[t - (pc + 1)] = f->newBlock(nullptr);
          if ((ib.op == OP_JMPF || ib.op == OP_JMPT) && !lb[k + 1 - (pc + 1)])
            lb[k + 1 - (pc + 1)] = f->newBlock(nullptr);
        }
      }
      B.br(fPre, lb[0]);

      auto inlineStateCall = [&](Block* b) -> Inst* {
        std::vector<Inst*> sF(sp->nregs, nullptr), sI2(sp->nregs, nullptr);
        std::vector<i64> sK(sp->nregs, -1);
        auto getSF = [&](u32 r) -> Inst* { return sF[r] ? sF[r] : B.iToF(b, sI2[r]); };
        for (size_t sk = 0; sk < spRetPc; sk++) {
          const BC& sb = sp->code[sk];
          if (sb.op == OP_CLOSE)
            continue;
          if (sb.op == OP_GETUPVAL) {
            if (modBound > 0) {
              sI2[sb.a] = B.ld(b, uvSlot, IT_W, TC_INT + 3);
              sF[sb.a] = nullptr;
            } else {
              sF[sb.a] = B.ld(b, uvSlot, IT_F64, TC_FLOAT + 3);
              sI2[sb.a] = nullptr;
            }
            sK[sb.a] = -1;
          } else if (sb.op == OP_SETUPVAL) {
            if (modBound > 0)
              B.st(b, uvSlot, sI2[sb.a], TC_INT + 3);
            else
              B.st(b, uvSlot, getSF(sb.a), TC_FLOAT + 3);
          } else if (sb.op == OP_LOADK) {
            double d = asNum(sp->consts[sb.b]);
            i64 di = (i64)d;
            sF[sb.a] = B.cF(b, d);
            if (modBound > 0 && (double)di == d && di >= 0 && di <= 2147483647LL) {
              sI2[sb.a] = B.cW(b, di);
              sK[sb.a] = di;
            } else {
              sI2[sb.a] = nullptr;
              sK[sb.a] = -1;
            }
          } else if (sb.op == OP_MOVE) {
            sF[sb.a] = sF[sb.b];
            sI2[sb.a] = sI2[sb.b];
            sK[sb.a] = sK[sb.b];
          } else if (modBound > 0 && sb.op == OP_MUL && sI2[sb.b] && sI2[(u32)sb.c]) {
            sI2[sb.a] = B.bin(b, Op::Mul, IT_W, sI2[sb.b], sI2[(u32)sb.c]);
            sF[sb.a] = nullptr;
            sK[sb.a] = -1;
          } else if (modBound > 0 && sb.op == OP_ADD && sI2[sb.b] && sI2[(u32)sb.c]) {
            sI2[sb.a] = B.bin(b, Op::Add, IT_W, sI2[sb.b], sI2[(u32)sb.c]);
            sF[sb.a] = nullptr;
            sK[sb.a] = -1;
          } else if (modBound > 0 && sb.op == OP_MOD && sI2[sb.b] && sK[(u32)sb.c] >= 2) {
            sI2[sb.a] = B.bin(b, Op::RemU, IT_W, sI2[sb.b], B.cW(b, sK[(u32)sb.c]));
            sF[sb.a] = nullptr;
            sK[sb.a] = -1;
          } else if (sb.op == OP_ADD || sb.op == OP_SUB || sb.op == OP_MUL || sb.op == OP_DIV) {
            Op op = sb.op == OP_ADD ? Op::FAdd : sb.op == OP_SUB ? Op::FSub
                                             : sb.op == OP_MUL   ? Op::FMul
                                                                 : Op::FDiv;
            sF[sb.a] = B.bin(b, op, IT_F64, getSF(sb.b), getSF((u32)sb.c));
            sI2[sb.a] = nullptr;
            sK[sb.a] = -1;
          } else if (sb.op == OP_MOD) {
            Inst *x = getSF(sb.b), *y = getSF((u32)sb.c);
            Inst* q = B.emitIntrinF64(b, IN_FLOOR, B.bin(b, Op::FDiv, IT_F64, x, y));
            sF[sb.a] = B.bin(b, Op::FSub, IT_F64, x, B.bin(b, Op::FMul, IT_F64, q, y));
            sI2[sb.a] = nullptr;
            sK[sb.a] = -1;
          } else if (sb.op == OP_NEG) {
            sF[sb.a] = B.un(b, Op::FNeg, IT_F64, getSF(sb.b));
            sI2[sb.a] = nullptr;
            sK[sb.a] = -1;
          }
        }
        return getSF(sp->code[spRetPc].a);
      };

      Block* fCur = lb[0];
      Inst* iI = B.ld(lb[0], iSlot, IT_W, TC_INT + 3);
      std::vector<u8> deferredIntSync(fn->nregs, 0);
      for (size_t k = pc + 1; k < lpc; k++) {
        size_t idxB = k - (pc + 1);
        if (idxB > 0 && lb[idxB]) {
          if (!fCur->term())
            B.br(fCur, lb[idxB]);
          fCur = lb[idxB];
        }
        if (fCur->term())
          continue;
        const BC& ib = fn->code[k];
        auto getFN = [&](u32 r) -> Inst* { return r == iv ? B.iToF(fCur, iI) : ldN(fCur, r); };
        if (ib.op == OP_CLOSE || ib.op == OP_GETGLOBAL)
          continue;
        // Branchless conditional integer increment: `if cmp then r = r + delta end` -> `r += take * delta`!
        if (ib.op >= OP_EQ && ib.op <= OP_LE && k + 4 < lpc && !lb[k + 1 - (pc + 1)] &&
            (fn->code[k + 1].op == OP_JMPF || fn->code[k + 1].op == OP_JMPT) && fn->code[k + 1].a == ib.a) {
          const BC& jbc = fn->code[k + 1];
          size_t jTgt = (size_t)((ptrdiff_t)(k + 1) + 1 + jbc.c);
          if (jTgt >= k + 4 && jTgt <= k + 7 && jTgt <= lpc) {
            bool noInnerLbl = true;
            for (size_t mk = k + 3; mk < jTgt; mk++)
              if (lb[mk - (pc + 1)])
                noInnerLbl = false;
            const BC &b1 = fn->code[k + 2], &b2 = fn->code[k + 3];
            // Follow 0 or more chained OP_MOVE after OP_ADD/OP_SUB
            u32 dstReg = b2.a;
            bool moveChainOk = noInnerLbl && (k + 4 <= jTgt);
            for (size_t mk = k + 4; mk < jTgt && moveChainOk; mk++)
              if (fn->code[mk].op != OP_MOVE || fn->code[mk].b != dstReg)
                moveChainOk = false;
              else
                dstReg = fn->code[mk].a;
            if (moveChainOk && b1.op == OP_LOADK && isNum(fn->consts[b1.b]) &&
                (b2.op == OP_ADD || b2.op == OP_SUB) &&
                ((b2.b == dstReg && (u32)b2.c == b1.a) || (b2.op == OP_ADD && (u32)b2.c == dstReg && b2.b == b1.a)) &&
                intS[dstReg] && pureSt[k + 3][dstReg] > 0 && pureOut[jTgt - 1][dstReg] > 0) {
              double d = asNum(fn->consts[b1.b]);
              i64 di = (i64)d;
              if ((double)di == d && di >= -64 && di <= 64) {
                Inst* cmp = nullptr;
                if (pureSt[k][ib.b] && pureSt[k][(u32)ib.c]) {
                  Op op = ib.op == OP_EQ ? Op::Eq : ib.op == OP_NE ? Op::Ne
                                                : ib.op == OP_LT   ? Op::LtS
                                                                   : Op::LeS;
                  cmp = B.cmp(fCur, op, ldI(fCur, ib.b), ldI(fCur, (u32)ib.c));
                } else {
                  Op op = ib.op == OP_EQ ? Op::FEq : ib.op == OP_NE ? Op::FNe
                                                 : ib.op == OP_LT   ? Op::FLt
                                                                    : Op::FLe;
                  cmp = B.cmp(fCur, op, getFN(ib.b), getFN((u32)ib.c));
                }
                Inst* take = (jbc.op == OP_JMPF) ? cmp : B.cmp(fCur, Op::Eq, cmp, B.cW(fCur, 0));
                i64 delta = (b2.op == OP_SUB) ? -di : di;
                Inst* inc = (delta == 1) ? take : B.bin(fCur, Op::Mul, IT_W, take, B.cW(fCur, delta));
                B.st(fCur, intS[dstReg], B.bin(fCur, Op::Add, IT_W, ldI(fCur, dstReg), inc), TC_INT + 3);
                deferredIntSync[dstReg] = 1;
                k = jTgt - 1;
                continue;
              }
            }
          }
        }
        if (ib.op == OP_CALL) {
          const NumCallSite& cs = callAt.at((u32)k);
          if (cs.intrinId >= 0)
            emitIntrinOp(fCur, ib.a, cs.intrinId, getFN(ib.a + 1u),
                         intrinArity(cs.intrinId) == 2 ? getFN(ib.a + 2u) : nullptr);
          else
            stN(fCur, ib.a, inlineStateCall(fCur));
        } else if (ib.op == OP_LOADK) {
          u64 v = fn->consts[ib.b];
          if (isNum(v))
            if (pureOut[k][ib.a])
              stI(fCur, ib.a, B.cW(fCur, (i64)asNum(v)));
            else
              stN(fCur, ib.a, B.cF(fCur, asNum(v)));
          else if (isBool(v))
            stB(fCur, ib.a, B.cW(fCur, (v & 1) ? 1 : 0));
        } else if (ib.op == OP_MOVE) {
          u8 mk = info.moveKind[k];
          if (mk == RK_NUM)
            if (pureOut[k][ib.a] && pureSt[k][ib.b])
              stI(fCur, ib.a, ldI(fCur, ib.b));
            else
              stN(fCur, ib.a, getFN(ib.b));
          else if (mk == RK_BOOL)
            stB(fCur, ib.a, ldB(fCur, ib.b));
          else if (mk == RK_ANY)
            stA(fCur, ib.a, ldA(fCur, ib.b));
        } else if (ib.op == OP_NOT) {
          stB(fCur, ib.a, B.cmp(fCur, Op::Eq, ldB(fCur, ib.b), B.cW(fCur, 0)));
        } else if (ib.op >= OP_EQ && ib.op <= OP_LE) {
          Inst* cmp = nullptr;
          if (pureSt[k][ib.b] && pureSt[k][(u32)ib.c]) {
            Op op = ib.op == OP_EQ ? Op::Eq : ib.op == OP_NE ? Op::Ne
                                          : ib.op == OP_LT   ? Op::LtS
                                                             : Op::LeS;
            cmp = B.cmp(fCur, op, ldI(fCur, ib.b), ldI(fCur, (u32)ib.c));
          } else {
            Op op = ib.op == OP_EQ ? Op::FEq : ib.op == OP_NE ? Op::FNe
                                           : ib.op == OP_LT   ? Op::FLt
                                                              : Op::FLe;
            cmp = B.cmp(fCur, op, getFN(ib.b), getFN((u32)ib.c));
          }
          stB(fCur, ib.a, cmp);
        } else if (ib.op == OP_JMP) {
          B.br(fCur, lb[(size_t)((ptrdiff_t)k + 1 + ib.c) - (pc + 1)]);
        } else if (ib.op == OP_JMPF || ib.op == OP_JMPT) {
          Block *jt = lb[(size_t)((ptrdiff_t)k + 1 + ib.c) - (pc + 1)], *jf = lb[k + 1 - (pc + 1)];
          B.condBr(fCur, ldB(fCur, ib.a), ib.op == OP_JMPT ? jt : jf, ib.op == OP_JMPT ? jf : jt);
        } else if ((ib.op == OP_ADD || ib.op == OP_SUB) && pureOut[k][ib.a] && pureSt[k][ib.b] && pureSt[k][(u32)ib.c]) {
          stI(fCur, ib.a, B.bin(fCur, ib.op == OP_ADD ? Op::Add : Op::Sub, IT_W, ldI(fCur, ib.b), ldI(fCur, (u32)ib.c)));
        } else {
          emitMath(fCur, k, ib, getFN);
        }
      }
      Block* latch = lb[bodyLen];
      if (!fCur->term())
        B.br(fCur, latch);
      Inst* nxtI = B.bin(latch, Op::Add, IT_W, iI, B.cW(latch, 1));
      B.st(latch, iSlot, nxtI, TC_INT + 3);
      B.condBr(latch, B.cmp(latch, Op::LeS, nxtI, lI), lb[0], fExit, VM_PROB_LOOP);
      for (Block* b : lb)
        if (b && !b->term())
          B.br(b, latch);

      for (u32 r = 0; r < fn->nregs; r++)
        if (deferredIntSync[r] && !alwaysPureInt[r])
          B.st(fExit, numS[r], B.iToF(fExit, ldI(fExit, r)), TC_FLOAT + 3);
      if (modBound > 0)
        B.st(fExit, uvLoc, B.iToF(fExit, B.ld(fExit, uvSlot, IT_W, TC_INT + 3)), TC_UV_VAL);
      else
        B.st(fExit, uvLoc, B.ld(fExit, uvSlot, IT_F64, TC_FLOAT + 3), TC_UV_VAL);
      B.br(fExit, bmap[after]);
      for (size_t k = pc + 1; k < lpc; k++)
        coldHoistPc[k] = 1;
      cur = slowBB;
      return true;
    };
    if (tryHoistSpecCallFor())
      return;
    struct TblHoist {
      u32 reg;
      i32 minOff = 0, maxOff = 0;
      bool hasWrite = false;
    };
    std::vector<TblHoist> tbls;
    std::vector<u32> indTbls;
    std::vector<u8> wr(fn->nregs, 0), hasC(fn->nregs, 0), hasOff(fn->nregs, 0);
    std::vector<i32> cVal(fn->nregs, 0), offVal(fn->nregs, 0);
    std::unordered_map<size_t, i32> accOff;
    hasOff[iv] = 1;
    offVal[iv] = 0;
    auto addHoistTbl = [&](u32 t, i32 off, bool isW) {
      for (TblHoist& th : tbls) {
        if (th.reg == t) {
          if (off < th.minOff)
            th.minOff = off;
          if (off > th.maxOff)
            th.maxOff = off;
          th.hasWrite |= isW;
          return;
        }
      }
      tbls.push_back({t, off, off, isW});
    };
    for (size_t k = pc + 1; k < lpc; k++) {
      const BC& ib = fn->code[k];
      if ((ib.op >= OP_JMP && ib.op <= OP_TFORLOOP) || ib.op == OP_RET || ib.op == OP_SETI ||
          ib.op == OP_SETFIELD || ib.op == OP_GETFIELD || ib.op == OP_SETGLOBAL || ib.op == OP_SETUPVAL ||
          ib.op == OP_NEWTABLE || ib.op == OP_NEWARR || info.bKind[k] == RK_ANY || info.cKind[k] == RK_ANY)
        return;
      if (ib.op == OP_SETTABLE) {
        if (info.setTblKind[k] != RK_NUM || !hasOff[ib.b])
          return;
        if (privIsInt[ib.a] && !pureSt[k][(u32)ib.c] && (u32)ib.c != iv)
          return;
        i32 off = offVal[ib.b];
        if (off < -64 || off > 64)
          return;
        accOff[k] = off;
        addHoistTbl(ib.a, off, true);
        continue;
      }
      if (ib.op == OP_CALL) {
        auto it = callAt.find((u32)k);
        if (it == callAt.end() || it->second.anyCall || it->second.hasFusedMult || it->second.effNargs > 2)
          return;
        if (it->second.calleeCl && !allInfo.at(it->second.calleeCl->proto).isPureLeaf)
          return;
      }
      if (ib.op == OP_GETTABLE && info.getTblKind[k] != RK_NUM)
        return;
      if (ib.op == OP_GETI)
        return;
      if (ib.op == OP_GETTABLE) {
        u32 kr = (u32)ib.c;
        if (hasOff[kr] && offVal[kr] >= -64 && offVal[kr] <= 64) {
          accOff[k] = offVal[kr];
          addHoistTbl(ib.b, offVal[kr], false);
        } else {
          bool seen = false;
          for (u32 t : indTbls)
            seen |= (t == ib.b);
          if (!seen)
            indTbls.push_back(ib.b);
        }
      }
      if (ib.op != OP_CLOSE) {
        wr[ib.a] = 1;
        if (ib.op == OP_LOADK && isNum(fn->consts[ib.b])) {
          double d = asNum(fn->consts[ib.b]);
          i32 di = (i32)d;
          hasC[ib.a] = ((double)di == d && di >= -64 && di <= 64) ? 1 : 0;
          cVal[ib.a] = di;
          hasOff[ib.a] = 0;
        } else if (ib.op == OP_MOVE) {
          hasC[ib.a] = hasC[ib.b];
          cVal[ib.a] = cVal[ib.b];
          hasOff[ib.a] = hasOff[ib.b];
          offVal[ib.a] = offVal[ib.b];
        } else if (ib.op == OP_ADD && hasOff[ib.b] && hasC[(u32)ib.c]) {
          hasOff[ib.a] = 1;
          offVal[ib.a] = offVal[ib.b] + cVal[(u32)ib.c];
          hasC[ib.a] = 0;
        } else if (ib.op == OP_ADD && hasC[ib.b] && hasOff[(u32)ib.c]) {
          hasOff[ib.a] = 1;
          offVal[ib.a] = cVal[ib.b] + offVal[(u32)ib.c];
          hasC[ib.a] = 0;
        } else if (ib.op == OP_SUB && hasOff[ib.b] && hasC[(u32)ib.c]) {
          hasOff[ib.a] = 1;
          offVal[ib.a] = offVal[ib.b] - cVal[(u32)ib.c];
          hasC[ib.a] = 0;
        } else {
          hasC[ib.a] = 0;
          hasOff[ib.a] = 0;
        }
      }
    }
    if (tbls.empty() || wr[iv] || wr[iv + 1] || wr[iv + 2])
      return;
    for (const TblHoist& th : tbls)
      if (wr[th.reg])
        return;
    for (u32 t : indTbls)
      if (wr[t] || privIsInt[t])
        return;

    Block *slowBB = f->newBlock(nullptr), *fPre = f->newBlock(nullptr), *fHead = f->newBlock(nullptr);
    Inst *sI = nullptr, *lI = nullptr;
    guardCounted1(cur, slowBB, true, sI, lI);

    std::unordered_map<u32, Inst*> ptrs, indPtrs, indLens;
    for (const TblHoist& th : tbls) {
      u32 t = th.reg;
      Inst *ap = nullptr, *al = nullptr, *okA = nullptr;
      if (privArrS[t]) {
        ap = B.ld(cur, privArrS[t], IT_W, TC_INT + 3);
        al = B.ld(cur, privLenS[t], IT_W, TC_INT + 3);
        Inst* limHi = B.off(cur, lI, th.maxOff);
        okA = B.cmp(cur, Op::LeS, limHi, al);
      } else {
        Inst* tp = B.guardTbl(cur, ldT(cur, t), slowBB);
        Inst* fl = B.ldOff(cur, tp, (i64)offsetof(TableHdr, flags), IT_W, TC_TBL_META, 4);
        ap = B.ldOff(cur, tp, (i64)offsetof(TableHdr, numArr), IT_W, TC_TBL_HDR);
        al = B.ldOff(cur, tp, (i64)offsetof(TableHdr, arrLen), IT_W, TC_TBL_HDR, 4);
        Inst* limHi = B.off(cur, lI, th.maxOff);
        u32 flMask = th.hasWrite ? (TF_NUM_MODE | TF_HAS_META | TF_PROTO) : TF_NUM_MODE;
        okA = B.bin(cur, Op::And, IT_W,
                    B.cmp(cur, Op::Eq, B.bin(cur, Op::And, IT_W, fl, B.cW(cur, (i64)flMask)), B.cW(cur, (i64)TF_NUM_MODE)),
                    B.bin(cur, Op::And, IT_W, B.cmp(cur, Op::Ne, ap, B.cW(cur, 0)), B.cmp(cur, Op::LeS, limHi, al)));
      }
      if (th.minOff < 0)
        okA = B.bin(cur, Op::And, IT_W, okA, B.cmp(cur, Op::LeS, B.cW(cur, 1 - th.minOff), sI));
      B.guard(cur, okA, slowBB);
      ptrs[t] = ap;
    }
    for (u32 t : indTbls) {
      Inst *ap = nullptr, *al = nullptr, *okInd = nullptr;
      if (privArrS[t]) {
        ap = B.ld(cur, privArrS[t], IT_W, TC_INT + 3);
        al = B.ld(cur, privLenS[t], IT_W, TC_INT + 3);
        okInd = B.cmp(cur, Op::Ne, ap, B.cW(cur, 0));
      } else {
        Inst* tp = B.guardTbl(cur, ldT(cur, t), slowBB);
        Inst* fl = B.ldOff(cur, tp, (i64)offsetof(TableHdr, flags), IT_W, TC_TBL_META, 4);
        ap = B.ldOff(cur, tp, (i64)offsetof(TableHdr, numArr), IT_W, TC_TBL_HDR);
        al = B.ldOff(cur, tp, (i64)offsetof(TableHdr, arrLen), IT_W, TC_TBL_HDR, 4);
        okInd = B.bin(cur, Op::And, IT_W,
                      B.cmp(cur, Op::Ne, B.bin(cur, Op::And, IT_W, fl, B.cW(cur, (i64)TF_NUM_MODE)), B.cW(cur, 0)),
                      B.cmp(cur, Op::Ne, ap, B.cW(cur, 0)));
      }
      B.guard(cur, okInd, slowBB);
      indPtrs[t] = ap;
      indLens[t] = al;
    }
    B.br(cur, fPre);

    Inst* idxS = B.slot(fPre);
    Inst* idx0 = B.bin(fPre, Op::Sub, IT_W, sI, B.cW(fPre, 1));

    // Direct fixed-width IT_VF64 vectorization for counted FP reduction loops that use
    // the loop IV as a float or inline pure-leaf FP helpers (e.g. A(i, j) * x[j]).
    bool didVec = false;
    u32 vLanes = vm.target ? vmSimdF64Lanes(*vm.target, VC_FADD | VC_FMUL) : 0;
    u32 vCaps = vLanes ? vm.target->vec.caps[IT_VF64 - IT_V8] : 0;
    if (vLanes && indTbls.empty()) {
      bool okVec = true, usesIvF = false, hasLeaf = false;
      for (const TblHoist& th : tbls)
        if (th.hasWrite || privIsInt[th.reg])
          okVec = false;
      auto isPureVecLeaf = [&](LuaProto* ce) -> bool {
        const NumInfo& ci = allInfo.at(ce);
        if (!ci.isPureLeaf || ce->code.empty() || !ce->upvalDescs.empty())
          return false;
        for (u8 pk : ci.paramKind)
          if (pk != RK_NUM)
            return false;
        bool sawRet = false;
        for (size_t ck = 0; ck < ce->code.size(); ck++) {
          const BC& cb = ce->code[ck];
          if (sawRet)
            return false;
          if (cb.op == OP_LOADK) {
            if (!isNum(ce->consts[cb.b]))
              return false;
          } else if (cb.op == OP_MOVE || cb.op == OP_ADD || cb.op == OP_SUB || cb.op == OP_MUL || cb.op == OP_NEG || cb.op == OP_CLOSE) {
          } else if (cb.op == OP_DIV) {
            if (!(vCaps & VC_FDIV))
              return false;
          } else if (cb.op == OP_INTRIN) {
            if (!isVecIntrinOk(cb.c, vCaps))
              return false;
          } else if (cb.op == OP_RET && cb.b == 1) {
            sawRet = true;
            break;
          } else {
            return false;
          }
        }
        return sawRet;
      };
      std::vector<u8> locWr(fn->nregs, 0), rUsedBeforeWr(fn->nregs, 0), redDone(fn->nregs, 0);
      std::vector<u32> redRegs;
      std::vector<i32> redSlotOf(fn->nregs, -1);
      auto markRead = [&](u32 r) {
        if (r == iv) {
          usesIvF = true;
          return;
        }
        if (redDone[r])
          okVec = false;
        if (!locWr[r])
          rUsedBeforeWr[r] = 1;
      };
      for (size_t k = pc + 1; k < lpc && okVec; k++) {
        const BC& ib = fn->code[k];
        if (ib.op == OP_CLOSE || ib.op == OP_GETGLOBAL)
          continue;
        if (ib.op == OP_GETUPVAL) {
          if (info.allUpvalsRuntime || fn->upvalDescs[ib.b].mutated || !cl || fn->singleClosure != cl) {
            okVec = false;
            break;
          }
          locWr[ib.a] = 1;
          continue;
        }
        if (ib.op == OP_LOADK) {
          if (!isNum(fn->consts[ib.b]))
            okVec = false;
          locWr[ib.a] = 1;
        } else if (ib.op == OP_MOVE) {
          if (info.moveKind[k] == RK_NUM) {
            markRead(ib.b);
            locWr[ib.a] = 1;
          } else if (info.moveKind[k] != RK_FN) {
            okVec = false;
          }
        } else if (ib.op == OP_GETTABLE) {
          if (!accOff.count(k) || !ptrs.count(ib.b))
            okVec = false;
          locWr[ib.a] = 1;
        } else if (ib.op == OP_ADD || ib.op == OP_SUB || ib.op == OP_MUL || ib.op == OP_DIV) {
          if (ib.op == OP_DIV && !(vCaps & VC_FDIV)) {
            okVec = false;
            break;
          }
          // Match `r = r +/- oth` either in-place or via a chain of trailing OP_MOVE instructions
          u32 dstR = ib.a;
          size_t kEnd = k;
          while (kEnd + 1 < lpc && fn->code[kEnd + 1].op == OP_MOVE && info.moveKind[kEnd + 1] == RK_NUM && fn->code[kEnd + 1].b == dstR) {
            dstR = fn->code[kEnd + 1].a;
            kEnd++;
          }
          bool isRed = (ib.op == OP_ADD || ib.op == OP_SUB) && dstR == ib.b && !locWr[dstR] && !rUsedBeforeWr[dstR] && (u32)ib.c != dstR;
          if (!isRed && ib.op == OP_ADD && dstR == (u32)ib.c && !locWr[dstR] && !rUsedBeforeWr[dstR] && ib.b != dstR)
            isRed = true;
          if (isRed) {
            u32 oth = (ib.b == dstR) ? (u32)ib.c : ib.b;
            markRead(oth);
            redSlotOf[dstR] = (i32)redRegs.size();
            redRegs.push_back(dstR);
            redDone[dstR] = 1;
            locWr[ib.a] = 1;
            for (size_t mk = k + 1; mk <= kEnd; mk++)
              locWr[fn->code[mk].a] = 1;
            k = kEnd;
          } else {
            markRead(ib.b);
            markRead((u32)ib.c);
            if (rUsedBeforeWr[ib.a] || redDone[ib.a])
              okVec = false;
            locWr[ib.a] = 1;
          }
        } else if (ib.op == OP_NEG) {
          markRead(ib.b);
          if (rUsedBeforeWr[ib.a] || redDone[ib.a])
            okVec = false;
          locWr[ib.a] = 1;
        } else if (ib.op == OP_INTRIN) {
          if (!isVecIntrinOk(ib.c, vCaps))
            okVec = false;
          markRead(ib.b);
          if (ib.c == IN_MIN || ib.c == IN_MAX)
            markRead(ib.b + 1u);
          if (rUsedBeforeWr[ib.a] || redDone[ib.a])
            okVec = false;
          locWr[ib.a] = 1;
        } else if (ib.op == OP_CALL) {
          const NumCallSite& cs = callAt.at((u32)k);
          if (cs.intrinId >= 0) {
            if (!isVecIntrinOk(cs.intrinId, vCaps))
              okVec = false;
            markRead(ib.a + 1u);
            if (cs.intrinId == IN_MIN || cs.intrinId == IN_MAX)
              markRead(ib.a + 2u);
          } else if (cs.calleeCl && isPureVecLeaf(cs.calleeCl->proto)) {
            hasLeaf = true;
            for (u32 j = 0; j < cs.calleeCl->proto->nparams; j++)
              markRead(ib.a + 1u + j);
          } else {
            okVec = false;
          }
          if (rUsedBeforeWr[ib.a] || redDone[ib.a])
            okVec = false;
          locWr[ib.a] = 1;
        } else {
          okVec = false;
        }
      }
      // Verify no non-reduction register written in the loop is live-in at loop exit (`after`)
      if (okVec && !redRegs.empty() && (usesIvF || hasLeaf)) {
        auto liveAt = computeLiveRegs(fn, true);
        if (after < liveAt.size())
          for (u32 r : liveAt[after])
            if (r < fn->nregs && locWr[r] && redSlotOf[r] < 0)
              okVec = false;
      }
      if (okVec && !redRegs.empty() && (usesIvF || hasLeaf)) {
        Block *vPre = f->newBlock(nullptr), *vHead = f->newBlock(nullptr), *vExit = f->newBlock(nullptr),
              *sInit = f->newBlock(nullptr), *sTail = f->newBlock(nullptr);
        Inst* cnt = B.bin(fPre, Op::Sub, IT_W, lI, idx0);
        B.condBr(fPre, B.cmp(fPre, Op::LeS, B.cW(fPre, (i64)vLanes), cnt), vPre, sInit, VM_PROB_LIKELY);

        B.st(sInit, idxS, idx0, TC_INT + 3);
        B.br(sInit, fHead);

        Inst* vecLim = B.bin(vPre, Op::Sub, IT_W, lI, B.cW(vPre, (i64)vLanes));
        Inst* vRamp = vmEmitVecRampF64(f, vPre, vLanes, TC_FLOAT + 3);
        Inst* vFStart = B.bin(vPre, Op::FAdd, IT_VF64, vmEmitVSplatF64(f, vPre, B.iToF(vPre, sI)), vRamp);
        Inst* vFStep = vmEmitVSplatF64(f, vPre, (double)vLanes);
        Inst* vZero = vmEmitVSplatF64(f, vPre, 0.0);
        std::vector<Inst*> invSplat(fn->nregs, nullptr);
        for (u32 r = 0; r < fn->nregs; r++)
          if (rUsedBeforeWr[r] && redSlotOf[r] < 0)
            invSplat[r] = vmEmitVSplatF64(f, vPre, ldN(vPre, r));
        B.br(vPre, vHead);

        Inst* vIdx = f->emitEnd(vHead, Op::Phi, IT_W);
        Inst* vFIdx = f->emitEnd(vHead, Op::Phi, IT_VF64);
        std::vector<Inst*> vRedPhi(redRegs.size()), vRedNext(redRegs.size());
        for (size_t m = 0; m < redRegs.size(); m++)
          vRedPhi[m] = f->emitEnd(vHead, Op::Phi, IT_VF64);

        std::vector<Inst*> vReg(fn->nregs, nullptr);
        auto getV = [&](u32 r) -> Inst* { return r == iv ? vFIdx : (vReg[r] ? vReg[r] : invSplat[r]); };
        for (size_t k = pc + 1; k < lpc; k++) {
          const BC& ib = fn->code[k];
          if (ib.op == OP_CLOSE || ib.op == OP_GETGLOBAL)
            continue;
          if (ib.op == OP_GETUPVAL) {
            u64 v = *cl->upvals[ib.b]->loc;
            if (isNum(v))
              vReg[ib.a] = vmEmitVSplatF64(f, vHead, asNum(v));
          } else if (ib.op == OP_LOADK) {
            vReg[ib.a] = vmEmitVSplatF64(f, vHead, asNum(fn->consts[ib.b]));
          } else if (ib.op == OP_MOVE) {
            if (info.moveKind[k] == RK_NUM)
              vReg[ib.a] = getV(ib.b);
          } else if (ib.op == OP_GETTABLE) {
            Inst* el = B.elemPtr(vHead, ptrs[ib.b], B.off(vHead, vIdx, accOff[k]));
            vReg[ib.a] = vmEmitVLoad(f, vHead, el, vLanes, TC_TBL_NUM);
          } else if (ib.op == OP_ADD || ib.op == OP_SUB || ib.op == OP_MUL || ib.op == OP_DIV) {
            u32 dstR = ib.a;
            size_t kEnd = k;
            while (kEnd + 1 < lpc && fn->code[kEnd + 1].op == OP_MOVE && info.moveKind[kEnd + 1] == RK_NUM && fn->code[kEnd + 1].b == dstR) {
              dstR = fn->code[kEnd + 1].a;
              kEnd++;
            }
            if (redSlotOf[dstR] >= 0 && (ib.b == dstR || (ib.op == OP_ADD && (u32)ib.c == dstR))) {
              u32 m = (u32)redSlotOf[dstR];
              u32 oth = (ib.b == dstR) ? (u32)ib.c : ib.b;
              vRedNext[m] = B.bin(vHead, ib.op == OP_ADD ? Op::FAdd : Op::FSub, IT_VF64, vRedPhi[m], getV(oth));
              k = kEnd;
            } else {
              Op op = ib.op == OP_ADD ? Op::FAdd : ib.op == OP_SUB ? Op::FSub
                                               : ib.op == OP_MUL   ? Op::FMul
                                                                   : Op::FDiv;
              vReg[ib.a] = B.bin(vHead, op, IT_VF64, getV(ib.b), getV((u32)ib.c));
            }
          } else if (ib.op == OP_NEG) {
            vReg[ib.a] = B.un(vHead, Op::FNeg, IT_VF64, getV(ib.b));
          } else if (ib.op == OP_INTRIN) {
            vReg[ib.a] = B.emitIntrinF64(vHead, ib.c, getV(ib.b), (ib.c == IN_MIN || ib.c == IN_MAX) ? getV(ib.b + 1u) : nullptr, IT_VF64);
          } else if (ib.op == OP_CALL) {
            const NumCallSite& cs = callAt.at((u32)k);
            if (cs.intrinId >= 0) {
              vReg[ib.a] = B.emitIntrinF64(vHead, cs.intrinId, getV(ib.a + 1u), (cs.intrinId == IN_MIN || cs.intrinId == IN_MAX) ? getV(ib.a + 2u) : nullptr, IT_VF64);
            } else {
              LuaProto* ce = cs.calleeCl->proto;
              std::vector<Inst*> cReg(ce->nregs, nullptr);
              for (u32 j = 0; j < ce->nparams; j++)
                cReg[j] = getV(ib.a + 1u + j);
              for (const BC& cb : ce->code) {
                if (cb.op == OP_CLOSE)
                  continue;
                if (cb.op == OP_LOADK)
                  cReg[cb.a] = vmEmitVSplatF64(f, vHead, asNum(ce->consts[cb.b]));
                else if (cb.op == OP_MOVE)
                  cReg[cb.a] = cReg[cb.b];
                else if (cb.op == OP_ADD || cb.op == OP_SUB || cb.op == OP_MUL || cb.op == OP_DIV) {
                  Op op = cb.op == OP_ADD ? Op::FAdd : cb.op == OP_SUB ? Op::FSub
                                                   : cb.op == OP_MUL   ? Op::FMul
                                                                       : Op::FDiv;
                  cReg[cb.a] = B.bin(vHead, op, IT_VF64, cReg[cb.b], cReg[(u32)cb.c]);
                } else if (cb.op == OP_NEG)
                  cReg[cb.a] = B.un(vHead, Op::FNeg, IT_VF64, cReg[cb.b]);
                else if (cb.op == OP_INTRIN)
                  cReg[cb.a] = B.emitIntrinF64(vHead, cb.c, cReg[cb.b], (cb.c == IN_MIN || cb.c == IN_MAX) ? cReg[cb.b + 1u] : nullptr, IT_VF64);
                else if (cb.op == OP_RET) {
                  vReg[ib.a] = cReg[cb.a];
                  break;
                }
              }
            }
          }
        }
        Inst* vIdxNext = B.bin(vHead, Op::Add, IT_W, vIdx, B.cW(vHead, (i64)vLanes));
        Inst* vFIdxNext = B.bin(vHead, Op::FAdd, IT_VF64, vFIdx, vFStep);
        B.condBr(vHead, B.cmp(vHead, Op::LeS, vIdxNext, vecLim), vHead, vExit, VM_PROB_LOOP);
        addArg(vIdx, idx0);
        addArg(vIdx, vIdxNext);
        addArg(vFIdx, vFStart);
        addArg(vFIdx, vFIdxNext);
        for (size_t m = 0; m < redRegs.size(); m++) {
          addArg(vRedPhi[m], vZero);
          addArg(vRedPhi[m], vRedNext[m]);
        }

        for (size_t m = 0; m < redRegs.size(); m++) {
          Inst* s = vmEmitVRedFAdd(f, vExit, *vm.target, vRedNext[m], vLanes, TC_FLOAT + 3);
          stN(vExit, redRegs[m], B.bin(vExit, Op::FAdd, IT_F64, ldN(vExit, redRegs[m]), s));
        }
        B.condBr(vExit, B.cmp(vExit, Op::LtS, vIdxNext, lI), sTail, bmap[after]);
        B.st(sTail, idxS, vIdxNext, TC_INT + 3);
        B.br(sTail, fHead);
        didVec = true;
      }
    }
    if (!didVec) {
      B.st(fPre, idxS, idx0, TC_INT + 3);
      B.br(fPre, fHead);
    }

    Block* fCur = fHead;
    Inst* idx = B.ld(fCur, idxS, IT_W, TC_INT + 3);
    std::vector<Inst*> curInt(fn->nregs, nullptr);
    auto getF = [&](u32 r) -> Inst* {
      return r == iv ? B.iToF(fCur, B.bin(fCur, Op::Add, IT_W, idx, B.cW(fCur, 1))) : ldN(fCur, r);
    };
    for (size_t k = pc + 1; k < lpc; k++) {
      const BC& ib = fn->code[k];
      if (ib.op == OP_GETGLOBAL || ib.op == OP_GETUPVAL || ib.op == OP_CLOSE)
        continue;
      if (ib.op == OP_LOADK) {
        if (isNum(fn->consts[ib.b])) {
          double d = asNum(fn->consts[ib.b]);
          if (pureOut[k][ib.a]) {
            Inst* ci = B.cW(fCur, (i64)d);
            stI(fCur, ib.a, ci);
            curInt[ib.a] = ci;
          } else {
            stN(fCur, ib.a, B.cF(fCur, d));
            curInt[ib.a] = nullptr;
          }
        }
      } else if (ib.op == OP_MOVE) {
        if (info.moveKind[k] == RK_NUM) {
          if (ib.b == iv) {
            Inst* iv1 = B.bin(fCur, Op::Add, IT_W, idx, B.cW(fCur, 1));
            curInt[ib.a] = iv1;
            if (pureOut[k][ib.a])
              stI(fCur, ib.a, iv1);
            else
              stN(fCur, ib.a, B.iToF(fCur, iv1));
          } else if (curInt[ib.b]) {
            curInt[ib.a] = curInt[ib.b];
            if (pureOut[k][ib.a])
              stI(fCur, ib.a, curInt[ib.b]);
            else
              stN(fCur, ib.a, ldN(fCur, ib.b));
          } else if (pureOut[k][ib.a] && pureSt[k][ib.b]) {
            Inst* ivB = ldI(fCur, ib.b);
            stI(fCur, ib.a, ivB);
            curInt[ib.a] = ivB;
          } else {
            stN(fCur, ib.a, getF(ib.b));
            curInt[ib.a] = nullptr;
          }
        } else if (info.moveKind[k] == RK_TBL) {
          stT(fCur, ib.a, ldT(fCur, ib.b));
        }
      } else if (ib.op == OP_SETTABLE && accOff.count(k) && ptrs.count(ib.a)) {
        Inst* el = B.elemPtr(fCur, ptrs[ib.a], B.off(fCur, idx, accOff[k]));
        if (privIsInt[ib.a]) {
          Inst* ivV = ((u32)ib.c == iv) ? B.bin(fCur, Op::Add, IT_W, idx, B.cW(fCur, 1))
                                        : (curInt[(u32)ib.c] ? curInt[(u32)ib.c] : ldI(fCur, (u32)ib.c));
          B.st(fCur, el, ivV, TC_TBL_NUM);
        } else {
          B.st(fCur, el, getF((u32)ib.c), TC_TBL_NUM);
        }
      } else if (ib.op == OP_GETTABLE && accOff.count(k) && ptrs.count(ib.b)) {
        Inst* el = B.elemPtr(fCur, ptrs[ib.b], B.off(fCur, idx, accOff[k]));
        if (privIsInt[ib.b]) {
          Inst* ivV = B.ld(fCur, el, IT_W, TC_TBL_NUM);
          curInt[ib.a] = ivV;
          if (pureOut[k][ib.a])
            stI(fCur, ib.a, ivV);
          else
            stN(fCur, ib.a, B.iToF(fCur, ivV));
        } else {
          stN(fCur, ib.a, B.ld(fCur, el, IT_F64, TC_TBL_NUM));
          curInt[ib.a] = nullptr;
        }
      } else if (ib.op == OP_GETTABLE && indPtrs.count(ib.b)) {
        // Indirect table read with hoisted numArr/numLen (e.g. `x[col[i]]` in scimark sparse!)
        Inst* knownI = curInt[(u32)ib.c] ? curInt[(u32)ib.c] : (pureSt[k][(u32)ib.c] ? ldI(fCur, (u32)ib.c) : nullptr);
        Inst *i0 = nullptr, *okI = nullptr, *kf = nullptr;
        if (knownI) {
          i0 = B.bin(fCur, Op::Sub, IT_W, knownI, B.cW(fCur, 1));
          okI = B.cmp(fCur, Op::LtU, i0, indLens[ib.b]);
        } else {
          kf = getF((u32)ib.c);
          auto [ki, exK] = B.exactInt(fCur, kf);
          i0 = B.bin(fCur, Op::Sub, IT_W, ki, B.cW(fCur, 1));
          okI = B.bin(fCur, Op::And, IT_W, exK, B.cmp(fCur, Op::LtU, i0, indLens[ib.b]));
        }
        Block *iHit = f->newBlock(nullptr), *iSlow = f->newBlock(nullptr), *iMrg = f->newBlock(nullptr);
        B.condBr(fCur, okI, iHit, iSlow, VM_PROB_LIKELY);
        stN(iHit, ib.a, B.ld(iHit, B.elemPtr(iHit, indPtrs[ib.b], i0), IT_F64, TC_TBL_NUM));
        B.br(iHit, iMrg);
        if (!kf)
          kf = B.iToF(iSlow, knownI);
        stN(iSlow, ib.a, B.call(iSlow, H.get(HID_GET_TBL_NUM), IT_F64, {vmArg, ldT(iSlow, ib.b), kf}));
        B.br(iSlow, iMrg);
        fCur = iMrg;
        curInt[ib.a] = nullptr;
      } else if (ib.op == OP_GETTABLE) {
        stN(fCur, ib.a, B.call(fCur, H.get(HID_GET_TBL_NUM), IT_F64, {vmArg, ldT(fCur, ib.b), getF((u32)ib.c)}));
        curInt[ib.a] = nullptr;
      } else if (ib.op == OP_LEN) {
        stN(fCur, ib.a, B.call(fCur, H.get(HID_LEN_NUM), IT_F64, {vmArg, ldT(fCur, ib.b)}));
        curInt[ib.a] = nullptr;
      } else if (ib.op == OP_CALL) {
        const NumCallSite& cs = callAt.at((u32)k);
        if (cs.intrinId >= 0) {
          emitIntrinOp(fCur, ib.a, cs.intrinId, getF(ib.a + 1u), intrinArity(cs.intrinId) == 2 ? getF(ib.a + 2u) : nullptr);
        } else {
          const NumInfo& ci = allInfo.at(cs.calleeCl->proto);
          std::vector<Inst*> ca = {vmArg, B.cW(fCur, (i64)(uintptr_t)cs.calleeCl)};
          for (u32 j = 0; j < cs.calleeCl->proto->nparams; j++)
            ca.push_back(ci.paramKind[j] == RK_NUM ? getF(ib.a + 1u + j) : ldT(fCur, ib.a + 1u + j));
          Inst* call = f->emitEnd(fCur, Op::Call, IT_F64);
          call->imm = numIdx.at(cs.calleeCl->proto);
          for (Inst* a : ca)
            addArg(call, a);
          stN(fCur, ib.a, call);
        }
        curInt[ib.a] = nullptr;
      } else {
        emitMath(fCur, k, ib, getF);
        if (pureOut[k][ib.a]) {
          Inst* ivRes = B.fToI(fCur, ldN(fCur, ib.a));
          B.st(fCur, intS[ib.a], ivRes, TC_INT + 3);
          curInt[ib.a] = ivRes;
        } else {
          curInt[ib.a] = nullptr;
        }
      }
    }
    Inst* nxtI = B.bin(fCur, Op::Add, IT_W, idx, B.cW(fCur, 1));
    B.st(fCur, idxS, nxtI, TC_INT + 3);
    B.condBr(fCur, B.cmp(fCur, Op::LtS, nxtI, lI), fHead, bmap[after], VM_PROB_LOOP);
    for (size_t k = pc + 1; k < lpc; k++)
      coldHoistPc[k] = 1;
    cur = slowBB;
  };

  // General SPMD outer-loop vectorizer for counted loops `for x = start, lim, 1` containing
  // a pure-FP bounded early-exit inner counted loop (`for k = 1, K do ... if cond then flag = c; break end end`).
  auto trySpmdFor = [&](Block*& cur, size_t pc) {
    const u32 needCaps = VC_FADD | VC_FMUL | VC_LOGIC | VC_CMP | VC_LT;
    u32 vLanes = vm.target ? vmSimdF64Lanes(*vm.target, needCaps) : 0;
    if (!vLanes)
      return;
    u32 vBytes = vLanes * 8;
    u32 vCaps = vm.target->vec.caps[IT_VF64 - IT_V8];
    const BC& prep = fn->code[pc];
    size_t after = (size_t)((ptrdiff_t)pc + 1 + prep.c);
    if (after < pc + 6 || after > fn->code.size())
      return;
    size_t lpc = after - 1;
    const BC& lp = fn->code[lpc];
    if (lp.op != OP_FORLOOP || lp.a != prep.a || (size_t)((ptrdiff_t)lpc + 1 + lp.c) != pc + 1)
      return;
    u32 iv = prep.a;

    // 1) Scan pre-inner straight-line region [pc + 1, inPrep)
    size_t inPrep = 0;
    std::vector<u8> preWr(fn->nregs, 0), preDepIv(fn->nregs, 0), preOutRead(fn->nregs, 0);
    std::vector<i8> preConstBool(fn->nregs, -1);
    preDepIv[iv] = 1;
    for (size_t k = pc + 1; k < lpc; k++) {
      const BC& ib = fn->code[k];
      if (ib.op == OP_FORPREP) {
        inPrep = k;
        break;
      }
      if (ib.op == OP_CLOSE)
        continue;
      if (ib.a == iv || ib.a == iv + 1 || ib.a == iv + 2)
        return;
      if (ib.op == OP_LOADK) {
        u64 v = fn->consts[ib.b];
        if (isNum(v)) {
          preWr[ib.a] = 1;
          preDepIv[ib.a] = 0;
          preConstBool[ib.a] = -1;
        } else if (isBool(v)) {
          preWr[ib.a] = 1;
          preDepIv[ib.a] = 0;
          preConstBool[ib.a] = (i8)((v & 1) ? 1 : 0);
        } else
          return;
      } else if (ib.op == OP_MOVE) {
        if (info.moveKind[k] == RK_NUM) {
          if (!preWr[ib.b] && ib.b != iv)
            preOutRead[ib.b] = 1;
          if (preOutRead[ib.a])
            return;
          preWr[ib.a] = 1;
          preDepIv[ib.a] = preDepIv[ib.b];
          preConstBool[ib.a] = -1;
        } else if (info.moveKind[k] == RK_BOOL) {
          if (preConstBool[ib.b] < 0)
            return;
          preWr[ib.a] = 1;
          preDepIv[ib.a] = 0;
          preConstBool[ib.a] = preConstBool[ib.b];
        } else
          return;
      } else if (ib.op == OP_ADD || ib.op == OP_SUB || ib.op == OP_MUL || ib.op == OP_DIV) {
        if (ib.op == OP_DIV && !(vCaps & VC_FDIV))
          return;
        if (!preWr[ib.b] && ib.b != iv)
          preOutRead[ib.b] = 1;
        if (!preWr[(u32)ib.c] && (u32)ib.c != iv)
          preOutRead[(u32)ib.c] = 1;
        if (preOutRead[ib.a])
          return;
        preWr[ib.a] = 1;
        preDepIv[ib.a] = (u8)(preDepIv[ib.b] | preDepIv[(u32)ib.c]);
        preConstBool[ib.a] = -1;
      } else if (ib.op == OP_NEG) {
        if (!preWr[ib.b] && ib.b != iv)
          preOutRead[ib.b] = 1;
        if (preOutRead[ib.a])
          return;
        preWr[ib.a] = 1;
        preDepIv[ib.a] = preDepIv[ib.b];
        preConstBool[ib.a] = -1;
      } else if (ib.op == OP_INTRIN && isVecIntrinOk(ib.c, vCaps)) {
        if (!preWr[ib.b] && ib.b != iv)
          preOutRead[ib.b] = 1;
        u8 dep = preDepIv[ib.b];
        if (ib.c == IN_MIN || ib.c == IN_MAX) {
          if (!preWr[ib.b + 1u] && ib.b + 1u != iv)
            preOutRead[ib.b + 1u] = 1;
          dep |= preDepIv[ib.b + 1u];
        }
        if (preOutRead[ib.a])
          return;
        preWr[ib.a] = 1;
        preDepIv[ib.a] = dep;
        preConstBool[ib.a] = -1;
      } else {
        return;
      }
    }
    if (!inPrep)
      return;
    const BC& inP = fn->code[inPrep];
    size_t inAfter = (size_t)((ptrdiff_t)inPrep + 1 + inP.c);
    if (inAfter <= inPrep + 4 || inAfter > lpc)
      return;
    size_t inLpc = inAfter - 1;
    const BC& inLp = fn->code[inLpc];
    if (inLp.op != OP_FORLOOP || inLp.a != inP.a || (size_t)((ptrdiff_t)inLpc + 1 + inLp.c) != inPrep + 1)
      return;
    u32 inIv = inP.a;
    if (preDepIv[inIv] || preDepIv[inIv + 1] || preDepIv[inIv + 2])
      return;

    // 2) Validate pure-FP early-exit inner loop [inPrep + 1, inLpc)
    size_t cmpPc = 0, brPc = 0;
    std::vector<u8> inWr(fn->nregs, 0), inReadBeforeWr(fn->nregs, 0), inOutRead(fn->nregs, 0);
    auto markInRead = [&](u32 r) -> bool {
      if (r == inIv || r == inIv + 1 || r == inIv + 2)
        return false;
      if (!inWr[r]) {
        inReadBeforeWr[r] = 1;
        if (!preWr[r] && r != iv)
          inOutRead[r] = 1;
      }
      return true;
    };
    for (size_t k = inPrep + 1; k < inLpc; k++) {
      const BC& ib = fn->code[k];
      if (ib.op == OP_CLOSE)
        continue;
      if (ib.op >= OP_EQ && ib.op <= OP_LE) {
        if (k + 2 >= inLpc)
          return;
        const BC& nb = fn->code[k + 1];
        if ((nb.op != OP_JMPF && nb.op != OP_JMPT) || nb.a != ib.a ||
            (size_t)((ptrdiff_t)(k + 1) + 1 + nb.c) != inLpc)
          return;
        if (!markInRead(ib.b) || !markInRead((u32)ib.c))
          return;
        cmpPc = k;
        brPc = k + 1;
        break;
      }
      if (ib.a == iv || ib.a == iv + 1 || ib.a == iv + 2 || ib.a == inIv || ib.a == inIv + 1 || ib.a == inIv + 2)
        return;
      if (ib.op == OP_LOADK) {
        if (!isNum(fn->consts[ib.b]))
          return;
        inWr[ib.a] = 1;
      } else if (ib.op == OP_MOVE) {
        if (info.moveKind[k] != RK_NUM || !markInRead(ib.b))
          return;
        inWr[ib.a] = 1;
      } else if (ib.op == OP_ADD || ib.op == OP_SUB || ib.op == OP_MUL || ib.op == OP_DIV) {
        if (ib.op == OP_DIV && !(vCaps & VC_FDIV))
          return;
        if (!markInRead(ib.b) || !markInRead((u32)ib.c))
          return;
        inWr[ib.a] = 1;
      } else if (ib.op == OP_NEG) {
        if (!markInRead(ib.b))
          return;
        inWr[ib.a] = 1;
      } else if (ib.op == OP_INTRIN && isVecIntrinOk(ib.c, vCaps)) {
        if (!markInRead(ib.b))
          return;
        if ((ib.c == IN_MIN || ib.c == IN_MAX) && !markInRead(ib.b + 1u))
          return;
        inWr[ib.a] = 1;
      } else {
        return;
      }
    }
    if (!cmpPc || !brPc)
      return;
    // Validate break block [brPc + 1, inLpc): constant bool assignment(s) + OP_JMP inAfter
    std::vector<i8> brConstBool(fn->nregs, -1);
    i32 escReg = -1;
    i8 breakVal = -1;
    bool sawBreakJmp = false;
    for (size_t k = brPc + 1; k < inLpc; k++) {
      const BC& ib = fn->code[k];
      if (ib.op == OP_CLOSE)
        continue;
      if (ib.op == OP_LOADK && isBool(fn->consts[ib.b])) {
        brConstBool[ib.a] = (i8)((fn->consts[ib.b] & 1) ? 1 : 0);
      } else if (ib.op == OP_MOVE && info.moveKind[k] == RK_BOOL && brConstBool[ib.b] >= 0) {
        brConstBool[ib.a] = brConstBool[ib.b];
        if (preConstBool[ib.a] >= 0 && preConstBool[ib.a] != brConstBool[ib.a]) {
          if (escReg >= 0 && escReg != (i32)ib.a)
            return;
          escReg = (i32)ib.a;
          breakVal = brConstBool[ib.a];
        }
      } else if (ib.op == OP_JMP && (size_t)((ptrdiff_t)k + 1 + ib.c) == inAfter && k + 1 == inLpc) {
        sawBreakJmp = true;
      } else {
        return;
      }
    }
    // Also check direct OP_LOADK into escReg without OP_MOVE
    if (escReg < 0) {
      for (u32 r = 0; r < fn->nregs; r++) {
        if (brConstBool[r] >= 0 && preConstBool[r] >= 0 && preConstBool[r] != brConstBool[r]) {
          if (escReg >= 0)
            return;
          escReg = (i32)r;
          breakVal = brConstBool[r];
        }
      }
    }
    if (!sawBreakJmp || escReg < 0)
      return;

    // Collect inner-loop carried FP registers (read-before-written AND written in inner body)
    std::vector<u32> carried;
    std::vector<i32> carIdx(fn->nregs, -1);
    for (u32 r = 0; r < fn->nregs; r++) {
      if (inReadBeforeWr[r] && inWr[r]) {
        if (!preWr[r] || preConstBool[r] >= 0)
          return;
        carIdx[r] = (i32)carried.size();
        carried.push_back(r);
      }
    }
    if (carried.empty())
      return;

    // Verify no register written in [pc+1, inAfter) other than escReg is live-in at inAfter
    auto liveAt = computeLiveRegs(fn, true);
    if (inAfter < liveAt.size()) {
      for (u32 r : liveAt[inAfter]) {
        if (r == (u32)escReg || r == iv || r == iv + 1 || r == iv + 2)
          continue;
        if (r < fn->nregs && (preWr[r] || inWr[r] || brConstBool[r] >= 0))
          return;
      }
    }

    // 3) Validate post-inner scalar region [inAfter, lpc): forward branches only, standard numeric/bool ops
    for (size_t k = inAfter; k < lpc; k++) {
      const BC& ib = fn->code[k];
      if (ib.op == OP_CLOSE)
        continue;
      if (ib.op == OP_JMP || ib.op == OP_JMPF || ib.op == OP_JMPT) {
        ptrdiff_t tgt = (ptrdiff_t)k + 1 + ib.c;
        if (tgt <= (ptrdiff_t)k || tgt > (ptrdiff_t)lpc)
          return;
        continue;
      }
      if (ib.op == OP_LOADK || ib.op == OP_MOVE || (ib.op >= OP_ADD && ib.op <= OP_POW) ||
          ib.op == OP_NEG || ib.op == OP_NOT || (ib.op >= OP_EQ && ib.op <= OP_LE) || ib.op == OP_INTRIN) {
        if (ib.a == iv || ib.a == iv + 1 || ib.a == iv + 2)
          return;
        continue;
      }
      return;
    }

    // 4) Emit the SPMD outer loop!
    Block *slowBB = f->newBlock(nullptr), *inChkBB = f->newBlock(nullptr), *vOutPre = f->newBlock(nullptr),
          *vOutHead = f->newBlock(nullptr), *vInHead = f->newBlock(nullptr), *vInCont = f->newBlock(nullptr),
          *vInExit = f->newBlock(nullptr), *vPostHead = f->newBlock(nullptr), *vOutLatch = f->newBlock(nullptr),
          *vOutDone = f->newBlock(nullptr), *vTail = f->newBlock(nullptr);

    // Guard outer loop bounds: step == 1, exact int start/lim, count >= vLanes
    Inst *sI = nullptr, *lI = nullptr, *okOut = nullptr;
    if (pureSt[pc][iv] && pureSt[pc][iv + 1] && pureSt[pc][iv + 2]) {
      sI = ldI(cur, iv);
      lI = ldI(cur, iv + 1);
      Inst* cnt = B.bin(cur, Op::Add, IT_W, B.bin(cur, Op::Sub, IT_W, lI, sI), B.cW(cur, 1));
      okOut = B.bin(cur, Op::And, IT_W, B.cmp(cur, Op::Eq, ldI(cur, iv + 2), B.cW(cur, 1)),
                    B.cmp(cur, Op::LeS, B.cW(cur, (i64)vLanes), cnt));
    } else {
      Inst *sF = ldN(cur, iv), *lF = ldN(cur, iv + 1), *stF = ldN(cur, iv + 2);
      auto [si, exS] = B.exactInt(cur, sF);
      auto [li, exL] = B.exactInt(cur, lF);
      sI = si;
      lI = li;
      Inst* cnt = B.bin(cur, Op::Add, IT_W, B.bin(cur, Op::Sub, IT_W, lI, sI), B.cW(cur, 1));
      okOut = B.cmp(cur, Op::FEq, stF, B.cF(cur, 1.0));
      okOut = B.bin(cur, Op::And, IT_W, okOut, exS);
      okOut = B.bin(cur, Op::And, IT_W, okOut, exL);
      okOut = B.bin(cur, Op::And, IT_W, okOut, B.cmp(cur, Op::LeS, B.cW(cur, (i64)vLanes), cnt));
    }
    B.condBr(cur, okOut, inChkBB, slowBB, VM_PROB_LIKELY);

    // Evaluate iv-independent expressions in [pc + 1, inPrep) as scalars in inChkBB to get inner loop bounds
    std::vector<Inst*> scPre(fn->nregs, nullptr);
    auto getSc = [&](u32 r) -> Inst* { return scPre[r] ? scPre[r] : ldN(inChkBB, r); };
    for (size_t k = pc + 1; k < inPrep; k++) {
      const BC& ib = fn->code[k];
      if (ib.op == OP_CLOSE || preDepIv[ib.a])
        continue;
      if (ib.op == OP_LOADK && isNum(fn->consts[ib.b])) {
        scPre[ib.a] = B.cF(inChkBB, asNum(fn->consts[ib.b]));
      } else if (ib.op == OP_MOVE && info.moveKind[k] == RK_NUM) {
        scPre[ib.a] = getSc(ib.b);
      } else if (ib.op >= OP_ADD && ib.op <= OP_DIV) {
        Op op = ib.op == OP_ADD ? Op::FAdd : ib.op == OP_SUB ? Op::FSub
                                         : ib.op == OP_MUL   ? Op::FMul
                                                             : Op::FDiv;
        scPre[ib.a] = B.bin(inChkBB, op, IT_F64, getSc(ib.b), getSc((u32)ib.c));
      } else if (ib.op == OP_NEG) {
        scPre[ib.a] = B.un(inChkBB, Op::FNeg, IT_F64, getSc(ib.b));
      } else if (ib.op == OP_INTRIN) {
        scPre[ib.a] = B.emitIntrinF64(inChkBB, ib.c, getSc(ib.b), (ib.c == IN_MIN || ib.c == IN_MAX) ? getSc(ib.b + 1u) : nullptr);
      }
    }
    Inst *inSI = nullptr, *inLI = nullptr;
    Block* inChk = inChkBB;
    B.guardCountedFor1(inChk, slowBB, getSc(inIv), getSc(inIv + 1), getSc(inIv + 2), false, inSI, inLI);
    B.br(inChk, vOutPre);

    // Preheader for vectorized outer loop
    Inst* escSlot = B.slot(vOutPre, vBytes, vBytes);
    Inst* vRamp = vmEmitVecRampF64(f, vOutPre, vLanes, TC_FLOAT + 3);
    Inst* vZero = vmEmitVSplatF64(f, vOutPre, 0.0);
    Inst* outVecLim = B.bin(vOutPre, Op::Sub, IT_W, lI, B.cW(vOutPre, (i64)(vLanes - 1)));
    Inst* xIdxS = B.slot(vOutPre);
    Inst* laneIdxS = B.slot(vOutPre);
    B.st(vOutPre, xIdxS, sI, TC_INT + 3);
    std::vector<Inst*> invSplat(fn->nregs, nullptr);
    for (u32 r = 0; r < fn->nregs; r++)
      if (preOutRead[r] || inOutRead[r])
        invSplat[r] = vmEmitVSplatF64(f, vOutPre, ldN(vOutPre, r));
    B.br(vOutPre, vOutHead);

    // vOutHead: compute N-wide pre-inner values for x, x+1, ..., x+vLanes-1
    Inst* xI = B.ld(vOutHead, xIdxS, IT_W, TC_INT + 3);
    Inst* vX = B.bin(vOutHead, Op::FAdd, IT_VF64, vmEmitVSplatF64(f, vOutHead, B.iToF(vOutHead, xI)), vRamp);
    std::vector<Inst*> vPreReg(fn->nregs, nullptr);
    auto getVPre = [&](u32 r) -> Inst* { return r == iv ? vX : (vPreReg[r] ? vPreReg[r] : invSplat[r]); };
    for (size_t k = pc + 1; k < inPrep; k++) {
      const BC& ib = fn->code[k];
      if (ib.op == OP_CLOSE)
        continue;
      if (ib.op == OP_LOADK && isNum(fn->consts[ib.b]))
        vPreReg[ib.a] = vmEmitVSplatF64(f, vOutHead, asNum(fn->consts[ib.b]));
      else if (ib.op == OP_MOVE && info.moveKind[k] == RK_NUM)
        vPreReg[ib.a] = getVPre(ib.b);
      else if (ib.op >= OP_ADD && ib.op <= OP_DIV) {
        Op op = ib.op == OP_ADD ? Op::FAdd : ib.op == OP_SUB ? Op::FSub
                                         : ib.op == OP_MUL   ? Op::FMul
                                                             : Op::FDiv;
        vPreReg[ib.a] = B.bin(vOutHead, op, IT_VF64, getVPre(ib.b), getVPre((u32)ib.c));
      } else if (ib.op == OP_NEG)
        vPreReg[ib.a] = B.un(vOutHead, Op::FNeg, IT_VF64, getVPre(ib.b));
      else if (ib.op == OP_INTRIN)
        vPreReg[ib.a] = B.emitIntrinF64(vOutHead, ib.c, getVPre(ib.b), (ib.c == IN_MIN || ib.c == IN_MAX) ? getVPre(ib.b + 1u) : nullptr, IT_VF64);
    }
    B.br(vOutHead, vInHead);

    // vInHead: N-wide lockstep inner loop with early exit via VAll(vEsc)
    Inst* kPhi = f->emitEnd(vInHead, Op::Phi, IT_W);
    Inst* vEscPhi = f->emitEnd(vInHead, Op::Phi, IT_VF64);
    std::vector<Inst*> vCarPhi(carried.size());
    for (size_t m = 0; m < carried.size(); m++)
      vCarPhi[m] = f->emitEnd(vInHead, Op::Phi, IT_VF64);

    std::vector<Inst*> vInReg(fn->nregs, nullptr);
    for (size_t m = 0; m < carried.size(); m++)
      vInReg[carried[m]] = vCarPhi[m];
    auto getVIn = [&](u32 r) -> Inst* {
      if (r == iv)
        return vX;
      if (vInReg[r])
        return vInReg[r];
      return vPreReg[r] ? vPreReg[r] : invSplat[r];
    };
    for (size_t k = inPrep + 1; k < cmpPc; k++) {
      const BC& ib = fn->code[k];
      if (ib.op == OP_CLOSE)
        continue;
      if (ib.op == OP_LOADK)
        vInReg[ib.a] = vmEmitVSplatF64(f, vInHead, asNum(fn->consts[ib.b]));
      else if (ib.op == OP_MOVE)
        vInReg[ib.a] = getVIn(ib.b);
      else if (ib.op >= OP_ADD && ib.op <= OP_DIV) {
        Op op = ib.op == OP_ADD ? Op::FAdd : ib.op == OP_SUB ? Op::FSub
                                         : ib.op == OP_MUL   ? Op::FMul
                                                             : Op::FDiv;
        vInReg[ib.a] = B.bin(vInHead, op, IT_VF64, getVIn(ib.b), getVIn((u32)ib.c));
      } else if (ib.op == OP_NEG)
        vInReg[ib.a] = B.un(vInHead, Op::FNeg, IT_VF64, getVIn(ib.b));
      else if (ib.op == OP_INTRIN)
        vInReg[ib.a] = B.emitIntrinF64(vInHead, ib.c, getVIn(ib.b), (ib.c == IN_MIN || ib.c == IN_MAX) ? getVIn(ib.b + 1u) : nullptr, IT_VF64);
    }
    const BC& cbc = fn->code[cmpPc];
    Op cmpOp = cbc.op == OP_EQ ? Op::FEq : cbc.op == OP_NE ? Op::FNe
                                       : cbc.op == OP_LT   ? Op::FLt
                                                           : Op::FLe;
    Inst* vCond = B.bin(vInHead, cmpOp, IT_VF64, getVIn(cbc.b), getVIn((u32)cbc.c));
    if (fn->code[brPc].op == OP_JMPT)
      vCond = B.un(vInHead, Op::Not, IT_VF64, vCond);
    Inst* vEscNext = B.bin(vInHead, Op::Or, IT_VF64, vEscPhi, vCond);
    Inst* allEsc = B.un(vInHead, Op::VAll, IT_W, vEscNext);
    B.condBr(vInHead, allEsc, vInExit, vInCont, 200);

    Inst* kNext = B.bin(vInCont, Op::Add, IT_W, kPhi, B.cW(vInCont, 1));
    B.condBr(vInCont, B.cmp(vInCont, Op::LeS, kNext, inLI), vInHead, vInExit, VM_PROB_LOOP);
    addArg(kPhi, inSI);
    addArg(kPhi, kNext);
    addArg(vEscPhi, vZero);
    addArg(vEscPhi, vEscNext);
    for (size_t m = 0; m < carried.size(); m++) {
      addArg(vCarPhi[m], vPreReg[carried[m]]);
      addArg(vCarPhi[m], vInReg[carried[m]]);
    }

    // vInExit: store escape mask vector once and run scalar post-inner body for lane = 0..vLanes-1
    vmEmitVStore(f, vInExit, escSlot, vEscNext, vLanes, TC_INT + 3);
    B.st(vInExit, laneIdxS, B.cW(vInExit, 0), TC_INT + 3);
    B.br(vInExit, vPostHead);

    Inst* laneI = B.ld(vPostHead, laneIdxS, IT_W, TC_INT + 3);
    Inst* rawEsc = B.ld(vPostHead, B.elemPtr(vPostHead, escSlot, laneI), IT_W, TC_INT + 3);
    stB(vPostHead, (u32)escReg, B.cmp(vPostHead, breakVal ? Op::Ne : Op::Eq, rawEsc, B.cW(vPostHead, 0)));
    Inst* curXI = B.bin(vPostHead, Op::Add, IT_W, xI, laneI);
    if (intS[iv])
      stI(vPostHead, iv, curXI);
    else
      stN(vPostHead, iv, B.iToF(vPostHead, curXI));

    // Build local block map for post-inner [inAfter .. lpc]
    size_t postN = lpc - inAfter;
    std::vector<Block*> lb(postN + 1, nullptr);
    lb[0] = vPostHead;
    lb[postN] = f->newBlock(nullptr);
    for (size_t k = inAfter; k < lpc; k++) {
      const BC& ib = fn->code[k];
      if (ib.op == OP_JMP || ib.op == OP_JMPF || ib.op == OP_JMPT) {
        size_t tgt = (size_t)((ptrdiff_t)k + 1 + ib.c);
        if (!lb[tgt - inAfter])
          lb[tgt - inAfter] = f->newBlock(nullptr);
        if (k + 1 <= lpc && !lb[k + 1 - inAfter])
          lb[k + 1 - inAfter] = f->newBlock(nullptr);
      }
    }
    Block* pCur = vPostHead;
    for (size_t k = inAfter; k < lpc; k++) {
      size_t rel = k - inAfter;
      if (rel > 0 && lb[rel]) {
        if (!pCur->term())
          B.br(pCur, lb[rel]);
        pCur = lb[rel];
      }
      if (pCur->term())
        continue;
      const BC& ib = fn->code[k];
      if (ib.op == OP_CLOSE)
        continue;
      auto getPN = [&](u32 r) { return ldN(pCur, r); };
      if (ib.op == OP_LOADK) {
        u64 v = fn->consts[ib.b];
        if (isNum(v))
          if (pureOut[k][ib.a])
            stI(pCur, ib.a, B.cW(pCur, (i64)asNum(v)));
          else
            stN(pCur, ib.a, B.cF(pCur, asNum(v)));
        else if (isBool(v))
          stB(pCur, ib.a, B.cW(pCur, (v & 1) ? 1 : 0));
      } else if (ib.op == OP_MOVE) {
        u8 mk = info.moveKind[k];
        if (mk == RK_NUM)
          if (pureOut[k][ib.a] && pureSt[k][ib.b])
            stI(pCur, ib.a, ldI(pCur, ib.b));
          else
            stN(pCur, ib.a, ldN(pCur, ib.b));
        else if (mk == RK_BOOL)
          stB(pCur, ib.a, ldB(pCur, ib.b));
      } else if ((ib.op == OP_ADD || ib.op == OP_SUB) && pureOut[k][ib.a] && pureSt[k][ib.b] && pureSt[k][(u32)ib.c]) {
        stI(pCur, ib.a, B.bin(pCur, ib.op == OP_ADD ? Op::Add : Op::Sub, IT_W, ldI(pCur, ib.b), ldI(pCur, (u32)ib.c)));
      } else if (ib.op == OP_NEG && pureOut[k][ib.a] && pureSt[k][ib.b]) {
        stI(pCur, ib.a, B.bin(pCur, Op::Sub, IT_W, B.cW(pCur, 0), ldI(pCur, ib.b)));
      } else if ((ib.op >= OP_ADD && ib.op <= OP_POW) || ib.op == OP_NEG || ib.op == OP_INTRIN) {
        emitMath(pCur, k, ib, getPN);
        if (pureOut[k][ib.a])
          B.st(pCur, intS[ib.a], B.fToI(pCur, ldN(pCur, ib.a)), TC_INT + 3);
      } else if (ib.op == OP_NOT) {
        stB(pCur, ib.a, B.cmp(pCur, Op::Eq, ldB(pCur, ib.b), B.cW(pCur, 0)));
      } else if (ib.op >= OP_EQ && ib.op <= OP_LE) {
        if (pureSt[k][ib.b] && pureSt[k][(u32)ib.c]) {
          Op op = ib.op == OP_EQ ? Op::Eq : ib.op == OP_NE ? Op::Ne
                                        : ib.op == OP_LT   ? Op::LtS
                                                           : Op::LeS;
          stB(pCur, ib.a, B.cmp(pCur, op, ldI(pCur, ib.b), ldI(pCur, (u32)ib.c)));
        } else {
          Op op = ib.op == OP_EQ ? Op::FEq : ib.op == OP_NE ? Op::FNe
                                         : ib.op == OP_LT   ? Op::FLt
                                                            : Op::FLe;
          stB(pCur, ib.a, B.cmp(pCur, op, ldN(pCur, ib.b), ldN(pCur, (u32)ib.c)));
        }
      } else if (ib.op == OP_JMP) {
        B.br(pCur, lb[(size_t)((ptrdiff_t)k + 1 + ib.c) - inAfter]);
      } else if (ib.op == OP_JMPF || ib.op == OP_JMPT) {
        Block *t = lb[(size_t)((ptrdiff_t)k + 1 + ib.c) - inAfter], *fl = lb[k + 1 - inAfter];
        B.condBr(pCur, ldB(pCur, ib.a), ib.op == OP_JMPT ? t : fl, ib.op == OP_JMPT ? fl : t);
      }
    }
    Block* pLatch = lb[postN];
    if (pCur != pLatch && !pCur->term())
      B.br(pCur, pLatch);
    for (Block* b : lb)
      if (b && b != pLatch && !b->term())
        B.br(b, pLatch);
    Inst* laneNext = B.bin(pLatch, Op::Add, IT_W, laneI, B.cW(pLatch, 1));
    B.st(pLatch, laneIdxS, laneNext, TC_INT + 3);
    B.condBr(pLatch, B.cmp(pLatch, Op::LtS, laneNext, B.cW(pLatch, (i64)vLanes)), vPostHead, vOutLatch, VM_PROB_LOOP);

    Inst* xNext = B.bin(vOutLatch, Op::Add, IT_W, xI, B.cW(vOutLatch, (i64)vLanes));
    B.st(vOutLatch, xIdxS, xNext, TC_INT + 3);
    B.condBr(vOutLatch, B.cmp(vOutLatch, Op::LeS, xNext, outVecLim), vOutHead, vOutDone, VM_PROB_LOOP);

    B.condBr(vOutDone, B.cmp(vOutDone, Op::LeS, xNext, lI), vTail, bmap[after]);
    if (intS[iv])
      stI(vTail, iv, xNext);
    else
      stN(vTail, iv, B.iToF(vTail, xNext));
    B.br(vTail, slowBB);
    cur = slowBB;
  };

  auto emitTblAcc = [&](Block*& cur, size_t pc, bool isSt, u8 valKind, u32 tR, bool constIdx, i32 cKey, u32 kR, u32 vR) {
    u8 ekHint = (pc < fn->elemICs.size()) ? fn->elemICs[pc].kind : (u8)EK_NONE;
    Inst* tv = ldT(cur, tR);
    Inst* kf = constIdx ? B.cF(cur, (double)cKey) : ldN(cur, kR);
    // Cold fallback copy of an already-hoisted loop: keep IR slim via direct host call
    if (coldHoistPc[pc]) {
      if (valKind == RK_NUM) {
        if (isSt) {
          B.call(cur, H.get(privIsInt[tR] ? HID_SET_TBL_INT : HID_SET_TBL_NUM), IT_VOID, {vmArg, tv, kf, ldN(cur, vR)});
          syncPrivTbl(cur, tR);
        } else {
          Inst* rv = B.call(cur, H.get(HID_GET_TBL_NUM), IT_F64, {vmArg, tv, kf});
          if (pureOut[pc][vR])
            stI(cur, vR, B.fToI(cur, rv));
          else
            stN(cur, vR, rv);
        }
        return;
      }
      if (valKind == RK_BOOL) {
        if (isSt)
          B.call(cur, H.get(HID_SET_TBL_VAL), IT_VOID, {vmArg, tv, kf, B.boxBool(cur, ldB(cur, vR))});
        else
          stB(cur, vR, B.truthy(cur, B.call(cur, H.get(HID_GET_TBL_VAL), IT_W, {vmArg, tv, kf})));
        return;
      }
      if (valKind == RK_ANY && !isSt) {
        stA(cur, vR, B.call(cur, H.get(HID_GET_TBL_VAL), IT_W, {vmArg, tv, kf}));
        return;
      }
    }
    // Ultra-fast path for private non-escaping local numeric/integer arrays
    if (valKind == RK_NUM && privArrS[tR]) {
      Block *fast = f->newBlock(nullptr), *slow = f->newBlock(nullptr), *mrg = f->newBlock(nullptr);
      Inst* ap = B.ld(cur, privArrS[tR], IT_W, TC_INT + 3);
      Inst* al = B.ld(cur, privLenS[tR], IT_W, TC_INT + 3);
      Inst *i0 = nullptr, *ok = nullptr;
      if (constIdx) {
        i0 = B.cW(cur, (i64)(cKey - 1));
        ok = B.cmp(cur, Op::LtU, i0, al);
      } else if (pureSt[pc][kR]) {
        i0 = B.bin(cur, Op::Sub, IT_W, ldI(cur, kR), B.cW(cur, 1));
        ok = B.cmp(cur, Op::LtU, i0, al);
      } else {
        auto [ki, exK] = B.exactInt(cur, kf);
        i0 = B.bin(cur, Op::Sub, IT_W, ki, B.cW(cur, 1));
        ok = B.bin(cur, Op::And, IT_W, exK, B.cmp(cur, Op::LtU, i0, al));
      }
      if (isSt && privIsInt[tR]) {
        Inst* valI = nullptr;
        if (pureSt[pc][vR]) {
          valI = ldI(cur, vR);
        } else {
          auto [vi, exV] = B.exactInt(cur, ldN(cur, vR));
          valI = vi;
          Inst* inRng = B.cmp(cur, Op::LtU, B.bin(cur, Op::Add, IT_W, valI, B.cW(cur, 1LL << 48)), B.cW(cur, 1LL << 49));
          ok = B.bin(cur, Op::And, IT_W, ok, B.bin(cur, Op::And, IT_W, exV, inRng));
        }
        B.condBr(cur, ok, fast, slow, VM_PROB_LIKELY);
        B.st(fast, B.elemPtr(fast, ap, i0), valI, TC_TBL_NUM);
        B.br(fast, mrg);
        B.call(slow, H.get(HID_SET_TBL_INT), IT_VOID, {vmArg, tv, kf, ldN(slow, vR)});
        syncPrivTbl(slow, tR);
        B.br(slow, mrg);
      } else {
        B.condBr(cur, ok, fast, slow, VM_PROB_LIKELY);
        Inst* el = B.elemPtr(fast, ap, i0);
        if (isSt) {
          B.st(fast, el, ldN(fast, vR), TC_TBL_NUM);
        } else if (privIsInt[tR]) {
          Inst* ivV = B.ld(fast, el, IT_W, TC_TBL_NUM);
          if (pureOut[pc][vR])
            stI(fast, vR, ivV);
          else
            stN(fast, vR, B.iToF(fast, ivV));
        } else {
          stN(fast, vR, B.ld(fast, el, IT_F64, TC_TBL_NUM));
        }
        B.br(fast, mrg);
        if (isSt) {
          B.call(slow, H.get(HID_SET_TBL_NUM), IT_VOID, {vmArg, tv, kf, ldN(slow, vR)});
          syncPrivTbl(slow, tR);
        } else {
          Inst* rv = B.call(slow, H.get(HID_GET_TBL_NUM), IT_F64, {vmArg, tv, kf});
          if (pureOut[pc][vR])
            stI(slow, vR, B.fToI(slow, rv));
          else
            stN(slow, vR, rv);
        }
        B.br(slow, mrg);
      }
      cur = mrg;
      return;
    }
    Inst* i0 = nullptr;
    Block *chk = f->newBlock(nullptr), *fast = f->newBlock(nullptr), *slow = f->newBlock(nullptr), *mrg = f->newBlock(nullptr);
    if (constIdx) {
      B.condBr(cur, B.isTag(cur, tv, TAG_TBL), chk, slow, VM_PROB_LIKELY);
      i0 = B.cW(chk, (i64)(cKey - 1));
    } else if (pureSt[pc][kR]) {
      B.condBr(cur, B.isTag(cur, tv, TAG_TBL), chk, slow, VM_PROB_LIKELY);
      i0 = B.bin(chk, Op::Sub, IT_W, ldI(chk, kR), B.cW(chk, 1));
    } else {
      auto [ki, exK] = B.exactInt(cur, kf);
      B.condBr(cur, B.bin(cur, Op::And, IT_W, exK, B.isTag(cur, tv, TAG_TBL)), chk, slow, VM_PROB_LIKELY);
      i0 = B.bin(chk, Op::Sub, IT_W, ki, B.cW(chk, 1));
    }
    Inst* tp = B.payload(chk, tv);
    Inst* fl = B.ldOff(chk, tp, (i64)offsetof(TableHdr, flags), IT_W, TC_TBL_META, 4);
    Inst* al = B.ldOff(chk, tp, (i64)offsetof(TableHdr, arrLen), IT_W, TC_TBL_HDR, 4);
    Inst* inBnd = B.cmp(chk, Op::LtU, i0, al);
    if (valKind == RK_NUM) {
      Inst* ap = B.ldOff(chk, tp, (i64)offsetof(TableHdr, numArr), IT_W, TC_TBL_HDR);
      u32 flMask = isSt ? (TF_NUM_MODE | TF_HAS_META | TF_PROTO) : TF_NUM_MODE;
      Inst* okN = B.bin(chk, Op::And, IT_W, B.cmp(chk, Op::Eq, B.bin(chk, Op::And, IT_W, fl, B.cW(chk, (i64)flMask)), B.cW(chk, (i64)TF_NUM_MODE)), inBnd);
      if (isSt) {
        B.condBr(chk, okN, fast, slow, VM_PROB_LIKELY);
        B.st(fast, B.elemPtr(fast, ap, i0), ldN(fast, vR), TC_TBL_NUM);
        B.br(fast, mrg);
        B.call(slow, H.get(HID_SET_TBL_NUM), IT_VOID, {vmArg, tv, kf, ldN(slow, vR)});
        B.br(slow, mrg);
      } else {
        // Also handle numeric element stored in boxArr (e.g., `tree[1]` in binarytrees ItemCheck!)
        Block *boxChk = f->newBlock(nullptr), *boxHit = f->newBlock(nullptr), *boxNum = f->newBlock(nullptr);
        B.condBr(chk, okN, fast, boxChk, ekHint == EK_BOX ? VM_PROB_UNLIKELY : VM_PROB_LIKELY);
        stN(fast, vR, B.ld(fast, B.elemPtr(fast, ap, i0), IT_F64, TC_TBL_NUM));
        B.br(fast, mrg);
        Inst* okB = B.bin(boxChk, Op::And, IT_W, B.cmp(boxChk, Op::Eq, B.bin(boxChk, Op::And, IT_W, fl, B.cW(boxChk, (i64)(TF_NUM_MODE | TF_BOOL_MODE | TF_INT_MODE))), B.cW(boxChk, 0)), inBnd);
        B.condBr(boxChk, okB, boxHit, slow, VM_PROB_LIKELY);
        Inst* raw = B.ld(boxHit, B.elemPtr(boxHit, ap, i0), IT_W, TC_TBL_BOX);
        B.condBr(boxHit, B.isNumVal(boxHit, raw), boxNum, slow, VM_PROB_LIKELY);
        stN(boxNum, vR, B.bitcastF(boxNum, raw));
        B.br(boxNum, mrg);
        stN(slow, vR, B.call(slow, H.get(HID_GET_TBL_NUM), IT_F64, {vmArg, tv, kf}));
        B.br(slow, mrg);
      }
    } else if (valKind == RK_BOOL) {
      // RK_BOOL: compact 1-byte boolArr OR boxArr truthiness (e.g., `if tree[2]` in binarytrees ItemCheck!)
      Inst* ap = B.ldOff(chk, tp, (i64)offsetof(TableHdr, boolArr), IT_W, TC_TBL_HDR);
      Inst* isBoolM = B.cmp(chk, Op::Ne, B.bin(chk, Op::And, IT_W, fl, B.cW(chk, (i64)TF_BOOL_MODE)), B.cW(chk, 0));
      if (isSt) {
        Inst* okA = B.bin(chk, Op::And, IT_W, isBoolM,
                          B.bin(chk, Op::And, IT_W, inBnd, B.cmp(chk, Op::Eq, B.bin(chk, Op::And, IT_W, fl, B.cW(chk, (i64)(TF_HAS_META | TF_PROTO))), B.cW(chk, 0))));
        B.condBr(chk, okA, fast, slow, VM_PROB_LIKELY);
        B.st(fast, B.elemPtr(fast, ap, i0, 0), B.bin(fast, Op::Add, IT_W, ldB(fast, vR), B.cW(fast, 1)), TC_TBL_BOOL, 1);
        B.br(fast, mrg);
        B.call(slow, H.get(HID_SET_TBL_VAL), IT_VOID, {vmArg, tv, kf, B.boxBool(slow, ldB(slow, vR))});
        B.br(slow, mrg);
      } else {
        Block *boxChk = f->newBlock(nullptr), *boxHit = f->newBlock(nullptr), *boxOob = f->newBlock(nullptr), *boxNil = f->newBlock(nullptr);
        B.condBr(chk, B.bin(chk, Op::And, IT_W, isBoolM, inBnd), fast, boxChk, ekHint == EK_BOX ? VM_PROB_UNLIKELY : VM_PROB_LIKELY);
        Inst* bv = B.ld(fast, B.elemPtr(fast, ap, i0, 0), IT_W, TC_TBL_BOOL, 1);
        stB(fast, vR, B.cmp(fast, Op::Eq, bv, B.cW(fast, 2)));
        B.br(fast, mrg);
        Inst* isPlainBox = B.cmp(boxChk, Op::Eq, B.bin(boxChk, Op::And, IT_W, fl, B.cW(boxChk, (i64)(TF_NUM_MODE | TF_BOOL_MODE | TF_INT_MODE | TF_HAS_META))), B.cW(boxChk, 0));
        Block* boxGo = f->newBlock(nullptr);
        B.condBr(boxChk, isPlainBox, boxGo, slow, VM_PROB_LIKELY);
        B.condBr(boxGo, inBnd, boxHit, boxOob);
        stB(boxHit, vR, B.truthy(boxHit, B.ld(boxHit, B.elemPtr(boxHit, ap, i0), IT_W, TC_TBL_BOX)));
        B.br(boxHit, mrg);
        Inst* ex = B.ldOff(boxOob, tp, (i64)offsetof(TableHdr, extra), IT_W, TC_TBL_META);
        B.condBr(boxOob, B.cmp(boxOob, Op::Eq, ex, B.cW(boxOob, 0)), boxNil, slow, VM_PROB_LIKELY);
        stB(boxNil, vR, B.cW(boxNil, 0));
        B.br(boxNil, mrg);
        stB(slow, vR, B.truthy(slow, B.call(slow, H.get(HID_GET_TBL_VAL), IT_W, {vmArg, tv, kf})));
        B.br(slow, mrg);
      }
    } else if (valKind == RK_ANY && !isSt) {
      // Optional number/nil lookup (e.g., memoization table `cache[j]`): fast numArr hit + fast OOB nil!
      Inst* ap = B.ldOff(chk, tp, (i64)offsetof(TableHdr, numArr), IT_W, TC_TBL_HDR);
      Inst* isNumM = B.cmp(chk, Op::Ne, B.bin(chk, Op::And, IT_W, fl, B.cW(chk, (i64)TF_NUM_MODE)), B.cW(chk, 0));
      Block *numGo = f->newBlock(nullptr), *oobChk = f->newBlock(nullptr), *oobNil = f->newBlock(nullptr);
      B.condBr(chk, isNumM, numGo, slow, VM_PROB_LIKELY);
      B.condBr(numGo, inBnd, fast, oobChk);
      stA(fast, vR, B.bitcastW(fast, B.ld(fast, B.elemPtr(fast, ap, i0), IT_F64, TC_TBL_NUM)));
      B.br(fast, mrg);
      Inst* ex = B.ldOff(oobChk, tp, (i64)offsetof(TableHdr, extra), IT_W, TC_TBL_META);
      Inst* noMeta = B.cmp(oobChk, Op::Eq, B.bin(oobChk, Op::And, IT_W, fl, B.cW(oobChk, (i64)TF_HAS_META)), B.cW(oobChk, 0));
      Inst* okNil = B.bin(oobChk, Op::And, IT_W, noMeta, B.cmp(oobChk, Op::Eq, ex, B.cW(oobChk, 0)));
      B.condBr(oobChk, okNil, oobNil, slow, VM_PROB_LIKELY);
      stA(oobNil, vR, B.cW(oobNil, (i64)TAG_NIL));
      B.br(oobNil, mrg);
      stA(slow, vR, B.call(slow, H.get(HID_GET_TBL_VAL), IT_W, {vmArg, tv, kf}));
      B.br(slow, mrg);
    } else {
      // RK_TBL in boxArr
      Inst* ap = B.ldOff(chk, tp, (i64)offsetof(TableHdr, boxArr), IT_W, TC_TBL_HDR);
      u32 flMask = isSt ? (TF_NUM_MODE | TF_BOOL_MODE | TF_INT_MODE | TF_HAS_META | TF_PROTO) : (TF_NUM_MODE | TF_BOOL_MODE | TF_INT_MODE);
      Inst* okA = B.bin(chk, Op::And, IT_W, B.cmp(chk, Op::Eq, B.bin(chk, Op::And, IT_W, fl, B.cW(chk, (i64)flMask)), B.cW(chk, 0)), inBnd);
      B.condBr(chk, okA, fast, slow, VM_PROB_LIKELY);
      Inst* el = B.elemPtr(fast, ap, i0);
      if (isSt) {
        B.st(fast, el, valKind == RK_TBL ? ldT(fast, vR) : B.boxBool(fast, ldB(fast, vR)), TC_TBL_BOX);
        B.br(fast, mrg);
        // Fast 1-element append to boxArr when i0 == arrLen && arrLen < arrCap && no meta/extra!
        Block *appChk = f->newBlock(nullptr), *appFast = f->newBlock(nullptr), *slowCall = f->newBlock(nullptr);
        B.condBr(slow, B.isTag(slow, tv, TAG_TBL), appChk, slowCall, VM_PROB_LIKELY);
        Inst* tp2 = B.payload(appChk, tv);
        Inst* i02 = B.bin(appChk, Op::Sub, IT_W, B.fToI(appChk, kf), B.cW(appChk, 1));
        Inst* ap2 = B.ldOff(appChk, tp2, (i64)offsetof(TableHdr, boxArr), IT_W, TC_TBL_HDR);
        Inst* al2 = B.ldOff(appChk, tp2, (i64)offsetof(TableHdr, arrLen), IT_W, TC_TBL_HDR, 4);
        Inst* ac2 = B.ldOff(appChk, tp2, (i64)offsetof(TableHdr, arrCap), IT_W, TC_TBL_HDR, 4);
        Inst* fl2 = B.ldOff(appChk, tp2, (i64)offsetof(TableHdr, flags), IT_W, TC_TBL_META, 4);
        Inst* ex2 = B.ldOff(appChk, tp2, (i64)offsetof(TableHdr, extra), IT_W, TC_TBL_META);
        Inst* okApp = B.bin(appChk, Op::And, IT_W,
                            B.bin(appChk, Op::And, IT_W, B.cmp(appChk, Op::Ne, ap2, B.cW(appChk, 0)), B.cmp(appChk, Op::Eq, i02, al2)),
                            B.bin(appChk, Op::And, IT_W, B.cmp(appChk, Op::LtS, al2, ac2),
                                  B.bin(appChk, Op::And, IT_W,
                                        B.cmp(appChk, Op::Eq, B.bin(appChk, Op::And, IT_W, fl2, B.cW(appChk, (i64)(TF_HAS_META | TF_NUM_MODE | TF_BOOL_MODE | TF_INT_MODE | TF_PROTO))), B.cW(appChk, 0)),
                                        B.cmp(appChk, Op::Eq, ex2, B.cW(appChk, 0)))));
        B.condBr(appChk, okApp, appFast, slowCall, VM_PROB_LIKELY);
        B.st(appFast, B.elemPtr(appFast, ap2, i02), valKind == RK_TBL ? ldT(appFast, vR) : B.boxBool(appFast, ldB(appFast, vR)), TC_TBL_BOX);
        B.stOff(appFast, tp2, (i64)offsetof(TableHdr, arrLen), B.bin(appFast, Op::Add, IT_W, al2, B.cW(appFast, 1)), TC_TBL_HDR, 4);
        B.br(appFast, mrg);
        B.call(slowCall, H.get(HID_SET_TBL_VAL), IT_VOID, {vmArg, tv, kf, valKind == RK_TBL ? ldT(slowCall, vR) : B.boxBool(slowCall, ldB(slowCall, vR))});
        B.br(slowCall, mrg);
      } else {
        Inst* rv = B.ld(fast, el, IT_W, TC_TBL_BOX);
        if (valKind == RK_TBL) {
          stT(fast, vR, rv);
          B.br(fast, mrg);
          stT(slow, vR, B.call(slow, H.get(HID_GET_TBL_VAL), IT_W, {vmArg, tv, kf}));
          B.br(slow, mrg);
        } else {
          stB(fast, vR, B.truthy(fast, rv));
          B.br(fast, mrg);
          stB(slow, vR, B.truthy(slow, B.call(slow, H.get(HID_GET_TBL_VAL), IT_W, {vmArg, tv, kf})));
          B.br(slow, mrg);
        }
      }
    }
    cur = mrg;
  };

  // Helper: emit straight-line field-burst guard hoisting (nbody `advance`/`energy`!)
  // Groups >= 2 numeric GETFIELD/SETFIELD ops in the same BB, checking each table's shape & read fields ONCE.
  auto tryEmitFieldBurst = [&](Block*& cur, size_t startPc) -> size_t {
    size_t endPc = startPc, nFieldOps = 0;
    struct TblReq {
      u32 tR, shapeId, epoch;
      bool hasMeta = false, hasWrite = false;
    };
    std::vector<TblReq> reqs;
    std::vector<std::pair<u32, u32>> readSlots;  // (reqIdx, slot)
    std::vector<u64> writtenMask;                // bitmask of slots written before read
    auto findOrAddReq = [&](u32 tR, const PropICEntry& e, bool isWr) -> int {
      for (size_t i = 0; i < reqs.size(); i++) {
        if (reqs[i].tR == tR) {
          if (reqs[i].shapeId != e.shapeId || reqs[i].hasMeta != (e.hasMeta != 0))
            return -1;
          reqs[i].hasWrite |= isWr;
          return (int)i;
        }
      }
      reqs.push_back({tR, e.shapeId, e.epoch, e.hasMeta != 0, isWr});
      writtenMask.push_back(0);
      return (int)reqs.size() - 1;
    };
    for (size_t k = startPc; k < fn->code.size(); k++) {
      if (k > startPc && bmap[k])
        break;
      const BC& ib = fn->code[k];
      if (ib.op == OP_GETFIELD && info.getFieldKind[k] == RK_NUM) {
        const PropICEntry& e = fn->propICs[(size_t)ib.c].entries[0];
        int ri = findOrAddReq(ib.b, e, false);
        if (ri < 0)
          break;
        if (e.slot < 64 && !(writtenMask[(size_t)ri] & (1ull << e.slot))) {
          bool seen = false;
          for (auto& p : readSlots)
            seen |= (p.first == (u32)ri && p.second == e.slot);
          if (!seen)
            readSlots.push_back({(u32)ri, e.slot});
        }
        nFieldOps++;
        endPc = k + 1;
      } else if (ib.op == OP_SETFIELD) {
        const PropICEntry& e = fn->propICs[ib.b].entries[0];
        int ri = findOrAddReq(ib.a, e, true);
        if (ri < 0)
          break;
        if (e.slot < 64)
          writtenMask[(size_t)ri] |= (1ull << e.slot);
        nFieldOps++;
        endPc = k + 1;
      } else if (ib.op == OP_LOADK || ib.op == OP_MOVE || (ib.op >= OP_ADD && ib.op <= OP_MOD) || ib.op == OP_NEG || ib.op == OP_INTRIN ||
                 ib.op == OP_GETUPVAL || ib.op == OP_GETGLOBAL) {
        bool clobTbl = false;
        for (const TblReq& tr : reqs)
          clobTbl |= (ib.a == tr.tR);
        if (clobTbl || pureOut[k][ib.a])
          break;
        if (ib.op == OP_GETUPVAL && (fn->upvalDescs[ib.b].mutated || fn->singleClosure != cl))
          break;
        endPc = k + 1;
      } else if (ib.op == OP_CALL) {
        auto it = callAt.find((u32)k);
        if (it == callAt.end() || it->second.intrinId < 0 || it->second.hasFusedMult || it->second.effNargs > 2)
          break;
        bool clobTbl = false;
        for (const TblReq& tr : reqs)
          clobTbl |= (ib.a == tr.tR);
        if (clobTbl || pureOut[k][ib.a])
          break;
        endPc = k + 1;
      } else {
        break;
      }
    }
    if (nFieldOps < 2)
      return startPc;

    Block *slowB = f->newBlock(nullptr), *fastB = f->newBlock(nullptr), *mrgB = f->newBlock(nullptr);
    std::vector<Inst*> slotPtrs(reqs.size(), nullptr);
    for (size_t i = 0; i < reqs.size(); i++) {
      const TblReq& tr = reqs[i];
      Inst* tp = B.guardTbl(cur, ldT(cur, tr.tR), slowB);
      Inst* sid = B.ldOff(cur, tp, (i64)offsetof(TableHdr, shapeId), IT_W, TC_TBL_META, 4);
      Inst* ok = B.cmp(cur, Op::Eq, sid, B.cW(cur, (i64)tr.shapeId));
      if (tr.hasMeta) {
        Inst* ep = B.ld(cur, B.cW(cur, (i64)(uintptr_t)&vm.protoEpoch), IT_W, TC_VM_EPOCH, 4);
        ok = B.bin(cur, Op::And, IT_W, ok, B.cmp(cur, Op::Eq, ep, B.cW(cur, (i64)tr.epoch)));
      }
      B.guard(cur, ok, slowB);
      slotPtrs[i] = B.ldOff(cur, tp, (i64)offsetof(TableHdr, slots), IT_W, TC_TBL_META);
    }
    bool needEpoch = false;
    std::vector<std::pair<u32, u32>> chkSlots;
    for (auto& rs : readSlots)
      if (!vm.shapes[reqs[rs.first].shapeId].hasNonNumSlot)
        needEpoch = true;
      else
        chkSlots.push_back(rs);
    Inst* allNum = B.cW(cur, 1);
    if (needEpoch) {
      Inst* nep = B.ld(cur, B.cW(cur, (i64)(uintptr_t)&vm.numSlotEpoch), IT_W, TC_VM_EPOCH);
      allNum = B.cmp(cur, Op::Eq, nep, B.cW(cur, (i64)vm.numSlotEpoch));
    }
    for (auto& rs : chkSlots) {
      Inst* raw = B.ldOff(cur, slotPtrs[rs.first], (i64)rs.second * 8, IT_W, TC_TBL_SLOT);
      allNum = B.bin(cur, Op::And, IT_W, allNum, B.isNumVal(cur, raw));
    }
    B.condBr(cur, allNum, fastB, slowB, VM_PROB_LIKELY);

    auto emitBurstBody = [&](Block* blk, bool isFast) {
      auto getBN = [&](u32 r) { return ldN(blk, r); };
      for (size_t k = startPc; k < endPc; k++) {
        const BC& ib = fn->code[k];
        if (ib.op == OP_GETGLOBAL)
          continue;
        if (ib.op == OP_GETUPVAL) {
          u64 v = *cl->upvals[ib.b]->loc;
          if (isNum(v))
            stN(blk, ib.a, B.cF(blk, asNum(v)));
          else if (isBool(v))
            stB(blk, ib.a, B.cW(blk, (v & 1) ? 1 : 0));
          else if (isTbl(v))
            stT(blk, ib.a, B.cW(blk, (i64)v));
        } else if (ib.op == OP_LOADK) {
          u64 v = fn->consts[ib.b];
          if (isNum(v))
            stN(blk, ib.a, B.cF(blk, asNum(v)));
          else if (isBool(v))
            stB(blk, ib.a, B.cW(blk, (v & 1) ? 1 : 0));
        } else if (ib.op == OP_MOVE) {
          u8 mk = info.moveKind[k];
          if (mk == RK_NUM)
            stN(blk, ib.a, ldN(blk, ib.b));
          else if (mk == RK_BOOL)
            stB(blk, ib.a, ldB(blk, ib.b));
          else if (mk == RK_TBL)
            stT(blk, ib.a, ldT(blk, ib.b));
        } else if (ib.op == OP_GETFIELD) {
          PropIC* ic = &fn->propICs[(size_t)ib.c];
          if (isFast) {
            size_t ri = 0;
            while (reqs[ri].tR != ib.b)
              ri++;
            stN(blk, ib.a, B.ldOff(blk, slotPtrs[ri], (i64)ic->entries[0].slot * 8, IT_F64, TC_TBL_SLOT));
          } else {
            stN(blk, ib.a, B.call(blk, H.get(HID_GET_FIELD_NUM), IT_F64, {vmArg, ldT(blk, ib.b), B.cW(blk, (i64)(uintptr_t)ic)}));
          }
        } else if (ib.op == OP_SETFIELD) {
          PropIC* ic = &fn->propICs[ib.b];
          if (isFast) {
            size_t ri = 0;
            while (reqs[ri].tR != ib.a)
              ri++;
            B.stOff(blk, slotPtrs[ri], (i64)ic->entries[0].slot * 8, ldN(blk, (u32)ib.c), TC_TBL_SLOT);
          } else {
            B.call(blk, H.get(HID_SET_FIELD_NUM), IT_VOID, {vmArg, ldT(blk, ib.a), B.cW(blk, (i64)(uintptr_t)ic), ldN(blk, (u32)ib.c)});
          }
        } else if (ib.op == OP_CALL) {
          const NumCallSite& cs = callAt.at((u32)k);
          emitIntrinOp(blk, ib.a, cs.intrinId, ldN(blk, ib.a + 1u),
                       intrinArity(cs.intrinId) == 2 ? ldN(blk, ib.a + 2u) : nullptr);
        } else {
          emitMath(blk, k, ib, getBN);
        }
      }
      B.br(blk, mrgB);
    };
    emitBurstBody(fastB, true);
    emitBurstBody(slowB, false);
    cur = mrgB;
    return endPc;
  };

  Block* cur = bmap[0];
  for (size_t pc = 0; pc < fn->code.size(); pc++) {
    if (pc > 0 && bmap[pc]) {
      if (!cur->term())
        B.br(cur, bmap[pc]);
      cur = bmap[pc];
    }
    if (!info.reached[pc] || cur->term())
      continue;
    const BC& bc = fn->code[pc];
    if (bc.op == OP_CLOSE)
      continue;
    if (!coldHoistPc[pc] && ((bc.op == OP_GETFIELD && info.getFieldKind[pc] == RK_NUM) || bc.op == OP_SETFIELD)) {
      size_t nxt = tryEmitFieldBurst(cur, pc);
      if (nxt > pc) {
        pc = nxt - 1;
        continue;
      }
    }
    auto unboxAnyNum = [&](Block*& b, u32 r) -> Inst* {
      Inst* raw = ldA(b, r);
      Block *fast = f->newBlock(nullptr), *slow = f->newBlock(nullptr), *mrg = f->newBlock(nullptr);
      B.condBr(b, B.isNumVal(b, raw), fast, slow, VM_PROB_LIKELY);
      B.st(fast, anyNumTmpSlot, B.bitcastF(fast, raw), TC_FLOAT + 3);
      B.br(fast, mrg);
      B.st(slow, anyNumTmpSlot, B.call(slow, H.get(HID_TO_NUM), IT_F64, {vmArg, raw}), TC_FLOAT + 3);
      B.br(slow, mrg);
      b = mrg;
      return B.ld(b, anyNumTmpSlot, IT_F64, TC_FLOAT + 3);
    };
    auto getN = [&](u32 r) -> Inst* {
      if (r == bc.b && info.bKind[pc] == RK_ANY)
        return unboxAnyNum(cur, r);
      if (r == (u32)bc.c && info.cKind[pc] == RK_ANY)
        return unboxAnyNum(cur, r);
      return ldN(cur, r);
    };
    if (bc.op == OP_GETGLOBAL) {
      if (anyS[bc.a])
        stA(cur, bc.a, B.ld(cur, B.cW(cur, (i64)(uintptr_t)&vm.globalVals[bc.b]), IT_W, TC_VM_STATE));
    } else if (bc.op == OP_LOADK) {
      u64 v = fn->consts[bc.b];
      if (isNum(v))
        if (pureOut[pc][bc.a])
          stI(cur, bc.a, B.cW(cur, (i64)asNum(v)));
        else
          stN(cur, bc.a, B.cF(cur, asNum(v)));
      else if (isBool(v))
        stB(cur, bc.a, B.cW(cur, (v & 1) ? 1 : 0));
      else if (anyS[bc.a])
        stA(cur, bc.a, B.cW(cur, (i64)v));
    } else if (bc.op == OP_MOVE) {
      u8 k = info.moveKind[pc];
      if (k == RK_NUM)
        if (pureOut[pc][bc.a] && pureSt[pc][bc.b])
          stI(cur, bc.a, ldI(cur, bc.b));
        else
          stN(cur, bc.a, ldN(cur, bc.b));
      else if (k == RK_BOOL)
        stB(cur, bc.a, ldB(cur, bc.b));
      else if (k == RK_TBL) {
        stT(cur, bc.a, ldT(cur, bc.b));
        if (privArrS[bc.a]) {
          B.st(cur, privArrS[bc.a], B.cW(cur, 0), TC_INT + 3);
          B.st(cur, privLenS[bc.a], B.cW(cur, 0), TC_INT + 3);
        }
      } else if (k == RK_ANY)
        stA(cur, bc.a, ldA(cur, bc.b));
    } else if (bc.op == OP_GETUPVAL) {
      const UpvalDesc& ud = fn->upvalDescs[bc.b];
      if (!info.allUpvalsRuntime && !ud.mutated && cl && fn->singleClosure == cl) {
        u64 v = *cl->upvals[bc.b]->loc;
        if (isNum(v))
          stN(cur, bc.a, B.cF(cur, asNum(v)));
        else if (isBool(v))
          stB(cur, bc.a, B.cW(cur, (v & 1) ? 1 : 0));
        else if (isTbl(v))
          stT(cur, bc.a, B.cW(cur, (i64)v));
        else if (anyS[bc.a])
          stA(cur, bc.a, B.cW(cur, (i64)v));
      } else if (!info.allUpvalsRuntime && bc.b < info.uvIsGuardedFn.size() && info.uvIsGuardedFn[bc.b]) {
        // Guarded function upvalue (verified on entry); no runtime load needed
      } else {
        stN(cur, bc.a, B.ld(cur, B.upvalLoc(cur, clArg, bc.b), IT_F64, TC_UV_VAL));
      }
    } else if (bc.op == OP_SETUPVAL) {
      B.st(cur, B.upvalLoc(cur, clArg, bc.b), ldN(cur, bc.a), TC_UV_VAL);
    } else if (bc.op == OP_NEWTABLE) {
      flushNumRoots(cur, pc);
      stT(cur, bc.a, B.call(cur, H.get(HID_NEW_TBL), IT_W, {vmArg}));
      if (privArrS[bc.a]) {
        B.st(cur, privArrS[bc.a], B.cW(cur, 0), TC_INT + 3);
        B.st(cur, privLenS[bc.a], B.cW(cur, 0), TC_INT + 3);
      }
    } else if (bc.op == OP_GETTABLE) {
      emitTblAcc(cur, pc, false, info.getTblKind[pc], bc.b, false, 0, (u32)bc.c, bc.a);
    } else if (bc.op == OP_GETI) {
      emitTblAcc(cur, pc, false, info.getTblKind[pc], bc.b, true, bc.c, 0, bc.a);
    } else if (bc.op == OP_SETTABLE) {
      emitTblAcc(cur, pc, true, info.setTblKind[pc], bc.a, false, 0, bc.b, (u32)bc.c);
    } else if (bc.op == OP_SETI) {
      emitTblAcc(cur, pc, true, info.setTblKind[pc], bc.a, true, (i32)bc.b, 0, (u32)bc.c);
    } else if (bc.op == OP_GETFIELD) {
      PropIC* ic = &fn->propICs[(size_t)bc.c];
      if (info.getFieldKind[pc] == RK_ANY) {
        stA(cur, bc.a, B.call(cur, H.get(HID_GET_FIELD), IT_W, {vmArg, ldA(cur, bc.b), B.cW(cur, (i64)(uintptr_t)ic)}));
      } else {
        const PropICEntry& e = ic->entries[0];
        Inst* tv = ldT(cur, bc.b);
        Block *slow = f->newBlock(nullptr), *mrg = f->newBlock(nullptr);
        Inst* tp = B.guardTbl(cur, tv, slow);
        Inst* sid = B.ldOff(cur, tp, (i64)offsetof(TableHdr, shapeId), IT_W, TC_TBL_META, 4);
        B.guard(cur, B.cmp(cur, Op::Eq, sid, B.cW(cur, (i64)e.shapeId)), slow);
        Inst* sl = B.ldOff(cur, tp, (i64)offsetof(TableHdr, slots), IT_W, TC_TBL_META);
        Inst* raw = B.ldOff(cur, sl, (i64)e.slot * 8, IT_W, TC_TBL_SLOT);
        B.guard(cur, B.isNumVal(cur, raw), slow);
        stN(cur, bc.a, B.bitcastF(cur, raw));
        B.br(cur, mrg);
        stN(slow, bc.a, B.call(slow, H.get(HID_GET_FIELD_NUM), IT_F64, {vmArg, tv, B.cW(slow, (i64)(uintptr_t)ic)}));
        B.br(slow, mrg);
        cur = mrg;
      }
    } else if (bc.op == OP_SETFIELD) {
      PropIC* ic = &fn->propICs[bc.b];
      const PropICEntry& e = ic->entries[0];
      Inst *tv = ldT(cur, bc.a), *fv = ldN(cur, (u32)bc.c);
      Block *slow = f->newBlock(nullptr), *mrg = f->newBlock(nullptr);
      Inst* tp = B.guardTbl(cur, tv, slow);
      Inst* sid = B.ldOff(cur, tp, (i64)offsetof(TableHdr, shapeId), IT_W, TC_TBL_META, 4);
      Inst* okS = B.cmp(cur, Op::Eq, sid, B.cW(cur, (i64)e.shapeId));
      if (e.hasMeta) {
        Inst* ep = B.ld(cur, B.cW(cur, (i64)(uintptr_t)&vm.protoEpoch), IT_W, TC_VM_EPOCH, 4);
        okS = B.bin(cur, Op::And, IT_W, okS, B.cmp(cur, Op::Eq, ep, B.cW(cur, (i64)e.epoch)));
      }
      B.guard(cur, okS, slow);
      Inst* sl = B.ldOff(cur, tp, (i64)offsetof(TableHdr, slots), IT_W, TC_TBL_META);
      B.stOff(cur, sl, (i64)e.slot * 8, B.bitcastW(cur, fv), TC_TBL_SLOT);
      B.br(cur, mrg);
      B.call(slow, H.get(HID_SET_FIELD_NUM), IT_VOID, {vmArg, tv, B.cW(slow, (i64)(uintptr_t)ic), fv});
      B.br(slow, mrg);
      cur = mrg;
    } else if (bc.op == OP_LEN) {
      // Inline fast length for tables without metatable or extra overflow
      Inst* tv = ldT(cur, bc.b);
      Block *numB = f->newBlock(nullptr), *boxB = f->newBlock(nullptr), *slow = f->newBlock(nullptr), *mrg = f->newBlock(nullptr);
      Inst* tp = B.guardTbl(cur, tv, slow);
      Inst* fl = B.ldOff(cur, tp, (i64)offsetof(TableHdr, flags), IT_W, TC_TBL_META, 4);
      Inst* ex = B.ldOff(cur, tp, (i64)offsetof(TableHdr, extra), IT_W, TC_TBL_META);
      Inst* okF = B.bin(cur, Op::And, IT_W,
                        B.cmp(cur, Op::Eq, B.bin(cur, Op::And, IT_W, fl, B.cW(cur, (i64)(TF_HAS_META | TF_BOOL_MODE))), B.cW(cur, 0)),
                        B.cmp(cur, Op::Eq, ex, B.cW(cur, 0)));
      B.guard(cur, okF, slow);
      B.condBr(cur, B.cmp(cur, Op::Ne, B.bin(cur, Op::And, IT_W, fl, B.cW(cur, (i64)(TF_NUM_MODE | TF_INT_MODE))), B.cW(cur, 0)), numB, boxB);
      stN(numB, bc.a, B.iToF(numB, B.ldOff(numB, tp, (i64)offsetof(TableHdr, arrLen), IT_W, TC_TBL_HDR, 4)));
      B.br(numB, mrg);
      Inst* bl = B.ldOff(boxB, tp, (i64)offsetof(TableHdr, arrLen), IT_W, TC_TBL_HDR, 4);
      Inst* bp = B.ldOff(boxB, tp, (i64)offsetof(TableHdr, boxArr), IT_W, TC_TBL_HDR);
      B.guard(boxB, B.cmp(boxB, Op::LtS, B.cW(boxB, 0), bl), slow);
      Inst* last = B.ld(boxB, B.elemPtr(boxB, bp, B.bin(boxB, Op::Sub, IT_W, bl, B.cW(boxB, 1))), IT_W, TC_TBL_BOX);
      B.guard(boxB, B.cmp(boxB, Op::Ne, last, B.cW(boxB, (i64)TAG_NIL)), slow);
      stN(boxB, bc.a, B.iToF(boxB, bl));
      B.br(boxB, mrg);
      stN(slow, bc.a, B.call(slow, H.get(HID_LEN_NUM), IT_F64, {vmArg, tv}));
      B.br(slow, mrg);
      cur = mrg;
    } else if ((bc.op == OP_ADD || bc.op == OP_SUB) && pureOut[pc][bc.a] && pureSt[pc][bc.b] && pureSt[pc][(u32)bc.c]) {
      stI(cur, bc.a, B.bin(cur, bc.op == OP_ADD ? Op::Add : Op::Sub, IT_W, ldI(cur, bc.b), ldI(cur, (u32)bc.c)));
    } else if (bc.op == OP_NEG && pureOut[pc][bc.a] && pureSt[pc][bc.b]) {
      stI(cur, bc.a, B.bin(cur, Op::Sub, IT_W, B.cW(cur, 0), ldI(cur, bc.b)));
    } else if (isBinNumOp(bc.op) || isUnNumOp(bc.op) || bc.op == OP_INTRIN) {
      emitMath(cur, pc, bc, getN);
    } else if (bc.op == OP_NOT) {
      stB(cur, bc.a, B.cmp(cur, Op::Eq, ldB(cur, bc.b), B.cW(cur, 0)));
    } else if (bc.op >= OP_EQ && bc.op <= OP_LE) {
      if (pureSt[pc][bc.b] && pureSt[pc][(u32)bc.c]) {
        Op op = bc.op == OP_EQ ? Op::Eq : bc.op == OP_NE ? Op::Ne
                                      : bc.op == OP_LT   ? Op::LtS
                                                         : Op::LeS;
        stB(cur, bc.a, B.cmp(cur, op, ldI(cur, bc.b), ldI(cur, (u32)bc.c)));
      } else {
        Op op = bc.op == OP_EQ ? Op::FEq : bc.op == OP_NE ? Op::FNe
                                       : bc.op == OP_LT   ? Op::FLt
                                                          : Op::FLe;
        stB(cur, bc.a, B.cmp(cur, op, ldN(cur, bc.b), ldN(cur, (u32)bc.c)));
      }
    } else if (bc.op == OP_JMP) {
      B.br(cur, bmap[(size_t)((ptrdiff_t)pc + 1 + bc.c)]);
    } else if (bc.op == OP_JMPF || bc.op == OP_JMPT) {
      Block *t = bmap[(size_t)((ptrdiff_t)pc + 1 + bc.c)], *fl = bmap[pc + 1];
      u8 jk = info.jmpKind[pc];
      if (jk == RK_NUM || jk == RK_TBL)
        B.br(cur, bc.op == OP_JMPT ? t : fl);
      else if (jk == RK_ANY)
        B.condBr(cur, B.truthy(cur, ldA(cur, bc.a)), bc.op == OP_JMPT ? t : fl, bc.op == OP_JMPT ? fl : t);
      else
        B.condBr(cur, ldB(cur, bc.a), bc.op == OP_JMPT ? t : fl, bc.op == OP_JMPT ? fl : t);
    } else if (bc.op == OP_FORPREP) {
      Block* beforeHoist = cur;
      tryHoistFor(cur, pc);
      if (cur == beforeHoist)
        trySpmdFor(cur, pc);
      Inst* cond = (pureSt[pc][bc.a] && pureSt[pc][bc.a + 1] && pureSt[pc][bc.a + 2])
                       ? B.forCondI(cur, ldI(cur, bc.a), ldI(cur, bc.a + 1), ldI(cur, bc.a + 2))
                       : B.forCond(cur, ldN(cur, bc.a), ldN(cur, bc.a + 1), ldN(cur, bc.a + 2));
      B.condBr(cur, cond, bmap[pc + 1], bmap[(size_t)((ptrdiff_t)pc + 1 + bc.c)]);
    } else if (bc.op == OP_FORLOOP) {
      if (pureOut[pc][bc.a] && pureSt[pc][bc.a] && pureSt[pc][bc.a + 2]) {
        Inst* stIv = ldI(cur, bc.a + 2);
        Inst* ivI = B.bin(cur, Op::Add, IT_W, ldI(cur, bc.a), stIv);
        stI(cur, bc.a, ivI);
        Inst* cond = pureSt[pc][bc.a + 1] ? B.forCondI(cur, ivI, ldI(cur, bc.a + 1), stIv)
                                          : B.forCond(cur, ldN(cur, bc.a), ldN(cur, bc.a + 1), ldN(cur, bc.a + 2));
        B.condBr(cur, cond, bmap[(size_t)((ptrdiff_t)pc + 1 + bc.c)], bmap[pc + 1], VM_PROB_LOOP);
      } else {
        Inst *st = ldN(cur, bc.a + 2), *iv = B.bin(cur, Op::FAdd, IT_F64, ldN(cur, bc.a), st);
        stN(cur, bc.a, iv);
        B.condBr(cur, B.forCond(cur, iv, ldN(cur, bc.a + 1), st),
                 bmap[(size_t)((ptrdiff_t)pc + 1 + bc.c)], bmap[pc + 1], VM_PROB_LOOP);
      }
    } else if (bc.op == OP_CALL || bc.op == OP_TAILCALL) {
      const NumCallSite& cs = callAt.at((u32)pc);
      auto emitAnyCallFallback = [&](Block* blk, Inst* callee) {
        flushNumRoots(blk, pc);
        if (bc.b == 0 && cs.retKind == RK_NUM) {
          stN(blk, bc.a, B.call(blk, H.get(HID_CALL_NUM0), IT_F64, {vmArg, callee}));
          return;
        }
        for (u32 k = 0; k < bc.b; k++) {
          u8 ak = cs.argKinds[k];
          Inst* av = ak == RK_NUM    ? B.bitcastW(blk, ldN(blk, bc.a + 1u + k))
                     : ak == RK_TBL  ? ldT(blk, bc.a + 1u + k)
                     : ak == RK_BOOL ? B.boxBool(blk, ldB(blk, bc.a + 1u + k))
                                     : ldA(blk, bc.a + 1u + k);
          B.stOff(blk, retBufSlot, (i64)k * 8, av, TC_INT + 3);
        }
        CallIC* ic = &fn->callICs[(size_t)bc.c];
        if (cs.retKind == RK_NUM && !ic->hasMultArg) {
          stN(blk, bc.a, B.call(blk, H.get(HID_CALL_NUM), IT_F64, {vmArg, callee, retBufSlot, B.cW(blk, bc.b), B.cW(blk, (i64)(uintptr_t)ic)}));
        } else {
          Inst* rv = B.call(blk, H.get(ic->hasMultArg ? HID_CALL_MULT : HID_CALL), IT_W,
                            {vmArg, callee, retBufSlot, B.cW(blk, bc.b), B.cW(blk, (i64)(uintptr_t)ic)});
          if (cs.retKind == RK_ANY)
            stA(blk, bc.a, rv);
        }
      };
      if (cs.anyCall && cs.specProto && numIdx.count(cs.specProto) && !coldHoistPc[pc]) {
        // Speculative direct call to a numeric closure (e.g., inlining `rand()` into `bench_mc`!)
        LuaProto* sp = cs.specProto;
        const NumInfo& si = allInfo.at(sp);
        Inst* callee = ldA(cur, bc.a);
        Block *slow = f->newBlock(nullptr), *mrg = f->newBlock(nullptr);
        B.guard(cur, B.isTag(cur, callee, TAG_FUNC), slow);
        Inst* clp = B.payload(cur, callee);
        Inst* pr = B.ldOff(cur, clp, (i64)offsetof(LuaClosure, proto), IT_W, TC_CL_META);
        B.guard(cur, B.cmp(cur, Op::Eq, pr, B.cW(cur, (i64)(uintptr_t)sp)), slow);
        if (!sp->upvalDescs.empty()) {
          Inst* allOk = B.cW(cur, 1);
          for (size_t u = 0; u < sp->upvalDescs.size(); u++)
            allOk = B.bin(cur, Op::And, IT_W, allOk, B.isNumVal(cur, B.ld(cur, B.upvalLoc(cur, clp, (u32)u), IT_W, TC_UV_VAL)));
          B.guard(cur, allOk, slow);
        }
        if (si.hasAnyCall)
          flushNumRoots(cur, pc);
        std::vector<Inst*> ca = {vmArg, clp};
        for (u32 k = 0; k < sp->nparams; k++)
          ca.push_back(si.paramKind[k] == RK_NUM ? ldN(cur, bc.a + 1u + k) : ldT(cur, bc.a + 1u + k));
        Inst* call = f->emitEnd(cur, Op::Call, IT_F64);
        call->imm = numIdx.at(sp);
        for (Inst* a : ca)
          addArg(call, a);
        if (cs.retKind == RK_NUM)
          stN(cur, bc.a, call);
        B.br(cur, mrg);
        emitAnyCallFallback(slow, callee);
        B.br(slow, mrg);
        cur = mrg;
      } else if (cs.anyCall) {
        emitAnyCallFallback(cur, ldA(cur, bc.a));
      } else if (cs.intrinId >= 0) {
        auto argR = [&](u32 k) -> u32 { return (cs.hasFusedMult && k == bc.b) ? cs.fusedArgReg : (bc.a + 1u + k); };
        if ((cs.intrinId == IN_BIT_BAND || cs.intrinId == IN_BIT_BOR || cs.intrinId == IN_BIT_BXOR) && cs.effNargs > 2) {
          emitIntrinOp(cur, bc.a, cs.intrinId, ldN(cur, argR(0)), ldN(cur, argR(1)));
          for (u32 k = 2; k < cs.effNargs; k++)
            emitIntrinOp(cur, bc.a, cs.intrinId, ldN(cur, bc.a), ldN(cur, argR(k)));
        } else {
          emitIntrinOp(cur, bc.a, cs.intrinId, ldN(cur, argR(0)),
                       intrinArity(cs.intrinId) == 2 ? ldN(cur, argR(1)) : nullptr);
        }
        if (cs.isTail)
          emitNumRet(cur, ldN(cur, bc.a));
      } else {
        auto argR = [&](u32 k) -> u32 { return (cs.hasFusedMult && k == bc.b) ? cs.fusedArgReg : (bc.a + 1u + k); };
        LuaProto* ce = cs.calleeCl->proto;
        const NumInfo& ci = allInfo.at(ce);
        if (cs.isTail && ce == fn) {
          // Self tail-call elimination: evaluate all new arguments, rebind param slots, loop to entry
          std::vector<Inst*> newArgs;
          for (u32 k = 0; k < ce->nparams; k++)
            newArgs.push_back(ci.paramKind[k] == RK_NUM ? ldN(cur, argR(k)) : ldT(cur, argR(k)));
          for (u32 k = 0; k < ce->nparams; k++)
            if (ci.paramKind[k] == RK_NUM)
              stN(cur, k, newArgs[k]);
            else
              stT(cur, k, newArgs[k]);
          B.br(cur, bmap[0]);
        } else {
          std::vector<Inst*> ca = {vmArg, B.cW(cur, (i64)(uintptr_t)cs.calleeCl)};
          for (u32 k = 0; k < ce->nparams; k++)
            ca.push_back(ci.paramKind[k] == RK_NUM ? ldN(cur, argR(k)) : ldT(cur, argR(k)));
          Inst* call = f->emitEnd(cur, Op::Call, IT_F64);
          call->imm = numIdx.at(ce);
          for (Inst* a : ca)
            addArg(call, a);
          if (cs.isTail)
            emitNumRet(cur, call);
          else
            stN(cur, bc.a, call);
        }
      }
    } else if (bc.op == OP_RET) {
      if (bc.b == MULTRET) {
        u32 pref = (u32)bc.c;
        u32 tot = pref + 1u;
        u32 lastR = fn->code[pc - 1].a;
        if (tot == 1) {
          emitNumRet(cur, ldN(cur, lastR));
        } else {
          for (u32 k = 0; k < pref; k++)
            B.stOff(cur, retBufSlot, (i64)k * 8, B.bitcastW(cur, ldN(cur, bc.a + k)), TC_INT + 3);
          B.stOff(cur, retBufSlot, (i64)pref * 8, B.bitcastW(cur, ldN(cur, lastR)), TC_INT + 3);
          B.call(cur, H.get(HID_STORE_RETS), IT_VOID, {vmArg, retBufSlot, B.cW(cur, tot)});
          emitNumRet(cur, ldN(cur, bc.a));
        }
      } else if (bc.b == 0) {
        emitNumRet(cur, B.cF(cur, 0.0));
      } else if (bc.b == 1) {
        emitNumRet(cur, ldN(cur, bc.a));
      } else {
        for (u16 k = 0; k < bc.b; k++)
          B.stOff(cur, retBufSlot, (i64)k * 8, B.bitcastW(cur, ldN(cur, bc.a + k)), TC_INT + 3);
        B.call(cur, H.get(HID_STORE_RETS), IT_VOID, {vmArg, retBufSlot, B.cW(cur, bc.b)});
        emitNumRet(cur, ldN(cur, bc.a));
      }
    }
  }
  if (!cur->term())
    emitNumRet(cur, B.cF(cur, 0.0));
  for (Block* bb : bmap)
    if (bb && !bb->term())
      emitNumRet(bb, B.cF(bb, 0.0));
}

static void emitNumericWrapperGuards(VM& vm, IRBuilder& B, Block*& cur, Block* fb, Inst* clA, LuaClosure* cl,
                                     const NumInfo& info, const std::unordered_map<LuaProto*, NumInfo>& allInfo) {
  B.guard(cur, B.cmp(cur, Op::Eq, B.ld(cur, B.cW(cur, (i64)(uintptr_t)&vm.anyArithMeta), IT_W, TC_VM_EPOCH, 1), B.cW(cur, 0)), fb);
  if (info.needsSingleCl)
    B.guard(cur, B.cmp(cur, Op::Eq, clA, B.cW(cur, (i64)(uintptr_t)cl)), fb);
  std::unordered_map<u32, u64> gg;
  for (auto& kv : allInfo)
    for (auto& g : kv.second.gGuards)
      gg[g.first] = g.second;
  for (auto& g : gg)
    B.guard(cur, B.cmp(cur, Op::Eq, B.ld(cur, B.cW(cur, (i64)(uintptr_t)&vm.globalVals[g.first]), IT_W, TC_VM_STATE), B.cW(cur, (i64)g.second)), fb);
  std::unordered_map<Upval*, u64> ug;
  for (auto& kv : allInfo)
    for (auto& g : kv.second.uvGuards)
      ug[g.first] = g.second;
  for (auto& g : ug) {
    Inst* loc = B.ldOff(cur, B.cW(cur, (i64)(uintptr_t)g.first), (i64)offsetof(Upval, loc), IT_W, TC_UV_LOC);
    B.guard(cur, B.cmp(cur, Op::Eq, B.ld(cur, loc, IT_W, TC_UV_VAL), B.cW(cur, (i64)g.second)), fb);
  }
}

static std::unordered_map<LuaProto*, u32> emitNumericBatch(
    VM& vm, IRModule& M, LuaProto* root, LuaClosure* rootCl,
    const std::unordered_map<LuaProto*, NumInfo>& allInfo,
    const std::unordered_map<LuaProto*, std::vector<NumCallSite>>& allCalls,
    const char* namePrefix, HostDecls& H) {
  std::unordered_map<LuaProto*, LuaClosure*> protoCl;
  protoCl[root] = rootCl;
  for (auto& kv : allCalls)
    for (const NumCallSite& cs : kv.second)
      if (cs.calleeCl)
        protoCl[cs.calleeCl->proto] = cs.calleeCl;

  std::unordered_map<LuaProto*, u32> numIdx;
  std::vector<LuaProto*> batch;
  for (auto& kv : allInfo)
    batch.push_back(kv.first);
  for (size_t i = 0; i < batch.size(); i++) {
    LuaProto* fn = batch[i];
    std::string nm = std::string(namePrefix) + std::to_string(i);
    IRFunc* nf = vmAddIRFunc(M, nm.c_str(), IT_F64, {IT_W, IT_W}, false);
    const NumInfo& ni = allInfo.at(fn);
    for (u32 p = 0; p < fn->nparams; p++)
      nf->paramTy.push(ni.paramKind[p] == RK_NUM ? IT_F64 : IT_W);
    nf->nparams = nf->paramTy.n;
    nf->nothrow = true;
    numIdx[fn] = nf->index;
  }
  for (LuaProto* fn : batch) {
    LuaClosure* fcl = protoCl.count(fn) ? protoCl[fn] : fn->singleClosure;
    emitNumericFunc(vm, M.funcs[numIdx[fn]], fn, fcl, allInfo.at(fn), allCalls.at(fn), allInfo, numIdx, H);
  }
  return numIdx;
}

static void emitNumericWrapper(VM& vm, IRFunc* f, LuaProto* fn, LuaClosure* cl, const NumInfo& info,
                               const std::unordered_map<LuaProto*, NumInfo>& allInfo, u32 numIdx, HostDecls& H) {
  IRBuilder B{f};
  Block *cur = f->newBlock(nullptr), *fb = f->newBlock(nullptr);
  Inst *vmA = B.arg(cur, 0, IT_W), *clA = B.arg(cur, 1, IT_W), *argsP = B.arg(cur, 2, IT_W), *nargs = B.arg(cur, 3, IT_W);
  B.ret(fb, B.call(fb, H.get(HID_CALL_INTERP), IT_W, {vmA, clA, argsP, nargs}));

  emitNumericWrapperGuards(vm, B, cur, fb, clA, cl, info, allInfo);
  if (fn->nparams)
    B.guard(cur, B.cmp(cur, Op::LeU, B.cW(cur, fn->nparams), nargs), fb);
  for (size_t u = 0; u < fn->upvalDescs.size(); u++)
    if ((info.allUpvalsRuntime || fn->upvalDescs[u].mutated || !cl || fn->singleClosure != cl) &&
        !(u < info.uvIsGuardedFn.size() && info.uvIsGuardedFn[u]))
      B.guard(cur, B.isNumVal(cur, B.ld(cur, B.upvalLoc(cur, clA, (u32)u), IT_W, TC_UV_VAL)), fb);
  std::vector<Inst*> ca = {vmA, clA};
  for (u32 p = 0; p < fn->nparams; p++) {
    Inst* raw = B.ldOff(cur, argsP, (i64)p * 8, IT_W, TC_INT + 3);
    if (info.paramKind[p] == RK_NUM) {
      B.guard(cur, B.isNumVal(cur, raw), fb);
      ca.push_back(B.bitcastF(cur, raw));
    } else {
      B.guard(cur, B.isTag(cur, raw, TAG_TBL), fb);
      ca.push_back(raw);
    }
  }
  Inst* call = f->emitEnd(cur, Op::Call, IT_F64);
  call->imm = numIdx;
  for (Inst* a : ca)
    addArg(call, a);
  if (info.retIsVoid) {
    B.st(cur, B.cW(cur, (i64)(uintptr_t)&vm.nret), B.cW(cur, 0), TC_VM_STATE, 4);
    B.ret(cur, B.cW(cur, (i64)TAG_NIL));
  } else if (info.hasMultiRet) {
    B.ret(cur, B.bitcastW(cur, call));
  } else {
    B.st(cur, B.cW(cur, (i64)(uintptr_t)&vm.nret), B.cW(cur, 1), TC_VM_STATE, 4);
    B.ret(cur, B.bitcastW(cur, call));
  }
}

// ── General Fast SSA Emitter (ICs, Batch Inlining, NaN-Box Fast Paths, GC) ─
struct BatchEntry {
  LuaProto* proto = nullptr;
  u32 fastIdx = 0;  // internal fast IRFunc index
  bool fixedArity = false;
  bool fastCanGC = true;
  bool needsNret = true;
  bool hasOsrParam = false;
};

// Compute live registers right before each PC for minimal GC shadow-root flushing.
static std::vector<std::vector<u32>> computeLiveRegs(const LuaProto* fn, bool liveInOnly) {
  size_t nc = fn->code.size();
  u32 n = fn->nregs;
  std::vector<std::vector<u8>> in(nc + 1, std::vector<u8>(n, 0)), out(nc + 1, std::vector<u8>(n, 0));
  auto use = [](std::vector<u8>& v, u32 r) {
    if (r < v.size())
      v[r] = 1;
  };
  auto def = [](std::vector<u8>& v, u32 r) {
    if (r < v.size())
      v[r] = 0;
  };
  for (bool chg = true; chg;) {
    chg = false;
    for (size_t pc = nc; pc-- > 0;) {
      const BC& bc = fn->code[pc];
      std::vector<u8> nout(n, 0);
      auto addSucc = [&](size_t s) {
        if (s < nc)
          for (u32 r = 0; r < n; r++)
            nout[r] |= in[s][r];
      };
      if (bc.op == OP_JMP)
        addSucc((size_t)((ptrdiff_t)pc + 1 + bc.c));
      else if (bc.op == OP_JMPF || bc.op == OP_JMPT || bc.op == OP_FORPREP || bc.op == OP_FORLOOP || bc.op == OP_TFORLOOP) {
        addSucc((size_t)((ptrdiff_t)pc + 1 + bc.c));
        addSucc(pc + 1);
      } else if (bc.op != OP_RET && bc.op != OP_TAILCALL)
        addSucc(pc + 1);

      std::vector<u8> nin = nout;
      switch (bc.op) {
      case OP_LOADK:
      case OP_GETGLOBAL:
      case OP_GETUPVAL:
      case OP_GETENV:
      case OP_NEWTABLE:
      case OP_CLOSURE:
        def(nin, bc.a);
        break;
      case OP_NEWARR:
        def(nin, bc.a);
        for (u32 k = 0; k < bc.b; k++)
          use(nin, (u32)bc.c + k);
        break;
      case OP_MOVE:
      case OP_LEN:
      case OP_NEG:
      case OP_BNOT:
      case OP_NOT:
      case OP_GETI:
      case OP_GETFIELD:
        def(nin, bc.a);
        use(nin, bc.b);
        break;
      case OP_SETGLOBAL:
      case OP_SETUPVAL:
      case OP_JMPF:
      case OP_JMPT:
      case OP_TBC:
        use(nin, bc.a);
        break;
      case OP_SELF:
        def(nin, bc.a);
        def(nin, bc.a + 1u);
        use(nin, bc.b);
        break;
      case OP_GETTABLE:
      case OP_ADD:
      case OP_SUB:
      case OP_MUL:
      case OP_DIV:
      case OP_IDIV:
      case OP_MOD:
      case OP_POW:
      case OP_BAND:
      case OP_BOR:
      case OP_BXOR:
      case OP_SHL:
      case OP_SHR:
      case OP_CONCAT:
      case OP_EQ:
      case OP_NE:
      case OP_LT:
      case OP_LE:
        def(nin, bc.a);
        use(nin, bc.b);
        use(nin, (u32)bc.c);
        break;
      case OP_SETTABLE:
        use(nin, bc.a);
        use(nin, bc.b);
        use(nin, (u32)bc.c);
        break;
      case OP_SETI:
      case OP_SETFIELD:
        use(nin, bc.a);
        use(nin, (u32)bc.c);
        break;
      case OP_SETLIST:
        use(nin, bc.a);
        break;
      case OP_FORPREP:
      case OP_FORLOOP:
        use(nin, bc.a);
        use(nin, bc.a + 1u);
        use(nin, bc.a + 2u);
        break;
      case OP_TFORLOOP:
        for (u32 k = 0; k < bc.b; k++)
          def(nin, bc.a + 3u + k);
        use(nin, bc.a);
        use(nin, bc.a + 1u);
        use(nin, bc.a + 2u);
        break;
      case OP_CALL: {
        const CallIC& ic = fn->callICs[(size_t)bc.c];
        u32 nw = ic.nwant == MULTRET ? 0 : ic.nwant;
        for (u32 k = 0; k < nw; k++)
          def(nin, bc.a + k);
        use(nin, bc.a);
        for (u32 k = 0; k < bc.b; k++)
          use(nin, bc.a + 1u + k);
        break;
      }
      case OP_TAILCALL:
        use(nin, bc.a);
        for (u32 k = 0; k < bc.b; k++)
          use(nin, bc.a + 1u + k);
        break;
      case OP_VARARG:
        if (bc.b != MULTRET)
          for (u32 k = 0; k < bc.b; k++)
            def(nin, bc.a + k);
        break;
      case OP_INTRIN:
        def(nin, bc.a);
        use(nin, bc.b);
        if (intrinArity(bc.c) == 2)
          use(nin, bc.b + 1u);
        break;
      case OP_RET:
        if (bc.b == MULTRET)
          for (u32 k = 0; k < (u32)bc.c; k++)
            use(nin, bc.a + k);
        else
          for (u32 k = 0; k < bc.b; k++)
            use(nin, bc.a + k);
        break;
      default: break;
      }
      if (nin != in[pc] || nout != out[pc]) {
        in[pc] = std::move(nin);
        out[pc] = std::move(nout);
        chg = true;
      }
    }
  }
  // At a safepoint PC, live registers across the call are `out[pc]` (plus operands passed in,
  // which are also in `in[pc]`!). Flushing `in[pc]` keeps both operands AND post-call values rooted!
  std::vector<std::vector<u32>> res(nc);
  for (size_t pc = 0; pc < nc; pc++)
    for (u32 r = 0; r < n; r++)
      if (in[pc][r] || (!liveInOnly && out[pc][r]))
        res[pc].push_back(r);
  return res;
}

static void emitGeneralFunc(VM& vm, IRFunc* f, LuaProto* fn, bool fixedArity, bool fastCanGC, bool needsNret,
                            i32 osrHeadPc, const std::unordered_map<LuaProto*, BatchEntry>& batchMap,
                            const std::unordered_map<LuaProto*, u32>& extJitSyms,
                            HostDecls& H) {
  IRBuilder B{f};
  Block* entry = f->newBlock(nullptr);
  Inst* vmA = B.arg(entry, 0, IT_W);
  Inst* clA = B.arg(entry, 1, IT_W);
  Inst* argsP = fixedArity ? nullptr : B.arg(entry, 2, IT_W);
  Inst* nargs = fixedArity ? nullptr : B.arg(entry, 3, IT_W);
  std::vector<Inst*> pArgs(fixedArity ? fn->nparams : 0, nullptr);
  if (fixedArity)
    for (u32 p = 0; p < fn->nparams; p++)
      pArgs[p] = B.arg(entry, 2 + p, IT_W);
  Inst* osrR = (fixedArity && osrHeadPc >= 0) ? B.arg(entry, 2 + fn->nparams, IT_W) : nullptr;

  u32 maxBuf = 4;
  bool hasSafepoint = false;
  for (const BC& bc : fn->code) {
    if (bc.op == OP_CALL || bc.op == OP_TAILCALL) {
      if (bc.b > maxBuf)
        maxBuf = bc.b;
      u16 nw = fn->callICs[(size_t)bc.c].nwant;
      if (nw != MULTRET && nw > maxBuf)
        maxBuf = nw;
      hasSafepoint = true;
    } else if (bc.op == OP_NEWARR) {
      if ((u32)bc.c > maxBuf)
        maxBuf = (u32)bc.c;
      hasSafepoint = true;
    } else if (bc.op == OP_TFORLOOP) {
      if ((u32)(bc.b + 4) > maxBuf)
        maxBuf = (u32)(bc.b + 4);
      hasSafepoint = true;
    } else if (bc.op == OP_NEWTABLE || bc.op == OP_CLOSURE ||
               bc.op == OP_CONCAT || bc.op == OP_SETLIST ||
               bc.op == OP_TBC || (fn->hasTBC && bc.op == OP_CLOSE)) {
      hasSafepoint = true;
    } else if (bc.op == OP_RET && bc.b != MULTRET && bc.b > maxBuf) {
      maxBuf = bc.b;
    } else if (bc.op == OP_RET && bc.b == MULTRET && (u32)bc.c > maxBuf) {
      maxBuf = (u32)bc.c;
    } else if (bc.op == OP_VARARG && bc.b != MULTRET && bc.b > maxBuf) {
      maxBuf = bc.b;
    }
  }
  Inst* callBuf = B.slot(entry, maxBuf * 8);
  Inst* cNil = B.cW(entry, (i64)TAG_NIL);
  std::vector<std::vector<u32>> liveAt, liveInAt;
  if (fn->nregs > 0) {
    liveAt = computeLiveRegs(fn);
    liveInAt = computeLiveRegs(fn, true);
  }
  bool useDeopt = fixedArity && !fn->isVararg && !fn->hasTBC && fn->deoptCount < 4;
  Inst* tbcMark = fn->hasTBC ? B.call(entry, H.get(HID_TBC_MARK), IT_W, {vmA}) : nullptr;
  Inst* deoptPcSlot = useDeopt ? B.slot(entry) : nullptr;
  Inst* deoptBuf = useDeopt ? B.slot(entry, std::max(1u, fn->nregs) * 8) : nullptr;
  Block* deoptBB = nullptr;
  std::vector<Block*> deoptStub(fn->code.size(), nullptr);
  if (deoptPcSlot)
    B.st(entry, deoptPcSlot, B.cW(entry, 0), TC_INT + 3);

  // GC shadow frame: pushed on entry ONLY when the fast path can trigger GC;
  // for non-allocating fast paths (`!fastCanGC`), zero GC work on the hot path
  // and a local VmGcFrame is pushed/popped only inside cold slow-path fallbacks!
  Inst *gcFrameSlot = nullptr, *rootBufSlot = nullptr, *savedGcPrev = nullptr;
  Inst *coldGcFrame = nullptr, *coldRootBuf = nullptr;
  if (fastCanGC && hasSafepoint && fn->nregs > 0) {
    gcFrameSlot = B.slot(entry, (u32)sizeof(VmGcFrame));
    rootBufSlot = B.slot(entry, fn->nregs * 8);
    Inst* gcTopAddr = B.cW(entry, (i64)(uintptr_t)&vm.gcTop);
    savedGcPrev = B.ld(entry, gcTopAddr, IT_W, TC_VM_STATE);
    B.stOff(entry, gcFrameSlot, (i64)offsetof(VmGcFrame, prev), savedGcPrev, TC_INT + 3);
    B.stOff(entry, gcFrameSlot, (i64)offsetof(VmGcFrame, slots), rootBufSlot, TC_INT + 3);
    B.stOff(entry, gcFrameSlot, (i64)offsetof(VmGcFrame, count), B.cW(entry, 0), TC_INT + 3);
    B.st(entry, gcTopAddr, gcFrameSlot, TC_VM_STATE);
  } else if (!fastCanGC && fn->nregs > 0) {
    coldGcFrame = B.slot(entry, (u32)sizeof(VmGcFrame));
    coldRootBuf = B.slot(entry, fn->nregs * 8);
  }

  std::vector<Inst*> slots(fn->nregs);
  for (u32 r = 0; r < fn->nregs; r++) {
    slots[r] = B.slot(entry);
    B.st(entry, slots[r], cNil, TC_INT + 3);
  }
  auto bmap = buildBlocks(f, fn->code);
  Block* cur = entry;
  if (osrR) {
    Block *osrB = f->newBlock(nullptr), *normB = f->newBlock(nullptr);
    B.condBr(cur, B.cmp(cur, Op::Ne, osrR, B.cW(cur, 0)), osrB, normB, VM_PROB_UNLIKELY);
    for (u32 r = 0; r < fn->nregs; r++)
      B.st(osrB, slots[r], B.ldOff(osrB, osrR, (i64)r * 8, IT_W, TC_INT + 3), TC_INT + 3);
    B.br(osrB, bmap[(size_t)osrHeadPc]);
    cur = normB;
  }
  if (fixedArity) {
    for (u32 p = 0; p < fn->nparams; p++)
      B.st(cur, slots[p], pArgs[p], TC_INT + 3);
  } else {
    for (u32 p = 0; p < fn->nparams; p++) {
      Block *lb = f->newBlock(nullptr), *nb = f->newBlock(nullptr);
      B.condBr(cur, B.cmp(cur, Op::LtU, B.cW(cur, p), nargs), lb, nb, VM_PROB_LIKELY);
      B.st(lb, slots[p], B.ldOff(lb, argsP, (i64)p * 8, IT_W, TC_INT + 3), TC_INT + 3);
      B.br(lb, nb);
      cur = nb;
    }
  }
  B.br(cur, bmap[0]);

  struct KnownTbl {
    u32 shapeId = 0;
    Inst* ptr = nullptr;
    Inst* slots = nullptr;
  };
  struct KnownState {
    std::vector<KnownTbl> tbl;
    std::vector<u8> num;
    std::vector<u8> prim;
    u32 protoEpoch = 0;
    bool valid = false;
  };
  std::vector<KnownTbl> knownTbl(fn->nregs);
  std::vector<u8> knownNum(fn->nregs, 0), knownPrim(fn->nregs, 0);
  u32 bbProtoEpoch = 0;
  std::vector<u32> bbPreds(fn->code.size(), 0);
  if (fn->code.size() > 0)
    bbPreds[0]++;
  if (osrHeadPc >= 0 && (size_t)osrHeadPc < fn->code.size())
    bbPreds[(size_t)osrHeadPc]++;
  for (size_t k = 0; k < fn->code.size(); k++) {
    const BC& kb = fn->code[k];
    if (kb.op == OP_JMP) {
      size_t t = (size_t)((ptrdiff_t)k + 1 + kb.c);
      if (t < fn->code.size())
        bbPreds[t]++;
    } else if (kb.op == OP_JMPF || kb.op == OP_JMPT || kb.op == OP_FORPREP || kb.op == OP_FORLOOP || kb.op == OP_TFORLOOP) {
      size_t t = (size_t)((ptrdiff_t)k + 1 + kb.c);
      if (t < fn->code.size())
        bbPreds[t]++;
      if (k + 1 < fn->code.size())
        bbPreds[k + 1]++;
    } else if (kb.op != OP_RET && kb.op != OP_TAILCALL) {
      if (k + 1 < fn->code.size())
        bbPreds[k + 1]++;
    }
  }
  std::vector<KnownState> savedKnown(fn->code.size());
  auto clearKnown = [&]() {
    for (auto& k : knownTbl)
      k = {};
    bbProtoEpoch = 0;
  };
  auto clearAllKnown = [&]() {
    clearKnown();
    std::fill(knownNum.begin(), knownNum.end(), 0);
    std::fill(knownPrim.begin(), knownPrim.end(), 0);
  };
  auto saveKnownTo = [&](size_t fromPc, size_t toPc) {
    if (toPc > fromPc && toPc < fn->code.size() && bbPreds[toPc] == 1 && !savedKnown[toPc].valid)
      savedKnown[toPc] = {knownTbl, knownNum, knownPrim, bbProtoEpoch, true};
  };

  auto ld = [&](Block* b, u32 r) { return B.ld(b, slots[r], IT_W, TC_INT + 3); };
  auto st = [&](Block* b, u32 r, Inst* v) {
    knownTbl[r] = {};
    knownNum[r] = 0;
    knownPrim[r] = 0;
    B.st(b, slots[r], v, TC_INT + 3);
  };
  // Per-site deopt stub: materializes ONLY liveInAt[dpc] into deoptBuf before jumping to deoptBB,
  // avoiding whole-function Phi webs across all deopt sites.
  auto getDeopt = [&](size_t dpc) -> Block* {
    if (!deoptBB)
      deoptBB = f->newBlock(nullptr);
    if (deoptStub[dpc])
      return deoptStub[dpc];
    Block* d = f->newBlock(nullptr);
    std::vector<u8> isLive(fn->nregs, 0);
    if (dpc < liveInAt.size())
      for (u32 r : liveInAt[dpc])
        isLive[r] = 1;
    for (u32 r = 0; r < fn->nregs; r++)
      B.stOff(d, deoptBuf, (i64)r * 8, isLive[r] ? ld(d, r) : cNil, TC_INT + 3);
    B.st(d, deoptPcSlot, B.cW(d, (i64)dpc), TC_INT + 3);
    B.br(d, deoptBB);
    deoptStub[dpc] = d;
    return d;
  };
  auto flushRoots = [&](Block* b, size_t pc) {
    if (!gcFrameSlot)
      return;
    const auto& lr = liveAt[pc];
    u32 idx = 0;
    for (u32 r : lr) {
      if (knownPrim[r])
        continue;
      B.stOff(b, rootBufSlot, (i64)(idx++) * 8, ld(b, r), TC_INT + 3);
    }
    B.stOff(b, gcFrameSlot, (i64)offsetof(VmGcFrame, count), B.cW(b, idx), TC_INT + 3);
  };
  auto coldPushRoots = [&](Block* b, size_t pc) -> Inst* {
    if (!coldGcFrame)
      return nullptr;
    const auto& lr = liveAt[pc];
    if (lr.empty())
      return nullptr;
    for (size_t i = 0; i < lr.size(); i++)
      B.stOff(b, coldRootBuf, (i64)i * 8, ld(b, lr[i]), TC_INT + 3);
    return B.call(b, H.get(HID_PUSH_GC), IT_W, {vmA, coldGcFrame, coldRootBuf, B.cW(b, (i64)lr.size())});
  };
  auto coldPopRoots = [&](Block* b, Inst* prev) {
    if (prev)
      B.st(b, B.cW(b, (i64)(uintptr_t)&vm.gcTop), prev, TC_VM_STATE);
  };
  auto emitRetVal = [&](Block* b, Inst* val) {
    if (gcFrameSlot)
      B.st(b, B.cW(b, (i64)(uintptr_t)&vm.gcTop), savedGcPrev, TC_VM_STATE);
    B.ret(b, val);
  };

  auto emitGetFieldIC = [&](Block*& b, size_t pc, u32 objReg, PropIC* ic, u32 dstReg) {
    Inst* obj = ld(b, objReg);
    if (ic->mega || ic->count == 0) {
      if (useDeopt && !ic->mega) {
        B.br(b, getDeopt(pc));
        return;
      }
      flushRoots(b, pc);
      Inst* prevG = coldPushRoots(b, pc);
      st(b, dstReg, B.call(b, H.get(HID_GET_FIELD), IT_W, {vmA, obj, B.cW(b, (i64)(uintptr_t)ic)}));
      coldPopRoots(b, prevG);
      clearKnown();
      return;
    }
    if (useDeopt && ic->count == 1) {
      const PropICEntry& e = ic->entries[0];
      if (knownTbl[objReg].shapeId == e.shapeId && (!e.hasMeta || bbProtoEpoch == e.epoch)) {
        if (e.kind == PK_OWN) {
          if (!knownTbl[objReg].slots)
            knownTbl[objReg].slots = B.ldOff(b, knownTbl[objReg].ptr, (i64)offsetof(TableHdr, slots), IT_W, TC_TBL_META);
          st(b, dstReg, B.ldOff(b, knownTbl[objReg].slots, (i64)e.slot * 8, IT_W, TC_TBL_SLOT));
        } else {
          st(b, dstReg, B.cW(b, (i64)e.cachedVal));
        }
        return;
      }
    }
    Block* slow = useDeopt ? getDeopt(pc) : f->newBlock(nullptr);
    Block* mrg = (useDeopt && ic->count == 1) ? nullptr : f->newBlock(nullptr);
    Inst* tp = B.guardTbl(b, obj, slow);
    Inst* sid = B.ldOff(b, tp, (i64)offsetof(TableHdr, shapeId), IT_W, TC_TBL_META, 4);
    Block* curC = b;
    for (u8 i = 0; i < ic->count; i++) {
      const PropICEntry& e = ic->entries[i];
      Block* hit = f->newBlock(nullptr);
      Block* miss = (i + 1 < ic->count) ? f->newBlock(nullptr) : slow;
      Inst* ok = B.cmp(curC, Op::Eq, sid, B.cW(curC, (i64)e.shapeId));
      if (e.hasMeta && bbProtoEpoch != e.epoch) {
        Inst* ep = B.ld(curC, B.cW(curC, (i64)(uintptr_t)&vm.protoEpoch), IT_W, TC_VM_EPOCH, 4);
        ok = B.bin(curC, Op::And, IT_W, ok, B.cmp(curC, Op::Eq, ep, B.cW(curC, (i64)e.epoch)));
      }
      B.condBr(curC, ok, hit, miss, miss == slow ? VM_PROB_LIKELY : 0);
      Inst* sl = nullptr;
      if (e.kind == PK_OWN) {
        sl = B.ldOff(hit, tp, (i64)offsetof(TableHdr, slots), IT_W, TC_TBL_META);
        st(hit, dstReg, B.ldOff(hit, sl, (i64)e.slot * 8, IT_W, TC_TBL_SLOT));
      } else {
        st(hit, dstReg, B.cW(hit, (i64)e.cachedVal));
      }
      if (mrg) {
        B.br(hit, mrg);
      } else {
        b = hit;
        if (dstReg != objReg)
          knownTbl[objReg] = {e.shapeId, tp, sl};
        if (e.hasMeta)
          bbProtoEpoch = e.epoch;
      }
      curC = miss;
    }
    if (!useDeopt) {
      flushRoots(slow, pc);
      Inst* prevG = coldPushRoots(slow, pc);
      st(slow, dstReg, B.call(slow, H.get(HID_GET_FIELD), IT_W, {vmA, obj, B.cW(slow, (i64)(uintptr_t)ic)}));
      coldPopRoots(slow, prevG);
      B.br(slow, mrg);
    }
    if (mrg) {
      b = mrg;
      clearKnown();
    }
  };

  auto emitSetFieldIC = [&](Block*& b, size_t pc, u32 objReg, PropIC* ic, u32 valReg) {
    Inst *obj = ld(b, objReg), *val = ld(b, valReg);
    if (ic->mega || ic->count == 0) {
      if (useDeopt && !ic->mega) {
        B.br(b, getDeopt(pc));
        return;
      }
      flushRoots(b, pc);
      Inst* prevG = coldPushRoots(b, pc);
      B.call(b, H.get(HID_SET_FIELD), IT_VOID, {vmA, obj, B.cW(b, (i64)(uintptr_t)ic), val});
      coldPopRoots(b, prevG);
      clearKnown();
      return;
    }
    u8 lastOwn = 255, ownCount = 0;
    for (u8 i = 0; i < ic->count; i++)
      if (ic->entries[i].kind == PK_OWN) {
        lastOwn = i;
        ownCount++;
      }
    if (ownCount == 0) {
      if (useDeopt) {
        B.br(b, getDeopt(pc));
        return;
      }
      flushRoots(b, pc);
      Inst* prevG = coldPushRoots(b, pc);
      B.call(b, H.get(HID_SET_FIELD), IT_VOID, {vmA, obj, B.cW(b, (i64)(uintptr_t)ic), val});
      coldPopRoots(b, prevG);
      clearKnown();
      return;
    }
    if (useDeopt && ownCount == 1) {
      const PropICEntry& e = ic->entries[lastOwn];
      if (knownTbl[objReg].shapeId == e.shapeId && (!e.hasMeta || bbProtoEpoch == e.epoch) && vm.shapes[e.shapeId].hasNonNumSlot) {
        if (!knownTbl[objReg].slots)
          knownTbl[objReg].slots = B.ldOff(b, knownTbl[objReg].ptr, (i64)offsetof(TableHdr, slots), IT_W, TC_TBL_META);
        B.stOff(b, knownTbl[objReg].slots, (i64)e.slot * 8, val, TC_TBL_SLOT);
        return;
      }
    }
    Block* slow = useDeopt ? getDeopt(pc) : f->newBlock(nullptr);
    Block* mrg = (useDeopt && ownCount == 1) ? nullptr : f->newBlock(nullptr);
    Inst* tp = B.guardTbl(b, obj, slow);
    Inst* sid = B.ldOff(b, tp, (i64)offsetof(TableHdr, shapeId), IT_W, TC_TBL_META, 4);
    Block* curC = b;
    for (u8 i = 0; i < ic->count; i++) {
      const PropICEntry& e = ic->entries[i];
      if (e.kind != PK_OWN)
        continue;
      Block* hit = f->newBlock(nullptr);
      Block* miss = (i < lastOwn) ? f->newBlock(nullptr) : slow;
      Inst* ok = B.cmp(curC, Op::Eq, sid, B.cW(curC, (i64)e.shapeId));
      if (e.hasMeta && bbProtoEpoch != e.epoch) {
        Inst* ep = B.ld(curC, B.cW(curC, (i64)(uintptr_t)&vm.protoEpoch), IT_W, TC_VM_EPOCH, 4);
        ok = B.bin(curC, Op::And, IT_W, ok, B.cmp(curC, Op::Eq, ep, B.cW(curC, (i64)e.epoch)));
      }
      if (!vm.shapes[e.shapeId].hasNonNumSlot)
        ok = B.bin(curC, Op::And, IT_W, ok, B.isNumVal(curC, val));
      B.condBr(curC, ok, hit, miss, miss == slow ? VM_PROB_LIKELY : 0);
      Inst* sl = B.ldOff(hit, tp, (i64)offsetof(TableHdr, slots), IT_W, TC_TBL_META);
      B.stOff(hit, sl, (i64)e.slot * 8, val, TC_TBL_SLOT);
      if (mrg) {
        B.br(hit, mrg);
      } else {
        b = hit;
        knownTbl[objReg] = {e.shapeId, tp, sl};
        if (e.hasMeta)
          bbProtoEpoch = e.epoch;
      }
      curC = miss;
    }
    if (!useDeopt) {
      if (curC != slow)
        B.br(curC, slow);
      flushRoots(slow, pc);
      Inst* prevG = coldPushRoots(slow, pc);
      B.call(slow, H.get(HID_SET_FIELD), IT_VOID, {vmA, obj, B.cW(slow, (i64)(uintptr_t)ic), val});
      coldPopRoots(slow, prevG);
      B.br(slow, mrg);
    }
    if (mrg) {
      b = mrg;
      clearKnown();
    }
  };

  auto emitElemIdx = [&](Block*& b, Inst* tv, bool constIdx, i32 cKey, Inst* kv, Block* slow) -> std::pair<Inst*, Inst*> {
    Inst* i0 = nullptr;
    if (constIdx) {
      B.guard(b, B.isTag(b, tv, TAG_TBL), slow);
      i0 = B.cW(b, (i64)(cKey - 1));
    } else {
      B.guard(b, B.bin(b, Op::And, IT_W, B.isTag(b, tv, TAG_TBL), B.isNumVal(b, kv)), slow);
      auto [ki, exK] = B.exactInt(b, B.bitcastF(b, kv));
      B.guard(b, exK, slow);
      i0 = B.bin(b, Op::Sub, IT_W, ki, B.cW(b, 1));
    }
    return {B.payload(b, tv), i0};
  };

  auto emitGetElem = [&](Block*& b, size_t pc, u32 tReg, bool constIdx, i32 cKey, u32 kReg, u32 dstReg) {
    ElemIC* eic = (pc < fn->elemICs.size()) ? &fn->elemICs[pc] : nullptr;
    if (eic && (eic->kind == EK_CDATA_F64 || eic->kind == EK_CDATA_I32 || eic->kind == EK_CDATA_U8)) {
      Inst* tv = ld(b, tReg);
      Inst* kv = constIdx ? B.cW(b, (i64)valNum((double)cKey)) : ld(b, kReg);
      Block* slow = useDeopt ? getDeopt(pc) : f->newBlock(nullptr);
      Block* mrg = useDeopt ? nullptr : f->newBlock(nullptr);
      Inst* isCd = B.cmp(b, Op::Eq, B.bin(b, Op::And, IT_W, tv, B.cW(b, (i64)(TAG_MASK | 7ull))), B.cW(b, (i64)(TAG_EXT | 3ull)));
      Inst* ki = nullptr;
      if (constIdx) {
        B.guard(b, isCd, slow);
        ki = B.cW(b, (i64)cKey);
      } else {
        B.guard(b, B.bin(b, Op::And, IT_W, isCd, B.isNumVal(b, kv)), slow);
        auto [kiv, exK] = B.exactInt(b, B.bitcastF(b, kv));
        B.guard(b, exK, slow);
        ki = kiv;
      }
      Inst* cdp = B.bin(b, Op::And, IT_W, tv, B.cW(b, (i64)(PAYLOAD & ~7ull)));
      Inst* ek = B.ldOff(b, cdp, (i64)offsetof(LuaCData, elemKind), IT_W, TC_CDATA_META, 1);
      Inst* nel = B.ldOff(b, cdp, (i64)offsetof(LuaCData, nelem), IT_W, TC_CDATA_META, 4);
      B.guard(b, B.bin(b, Op::And, IT_W, B.cmp(b, Op::Eq, ek, B.cW(b, (i64)eic->kind)), B.cmp(b, Op::LtU, ki, nel)), slow);
      Inst* base = B.ldOff(b, cdp, (i64)offsetof(LuaCData, ptr), IT_W, TC_CDATA_META);
      Inst* res = nullptr;
      if (eic->kind == EK_CDATA_F64) {
        res = B.ld(b, B.elemPtr(b, base, ki, 3), IT_W, TC_CDATA_DATA, 8);
      } else if (eic->kind == EK_CDATA_I32) {
        Inst* raw = B.ld(b, B.elemPtr(b, base, ki, 2), IT_W, TC_CDATA_DATA, 4);
        res = B.bitcastW(b, B.iToF(b, B.ext(b, Op::SExt, raw, 32)));
      } else {
        Inst* raw = B.ld(b, B.elemPtr(b, base, ki, 0), IT_W, TC_CDATA_DATA, 1);
        res = B.bitcastW(b, B.iToF(b, raw));
      }
      st(b, dstReg, res);
      if (mrg) {
        B.br(b, mrg);
        flushRoots(slow, pc);
        Inst* prevG = coldPushRoots(slow, pc);
        st(slow, dstReg, B.call(slow, H.get(HID_GET_TBL), IT_W, {vmA, tv, kv, B.cW(slow, (i64)(uintptr_t)eic)}));
        coldPopRoots(slow, prevG);
        B.br(slow, mrg);
        b = mrg;
      } else {
        knownNum[dstReg] = knownPrim[dstReg] = 1;
      }
      return;
    }
    bool elemDeopt = useDeopt && eic && (eic->kind == EK_NUM || eic->kind == EK_BOX);
    Inst* tv = ld(b, tReg);
    Inst* kv = constIdx ? B.cW(b, (i64)valNum((double)cKey)) : ld(b, kReg);
    Block* slow = elemDeopt ? getDeopt(pc) : f->newBlock(nullptr);
    auto [tp, i0] = emitElemIdx(b, tv, constIdx, cKey, kv, slow);
    Inst* fl = B.ldOff(b, tp, (i64)offsetof(TableHdr, flags), IT_W, TC_TBL_META, 4);
    const u32 badMask = TF_HAS_META | TF_BOOL_MODE | TF_INT_MODE;

    if (elemDeopt && eic->kind == EK_NUM) {
      B.guard(b, B.cmp(b, Op::Eq, B.bin(b, Op::And, IT_W, fl, B.cW(b, (i64)(badMask | TF_NUM_MODE))), B.cW(b, (i64)TF_NUM_MODE)), slow);
      Inst* np = B.ldOff(b, tp, (i64)offsetof(TableHdr, numArr), IT_W, TC_TBL_HDR);
      Inst* nl = B.ldOff(b, tp, (i64)offsetof(TableHdr, arrLen), IT_W, TC_TBL_HDR, 4);
      B.guard(b, B.cmp(b, Op::LtU, i0, nl), slow);
      st(b, dstReg, B.ld(b, B.elemPtr(b, np, i0), IT_W, TC_TBL_NUM));
      return;
    }
    if (elemDeopt && eic->kind == EK_BOX) {
      B.guard(b, B.cmp(b, Op::Eq, B.bin(b, Op::And, IT_W, fl, B.cW(b, (i64)(badMask | TF_NUM_MODE))), B.cW(b, 0)), slow);
      Inst* bp = B.ldOff(b, tp, (i64)offsetof(TableHdr, boxArr), IT_W, TC_TBL_HDR);
      Inst* bl = B.ldOff(b, tp, (i64)offsetof(TableHdr, arrLen), IT_W, TC_TBL_HDR, 4);
      Block *boxHit = f->newBlock(nullptr), *boxOob = f->newBlock(nullptr), *mrg = f->newBlock(nullptr);
      B.condBr(b, B.bin(b, Op::And, IT_W, B.cmp(b, Op::Ne, bp, B.cW(b, 0)), B.cmp(b, Op::LtU, i0, bl)), boxHit, boxOob);
      st(boxHit, dstReg, B.ld(boxHit, B.elemPtr(boxHit, bp, i0), IT_W, TC_TBL_BOX));
      B.br(boxHit, mrg);
      Inst* ex = B.ldOff(boxOob, tp, (i64)offsetof(TableHdr, extra), IT_W, TC_TBL_META);
      B.guard(boxOob, B.cmp(boxOob, Op::Eq, ex, B.cW(boxOob, 0)), slow);
      st(boxOob, dstReg, B.cW(boxOob, (i64)TAG_NIL));
      B.br(boxOob, mrg);
      b = mrg;
      return;
    }

    Block* mrg = f->newBlock(nullptr);
    B.guard(b, B.cmp(b, Op::Eq, B.bin(b, Op::And, IT_W, fl, B.cW(b, (i64)badMask)), B.cW(b, 0)), slow);
    Inst* isNumMode = B.cmp(b, Op::Ne, B.bin(b, Op::And, IT_W, fl, B.cW(b, (i64)TF_NUM_MODE)), B.cW(b, 0));
    Block *numBB = f->newBlock(nullptr), *boxBB = f->newBlock(nullptr);
    u32 numModeProb = (eic && eic->kind == EK_NUM) ? VM_PROB_LIKELY : (eic && eic->kind == EK_BOX) ? VM_PROB_UNLIKELY
                                                                                                   : 0;
    B.condBr(b, isNumMode, numBB, boxBB, numModeProb);
    // numArr path
    Inst* np = B.ldOff(numBB, tp, (i64)offsetof(TableHdr, numArr), IT_W, TC_TBL_HDR);
    Inst* nl = B.ldOff(numBB, tp, (i64)offsetof(TableHdr, arrLen), IT_W, TC_TBL_HDR, 4);
    B.guard(numBB, B.cmp(numBB, Op::LtU, i0, nl), slow);
    st(numBB, dstReg, B.ld(numBB, B.elemPtr(numBB, np, i0), IT_W, TC_TBL_NUM));
    B.br(numBB, mrg);
    // boxArr path (with inline nil-on-OOB when extra == nullptr — crucial for ItemCheck leaf nodes!)
    Inst* bp = B.ldOff(boxBB, tp, (i64)offsetof(TableHdr, boxArr), IT_W, TC_TBL_HDR);
    Inst* bl = B.ldOff(boxBB, tp, (i64)offsetof(TableHdr, arrLen), IT_W, TC_TBL_HDR, 4);
    Block *boxHit = f->newBlock(nullptr), *boxOob = f->newBlock(nullptr);
    B.condBr(boxBB, B.bin(boxBB, Op::And, IT_W, B.cmp(boxBB, Op::Ne, bp, B.cW(boxBB, 0)), B.cmp(boxBB, Op::LtU, i0, bl)), boxHit, boxOob);
    st(boxHit, dstReg, B.ld(boxHit, B.elemPtr(boxHit, bp, i0), IT_W, TC_TBL_BOX));
    B.br(boxHit, mrg);
    Inst* ex = B.ldOff(boxOob, tp, (i64)offsetof(TableHdr, extra), IT_W, TC_TBL_META);
    B.guard(boxOob, B.cmp(boxOob, Op::Eq, ex, B.cW(boxOob, 0)), slow);
    st(boxOob, dstReg, B.cW(boxOob, (i64)TAG_NIL));
    B.br(boxOob, mrg);
    // Slow path
    flushRoots(slow, pc);
    Inst* prevG = coldPushRoots(slow, pc);
    st(slow, dstReg, B.call(slow, H.get(HID_GET_TBL), IT_W, {vmA, tv, kv, B.cW(slow, (i64)(uintptr_t)eic)}));
    coldPopRoots(slow, prevG);
    B.br(slow, mrg);
    b = mrg;
  };

  auto emitSetElem = [&](Block*& b, size_t pc, u32 tReg, bool constIdx, i32 cKey, u32 kReg, u32 vReg) {
    ElemIC* eic = (pc < fn->elemICs.size()) ? &fn->elemICs[pc] : nullptr;
    if (eic && (eic->kind == EK_CDATA_F64 || eic->kind == EK_CDATA_I32 || eic->kind == EK_CDATA_U8)) {
      Inst *tv = ld(b, tReg), *vv = ld(b, vReg);
      Inst* kv = constIdx ? B.cW(b, (i64)valNum((double)cKey)) : ld(b, kReg);
      Block* slow = useDeopt ? getDeopt(pc) : f->newBlock(nullptr);
      Block* mrg = useDeopt ? nullptr : f->newBlock(nullptr);
      Inst* isCd = B.cmp(b, Op::Eq, B.bin(b, Op::And, IT_W, tv, B.cW(b, (i64)(TAG_MASK | 7ull))), B.cW(b, (i64)(TAG_EXT | 3ull)));
      Inst* ki = nullptr;
      if (constIdx) {
        B.guard(b, B.bin(b, Op::And, IT_W, isCd, B.isNumVal(b, vv)), slow);
        ki = B.cW(b, (i64)cKey);
      } else {
        B.guard(b, B.bin(b, Op::And, IT_W, B.bin(b, Op::And, IT_W, isCd, B.isNumVal(b, kv)), B.isNumVal(b, vv)), slow);
        auto [kiv, exK] = B.exactInt(b, B.bitcastF(b, kv));
        B.guard(b, exK, slow);
        ki = kiv;
      }
      Inst* cdp = B.bin(b, Op::And, IT_W, tv, B.cW(b, (i64)(PAYLOAD & ~7ull)));
      Inst* ek = B.ldOff(b, cdp, (i64)offsetof(LuaCData, elemKind), IT_W, TC_CDATA_META, 1);
      Inst* nel = B.ldOff(b, cdp, (i64)offsetof(LuaCData, nelem), IT_W, TC_CDATA_META, 4);
      B.guard(b, B.bin(b, Op::And, IT_W, B.cmp(b, Op::Eq, ek, B.cW(b, (i64)eic->kind)), B.cmp(b, Op::LtU, ki, nel)), slow);
      Inst* base = B.ldOff(b, cdp, (i64)offsetof(LuaCData, ptr), IT_W, TC_CDATA_META);
      if (eic->kind == EK_CDATA_F64)
        B.st(b, B.elemPtr(b, base, ki, 3), vv, TC_CDATA_DATA, 8);
      else if (eic->kind == EK_CDATA_I32)
        B.st(b, B.elemPtr(b, base, ki, 2), B.fToI(b, B.bitcastF(b, vv)), TC_CDATA_DATA, 4);
      else
        B.st(b, B.elemPtr(b, base, ki, 0), B.fToI(b, B.bitcastF(b, vv)), TC_CDATA_DATA, 1);
      if (mrg) {
        B.br(b, mrg);
        flushRoots(slow, pc);
        Inst* prevG = coldPushRoots(slow, pc);
        B.call(slow, H.get(HID_SET_TBL), IT_VOID, {vmA, tv, kv, vv, B.cW(slow, (i64)(uintptr_t)eic)});
        coldPopRoots(slow, prevG);
        B.br(slow, mrg);
        b = mrg;
      }
      return;
    }
    bool elemDeopt = useDeopt && eic && (eic->kind == EK_NUM || eic->kind == EK_BOX);
    Inst *tv = ld(b, tReg), *vv = ld(b, vReg);
    Inst* kv = constIdx ? B.cW(b, (i64)valNum((double)cKey)) : ld(b, kReg);
    Block* slow = elemDeopt ? getDeopt(pc) : f->newBlock(nullptr);
    auto [tp, i0] = emitElemIdx(b, tv, constIdx, cKey, kv, slow);
    Inst* fl = B.ldOff(b, tp, (i64)offsetof(TableHdr, flags), IT_W, TC_TBL_META, 4);
    const u32 badMask = TF_HAS_META | TF_PROTO | TF_BOOL_MODE | TF_INT_MODE;

    auto emitBoxStore = [&](Block* boxBB, Block* mrg) {
      Inst* bp = B.ldOff(boxBB, tp, (i64)offsetof(TableHdr, boxArr), IT_W, TC_TBL_HDR);
      Inst* bl = B.ldOff(boxBB, tp, (i64)offsetof(TableHdr, arrLen), IT_W, TC_TBL_HDR, 4);
      Block *boxHit = f->newBlock(nullptr), *boxAppChk = f->newBlock(nullptr);
      B.condBr(boxBB, B.bin(boxBB, Op::And, IT_W, B.cmp(boxBB, Op::Ne, bp, B.cW(boxBB, 0)), B.cmp(boxBB, Op::LtU, i0, bl)), boxHit, boxAppChk, VM_PROB_LIKELY);
      B.st(boxHit, B.elemPtr(boxHit, bp, i0), vv, TC_TBL_BOX);
      B.br(boxHit, mrg);
      Inst* bcCap = B.ldOff(boxAppChk, tp, (i64)offsetof(TableHdr, arrCap), IT_W, TC_TBL_HDR, 4);
      Inst* ex = B.ldOff(boxAppChk, tp, (i64)offsetof(TableHdr, extra), IT_W, TC_TBL_META);
      Inst* okApp = B.bin(boxAppChk, Op::And, IT_W,
                          B.bin(boxAppChk, Op::And, IT_W, B.cmp(boxAppChk, Op::Eq, i0, bl), B.cmp(boxAppChk, Op::LtS, bl, bcCap)),
                          B.cmp(boxAppChk, Op::Eq, ex, B.cW(boxAppChk, 0)));
      B.guard(boxAppChk, okApp, slow);
      B.st(boxAppChk, B.elemPtr(boxAppChk, bp, i0), vv, TC_TBL_BOX);
      B.stOff(boxAppChk, tp, (i64)offsetof(TableHdr, arrLen), B.bin(boxAppChk, Op::Add, IT_W, bl, B.cW(boxAppChk, 1)), TC_TBL_HDR, 4);
      B.br(boxAppChk, mrg);
    };

    if (elemDeopt && eic->kind == EK_NUM) {
      B.guard(b, B.cmp(b, Op::Eq, B.bin(b, Op::And, IT_W, fl, B.cW(b, (i64)(badMask | TF_NUM_MODE))), B.cW(b, (i64)TF_NUM_MODE)), slow);
      Inst* np = B.ldOff(b, tp, (i64)offsetof(TableHdr, numArr), IT_W, TC_TBL_HDR);
      Inst* nl = B.ldOff(b, tp, (i64)offsetof(TableHdr, arrLen), IT_W, TC_TBL_HDR, 4);
      B.guard(b, B.bin(b, Op::And, IT_W, B.cmp(b, Op::LtU, i0, nl), B.isNumVal(b, vv)), slow);
      B.st(b, B.elemPtr(b, np, i0), vv, TC_TBL_NUM);
      return;
    }
    if (elemDeopt && eic->kind == EK_BOX) {
      B.guard(b, B.cmp(b, Op::Eq, B.bin(b, Op::And, IT_W, fl, B.cW(b, (i64)(badMask | TF_NUM_MODE))), B.cW(b, 0)), slow);
      Block* mrg = f->newBlock(nullptr);
      emitBoxStore(b, mrg);
      b = mrg;
      return;
    }

    Block* mrg = f->newBlock(nullptr);
    B.guard(b, B.cmp(b, Op::Eq, B.bin(b, Op::And, IT_W, fl, B.cW(b, (i64)badMask)), B.cW(b, 0)), slow);
    Inst* isNumMode = B.cmp(b, Op::Ne, B.bin(b, Op::And, IT_W, fl, B.cW(b, (i64)TF_NUM_MODE)), B.cW(b, 0));
    Block *numBB = f->newBlock(nullptr), *boxBB = f->newBlock(nullptr);
    u32 numModeProb = (eic && eic->kind == EK_NUM) ? VM_PROB_LIKELY : (eic && eic->kind == EK_BOX) ? VM_PROB_UNLIKELY
                                                                                                   : 0;
    B.condBr(b, isNumMode, numBB, boxBB, numModeProb);
    // numArr store (in-bounds and value is numeric)
    Inst* np = B.ldOff(numBB, tp, (i64)offsetof(TableHdr, numArr), IT_W, TC_TBL_HDR);
    Inst* nl = B.ldOff(numBB, tp, (i64)offsetof(TableHdr, arrLen), IT_W, TC_TBL_HDR, 4);
    B.guard(numBB, B.bin(numBB, Op::And, IT_W, B.cmp(numBB, Op::LtU, i0, nl), B.isNumVal(numBB, vv)), slow);
    B.st(numBB, B.elemPtr(numBB, np, i0), vv, TC_TBL_NUM);
    B.br(numBB, mrg);
    // boxArr store (in-bounds OR 1-element append within cap!)
    emitBoxStore(boxBB, mrg);
    // Slow path
    flushRoots(slow, pc);
    Inst* prevG = coldPushRoots(slow, pc);
    B.call(slow, H.get(HID_SET_TBL), IT_VOID, {vmA, tv, kv, vv, B.cW(slow, (i64)(uintptr_t)eic)});
    coldPopRoots(slow, prevG);
    B.br(slow, mrg);
    b = mrg;
  };

  // Intra-BB constant tracking (OP_LOADK + immutable single-closure OP_GETUPVAL + OP_MOVE)
  size_t nc = fn->code.size();
  std::vector<std::vector<u8>> hasGenK(nc, std::vector<u8>(fn->nregs, 0));
  std::vector<std::vector<u64>> genKVal(nc, std::vector<u64>(fn->nregs, 0));
  {
    std::vector<u8> curH(fn->nregs, 0);
    std::vector<u64> curV(fn->nregs, 0);
    for (size_t pc = 0; pc < nc; pc++) {
      if (bmap[pc])
        std::fill(curH.begin(), curH.end(), 0);
      hasGenK[pc] = curH;
      genKVal[pc] = curV;
      const BC& bc = fn->code[pc];
      if (bc.op == OP_LOADK) {
        curH[bc.a] = 1;
        curV[bc.a] = fn->consts[bc.b];
      } else if (bc.op == OP_GETUPVAL && !fn->upvalDescs[bc.b].mutated && fn->singleClosure) {
        curH[bc.a] = 1;
        curV[bc.a] = *fn->singleClosure->upvals[bc.b]->loc;
      } else if (bc.op == OP_MOVE) {
        curH[bc.a] = curH[bc.b];
        curV[bc.a] = curV[bc.b];
      } else if (bc.op == OP_SELF) {
        curH[bc.a] = 0;
        if (bc.a + 1u < fn->nregs)
          curH[bc.a + 1u] = 0;
      } else if (bc.op == OP_CALL) {
        const CallIC& cic = fn->callICs[(size_t)bc.c];
        u32 nw = cic.nwant == MULTRET ? (fn->nregs - bc.a) : std::min<u32>(cic.nwant, fn->nregs - bc.a);
        for (u32 k = 0; k < nw; k++)
          curH[bc.a + k] = 0;
      } else if (bc.op == OP_VARARG || bc.op == OP_TFORLOOP) {
        std::fill(curH.begin(), curH.end(), 0);
      } else if (bc.op != OP_CLOSE && bc.op != OP_SETGLOBAL && bc.op != OP_SETUPVAL &&
                 bc.op != OP_SETTABLE && bc.op != OP_SETI && bc.op != OP_SETFIELD &&
                 bc.op != OP_SETLIST && bc.op != OP_JMP && bc.op != OP_JMPF && bc.op != OP_JMPT &&
                 bc.op != OP_RET && bc.op != OP_TAILCALL) {
        curH[bc.a] = 0;
      }
    }
  }
  auto isLiveInAt = [&](size_t pc, u32 r) -> bool {
    if (pc >= liveInAt.size())
      return false;
    for (u32 lr : liveInAt[pc])
      if (lr == r)
        return true;
    return false;
  };

  // Fused OP_SELF + (optional pure arg moves) + OP_CALL/TAILCALL: dispatch directly on shapeId -> fastIdx!
  auto tryEmitSelfCall = [&](Block*& cur, size_t pc) -> size_t {
    const BC& sbc = fn->code[pc];
    PropIC* pic = &fn->propICs[(size_t)sbc.c];
    if (pic->mega || pic->count == 0)
      return pc;
    size_t callPc = pc + 1;
    while (callPc < nc && !bmap[callPc]) {
      const BC& nb = fn->code[callPc];
      if (nb.op == OP_CALL || nb.op == OP_TAILCALL)
        break;
      if (nb.op == OP_CLOSE) {
        callPc++;
        continue;
      }
      if ((nb.op == OP_MOVE || nb.op == OP_LOADK || nb.op == OP_GETGLOBAL ||
           (nb.op == OP_GETUPVAL && !fn->upvalDescs[nb.b].mutated && fn->singleClosure)) &&
          nb.a >= sbc.a + 2u && nb.a != sbc.b) {
        if (nb.op == OP_MOVE && (nb.b == sbc.a || nb.b == sbc.a + 1u))
          return pc;
        callPc++;
        continue;
      }
      return pc;
    }
    if (callPc >= nc || bmap[callPc])
      return pc;
    const BC& cbc = fn->code[callPc];
    if ((cbc.op != OP_CALL && cbc.op != OP_TAILCALL) || cbc.a != sbc.a || cbc.b < 1)
      return pc;
    bool isTailOp = (cbc.op == OP_TAILCALL);
    CallIC* cic = &fn->callICs[(size_t)cbc.c];
    bool isTailRet = isTailOp || (cic->nwant == MULTRET && !cic->hasMultArg && callPc + 1 < nc && !bmap[callPc + 1] &&
                                  fn->code[callPc + 1].op == OP_RET && fn->code[callPc + 1].b == MULTRET && fn->code[callPc + 1].c == 0);
    if (cic->hasMultArg || cic->mega || (cic->nwant > 1 && cic->nwant != MULTRET && !isTailRet))
      return pc;
    bool anyFast = false, sameEpoch = true;
    u32 sharedEpoch = 0;
    for (u8 i = 0; i < pic->count; i++) {
      const PropICEntry& e = pic->entries[i];
      if (e.kind == PK_PROTO && isFunc(e.cachedVal)) {
        LuaProto* tp = asClosure(e.cachedVal)->proto;
        auto bit = batchMap.find(tp);
        if (bit != batchMap.end() && bit->second.fixedArity) {
          anyFast = true;
          if (!sharedEpoch)
            sharedEpoch = e.epoch;
          else if (sharedEpoch != e.epoch)
            sameEpoch = false;
        }
      }
    }
    if (!anyFast)
      return pc;

    // Emit pure arg-prep instructions between OP_SELF and OP_CALL first
    Inst* obj = ld(cur, sbc.b);
    st(cur, sbc.a + 1u, obj);
    for (size_t k = pc + 1; k < callPc; k++) {
      const BC& nb = fn->code[k];
      if (nb.op == OP_LOADK)
        st(cur, nb.a, B.cW(cur, (i64)fn->consts[nb.b]));
      else if (nb.op == OP_MOVE)
        st(cur, nb.a, ld(cur, nb.b));
      else if (nb.op == OP_GETGLOBAL)
        st(cur, nb.a, B.ld(cur, B.cW(cur, (i64)(uintptr_t)&vm.globalVals[nb.b]), IT_W, TC_VM_STATE));
      else if (nb.op == OP_GETUPVAL)
        st(cur, nb.a, B.cW(cur, (i64)*fn->singleClosure->upvals[nb.b]->loc));
    }
    flushRoots(cur, callPc);

    // Direct zero-guard dispatch if receiver's exact shapeId is already known in this BB!
    if (useDeopt && knownTbl[sbc.b].shapeId != 0) {
      for (u8 i = 0; i < pic->count; i++) {
        const PropICEntry& e = pic->entries[i];
        if (e.kind == PK_PROTO && e.shapeId == knownTbl[sbc.b].shapeId && isFunc(e.cachedVal)) {
          LuaProto* cp = asClosure(e.cachedVal)->proto;
          auto bit = batchMap.find(cp);
          if (bit != batchMap.end() && bit->second.fixedArity) {
            if (bbProtoEpoch != e.epoch) {
              Inst* ep = B.ld(cur, B.cW(cur, (i64)(uintptr_t)&vm.protoEpoch), IT_W, TC_VM_EPOCH, 4);
              B.guard(cur, B.cmp(cur, Op::Eq, ep, B.cW(cur, (i64)e.epoch)), getDeopt(pc));
            }
            std::vector<Inst*> ca = {vmA, B.cW(cur, (i64)(uintptr_t)asClosure(e.cachedVal))};
            for (u32 k = 0; k < cp->nparams; k++)
              ca.push_back(k == 0 ? obj : (k < cbc.b ? ld(cur, cbc.a + 1u + k) : B.cW(cur, (i64)TAG_NIL)));
            if (bit->second.hasOsrParam)
              ca.push_back(B.cW(cur, 0));
            Inst* call = f->emitEnd(cur, Op::Call, IT_W);
            call->imm = bit->second.fastIdx;
            for (Inst* a : ca)
              addArg(call, a);
            clearKnown();
            if (isTailRet) {
              emitRetVal(cur, call);
              return (!isTailOp) ? callPc + 2 : callPc + 1;
            }
            if (cic->nwant == 1)
              st(cur, cbc.a, call);
            else if (cic->nwant == MULTRET) {
              B.st(cur, B.cW(cur, (i64)(uintptr_t)&vm.nret), B.cW(cur, 1), TC_VM_STATE, 4);
              B.st(cur, B.ld(cur, B.cW(cur, (i64)(uintptr_t)&vm.retBufData), IT_W, TC_VM_STATE), call, TC_VM_STATE);
            }
            return callPc + 1;
          }
        }
      }
    }

    Block* slow = useDeopt ? getDeopt(pc) : f->newBlock(nullptr);
    Block* mrg = isTailRet ? nullptr : f->newBlock(nullptr);
    Inst* isT = B.isTag(cur, obj, TAG_TBL);
    if (sameEpoch && sharedEpoch && bbProtoEpoch != sharedEpoch) {
      Inst* ep = B.ld(cur, B.cW(cur, (i64)(uintptr_t)&vm.protoEpoch), IT_W, TC_VM_EPOCH, 4);
      isT = B.bin(cur, Op::And, IT_W, isT, B.cmp(cur, Op::Eq, ep, B.cW(cur, (i64)sharedEpoch)));
    }
    B.guard(cur, isT, slow);
    Inst* sid = B.ldOff(cur, B.payload(cur, obj), (i64)offsetof(TableHdr, shapeId), IT_W, TC_TBL_META, 4);

    Block* curC = cur;
    u8 lastFast = 255;
    for (u8 i = 0; i < pic->count; i++) {
      const PropICEntry& e = pic->entries[i];
      if (e.kind == PK_PROTO && isFunc(e.cachedVal)) {
        auto bit = batchMap.find(asClosure(e.cachedVal)->proto);
        if (bit != batchMap.end() && bit->second.fixedArity)
          lastFast = i;
      }
    }
    for (u8 i = 0; i < pic->count; i++) {
      const PropICEntry& e = pic->entries[i];
      if (e.kind != PK_PROTO || !isFunc(e.cachedVal))
        continue;
      LuaProto* cp = asClosure(e.cachedVal)->proto;
      auto bit = batchMap.find(cp);
      if (bit == batchMap.end() || !bit->second.fixedArity)
        continue;
      Block* hit = f->newBlock(nullptr);
      Block* miss = (i < lastFast) ? f->newBlock(nullptr) : slow;
      Inst* ok = B.cmp(curC, Op::Eq, sid, B.cW(curC, (i64)e.shapeId));
      if (!sameEpoch) {
        Inst* ep = B.ld(curC, B.cW(curC, (i64)(uintptr_t)&vm.protoEpoch), IT_W, TC_VM_EPOCH, 4);
        ok = B.bin(curC, Op::And, IT_W, ok, B.cmp(curC, Op::Eq, ep, B.cW(curC, (i64)e.epoch)));
      }
      B.condBr(curC, ok, hit, miss, miss == slow ? VM_PROB_LIKELY : 0);
      std::vector<Inst*> ca = {vmA, B.cW(hit, (i64)(uintptr_t)asClosure(e.cachedVal))};
      for (u32 k = 0; k < cp->nparams; k++)
        ca.push_back(k == 0 ? obj : (k < cbc.b ? ld(hit, cbc.a + 1u + k) : B.cW(hit, (i64)TAG_NIL)));
      if (bit->second.hasOsrParam)
        ca.push_back(B.cW(hit, 0));
      Inst* call = f->emitEnd(hit, Op::Call, IT_W);
      call->imm = bit->second.fastIdx;
      for (Inst* a : ca)
        addArg(call, a);
      if (isTailRet) {
        emitRetVal(hit, call);
      } else {
        if (cic->nwant == 1)
          st(hit, cbc.a, call);
        else if (cic->nwant == MULTRET)
          B.st(hit, B.ld(hit, B.cW(hit, (i64)(uintptr_t)&vm.retBufData), IT_W, TC_VM_STATE), call, TC_VM_STATE);
        B.br(hit, mrg);
      }
      curC = miss;
    }
    if (curC != slow)
      B.br(curC, slow);
    if (!useDeopt) {
      Inst* prevG = coldPushRoots(slow, callPc);
      Inst* fnVal = B.call(slow, H.get(HID_GET_FIELD), IT_W, {vmA, obj, B.cW(slow, (i64)(uintptr_t)pic)});
      st(slow, sbc.a, fnVal);
      for (u32 k = 0; k < cbc.b; k++)
        B.stOff(slow, callBuf, (i64)k * 8, ld(slow, cbc.a + 1u + k), TC_INT + 3);
      Inst* srv = B.call(slow, H.get(HID_CALL), IT_W, {vmA, fnVal, callBuf, B.cW(slow, cbc.b), B.cW(slow, (i64)(uintptr_t)cic)});
      coldPopRoots(slow, prevG);
      if (isTailRet) {
        emitRetVal(slow, srv);
        cur = slow;
        return (!isTailOp) ? callPc + 2 : callPc + 1;
      }
      if (cic->nwant == 1)
        st(slow, cbc.a, srv);
      B.br(slow, mrg);
    } else if (isTailRet) {
      cur = slow;
      clearKnown();
      return (!isTailOp) ? callPc + 2 : callPc + 1;
    }
    cur = mrg;
    clearKnown();
    return callPc + 1;
  };

  auto isSingleRetProto = [](LuaProto* p) -> bool {
    if (p->hasTailCall)
      return false;
    for (size_t i = 0; i < p->code.size(); i++) {
      const BC& rbc = p->code[i];
      if (rbc.op == OP_RET && rbc.b != 1) {
        // Ignore the parser's unreachable trailing `OP_RET 0, 0` right after an unconditional return/jump
        if (i + 1 == p->code.size() && rbc.b == 0 && i > 0 &&
            (p->code[i - 1].op == OP_RET || p->code[i - 1].op == OP_JMP))
          continue;
        return false;
      }
    }
    return true;
  };
  Inst* pendingMultRet = nullptr;
  cur = bmap[0];
  clearAllKnown();
  for (size_t pc = 0; pc < fn->code.size(); pc++) {
    if (pc > 0 && bmap[pc]) {
      if (!cur->term()) {
        saveKnownTo(pc - 1, pc);
        B.br(cur, bmap[pc]);
      }
      cur = bmap[pc];
      pendingMultRet = nullptr;
      if (savedKnown[pc].valid) {
        knownTbl = savedKnown[pc].tbl;
        knownNum = savedKnown[pc].num;
        knownPrim = savedKnown[pc].prim;
        bbProtoEpoch = savedKnown[pc].protoEpoch;
      } else {
        clearAllKnown();
      }
    }
    if (cur->term())
      continue;
    const BC& bc = fn->code[pc];
    if (bc.op == OP_SELF) {
      size_t nxt = tryEmitSelfCall(cur, pc);
      if (nxt > pc) {
        pc = nxt - 1;
        continue;
      }
    }
    switch (bc.op) {
    case OP_LOADK: {
      u64 kv = fn->consts[bc.b];
      st(cur, bc.a, B.cW(cur, (i64)kv));
      if (isNum(kv)) {
        knownNum[bc.a] = 1;
        knownPrim[bc.a] = 1;
      } else if (isNil(kv) || isBool(kv)) {
        knownPrim[bc.a] = 1;
      }
      break;
    }
    case OP_MOVE: {
      KnownTbl kt = knownTbl[bc.b];
      u8 kn = knownNum[bc.b], kp = knownPrim[bc.b];
      st(cur, bc.a, ld(cur, bc.b));
      knownTbl[bc.a] = kt;
      knownNum[bc.a] = kn;
      knownPrim[bc.a] = kp;
      break;
    }
    case OP_GETGLOBAL:
      st(cur, bc.a, B.ld(cur, B.cW(cur, (i64)(uintptr_t)&vm.globalVals[bc.b]), IT_W, TC_VM_STATE));
      break;
    case OP_SETGLOBAL:
      B.st(cur, B.cW(cur, (i64)(uintptr_t)&vm.globalVals[bc.b]), ld(cur, bc.a), TC_VM_STATE);
      break;
    case OP_GETUPVAL: {
      const UpvalDesc& ud = fn->upvalDescs[bc.b];
      if (!ud.mutated && fn->singleClosure)
        st(cur, bc.a, B.cW(cur, (i64)*fn->singleClosure->upvals[bc.b]->loc));
      else
        st(cur, bc.a, B.ld(cur, B.upvalLoc(cur, clA, bc.b), IT_W, TC_UV_VAL));
      break;
    }
    case OP_SETUPVAL:
      B.st(cur, B.upvalLoc(cur, clA, bc.b), ld(cur, bc.a), TC_UV_VAL);
      break;
    case OP_CLOSE:
      if (fn->hasTBC && bc.b == 0) {
        flushRoots(cur, pc);
        B.call(cur, H.get(HID_CLOSE_TBC), IT_VOID, {vmA, tbcMark, B.cW(cur, bc.a)});
        clearKnown();
      }
      break;
    case OP_GETENV:
      st(cur, bc.a, B.cW(cur, (i64)valTbl(vm.globalTbl)));
      break;
    case OP_TBC:
      flushRoots(cur, pc);
      B.call(cur, H.get(HID_TBC), IT_VOID, {vmA, slots[bc.a], B.cW(cur, bc.a)});
      clearKnown();
      break;
    case OP_CLOSURE: {
      flushRoots(cur, pc);
      LuaProto* sub = fn->subProtos[bc.b];
      st(cur, bc.a, B.call(cur, H.get(HID_CLOSURE), IT_W, {vmA, clA, B.cW(cur, (i64)(uintptr_t)sub)}));
      clearKnown();
      break;
    }
    case OP_NEWTABLE: {
      Inst* bumpAddr = B.cW(cur, (i64)(uintptr_t)&vm.tblBump);
      Inst* endAddr = B.cW(cur, (i64)(uintptr_t)&vm.tblBumpEnd);
      Inst* tp = B.ld(cur, bumpAddr, IT_W, TC_VM_BUMP);
      Inst* ep = B.ld(cur, endAddr, IT_W, TC_VM_BUMP);
      Block *fast = f->newBlock(nullptr), *slow = f->newBlock(nullptr), *mrg = f->newBlock(nullptr);
      B.condBr(cur, B.cmp(cur, Op::LtU, tp, ep), fast, slow, VM_PROB_LIKELY);
      B.st(fast, bumpAddr, B.off(fast, tp, (i64)sizeof(LuaTable)), TC_VM_BUMP);
      B.initTblHdr(fast, tp, B.cW(fast, 0), 0, 0);
      st(fast, bc.a, B.bin(fast, Op::Or, IT_W, tp, B.cW(fast, (i64)TAG_TBL)));
      B.br(fast, mrg);
      flushRoots(slow, pc);
      st(slow, bc.a, B.call(slow, H.get(HID_NEW_TBL), IT_W, {vmA}));
      B.br(slow, mrg);
      cur = mrg;
      break;
    }
    case OP_NEWARR: {
      u32 cnt = bc.b, src = (u32)bc.c;
      bool fuseSetList = (cnt >= 1 && cnt <= 3 && pc + 1 < nc && !bmap[pc + 1] &&
                          fn->code[pc + 1].op == OP_SETLIST && fn->code[pc + 1].a == bc.a &&
                          fn->code[pc + 1].b == cnt + 1u && fn->code[pc + 1].c == 0);
      if (cnt >= 1 && cnt <= 4) {
        Inst* bumpAddr = B.cW(cur, (i64)(uintptr_t)&vm.tblBump);
        Inst* endAddr = B.cW(cur, (i64)(uintptr_t)&vm.tblBumpEnd);
        Inst* tp = B.ld(cur, bumpAddr, IT_W, TC_VM_BUMP);
        Inst* ep = B.ld(cur, endAddr, IT_W, TC_VM_BUMP);
        Inst* ok = B.cmp(cur, Op::LtU, tp, ep);
        Inst* directLast = fuseSetList ? pendingMultRet : nullptr;
        if (fuseSetList)
          pendingMultRet = nullptr;
        if (fuseSetList && !directLast) {
          Inst* nr = B.ld(cur, B.cW(cur, (i64)(uintptr_t)&vm.nret), IT_W, TC_VM_STATE, 4);
          ok = B.bin(cur, Op::And, IT_W, ok, B.cmp(cur, Op::Eq, nr, B.cW(cur, 1)));
        }
        Block *fast = f->newBlock(nullptr), *slow = f->newBlock(nullptr), *mrg = f->newBlock(nullptr);
        B.condBr(cur, ok, fast, slow, VM_PROB_LIKELY);
        B.st(fast, bumpAddr, B.off(fast, tp, (i64)sizeof(LuaTable)), TC_VM_BUMP);
        Inst* inl = B.off(fast, tp, (i64)offsetof(LuaTable, inlineArr));
        B.initTblHdr(fast, tp, inl, (i64)(fuseSetList ? cnt + 1u : cnt), 4);
        for (u32 k = 0; k < cnt; k++)
          B.stOff(fast, inl, (i64)k * 8, ld(fast, src + k), TC_TBL_BOX);
        if (fuseSetList) {
          Inst* lastVal = directLast ? directLast : B.ld(fast, B.ld(fast, B.cW(fast, (i64)(uintptr_t)&vm.retBufData), IT_W, TC_VM_STATE), IT_W, TC_VM_STATE);
          B.stOff(fast, inl, (i64)cnt * 8, lastVal, TC_TBL_BOX);
        }
        st(fast, bc.a, B.bin(fast, Op::Or, IT_W, tp, B.cW(fast, (i64)TAG_TBL)));
        B.br(fast, mrg);
        if (directLast) {
          B.st(slow, B.cW(slow, (i64)(uintptr_t)&vm.nret), B.cW(slow, 1), TC_VM_STATE, 4);
          B.st(slow, B.ld(slow, B.cW(slow, (i64)(uintptr_t)&vm.retBufData), IT_W, TC_VM_STATE), directLast, TC_VM_STATE);
        }
        flushRoots(slow, pc);
        Inst* slowT = nullptr;
        if (cnt == 1)
          slowT = B.call(slow, H.get(HID_NEW_ARR1), IT_W, {vmA, ld(slow, src)});
        else if (cnt == 3)
          slowT = B.call(slow, H.get(HID_NEW_ARR3), IT_W, {vmA, ld(slow, src), ld(slow, src + 1), ld(slow, src + 2)});
        else {
          for (u32 k = 0; k < cnt; k++)
            B.stOff(slow, callBuf, (i64)k * 8, ld(slow, src + k), TC_INT + 3);
          slowT = B.call(slow, H.get(HID_NEW_ARRN), IT_W, {vmA, callBuf, B.cW(slow, cnt)});
        }
        st(slow, bc.a, slowT);
        if (fuseSetList) {
          flushRoots(slow, pc + 1);
          B.call(slow, H.get(HID_SET_LIST), IT_VOID, {vmA, slowT, B.cW(slow, (i64)(cnt + 1u))});
        }
        B.br(slow, mrg);
        cur = mrg;
        if (fuseSetList)
          pc++;
      } else {
        flushRoots(cur, pc);
        for (u32 k = 0; k < cnt; k++)
          B.stOff(cur, callBuf, (i64)k * 8, ld(cur, src + k), TC_INT + 3);
        st(cur, bc.a, B.call(cur, H.get(HID_NEW_ARRN), IT_W, {vmA, callBuf, B.cW(cur, cnt)}));
      }
      break;
    }
    case OP_GETTABLE:
      emitGetElem(cur, pc, bc.b, false, 0, (u32)bc.c, bc.a);
      clearKnown();
      break;
    case OP_GETI:
      emitGetElem(cur, pc, bc.b, true, bc.c, 0, bc.a);
      clearKnown();
      break;
    case OP_SETTABLE:
      emitSetElem(cur, pc, bc.a, false, 0, bc.b, (u32)bc.c);
      clearKnown();
      break;
    case OP_SETI:
      emitSetElem(cur, pc, bc.a, true, (i32)bc.b, 0, (u32)bc.c);
      clearKnown();
      break;
    case OP_GETFIELD:
      emitGetFieldIC(cur, pc, bc.b, &fn->propICs[(size_t)bc.c], bc.a);
      break;
    case OP_SETFIELD:
      emitSetFieldIC(cur, pc, bc.a, &fn->propICs[bc.b], (u32)bc.c);
      break;
    case OP_SELF:
      st(cur, bc.a + 1u, ld(cur, bc.b));
      emitGetFieldIC(cur, pc, bc.b, &fn->propICs[(size_t)bc.c], bc.a);
      break;
    case OP_SETLIST: {
      Inst* tv = ld(cur, bc.a);
      Inst* nr = B.ld(cur, B.cW(cur, (i64)(uintptr_t)&vm.nret), IT_W, TC_VM_STATE, 4);
      Inst* ok1 = B.bin(cur, Op::And, IT_W, B.cmp(cur, Op::Eq, nr, B.cW(cur, 1)), B.isTag(cur, tv, TAG_TBL));
      Block *slow = f->newBlock(nullptr), *mrg = f->newBlock(nullptr);
      B.guard(cur, ok1, slow);
      Inst* tp = B.payload(cur, tv);
      Inst* fl = B.ldOff(cur, tp, (i64)offsetof(TableHdr, flags), IT_W, TC_TBL_META, 4);
      Inst* bp = B.ldOff(cur, tp, (i64)offsetof(TableHdr, boxArr), IT_W, TC_TBL_HDR);
      Inst* bl = B.ldOff(cur, tp, (i64)offsetof(TableHdr, arrLen), IT_W, TC_TBL_HDR, 4);
      Inst* bcap = B.ldOff(cur, tp, (i64)offsetof(TableHdr, arrCap), IT_W, TC_TBL_HDR, 4);
      Inst* ex = B.ldOff(cur, tp, (i64)offsetof(TableHdr, extra), IT_W, TC_TBL_META);
      Inst* idx0 = B.cW(cur, (i64)bc.b - 1);
      Inst* ok2 = B.bin(cur, Op::And, IT_W,
                        B.cmp(cur, Op::Eq, B.bin(cur, Op::And, IT_W, fl, B.cW(cur, (i64)(TF_HAS_META | TF_NUM_MODE | TF_BOOL_MODE | TF_INT_MODE | TF_PROTO))), B.cW(cur, 0)),
                        B.bin(cur, Op::And, IT_W, B.cmp(cur, Op::Ne, bp, B.cW(cur, 0)),
                              B.bin(cur, Op::And, IT_W, B.cmp(cur, Op::Eq, bl, idx0),
                                    B.bin(cur, Op::And, IT_W, B.cmp(cur, Op::LtS, bl, bcap), B.cmp(cur, Op::Eq, ex, B.cW(cur, 0))))));
      B.guard(cur, ok2, slow);
      Inst* rv0 = B.ld(cur, B.ld(cur, B.cW(cur, (i64)(uintptr_t)&vm.retBufData), IT_W, TC_VM_STATE), IT_W, TC_VM_STATE);
      B.stOff(cur, bp, ((i64)bc.b - 1) * 8, rv0, TC_TBL_BOX);
      B.stOff(cur, tp, (i64)offsetof(TableHdr, arrLen), B.cW(cur, (i64)bc.b), TC_TBL_HDR, 4);
      B.br(cur, mrg);
      flushRoots(slow, pc);
      B.call(slow, H.get(HID_SET_LIST), IT_VOID, {vmA, tv, B.cW(slow, bc.b)});
      B.br(slow, mrg);
      cur = mrg;
      break;
    }
    case OP_LEN:
      st(cur, bc.a, B.call(cur, H.get(HID_LEN), IT_W, {vmA, ld(cur, bc.b)}));
      clearKnown();
      break;
    case OP_ADD:
    case OP_SUB:
    case OP_MUL:
    case OP_DIV:
    case OP_IDIV:
    case OP_MOD:
    case OP_POW: {
      bool kL = hasGenK[pc][bc.b] && isNum(genKVal[pc][bc.b]);
      bool kR = hasGenK[pc][(u32)bc.c] && isNum(genKVal[pc][(u32)bc.c]);
      bool nL = kL || knownNum[bc.b];
      bool nR = kR || knownNum[(u32)bc.c];
      Inst *x = ld(cur, bc.b), *y = ld(cur, (u32)bc.c);
      Block *fast = cur, *slow = nullptr, *mrg = nullptr;
      if (!(nL && nR)) {
        Inst* ok = nL   ? B.isNumVal(cur, y)
                   : nR ? B.isNumVal(cur, x)
                        : B.bin(cur, Op::And, IT_W, B.isNumVal(cur, x), B.isNumVal(cur, y));
        fast = f->newBlock(nullptr);
        slow = useDeopt ? getDeopt(pc) : f->newBlock(nullptr);
        mrg = useDeopt ? nullptr : f->newBlock(nullptr);
        B.condBr(cur, ok, fast, slow, VM_PROB_LIKELY);
      }
      Inst* fx = kL ? B.cF(fast, asNum(genKVal[pc][bc.b])) : B.bitcastF(fast, x);
      Inst* fy = kR ? B.cF(fast, asNum(genKVal[pc][(u32)bc.c])) : B.bitcastF(fast, y);
      Inst* fr = nullptr;
      if (bc.op == OP_IDIV) {
        fr = B.emitIntrinF64(fast, IN_FLOOR, B.bin(fast, Op::FDiv, IT_F64, fx, fy));
      } else if (bc.op == OP_MOD) {
        Inst* q = B.emitIntrinF64(fast, IN_FLOOR, B.bin(fast, Op::FDiv, IT_F64, fx, fy));
        fr = B.bin(fast, Op::FSub, IT_F64, fx, B.bin(fast, Op::FMul, IT_F64, q, fy));
      } else if (bc.op == OP_POW) {
        fr = B.call(fast, H.get(HID_POW), IT_F64, {fx, fy});
      } else {
        Op fop = bc.op == OP_ADD ? Op::FAdd : bc.op == OP_SUB ? Op::FSub
                                          : bc.op == OP_MUL   ? Op::FMul
                                                              : Op::FDiv;
        fr = B.bin(fast, fop, IT_F64, fx, fy);
      }
      st(fast, bc.a, B.bitcastW(fast, fr));
      if (!mrg) {
        cur = fast;
        knownNum[bc.b] = knownPrim[bc.b] = 1;
        knownNum[(u32)bc.c] = knownPrim[(u32)bc.c] = 1;
        knownNum[bc.a] = knownPrim[bc.a] = 1;
      } else {
        B.br(fast, mrg);
        Inst* prevG = coldPushRoots(slow, pc);
        st(slow, bc.a, B.call(slow, H.get(HID_ARITH), IT_W, {vmA, B.cW(slow, bc.op), x, y}));
        coldPopRoots(slow, prevG);
        B.br(slow, mrg);
        cur = mrg;
        clearKnown();
      }
      break;
    }
    case OP_BAND:
    case OP_BOR:
    case OP_BXOR:
    case OP_SHL:
    case OP_SHR: {
      Inst *x = ld(cur, bc.b), *y = ld(cur, (u32)bc.c);
      Inst* bothNum = B.bin(cur, Op::And, IT_W, B.isNumVal(cur, x), B.isNumVal(cur, y));
      Block *chkInt = f->newBlock(nullptr), *fast = f->newBlock(nullptr);
      Block* slow = useDeopt ? getDeopt(pc) : f->newBlock(nullptr);
      Block* mrg = useDeopt ? nullptr : f->newBlock(nullptr);
      B.condBr(cur, bothNum, chkInt, slow, VM_PROB_LIKELY);
      auto [xi, exX] = B.exactInt(chkInt, B.bitcastF(chkInt, x));
      auto [yi, exY] = B.exactInt(chkInt, B.bitcastF(chkInt, y));
      Inst* ok = B.bin(chkInt, Op::And, IT_W, exX, exY);
      if (bc.op == OP_SHL || bc.op == OP_SHR)
        ok = B.bin(chkInt, Op::And, IT_W, ok, B.cmp(chkInt, Op::LtU, yi, B.cW(chkInt, 64)));
      B.condBr(chkInt, ok, fast, slow, VM_PROB_LIKELY);
      Op iop = bc.op == OP_BAND ? Op::And : bc.op == OP_BOR ? Op::Or
                                        : bc.op == OP_BXOR  ? Op::Xor
                                        : bc.op == OP_SHL   ? Op::Shl
                                                            : Op::ShrL;
      st(fast, bc.a, B.bitcastW(fast, B.iToF(fast, B.bin(fast, iop, IT_W, xi, yi))));
      if (useDeopt) {
        cur = fast;
        knownNum[bc.b] = knownPrim[bc.b] = 1;
        knownNum[(u32)bc.c] = knownPrim[(u32)bc.c] = 1;
        knownNum[bc.a] = knownPrim[bc.a] = 1;
      } else {
        B.br(fast, mrg);
        Inst* prevG = coldPushRoots(slow, pc);
        st(slow, bc.a, B.call(slow, H.get(HID_ARITH), IT_W, {vmA, B.cW(slow, bc.op), x, y}));
        coldPopRoots(slow, prevG);
        B.br(slow, mrg);
        cur = mrg;
        clearKnown();
      }
      break;
    }
    case OP_CONCAT:
      flushRoots(cur, pc);
      st(cur, bc.a, B.call(cur, H.get(HID_CONCAT), IT_W, {vmA, ld(cur, bc.b), ld(cur, (u32)bc.c)}));
      clearKnown();
      break;
    case OP_NEG: {
      Inst* x = ld(cur, bc.b);
      Block* fast = f->newBlock(nullptr);
      Block* slow = useDeopt ? getDeopt(pc) : f->newBlock(nullptr);
      Block* mrg = useDeopt ? nullptr : f->newBlock(nullptr);
      B.condBr(cur, B.isNumVal(cur, x), fast, slow, VM_PROB_LIKELY);
      st(fast, bc.a, B.bitcastW(fast, B.un(fast, Op::FNeg, IT_F64, B.bitcastF(fast, x))));
      if (useDeopt) {
        cur = fast;
      } else {
        B.br(fast, mrg);
        Inst* prevG = coldPushRoots(slow, pc);
        st(slow, bc.a, B.call(slow, H.get(HID_NEG), IT_W, {vmA, x}));
        coldPopRoots(slow, prevG);
        B.br(slow, mrg);
        cur = mrg;
        clearKnown();
      }
      break;
    }
    case OP_BNOT: {
      Inst* x = ld(cur, bc.b);
      Block *chkInt = f->newBlock(nullptr), *fast = f->newBlock(nullptr);
      Block* slow = useDeopt ? getDeopt(pc) : f->newBlock(nullptr);
      Block* mrg = useDeopt ? nullptr : f->newBlock(nullptr);
      B.condBr(cur, B.isNumVal(cur, x), chkInt, slow, VM_PROB_LIKELY);
      auto [xi, exX] = B.exactInt(chkInt, B.bitcastF(chkInt, x));
      B.condBr(chkInt, exX, fast, slow, VM_PROB_LIKELY);
      st(fast, bc.a, B.bitcastW(fast, B.iToF(fast, B.un(fast, Op::Not, IT_W, xi))));
      if (useDeopt) {
        cur = fast;
        knownNum[bc.b] = knownPrim[bc.b] = 1;
        knownNum[bc.a] = knownPrim[bc.a] = 1;
      } else {
        B.br(fast, mrg);
        Inst* prevG = coldPushRoots(slow, pc);
        st(slow, bc.a, B.call(slow, H.get(HID_BNOT), IT_W, {vmA, x}));
        coldPopRoots(slow, prevG);
        B.br(slow, mrg);
        cur = mrg;
        clearKnown();
      }
      break;
    }
    case OP_NOT: {
      if (pc + 1 < nc && !bmap[pc + 1] &&
          (fn->code[pc + 1].op == OP_JMPF || fn->code[pc + 1].op == OP_JMPT) &&
          fn->code[pc + 1].a == bc.a && !isLiveInAt(pc + 2, bc.a) &&
          !isLiveInAt((size_t)((ptrdiff_t)(pc + 1) + 1 + fn->code[pc + 1].c), bc.a)) {
        const BC& jbc = fn->code[pc + 1];
        size_t tPc = (size_t)((ptrdiff_t)(pc + 1) + 1 + jbc.c), fPc = pc + 2;
        saveKnownTo(pc + 1, tPc);
        saveKnownTo(pc + 1, fPc);
        Block *jt = bmap[tPc], *jf = bmap[fPc];
        B.condBr(cur, B.truthy(cur, ld(cur, bc.b)), jbc.op == OP_JMPT ? jf : jt, jbc.op == OP_JMPT ? jt : jf);
        pc++;
        break;
      }
      st(cur, bc.a, B.boxBool(cur, B.cmp(cur, Op::Eq, B.truthy(cur, ld(cur, bc.b)), B.cW(cur, 0))));
      break;
    }
    case OP_EQ:
    case OP_NE: {
      bool fuseBr = (pc + 1 < nc && !bmap[pc + 1] &&
                     (fn->code[pc + 1].op == OP_JMPF || fn->code[pc + 1].op == OP_JMPT) &&
                     fn->code[pc + 1].a == bc.a && !isLiveInAt(pc + 2, bc.a) &&
                     !isLiveInAt((size_t)((ptrdiff_t)(pc + 1) + 1 + fn->code[pc + 1].c), bc.a));
      Block *brTrue = nullptr, *brFalse = nullptr;
      if (fuseBr) {
        const BC& jbc = fn->code[pc + 1];
        Block *jt = bmap[(size_t)((ptrdiff_t)(pc + 1) + 1 + jbc.c)], *jf = bmap[pc + 2];
        brTrue = (jbc.op == OP_JMPT) ? jt : jf;
        brFalse = (jbc.op == OP_JMPT) ? jf : jt;
      }
      // Fast exact bit-compare against known non-NaN numeric / nil / bool constant (zero slow path!)
      auto canBitConst = [&](u64 v) -> bool {
        if (vm.anyCData)
          return isBool(v);
        return isNil(v) || isBool(v) || (isNum(v) && !std::isnan(asNum(v)));
      };
      bool kL = hasGenK[pc][bc.b] && canBitConst(genKVal[pc][bc.b]);
      bool kR = hasGenK[pc][(u32)bc.c] && canBitConst(genKVal[pc][(u32)bc.c]);
      if (kL || kR) {
        u64 cv = kR ? genKVal[pc][(u32)bc.c] : genKVal[pc][bc.b];
        Inst* ov = kR ? ld(cur, bc.b) : ld(cur, (u32)bc.c);
        Inst* eqC = (isNum(cv) && asNum(cv) == 0.0)
                        ? B.cmp(cur, bc.op == OP_EQ ? Op::Eq : Op::Ne, B.bin(cur, Op::And, IT_W, ov, B.cW(cur, 0x7fffffffffffffffLL)), B.cW(cur, 0))
                        : B.cmp(cur, bc.op == OP_EQ ? Op::Eq : Op::Ne, ov, B.cW(cur, (i64)cv));
        if (fuseBr) {
          const BC& jbc = fn->code[pc + 1];
          saveKnownTo(pc + 1, (size_t)((ptrdiff_t)(pc + 1) + 1 + jbc.c));
          saveKnownTo(pc + 1, pc + 2);
          B.condBr(cur, eqC, brTrue, brFalse);
          pc++;
        } else {
          st(cur, bc.a, B.boxBool(cur, eqC));
        }
        break;
      }
      Inst *x = ld(cur, bc.b), *y = ld(cur, (u32)bc.c);
      Inst* bothNum = B.bin(cur, Op::And, IT_W, B.isNumVal(cur, x), B.isNumVal(cur, y));
      Block *fnum = f->newBlock(nullptr), *other = f->newBlock(nullptr), *slow = f->newBlock(nullptr);
      Block* mrg = fuseBr ? nullptr : f->newBlock(nullptr);
      B.condBr(cur, bothNum, fnum, other);
      Inst* fc = B.cmp(fnum, bc.op == OP_EQ ? Op::FEq : Op::FNe, B.bitcastF(fnum, x), B.bitcastF(fnum, y));
      if (fuseBr)
        B.condBr(fnum, fc, brTrue, brFalse);
      else {
        st(fnum, bc.a, B.boxBool(fnum, fc));
        B.br(fnum, mrg);
      }
      Inst* same = B.cmp(other, Op::Eq, x, y);
      Inst* bothTbl = B.bin(other, Op::And, IT_W, B.isTag(other, x, TAG_TBL), B.isTag(other, y, TAG_TBL));
      Inst* slowCond = bothTbl;
      if (vm.anyCData)
        slowCond = B.bin(other, Op::Or, IT_W, slowCond, B.bin(other, Op::Or, IT_W, B.isTag(other, x, TAG_EXT), B.isTag(other, y, TAG_EXT)));
      Inst* needSlow = B.bin(other, Op::And, IT_W, B.cmp(other, Op::Eq, same, B.cW(other, 0)), slowCond);
      Block* fastOther = f->newBlock(nullptr);
      B.condBr(other, needSlow, slow, fastOther, VM_PROB_UNLIKELY);
      Inst* oc = bc.op == OP_EQ ? same : B.cmp(fastOther, Op::Eq, same, B.cW(fastOther, 0));
      if (fuseBr)
        B.condBr(fastOther, oc, brTrue, brFalse);
      else {
        st(fastOther, bc.a, B.boxBool(fastOther, oc));
        B.br(fastOther, mrg);
      }
      Inst* prevG = coldPushRoots(slow, pc);
      Inst* sv = B.call(slow, H.get(HID_CMP), IT_W, {vmA, B.cW(slow, bc.op), x, y});
      coldPopRoots(slow, prevG);
      if (fuseBr) {
        B.condBr(slow, B.truthy(slow, sv), brTrue, brFalse);
        cur = slow;
        pc++;
      } else {
        st(slow, bc.a, sv);
        B.br(slow, mrg);
        cur = mrg;
        clearKnown();
      }
      break;
    }
    case OP_LT:
    case OP_LE: {
      bool fuseBr = (pc + 1 < nc && !bmap[pc + 1] &&
                     (fn->code[pc + 1].op == OP_JMPF || fn->code[pc + 1].op == OP_JMPT) &&
                     fn->code[pc + 1].a == bc.a && !isLiveInAt(pc + 2, bc.a) &&
                     !isLiveInAt((size_t)((ptrdiff_t)(pc + 1) + 1 + fn->code[pc + 1].c), bc.a));
      Block *brTrue = nullptr, *brFalse = nullptr;
      if (fuseBr) {
        const BC& jbc = fn->code[pc + 1];
        Block *jt = bmap[(size_t)((ptrdiff_t)(pc + 1) + 1 + jbc.c)], *jf = bmap[pc + 2];
        brTrue = (jbc.op == OP_JMPT) ? jt : jf;
        brFalse = (jbc.op == OP_JMPT) ? jf : jt;
      }
      bool kL = hasGenK[pc][bc.b] && isNum(genKVal[pc][bc.b]);
      bool kR = hasGenK[pc][(u32)bc.c] && isNum(genKVal[pc][(u32)bc.c]);
      bool nL = kL || knownNum[bc.b];
      bool nR = kR || knownNum[(u32)bc.c];
      Inst *x = ld(cur, bc.b), *y = ld(cur, (u32)bc.c);
      Block *fast = cur, *slow = nullptr, *mrg = nullptr;
      if (!(nL && nR)) {
        Inst* bothNum = nL   ? B.isNumVal(cur, y)
                        : nR ? B.isNumVal(cur, x)
                             : B.bin(cur, Op::And, IT_W, B.isNumVal(cur, x), B.isNumVal(cur, y));
        fast = f->newBlock(nullptr);
        slow = useDeopt ? getDeopt(pc) : f->newBlock(nullptr);
        mrg = (fuseBr || useDeopt) ? nullptr : f->newBlock(nullptr);
        B.condBr(cur, bothNum, fast, slow, VM_PROB_LIKELY);
      }
      Inst* fx = kL ? B.cF(fast, asNum(genKVal[pc][bc.b])) : B.bitcastF(fast, x);
      Inst* fy = kR ? B.cF(fast, asNum(genKVal[pc][(u32)bc.c])) : B.bitcastF(fast, y);
      Inst* fc = B.cmp(fast, bc.op == OP_LT ? Op::FLt : Op::FLe, fx, fy);
      if (fuseBr) {
        if (useDeopt || (nL && nR)) {
          knownNum[bc.b] = knownPrim[bc.b] = 1;
          knownNum[(u32)bc.c] = knownPrim[(u32)bc.c] = 1;
          const BC& jbc = fn->code[pc + 1];
          saveKnownTo(pc + 1, (size_t)((ptrdiff_t)(pc + 1) + 1 + jbc.c));
          saveKnownTo(pc + 1, pc + 2);
        }
        B.condBr(fast, fc, brTrue, brFalse);
        if (useDeopt || (nL && nR)) {
          cur = fast;
          pc++;
          break;
        }
      } else {
        st(fast, bc.a, B.boxBool(fast, fc));
        if (useDeopt || (nL && nR)) {
          cur = fast;
          knownNum[bc.b] = knownPrim[bc.b] = 1;
          knownNum[(u32)bc.c] = knownPrim[(u32)bc.c] = 1;
          knownPrim[bc.a] = 1;
          break;
        }
        B.br(fast, mrg);
      }
      Inst* prevG = coldPushRoots(slow, pc);
      Inst* sv = B.call(slow, H.get(HID_CMP), IT_W, {vmA, B.cW(slow, bc.op), x, y});
      coldPopRoots(slow, prevG);
      if (fuseBr) {
        B.condBr(slow, B.truthy(slow, sv), brTrue, brFalse);
        cur = slow;
        pc++;
      } else {
        st(slow, bc.a, sv);
        B.br(slow, mrg);
        cur = mrg;
        clearKnown();
      }
      break;
    }
    case OP_JMP: {
      size_t tPc = (size_t)((ptrdiff_t)pc + 1 + bc.c);
      saveKnownTo(pc, tPc);
      B.br(cur, bmap[tPc]);
      break;
    }
    case OP_JMPF:
    case OP_JMPT: {
      size_t tPc = (size_t)((ptrdiff_t)pc + 1 + bc.c), fPc = pc + 1;
      saveKnownTo(pc, tPc);
      saveKnownTo(pc, fPc);
      Block *t = bmap[tPc], *fl = bmap[fPc];
      B.condBr(cur, B.truthy(cur, ld(cur, bc.a)), bc.op == OP_JMPT ? t : fl, bc.op == OP_JMPT ? fl : t);
      break;
    }
    case OP_FORPREP: {
      Inst *v0 = ld(cur, bc.a), *v1 = ld(cur, bc.a + 1u), *v2 = ld(cur, bc.a + 2u);
      Inst* ok = B.bin(cur, Op::And, IT_W, B.bin(cur, Op::And, IT_W, B.isNumVal(cur, v0), B.isNumVal(cur, v1)), B.isNumVal(cur, v2));
      Block *slow = useDeopt ? getDeopt(pc) : f->newBlock(nullptr), *go = f->newBlock(nullptr);
      B.condBr(cur, ok, go, slow, VM_PROB_LIKELY);
      if (!useDeopt) {
        B.stOff(slow, callBuf, 0, v0, TC_INT + 3);
        B.stOff(slow, callBuf, 8, v1, TC_INT + 3);
        B.stOff(slow, callBuf, 16, v2, TC_INT + 3);
        B.call(slow, H.get(HID_FORPREP_CHECK), IT_VOID, {vmA, callBuf});
        st(slow, bc.a, B.ldOff(slow, callBuf, 0, IT_W, TC_INT + 3));
        st(slow, bc.a + 1u, B.ldOff(slow, callBuf, 8, IT_W, TC_INT + 3));
        st(slow, bc.a + 2u, B.ldOff(slow, callBuf, 16, IT_W, TC_INT + 3));
        B.br(slow, go);
      }
      B.condBr(go, B.forCond(go, B.bitcastF(go, ld(go, bc.a)), B.bitcastF(go, ld(go, bc.a + 1u)), B.bitcastF(go, ld(go, bc.a + 2u))),
               bmap[pc + 1], bmap[(size_t)((ptrdiff_t)pc + 1 + bc.c)]);
      cur = go;
      break;
    }
    case OP_FORLOOP: {
      Inst *iv = B.bitcastF(cur, ld(cur, bc.a)), *lim = B.bitcastF(cur, ld(cur, bc.a + 1u)), *step = B.bitcastF(cur, ld(cur, bc.a + 2u));
      iv = B.bin(cur, Op::FAdd, IT_F64, iv, step);
      st(cur, bc.a, B.bitcastW(cur, iv));
      B.condBr(cur, B.forCond(cur, iv, lim, step), bmap[(size_t)((ptrdiff_t)pc + 1 + bc.c)], bmap[pc + 1], VM_PROB_LOOP);
      break;
    }
    case OP_TFORLOOP: {
      flushRoots(cur, pc);
      for (u32 k = 0; k < 3; k++)
        B.stOff(cur, callBuf, (i64)k * 8, ld(cur, bc.a + k), TC_INT + 3);
      Inst* cont = B.call(cur, H.get(HID_TFOR_LOOP), IT_W, {vmA, callBuf, B.cW(cur, bc.b)});
      Block *body = f->newBlock(nullptr), *exitB = bmap[pc + 1];
      B.condBr(cur, cont, body, exitB);
      st(body, bc.a + 2u, B.ldOff(body, callBuf, 16, IT_W, TC_INT + 3));
      for (u16 k = 0; k < bc.b; k++)
        st(body, bc.a + 3u + k, B.ldOff(body, callBuf, (i64)(3 + k) * 8, IT_W, TC_INT + 3));
      B.br(body, bmap[(size_t)((ptrdiff_t)pc + 1 + bc.c)]);
      cur = body;
      break;
    }
    case OP_CALL:
    case OP_TAILCALL: {
      bool isTailOp = (bc.op == OP_TAILCALL);
      CallIC* ic = &fn->callICs[(size_t)bc.c];
      Inst* callee = ld(cur, bc.a);
      flushRoots(cur, pc);
      bool isTailRet = isTailOp || (ic->nwant == MULTRET && !ic->hasMultArg && pc + 1 < fn->code.size() && !bmap[pc + 1] &&
                                    fn->code[pc + 1].op == OP_RET && fn->code[pc + 1].b == MULTRET && fn->code[pc + 1].c == 0);
      // Inline fast path for monomorphic string.byte(s, i [, j]) returning 1..4 bytes
      if (!isTailOp && !ic->mega && ic->count == 1 && !ic->hasMultArg && ic->targets[0] == valCFunc(CF_STR_BYTE) &&
          ((bc.b == 2 && ic->nwant == 1) || (bc.b == 3 && ic->nwant >= 1 && ic->nwant <= 4))) {
        Block *slow = f->newBlock(nullptr), *mrg = f->newBlock(nullptr);
        B.guard(cur, B.cmp(cur, Op::Eq, callee, B.cW(cur, (i64)valCFunc(CF_STR_BYTE))), slow);
        Inst* sv = ld(cur, bc.a + 1u);
        B.guard(cur, B.isTag(cur, sv, TAG_STR), slow);
        Inst* iv = ld(cur, bc.a + 2u);
        B.guard(cur, B.isNumVal(cur, iv), slow);
        auto [ii, exI] = B.exactInt(cur, B.bitcastF(cur, iv));
        Inst* ok = B.bin(cur, Op::And, IT_W, exI, B.cmp(cur, Op::LeS, B.cW(cur, 1), ii));
        if (bc.b == 3) {
          Inst* jv = ld(cur, bc.a + 3u);
          B.guard(cur, B.isNumVal(cur, jv), slow);
          auto [ij, exJ] = B.exactInt(cur, B.bitcastF(cur, jv));
          ok = B.bin(cur, Op::And, IT_W, ok,
                     B.bin(cur, Op::And, IT_W, exJ,
                           B.cmp(cur, Op::Eq, ij, B.bin(cur, Op::Add, IT_W, ii, B.cW(cur, (i64)(ic->nwant - 1))))));
        }
        Inst* sp = B.payload(cur, sv);
        Inst* slen = B.ldOff(cur, sp, (i64)offsetof(LuaString, len), IT_W, TC_TBL_HDR);
        Inst* iEnd = (bc.b == 3) ? B.bin(cur, Op::Add, IT_W, ii, B.cW(cur, (i64)(ic->nwant - 1))) : ii;
        ok = B.bin(cur, Op::And, IT_W, ok, B.cmp(cur, Op::LeS, iEnd, slen));
        B.guard(cur, ok, slow);
        Inst* data = B.ldOff(cur, sp, (i64)offsetof(LuaString, ptr), IT_W, TC_TBL_HDR);
        Inst* baseP = B.bin(cur, Op::Add, IT_W, data, B.bin(cur, Op::Sub, IT_W, ii, B.cW(cur, 1)));
        for (u16 k = 0; k < ic->nwant; k++) {
          Inst* bv = B.ld(cur, B.off(cur, baseP, (i64)k), IT_W, TC_TBL_BOOL, 1);
          st(cur, bc.a + k, B.bitcastW(cur, B.iToF(cur, bv)));
        }
        B.br(cur, mrg);
        Inst* prevG = coldPushRoots(slow, pc);
        for (u32 k = 0; k < bc.b; k++)
          B.stOff(slow, callBuf, (i64)k * 8, ld(slow, bc.a + 1u + k), TC_INT + 3);
        Inst* srv = B.call(slow, H.get(HID_CALL), IT_W, {vmA, callee, callBuf, B.cW(slow, bc.b), B.cW(slow, (i64)(uintptr_t)ic)});
        coldPopRoots(slow, prevG);
        if (ic->nwant == 1) {
          st(slow, bc.a, srv);
        } else {
          B.call(slow, H.get(HID_COPY_RETS), IT_VOID, {vmA, callBuf, B.cW(slow, ic->nwant)});
          for (u16 k = 0; k < ic->nwant; k++)
            st(slow, bc.a + k, B.ldOff(slow, callBuf, (i64)k * 8, IT_W, TC_INT + 3));
        }
        B.br(slow, mrg);
        cur = mrg;
        clearKnown();
        break;
      }
      bool hasDispatch = false;
      auto isVarBitIntrin = [](int iid) { return iid == IN_BIT_BAND || iid == IN_BIT_BOR || iid == IN_BIT_BXOR; };
      if (!ic->mega && ic->count > 0 && (ic->nwant <= 1 || ic->nwant == MULTRET || isTailRet)) {
        u32 effArgs = ic->hasMultArg ? (u32)bc.b + 1u : (u32)bc.b;
        for (u8 i = 0; i < ic->count; i++) {
          u64 tgt = ic->targets[i];
          int iid = cfuncToIntrin(tgt);
          if (iid >= 0 && (isVarBitIntrin(iid) ? (effArgs >= 2) : (effArgs == intrinArity(iid))))
            hasDispatch = true;
          else if (!ic->hasMultArg && isFunc(tgt)) {
            LuaProto* tp = asClosure(tgt)->proto;
            if (batchMap.count(tp) || extJitSyms.count(tp))
              hasDispatch = true;
          }
        }
      }
      if (hasDispatch) {
        // Speculative polymorphic direct dispatch (up to 4 targets, including tail-return & mult-arg intrinsics!)
        Block* slow = useDeopt ? getDeopt(pc) : f->newBlock(nullptr);
        Block* mrg = isTailRet ? nullptr : f->newBlock(nullptr);
        Block* curC = cur;
        bool anyEmitted = false;
        u32 effArgs = ic->hasMultArg ? (u32)bc.b + 1u : (u32)bc.b;
        for (u8 i = 0; i < ic->count; i++) {
          u64 tgt = ic->targets[i];
          int iid = cfuncToIntrin(tgt);
          if (iid >= 0 && (isVarBitIntrin(iid) ? (effArgs >= 2) : (effArgs == intrinArity(iid)))) {
            anyEmitted = true;
            Block *hit = f->newBlock(nullptr), *miss = (i + 1 < ic->count) ? f->newBlock(nullptr) : slow;
            Block* chk = curC;
            Inst* cond = B.cmp(chk, Op::Eq, callee, B.cW(chk, (i64)tgt));
            if (ic->hasMultArg) {
              Inst* nr = B.ld(chk, B.cW(chk, (i64)(uintptr_t)&vm.nret), IT_W, TC_VM_STATE, 4);
              cond = B.bin(chk, Op::And, IT_W, cond, B.cmp(chk, Op::Eq, nr, B.cW(chk, 1)));
            }
            Block* chkArgs = f->newBlock(nullptr);
            B.condBr(chk, cond, chkArgs, miss, miss == slow ? VM_PROB_LIKELY : 0);
            std::vector<Inst*> argVals(effArgs);
            for (u32 k = 0; k < bc.b; k++)
              argVals[k] = ld(chkArgs, bc.a + 1u + k);
            if (ic->hasMultArg)
              argVals[bc.b] = B.ld(chkArgs, B.ld(chkArgs, B.cW(chkArgs, (i64)(uintptr_t)&vm.retBufData), IT_W, TC_VM_STATE), IT_W, TC_VM_STATE);
            Inst* allNum = B.isNumVal(chkArgs, argVals[0]);
            for (u32 k = 1; k < effArgs; k++)
              allNum = B.bin(chkArgs, Op::And, IT_W, allNum, B.isNumVal(chkArgs, argVals[k]));
            if (iid >= IN_BIT_TOBIT) {
              static constexpr double kLim = 4611686018427387904.0;
              Block* chkR = f->newBlock(nullptr);
              B.condBr(chkArgs, allNum, chkR, miss, VM_PROB_LIKELY);
              Inst* rOk = B.cmp(chkR, Op::FLt, B.un(chkR, Op::FAbs, IT_F64, B.bitcastF(chkR, argVals[0])), B.cF(chkR, kLim));
              for (u32 k = 1; k < effArgs; k++)
                rOk = B.bin(chkR, Op::And, IT_W, rOk,
                            B.cmp(chkR, Op::FLt, B.un(chkR, Op::FAbs, IT_F64, B.bitcastF(chkR, argVals[k])), B.cF(chkR, kLim)));
              B.condBr(chkR, rOk, hit, miss, VM_PROB_LIKELY);
            } else {
              B.condBr(chkArgs, allNum, hit, miss, VM_PROB_LIKELY);
            }
            Inst* fr = (iid == IN_SIN)   ? B.call(hit, H.get(HID_SIN), IT_F64, {B.bitcastF(hit, argVals[0])})
                       : (iid == IN_COS) ? B.call(hit, H.get(HID_COS), IT_F64, {B.bitcastF(hit, argVals[0])})
                                         : B.emitIntrinF64(hit, iid, B.bitcastF(hit, argVals[0]),
                                                           effArgs >= 2 ? B.bitcastF(hit, argVals[1]) : nullptr);
            for (u32 k = 2; k < effArgs; k++)
              fr = B.emitIntrinF64(hit, iid, fr, B.bitcastF(hit, argVals[k]));
            Inst* boxed = B.bitcastW(hit, fr);
            if (isTailRet) {
              B.st(hit, B.cW(hit, (i64)(uintptr_t)&vm.nret), B.cW(hit, 1), TC_VM_STATE, 4);
              emitRetVal(hit, boxed);
            } else {
              if (ic->nwant == 1)
                st(hit, bc.a, boxed);
              else if (ic->nwant == MULTRET) {
                B.st(hit, B.cW(hit, (i64)(uintptr_t)&vm.nret), B.cW(hit, 1), TC_VM_STATE, 4);
                B.st(hit, B.ld(hit, B.cW(hit, (i64)(uintptr_t)&vm.retBufData), IT_W, TC_VM_STATE), boxed, TC_VM_STATE);
              }
              B.br(hit, mrg);
            }
            curC = miss;
            continue;
          }
          if (ic->hasMultArg || !isFunc(tgt))
            continue;
          LuaProto* tp = asClosure(tgt)->proto;
          auto bit = batchMap.find(tp);
          auto eit = extJitSyms.find(tp);
          if (bit == batchMap.end() && eit == extJitSyms.end())
            continue;
          anyEmitted = true;
          Block *hit = f->newBlock(nullptr), *miss = (i + 1 < ic->count) ? f->newBlock(nullptr) : slow;
          Inst* clp = nullptr;
          if (tp->singleClosure == asClosure(tgt)) {
            B.condBr(curC, B.cmp(curC, Op::Eq, callee, B.cW(curC, (i64)tgt)), hit, miss, miss == slow ? VM_PROB_LIKELY : 0);
            clp = B.cW(hit, (i64)(uintptr_t)asClosure(tgt));
          } else {
            Block* chkP = f->newBlock(nullptr);
            B.condBr(curC, B.isTag(curC, callee, TAG_FUNC), chkP, miss, VM_PROB_LIKELY);
            clp = B.payload(chkP, callee);
            Inst* pr = B.ldOff(chkP, clp, (i64)offsetof(LuaClosure, proto), IT_W, TC_CL_META);
            B.condBr(chkP, B.cmp(chkP, Op::Eq, pr, B.cW(chkP, (i64)(uintptr_t)tp)), hit, miss, VM_PROB_LIKELY);
          }
          Inst* rv = nullptr;
          if (bit != batchMap.end() && bit->second.fixedArity) {
            std::vector<Inst*> ca = {vmA, clp};
            for (u32 k = 0; k < tp->nparams; k++)
              ca.push_back(k < bc.b ? ld(hit, bc.a + 1u + k) : B.cW(hit, (i64)TAG_NIL));
            if (bit->second.hasOsrParam)
              ca.push_back(B.cW(hit, 0));
            Inst* call = f->emitEnd(hit, Op::Call, IT_W);
            call->imm = bit->second.fastIdx;
            for (Inst* a : ca)
              addArg(call, a);
            rv = call;
          } else {
            u32 calleeIdx = (bit != batchMap.end()) ? bit->second.fastIdx : eit->second;
            for (u32 k = 0; k < bc.b; k++)
              B.stOff(hit, callBuf, (i64)k * 8, ld(hit, bc.a + 1u + k), TC_INT + 3);
            rv = B.call(hit, calleeIdx, IT_W, {vmA, clp, callBuf, B.cW(hit, bc.b)});
          }
          if (isTailRet) {
            emitRetVal(hit, rv);
          } else {
            if (ic->nwant == 1) {
              st(hit, bc.a, rv);
            } else if (ic->nwant == MULTRET) {
              bool directToNewArr = (useDeopt && ic->count == 1 && isSingleRetProto(tp) &&
                                     pc + 2 < nc && !bmap[pc + 1] && !bmap[pc + 2] &&
                                     fn->code[pc + 1].op == OP_NEWARR && fn->code[pc + 1].b >= 1 && fn->code[pc + 1].b <= 3 &&
                                     fn->code[pc + 2].op == OP_SETLIST && fn->code[pc + 2].a == fn->code[pc + 1].a &&
                                     fn->code[pc + 2].b == fn->code[pc + 1].b + 1u && fn->code[pc + 2].c == 0);
              if (directToNewArr)
                pendingMultRet = rv;
              else
                B.st(hit, B.ld(hit, B.cW(hit, (i64)(uintptr_t)&vm.retBufData), IT_W, TC_VM_STATE), rv, TC_VM_STATE);
            }
            B.br(hit, mrg);
          }
          curC = miss;
        }
        if (anyEmitted) {
          if (curC != slow)
            B.br(curC, slow);
          if (!useDeopt) {
            Inst* prevG = coldPushRoots(slow, pc);
            for (u32 k = 0; k < bc.b; k++)
              B.stOff(slow, callBuf, (i64)k * 8, ld(slow, bc.a + 1u + k), TC_INT + 3);
            Inst* srv = B.call(slow, H.get(ic->hasMultArg ? HID_CALL_MULT : HID_CALL), IT_W,
                               {vmA, callee, callBuf, B.cW(slow, bc.b), B.cW(slow, (i64)(uintptr_t)ic)});
            coldPopRoots(slow, prevG);
            if (isTailRet) {
              emitRetVal(slow, srv);
              cur = slow;
              if (!isTailOp)
                pc++;
            } else {
              if (ic->nwant == 1)
                st(slow, bc.a, srv);
              B.br(slow, mrg);
              cur = mrg;
            }
          } else if (isTailRet) {
            cur = slow;
            if (!isTailOp)
              pc++;
          } else {
            cur = mrg;
          }
          clearKnown();
          break;
        }
      }
      // General call path (including MULTRET / multi-want / uncached / cold unexecuted branch)
      Inst* prevG = coldPushRoots(cur, pc);
      for (u32 k = 0; k < bc.b; k++)
        B.stOff(cur, callBuf, (i64)k * 8, ld(cur, bc.a + 1u + k), TC_INT + 3);
      Inst* rv = B.call(cur, H.get(ic->hasMultArg ? HID_CALL_MULT : HID_CALL), IT_W,
                        {vmA, callee, callBuf, B.cW(cur, bc.b), B.cW(cur, (i64)(uintptr_t)ic)});
      coldPopRoots(cur, prevG);
      if (isTailOp) {
        emitRetVal(cur, rv);
      } else if (ic->nwant == 1) {
        st(cur, bc.a, rv);
      } else if (ic->nwant > 1 && ic->nwant != MULTRET) {
        B.call(cur, H.get(HID_COPY_RETS), IT_VOID, {vmA, callBuf, B.cW(cur, ic->nwant)});
        for (u16 k = 0; k < ic->nwant; k++)
          st(cur, bc.a + k, B.ldOff(cur, callBuf, (i64)k * 8, IT_W, TC_INT + 3));
      }
      clearKnown();
      break;
    }
    case OP_VARARG:
      if (!fixedArity) {
        if (bc.b == MULTRET) {
          B.call(cur, H.get(HID_VARARG), IT_VOID, {vmA, argsP, nargs, B.cW(cur, fn->nparams), callBuf, B.cW(cur, MULTRET)});
        } else {
          B.call(cur, H.get(HID_VARARG), IT_VOID, {vmA, argsP, nargs, B.cW(cur, fn->nparams), callBuf, B.cW(cur, bc.b)});
          for (u16 k = 0; k < bc.b; k++)
            st(cur, bc.a + k, B.ldOff(cur, callBuf, (i64)k * 8, IT_W, TC_INT + 3));
        }
      }
      break;
    case OP_INTRIN: {
      u32 ar = intrinArity(bc.c);
      Inst* a0 = ld(cur, bc.b);
      Inst* a1 = ar == 2 ? ld(cur, bc.b + 1u) : B.cW(cur, (i64)TAG_NIL);
      Inst* ok = B.isNumVal(cur, a0);
      if (ar == 2)
        ok = B.bin(cur, Op::And, IT_W, ok, B.isNumVal(cur, a1));
      Block *fast = f->newBlock(nullptr), *slow = f->newBlock(nullptr), *mrg = f->newBlock(nullptr);
      if (bc.c >= IN_BIT_TOBIT) {
        static constexpr double kLim = 4611686018427387904.0;
        Block* chkR = f->newBlock(nullptr);
        B.condBr(cur, ok, chkR, slow, VM_PROB_LIKELY);
        Inst* rOk = B.cmp(chkR, Op::FLt, B.un(chkR, Op::FAbs, IT_F64, B.bitcastF(chkR, a0)), B.cF(chkR, kLim));
        if (ar == 2)
          rOk = B.bin(chkR, Op::And, IT_W, rOk,
                      B.cmp(chkR, Op::FLt, B.un(chkR, Op::FAbs, IT_F64, B.bitcastF(chkR, a1)), B.cF(chkR, kLim)));
        B.condBr(chkR, rOk, fast, slow, VM_PROB_LIKELY);
      } else {
        B.condBr(cur, ok, fast, slow, VM_PROB_LIKELY);
      }
      Inst* fr = (bc.c == IN_SIN)   ? B.call(fast, H.get(HID_SIN), IT_F64, {B.bitcastF(fast, a0)})
                 : (bc.c == IN_COS) ? B.call(fast, H.get(HID_COS), IT_F64, {B.bitcastF(fast, a0)})
                                    : B.emitIntrinF64(fast, bc.c, B.bitcastF(fast, a0), ar == 2 ? B.bitcastF(fast, a1) : nullptr);
      st(fast, bc.a, B.bitcastW(fast, fr));
      B.br(fast, mrg);
      st(slow, bc.a, B.call(slow, H.get(HID_INTRIN), IT_W, {vmA, B.cW(slow, bc.c), a0, a1}));
      B.br(slow, mrg);
      cur = mrg;
      break;
    }
    case OP_RET:
      if (bc.b == 0) {
        if (needsNret)
          B.st(cur, B.cW(cur, (i64)(uintptr_t)&vm.nret), B.cW(cur, 0), TC_VM_STATE, 4);
        emitRetVal(cur, B.cW(cur, (i64)TAG_NIL));
      } else if (bc.b == 1) {
        Inst* r = ld(cur, bc.a);
        if (needsNret)
          B.st(cur, B.cW(cur, (i64)(uintptr_t)&vm.nret), B.cW(cur, 1), TC_VM_STATE, 4);
        emitRetVal(cur, r);
      } else if (bc.b == MULTRET) {
        u32 pre = (u32)bc.c;
        for (u32 k = 0; k < pre; k++)
          B.stOff(cur, callBuf, (i64)k * 8, ld(cur, bc.a + k), TC_INT + 3);
        emitRetVal(cur, B.call(cur, H.get(HID_STORE_RETS_MULT), IT_W, {vmA, callBuf, B.cW(cur, pre)}));
      } else {
        for (u16 k = 0; k < bc.b; k++)
          B.stOff(cur, callBuf, (i64)k * 8, ld(cur, bc.a + k), TC_INT + 3);
        B.call(cur, H.get(HID_STORE_RETS), IT_VOID, {vmA, callBuf, B.cW(cur, bc.b)});
        emitRetVal(cur, ld(cur, bc.a));
      }
      break;
    }
  }
  if (deoptBB) {
    Inst* drv = B.call(deoptBB, H.get(HID_DEOPT), IT_W, {vmA, clA, deoptBuf, B.ld(deoptBB, deoptPcSlot, IT_W, TC_INT + 3), B.cW(deoptBB, fastCanGC ? 0 : 1)});
    emitRetVal(deoptBB, drv);
  }
  if (!cur->term()) {
    if (needsNret)
      B.st(cur, B.cW(cur, (i64)(uintptr_t)&vm.nret), B.cW(cur, 0), TC_VM_STATE, 4);
    emitRetVal(cur, B.cW(cur, (i64)TAG_NIL));
  }
  for (Block* bb : bmap)
    if (bb && !bb->term())
      emitRetVal(bb, B.cW(bb, (i64)TAG_NIL));
}

static void emitFixedWrapper(IRFunc* f, LuaProto* fn, u32 fastIdx, bool hasOsrParam = false) {
  IRBuilder B{f};
  Block* cur = f->newBlock(nullptr);
  Inst *vmA = B.arg(cur, 0, IT_W), *clA = B.arg(cur, 1, IT_W), *argsP = B.arg(cur, 2, IT_W), *nargs = B.arg(cur, 3, IT_W);
  std::vector<Inst*> pSlots(fn->nparams);
  for (u32 p = 0; p < fn->nparams; p++) {
    pSlots[p] = B.slot(cur);
    B.st(cur, pSlots[p], B.cW(cur, (i64)TAG_NIL), TC_INT + 3);
  }
  for (u32 p = 0; p < fn->nparams; p++) {
    Block *lb = f->newBlock(nullptr), *nb = f->newBlock(nullptr);
    B.condBr(cur, B.cmp(cur, Op::LtU, B.cW(cur, p), nargs), lb, nb, VM_PROB_LIKELY);
    B.st(lb, pSlots[p], B.ldOff(lb, argsP, (i64)p * 8, IT_W, TC_INT + 3), TC_INT + 3);
    B.br(lb, nb);
    cur = nb;
  }
  std::vector<Inst*> ca = {vmA, clA};
  for (u32 p = 0; p < fn->nparams; p++)
    ca.push_back(B.ld(cur, pSlots[p], IT_W, TC_INT + 3));
  if (hasOsrParam)
    ca.push_back(B.cW(cur, 0));
  Inst* call = f->emitEnd(cur, Op::Call, IT_W);
  call->imm = fastIdx;
  for (Inst* a : ca)
    addArg(call, a);
  B.ret(cur, call);
}

static void emitGenOsrWrapper(IRFunc* f, LuaProto* fn, u32 fastIdx) {
  IRBuilder B{f};
  Block* cur = f->newBlock(nullptr);
  Inst *vmA = B.arg(cur, 0, IT_W), *clA = B.arg(cur, 1, IT_W), *regP = B.arg(cur, 2, IT_W);
  (void)B.arg(cur, 3, IT_W);
  Inst* cNil = B.cW(cur, (i64)TAG_NIL);
  Inst* call = f->emitEnd(cur, Op::Call, IT_W);
  call->imm = fastIdx;
  addArg(call, vmA);
  addArg(call, clA);
  for (u32 p = 0; p < fn->nparams; p++)
    addArg(call, cNil);
  addArg(call, regP);
  B.ret(cur, call);
}

JitEntryFn VM::jitCompile(LuaProto* root, i32 osrHeadPc) {
  root->jitTried = true;
  if (!target || root->capturesOwnLocals || root->hasCustomEnv)
    return nullptr;
  // Keep potentially recursive / unwarmed tail-call functions in the O(1)-stack interpreter
  auto isUnsafeTail = [](LuaProto* p, bool checkUncached) -> bool {
    if (!p->hasTailCall)
      return false;
    if (checkUncached) {
      for (const BC& bc : p->code) {
        if (bc.op != OP_TAILCALL)
          continue;
        const CallIC& ic = p->callICs[(size_t)bc.c];
        if (ic.count == 0 || ic.mega)
          return true;
      }
    }
    std::unordered_set<LuaProto*> seen;
    std::vector<LuaProto*> work = {p};
    while (!work.empty()) {
      LuaProto* cur = work.back();
      work.pop_back();
      for (const BC& bc : cur->code) {
        if (bc.op != OP_TAILCALL)
          continue;
        const CallIC& ic = cur->callICs[(size_t)bc.c];
        for (u8 i = 0; i < ic.count; i++) {
          if (!isFunc(ic.targets[i]))
            continue;
          LuaProto* tp = asClosure(ic.targets[i])->proto;
          if (tp == p)
            return true;
          if (seen.insert(tp).second)
            work.push_back(tp);
        }
      }
    }
    return false;
  };
  IRModule M;
  vmInitModule(M, *target);
  Vec<JitSym> syms;
  std::deque<std::string> symNames;
  HostDecls H(M, syms);

  std::unordered_map<LuaProto*, NumInfo> allInfo;
  std::unordered_map<LuaProto*, std::vector<NumCallSite>> allCalls;
  LuaClosure* rootCl = root->singleClosure;
  // Find any closure of root if multiple exist (e.g., rand() in scimark)
  if (!rootCl) {
    clPool.forEachChunk([&](LuaClosure* c, size_t n) {
      if (rootCl)
        return;
      for (size_t i = 0; i < n; i++)
        if ((c[i].flags & 2u) && c[i].proto == root) {
          rootCl = &c[i];
          break;
        }
    });
  }

  std::vector<std::pair<LuaProto*, std::string>> entries;
  if (osrHeadPc < 0 && rootCl && analyzeNumeric(*this, root, rootCl, allInfo, allCalls)) {
    auto numIdx = emitNumericBatch(*this, M, root, rootCl, allInfo, allCalls, "lua_num_", H);
    IRFunc* ef = vmAddIRFunc(M, "lua_entry_0", IT_W, {IT_W, IT_W, IT_W, IT_W}, true);
    ef->nothrow = true;
    emitNumericWrapper(*this, ef, root, rootCl, allInfo[root], allInfo, numIdx[root], H);
    entries.push_back({root, "lua_entry_0"});
    root->isNumeric = true;
  } else {
    if (isUnsafeTail(root, true))
      return nullptr;
    // Let functions with calls warm up their CallICs/PropICs on call #1 before compiling general JIT
    if (!forceJit && osrHeadPc < 0 && root->callCount < jitThreshold && !root->callICs.empty()) {
      root->jitTried = false;
      return nullptr;
    }
    // General JIT batch: BFS-collect reachable observed CallIC callees (up to 32 protos)
    // for loop roots (so Scheduler:schedule inlines all richards methods in ONE module);
    // for non-loop roots, compile just root + external JIT syms to avoid redundant compilations!
    std::vector<LuaProto*> batch = {root};
    std::unordered_set<LuaProto*> inBatch = {root};
    std::unordered_map<LuaProto*, u32> extJitSyms;
    size_t maxBatch = root->hasLoops ? 32 : 1;
    for (size_t q = 0; q < batch.size(); q++) {
      LuaProto* cur = batch[q];
      for (const CallIC& cic : cur->callICs) {
        if (cic.mega || cic.hasMultArg || (cic.nwant > 1 && cic.nwant != MULTRET))
          continue;
        for (u8 i = 0; i < cic.count; i++) {
          if (!isFunc(cic.targets[i]))
            continue;
          LuaProto* cp = asClosure(cic.targets[i])->proto;
          if (cp->capturesOwnLocals || cp->hasCustomEnv || isUnsafeTail(cp, false))
            continue;
          if (!inBatch.count(cp) && batch.size() < maxBatch && (cp->code.size() <= 120 || !cp->jitEntry)) {
            inBatch.insert(cp);
            batch.push_back(cp);
            continue;
          }
          if (cp->jitEntry && !inBatch.count(cp) && !extJitSyms.count(cp)) {
            symNames.push_back("lua_ext_" + std::to_string(extJitSyms.size()));
            const char* sn = symNames.back().c_str();
            syms.push(JitSym{sn, (void*)cp->jitEntry});
            extJitSyms[cp] = vmAddIRFunc(M, sn, IT_W, {IT_W, IT_W, IT_W, IT_W}, false)->index;
          }
        }
      }
    }

    std::unordered_map<LuaProto*, BatchEntry> batchMap;
    for (size_t i = 0; i < batch.size(); i++) {
      LuaProto* fn = batch[i];
      bool fixed = !fn->isVararg && fn->nparams <= 6;
      if (fixed) {
        bool useOsr = (i == 0 && osrHeadPc >= 0);
        std::string nm = "lua_g_" + std::to_string(i);
        IRFunc* gf = vmAddIRFunc(M, nm.c_str(), IT_W, {IT_W, IT_W}, false);
        for (u32 p = 0; p < fn->nparams; p++)
          gf->paramTy.push(IT_W);
        if (useOsr)
          gf->paramTy.push(IT_W);
        gf->nparams = gf->paramTy.n;
        gf->nothrow = true;
        if (i > 0 && batch.size() > 4 && fn->code.size() > 30)
          gf->noinline = true;
        batchMap[fn] = {fn, gf->index, true, false, i == 0, useOsr};
      } else {
        std::string nm = "lua_e_" + std::to_string(i);
        IRFunc* gf = vmAddIRFunc(M, nm.c_str(), IT_W, {IT_W, IT_W, IT_W, IT_W}, true);
        gf->nothrow = true;
        batchMap[fn] = {fn, gf->index, false, false, true, false};
      }
    }
    // Compute which batch functions need to maintain `vm.nret` (only root, vararg entries,
    // callees invoked with nwant > 1 or non-tail MULTRET, and transitive tail-call targets of those)
    for (LuaProto* fn : batch) {
      for (size_t pc = 0; pc < fn->code.size(); pc++) {
        const BC& bc = fn->code[pc];
        if (bc.op != OP_CALL && bc.op != OP_TAILCALL)
          continue;
        const CallIC& ic = fn->callICs[(size_t)bc.c];
        bool isTail = (bc.op == OP_TAILCALL) || (ic.nwant == MULTRET && !ic.hasMultArg && pc + 1 < fn->code.size() &&
                                                 fn->code[pc + 1].op == OP_RET && fn->code[pc + 1].b == MULTRET && fn->code[pc + 1].c == 0);
        if (ic.nwant > 1 && !isTail) {
          for (u8 i = 0; i < ic.count; i++)
            if (isFunc(ic.targets[i]))
              if (auto it = batchMap.find(asClosure(ic.targets[i])->proto); it != batchMap.end())
                it->second.needsNret = true;
        }
      }
    }
    for (bool chg = true; chg;) {
      chg = false;
      for (LuaProto* fn : batch) {
        if (!batchMap[fn].needsNret)
          continue;
        for (size_t pc = 0; pc < fn->code.size(); pc++) {
          const BC& bc = fn->code[pc];
          if (bc.op != OP_CALL && bc.op != OP_TAILCALL)
            continue;
          const CallIC& ic = fn->callICs[(size_t)bc.c];
          bool isTail = (bc.op == OP_TAILCALL) || (ic.nwant == MULTRET && !ic.hasMultArg && pc + 1 < fn->code.size() &&
                                                   fn->code[pc + 1].op == OP_RET && fn->code[pc + 1].b == MULTRET && fn->code[pc + 1].c == 0);
          if (!isTail)
            continue;
          for (u8 i = 0; i < ic.count; i++)
            if (isFunc(ic.targets[i]))
              if (auto it = batchMap.find(asClosure(ic.targets[i])->proto); it != batchMap.end() && !it->second.needsNret) {
                it->second.needsNret = true;
                chg = true;
              }
        }
      }
    }
    // Transitive fast-path GC-freedom analysis across the batch
    for (LuaProto* fn : batch) {
      bool canGC = fn->hasTBC;
      for (size_t pc = 0; pc < fn->code.size() && !canGC; pc++) {
        const BC& bc = fn->code[pc];
        if (bc.op == OP_NEWTABLE || bc.op == OP_NEWARR || bc.op == OP_CLOSURE ||
            bc.op == OP_CONCAT || bc.op == OP_SETLIST || bc.op == OP_TFORLOOP || bc.op == OP_LEN ||
            bc.op == OP_TBC) {
          canGC = true;
        } else if (bc.op == OP_GETFIELD || bc.op == OP_SELF) {
          const PropIC& ic = fn->propICs[(size_t)bc.c];
          if (ic.mega)
            canGC = true;
        } else if (bc.op == OP_SETFIELD) {
          const PropIC& ic = fn->propICs[bc.b];
          if (ic.mega)
            canGC = true;
        } else if (bc.op == OP_CALL || bc.op == OP_TAILCALL) {
          const CallIC& ic = fn->callICs[(size_t)bc.c];
          bool isTail = (bc.op == OP_TAILCALL) || (ic.nwant == MULTRET && !ic.hasMultArg && pc + 1 < fn->code.size() &&
                                                   fn->code[pc + 1].op == OP_RET && fn->code[pc + 1].b == MULTRET && fn->code[pc + 1].c == 0);
          if (ic.count == 0)
            continue;
          if (ic.hasMultArg || ic.mega || (ic.nwant > 1 && !isTail)) {
            canGC = true;
          } else {
            for (u8 i = 0; i < ic.count; i++) {
              u64 tgt = ic.targets[i];
              int iid = cfuncToIntrin(tgt);
              if (iid >= 0 && bc.b == intrinArity(iid))
                continue;
              if (isFunc(tgt) && batchMap.count(asClosure(tgt)->proto))
                continue;
              canGC = true;
              break;
            }
          }
        }
      }
      batchMap[fn].fastCanGC = canGC;
    }
    for (bool chg = true; chg;) {
      chg = false;
      for (LuaProto* fn : batch) {
        if (batchMap[fn].fastCanGC)
          continue;
        for (const BC& bc : fn->code) {
          if (bc.op != OP_CALL && bc.op != OP_TAILCALL)
            continue;
          const CallIC& ic = fn->callICs[(size_t)bc.c];
          for (u8 i = 0; i < ic.count; i++) {
            if (isFunc(ic.targets[i])) {
              auto it = batchMap.find(asClosure(ic.targets[i])->proto);
              if (it != batchMap.end() && it->second.fastCanGC) {
                batchMap[fn].fastCanGC = true;
                chg = true;
                break;
              }
            }
          }
          if (batchMap[fn].fastCanGC)
            break;
        }
      }
    }
    for (size_t i = 0; i < batch.size(); i++) {
      LuaProto* fn = batch[i];
      const BatchEntry& be = batchMap[fn];
      emitGeneralFunc(*this, M.funcs[be.fastIdx], fn, be.fixedArity, be.fastCanGC, be.needsNret, be.hasOsrParam ? osrHeadPc : -1, batchMap, extJitSyms, H);
      if (i == 0 || !be.fixedArity) {
        std::string en = "lua_e_" + std::to_string(i);
        if (be.fixedArity)
          emitFixedWrapper(vmAddIRFunc(M, en.c_str(), IT_W, {IT_W, IT_W, IT_W, IT_W}, true), fn, be.fastIdx, be.hasOsrParam);
        entries.push_back({fn, en});
        if (be.hasOsrParam) {
          IRFunc* of = vmAddIRFunc(M, "lua_osr_0", IT_W, {IT_W, IT_W, IT_W, IT_W}, true);
          of->nothrow = true;
          emitGenOsrWrapper(of, fn, be.fastIdx);
        }
      }
    }
  }

  CompileOptions opt;
  opt.optLevel = 2;
  opt.strictAlias = 1;
  opt.mathErrno = false;
  opt.assoc = 1;
  opt.contract = 0;
  opt.verifyIr = verifyIr;
  opt.dumpIr = dumpIr;
  if (!root->isNumeric) {
    opt.unroll = 0;
    opt.noLoopVec = true;
    opt.noSlp = true;
  }
  auto img = std::make_unique<JitImage>();
  Obj o;
  StrBuf err;
  if (!jitCompileIR(M, *target, opt, *img, o, &err, &syms)) {
    std::fprintf(stderr, "luajit: JIT failed for '%s': %s\n", root->name.c_str(), err.c_str());
    return nullptr;
  }
  for (auto& e : entries)
    if (void* p = img->lookup(o, e.second.c_str())) {
      e.first->jitEntry = (JitEntryFn)p;
      e.first->jitTried = true;
      jitCompiled++;
    }
  JitEntryFn osrEntry = nullptr;
  if (!root->isNumeric && osrHeadPc >= 0)
    osrEntry = (JitEntryFn)img->lookup(o, "lua_osr_0");
  jitImages.push_back(std::move(img));
  return osrEntry;
}

JitEntryFn VM::jitCompileForOsr(LuaProto* fn, LuaClosure* cl, size_t lpc, u64* R) {
  if (!target || lpc >= fn->code.size() || fn->hasTBC)
    return nullptr;
  const BC& lbc = fn->code[lpc];
  if (lbc.op != OP_FORLOOP)
    return nullptr;
  ptrdiff_t bs = (ptrdiff_t)lpc + 1 + lbc.c;
  if (bs <= 0 || (size_t)bs > lpc)
    return nullptr;
  size_t bodyStart = (size_t)bs;
  const BC& pbc = fn->code[bodyStart - 1];
  if (pbc.op != OP_FORPREP || pbc.a != lbc.a)
    return nullptr;
  u32 iv = lbc.a;
  if (iv + 2 >= fn->nregs)
    return nullptr;
  if (!fn->upvalDescs.empty() && fn->singleClosure != cl)
    return nullptr;

  std::vector<u8> rd(fn->nregs, 0), wr(fn->nregs, 0), rbw(fn->nregs, 0);
  auto markR = [&](u32 r) {
    if (r < fn->nregs) {
      if (!wr[r])
        rbw[r] = 1;
      rd[r] = 1;
    }
  };
  auto markW = [&](u32 r) {
    if (r < fn->nregs)
      wr[r] = 1;
  };
  for (size_t pc = bodyStart; pc < lpc; pc++) {
    const BC& bc = fn->code[pc];
    switch (bc.op) {
    case OP_LOADK:
    case OP_GETGLOBAL:
    case OP_GETUPVAL:
    case OP_NEWTABLE:
      markW(bc.a);
      break;
    case OP_MOVE:
    case OP_NEG:
    case OP_BNOT:
    case OP_NOT:
    case OP_LEN:
    case OP_GETI:
    case OP_GETFIELD:
      markR(bc.b);
      markW(bc.a);
      break;
    case OP_ADD:
    case OP_SUB:
    case OP_MUL:
    case OP_DIV:
    case OP_IDIV:
    case OP_MOD:
    case OP_POW:
    case OP_BAND:
    case OP_BOR:
    case OP_BXOR:
    case OP_SHL:
    case OP_SHR:
    case OP_EQ:
    case OP_NE:
    case OP_LT:
    case OP_LE:
    case OP_GETTABLE:
      markR(bc.b);
      markR((u32)bc.c);
      markW(bc.a);
      break;
    case OP_SETTABLE:
      markR(bc.a);
      markR(bc.b);
      markR((u32)bc.c);
      break;
    case OP_SETI:
    case OP_SETFIELD:
      markR(bc.a);
      markR((u32)bc.c);
      break;
    case OP_JMP: {
      ptrdiff_t tgt = (ptrdiff_t)pc + 1 + bc.c;
      if (tgt < (ptrdiff_t)bodyStart || tgt > (ptrdiff_t)lpc + 1)
        return nullptr;
      break;
    }
    case OP_JMPF:
    case OP_JMPT: {
      ptrdiff_t tgt = (ptrdiff_t)pc + 1 + bc.c;
      if (tgt < (ptrdiff_t)bodyStart || tgt > (ptrdiff_t)lpc + 1)
        return nullptr;
      markR(bc.a);
      break;
    }
    case OP_FORPREP:
    case OP_FORLOOP: {
      ptrdiff_t tgt = (ptrdiff_t)pc + 1 + bc.c;
      if (tgt < (ptrdiff_t)bodyStart || tgt > (ptrdiff_t)lpc + 1)
        return nullptr;
      markR(bc.a);
      markR(bc.a + 1u);
      markR(bc.a + 2u);
      markW(bc.a);
      break;
    }
    case OP_CALL: {
      const CallIC& ic = fn->callICs[(size_t)bc.c];
      if (ic.nwant > 1 && ic.nwant != MULTRET)
        return nullptr;
      if (ic.hasMultArg) {
        if (pc == bodyStart || fn->code[pc - 1].op != OP_CALL)
          return nullptr;
        const BC& pbc = fn->code[pc - 1];
        const CallIC& pic = fn->callICs[(size_t)pbc.c];
        if (pic.nwant != MULTRET)
          return nullptr;
      }
      for (u32 k = 0; k <= bc.b; k++)
        markR(bc.a + k);
      if (ic.hasMultArg)
        markR(fn->code[pc - 1].a);
      if (ic.nwant == 1 || ic.nwant == MULTRET)
        markW(bc.a);
      break;
    }
    case OP_INTRIN:
      markR(bc.b);
      if (intrinArity(bc.c) == 2)
        markR(bc.b + 1u);
      markW(bc.a);
      break;
    case OP_CLOSE:
      break;
    default:
      return nullptr;
    }
  }
  if (wr[iv] || wr[iv + 1] || wr[iv + 2])
    return nullptr;
  // Ensure no register read or written in the loop can be captured as an upvalue
  for (LuaProto* sp : fn->subProtos)
    for (const UpvalDesc& ud : sp->upvalDescs)
      if (ud.inStack && ud.idx < fn->nregs && (rd[ud.idx] || wr[ud.idx]))
        return nullptr;
  for (Upval* uv = openUpvals; uv; uv = uv->nextOpen) {
    if (uv->loc >= R && uv->loc < R + fn->nregs) {
      u32 ur = (u32)(uv->loc - R);
      if (rd[ur] || wr[ur])
        return nullptr;
    }
  }

  // Exact live-in registers at `lpc + 1` via shared liveness pass
  std::vector<u8> refOut(fn->nregs, 0);
  if (lpc + 1 < fn->code.size()) {
    auto liveIn = computeLiveRegs(fn, true);
    for (u32 r : liveIn[lpc + 1])
      refOut[r] = 1;
  }

  std::vector<u32> paramOrigRegs = {iv, iv + 1u, iv + 2u};
  std::vector<std::pair<u32, u64>> constFnRegs;
  std::vector<u32> liveOutRegs;
  for (u32 r = 0; r < fn->nregs; r++) {
    if (r == iv || r == iv + 1u || r == iv + 2u)
      continue;
    if (!rd[r] && !wr[r])
      continue;
    if (!wr[r] && (isFunc(R[r]) || isCFunc(R[r]))) {
      if (isFunc(R[r]) && asClosure(R[r])->proto->capturesOwnLocals)
        return nullptr;
      constFnRegs.push_back({r, R[r]});
    } else if (rbw[r] || (!wr[r] && rd[r])) {
      if (!isNum(R[r]) && !isTbl(R[r]))
        return nullptr;
      paramOrigRegs.push_back(r);
    }
    if (wr[r] && refOut[r])
      liveOutRegs.push_back(r);
  }
  if (paramOrigRegs.size() > 24 || liveOutRegs.size() > 16)
    return nullptr;
  if (fn->nregs + paramOrigRegs.size() + liveOutRegs.size() > 250)
    return nullptr;

  auto osrPtr = std::make_unique<LuaProto>();
  LuaProto* osr = osrPtr.get();
  osr->name = fn->name + ":osr@" + std::to_string(lpc);
  osr->nparams = (u32)paramOrigRegs.size();
  u32 off = osr->nparams;
  osr->nregs = fn->nregs + off + (u32)liveOutRegs.size();
  osr->hasLoops = true;
  osr->consts = fn->consts;
  osr->upvalDescs = fn->upvalDescs;
  osr->propICs = fn->propICs;
  osr->callICs = fn->callICs;
  if (fn->singleClosure == cl)
    osr->singleClosure = cl;

  for (u32 p = 0; p < off; p++)
    osr->code.push_back({OP_MOVE, (u8)(paramOrigRegs[p] + off), (u16)p, 0});
  for (auto& cf : constFnRegs) {
    u16 ci = (u16)osr->consts.size();
    osr->consts.push_back(cf.second);
    osr->code.push_back({OP_LOADK, (u8)(cf.first + off), ci, 0});
  }
  size_t bodyLen = lpc - bodyStart + 1;
  osr->code.push_back({OP_FORPREP, (u8)(iv + off), 0, (i32)bodyLen});
  size_t loopBase = osr->code.size();
  for (size_t pc = bodyStart; pc <= lpc; pc++) {
    BC bc = fn->code[pc];
    switch (bc.op) {
    case OP_LOADK:
    case OP_GETGLOBAL:
    case OP_SETGLOBAL:
    case OP_GETUPVAL:
    case OP_SETUPVAL:
    case OP_NEWTABLE:
    case OP_JMPF:
    case OP_JMPT:
    case OP_FORPREP:
    case OP_FORLOOP:
    case OP_CALL:
    case OP_CLOSE:
      bc.a = (u16)(bc.a + off);
      break;
    case OP_MOVE:
    case OP_NEG:
    case OP_BNOT:
    case OP_NOT:
    case OP_LEN:
    case OP_GETI:
    case OP_GETFIELD:
    case OP_INTRIN:
      bc.a = (u16)(bc.a + off);
      bc.b = (u16)(bc.b + off);
      break;
    case OP_SETI:
    case OP_SETFIELD:
      bc.a = (u16)(bc.a + off);
      bc.c = (i32)((u32)bc.c + off);
      break;
    case OP_ADD:
    case OP_SUB:
    case OP_MUL:
    case OP_DIV:
    case OP_IDIV:
    case OP_MOD:
    case OP_POW:
    case OP_BAND:
    case OP_BOR:
    case OP_BXOR:
    case OP_SHL:
    case OP_SHR:
    case OP_EQ:
    case OP_NE:
    case OP_LT:
    case OP_LE:
    case OP_GETTABLE:
    case OP_SETTABLE:
      bc.a = (u16)(bc.a + off);
      bc.b = (u16)(bc.b + off);
      bc.c = (i32)((u32)bc.c + off);
      break;
    case OP_JMP:
      break;
    default:
      return nullptr;
    }
    osr->code.push_back(bc);
  }
  if (liveOutRegs.empty()) {
    osr->code.push_back({OP_RET, 0, 0, 0});
  } else {
    u8 retBase = (u8)(fn->nregs + off);
    for (size_t k = 0; k < liveOutRegs.size(); k++)
      osr->code.push_back({OP_MOVE, (u8)(retBase + k), (u16)(liveOutRegs[k] + off), 0});
    osr->code.push_back({OP_RET, retBase, (u16)liveOutRegs.size(), 0});
  }
  osr->elemICs.resize(osr->code.size());
  for (size_t pc = bodyStart; pc <= lpc; pc++)
    if (pc < fn->elemICs.size())
      osr->elemICs[loopBase + (pc - bodyStart)] = fn->elemICs[pc];

  std::vector<u8> forcedKinds(osr->nparams, RK_NUM);
  for (u32 p = 0; p < osr->nparams; p++)
    forcedKinds[p] = isTbl(R[paramOrigRegs[p]]) ? (u8)RK_TBL : (u8)RK_NUM;
  std::unordered_map<LuaProto*, NumInfo> allInfo;
  std::unordered_map<LuaProto*, std::vector<NumCallSite>> allCalls;
  if (!analyzeNumeric(*this, osr, cl, allInfo, allCalls, &forcedKinds)) {
    if (dumpIr)
      std::fprintf(stderr, "osr %s: analyzeNumeric failed (nparams=%u constFn=%zu liveOut=%zu)\n",
                   osr->name.c_str(), osr->nparams, constFnRegs.size(), liveOutRegs.size());
    return nullptr;
  }

  IRModule M;
  vmInitModule(M, *target);
  Vec<JitSym> syms;
  HostDecls H(M, syms);
  auto numIdx = emitNumericBatch(*this, M, osr, cl, allInfo, allCalls, "lua_osr_n_", H);

  // Emit OSR wrapper: (vm, cl, R, nregs) -> 1 if executed, 0 if guard failed
  IRFunc* wf = vmAddIRFunc(M, "lua_osr_entry", IT_W, {IT_W, IT_W, IT_W, IT_W}, true);
  wf->nothrow = true;
  IRBuilder B{wf};
  Block *cur = wf->newBlock(nullptr), *fb = wf->newBlock(nullptr);
  Inst *vmA = B.arg(cur, 0, IT_W), *clA = B.arg(cur, 1, IT_W), *regP = B.arg(cur, 2, IT_W);
  (void)B.arg(cur, 3, IT_W);
  Inst* outBuf = liveOutRegs.size() > 1 ? B.slot(cur, (u32)liveOutRegs.size() * 8) : nullptr;
  B.ret(fb, B.cW(fb, 0));
  const NumInfo& oinfo = allInfo[osr];
  emitNumericWrapperGuards(*this, B, cur, fb, clA, cl, oinfo, allInfo);
  for (auto& cf : constFnRegs) {
    Inst* raw = B.ldOff(cur, regP, (i64)cf.first * 8, IT_W, TC_INT + 3);
    B.guard(cur, B.cmp(cur, Op::Eq, raw, B.cW(cur, (i64)cf.second)), fb);
  }
  std::vector<Inst*> ca = {vmA, clA};
  for (u32 p = 0; p < osr->nparams; p++) {
    Inst* raw = B.ldOff(cur, regP, (i64)paramOrigRegs[p] * 8, IT_W, TC_INT + 3);
    if (oinfo.paramKind[p] == RK_NUM) {
      B.guard(cur, B.isNumVal(cur, raw), fb);
      ca.push_back(B.bitcastF(cur, raw));
    } else {
      B.guard(cur, B.isTag(cur, raw, TAG_TBL), fb);
      ca.push_back(raw);
    }
  }
  Inst* call = wf->emitEnd(cur, Op::Call, IT_F64);
  call->imm = numIdx[osr];
  for (Inst* a : ca)
    addArg(call, a);
  if (liveOutRegs.size() == 1) {
    B.stOff(cur, regP, (i64)liveOutRegs[0] * 8, B.bitcastW(cur, call), TC_INT + 3);
  } else if (liveOutRegs.size() > 1) {
    B.call(cur, H.get(HID_COPY_RETS), IT_VOID, {vmA, outBuf, B.cW(cur, (i64)liveOutRegs.size())});
    for (size_t k = 0; k < liveOutRegs.size(); k++)
      B.stOff(cur, regP, (i64)liveOutRegs[k] * 8, B.ldOff(cur, outBuf, (i64)k * 8, IT_W, TC_INT + 3), TC_INT + 3);
  }
  B.ret(cur, B.cW(cur, 1));

  CompileOptions opt;
  opt.optLevel = 2;
  opt.strictAlias = 1;
  opt.mathErrno = false;
  opt.assoc = 1;
  opt.contract = 0;
  opt.verifyIr = verifyIr;
  opt.dumpIr = dumpIr;
  auto img = std::make_unique<JitImage>();
  Obj o;
  StrBuf err;
  if (!jitCompileIR(M, *target, opt, *img, o, &err, &syms)) {
    if (verifyIr || dumpIr)
      std::fprintf(stderr, "luajit: OSR JIT failed for '%s': %s\n", osr->name.c_str(), err.c_str());
    return nullptr;
  }
  void* ep = img->lookup(o, "lua_osr_entry");
  if (!ep)
    return nullptr;
  protos.push_back(std::move(osrPtr));
  jitImages.push_back(std::move(img));
  jitCompiled++;
  return (JitEntryFn)ep;
}

// ── Built-in Verification & Benchmark Suite ─────────────────────────────────
static u64 runSource(VM& vm, const char* src, const char* name, bool& ok, u64* args = nullptr, u64 nargs = 0) {
  Parser P(vm, src, std::strlen(src));
  LuaProto* chunk = P.compileChunk(name);
  if (!chunk) {
    std::fprintf(stderr, "parse error in %s: %s\n", name, P.error.c_str());
    ok = false;
    return TAG_NIL;
  }
  ok = true;
  LuaClosure* cl = vm.makeClosure(chunk);
  return vm.call(valClosure(cl), args, nargs, MULTRET);
}

// Internal Lua C API test module (exercised by lua-core3 through the extern "C" lua_*/luaL_* API)
static int capiCounterNew(lua_State* L) {
  lua_Integer init = luaL_optinteger(L, 1, 0);
  i64* p = (i64*)lua_newuserdata(L, sizeof(i64));
  *p = (i64)init;
  luaL_getmetatable(L, "CapiCounter");
  lua_setmetatable(L, -2);
  return 1;
}
static int capiCounterAdd(lua_State* L) {
  i64* p = (i64*)luaL_checkudata(L, 1, "CapiCounter");
  lua_Number delta = luaL_checknumber(L, 2);
  *p += (i64)delta;
  lua_pushinteger(L, (lua_Integer)*p);
  return 1;
}
static int capiCounterGet(lua_State* L) {
  i64* p = (i64*)luaL_checkudata(L, 1, "CapiCounter");
  lua_pushinteger(L, (lua_Integer)*p);
  return 1;
}
static int capiCounterToStr(lua_State* L) {
  i64* p = (i64*)luaL_checkudata(L, 1, "CapiCounter");
  lua_pushfstring(L, "Counter(%I)", (lua_Integer)*p);
  return 1;
}
static int capiCounterLen(lua_State* L) {
  i64* p = (i64*)luaL_checkudata(L, 1, "CapiCounter");
  lua_pushinteger(L, (lua_Integer)(*p < 0 ? -*p : *p));
  return 1;
}
static int capiCounterGc(lua_State* L) {
  i64* p = (i64*)luaL_checkudata(L, 1, "CapiCounter");
  lua_getfield(L, LUA_REGISTRYINDEX, "_capi_gc_sum");
  lua_Integer prev = lua_isnumber(L, -1) ? lua_tointeger(L, -1) : 0;
  lua_settop(L, -2);
  lua_pushinteger(L, prev + (lua_Integer)*p);
  lua_setfield(L, LUA_REGISTRYINDEX, "_capi_gc_sum");
  return 0;
}
static int capiUpvalFn(lua_State* L) {
  lua_Integer step = lua_tointeger(L, lua_upvalueindex(1));
  lua_Integer cur = lua_tointeger(L, lua_upvalueindex(2));
  cur += step;
  lua_pushinteger(L, cur);
  lua_replace(L, lua_upvalueindex(2));
  lua_pushinteger(L, cur);
  return 1;
}
static int capiStackAndTableTest(lua_State* L) {
  // Stack ops: pushvalue, insert, remove, replace, settop, gettop, types, concat
  lua_settop(L, 0);
  lua_pushnil(L);
  lua_pushboolean(L, 1);
  lua_pushnumber(L, 3.5);
  lua_pushlstring(L, "ab\0c", 4);
  if (lua_gettop(L) != 4 || !lua_isnil(L, 1) || !lua_isboolean(L, 2) || !lua_isnumber(L, 3) || !lua_isstring(L, 4))
    luaL_error(L, "stack type check failed");
  if (lua_toboolean(L, 2) != 1 || lua_tonumber(L, 3) != 3.5 || lua_objlen(L, 4) != 4)
    luaL_error(L, "stack value check failed");
  size_t sl = 0;
  const char* sp = lua_tolstring(L, 4, &sl);
  if (!sp || sl != 4 || sp[3] != 'c')
    luaL_error(L, "tolstring check failed");
  lua_pushstring(L, "X");
  lua_insert(L, 1);  // X, nil, true, 3.5, "ab\0c"
  lua_remove(L, 2);  // X, true, 3.5, "ab\0c"
  lua_pushstring(L, "Y");
  lua_replace(L, 2);  // X, Y, 3.5, "ab\0c"
  lua_settop(L, 2);   // X, Y
  lua_concat(L, 2);   // "XY"
  const char* xy = luaL_checklstring(L, 1, nullptr);
  if (std::string(xy) != "XY")
    luaL_error(L, "concat check failed");
  lua_settop(L, 0);

  // Table + rawget/rawset/rawgeti/rawseti + next
  lua_createtable(L, 2, 2);
  lua_pushinteger(L, 10);
  lua_rawseti(L, -2, 1);
  lua_pushinteger(L, 20);
  lua_rawseti(L, -2, 2);
  lua_pushstring(L, "k");
  lua_pushinteger(L, 30);
  lua_rawset(L, -3);
  lua_pushstring(L, "k");
  lua_rawget(L, -2);
  lua_Integer kv = lua_tointeger(L, -1);
  lua_settop(L, -2);
  lua_rawgeti(L, -1, 2);
  lua_Integer v2 = lua_tointeger(L, -1);
  lua_settop(L, -2);
  lua_Integer sum = 0;
  lua_pushnil(L);
  while (lua_next(L, -2) != 0) {
    sum += lua_tointeger(L, -1);
    lua_settop(L, -2);
  }
  if (kv != 30 || v2 != 20 || sum != 60 || !lua_istable(L, -1))
    luaL_error(L, "table/next check failed");
  lua_settop(L, 0);

  // Lightuserdata check
  int marker = 777;
  lua_pushlightuserdata(L, &marker);
  if (!lua_islightuserdata(L, -1) || !lua_isuserdata(L, -1) || lua_touserdata(L, -1) != &marker)
    luaL_error(L, "lightuserdata check failed");
  lua_settop(L, 0);

  lua_pushinteger(L, sum + kv + v2);
  return 1;
}
static int capiCallAndPcall(lua_State* L) {
  if (!lua_isfunction(L, 1))
    luaL_error(L, "function expected");
  lua_Number x = luaL_optnumber(L, 2, 5.0);
  lua_pushvalue(L, 1);
  lua_pushnumber(L, x);
  int st = lua_pcall(L, 1, 1, 0);
  lua_pushboolean(L, st == LUA_OK);
  lua_insert(L, -2);
  return 2;
}
static int capiThrowObj(lua_State* L) {
  lua_pushvalue(L, 1);
  return lua_error(L);
}
static int capiMakeLightUD(lua_State* L) {
  static int sTagA = 1, sTagB = 2;
  lua_Integer which = luaL_optinteger(L, 1, 1);
  lua_pushlightuserdata(L, which == 1 ? (void*)&sTagA : (void*)&sTagB);
  return 1;
}
static int capiGetGcSum(lua_State* L) {
  lua_getfield(L, LUA_REGISTRYINDEX, "_capi_gc_sum");
  return 1;
}
static int luaopen_capi_test(lua_State* L) {
  if (luaL_newmetatable(L, "CapiCounter")) {
    static const luaL_Reg mtRegs[] = {
        {"__tostring", capiCounterToStr},
        {"__len", capiCounterLen},
        {"__gc", capiCounterGc},
        {nullptr, nullptr},
    };
    luaL_setfuncs(L, mtRegs, 0);
    lua_createtable(L, 0, 2);
    static const luaL_Reg methRegs[] = {
        {"add", capiCounterAdd},
        {"get", capiCounterGet},
        {nullptr, nullptr},
    };
    luaL_setfuncs(L, methRegs, 0);
    lua_setfield(L, -2, "__index");
  }
  lua_settop(L, -2);
  static const luaL_Reg modRegs[] = {
      {"new", capiCounterNew},
      {"stack_test", capiStackAndTableTest},
      {"pcall_fn", capiCallAndPcall},
      {"throw_obj", capiThrowObj},
      {"lightud", capiMakeLightUD},
      {"gc_sum", capiGetGcSum},
      {nullptr, nullptr},
  };
  luaL_register(L, "_capi_test", modRegs);
  lua_pushinteger(L, 5);
  lua_pushinteger(L, 10);
  lua_pushcclosure(L, capiUpvalFn, 2);
  lua_setfield(L, -2, "step");
  return 1;
}

static bool runBenchSuite(bool verifyIr, bool dumpIr) {
  struct Case {
    const char *name, *code, *callExpr;
  };
  static const Case cases[] = {
      {"fib(30)",
       "function fib(n)\n  if n < 2 then return n end\n  return fib(n - 1) + fib(n - 2)\nend\n",
       "return fib(30)"},
      {"mandelbrot(200)",
       R"lua(
function mandelbrot(size, max_iter)
  local count = 0
  for y = 0, size - 1 do
    local ci = 2.0 * y / size - 1.0
    for x = 0, size - 1 do
      local cr = 2.0 * x / size - 1.5
      local zr, zi, it = 0.0, 0.0, 0
      while it < max_iter and zr * zr + zi * zi <= 4.0 do
        local nt = zr * zr - zi * zi + cr
        zi = 2.0 * zr * zi + ci
        zr = nt
        it = it + 1
      end
      if it == max_iter then count = count + 1 end
    end
  end
  return count
end
)lua",
       "return mandelbrot(200, 100)"},
      {"dot(50k x 200)",
       R"lua(
function dot(a, b, n)
  local s = 0.0
  for i = 1, n do s = s + a[i] * b[i] end
  return s
end
function run_dot()
  local n, a, b = 50000, {}, {}
  for i = 1, n do a[i] = (i % 7) - 3; b[i] = (i % 5) - 2 end
  local total = 0.0
  for r = 1, 200 do total = total + dot(a, b, n) end
  return total
end
)lua",
       "return run_dot()"},
      {"dynamic+tables",
       R"lua(
local function classify(x)
  if x < 0 then return "neg" elseif x == 0 then return "zero" else return "pos" end
end
function dyn_test(n)
  local t = {10, 20, 30, name = "rivr", ok = true}
  local sum = #t + t[1] + t[2] + t[3]
  t[2] = "demoted"
  local s = t.name .. ":" .. t[2] .. ":" .. classify(-5) .. ":" .. classify(0) .. ":" .. classify(3)
  local i = 0
  while i < n do
    i = i + 1
    local k = "k" .. (i % 16)
    t[k] = (t[k] or 0) + math.floor(math.sqrt(i * i)) + math.abs(-2) + math.min(3, 5) + math.max(1, 4)
    if i == 10000 then break end
  end
  local r = 0
  repeat r = r + 1 until r >= 10
  local acc = sum + r + #s
  for j = 0, 15 do acc = acc + (t["k" .. j] or 0) end
  if not false and (nil or t.ok) then acc = acc + 1 end
  return acc
end
)lua",
       "return dyn_test(5000)"},
      {"lua51-features",
       R"lua(
function feat_test()
  -- power precedence & right-associativity
  assert(-2^2 == -4)
  assert(2^3^2 == 512)
  assert(0x10 == 16)
  -- long strings & comments
  --[[ multi-line
       comment ]]
  local ls = [=[hello
world]=]
  assert(#ls == 11)
  -- closures & shared mutable upvalues
  local function counter(init)
    local n = init
    local function inc(d) n = n + d; return n end
    local function get() return n end
    return inc, get
  end
  local inc, get = counter(10)
  assert(inc(5) == 15 and inc(3) == 18 and get() == 18)
  -- varargs, select, unpack, multi-return
  local function sumAll(a, ...)
    local s = a
    for i = 1, select("#", ...) do s = s + select(i, ...) end
    return s, select("#", ...)
  end
  local sv, cnt = sumAll(1, 2, 3, 4)
  assert(sv == 10 and cnt == 3)
  local t = {10, 20, 30}
  local u1, u2, u3 = unpack(t)
  assert(u1 == 10 and u2 == 20 and u3 == 30)
  -- pairs / ipairs
  local psum = 0
  for i, v in ipairs(t) do psum = psum + i * v end
  assert(psum == 140)
  local map = {a = 1, b = 2, c = 3}
  local msum = 0
  for k, v in pairs(map) do msum = msum + v end
  assert(msum == 6)
  -- metatables & methods
  local Vec = {}
  Vec.__index = Vec
  function Vec.new(x, y) return setmetatable({x = x, y = y}, Vec) end
  function Vec:len2() return self.x * self.x + self.y * self.y end
  function Vec.__add(a, b) return Vec.new(a.x + b.x, a.y + b.y) end
  local v1, v2 = Vec.new(3, 4), Vec.new(1, 2)
  local v3 = v1 + v2
  assert(v3:len2() == 52)
  -- pcall & error
  local ok, err = pcall(function() error("boom", 0) end)
  assert(not ok and err == "boom")
  -- string methods, format, find, gsub
  assert(("hello"):upper() == "HELLO")
  assert(string.format("%04d %.2f %x", 7, 3.5, 255) == "0007 3.50 ff")
  local fi, fj = string.find("abc123def", "%d+")
  assert(fi == 4 and fj == 6)
  local gs, gn = string.gsub("a1 b2 c3", "%d", "X")
  assert(gs == "aX bX cX" and gn == 3)
  -- table sort/concat/insert/remove (including numeric array pop without demotion)
  local arr = {3, 1, 4, 1, 5}
  table.sort(arr)
  table.insert(arr, 9)
  assert(table.concat(arr, ",") == "1,1,3,4,5,9")
  assert(table.remove(arr) == 9 and #arr == 5 and table.remove(arr, 2) == 1 and #arr == 4)
  -- -0.0 / +0.0 key canonicalization & pairs deletion during iteration
  local dm = {}
  dm[-0.0] = 42
  assert(dm[0.0] == 42)
  for i = 1, 50 do dm["k" .. i] = i end
  local dsum = 0
  for k, v in pairs(dm) do
    dsum = dsum + v
    if type(k) == "string" then dm[k] = nil end
  end
  assert(dsum == 42 + 1275 and dm[0.0] == 42 and dm.k1 == nil)
  -- prototype mutation invalidates cached property ICs
  local function readK(o) return o.k end
  local Proto = { k = 10 }
  Proto.__index = Proto
  local inst = setmetatable({}, Proto)
  for i = 1, 5 do assert(readK(inst) == 10) end
  Proto.k = 99
  assert(readK(inst) == 99)
  -- single-assignment reading LHS
  local sa = 7
  sa = sa + 3
  local function dbl(x) return x * 2 end
  sa = dbl(sa)
  assert(sa == 20)
  -- bit ops
  assert(bit.bxor(0xFF, 0x0F) == 0xF0 and bit.lshift(1, 4) == 16)
  return sv + psum + msum + v3:len2()
end
)lua",
       "return feat_test()"},
      {"lua51-core",
       R"lua(
function core_test()
  -- 1. Stackful coroutines: producer/consumer, wrap, multi-value yield/resume, status, errors
  assert(coroutine.running() == nil)
  local function coroStep(x)
    local a, b = coroutine.yield(x, x * 10)
    return a + b
  end
  local co = coroutine.create(function(init)
    assert(coroutine.running() ~= nil)
    assert(coroutine.status(coroutine.running()) == "running")
    local r1 = coroStep(init)
    local r2 = coroStep(r1 + 1)
    return "done", r1, r2
  end)
  assert(type(co) == "thread" and coroutine.status(co) == "suspended")
  local ok1, y1, y2 = coroutine.resume(co, 3)
  assert(ok1 and y1 == 3 and y2 == 30 and coroutine.status(co) == "suspended")
  collectgarbage("collect")  -- verify suspended coroutine stack survives GC
  local ok2, y3, y4 = coroutine.resume(co, 5, 7)
  assert(ok2 and y3 == 13 and y4 == 130)
  local ok3, tag, r1, r2 = coroutine.resume(co, 100, 200)
  assert(ok3 and tag == "done" and r1 == 12 and r2 == 300 and coroutine.status(co) == "dead")
  local ok4, err4 = coroutine.resume(co)
  assert(not ok4 and type(err4) == "string")

  local outer, inner
  inner = coroutine.create(function()
    assert(coroutine.status(outer) == "normal" and coroutine.status(inner) == "running")
    coroutine.yield("mid")
    return "end"
  end)
  outer = coroutine.create(function()
    local a, b = coroutine.resume(inner)
    local c, d = coroutine.resume(inner)
    return b .. "-" .. d
  end)
  local okn, resn = coroutine.resume(outer)
  assert(okn and resn == "mid-end")

  local gen = coroutine.wrap(function(n)
    for i = 1, n do coroutine.yield(i, i * i) end
  end)
  local sumSq = 0
  for i, sq in gen, 5 do sumSq = sumSq + sq end
  assert(sumSq == 55)

  local eco = coroutine.create(function()
    coroutine.yield("step")
    error("coro-err")
  end)
  local e1, v1 = coroutine.resume(eco)
  assert(e1 and v1 == "step")
  local e2, v2 = coroutine.resume(eco)
  assert(not e2 and string.find(v2, "coro%-err") ~= nil and coroutine.status(eco) == "dead")

  -- 2. Dynamic loading, modules, xpcall, setfenv/getfenv
  local fn, lerr = loadstring("local a, b = ...; return a + b, a * b", "=addmul")
  assert(type(fn) == "function" and lerr == nil)
  local ls, lp = fn(6, 7)
  assert(ls == 13 and lp == 42)
  local badfn, baderr = loadstring("if then end")
  assert(badfn == nil and type(baderr) == "string")

  local modPath = "tmp/lua_mod_test.lua"
  local mf = io.open(modPath, "w")
  local usedTmpDir = true
  if not mf then
    usedTmpDir = false
    modPath = os.tmpname()
    mf = assert(io.open(modPath, "w"))
  end
  assert(mf:write("local m = ...; return { answer = 42, name = m }\n"))
  assert(mf:close())
  local lf = assert(loadfile(modPath))
  assert(lf("lf").answer == 42)
  assert(dofile(modPath).answer == 42)
  if usedTmpDir then
    package.loaded["lua_mod_test"] = nil
    local oldP = package.path
    package.path = "tmp/?.lua;" .. oldP
    local req1 = require("lua_mod_test")
    local req2 = require("lua_mod_test")
    assert(req1 == req2 and req1.answer == 42 and req1.name == "lua_mod_test")
    package.path = oldP
    package.loaded["lua_mod_test"] = nil
  end
  assert(os.remove(modPath))

  package.loaded["pre_test"] = nil
  local preCalls = 0
  package.preload["pre_test"] = function(nm)
    preCalls = preCalls + 1
    return { v = 77, nm = nm }
  end
  local pm1, pm2 = require("pre_test"), require("pre_test")
  assert(pm1 == pm2 and preCalls == 1 and pm1.v == 77 and pm1.nm == "pre_test")
  package.loaded["pre_test"] = nil

  local xok, xres = xpcall(function() error("xboom") end, function(e) return "caught:" .. tostring(e) end)
  assert(not xok and string.find(xres, "caught:.*xboom") ~= nil)

  assert(getfenv(0) == _G)
  local env = setmetatable({ x = 100, y = 23 }, { __index = _G })
  local function envFn()
    envOut = x + y
    return envOut
  end
  assert(getfenv(envFn) == _G)
  setfenv(envFn, env)
  assert(getfenv(envFn) == env and envFn() == 123 and env.envOut == 123 and envOut == nil)

  -- 3. io.* & os.* file round-trip (`tmp/lua_io_test.txt`, cleaned up after)
  local ioPath = "tmp/lua_io_test.txt"
  local wf = io.open(ioPath, "w")
  if not wf then
    ioPath = os.tmpname()
    wf = assert(io.open(ioPath, "w"))
  end
  assert(io.type(wf) == "file")
  assert(wf:write("alpha\n", "123 45.5\n", "omega\n"))
  assert(wf:flush() and wf:close())
  assert(io.type(wf) == "closed file" and io.type(123) == nil)
  local rf = assert(io.open(ioPath, "r"))
  local l1 = rf:read("*l")
  local n1, n2 = rf:read("*n", "*n")
  local _ = rf:read("*l")
  local l3 = rf:read("*l")
  assert(l1 == "alpha" and n1 == 123 and n2 == 45.5 and l3 == "omega" and rf:read("*l") == nil)
  assert(rf:seek("set", 0) == 0 and rf:read(5) == "alpha")
  assert(rf:seek("end", 0) == 21 and rf:seek("set", 0) == 0 and #rf:read("*a") == 21)
  assert(rf:close())
  local lns = {}
  for line in io.lines(ioPath) do lns[#lns + 1] = line end
  assert(table.concat(lns, "|") == "alpha|123 45.5|omega")
  assert(os.remove(ioPath))
  assert(os.getenv("PATH") ~= nil and os.getenv("RIVR_NO_SUCH_VAR_999") == nil)
  assert(os.date("!%Y-%m-%d %H:%M:%S", 0) == "1970-01-01 00:00:00")
  assert(os.date("!*t", 0).year == 1970)
  assert(os.difftime(1000, 250) == 750)

  -- 4. Full Lua 5.1 pattern matching
  local mk, mv = string.match("key = 42", "(%a+)%s*=%s*(%d+)")
  assert(mk == "key" and mv == "42")
  local gm = {}
  for a, b in string.gmatch("x=1, y=22", "(%a+)=(%d+)") do gm[#gm + 1] = a .. ":" .. b end
  assert(table.concat(gm, ";") == "x:1;y:22")
  assert(string.match("foo (a (b c) d) bar", "%b()") == "(a (b c) d)")
  local fw = {}
  for w in string.gmatch("one TWO three", "%f[%a]%a+%f[%A]") do fw[#fw + 1] = w end
  assert(table.concat(fw, ",") == "one,TWO,three")
  assert(string.match("<a><b><c>", "<.->") == "<a>")
  local bq, bb = string.match("say 'hello' now", "([\"'])(.-)%1")
  assert(bq == "'" and bb == "hello")
  local gs1, gn1 = string.gsub("hi there", "(%a+)", "%1!")
  assert(gs1 == "hi! there!" and gn1 == 2)
  local gs2 = string.gsub("$a+$b", "%$(%a)", { a = "1", b = "2" })
  assert(gs2 == "1+2")
  local gs3 = string.gsub("a1 b2", "(%a)(%d)", function(c, d) return c:upper() .. tostring(tonumber(d) * 2) end)
  assert(gs3 == "A2 B4")

  -- 5. Weak tables (__mode = "v" & "k") and 100,000-deep mutual tail recursion
  local wt = setmetatable({}, { __mode = "v" })
  local live = { 1 }
  wt.live = live
  do local gone = { 2 }; wt.gone = gone end
  collectgarbage("collect")
  assert(wt.live == live and wt.gone == nil)

  local wk = setmetatable({}, { __mode = "k" })
  local liveK = {}
  wk[liveK] = 1
  do local deadK = {}; wk[deadK] = 2 end
  collectgarbage("collect")
  local wkc = 0
  for _ in pairs(wk) do wkc = wkc + 1 end
  assert(wkc == 1)

  local even, odd
  function even(n) if n == 0 then return true end return odd(n - 1) end
  function odd(n) if n == 0 then return false end return even(n - 1) end
  assert(even(100000) == true and odd(100000) == false)

  return r1 + r2 + sumSq + ls + lp + env.envOut + n1 + wkc
end
)lua",
       "return core_test()"},
      {"bit-jit",
       R"lua(
function bit_hot(n)
  local acc = 0x12345678
  for i = 1, n do
    local x = ((i * 2654435) // 3) & 0xFFFFFFFF
    acc = ((acc ~ x) | (i << 2)) ~ (x >> 3)
    acc = bit.band(bit.bxor(bit.rol(acc, 5), bit.bswap(i)), 0x7FFFFFFF)
  end
  return acc + (~0)
end
)lua",
       "return bit_hot(50000)"},
      {"lua54-ext",
       R"lua(
function ext_test()
  -- 1. Bitwise operators, // floor division, precedence, metamethods, lexer escapes & hex floats
  assert(7 // 2 == 3 and -7 // 2 == -4 and 7.5 // 2 == 3 and -7.5 // 2 == -4)
  assert((5 & 3) == 1 and (5 | 3) == 7 and (5 ~ 3) == 6 and (~0) == -1 and (~1) == -2)
  assert((1 << 4) == 16 and (16 >> 2) == 4 and ((-1) >> 63) == 1)
  assert((1 << -1) == 0 and (16 >> -2) == 64 and (1 << 64) == 0 and (1 >> 64) == 0)
  assert((1 | 2 ~ 3 & 6) == (1 | (2 ~ (3 & 6))))
  assert((1 + 2 << 1) == 6 and (16 >> 1 + 1) == 4 and (1 | 2 << 2) == 9)
  assert((~0 + 1) == 0 and (2 * 5 // 3) == 3)
  assert(not pcall(function() return 1.5 & 1 end))
  assert(0x1.fp+3 == 15.5 and 0x1p-2 == 0.25 and 0x.8p1 == 1.0)
  assert(tonumber("0x1.fp+3") == 15.5 and tonumber("-0x10") == -16)
  assert("\x41\x42\x00\xFF" == string.char(65, 66, 0, 255))
  assert("\u{41}\u{3B1}\u{1F600}" == utf8.char(0x41, 0x3B1, 0x1F600))
  assert("hello\z
          world" == "helloworld")

  local BM = {}
  local function bm(v) return setmetatable({ v = v }, BM) end
  function BM.__idiv(a, b) return bm(a.v // b.v) end
  function BM.__band(a, b) return bm(a.v & b.v) end
  function BM.__bor(a, b) return bm(a.v | b.v) end
  function BM.__bxor(a, b) return bm(a.v ~ b.v) end
  function BM.__bnot(a) return bm(~a.v) end
  function BM.__shl(a, b) return bm(a.v << b.v) end
  function BM.__shr(a, b) return bm(a.v >> b.v) end
  assert((bm(17) // bm(5)).v == 3 and (bm(6) & bm(3)).v == 2 and (bm(6) | bm(1)).v == 7)
  assert((bm(6) ~ bm(3)).v == 5 and (~bm(5)).v == -6 and (bm(3) << bm(2)).v == 12 and (bm(12) >> bm(2)).v == 3)

  -- 2. bit.* & bit32.*
  assert(bit.tohex(255) == "000000ff" and bit.tohex(255, 4) == "00ff" and bit.tohex(255, -4) == "00FF")
  assert(bit.tohex(255, 0) == "" and bit.tohex(0x12345678, 12) == "000012345678")
  assert(bit.tohex(bit.bswap(0x12345678)) == "78563412")
  assert(bit.tobit(1 / 0) == 0 and bit.arshift(-8, 1) == -4 and bit.ror(bit.rol(0x12345678, 7), 7) == 0x12345678)
  assert(bit32.band() == 0xFFFFFFFF and bit32.bor() == 0 and bit32.bxor() == 0)
  assert(bit32.bnot(0) == 0xFFFFFFFF and bit32.btest(5, 3) == true and bit32.btest(4, 2) == false)
  assert(bit32.lshift(1, 31) == 2147483648 and bit32.lshift(1, 32) == 0 and bit32.lshift(8, -2) == 2)
  assert(bit32.rshift(0x80000000, 31) == 1 and bit32.rshift(1, 32) == 0 and bit32.rshift(1, -4) == 16)
  assert(bit32.arshift(0x80000000, 1) == 0xC0000000 and bit32.arshift(0x80000000, 40) == 0xFFFFFFFF)
  assert(bit32.lrotate(0x12345678, 4) == 0x23456781 and bit32.rrotate(0x23456781, 4) == 0x12345678)
  assert(bit32.extract(0xABCD, 4, 8) == 0xBC and bit32.replace(0xABCD, 0x55, 4, 8) == 0xA55D)

  -- 3. goto and ::label:: (forward, backward, upvalue closing, end-of-block, syntax errors)
  local gsum, gi = 0, 1
  local closures = {}
  ::loop::
  if gi > 5 then goto done end
  do
    local captured = gi
    closures[gi] = function() return captured end
    if gi == 3 then
      gi = gi + 1
      goto loop
    end
    gsum = gsum + captured
  end
  gi = gi + 1
  goto loop
  ::done::
  assert(gsum == 1 + 2 + 4 + 5 and closures[1]() == 1 and closures[3]() == 3 and closures[5]() == 5)
  do
    goto skip_end
    local skipped = 99
    assert(skipped == 99)
    ::skip_end::
  end
  assert(load("goto nope") == nil)
  assert(load("::a:: ::a::") == nil)
  assert(load("goto l; local x = 1; ::l:: return x") == nil)

  -- 4. <const> and <close>
  local cval <const> = 42
  assert(cval == 42)
  assert(load("local x <const> = 1; x = 2") == nil)
  assert(load("local x <const> = 1; return function() x = 2 end") == nil)
  assert(load("local x <bogus> = 1") == nil)

  local log = {}
  local function mkClose(name, errMsg)
    return setmetatable({ name = name }, {
      __close = function(self, err)
        log[#log + 1] = self.name .. (err and (":" .. tostring(err)) or "")
        if errMsg then error(errMsg, 0) end
      end,
    })
  end
  do
    local a <close> = mkClose("a")
    local n <close> = nil
    local f <close> = false
    local b <close> = mkClose("b")
    assert(a.name == "a" and n == nil and f == false and b.name == "b")
  end
  assert(table.concat(log, ",") == "b,a")

  -- <close> with break, goto, return, and pcall/xpcall error unwind
  log = {}
  for k = 1, 3 do
    local x <close> = mkClose("k" .. k)
    if k == 2 then break end
  end
  assert(table.concat(log, ",") == "k1,k2")

  log = {}
  local function retClose()
    local r <close> = mkClose("ret")
    local function inner() log[#log + 1] = "inner"; return 77 end
    return inner()
  end
  assert(retClose() == 77 and table.concat(log, ",") == "inner,ret")

  log = {}
  local okc, errc = pcall(function()
    local e1 <close> = mkClose("e1")
    local e2 <close> = mkClose("e2", "close2")
    error("boom", 0)
  end)
  assert(not okc and errc == "close2" and table.concat(log, ",") == "e2:boom,e1:close2")
  assert(not pcall(function() local bad <close> = {} end))

  local tfRef
  do
    local tf <close> = assert(io.tmpfile())
    tfRef = tf
    assert(io.type(tf) == "file")
  end
  assert(io.type(tfRef) == "closed file")

  -- 5. Metamethods: __pairs, __ipairs, __len, __gc, __metatable, __name
  local pt = setmetatable({ _data = { 10, 20, 30 } }, {
    __pairs = function(t)
      local i = 0
      return function()
        i = i + 1
        if t._data[i] then return "k" .. i, t._data[i] end
      end
    end,
    __ipairs = function(t)
      local i = 0
      return function()
        i = i + 1
        if t._data[i] then return i, t._data[i] * 2 end
      end
    end,
    __len = function(t) return #t._data + 100 end,
    __metatable = "locked",
    __name = "CustomBox",
  })
  local ps, is = "", 0
  for k, v in pairs(pt) do ps = ps .. k .. "=" .. v .. ";" end
  for i, v in ipairs(pt) do is = is + i * v end
  assert(ps == "k1=10;k2=20;k3=30;" and is == 280)
  assert(#pt == 103 and rawlen(pt) == 0 and rawlen("abcd") == 4)
  assert(getmetatable(pt) == "locked" and not pcall(setmetatable, pt, {}))
  assert(string.find(tostring(pt), "^CustomBox: ") ~= nil)
  local okN, errN = pcall(function() return pt + 1 end)
  assert(not okN and string.find(errN, "CustomBox") ~= nil)

  local gcOrder = {}
  local resurrected
  do
    local g1 = setmetatable({ id = 1 }, { __gc = function(o) gcOrder[#gcOrder + 1] = o.id; resurrected = o end })
    local g2 = setmetatable({ id = 2 }, { __gc = function(o) gcOrder[#gcOrder + 1] = o.id end })
    assert(g1.id == 1 and g2.id == 2)
  end
  collectgarbage("collect")
  assert(table.concat(gcOrder, ",") == "2,1" and resurrected.id == 1)
  resurrected = nil
  collectgarbage("collect")
  assert(#gcOrder == 2)  -- finalized once only

  -- 6. load() (string, reader function, mode, env) & warn()
  local env = { x = 10, y = 32 }
  local lfn = assert(load("return x + y", "=envtest", "t", env))
  assert(lfn() == 42)
  local parts = { "local a = ", "20; ", "return a + x" }
  local pi = 0
  local rfn = assert(load(function() pi = pi + 1; return parts[pi] end, "=reader", "t", env))
  assert(rfn() == 30)
  local badMode, bmErr = load("return 1", "=m", "b")
  assert(badMode == nil and type(bmErr) == "string")
  local badRdr, brErr = load(function() error("reader_boom", 0) end)
  assert(badRdr == nil and brErr == "reader_boom")
  warn("@on"); warn("hello", " world"); warn("@off")

  -- 7. utf8.*
  local u8s = "Aα😀z"
  assert(utf8.len(u8s) == 4 and #u8s == 8)
  local badLen, badPos = utf8.len("ab\xFFcd")
  assert(badLen == nil and badPos == 3)
  local c1, c2, c3, c4 = utf8.codepoint(u8s, 1, -1)
  assert(c1 == 0x41 and c2 == 0x3B1 and c3 == 0x1F600 and c4 == 0x7A)
  assert(utf8.char(c1, c2, c3, c4) == u8s)
  local u8pos, u8cps = {}, {}
  for p, cp in utf8.codes(u8s) do u8pos[#u8pos + 1] = p; u8cps[#u8cps + 1] = cp end
  assert(table.concat(u8pos, ",") == "1,2,4,8" and u8cps[3] == 0x1F600)
  assert(utf8.offset(u8s, 1) == 1 and utf8.offset(u8s, 2) == 2 and utf8.offset(u8s, 3) == 4 and utf8.offset(u8s, 4) == 8)
  assert(utf8.offset(u8s, -1) == 8 and utf8.offset(u8s, -2) == 4 and utf8.offset(u8s, 0, 6) == 4)
  assert(utf8.offset("abc", 4) == 4 and utf8.offset("abc", 5) == nil)
  assert(type(utf8.charpattern) == "string" and #utf8.charpattern > 0)

  -- 8. string.pack / unpack / packsize
  local packed = string.pack("<b B h H i3 I3 i4 f d c4 z s2", -5, 250, -1000, 60000, -123456, 0xABCDEF, -999999, 1.5, 3.25, "hi", "nul", "str!")
  local pb, pB, ph, pH, pi3, pI3, pi4, pf, pd, pc4, pz, ps2, pnext =
    string.unpack("<b B h H i3 I3 i4 f d c4 z s2", packed)
  assert(pb == -5 and pB == 250 and ph == -1000 and pH == 60000 and pi3 == -123456 and pI3 == 0xABCDEF)
  assert(pi4 == -999999 and pf == 1.5 and pd == 3.25 and pc4 == "hi\0\0" and pz == "nul" and ps2 == "str!")
  assert(pnext == #packed + 1)
  local be = string.pack(">I2 I4", 0x1234, 0x11223344)
  assert(string.byte(be, 1) == 0x12 and string.byte(be, 2) == 0x34 and string.byte(be, 6) == 0x44)
  local u1, u2 = string.unpack(">I2 I4", be)
  assert(u1 == 0x1234 and u2 == 0x11223344)
  assert(string.packsize("!4 b i4 x Xd") == 12 and string.packsize("!8 b i4 x Xd") == 16)
  assert(not pcall(string.packsize, "z"))

  -- 9. table.* & math.* additions
  local mv = { 1, 2, 3, 4, 5 }
  table.move(mv, 1, 3, 2)
  assert(table.concat(mv, ",") == "1,1,2,3,5")
  local mv2 = {}
  table.move(mv, 2, 4, 1, mv2)
  assert(table.concat(mv2, ",") == "1,2,3")
  local pk = table.pack(10, nil, 30)
  assert(pk.n == 3 and pk[1] == 10 and pk[2] == nil and pk[3] == 30)
  local tu1, tu2, tu3 = table.unpack(pk, 1, pk.n)
  assert(tu1 == 10 and tu2 == nil and tu3 == 30)
  local tn = require("table.new")(8, 4)
  assert(table.isempty(tn) and table.nkeys(tn) == 0)
  tn[1] = 10; tn.a = 20; tn.b = 30
  assert(not table.isempty(tn) and table.nkeys(tn) == 3)
  table.clear(tn)
  assert(table.isempty(tn) and table.nkeys(tn) == 0 and #tn == 0)
  assert(math.type(42) == "integer" and math.type(1.5) == "float" and math.type("42") == nil)
  assert(math.tointeger("123") == 123 and math.tointeger(1.5) == nil and math.tointeger("nope") == nil)
  assert(math.ult(1, 2) and not math.ult(-1, 1) and math.ult(1, -1))
  assert(math.maxinteger > 0 and math.mininteger < 0 and math.type(math.maxinteger) == "integer")
  assert(math.abs(math.log(8, 2) - 3) < 1e-12)

  -- 10. LuaJIT string.buffer
  local sbuf = require("string.buffer")
  local b = sbuf.new(64)
  b:put("hi", 123):putf(" %x", 255)
  assert(#b == 8 and b:tostring() == "hi123 ff" and tostring(b) == "hi123 ff")
  assert(b:get(2) == "hi" and #b == 6 and b:skip(1):get() == "23 ff" and #b == 0)
  b:set("abcdef"):skip(2)
  local g1, g2 = b:get(2, 10)
  assert(g1 == "cd" and g2 == "ef" and #b == 0)
  b:put("zzz"):reset()
  assert(#b == 0)
  local orig = { a = 1, b = "two", c = { true, false, 3.5 } }
  local dec = sbuf.decode(sbuf.encode(orig))
  assert(dec.a == 1 and dec.b == "two" and dec.c[1] == true and dec.c[2] == false and dec.c[3] == 3.5)

  -- 11. debug.*
  local function dbgInner(a, b)
    local inf = debug.getinfo(1, "nSluf")
    local tb = debug.traceback("oops", 1)
    return inf, tb
  end
  local upv = 11
  local function dbgClos(x) return x + upv end
  local uName, uVal = debug.getupvalue(dbgClos, 1)
  assert(uName == "upv" and uVal == 11)
  assert(debug.setupvalue(dbgClos, 1, 22) == "upv" and dbgClos(8) == 30)
  local dInf, dTb = dbgInner(1, 2)
  assert(dInf.what == "Lua" and dInf.nparams == 2 and dInf.linedefined > 0 and dInf.currentline > 0 and dInf.func == dbgInner)
  assert(string.find(dTb, "oops\nstack traceback:") ~= nil and string.find(dTb, "dbgInner") ~= nil)
  local realMt = debug.getmetatable(pt)
  assert(type(realMt) == "table" and realMt.__metatable == "locked")
  local mtTarget = {}
  debug.setmetatable(mtTarget, { __name = "DbgT" })
  assert(debug.getmetatable(mtTarget).__name == "DbgT")

  -- 12. GC completeness: string GC & collectgarbage modes
  assert(collectgarbage("isrunning") == true)
  collectgarbage("stop")
  assert(collectgarbage("isrunning") == false)
  collectgarbage("restart")
  assert(collectgarbage("isrunning") == true)
  local oldP = collectgarbage("setpause", 250)
  assert(oldP >= 100 and collectgarbage("setpause", oldP) == 250)
  local oldM = collectgarbage("setstepmul", 300)
  assert(oldM >= 1 and collectgarbage("setstepmul", oldM) == 300)
  collectgarbage("collect")
  local beforeKb = collectgarbage("count")
  do
    local pad = string.rep("x", 1024)
    for k = 1, 400 do
      local tmp = pad .. tostring(k) .. "!"
      assert(#tmp > 1024)
    end
  end
  local midKb = collectgarbage("count")
  collectgarbage("collect")
  local afterKb = collectgarbage("count")
  assert(midKb > beforeKb + 200 and afterKb < beforeKb + 100)

  return gsum + cval + is + pnext + #u8s
end
)lua",
       "return ext_test()"},
      {"lua-ext2",
       R"lua(
function ext2_test()
  -- 1. LuaJIT FFI: 64-bit literals, cdef, structs, unions, enums, arrays, VLAs, pointers, metatypes, C calls & JIT fast paths
  assert(ffi == nil)
  local ffi = require("ffi")
  assert(type(ffi) == "table" and type(ffi.os) == "string" and type(ffi.arch) == "string")
  assert(ffi.abi("64bit") == true and ffi.abi("32bit") == false and ffi.abi("le") == true)

  -- 64-bit integer literals & arithmetic
  local i64a, u64b = 123LL, 456ULL
  assert(type(i64a) == "cdata" and type(u64b) == "cdata")
  assert(tostring(i64a) == "123LL" and tostring(u64b) == "456ULL")
  assert(0xffLL == 255 and 0xdeadbeefULL == 3735928559 and 0b101010LL == 42)
  assert(i64a == 123 and i64a == 123LL and 123LL == 123ULL)
  assert(tostring(i64a + 77LL) == "200LL" and tostring(u64b - 56ULL) == "400ULL")
  assert(tostring(10LL * 20LL) == "200LL" and tostring(10LL / 3LL) == "3LL" and tostring(10LL % 3LL) == "1LL")
  assert(tostring(-123LL) == "-123LL" and (-1LL) < 0LL and 1ULL < 2ULL and not ((-1LL) < 1ULL))
  assert(tonumber(123456789LL) == 123456789)
  assert(ffi.cast("void*", 0) == nil)

  local gcFired = 0
  if not _G._ext2_ffi_init then
    ffi.cdef[[
      typedef struct Aligned {
        char a;
        int b;
        char c;
        double d;
      } Aligned;
      typedef union NumBits {
        int32_t i;
        float f;
      } NumBits;
      enum Color { COL_RED = 0, COL_GREEN = 5, COL_BLUE };
      typedef struct Vec2D { double x, y; } Vec2D;
      size_t strlen(const char *s);
      int memcmp(const void *a, const void *b, size_t n);
      double sin(double x);
      double cos(double x);
      int snprintf(char *buf, size_t n, const char *fmt, ...);
    ]]
    _G._ext2_Vec2D = ffi.metatype("Vec2D", {
      __add = function(a, b) return ffi.new("Vec2D", a.x + b.x, a.y + b.y) end,
      __eq = function(a, b) return a.x == b.x and a.y == b.y end,
      __tostring = function(a) return string.format("Vec2D(%g,%g)", a.x, a.y) end,
      __index = {
        norm2 = function(self) return self.x * self.x + self.y * self.y end,
      },
    })
    _G._ext2_ffi_init = true
  end

  assert(ffi.sizeof("Aligned") == 24 and ffi.alignof("Aligned") == 8)
  assert(ffi.offsetof("Aligned", "a") == 0 and ffi.offsetof("Aligned", "b") == 4)
  assert(ffi.offsetof("Aligned", "c") == 8 and ffi.offsetof("Aligned", "d") == 16)
  assert(ffi.C.COL_RED == 0 and ffi.C.COL_GREEN == 5 and ffi.C.COL_BLUE == 6)

  local al = ffi.new("Aligned", { a = 7, b = 1000, c = -3, d = 3.5 })
  assert(al.a == 7 and al.b == 1000 and al.c == -3 and al.d == 3.5)
  local alp = ffi.cast("Aligned*", al)
  assert(alp.b == 1000 and alp.d == 3.5)
  alp.b = 2000
  assert(al.b == 2000)

  local nb = ffi.new("NumBits")
  nb.f = 1.0
  assert(nb.i == 0x3F800000)

  -- Arrays, VLAs, 0-based indexing & pointer arithmetic
  local fa = ffi.new("int[4]", 7)
  assert(fa[0] == 7 and fa[3] == 7 and ffi.sizeof(fa) == 16)
  local vla = ffi.new("double[?]", 16)
  assert(ffi.sizeof(vla) == 128 and ffi.sizeof("double[?]", 16) == 128)
  for i = 0, 15 do vla[i] = i * 1.5 end
  local p0 = ffi.cast("double*", vla)
  local p5 = p0 + 5
  assert(p5[0] == 7.5 and (p5 - 2)[0] == 4.5 and (p5 - p0) == 5)

  -- Metatype & ffi.typeof / ffi.istype
  local Vec2D = _G._ext2_Vec2D
  local v1, v2 = Vec2D(3, 4), ffi.new("Vec2D", { x = 1, y = 2 })
  local v3 = v1 + v2
  assert(v3 == Vec2D(4, 6) and v3:norm2() == 52 and tostring(v3) == "Vec2D(4,6)")
  assert(ffi.istype("Vec2D", v3) and ffi.istype(Vec2D, v3) and not ffi.istype("Aligned", v3))
  assert(ffi.typeof("Vec2D") == Vec2D)

  -- ffi.copy, ffi.fill, ffi.string, ffi.errno, ffi.gc
  local cbuf = ffi.new("char[32]")
  ffi.fill(cbuf, 32, 0)
  ffi.copy(cbuf, "rivr-ffi")
  assert(ffi.string(cbuf) == "rivr-ffi" and ffi.string(cbuf, 4) == "rivr")
  local oldErr = ffi.errno(22)
  assert(ffi.errno(oldErr) == 22)
  do
    local tmp = ffi.gc(ffi.new("int[1]", 99), function(o) gcFired = gcFired + o[0] end)
    assert(tmp[0] == 99)
  end
  collectgarbage("collect")
  assert(gcFired == 99)

  -- Dynamic C calls via ffi.C and ffi.load("m")
  assert(tonumber(ffi.C.strlen("hello world")) == 11)
  assert(ffi.C.memcmp("abc", "abc", 3) == 0 and ffi.C.memcmp("abc", "abd", 3) < 0)
  local libm = ffi.load("m")
  assert(math.abs(ffi.C.sin(0.5) - math.sin(0.5)) < 1e-12)
  assert(math.abs(libm.cos(0.5) - math.cos(0.5)) < 1e-12)
  local sn = ffi.C.snprintf(cbuf, 32, "%s=%d %.2f", "val", ffi.new("int", 42), 3.25)
  assert(sn == 11 and ffi.string(cbuf, sn) == "val=42 3.25")

  -- JIT fast path on cdata typed arrays (double[], int32_t[], uint8_t[])
  local function cdataSum(da, ia, ba, n)
    local s = 0.0
    for i = 0, n - 1 do
      da[i] = i * 0.5
      ia[i] = i - 50
      ba[i] = i % 251
      s = s + da[i] + ia[i] + ba[i]
    end
    return s
  end
  local da = ffi.new("double[?]", 100)
  local ia = ffi.new("int32_t[?]", 100)
  local ba = ffi.new("uint8_t[?]", 100)
  local cdSum = cdataSum(da, ia, ba, 100) + cdataSum(da, ia, ba, 100)
  assert(math.abs(cdSum - 14750.0) < 1e-9)

  -- 2. Lexical _ENV, xpcall args, coroutine.isyieldable/close, resumable pcall/xpcall, package.*
  assert(_ENV == _G)
  local envRes = 0
  do
    local _ENV = { x = 40, y = 2, _assert = assert }
    z = x + y
    function addZ(k) return z + k end
    _assert(z == 42 and addZ(8) == 50)
    envRes = addZ(8)
  end
  assert(envRes == 50 and _G.z == nil and _G.addZ == nil)

  local xok1, xval1 = xpcall(function(a, b, c) return a + b * c end, tostring, 10, 4, 8)
  assert(xok1 and xval1 == 42)
  local xok2, xval2 = xpcall(function(tag) error(tag .. ":fail", 0) end, function(e) return "H:" .. e end, "xp")
  assert(not xok2 and xval2 == "H:xp:fail")

  assert(coroutine.isyieldable() == false)
  local pco = coroutine.create(function(base)
    assert(coroutine.isyieldable() == true)
    local okA, vA = pcall(function(k)
      assert(coroutine.isyieldable() == true)
      local r = coroutine.yield(k + 1)
      return r * 2
    end, base)
    local okB, vB = xpcall(function(msg)
      coroutine.yield("about-to-err")
      error(msg, 0)
    end, function(e) return "handled:" .. e end, "boom")
    return okA, vA, okB, vB
  end)
  assert(coroutine.isyieldable(pco) == true)
  local r1, y1 = coroutine.resume(pco, 10)
  assert(r1 and y1 == 11)
  local r2, y2 = coroutine.resume(pco, 21)
  assert(r2 and y2 == "about-to-err")
  local r3, okA, vA, okB, vB = coroutine.resume(pco)
  assert(r3 and okA == true and vA == 42 and okB == false and vB == "handled:boom")

  local closeLog = {}
  local cco = coroutine.create(function()
    local g <close> = setmetatable({}, { __close = function(_, e) closeLog[#closeLog + 1] = tostring(e) end })
    coroutine.yield("hold")
  end)
  assert(coroutine.resume(cco))
  local cok1 = coroutine.close(cco)
  assert(cok1 == true and coroutine.status(cco) == "dead" and closeLog[1] == "nil")
  assert(coroutine.close(cco) == true)
  local dco = coroutine.create(function() error("dead-err", 0) end)
  local dok, derr = coroutine.resume(dco)
  assert(not dok and derr == "dead-err")
  local dc1, de1 = coroutine.close(dco)
  assert(dc1 == false and de1 == "dead-err" and coroutine.close(dco) == true)

  assert(type(package.config) == "string" and string.sub(package.config, 1, 1) == "/")
  assert(package.searchers == package.loaders and #package.searchers >= 2)
  local spNil, spErr = package.searchpath("no.such.mod_xyz", "./?.lua")
  assert(spNil == nil and string.find(spErr, "no/such/mod_xyz%.lua") ~= nil)

  -- 3. debug.getlocal / setlocal / sethook / gethook / upvalueid / upvaluejoin / getregistry
  local function locFn(p1, p2)
    local locA = p1 + p2
    local n1, v1 = debug.getlocal(1, 1)
    local n3, v3 = debug.getlocal(1, 3)
    assert(n1 == "p1" and v1 == 10 and n3 == "locA" and v3 == 30)
    assert(debug.setlocal(1, 3, 99) == "locA")
    return locA
  end
  assert(debug.getlocal(locFn, 2) == "p2" and locFn(10, 20) == 99)

  local coLoc = coroutine.create(function(a)
    local b = a * 3
    coroutine.yield(b)
    return b
  end)
  assert(coroutine.resume(coLoc, 7))
  local cln, clv = debug.getlocal(coLoc, 0, 2)
  assert(cln == "b" and clv == 21)
  assert(debug.setlocal(coLoc, 0, 2, 77) == "b")
  local cokL, cresL = coroutine.resume(coLoc)
  assert(cokL and cresL == 77)

  local hEvents = { call = 0, ret = 0, line = 0, count = 0 }
  local function myHook(ev)
    if ev == "call" or ev == "tail call" then hEvents.call = hEvents.call + 1
    elseif ev == "return" then hEvents.ret = hEvents.ret + 1
    elseif ev == "line" then hEvents.line = hEvents.line + 1
    elseif ev == "count" then hEvents.count = hEvents.count + 1 end
  end
  debug.sethook(myHook, "crl", 5)
  local ghFn, ghMask, ghCnt = debug.gethook()
  assert(ghFn == myHook and ghMask == "crl" and ghCnt == 5)
  local function hookedWork(n)
    local s = 0
    for i = 1, n do s = s + i end
    return s
  end
  assert(hookedWork(10) == 55)
  debug.sethook()
  assert(debug.gethook() == nil)
  assert(hEvents.call >= 1 and hEvents.ret >= 1 and hEvents.line >= 3 and hEvents.count >= 1)

  local function mkPair(v)
    local x = v
    return function() return x end, function(nv) x = nv end
  end
  local g1, s1 = mkPair(10)
  local g2, s2 = mkPair(20)
  assert(debug.upvalueid(g1, 1) == debug.upvalueid(s1, 1))
  assert(debug.upvalueid(g1, 1) ~= debug.upvalueid(g2, 1))
  debug.upvaluejoin(g2, 1, g1, 1)
  assert(debug.upvalueid(g1, 1) == debug.upvalueid(g2, 1))
  s1(55)
  assert(g2() == 55)
  local reg = debug.getregistry()
  assert(type(reg) == "table")
  reg._ext2_key = 123
  assert(debug.getregistry()._ext2_key == 123)

  -- 4. string.dump + load binary chunks, io.popen/read("L"), os.*, math.*, jit.*
  local function dumpTarget(a, b)
    local function inner(k) return k * 2 end
    return inner(a + b) + tonumber(10LL)
  end
  local dumped = string.dump(dumpTarget)
  local stripped = string.dump(dumpTarget, true)
  assert(#stripped < #dumped and string.byte(dumped, 1) == 27)
  assert(load(dumped, "=d", "t") == nil)
  local loaded1 = assert(load(dumped, "=d", "b"))
  local loaded2 = assert(loadstring(stripped))
  assert(loaded1(3, 4) == 24 and loaded2(5, 6) == 32)

  local pf = assert(io.popen("echo popen-ok", "r"))
  local pline = pf:read("l")
  local pok, pwhy, pcode = pf:close()
  assert(pline == "popen-ok" and pok == true and pwhy == "exit" and pcode == 0)

  local tf = assert(io.tmpfile())
  assert(tf:setvbuf("no"))
  assert(tf:write("line1\nline2\n99\n"))
  assert(tf:seek("set", 0) == 0)
  assert(tf:read("L") == "line1\n" and tf:read("l") == "line2" and tf:read("n") == 99)
  assert(tf:close())

  local dt = os.date("!*t", 0)
  assert(dt.year == 1970 and dt.month == 1 and dt.day == 1 and dt.wday == 5 and dt.yday == 1)
  local tval = os.time({ year = 2025, month = 6, day = 15, hour = 12, min = 30, sec = 0 })
  assert(type(tval) == "number" and os.difftime(tval + 100, tval) == 100)
  assert(type(os.setlocale(nil)) == "string")
  assert(os.execute() == true)
  local eok1, ewhy1, ec1 = os.execute("true")
  local eok2, ewhy2, ec2 = os.execute("exit 7")
  assert(eok1 == true and ewhy1 == "exit" and ec1 == 0)
  assert(eok2 == nil and ewhy2 == "exit" and ec2 == 7)

  -- math.* (xoshiro256**, 2-arg atan, fmod, modf, frexp, ldexp, sinh, cosh, tanh)
  local rs1, rs2 = math.randomseed(12345, 67890)
  assert(rs1 == 12345 and rs2 == 67890)
  local rA, rB = math.random(), math.random(10, 20)
  assert(rA >= 0 and rA < 1 and rB >= 10 and rB <= 20)
  math.randomseed(12345, 67890)
  assert(math.random() == rA and math.random(10, 20) == rB)
  assert(math.abs(math.atan(1, 1) - math.pi / 4) < 1e-12)
  assert(math.fmod(7, 3) == 1 and math.fmod(-7, 3) == -1)
  local mi, mf = math.modf(3.25)
  assert(mi == 3 and mf == 0.25)
  local fm, fe = math.frexp(12)
  assert(fm == 0.75 and fe == 4 and math.ldexp(fm, fe) == 12)
  assert(math.abs(math.sinh(0)) < 1e-12 and math.abs(math.cosh(0) - 1) < 1e-12 and math.abs(math.tanh(0)) < 1e-12)

  -- jit.* control table
  assert(type(jit.version) == "string" and jit.version_num >= 20100)
  assert(jit.os == ffi.os and jit.arch == ffi.arch)
  local wasJit = jit.status()
  jit.off()
  assert(jit.status() == false)
  jit.flush()
  if wasJit then
    jit.on()
    assert(jit.status() == true)
  end

  return envRes + v3:norm2() + gcFired + loaded1(3, 4) + rB
end
)lua",
       "return ext2_test()"},
      {"lua-core3",
       R"lua(
function core3_test()
  local ffi = require("ffi")
  if not _G._core3_ffi_init then
    ffi.cdef[[
      typedef struct { int quot; int rem; } div_t;
      typedef struct { long quot; long rem; } ldiv_t;
      div_t div(int numer, int denom);
      ldiv_t ldiv(long numer, long denom);
      void qsort(void *base, size_t nmemb, size_t size, int (*compar)(const void *, const void *));
      typedef struct BF {
        unsigned a : 3;
        unsigned b : 5;
        int c : 4;
        unsigned : 0;
        uint16_t d : 10;
        int16_t e : 6;
      } BF;
      typedef struct Pair16 {
        int64_t x;
        int64_t y;
      } Pair16;
      typedef struct CbHolder {
        int (*cmp)(int, int);
        double (*scale)(double, float);
      } CbHolder;
    ]]
    _G._core3_ffi_init = true
  end

  -- 1. FFI C Callbacks via RIR JIT trampolines (qsort, :set, :free, implicit fn, struct field, >8 args, struct-by-value)
  local arr = ffi.new("int[6]", { 42, -7, 19, 0, 100, 3 })
  local asc = ffi.cast("int(*)(const void*, const void*)", function(pa, pb)
    local a = ffi.cast("const int*", pa)[0]
    local b = ffi.cast("const int*", pb)[0]
    if a < b then return -1 elseif a > b then return 1 else return 0 end
  end)
  ffi.C.qsort(arr, 6, ffi.sizeof("int"), asc)
  assert(arr[0] == -7 and arr[1] == 0 and arr[2] == 3 and arr[3] == 19 and arr[4] == 42 and arr[5] == 100)

  -- Rebind callback via :set(fn) and sort descending
  asc:set(function(pa, pb)
    local a = ffi.cast("const int*", pa)[0]
    local b = ffi.cast("const int*", pb)[0]
    if a > b then return -1 elseif a < b then return 1 else return 0 end
  end)
  ffi.C.qsort(arr, 6, ffi.sizeof("int"), asc)
  assert(arr[0] == 100 and arr[1] == 42 and arr[2] == 19 and arr[3] == 3 and arr[4] == 0 and arr[5] == -7)
  asc:free()

  -- Implicit Lua function conversion in C call
  ffi.C.qsort(arr, 6, ffi.sizeof("int"), function(pa, pb)
    return ffi.cast("const int*", pa)[0] - ffi.cast("const int*", pb)[0]
  end)
  assert(arr[0] == -7 and arr[5] == 100)

  -- Assigning Lua functions to struct function-pointer fields & calling them from Lua
  local holder = ffi.new("CbHolder")
  holder.cmp = function(a, b) return a * 10 + b end
  holder.scale = function(d, f) return d + f * 2.0 end
  assert(holder.cmp(3, 7) == 37)
  assert(math.abs(holder.scale(1.5, 2.25) - 6.0) < 1e-6)

  -- >8-arg C call + callback trampoline (10 integer arguments)
  local sum10 = ffi.cast("int(*)(int,int,int,int,int,int,int,int,int,int)", function(a,b,c,d,e,f,g,h,i,j)
    return a + b + c + d + e + f + g + h + i + j
  end)
  assert(sum10(1, 2, 3, 4, 5, 6, 7, 8, 9, 10) == 55)
  sum10:free()

  -- FFI Struct-by-Value (libc div_t 8B & ldiv_t 16B returns + 16B struct-by-value arg to callback)
  local dv = ffi.C.div(17, 5)
  assert(dv.quot == 3 and dv.rem == 2)
  local ldv = ffi.C.ldiv(10000000007LL, 1000000LL)
  assert(tonumber(ldv.quot) == 10000 and tonumber(ldv.rem) == 7)
  local pairCb = ffi.cast("int64_t(*)(Pair16)", function(p)
    return p.x * 3LL + p.y
  end)
  assert(tonumber(pairCb(ffi.new("Pair16", 10, 5))) == 35)
  assert(tonumber(pairCb({ x = 20, y = 7 })) == 67)
  pairCb:free()

  -- 2. FFI C Bitfields
  assert(ffi.sizeof("BF") == 8 and ffi.alignof("BF") == 4)
  local boA, biA, bwA = ffi.offsetof("BF", "a")
  local boB, biB, bwB = ffi.offsetof("BF", "b")
  local boC, biC, bwC = ffi.offsetof("BF", "c")
  assert(boA == 0 and biA == 0 and bwA == 3)
  assert(boB == 0 and biB == 3 and bwB == 5)
  assert(boC == 0 and biC == 8 and bwC == 4)
  local bf = ffi.new("BF", { a = 5, b = 27, c = -5, d = 900, e = -20 })
  assert(bf.a == 5 and bf.b == 27 and bf.c == -5 and bf.d == 900 and bf.e == -20)
  bf.a = 15  -- wraps to 3 bits = 7
  bf.c = -8  -- min 4-bit signed = -8
  bf.e = 31  -- max 6-bit signed = 31
  assert(bf.a == 7 and bf.b == 27 and bf.c == -8 and bf.d == 900 and bf.e == 31)

  -- 3. Full userdata + newproxy + __gc + metamethods
  local p0 = newproxy()
  assert(type(p0) == "userdata" and getmetatable(p0) == nil)
  local p1 = newproxy(true)
  local p2 = newproxy(p1)
  assert(type(p1) == "userdata" and type(p2) == "userdata" and getmetatable(p1) == getmetatable(p2))
  assert(p1 ~= p2 and not rawequal(p1, p2))
  local npStore = {}
  local npGcCount = 0
  local pmt = getmetatable(p1)
  pmt.__index = function(u, k) return npStore[k] end
  pmt.__newindex = function(u, k, v) npStore[k] = v end
  pmt.__tostring = function() return "ProxyObj" end
  pmt.__len = function() return 42 end
  pmt.__add = function(a, b) return 100 end
  pmt.__eq = function(a, b) return true end
  pmt.__call = function(u, x) return x * 2 end
  p1.hello = "world"
  assert(p2.hello == "world" and tostring(p1) == "ProxyObj" and #p1 == 42)
  assert((p1 + p2) == 100 and (p1 == p2) and not rawequal(p1, p2) and p1(21) == 42)
  do
    local gcp = newproxy(true)
    getmetatable(gcp).__gc = function() npGcCount = npGcCount + 1 end
  end
  collectgarbage("collect")
  assert(npGcCount == 1)

  -- 4. Core Lua C API (lua_* / luaL_*) + lightuserdata + package.loadlib
  local capi = require("_capi_test")
  assert(capi.stack_test() == 110)
  local st0 = capi.step()
  assert(capi.step() == st0 + 5 and capi.step() == st0 + 10)
  local ctr = capi.new(10)
  assert(type(ctr) == "userdata" and ctr:get() == 10 and ctr:add(5) == 15 and #ctr == 15)
  assert(tostring(ctr) == "Counter(15)")
  local lu1, lu2, lu3 = capi.lightud(1), capi.lightud(1), capi.lightud(2)
  assert(type(lu1) == "userdata" and lu1 == lu2 and rawequal(lu1, lu2) and lu1 ~= lu3)
  local cok1, cres1 = capi.pcall_fn(function(x) return x * 3 end, 7)
  assert(cok1 == true and cres1 == 21)
  local cok2, cres2 = capi.pcall_fn(function() error({ tag = "capi_err" }) end)
  assert(cok2 == false and type(cres2) == "table" and cres2.tag == "capi_err")
  local tok, terr = pcall(capi.throw_obj, { k = 99 })
  assert(not tok and type(terr) == "table" and terr.k == 99)
  do
    local deadCtr = capi.new(33)
    assert(deadCtr:get() == 33)
  end
  collectgarbage("collect")
  assert(capi.gc_sum() >= 33)

  local llNil, llErr, llWhere = package.loadlib("/no/such/library_rivr_xyz.so", "luaopen_x")
  assert(llNil == nil and type(llErr) == "string" and llWhere == "open")
  local llSym, llSErr, llSWhere = package.loadlib("libc.so.6", "rivr_no_such_sym_xyz")
  assert(llSym == nil and type(llSErr) == "string" and llSWhere == "init")
  assert(package.loadlib("libc.so.6", "*") == true)

  -- 5. Yielding across metamethods & generic iterators
  local ym = setmetatable({ val = 10 }, {
    __index = function(t, k)
      local y = coroutine.yield("idx:" .. k)
      return y + t.val
    end,
    __newindex = function(t, k, v)
      local y = coroutine.yield("newidx:" .. k .. "=" .. v)
      rawset(t, k, v + y)
    end,
    __call = function(t, x)
      local y = coroutine.yield("call:" .. x)
      return x + y
    end,
    __tostring = function(t)
      local y = coroutine.yield("tostr")
      return "YM:" .. y
    end,
    __add = function(a, b)
      local y = coroutine.yield("add")
      return a.val + b.val + y
    end,
    __lt = function(a, b)
      local y = coroutine.yield("lt")
      return y > 0
    end,
    __eq = function(a, b)
      local y = coroutine.yield("eq")
      return y == 1
    end,
  })
  local ym2 = setmetatable({ val = 20 }, getmetatable(ym))
  local callableIter = setmetatable({ i = 0 }, {
    __call = function(self)
      self.i = self.i + 1
      if self.i > 2 then return nil end
      local y = coroutine.yield("iter:" .. self.i)
      return self.i, y
    end,
  })
  local yco = coroutine.create(function()
    local a = ym.missing
    ym.added = 5
    local c = ym(7)
    local s = tostring(ym)
    local sm = ym + ym2
    local lt = ym < ym2
    local eq = (ym == ym2)
    local itSum = 0
    for k, v in callableIter do itSum = itSum + k * v end
    return a, ym.added, c, s, sm, lt, eq, itSum
  end)
  local okY, m1 = coroutine.resume(yco); assert(okY and m1 == "idx:missing")
  local okY2, m2 = coroutine.resume(yco, 4); assert(okY2 and m2 == "newidx:added=5")
  local okY3, m3 = coroutine.resume(yco, 3); assert(okY3 and m3 == "call:7")
  local okY4, m4 = coroutine.resume(yco, 2); assert(okY4 and m4 == "tostr")
  local okY5, m5 = coroutine.resume(yco, "ok"); assert(okY5 and m5 == "add")
  local okY6, m6 = coroutine.resume(yco, 100); assert(okY6 and m6 == "lt")
  local okY7, m7 = coroutine.resume(yco, 1); assert(okY7 and m7 == "eq")
  local okY8, m8 = coroutine.resume(yco, 1); assert(okY8 and m8 == "iter:1")
  local okY9, m9 = coroutine.resume(yco, 10); assert(okY9 and m9 == "iter:2")
  local okYf, ya, yadd, yc, ys, ysm, ylt, yeq, yit = coroutine.resume(yco, 20)
  assert(okYf and ya == 14 and yadd == 8 and yc == 9 and ys == "YM:ok" and ysm == 130 and ylt == true and yeq == true and yit == 50)

  -- 6. Non-string error(obj, level) objects through pcall/xpcall/debug.traceback
  local errTbl = { code = 42, msg = "boom" }
  local eok1, ev1 = pcall(function() error(errTbl, 2) end)
  assert(not eok1 and ev1 == errTbl)
  local eok2, ev2 = pcall(function() error(12345) end)
  assert(not eok2 and ev2 == 12345 and type(ev2) == "number")
  local eok3, ev3 = pcall(function() error(false) end)
  assert(not eok3 and ev3 == false)
  local eok4, ev4 = pcall(function() error(nil) end)
  assert(not eok4 and ev4 == nil)
  local eok5, ev5 = xpcall(function() error(errTbl) end, debug.traceback)
  assert(not eok5 and ev5 == errTbl)
  local eok6, ev6 = xpcall(function() error(errTbl) end, function(e) return { wrapped = e.code } end)
  assert(not eok6 and type(ev6) == "table" and ev6.wrapped == 42)

  -- 7. string.format %q and %a/%A completeness
  local tricky = "a\0b\01" .. "2\r\n\t\"\\\x07\x1f\x7f"
  local qstr = string.format("%q", tricky)
  assert(assert(load("return " .. qstr))() == tricky)
  local qflt = string.format("%q", 0.1)
  assert(assert(load("return " .. qflt))() == 0.1)
  assert(string.format("%q %q %q %q %q", 42, -7, true, false, nil) == "42 -7 true false nil")
  assert(string.format("%q %q %q", 1 / 0, -1 / 0, 0 / 0) == "1e9999 -1e9999 (0/0)")
  assert(not pcall(string.format, "%10q", "hi"))
  assert(not pcall(string.format, "%q", {}))
  assert(string.format("%a", 1.5) == "0x1.8p+0" and string.format("%A", -3.25) == "-0X1.AP+1")

  -- 8. tonumber(s, base) & hex floats
  assert(tonumber("  -ff  ", 16) == -255 and tonumber(" +101 ", 2) == 5 and tonumber("z", 36) == 35)
  assert(tonumber("ZZ", 36) == 1295 and tonumber("12g", 16) == nil and tonumber("0x10", 16) == nil)
  assert(tonumber("10\0a", 10) == nil and tonumber("   ", 10) == nil)
  assert(not pcall(tonumber, "10", 1) and not pcall(tonumber, "10", 37) and not pcall(tonumber, "10", 2.5))
  assert(tonumber(" 0x1.8p1 ") == 3.0 and tonumber("0x1.8") == 1.5 and tonumber("-0x1.fp+3") == -15.5)

  -- 9. select negative indices, gmatch init, assert multi-ret, table.concat, raw*
  local s1, s2 = select(-2, "a", "b", "c")
  assert(s1 == "b" and s2 == "c" and select("#", 1, nil, 3) == 3)
  assert(not pcall(select, 0, "a") and not pcall(select, -4, "a", "b", "c") and not pcall(select, 1.5, "a"))

  local gm = {}
  for w in string.gmatch("a b c d e", "%a", 5) do gm[#gm + 1] = w end
  assert(table.concat(gm, ",") == "c,d,e")
  local gmNeg = {}
  for w in string.gmatch("a b c d e", "%a", -3) do gmNeg[#gmNeg + 1] = w end
  assert(table.concat(gmNeg, ",") == "d,e")

  local a1, a2, a3 = assert("ok", 10, 20)
  assert(a1 == "ok" and a2 == 10 and a3 == 20)
  assert(not pcall(assert))
  local aok, aerr = pcall(assert, false, { code = 7 })
  assert(not aok and type(aerr) == "table" and aerr.code == 7)

  local ct = setmetatable({ 10, 20, 30, 40 }, { __len = function() return 3 end })
  assert(table.concat(ct, "-") == "10-20-30" and table.concat(ct, ":", 2, 4) == "20:30:40" and table.concat(ct, ",", 3, 2) == "")
  assert(not pcall(rawset, {}, nil, 1) and not pcall(rawset, {}, 0 / 0, 1))
  assert(rawget({}, nil) == nil and rawget({}, 0 / 0) == nil)
  assert(rawequal(0.0, -0.0) and not rawequal(0 / 0, 0 / 0))

  -- 10. GC step tuning
  local oldMul = collectgarbage("setstepmul", 100)
  local steps = 0
  while not collectgarbage("step", 1) do
    steps = steps + 1
    if steps > 10000 then break end
  end
  assert(steps > 0 and steps < 10000)
  assert(collectgarbage("step", 100000) == true)
  collectgarbage("setstepmul", oldMul)

  return 55 + 35 + 110 + ysm + yit
end
)lua",
       "return core3_test()"},
  };

  // Verify LUA_PATH / LUA_CPATH ';;' default substitution
  {
    const char* oldP = std::getenv("LUA_PATH");
    const char* oldP54 = std::getenv("LUA_PATH_5_4");
    const char* oldC = std::getenv("LUA_CPATH");
    const char* oldC54 = std::getenv("LUA_CPATH_5_4");
    std::string savedP = oldP ? oldP : "", savedP54 = oldP54 ? oldP54 : "";
    std::string savedC = oldC ? oldC : "", savedC54 = oldC54 ? oldC54 : "";
    ::unsetenv("LUA_PATH_5_4");
    ::unsetenv("LUA_CPATH_5_4");
    ::setenv("LUA_PATH", "/pre/?.lua;;/post/?.lua", 1);
    ::setenv("LUA_CPATH", ";;/cmod/?.so", 1);
    {
      VM envVm;
      u64 pv = envVm.rawGetStr(envVm.packageTbl, envVm.makeStr("path"));
      u64 cv = envVm.rawGetStr(envVm.packageTbl, envVm.makeStr("cpath"));
      if (!isStr(pv) || asStr(pv)->s != "/pre/?.lua;./?.lua;./?/init.lua;?.lua;/post/?.lua" ||
          !isStr(cv) || asStr(cv)->s != "./?.so;/cmod/?.so") {
        std::fprintf(stderr, "LUA_PATH/LUA_CPATH ;; expansion check failed\n");
        return false;
      }
    }
    if (oldP)
      ::setenv("LUA_PATH", savedP.c_str(), 1);
    else
      ::unsetenv("LUA_PATH");
    if (oldP54)
      ::setenv("LUA_PATH_5_4", savedP54.c_str(), 1);
    else
      ::unsetenv("LUA_PATH_5_4");
    if (oldC)
      ::setenv("LUA_CPATH", savedC.c_str(), 1);
    else
      ::unsetenv("LUA_CPATH");
    if (oldC54)
      ::setenv("LUA_CPATH_5_4", savedC54.c_str(), 1);
    else
      ::unsetenv("LUA_CPATH_5_4");
  }

  std::printf("rivr Lua 5.1 JIT (%s)\n", hostTarget() ? hostTarget() : "interp-only");
  std::printf("%-18s %12s %12s %10s %14s %s\n", "benchmark", "interp (ms)", "rir-jit (ms)", "speedup", "result", "check");
  std::printf("------------------------------------------------------------------------------\n");
  bool allOk = true;
  for (const Case& c : cases) {
    VM vmI, vmJ;
    vmI.rawSetStr(vmI.packagePreload, vmI.makeStr("_capi_test"), valCClosure(vmI.makeCClosure(luaopen_capi_test)));
    vmJ.rawSetStr(vmJ.packagePreload, vmJ.makeStr("_capi_test"), valCClosure(vmJ.makeCClosure(luaopen_capi_test)));
    vmI.interpOnly = vmI.silentPrint = vmJ.forceJit = vmJ.silentPrint = true;
    vmI.jitEnabled = false;
    vmJ.jitEnabled = true;
    vmJ.verifyIr = verifyIr;
    vmJ.dumpIr = dumpIr;
    bool ok1 = false, ok2 = false;
    runSource(vmI, c.code, c.name, ok1);
    runSource(vmJ, c.code, c.name, ok2);
    if (!ok1 || !ok2)
      return false;
    Parser pI(vmI, c.callExpr, std::strlen(c.callExpr)), pJ(vmJ, c.callExpr, std::strlen(c.callExpr));
    LuaProto *callI = pI.compileChunk("@call"), *callJ = pJ.compileChunk("@call");
    if (!callI || !callJ)
      return false;
    LuaClosure *clI = vmI.makeClosure(callI), *clJ = vmJ.makeClosure(callJ);
    u64 resJ = vmJ.call(valClosure(clJ), nullptr, 0);  // warmup JIT + verify-ir
    double t0 = vmNowMs();
    u64 resI = vmI.call(valClosure(clI), nullptr, 0);
    double t1 = vmNowMs();
    resJ = vmJ.call(valClosure(clJ), nullptr, 0);
    double t2 = vmNowMs();
    double msI = t1 - t0, msJ = t2 - t1;
    bool match = rawLuaEq(resI, resJ);
    allOk &= match;
    std::printf("%-18s %12.3f %12.3f %9.1fx %14s %s\n", c.name, msI, msJ, msJ > 0 ? msI / msJ : 0.0,
                vmJ.toString(resJ).c_str(), match ? "OK" : "MISMATCH");
  }
  return allOk;
}

int main(int argc, char** argv) {
  bool runBench = false, interpOnly = false, forceJit = false, dumpIr = false, verifyIr = false;
  const char* file = nullptr;
  std::vector<const char*> evalExprs;
  int fileIdx = argc;
  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    if (a == "-v" || a == "--version") {
      std::printf("rivr-luajit 0.1 (%s)\n", hostTarget() ? hostTarget() : "interp-only");
      return 0;
    } else if (a == "--bench" || a == "--test")
      runBench = true;
    else if (a == "--interp")
      interpOnly = true;
    else if (a == "--jit")
      forceJit = true;
    else if (a == "--dump-ir")
      dumpIr = true;
    else if (a == "--verify-ir")
      verifyIr = true;
    else if (a == "--no-verify-ir")
      verifyIr = false;
    else if (a == "-e" && i + 1 < argc)
      evalExprs.push_back(argv[++i]);
    else {
      file = argv[i];
      fileIdx = i;
      break;
    }
  }
  if (runBench || (!file && evalExprs.empty()))
    return runBenchSuite(verifyIr, dumpIr) ? 0 : 1;
  VM vm;
  vm.interpOnly = interpOnly;
  vm.jitEnabled = !interpOnly;
  vm.forceJit = forceJit;
  vm.dumpIr = dumpIr;
  vm.verifyIr = verifyIr;
  for (int i = 0; i < argc; i++)
    vm.rawSet(vm.argTbl, valNum((double)(i - fileIdx)), valStr(vm.makeStr(argv[i])));
  for (const char* expr : evalExprs) {
    bool ok = false;
    runSource(vm, expr, "=(command line)", ok);
    if (!ok)
      return 1;
  }
  if (!file)
    return 0;
  u32 len = 0;
  char* src = readFile(file, len);
  if (!src) {
    std::fprintf(stderr, "luajit: cannot open %s\n", file);
    return 1;
  }
  bool ok = false;
  std::string chunkName = std::string("@") + file;
  std::vector<u64> scriptArgs;
  for (int i = fileIdx + 1; i < argc; i++)
    scriptArgs.push_back(valStr(vm.makeStr(argv[i])));
  runSource(vm, src, chunkName.c_str(), ok, scriptArgs.empty() ? nullptr : scriptArgs.data(), scriptArgs.size());
  std::free(src);
  return ok ? 0 : 1;
}
