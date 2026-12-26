// rivr - Lua 5.1 bytecode VM and RIR SSA JIT using librivr.a
// Copyright (C) 2026 René Rebe <rene@exactco.de>
// SPDX-License-Identifier: GPL-2.0-only
#include "codegen/jit.h"
#include "codegen/target.h"
#include "comp/compile.h"
#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <csetjmp>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <deque>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

// ── NaN-boxed 64-bit LuaVal ─────────────────────────────────────────────────
// IEEE-754 doubles (including +/-inf and canonical quiet NaNs) satisfy v < TAG_NIL.
static constexpr u64 QNAN = 0xfff8000000000000ull, TAG_MASK = 0xffff000000000000ull, PAYLOAD = 0x0000ffffffffffffull;
static constexpr u64 TAG_NIL = 0xfff9000000000000ull, TAG_BOOL = 0xfffa000000000000ull, TAG_TBL = 0xfffb000000000000ull;
static constexpr u64 TAG_STR = 0xfffc000000000000ull, TAG_FUNC = 0xfffd000000000000ull, TAG_CFUNC = 0xfffe000000000000ull;
static constexpr u64 VAL_FALSE = TAG_BOOL, VAL_TRUE = TAG_BOOL | 1ull;

struct LuaTable;
struct LuaString;
struct LuaProto;
struct LuaClosure;
struct Upval;
struct VM;

static inline bool isNum(u64 v) { return v < TAG_NIL; }
static inline bool isNil(u64 v) { return v == TAG_NIL; }
static inline bool isBool(u64 v) { return (v & TAG_MASK) == TAG_BOOL; }
static inline bool isTbl(u64 v) { return (v & TAG_MASK) == TAG_TBL; }
static inline bool isStr(u64 v) { return (v & TAG_MASK) == TAG_STR; }
static inline bool isFunc(u64 v) { return (v & TAG_MASK) == TAG_FUNC; }
static inline bool isCFunc(u64 v) { return (v & TAG_MASK) == TAG_CFUNC; }
static inline bool isTruthy(u64 v) { return v != TAG_NIL && v != VAL_FALSE; }
static inline u64 valNum(double d) {
  u64 u = 0;
  std::memcpy(&u, &d, 8);
  return u >= TAG_NIL ? QNAN : u;
}
static inline double asNum(u64 v) {
  double d = 0;
  std::memcpy(&d, &v, 8);
  return d;
}
static inline u64 valBool(bool b) { return TAG_BOOL | (u64)b; }
static inline u64 valTbl(LuaTable* t) { return TAG_TBL | ((u64)(uintptr_t)t & PAYLOAD); }
static inline u64 valStr(LuaString* s) { return TAG_STR | ((u64)(uintptr_t)s & PAYLOAD); }
static inline u64 valClosure(LuaClosure* c) { return TAG_FUNC | ((u64)(uintptr_t)c & PAYLOAD); }
static inline u64 valCFunc(u64 id) { return TAG_CFUNC | (id & PAYLOAD); }
static inline LuaTable* asTbl(u64 v) { return (LuaTable*)(uintptr_t)(v & PAYLOAD); }
static inline LuaString* asStr(u64 v) { return (LuaString*)(uintptr_t)(v & PAYLOAD); }
static inline LuaClosure* asClosure(u64 v) { return (LuaClosure*)(uintptr_t)(v & PAYLOAD); }
static inline u64 asCFunc(u64 v) { return v & PAYLOAD; }
static inline bool rawLuaEq(u64 a, u64 b) { return (isNum(a) && isNum(b)) ? asNum(a) == asNum(b) : a == b; }
static inline double luaMod(double a, double b) { return a - std::floor(a / b) * b; }

static bool parseNumberStr(const std::string& s, double& out) {
  const char* p = s.c_str();
  const char* endAll = p + s.size();
  while (p < endAll && std::isspace((unsigned char)*p))
    p++;
  if (p == endAll)
    return false;
  char* end = nullptr;
  if (p + 1 < endAll && p[0] == '0' && (p[1] == 'x' || p[1] == 'X')) {
    unsigned long long u = std::strtoull(p, &end, 16);
    out = (double)u;
  } else {
    out = std::strtod(p, &end);
  }
  if (end == p)
    return false;
  while (end < endAll && std::isspace((unsigned char)*end))
    end++;
  return end == endAll;
}

struct LuaString {
  std::string s;
  u32 propId = 0;  // interned property ID (1-based; 0 = not interned yet)
};

// ── Hidden Classes (Shapes) & Table Layout ──────────────────────────────────
static constexpr u32 SHAPE_EMPTY = 0;
static constexpr u32 SHAPE_DICT = 1;
static constexpr u32 MAX_SHAPE_SLOTS = 64;

struct Shape {
  u32 id = 0, nslots = 0;
  std::unordered_map<u32, u32> propSlot;  // propId -> slot index
  std::unordered_map<u32, u32> trans;     // propId -> next shapeId
  std::vector<u32> slotProp;              // slot index -> propId (for next/pairs)
};

enum TableFlags : u32 {
  TF_HAS_META = 1u << 0,
  TF_NUM_MODE = 1u << 1,
  TF_MARKED = 1u << 2,
  TF_PROTO = 1u << 3,
  TF_ALIVE = 1u << 4,
};

struct TableExtra {
  std::unordered_map<i64, u64> intMap;
  std::unordered_map<LuaString*, u64> strMap;
  std::unordered_map<u64, u64> anyMap;
};

// Standard-layout prefix accessed directly by JIT machine code via offsetof.
struct TableHdr {
  double* numArr;
  i64 numLen;
  i64 numCap;
  u64* boxArr;
  i64 boxLen;
  i64 boxCap;
  u64* slots;
  u32 shapeId;
  u32 flags;
  LuaTable* metatable;
  TableExtra* extra;
};

struct LuaTable : TableHdr {
  u32 slotCap;
  u32 pad0;
  LuaTable* nextFree;
  u64 inlineArr[4];
};
static_assert(std::is_standard_layout_v<TableHdr>, "TableHdr must be standard layout");
static_assert(sizeof(TableHdr) <= sizeof(LuaTable), "TableHdr fits in LuaTable");

struct Upval {
  u64* loc;
  u64 closed;
  Upval* nextOpen;
  Upval* nextFree;
  u32 flags;  // bit 0: marked, bit 1: alive, bit 2: mutated
  u32 pad;
};
static_assert(std::is_standard_layout_v<Upval>, "Upval must be standard layout");

struct LuaClosure {
  LuaProto* proto;
  Upval** upvals;
  u32 nupvals;
  u32 flags;  // bit 0: marked, bit 1: alive
  LuaClosure* nextFree;
  Upval* inlineUpvals[4];
};
static_assert(std::is_standard_layout_v<LuaClosure>, "LuaClosure must be standard layout");

struct GcFrame {
  GcFrame* prev;
  u64* roots;
  u64 nroots;
};
static_assert(std::is_standard_layout_v<GcFrame>, "GcFrame must be standard layout");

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
  OP_CONCAT,
  OP_NEG,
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
  OP_VARARG,    // a = dst, b = nwant (or MULTRET)
  OP_INTRIN,
  OP_RET,  // a = first reg, b = nres (0, 1, ..., or MULTRET with c = fixed prefix count)
};

enum IntrinId : u8 {
  IN_SQRT,
  IN_ABS,
  IN_FLOOR,
  IN_MIN,
  IN_MAX,
};

enum CFuncId : u64 {
  CF_PRINT = 1,
  CF_TYPE,
  CF_TONUMBER,
  CF_TOSTRING,
  CF_ASSERT,
  CF_ERROR,
  CF_PCALL,
  CF_PAIRS,
  CF_IPAIRS,
  CF_IPAIRS_ITER,
  CF_NEXT,
  CF_SELECT,
  CF_UNPACK,
  CF_RAWGET,
  CF_RAWSET,
  CF_RAWEQUAL,
  CF_SETMETATABLE,
  CF_GETMETATABLE,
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
  // table
  CF_TBL_INSERT,
  CF_TBL_REMOVE,
  CF_TBL_CONCAT,
  CF_TBL_SORT,
  CF_TBL_MAXN,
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
  CF_STR_GSUB,
  // io / os
  CF_IO_WRITE,
  CF_IO_FLUSH,
  CF_OS_CLOCK,
  CF_OS_TIME,
  CF_OS_EXIT,
  // bit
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
};

struct BC {
  u8 op = 0, a = 0;
  u16 b = 0;
  i32 c = 0;
};

static constexpr u32 IC_UNINIT = ~0u, IC_MEGA = ~1u;
static constexpr u32 MAX_PIC = 4;

enum PropKind : u8 {
  PK_NONE = 0,
  PK_OWN = 1,
  PK_PROTO = 2,
};

struct PropICEntry {
  u32 shapeId = IC_UNINIT;
  u32 slot = 0;
  LuaTable* proto = nullptr;
  u64 epoch = 0;
  u64 cachedVal = TAG_NIL;
  u8 kind = PK_NONE;
  u8 valKind = 0;  // 0=unseen, 1=num, 2=tbl, 3=bool, 4=other/mixed
};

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
  u64 targets[MAX_PIC] = {0, 0, 0, 0};  // observed callee LuaVal (closure or cfunc)
};

struct UpvalDesc {
  bool inStack = false;
  bool mutated = false;
  u32 idx = 0;
};

using JitEntryFn = u64 (*)(VM*, LuaClosure*, u64*, u64);

struct LuaProto {
  std::string name;
  u32 nparams = 0, nregs = 0, callCount = 0, closureCount = 0;
  bool isVararg = false, hasLoops = false, hasFieldOpsInLoop = false, capturesOwnLocals = false;
  bool jitTried = false, isNumeric = false;
  LuaClosure* singleClosure = nullptr;
  JitEntryFn jitEntry = nullptr;
  std::vector<BC> code;
  std::vector<u64> consts;
  std::vector<UpvalDesc> upvalDescs;
  std::vector<LuaProto*> subProtos;
  std::vector<PropIC> propICs;
  std::vector<ElemIC> elemICs;
  std::vector<CallIC> callICs;
};

// ── Slab Allocator for GC Objects ───────────────────────────────────────────
template <class T, size_t CHUNK = 4096>
struct SlabPool {
  std::vector<T*> chunks;
  T* freeList = nullptr;
  size_t live = 0;

  ~SlabPool() {
    for (T* c : chunks)
      std::free(c);
  }
  T* alloc() {
    if (!freeList) {
      T* mem = (T*)std::calloc(CHUNK, sizeof(T));
      chunks.push_back(mem);
      for (size_t i = 0; i + 1 < CHUNK; i++)
        mem[i].nextFree = &mem[i + 1];
      mem[CHUNK - 1].nextFree = nullptr;
      freeList = mem;
    }
    T* obj = freeList;
    freeList = obj->nextFree;
    obj->nextFree = nullptr;
    live++;
    return obj;
  }
};

// ── VM Runtime ──────────────────────────────────────────────────────────────
struct ErrFrame {
  jmp_buf env;
  ErrFrame* prev = nullptr;
  GcFrame* savedGcTop = nullptr;
  size_t savedVTop = 0;
  Upval* savedOpenUpvals = nullptr;
};

struct VM {
  SlabPool<LuaTable, 4096> tblPool;
  SlabPool<LuaClosure, 1024> clPool;
  SlabPool<Upval, 1024> uvPool;
  std::vector<std::unique_ptr<LuaString>> strings;
  std::vector<std::unique_ptr<LuaProto>> protos;
  std::unordered_map<std::string, LuaString*> internStr;
  std::vector<Shape> shapes;
  std::unordered_map<std::string, u32> propIds;
  std::vector<LuaString*> propStrs;  // 1-based propId -> LuaString*
  std::unordered_map<std::string, u32> globalIdx;
  std::deque<u64> globalVals;
  std::vector<std::unique_ptr<JitImage>> jitImages;

  // GC state
  GcFrame* gcTop = nullptr;
  Upval* openUpvals = nullptr;
  size_t gcThreshold = 65536;
  u64 protoEpoch = 1;
  bool anyArithMeta = false;

  // Interpreter value stack & multi-return buffer
  std::vector<u64> vstack;
  size_t vtop = 0;
  std::vector<u64> retBuf;
  u32 nret = 0;

  // Error handling (pcall/error)
  ErrFrame* errTop = nullptr;
  u64 errVal = TAG_NIL;

  // Cached metamethod strings & string metatable
  LuaString *sIdx = nullptr, *sNewIdx = nullptr, *sAdd = nullptr, *sSub = nullptr, *sMul = nullptr;
  LuaString *sDiv = nullptr, *sMod = nullptr, *sPow = nullptr, *sUnm = nullptr, *sEq = nullptr;
  LuaString *sLt = nullptr, *sLe = nullptr, *sConcat = nullptr, *sLen = nullptr, *sCall = nullptr;
  LuaString *sToStr = nullptr, *sMetatable = nullptr;
  LuaTable* strMeta = nullptr;
  LuaTable* argTbl = nullptr;

  // RNG state for math.random
  u64 rngState = 1;

  // JIT / CLI config
  Target* target = nullptr;
  bool interpOnly = false, forceJit = false, dumpIr = false, verifyIr = false, silentPrint = false;
  u32 jitThreshold = 2, jitCompiled = 0;
  std::chrono::steady_clock::time_point startTime;

  VM() : startTime(std::chrono::steady_clock::now()) {
    vstack.resize(65536, TAG_NIL);
    retBuf.resize(256, TAG_NIL);
    // Shape 0 = empty, Shape 1 = dictionary mode
    shapes.push_back(Shape{SHAPE_EMPTY, 0, {}, {}, {}});
    shapes.push_back(Shape{SHAPE_DICT, 0, {}, {}, {}});
    propStrs.push_back(nullptr);  // 0 unused

    sIdx = makeStr("__index");
    sNewIdx = makeStr("__newindex");
    sAdd = makeStr("__add");
    sSub = makeStr("__sub");
    sMul = makeStr("__mul");
    sDiv = makeStr("__div");
    sMod = makeStr("__mod");
    sPow = makeStr("__pow");
    sUnm = makeStr("__unm");
    sEq = makeStr("__eq");
    sLt = makeStr("__lt");
    sLe = makeStr("__le");
    sConcat = makeStr("__concat");
    sLen = makeStr("__len");
    sCall = makeStr("__call");
    sToStr = makeStr("__tostring");
    sMetatable = makeStr("__metatable");

    initStdLib();
    if (const char* host = hostTarget())
      if ((target = targetByName(host)))
        enableHostExts(*target, true);
  }
  ~VM() {
    for (LuaTable* c : tblPool.chunks)
      for (size_t i = 0; i < 4096; i++)
        if (c[i].flags & TF_ALIVE)
          freeTableContents(&c[i]);
    for (LuaClosure* c : clPool.chunks)
      for (size_t i = 0; i < 1024; i++)
        if ((c[i].flags & 2u) && c[i].upvals && c[i].upvals != c[i].inlineUpvals)
          std::free(c[i].upvals);
  }

  static void freeTableContents(LuaTable* t) {
    if (t->numArr)
      std::free(t->numArr);
    if (t->boxArr && t->boxArr != t->inlineArr)
      std::free(t->boxArr);
    if (t->slots)
      std::free(t->slots);
    if (t->extra)
      delete t->extra;
    t->numArr = nullptr;
    t->boxArr = nullptr;
    t->slots = nullptr;
    t->extra = nullptr;
    t->flags = 0;
  }

  LuaString* makeStr(const std::string& s) {
    if (auto it = internStr.find(s); it != internStr.end())
      return it->second;
    strings.push_back(std::make_unique<LuaString>(LuaString{s, 0}));
    LuaString* ls = strings.back().get();
    internStr[s] = ls;
    return ls;
  }
  u32 internProp(LuaString* ls) {
    if (ls->propId)
      return ls->propId;
    u32 id = (u32)propStrs.size();
    ls->propId = id;
    propStrs.push_back(ls);
    propIds[ls->s] = id;
    return id;
  }
  u32 internProp(const std::string& s) { return internProp(makeStr(s)); }

  u32 transitionShape(u32 sid, u32 pid) {
    if (sid == SHAPE_DICT)
      return SHAPE_DICT;
    auto it = shapes[sid].trans.find(pid);
    if (it != shapes[sid].trans.end())
      return it->second;
    if (shapes[sid].nslots >= MAX_SHAPE_SLOTS)
      return SHAPE_DICT;
    Shape ns = shapes[sid];
    ns.id = (u32)shapes.size();
    ns.trans.clear();
    ns.propSlot[pid] = ns.nslots++;
    ns.slotProp.push_back(pid);
    shapes[sid].trans[pid] = ns.id;
    shapes.push_back(std::move(ns));
    return (u32)shapes.size() - 1;
  }

  // ── GC Mark & Sweep ───────────────────────────────────────────────────────
  void markVal(u64 v) {
    if (isTbl(v))
      markTable(asTbl(v));
    else if (isFunc(v))
      markClosure(asClosure(v));
  }
  void markTable(LuaTable* t) {
    if (!t || (t->flags & TF_MARKED))
      return;
    t->flags |= TF_MARKED;
    if (t->metatable)
      markTable(t->metatable);
    if (t->boxArr)
      for (i64 i = 0; i < t->boxLen; i++)
        markVal(t->boxArr[i]);
    if (t->slots && t->shapeId != SHAPE_DICT) {
      u32 ns = shapes[t->shapeId].nslots;
      for (u32 i = 0; i < ns; i++)
        markVal(t->slots[i]);
    }
    if (t->extra) {
      for (auto& kv : t->extra->intMap)
        markVal(kv.second);
      for (auto& kv : t->extra->strMap)
        markVal(kv.second);
      for (auto& kv : t->extra->anyMap) {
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
    for (u32 i = 0; i < cl->nupvals; i++)
      if (cl->upvals[i])
        markUpval(cl->upvals[i]);
  }
  void runGC() {
    for (u64 v : globalVals)
      markVal(v);
    for (size_t i = 0; i < vtop; i++)
      markVal(vstack[i]);
    for (u32 i = 0; i < nret && i < retBuf.size(); i++)
      markVal(retBuf[i]);
    markVal(errVal);
    if (strMeta)
      markTable(strMeta);
    if (argTbl)
      markTable(argTbl);
    for (Upval* uv = openUpvals; uv; uv = uv->nextOpen)
      markUpval(uv);
    for (GcFrame* f = gcTop; f; f = f->prev)
      for (u64 i = 0; i < f->nroots; i++)
        markVal(f->roots[i]);
    for (auto& p : protos) {
      for (u64 k : p->consts)
        markVal(k);
      if (p->singleClosure)
        markClosure(p->singleClosure);
      for (const PropIC& ic : p->propICs)
        for (u8 i = 0; i < ic.count; i++) {
          if (ic.entries[i].proto)
            markTable(ic.entries[i].proto);
          markVal(ic.entries[i].cachedVal);
        }
      for (const CallIC& ic : p->callICs)
        for (u8 i = 0; i < ic.count; i++)
          markVal(ic.targets[i]);
    }
    // Sweep tables
    for (LuaTable* c : tblPool.chunks) {
      for (size_t i = 0; i < 4096; i++) {
        LuaTable* t = &c[i];
        if (!(t->flags & TF_ALIVE))
          continue;
        if (t->flags & TF_MARKED) {
          t->flags &= ~TF_MARKED;
        } else {
          freeTableContents(t);
          t->nextFree = tblPool.freeList;
          tblPool.freeList = t;
          tblPool.live--;
        }
      }
    }
    // Sweep closures
    for (LuaClosure* c : clPool.chunks) {
      for (size_t i = 0; i < 1024; i++) {
        LuaClosure* cl = &c[i];
        if (!(cl->flags & 2u))
          continue;
        if (cl->flags & 1u) {
          cl->flags &= ~1u;
        } else {
          if (cl->upvals && cl->upvals != cl->inlineUpvals)
            std::free(cl->upvals);
          cl->upvals = nullptr;
          cl->flags = 0;
          cl->nextFree = clPool.freeList;
          clPool.freeList = cl;
          clPool.live--;
        }
      }
    }
    // Sweep upvalues
    for (Upval* c : uvPool.chunks) {
      for (size_t i = 0; i < 1024; i++) {
        Upval* uv = &c[i];
        if (!(uv->flags & 2u))
          continue;
        if (uv->flags & 1u) {
          uv->flags &= ~1u;
        } else {
          uv->flags = 0;
          uv->nextFree = uvPool.freeList;
          uvPool.freeList = uv;
          uvPool.live--;
        }
      }
    }
    gcThreshold = std::max<size_t>(65536, tblPool.live * 2 + 16384);
  }

  LuaTable* makeTable() {
    if (tblPool.live >= gcThreshold)
      runGC();
    LuaTable* t = tblPool.alloc();
    t->numArr = nullptr;
    t->numLen = t->numCap = 0;
    t->boxArr = nullptr;
    t->boxLen = t->boxCap = 0;
    t->slots = nullptr;
    t->shapeId = SHAPE_EMPTY;
    t->flags = TF_ALIVE;
    t->metatable = nullptr;
    t->extra = nullptr;
    t->slotCap = 0;
    return t;
  }
  LuaTable* makeArr1(u64 v0) {
    if (tblPool.live >= gcThreshold) {
      GcFrame gf{gcTop, &v0, 1};
      gcTop = &gf;
      runGC();
      gcTop = gf.prev;
    }
    LuaTable* t = tblPool.alloc();
    t->numArr = nullptr;
    t->numLen = t->numCap = 0;
    t->boxArr = t->inlineArr;
    t->boxLen = 1;
    t->boxCap = 4;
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
    if (tblPool.live >= gcThreshold) {
      u64 tmp[3] = {v0, v1, v2};
      GcFrame gf{gcTop, tmp, 3};
      gcTop = &gf;
      runGC();
      gcTop = gf.prev;
    }
    LuaTable* t = tblPool.alloc();
    t->numArr = nullptr;
    t->numLen = t->numCap = 0;
    t->boxArr = t->inlineArr;
    t->boxLen = 3;
    t->boxCap = 4;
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
    Upval* uv = uvPool.alloc();
    uv->loc = loc;
    uv->closed = TAG_NIL;
    uv->nextOpen = nullptr;
    uv->flags = 2u;  // alive
    return uv;
  }
  Upval* findOrAddOpenUpval(u64* loc) {
    Upval** pp = &openUpvals;
    while (*pp && (*pp)->loc > loc)
      pp = &(*pp)->nextOpen;
    if (*pp && (*pp)->loc == loc)
      return *pp;
    Upval* uv = makeUpval(loc);
    uv->nextOpen = *pp;
    *pp = uv;
    return uv;
  }
  void closeUpvals(u64* level) {
    while (openUpvals && openUpvals->loc >= level) {
      Upval* uv = openUpvals;
      openUpvals = uv->nextOpen;
      uv->closed = *uv->loc;
      uv->loc = &uv->closed;
      uv->nextOpen = nullptr;
    }
  }
  LuaClosure* makeClosure(LuaProto* proto) {
    LuaClosure* cl = clPool.alloc();
    cl->proto = proto;
    cl->nupvals = (u32)proto->upvalDescs.size();
    cl->flags = 2u;  // alive
    if (cl->nupvals <= 4)
      cl->upvals = cl->inlineUpvals;
    else
      cl->upvals = (Upval**)std::calloc(cl->nupvals, sizeof(Upval*));
    for (u32 i = 0; i < cl->nupvals; i++)
      cl->upvals[i] = nullptr;
    proto->closureCount++;
    if (proto->closureCount == 1)
      proto->singleClosure = cl;
    else
      proto->singleClosure = nullptr;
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
    return id;
  }

  // ── Error Handling ────────────────────────────────────────────────────────
  [[noreturn]] void raiseError(u64 val) {
    errVal = val;
    if (errTop) {
      ErrFrame* ef = errTop;
      errTop = ef->prev;
      closeUpvals(vstack.data() + ef->savedVTop);
      vtop = ef->savedVTop;
      gcTop = ef->savedGcTop;
      std::longjmp(ef->env, 1);
    }
    std::fprintf(stderr, "luajit: %s\n", toString(val).c_str());
    std::exit(1);
  }
  [[noreturn]] void raiseError(const std::string& msg) { raiseError(valStr(makeStr(msg))); }

  // ── Table Storage Operations ──────────────────────────────────────────────
  void tblDemoteNum(LuaTable* t) {
    if (!(t->flags & TF_NUM_MODE))
      return;
    i64 len = t->numLen;
    if (len <= 4) {
      t->boxArr = t->inlineArr;
      t->boxCap = 4;
    } else {
      t->boxCap = t->numCap;
      t->boxArr = (u64*)std::malloc((size_t)t->boxCap * sizeof(u64));
    }
    for (i64 i = 0; i < len; i++)
      t->boxArr[i] = valNum(t->numArr[i]);
    t->boxLen = len;
    std::free(t->numArr);
    t->numArr = nullptr;
    t->numLen = t->numCap = 0;
    t->flags &= ~TF_NUM_MODE;
  }
  void tblGrowBox(LuaTable* t, i64 need) {
    if (need <= t->boxCap)
      return;
    if (!t->boxArr && need <= 4) {
      t->boxArr = t->inlineArr;
      t->boxCap = 4;
      return;
    }
    i64 ncap = t->boxCap ? t->boxCap * 2 : 8;
    while (ncap < need)
      ncap *= 2;
    u64* nb = (u64*)std::malloc((size_t)ncap * sizeof(u64));
    if (t->boxLen > 0)
      std::memcpy(nb, t->boxArr, (size_t)t->boxLen * sizeof(u64));
    if (t->boxArr && t->boxArr != t->inlineArr)
      std::free(t->boxArr);
    t->boxArr = nb;
    t->boxCap = ncap;
  }
  void tblPushNum(LuaTable* t, double d) {
    if (t->numLen == t->numCap) {
      t->numCap = t->numCap ? t->numCap * 2 : 16;
      t->numArr = (double*)std::realloc(t->numArr, (size_t)t->numCap * sizeof(double));
    }
    t->numArr[t->numLen++] = d;
  }
  void tblDemoteDict(LuaTable* t) {
    if (t->shapeId == SHAPE_DICT)
      return;
    if (!t->extra)
      t->extra = new TableExtra();
    const Shape& sh = shapes[t->shapeId];
    for (u32 i = 0; i < sh.nslots; i++)
      if (t->slots[i] != TAG_NIL)
        t->extra->strMap[propStrs[sh.slotProp[i]]] = t->slots[i];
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
    if (!t->extra)
      return TAG_NIL;
    auto it = t->extra->strMap.find(key);
    return it != t->extra->strMap.end() ? it->second : TAG_NIL;
  }
  void rawSetStr(LuaTable* t, LuaString* key, u64 val) {
    if (t->flags & TF_PROTO) {
      protoEpoch++;
      if (key == sAdd || key == sSub || key == sMul || key == sDiv || key == sMod || key == sPow || key == sUnm)
        anyArithMeta = true;
    }
    if (t->shapeId == SHAPE_DICT) {
      if (!t->extra)
        t->extra = new TableExtra();
      if (val == TAG_NIL)
        t->extra->strMap.erase(key);
      else
        t->extra->strMap[key] = val;
      return;
    }
    u32 pid = internProp(key);
    auto it = shapes[t->shapeId].propSlot.find(pid);
    if (it != shapes[t->shapeId].propSlot.end()) {
      t->slots[it->second] = val;
      return;
    }
    u32 nsid = transitionShape(t->shapeId, pid);
    if (nsid == SHAPE_DICT) {
      tblDemoteDict(t);
      if (val != TAG_NIL)
        t->extra->strMap[key] = val;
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
  }

  u64 rawGet(LuaTable* t, u64 key) {
    if (isNum(key)) {
      double d = asNum(key);
      i64 k = (i64)d;
      if ((double)k == d && k >= 1) {
        if (t->flags & TF_NUM_MODE) {
          if (k <= t->numLen)
            return valNum(t->numArr[k - 1]);
        } else if (t->boxArr) {
          if (k <= t->boxLen)
            return t->boxArr[k - 1];
        }
        if (t->extra) {
          auto it = t->extra->intMap.find(k);
          if (it != t->extra->intMap.end())
            return it->second;
        }
        return TAG_NIL;
      }
      if ((double)k == d && t->extra) {
        auto it = t->extra->intMap.find(k);
        return it != t->extra->intMap.end() ? it->second : TAG_NIL;
      }
      if (t->extra) {
        auto it = t->extra->anyMap.find(key);
        return it != t->extra->anyMap.end() ? it->second : TAG_NIL;
      }
      return TAG_NIL;
    }
    if (isStr(key))
      return rawGetStr(t, asStr(key));
    if (isNil(key) || !t->extra)
      return TAG_NIL;
    auto it = t->extra->anyMap.find(key);
    return it != t->extra->anyMap.end() ? it->second : TAG_NIL;
  }

  void rawSet(LuaTable* t, u64 key, u64 val) {
    if (isNil(key))
      raiseError("table index is nil");
    if (t->flags & TF_PROTO)
      protoEpoch++;
    if (isNum(key)) {
      double d = asNum(key);
      if (std::isnan(d))
        raiseError("table index is NaN");
      i64 k = (i64)d;
      if ((double)k == d && k >= 1) {
        // Fresh table: commit to numArr if k==1 and numeric
        if (!(t->flags & TF_NUM_MODE) && !t->boxArr) {
          if (k == 1 && isNum(val)) {
            t->flags |= TF_NUM_MODE;
            tblPushNum(t, asNum(val));
            if (t->extra) {
              for (auto it = t->extra->intMap.find(t->numLen + 1);
                   it != t->extra->intMap.end() && isNum(it->second);
                   it = t->extra->intMap.find(t->numLen + 1)) {
                tblPushNum(t, asNum(it->second));
                t->extra->intMap.erase(it);
              }
            }
            return;
          }
          if (k <= 16) {
            tblGrowBox(t, k);
            for (i64 i = 0; i < k - 1; i++)
              t->boxArr[i] = TAG_NIL;
            t->boxArr[k - 1] = val;
            t->boxLen = k;
            return;
          }
        }
        if (t->flags & TF_NUM_MODE) {
          if (k <= t->numLen) {
            if (isNum(val)) {
              t->numArr[k - 1] = asNum(val);
              return;
            }
            tblDemoteNum(t);
          } else if (k == t->numLen + 1) {
            if (isNum(val)) {
              tblPushNum(t, asNum(val));
              if (t->extra) {
                for (auto it = t->extra->intMap.find(t->numLen + 1);
                     it != t->extra->intMap.end() && isNum(it->second);
                     it = t->extra->intMap.find(t->numLen + 1)) {
                  tblPushNum(t, asNum(it->second));
                  t->extra->intMap.erase(it);
                }
              }
              return;
            }
            tblDemoteNum(t);
          } else if (k <= t->numLen * 2 + 16) {
            tblDemoteNum(t);
          } else {
            if (!t->extra)
              t->extra = new TableExtra();
            if (val == TAG_NIL)
              t->extra->intMap.erase(k);
            else
              t->extra->intMap[k] = val;
            return;
          }
        }
        if (t->boxArr) {
          if (k <= t->boxLen) {
            t->boxArr[k - 1] = val;
            return;
          }
          if (k <= t->boxLen * 2 + 16) {
            tblGrowBox(t, k);
            for (i64 i = t->boxLen; i < k - 1; i++)
              t->boxArr[i] = TAG_NIL;
            t->boxArr[k - 1] = val;
            t->boxLen = k;
            if (t->extra && !t->extra->intMap.empty()) {
              for (auto it = t->extra->intMap.find(t->boxLen + 1);
                   it != t->extra->intMap.end();
                   it = t->extra->intMap.find(t->boxLen + 1)) {
                tblGrowBox(t, t->boxLen + 1);
                t->boxArr[t->boxLen++] = it->second;
                t->extra->intMap.erase(it);
              }
            }
            return;
          }
        }
        if (!t->extra)
          t->extra = new TableExtra();
        if (val == TAG_NIL)
          t->extra->intMap.erase(k);
        else
          t->extra->intMap[k] = val;
        return;
      }
      if (!t->extra)
        t->extra = new TableExtra();
      if ((double)k == d)
        if (val == TAG_NIL)
          t->extra->intMap.erase(k);
        else
          t->extra->intMap[k] = val;
      else if (val == TAG_NIL)
        t->extra->anyMap.erase(key);
      else
        t->extra->anyMap[key] = val;
      return;
    }
    if (isStr(key)) {
      rawSetStr(t, asStr(key), val);
      return;
    }
    if (!t->extra)
      t->extra = new TableExtra();
    if (val == TAG_NIL)
      t->extra->anyMap.erase(key);
    else
      t->extra->anyMap[key] = val;
  }

  i64 rawTblLen(LuaTable* t) {
    if (t->flags & TF_NUM_MODE) {
      i64 n = t->numLen;
      if (t->extra)
        while (t->extra->intMap.count(n + 1))
          n++;
      return n;
    }
    if (t->boxArr && t->boxLen > 0) {
      if (t->boxArr[t->boxLen - 1] != TAG_NIL) {
        i64 n = t->boxLen;
        if (t->extra)
          while (t->extra->intMap.count(n + 1))
            n++;
        return n;
      }
      // Binary search for a border i where boxArr[i-1] ~= nil and boxArr[i] == nil
      i64 lo = 0, hi = t->boxLen;
      while (hi - lo > 1) {
        i64 mid = (lo + hi) / 2;
        if (t->boxArr[mid - 1] == TAG_NIL)
          hi = mid;
        else
          lo = mid;
      }
      return lo;
    }
    i64 n = 0;
    if (t->extra)
      while (t->extra->intMap.count(n + 1))
        n++;
    return n;
  }

  // ── Metatables, IC Recording, and Semantic Operations ─────────────────────
  LuaTable* getMetatable(u64 v) const {
    if (isTbl(v))
      return asTbl(v)->metatable;
    if (isStr(v))
      return strMeta;
    return nullptr;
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

  u64 getTable(u64 obj, u64 key, ElemIC* ic = nullptr) {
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
      if (mm == TAG_NIL)
        return TAG_NIL;
      if (isTbl(mm)) {
        obj = mm;
        continue;
      }
      u64 args[2] = {obj, key};
      return call(mm, args, 2, 1);
    }
    raiseError("loop in gettable");
  }

  void setTable(u64 obj, u64 key, u64 val, ElemIC* ic = nullptr) {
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
        raiseError("attempt to index a non-table value");
      }
      if (isTbl(mm)) {
        obj = mm;
        continue;
      }
      u64 args[3] = {obj, key, val};
      call(mm, args, 3, 0);
      return;
    }
    raiseError("loop in settable");
  }

  // Record a PropIC entry for getField / setField
  void recordPropOwn(PropIC* ic, LuaTable* t, u32 slot, u64 val, bool isSet) {
    if (!ic || ic->mega || t->shapeId == SHAPE_DICT)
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
      if (e.kind == PK_OWN && e.shapeId == t->shapeId && e.proto == mt) {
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
      e.proto = mt;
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
      if (e.kind == PK_PROTO && e.shapeId == t->shapeId && e.proto == t->metatable) {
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
      e.proto = t->metatable;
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
          return call(mm, args, 2, 1);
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
      if (t->shapeId != SHAPE_DICT) {
        auto it = shapes[t->shapeId].propSlot.find(ic->propId);
        if (it != shapes[t->shapeId].propSlot.end()) {
          if (t->slots[it->second] != TAG_NIL || !(t->flags & TF_HAS_META) || rawGetStr(t->metatable, sNewIdx) == TAG_NIL) {
            if (t->flags & TF_PROTO) {
              protoEpoch++;
              LuaString* key = ic->key;
              if (key == sAdd || key == sSub || key == sMul || key == sDiv || key == sMod || key == sPow || key == sUnm)
                anyArithMeta = true;
            }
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
    double x = 0, y = 0;
    if (toNumberVal(a, x) && toNumberVal(b, y)) {
      double r = op == OP_ADD ? x + y : op == OP_SUB ? x - y
                                    : op == OP_MUL   ? x * y
                                    : op == OP_DIV   ? x / y
                                    : op == OP_MOD   ? luaMod(x, y)
                                                     : std::pow(x, y);
      return valNum(r);
    }
    LuaString* ev = op == OP_ADD ? sAdd : op == OP_SUB ? sSub
                                      : op == OP_MUL   ? sMul
                                      : op == OP_DIV   ? sDiv
                                      : op == OP_MOD   ? sMod
                                                       : sPow;
    u64 mm = getMetaEvent(a, ev);
    if (mm == TAG_NIL)
      mm = getMetaEvent(b, ev);
    if (mm != TAG_NIL) {
      u64 args[2] = {a, b};
      return call(mm, args, 2, 1);
    }
    raiseError("attempt to perform arithmetic on a non-number value");
  }

  u64 doNeg(u64 a) {
    double x = 0;
    if (toNumberVal(a, x))
      return valNum(-x);
    u64 mm = getMetaEvent(a, sUnm);
    if (mm != TAG_NIL) {
      u64 args[2] = {a, a};
      return call(mm, args, 2, 1);
    }
    raiseError("attempt to perform arithmetic on a non-number value");
  }

  u64 doLen(u64 a) {
    if (isStr(a))
      return valNum((double)asStr(a)->s.size());
    if (isTbl(a)) {
      u64 mm = getMetaEvent(a, sLen);
      if (mm != TAG_NIL) {
        u64 args[1] = {a};
        return call(mm, args, 1, 1);
      }
      return valNum((double)rawTblLen(asTbl(a)));
    }
    u64 mm = getMetaEvent(a, sLen);
    if (mm != TAG_NIL) {
      u64 args[1] = {a};
      return call(mm, args, 1, 1);
    }
    raiseError("attempt to get length of a non-table value");
  }

  u64 doConcat(u64 a, u64 b) {
    if ((isStr(a) || isNum(a)) && (isStr(b) || isNum(b)))
      return valStr(makeStr(toString(a) + toString(b)));
    u64 mm = getMetaEvent(a, sConcat);
    if (mm == TAG_NIL)
      mm = getMetaEvent(b, sConcat);
    if (mm != TAG_NIL) {
      u64 args[2] = {a, b};
      return call(mm, args, 2, 1);
    }
    raiseError("attempt to concatenate a non-string value");
  }

  bool doEq(u64 a, u64 b) {
    if (rawLuaEq(a, b))
      return true;
    if (isTbl(a) && isTbl(b)) {
      u64 mm1 = getMetaEvent(a, sEq), mm2 = getMetaEvent(b, sEq);
      if (mm1 != TAG_NIL && mm1 == mm2) {
        u64 args[2] = {a, b};
        return isTruthy(call(mm1, args, 2, 1));
      }
    }
    return false;
  }

  bool doLt(u64 a, u64 b) {
    if (isNum(a) && isNum(b))
      return asNum(a) < asNum(b);
    if (isStr(a) && isStr(b))
      return asStr(a)->s < asStr(b)->s;
    u64 mm1 = getMetaEvent(a, sLt), mm2 = getMetaEvent(b, sLt);
    if (mm1 != TAG_NIL && mm1 == mm2) {
      u64 args[2] = {a, b};
      return isTruthy(call(mm1, args, 2, 1));
    }
    raiseError("attempt to compare incompatible values");
  }

  bool doLe(u64 a, u64 b) {
    if (isNum(a) && isNum(b))
      return asNum(a) <= asNum(b);
    if (isStr(a) && isStr(b))
      return asStr(a)->s <= asStr(b)->s;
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
    raiseError("attempt to compare incompatible values");
  }

  std::string toString(u64 v) {
    if (isTbl(v)) {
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
    char buf[64];
    if (isTbl(v)) {
      std::snprintf(buf, sizeof(buf), "table: %p", (void*)asTbl(v));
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
    if (retBuf.size() < n)
      retBuf.resize(n, TAG_NIL);
  }

  void initStdLib();
  u64 callCFunc(u64 id, const u64* args, u64 nargs);
  u64 call(u64 callee, u64* args, u64 nargs, u16 nwant = 1);
  u64 execInterp(LuaClosure* cl, const u64* args, u64 nargs);
  void jitCompile(LuaProto* root);
};

// ── Lua 5.1 Pattern Matching (for string.find / string.gsub) ────────────────
namespace LuaPat {
struct MatchState {
  const char *src, *srcEnd, *pEnd;
  int level = 0;
  struct Cap {
    const char* init = nullptr;
    ptrdiff_t len = 0;  // -1 = unfinished, -2 = position capture
  } caps[32];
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

static const char* classEnd(const char* p, const char* pEnd) {
  if (*p == '%')
    return (p + 1 < pEnd) ? p + 2 : pEnd;
  if (*p == '[') {
    p++;
    if (p < pEnd && *p == '^')
      p++;
    do {
      if (p >= pEnd)
        return pEnd;
      if (*p == '%' && p + 1 < pEnd)
        p++;
      p++;
    } while (p < pEnd && *p != ']');
    return (p < pEnd) ? p + 1 : pEnd;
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
init:
  if (p >= ms.pEnd)
    return s;
  switch (*p) {
  case '(': {
    int l = ms.level;
    if (l >= 32)
      return nullptr;
    ms.caps[l].init = s;
    ms.caps[l].len = (p + 1 < ms.pEnd && *(p + 1) == ')') ? -2 : -1;
    ms.level = l + 1;
    const char* res = match(ms, s, (ms.caps[l].len == -2) ? p + 2 : p + 1);
    if (!res)
      ms.level = l;
    return res;
  }
  case ')': {
    int l = ms.level - 1;
    while (l >= 0 && ms.caps[l].len != -1)
      l--;
    if (l < 0)
      return nullptr;
    ms.caps[l].len = s - ms.caps[l].init;
    const char* res = match(ms, s, p + 1);
    if (!res)
      ms.caps[l].len = -1;
    return res;
  }
  case '$':
    if (p + 1 == ms.pEnd)
      return (s == ms.srcEnd) ? s : nullptr;
    break;
  default: break;
  }
  const char* ep = classEnd(p, ms.pEnd);
  bool m = (s < ms.srcEnd) && singleMatch((unsigned char)*s, p, ep);
  if (ep < ms.pEnd) {
    char q = *ep;
    if (q == '?') {
      if (m)
        if (const char* res = match(ms, s + 1, ep + 1))
          return res;
      p = ep + 1;
      goto init;
    }
    if (q == '*' || q == '+') {
      if (q == '+' && !m)
        return nullptr;
      const char* start = (q == '+') ? s + 1 : s;
      ptrdiff_t i = 0;
      while (start + i < ms.srcEnd && singleMatch((unsigned char)start[i], p, ep))
        i++;
      while (i >= 0) {
        if (const char* res = match(ms, start + i, ep + 1))
          return res;
        i--;
      }
      return nullptr;
    }
    if (q == '-') {
      for (;;) {
        if (const char* res = match(ms, s, ep + 1))
          return res;
        if (s < ms.srcEnd && singleMatch((unsigned char)*s, p, ep))
          s++;
        else
          return nullptr;
      }
    }
  }
  if (!m)
    return nullptr;
  s++;
  p = ep;
  goto init;
}
}  // namespace LuaPat

// ── Standard Library Implementation ─────────────────────────────────────────
void VM::initStdLib() {
  auto setG = [&](const char* name, u64 v) { globalVals[internGlobal(name)] = v; };
  auto setF = [&](LuaTable* t, const char* k, u64 v) { rawSetStr(t, makeStr(k), v); };

  setG("_VERSION", valStr(makeStr("Lua 5.1")));
  setG("print", valCFunc(CF_PRINT));
  setG("type", valCFunc(CF_TYPE));
  setG("tonumber", valCFunc(CF_TONUMBER));
  setG("tostring", valCFunc(CF_TOSTRING));
  setG("assert", valCFunc(CF_ASSERT));
  setG("error", valCFunc(CF_ERROR));
  setG("pcall", valCFunc(CF_PCALL));
  setG("pairs", valCFunc(CF_PAIRS));
  setG("ipairs", valCFunc(CF_IPAIRS));
  setG("next", valCFunc(CF_NEXT));
  setG("select", valCFunc(CF_SELECT));
  setG("unpack", valCFunc(CF_UNPACK));
  setG("rawget", valCFunc(CF_RAWGET));
  setG("rawset", valCFunc(CF_RAWSET));
  setG("rawequal", valCFunc(CF_RAWEQUAL));
  setG("setmetatable", valCFunc(CF_SETMETATABLE));
  setG("getmetatable", valCFunc(CF_GETMETATABLE));

  // math
  LuaTable* m = makeTable();
  setF(m, "pi", valNum(3.14159265358979323846));
  setF(m, "huge", valNum(HUGE_VAL));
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
  setG("math", valTbl(m));

  // table
  LuaTable* tb = makeTable();
  setF(tb, "insert", valCFunc(CF_TBL_INSERT));
  setF(tb, "remove", valCFunc(CF_TBL_REMOVE));
  setF(tb, "concat", valCFunc(CF_TBL_CONCAT));
  setF(tb, "sort", valCFunc(CF_TBL_SORT));
  setF(tb, "maxn", valCFunc(CF_TBL_MAXN));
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
  setF(st, "gsub", valCFunc(CF_STR_GSUB));
  setG("string", valTbl(st));
  strMeta = makeTable();
  strMeta->flags |= TF_PROTO;
  st->flags |= TF_PROTO;
  rawSetStr(strMeta, sIdx, valTbl(st));

  // io
  LuaTable* ioT = makeTable();
  setF(ioT, "write", valCFunc(CF_IO_WRITE));
  setF(ioT, "flush", valCFunc(CF_IO_FLUSH));
  setG("io", valTbl(ioT));

  // os
  LuaTable* osT = makeTable();
  setF(osT, "clock", valCFunc(CF_OS_CLOCK));
  setF(osT, "time", valCFunc(CF_OS_TIME));
  setF(osT, "exit", valCFunc(CF_OS_EXIT));
  setG("os", valTbl(osT));

  // bit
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
  setG("bit", valTbl(bt));

  argTbl = makeTable();
  setG("arg", valTbl(argTbl));
}

static i32 luaToBit(double d) {
  if (!std::isfinite(d))
    return 0;
  double t = std::fmod(std::trunc(d), 4294967296.0);
  return (i32)(u32)(t < 0.0 ? t + 4294967296.0 : t);
}

static i64 luaRelPos(i64 pos, i64 len) { return pos < 0 ? pos + len + 1 : pos; }

u64 VM::callCFunc(u64 id, const u64* args, u64 nargs) {
  auto arg = [&](u64 i) -> u64 { return i < nargs ? args[i] : TAG_NIL; };
  auto numArg = [&](u64 i, double def = 0.0) -> double {
    if (i >= nargs)
      return def;
    double d = 0;
    if (toNumberVal(args[i], d))
      return d;
    raiseError("bad argument (number expected)");
  };
  auto strArg = [&](u64 i) -> std::string {
    u64 v = arg(i);
    if (isStr(v))
      return asStr(v)->s;
    if (isNum(v))
      return toString(v);
    raiseError("bad argument (string expected)");
  };

  switch (id) {
  case CF_PRINT:
    if (!silentPrint) {
      for (u64 i = 0; i < nargs; i++)
        std::printf("%s%s", i ? "\t" : "", toString(args[i]).c_str());
      std::printf("\n");
    }
    nret = 0;
    return TAG_NIL;

  case CF_TYPE: {
    u64 v = arg(0);
    const char* s = isNil(v) ? "nil" : isBool(v) ? "boolean"
                                   : isNum(v)    ? "number"
                                   : isStr(v)    ? "string"
                                   : isTbl(v)    ? "table"
                                                 : "function";
    u64 r = valStr(makeStr(s));
    setRet(r);
    return r;
  }

  case CF_TONUMBER: {
    u64 v = arg(0);
    if (nargs >= 2 && !isNil(args[1])) {
      int base = (int)numArg(1);
      if (base < 2 || base > 36)
        raiseError("base out of range");
      if (!isStr(v) && !isNum(v)) {
        setRet(TAG_NIL);
        return TAG_NIL;
      }
      std::string s = isStr(v) ? asStr(v)->s : toString(v);
      const char* p = s.c_str();
      while (*p && std::isspace((unsigned char)*p))
        p++;
      char* end = nullptr;
      unsigned long long u = std::strtoull(p, &end, base);
      while (*end && std::isspace((unsigned char)*end))
        end++;
      u64 r = (end != p && *end == '\0') ? valNum((double)u) : TAG_NIL;
      setRet(r);
      return r;
    }
    double d = 0;
    u64 r = toNumberVal(v, d) ? valNum(d) : TAG_NIL;
    setRet(r);
    return r;
  }

  case CF_TOSTRING: {
    u64 r = valStr(makeStr(toString(arg(0))));
    setRet(r);
    return r;
  }

  case CF_ASSERT:
    if (!isTruthy(arg(0)))
      raiseError(nargs >= 2 ? args[1] : valStr(makeStr("assertion failed!")));
    ensureRet(nargs);
    for (u64 i = 0; i < nargs; i++)
      retBuf[i] = args[i];
    nret = (u32)nargs;
    return nargs ? args[0] : TAG_NIL;

  case CF_ERROR:
    raiseError(nargs ? args[0] : TAG_NIL);

  case CF_PCALL: {
    if (!nargs)
      raiseError("bad argument #1 to 'pcall' (value expected)");
    ErrFrame ef;
    ef.prev = errTop;
    ef.savedGcTop = gcTop;
    ef.savedVTop = vtop;
    ef.savedOpenUpvals = openUpvals;
    errTop = &ef;
    if (setjmp(ef.env) == 0) {
      std::vector<u64> cargs(nargs > 1 ? nargs - 1 : 0);
      for (u64 i = 1; i < nargs; i++)
        cargs[i - 1] = args[i];
      u64 first = call(args[0], cargs.data(), cargs.size(), MULTRET);
      errTop = ef.prev;
      u32 nr = nret;
      ensureRet(nr + 1);
      for (u32 i = nr; i > 0; i--)
        retBuf[i] = (i == 1 && nr >= 1) ? first : retBuf[i - 1];
      retBuf[0] = VAL_TRUE;
      nret = nr + 1;
      return VAL_TRUE;
    } else {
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
    // Ordered traversal: [numArr/boxArr 1..len] -> [shape slots] -> [intMap] -> [strMap] -> [anyMap]
    std::vector<std::pair<u64, u64>> entries;
    if (t->flags & TF_NUM_MODE) {
      for (i64 i = 0; i < t->numLen; i++)
        entries.push_back({valNum((double)(i + 1)), valNum(t->numArr[i])});
    } else if (t->boxArr) {
      for (i64 i = 0; i < t->boxLen; i++)
        if (t->boxArr[i] != TAG_NIL)
          entries.push_back({valNum((double)(i + 1)), t->boxArr[i]});
    }
    if (t->slots && t->shapeId != SHAPE_DICT) {
      const Shape& sh = shapes[t->shapeId];
      for (u32 i = 0; i < sh.nslots; i++)
        if (t->slots[i] != TAG_NIL)
          entries.push_back({valStr(propStrs[sh.slotProp[i]]), t->slots[i]});
    }
    if (t->extra) {
      for (auto& kv : t->extra->intMap)
        entries.push_back({valNum((double)kv.first), kv.second});
      for (auto& kv : t->extra->strMap)
        entries.push_back({valStr(kv.first), kv.second});
      for (auto& kv : t->extra->anyMap)
        entries.push_back({kv.first, kv.second});
    }
    if (isNil(k)) {
      if (entries.empty()) {
        setRet(TAG_NIL);
        return TAG_NIL;
      }
      setRet2(entries[0].first, entries[0].second);
      return entries[0].first;
    }
    for (size_t i = 0; i < entries.size(); i++) {
      if (rawLuaEq(entries[i].first, k)) {
        if (i + 1 < entries.size()) {
          setRet2(entries[i + 1].first, entries[i + 1].second);
          return entries[i + 1].first;
        }
        setRet(TAG_NIL);
        return TAG_NIL;
      }
    }
    setRet(TAG_NIL);
    return TAG_NIL;
  }

  case CF_PAIRS: {
    u64 t = arg(0);
    ensureRet(3);
    retBuf[0] = valCFunc(CF_NEXT);
    retBuf[1] = t;
    retBuf[2] = TAG_NIL;
    nret = 3;
    return retBuf[0];
  }

  case CF_IPAIRS: {
    u64 t = arg(0);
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
    u64 v = isTbl(t) ? rawGet(asTbl(t), valNum((double)i)) : TAG_NIL;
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
    i64 i = (i64)numArg(0);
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

  case CF_UNPACK: {
    u64 tv = arg(0);
    if (!isTbl(tv))
      raiseError("bad argument #1 to 'unpack' (table expected)");
    LuaTable* t = asTbl(tv);
    i64 i = nargs >= 2 && !isNil(args[1]) ? (i64)numArg(1) : 1;
    i64 j = nargs >= 3 && !isNil(args[2]) ? (i64)numArg(2) : rawTblLen(t);
    if (i > j) {
      nret = 0;
      return TAG_NIL;
    }
    u32 cnt = (u32)(j - i + 1);
    ensureRet(cnt);
    for (i64 k = i; k <= j; k++)
      retBuf[(size_t)(k - i)] = rawGet(t, valNum((double)k));
    nret = cnt;
    return retBuf[0];
  }

  case CF_RAWGET: {
    u64 tv = arg(0);
    if (!isTbl(tv))
      raiseError("bad argument #1 to 'rawget' (table expected)");
    u64 r = rawGet(asTbl(tv), arg(1));
    setRet(r);
    return r;
  }

  case CF_RAWSET: {
    u64 tv = arg(0);
    if (!isTbl(tv))
      raiseError("bad argument #1 to 'rawset' (table expected)");
    rawSet(asTbl(tv), arg(1), arg(2));
    setRet(tv);
    return tv;
  }

  case CF_RAWEQUAL: {
    u64 r = valBool(rawLuaEq(arg(0), arg(1)));
    setRet(r);
    return r;
  }

  case CF_SETMETATABLE: {
    u64 tv = arg(0), mv = arg(1);
    if (!isTbl(tv))
      raiseError("bad argument #1 to 'setmetatable' (table expected)");
    LuaTable* t = asTbl(tv);
    if (t->metatable && rawGetStr(t->metatable, sMetatable) != TAG_NIL)
      raiseError("cannot change a protected metatable");
    if (isNil(mv)) {
      t->metatable = nullptr;
      t->flags &= ~TF_HAS_META;
      if (t->flags & TF_PROTO)
        protoEpoch++;
    } else if (isTbl(mv)) {
      LuaTable* mt = asTbl(mv);
      bool wasProto = (t->flags & TF_PROTO) != 0;
      bool mtNewProto = !(mt->flags & TF_PROTO);
      t->metatable = mt;
      t->flags |= TF_HAS_META;
      mt->flags |= TF_PROTO;
      u64 idx = rawGetStr(mt, sIdx);
      if (isTbl(idx))
        asTbl(idx)->flags |= TF_PROTO;
      if (rawGetStr(mt, sAdd) != TAG_NIL || rawGetStr(mt, sSub) != TAG_NIL || rawGetStr(mt, sMul) != TAG_NIL ||
          rawGetStr(mt, sDiv) != TAG_NIL || rawGetStr(mt, sMod) != TAG_NIL || rawGetStr(mt, sPow) != TAG_NIL ||
          rawGetStr(mt, sUnm) != TAG_NIL)
        anyArithMeta = true;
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
    u64 r = valNum(std::atan(numArg(0)));
    setRet(r);
    return r;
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
    u64 r = valNum(std::log(numArg(0)));
    setRet(r);
    return r;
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
    rngState = rngState * 6364136223846793005ull + 1442695040888963407ull;
    double u = (double)((rngState >> 11) & ((1ull << 53) - 1)) * (1.0 / 9007199254740992.0);
    double r = u;
    if (nargs == 1) {
      i64 hi = (i64)numArg(0);
      r = std::floor(u * (double)hi) + 1.0;
    } else if (nargs >= 2) {
      i64 lo = (i64)numArg(0), hi = (i64)numArg(1);
      r = std::floor(u * (double)(hi - lo + 1)) + (double)lo;
    }
    u64 rv = valNum(r);
    setRet(rv);
    return rv;
  }
  case CF_MATH_RANDOMSEED:
    rngState = (u64)(i64)numArg(0);
    nret = 0;
    return TAG_NIL;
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
    i64 e = rawTblLen(t);
    i64 pos = (nargs >= 2 && !isNil(args[1])) ? (i64)numArg(1) : e;
    if (e == 0 || pos < 1 || pos > e) {
      setRet(TAG_NIL);
      return TAG_NIL;
    }
    u64 res = rawGet(t, valNum((double)pos));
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
    std::string sep = (nargs >= 2 && !isNil(args[1])) ? strArg(1) : "";
    i64 i = (nargs >= 3 && !isNil(args[2])) ? (i64)numArg(2) : 1;
    i64 j = (nargs >= 4 && !isNil(args[3])) ? (i64)numArg(3) : rawTblLen(t);
    std::string out;
    for (i64 k = i; k <= j; k++) {
      if (k > i)
        out += sep;
      u64 v = rawGet(t, valNum((double)k));
      if (!isStr(v) && !isNum(v))
        raiseError("invalid value in table for 'concat'");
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
      GcFrame gf{gcTop, tmp.data(), (u64)tmp.size()};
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
    if (t->flags & TF_NUM_MODE)
      mx = (double)t->numLen;
    else if (t->boxArr) {
      for (i64 i = t->boxLen; i >= 1; i--)
        if (t->boxArr[i - 1] != TAG_NIL) {
          mx = (double)i;
          break;
        }
    }
    if (t->extra) {
      for (auto& kv : t->extra->intMap)
        if ((double)kv.first > mx)
          mx = (double)kv.first;
      for (auto& kv : t->extra->anyMap)
        if (isNum(kv.first) && asNum(kv.first) > mx)
          mx = asNum(kv.first);
    }
    u64 r = valNum(mx);
    setRet(r);
    return r;
  }

  // ── string ────────────────────────────────────────────────────────────────
  case CF_STR_LEN: {
    u64 r = valNum((double)strArg(0).size());
    setRet(r);
    return r;
  }

  case CF_STR_SUB: {
    std::string s = strArg(0);
    i64 len = (i64)s.size();
    i64 i = luaRelPos((i64)numArg(1), len);
    i64 j = (nargs >= 3 && !isNil(args[2])) ? luaRelPos((i64)numArg(2), len) : len;
    if (i < 1)
      i = 1;
    if (j > len)
      j = len;
    u64 r = (i <= j) ? valStr(makeStr(s.substr((size_t)(i - 1), (size_t)(j - i + 1)))) : valStr(makeStr(""));
    setRet(r);
    return r;
  }

  case CF_STR_BYTE: {
    std::string s = strArg(0);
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
    for (u64 i = 0; i < nargs; i++)
      out.push_back((char)(unsigned char)(int)numArg(i));
    u64 r = valStr(makeStr(out));
    setRet(r);
    return r;
  }

  case CF_STR_REP: {
    std::string s = strArg(0);
    i64 n = (i64)numArg(1);
    std::string out;
    if (n > 0) {
      out.reserve(s.size() * (size_t)n);
      for (i64 i = 0; i < n; i++)
        out += s;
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
    std::string fmt = strArg(0), out;
    u64 ai = 1;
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
      // Flags
      while (i < fmt.size() && (fmt[i] == '-' || fmt[i] == '+' || fmt[i] == ' ' || fmt[i] == '#' || fmt[i] == '0'))
        i++;
      // Width
      while (i < fmt.size() && std::isdigit((unsigned char)fmt[i]))
        i++;
      // Precision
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
        int n = std::snprintf(buf, sizeof(buf), cf.c_str(), (long long)numArg(ai++));
        out.append(buf, (size_t)std::max(0, n));
      } else if (spec == 'u' || spec == 'x' || spec == 'X' || spec == 'o') {
        std::string cf = fspec.substr(0, fspec.size() - 1) + "ll" + spec;
        double d = numArg(ai++);
        unsigned long long uv = d < 0 ? (unsigned long long)(long long)d : (unsigned long long)d;
        int n = std::snprintf(buf, sizeof(buf), cf.c_str(), uv);
        out.append(buf, (size_t)std::max(0, n));
      } else if (spec == 'f' || spec == 'e' || spec == 'E' || spec == 'g' || spec == 'G') {
        int n = std::snprintf(buf, sizeof(buf), fspec.c_str(), numArg(ai++));
        out.append(buf, (size_t)std::max(0, n));
      } else if (spec == 'c') {
        out.push_back((char)(unsigned char)(int)numArg(ai++));
      } else if (spec == 's') {
        std::string sv = toString(arg(ai++));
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
        std::string sv = strArg(ai++);
        out.push_back('"');
        for (char c : sv)
          if (c == '"' || c == '\\' || c == '\n') {
            out.push_back('\\');
            out.push_back(c);
          } else if (c == '\r')
            out += "\\r";
          else if (c == '\0')
            out += "\\000";
          else
            out.push_back(c);
        out.push_back('"');
      } else {
        raiseError(std::string("invalid option '%") + spec + "' to 'format'");
      }
    }
    u64 r = valStr(makeStr(out));
    setRet(r);
    return r;
  }

  case CF_STR_FIND: {
    std::string s = strArg(0), p = strArg(1);
    i64 len = (i64)s.size();
    i64 init = (nargs >= 3 && !isNil(args[2])) ? luaRelPos((i64)numArg(2), len) : 1;
    if (init < 1)
      init = 1;
    if (init > len + 1) {
      setRet(TAG_NIL);
      return TAG_NIL;
    }
    bool plain = nargs >= 4 && isTruthy(args[3]);
    if (plain || p.find_first_of("^$*+?.([%-") == std::string::npos) {
      size_t pos = s.find(p, (size_t)(init - 1));
      if (pos == std::string::npos) {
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
      if (const char* res = LuaPat::match(ms, s1, pat)) {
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

  case CF_STR_GSUB: {
    std::string s = strArg(0), p = strArg(1);
    u64 repl = arg(2);
    i64 maxS = (nargs >= 4 && !isNil(args[3])) ? (i64)numArg(3) : (i64)s.size() + 1;
    bool anchor = (!p.empty() && p[0] == '^');
    const char* pat = p.data() + (anchor ? 1 : 0);
    LuaPat::MatchState ms;
    ms.src = s.data();
    ms.srcEnd = s.data() + s.size();
    ms.pEnd = p.data() + p.size();
    std::string out;
    const char* cur = ms.src;
    i64 n = 0;
    while (n < maxS) {
      ms.level = 0;
      const char* e = LuaPat::match(ms, cur, pat);
      if (e) {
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
                if (idx < ms.level && ms.caps[idx].len >= 0)
                  out.append(ms.caps[idx].init, (size_t)ms.caps[idx].len);
              } else
                out.push_back(c);
            } else
              out.push_back(rs[i]);
          }
        } else if (isTbl(repl)) {
          std::string k = (ms.level > 0 && ms.caps[0].len >= 0) ? std::string(ms.caps[0].init, (size_t)ms.caps[0].len) : whole;
          u64 rv = getTable(repl, valStr(makeStr(k)));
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
    out.append(cur, (size_t)(ms.srcEnd - cur));
    u64 r = valStr(makeStr(out));
    setRet2(r, valNum((double)n));
    return r;
  }

  // ── io / os ───────────────────────────────────────────────────────────────
  case CF_IO_WRITE:
    if (!silentPrint)
      for (u64 i = 0; i < nargs; i++)
        std::fputs(strArg(i).c_str(), stdout);
    setRet(VAL_TRUE);
    return VAL_TRUE;

  case CF_IO_FLUSH:
    std::fflush(stdout);
    setRet(VAL_TRUE);
    return VAL_TRUE;

  case CF_OS_CLOCK: {
    double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - startTime).count();
    u64 r = valNum(s);
    setRet(r);
    return r;
  }

  case CF_OS_TIME: {
    u64 r = valNum((double)std::time(nullptr));
    setRet(r);
    return r;
  }

  case CF_OS_EXIT:
    std::exit(nargs >= 1 ? (int)numArg(0) : 0);

  // ── bit ───────────────────────────────────────────────────────────────────
  case CF_BIT_TOBIT: {
    u64 r = valNum((double)luaToBit(numArg(0)));
    setRet(r);
    return r;
  }
  case CF_BIT_BNOT: {
    u64 r = valNum((double)(~luaToBit(numArg(0))));
    setRet(r);
    return r;
  }
  case CF_BIT_BAND: {
    i32 v = luaToBit(numArg(0));
    for (u64 i = 1; i < nargs; i++)
      v &= luaToBit(numArg(i));
    u64 r = valNum((double)v);
    setRet(r);
    return r;
  }
  case CF_BIT_BOR: {
    i32 v = luaToBit(numArg(0));
    for (u64 i = 1; i < nargs; i++)
      v |= luaToBit(numArg(i));
    u64 r = valNum((double)v);
    setRet(r);
    return r;
  }
  case CF_BIT_BXOR: {
    i32 v = luaToBit(numArg(0));
    for (u64 i = 1; i < nargs; i++)
      v ^= luaToBit(numArg(i));
    u64 r = valNum((double)v);
    setRet(r);
    return r;
  }
  case CF_BIT_LSHIFT: {
    u32 v = (u32)luaToBit(numArg(0)), n = (u32)luaToBit(numArg(1)) & 31u;
    u64 r = valNum((double)(i32)(v << n));
    setRet(r);
    return r;
  }
  case CF_BIT_RSHIFT: {
    u32 v = (u32)luaToBit(numArg(0)), n = (u32)luaToBit(numArg(1)) & 31u;
    u64 r = valNum((double)(i32)(v >> n));
    setRet(r);
    return r;
  }
  case CF_BIT_ARSHIFT: {
    i32 v = luaToBit(numArg(0));
    u32 n = (u32)luaToBit(numArg(1)) & 31u;
    u64 r = valNum((double)(v >> n));
    setRet(r);
    return r;
  }
  case CF_BIT_ROL: {
    u32 v = (u32)luaToBit(numArg(0)), n = (u32)luaToBit(numArg(1)) & 31u;
    u64 r = valNum((double)(i32)(n ? (v << n) | (v >> (32 - n)) : v));
    setRet(r);
    return r;
  }
  case CF_BIT_ROR: {
    u32 v = (u32)luaToBit(numArg(0)), n = (u32)luaToBit(numArg(1)) & 31u;
    u64 r = valNum((double)(i32)(n ? (v >> n) | (v << (32 - n)) : v));
    setRet(r);
    return r;
  }
  }
  setRet(TAG_NIL);
  return TAG_NIL;
}

// ── Lexer ───────────────────────────────────────────────────────────────────
enum TokKind : u8 {
  TK_EOF,
  TK_NUM,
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
  TK_PLUS = '+',
  TK_MINUS = '-',
  TK_STAR = '*',
  TK_SLASH = '/',
  TK_MOD = '%',
  TK_POW = '^',
  TK_HASH = '#',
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
  std::string text;

  Lexer(const char* s, size_t n) : src(s), len(n) {
    // Skip shebang line
    if (len >= 2 && src[0] == '#' && src[1] == '!')
      while (pos < len && src[pos] != '\n')
        pos++;
    next();
  }
  static bool isId0(char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_'; }
  static bool isDig(char c) { return c >= '0' && c <= '9'; }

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
      char* end = nullptr;
      if (c == '0' && pos + 1 < len && (src[pos + 1] == 'x' || src[pos + 1] == 'X')) {
        unsigned long long u = std::strtoull(src + pos, &end, 16);
        num = (double)u;
      } else {
        num = std::strtod(src + pos, &end);
      }
      pos = (size_t)(end - src);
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
          else if (e == '\n') {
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
      TokKind two = (c == '=' && n == '=') ? TK_EQ : (c == '~' && n == '=') ? TK_NE
                                                 : (c == '<' && n == '=')   ? TK_LE
                                                 : (c == '>' && n == '=')   ? TK_GE
                                                 : (c == '.' && n == '.')   ? TK_CONCAT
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

  struct UvRef {
    LuaProto* proto;
    u32 uvIdx;
  };
  struct Local {
    std::string name;
    u32 reg, scope;
    bool captured = false, mutated = false;
    std::vector<UvRef> uvRefs;
  };
  struct LoopInfo {
    u32 scope;
    std::vector<u32> breaks;
  };
  struct FnCtx {
    LuaProto* fn = nullptr;
    FnCtx* parent = nullptr;
    std::vector<Local> locals;
    std::vector<std::string> upvalNames;
    std::vector<std::vector<UvRef>> upvalChildRefs;
    std::vector<LoopInfo> loops;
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

  Parser(VM& v, const char* s, size_t n) : vm(v), lex(s, n) {}
  void fail(const std::string& msg) {
    if (ok) {
      ok = false;
      error = "line " + std::to_string(lex.line) + ": " + msg;
    }
  }
  bool accept(TokKind k) {
    if (lex.tok != k)
      return false;
    lex.next();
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
  u32 addCallIC(u16 nwant, bool multArg = false) {
    u32 id = (u32)cur->fn->callICs.size();
    CallIC ic;
    ic.nwant = nwant;
    ic.hasMultArg = multArg;
    cur->fn->callICs.push_back(ic);
    return id;
  }
  u32 emit(u8 op, u32 a, u32 b = 0, i32 c = 0) {
    u32 pc = (u32)cur->fn->code.size();
    cur->fn->code.push_back(BC{op, (u8)a, (u16)b, c});
    return pc;
  }
  void patchJmp(u32 pc, u32 tgt) { cur->fn->code[pc].c = (i32)tgt - (i32)(pc + 1); }
  void patchBreaks(u32 endPc) {
    for (u32 b : cur->loops.back().breaks)
      patchJmp(b, endPc);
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
      ctx->upvalChildRefs.push_back({});
      ctx->parent->upvalChildRefs[(size_t)puv].push_back({ctx->fn, uv});
      return (i32)uv;
    }
    return -1;
  }
  u32 addLocal(const std::string& name) {
    u32 r = allocReg();
    cur->locals.push_back(Local{name, r, cur->scope, false, false, {}});
    return r;
  }
  void closeScopeUpvals(u32 minScope) {
    u32 minReg = ~0u;
    for (int i = (int)cur->locals.size() - 1; i >= 0 && cur->locals[(size_t)i].scope >= minScope; i--)
      if (cur->locals[(size_t)i].captured && cur->locals[(size_t)i].reg < minReg)
        minReg = cur->locals[(size_t)i].reg;
    if (minReg != ~0u)
      emit(OP_CLOSE, minReg);
  }
  void popScope() {
    closeScopeUpvals(cur->scope);
    while (!cur->locals.empty() && cur->locals.back().scope == cur->scope)
      cur->locals.pop_back();
    cur->scope--;
    cur->freeReg = cur->locals.empty() ? 0 : cur->locals.back().reg + 1;
  }
  void patchMultWant(const ExprRes& er, u16 nwant) {
    if (!er.isMult)
      return;
    BC& bc = cur->fn->code[er.multPc];
    if (bc.op == OP_CALL)
      cur->fn->callICs[(size_t)bc.c].nwant = nwant;
    else if (bc.op == OP_VARARG)
      bc.b = nwant;
  }
  u32 exprTo(u32 dst) {
    ExprRes er = parseExprEx();
    if (er.reg != dst)
      emit(OP_MOVE, dst, er.reg);
    return dst;
  }

  LuaProto* parseFuncBody(const std::string& name, bool isMethod) {
    LuaProto* fn = vm.makeProto(name);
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
        lex.next();
      } while (accept(TK_COMMA));
    expect(TK_RPAREN, "')'");
    parseBlock();
    expect(TK_END, "'end'");
    closeScopeUpvals(0);
    emit(OP_RET, 0, 0);
    // Finalize elemICs slot array sized to code size? No, indexed dynamically; keep clean.
    cur = ctx.parent;
    return fn;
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
            pureSmallArr = false;
            patchMultWant(er, MULTRET);
            emit(OP_SETLIST, t, (u32)arrIdx, 0);  // 0 = MULTRET starting at arrIdx
            cur->freeReg = saved;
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
      expect(TK_RPAREN, "')'");
    } else if (lex.tok == TK_STR) {
      u32 ar = allocReg();
      emit(OP_LOADK, ar, addConst(valStr(vm.makeStr(lex.text))));
      lex.next();
      nargs++;
    } else if (lex.tok == TK_LBRACE) {
      u32 ar = allocReg(), saved = cur->freeReg;
      u32 tr = parseTableCtor();
      if (tr != ar)
        emit(OP_MOVE, ar, tr);
      cur->freeReg = saved;
      nargs++;
    } else {
      fail("expected function arguments");
    }
    u32 ic = addCallIC(1, multArg);
    u32 pc = emit(OP_CALL, base, nargs, (i32)ic);
    cur->freeReg = base + 1;
    return {base, true, pc};
  }

  ExprRes parsePostfix(LVal* outLv, bool* isCall) {
    if (isCall)
      *isCall = false;
    // Direct math.* intrinsic recognition when math is global (not shadowed)
    if (!outLv && lex.tok == TK_IDENT && lex.text == "math" && findLocalIdx(cur, "math") < 0 && resolveUpval(cur, "math") < 0) {
      Lexer snap = lex;
      lex.next();
      if (accept(TK_DOT) && lex.tok == TK_IDENT) {
        std::string m = lex.text;
        lex.next();
        int iid = m == "sqrt" ? IN_SQRT : m == "abs" ? IN_ABS
                                      : m == "floor" ? IN_FLOOR
                                      : m == "min"   ? IN_MIN
                                      : m == "max"   ? IN_MAX
                                                     : -1;
        if (iid >= 0 && accept(TK_LPAREN)) {
          u32 want = (iid == IN_MIN || iid == IN_MAX) ? 2 : 1, base = cur->freeReg, n = 0;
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
    if (lex.tok == TK_NUM) {
      res.reg = allocReg();
      emit(OP_LOADK, res.reg, addConst(valNum(lex.num)));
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
      ExprRes inner = parseExprEx();
      expect(TK_RPAREN, "')'");
      // Parentheses adjust multi-return to 1 value!
      res = {inner.reg, false, 0};
    } else if (lex.tok == TK_IDENT) {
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
      } else {
        u32 gid = vm.internGlobal(name);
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

    while (ok && (lex.tok == TK_DOT || lex.tok == TK_LBRACK || lex.tok == TK_COLON || isCallStart())) {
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
    if (k == TK_CONCAT)
      return 4;
    if (k == TK_PLUS || k == TK_MINUS)
      return 5;
    if (k == TK_STAR || k == TK_SLASH || k == TK_MOD)
      return 6;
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
      lex.next();
      if (op == TK_AND || op == TK_OR) {
        u32 res = allocReg();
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
      if (op == TK_GT)
        emit(OP_LT, dst, rhs.reg, (i32)lhs.reg);
      else if (op == TK_GE)
        emit(OP_LE, dst, rhs.reg, (i32)lhs.reg);
      else {
        u8 b = op == TK_PLUS ? OP_ADD : op == TK_MINUS ? OP_SUB
                                    : op == TK_STAR    ? OP_MUL
                                    : op == TK_SLASH   ? OP_DIV
                                    : op == TK_MOD     ? OP_MOD
                                    : op == TK_CONCAT  ? OP_CONCAT
                                    : op == TK_EQ      ? OP_EQ
                                    : op == TK_NE      ? OP_NE
                                    : op == TK_LT      ? OP_LT
                                                       : OP_LE;
        emit(b, dst, lhs.reg, (i32)rhs.reg);
      }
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
      // Pop locals without emitting a second OP_CLOSE
      while (!cur->locals.empty() && cur->locals.back().scope == cur->scope)
        cur->locals.pop_back();
      cur->scope--;
      cur->freeReg = cur->locals.empty() ? 0 : cur->locals.back().reg + 1;
      patchBreaks((u32)cur->fn->code.size());
      return;
    }
    if (accept(TK_FOR)) {
      cur->fn->hasLoops = true;
      if (lex.tok != TK_IDENT) {
        fail("expected loop var");
        return;
      }
      std::string firstVar = lex.text;
      lex.next();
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
        cur->locals.push_back({firstVar, base, cur->scope, false, true, {}});
        cur->locals.push_back({"(l)", rLim, cur->scope, false, false, {}});
        cur->locals.push_back({"(s)", rStep, cur->scope, false, false, {}});
        u32 prep = emit(OP_FORPREP, base, 0, 0), body = (u32)cur->fn->code.size();
        cur->loops.push_back({cur->scope, {}});
        parseBlock();
        expect(TK_END, "'end'");
        closeScopeUpvals(cur->scope);
        patchJmp(emit(OP_FORLOOP, base, 0, 0), body);
        u32 endPc = (u32)cur->fn->code.size();
        patchJmp(prep, endPc);
        patchBreaks(endPc);
        while (!cur->locals.empty() && cur->locals.back().scope == cur->scope)
          cur->locals.pop_back();
        cur->scope--;
        cur->freeReg = cur->locals.empty() ? 0 : cur->locals.back().reg + 1;
      } else {
        // Generic for: `for v1, v2, ... in explist do ... end`
        std::vector<std::string> vars = {firstVar};
        while (accept(TK_COMMA)) {
          if (lex.tok != TK_IDENT) {
            fail("expected loop var");
            return;
          }
          vars.push_back(lex.text);
          lex.next();
        }
        expect(TK_IN, "'in'");
        cur->scope++;
        u32 base = allocRegs(3);  // f, s, var
        parseExplistTo(base, 3);
        expect(TK_DO, "'do'");
        cur->locals.push_back({"(f)", base, cur->scope, false, false, {}});
        cur->locals.push_back({"(s)", base + 1, cur->scope, false, false, {}});
        cur->locals.push_back({"(v)", base + 2, cur->scope, false, true, {}});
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
        while (!cur->locals.empty() && cur->locals.back().scope == cur->scope)
          cur->locals.pop_back();
        cur->scope--;
        cur->freeReg = cur->locals.empty() ? 0 : cur->locals.back().reg + 1;
      }
      return;
    }
    if (accept(TK_BREAK)) {
      if (cur->loops.empty()) {
        fail("'break' outside loop");
        return;
      }
      closeScopeUpvals(cur->loops.back().scope);
      cur->loops.back().breaks.push_back(emit(OP_JMP, 0, 0, 0));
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
        closeScopeUpvals(0);
        if (isMult)
          emit(OP_RET, base, MULTRET, (i32)cnt);
        else
          emit(OP_RET, base, cnt);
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
          markLocalMutated(cur, li);
          emit(OP_MOVE, cur->locals[(size_t)li].reg, fr);
        } else if (i32 uv = resolveUpval(cur, rootName); uv >= 0) {
          markUpvalMutated(cur, (u32)uv);
          emit(OP_SETUPVAL, fr, (u32)uv);
        } else {
          emit(OP_SETGLOBAL, fr, vm.internGlobal(rootName));
        }
      } else {
        u32 tr = allocReg();
        if (i32 li = findLocalIdx(cur, rootName); li >= 0)
          emit(OP_MOVE, tr, cur->locals[(size_t)li].reg);
        else if (i32 uv = resolveUpval(cur, rootName); uv >= 0)
          emit(OP_GETUPVAL, tr, (u32)uv);
        else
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
      std::vector<std::string> names;
      do {
        if (lex.tok != TK_IDENT) {
          fail("expected local name");
          return;
        }
        names.push_back(lex.text);
        lex.next();
      } while (accept(TK_COMMA));
      u32 dstBase = baseFree;
      if (accept(TK_ASSIGN))
        parseExplistTo(dstBase, (u32)names.size());
      else
        for (size_t i = 0; i < names.size(); i++)
          emit(OP_LOADK, dstBase + (u32)i, addConst(TAG_NIL));
      cur->freeReg = dstBase;
      for (const std::string& nm : names)
        addLocal(nm);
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
    u32 rhsBase = cur->freeReg;
    parseExplistTo(rhsBase, (u32)lvs.size());
    for (int i = (int)lvs.size() - 1; i >= 0; i--) {
      u32 vr = rhsBase + (u32)i;
      const LVal& lv = lvs[(size_t)i];
      if (lv.kind == LVal::REG) {
        if (lv.localIdx >= 0)
          markLocalMutated(cur, lv.localIdx);
        if (lv.reg != vr)
          emit(OP_MOVE, lv.reg, vr);
      } else if (lv.kind == LVal::UPVAL) {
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
    }
  }

  void parseBlock() {
    while (ok && lex.tok != TK_EOF && lex.tok != TK_END && lex.tok != TK_ELSE && lex.tok != TK_ELSEIF && lex.tok != TK_UNTIL)
      parseStmt();
  }

  LuaProto* compileChunk(const std::string& name) {
    LuaProto* fn = vm.makeProto(name);
    fn->isVararg = true;
    FnCtx ctx;
    ctx.fn = fn;
    cur = &ctx;
    parseBlock();
    if (lex.tok != TK_EOF)
      fail("unexpected trailing token");
    closeScopeUpvals(0);
    emit(OP_RET, 0, 0);
    cur = nullptr;
    return ok ? fn : nullptr;
  }
};

// ── Bytecode Interpreter ────────────────────────────────────────────────────
u64 VM::execInterp(LuaClosure* cl, const u64* args, u64 nargs) {
  LuaProto* fn = cl->proto;
  size_t base = vtop;
  u32 need = fn->nregs + 2;
  if (base + need > vstack.size())
    vstack.resize(std::max(vstack.size() * 2, base + need + 256), TAG_NIL);
  u64* R = vstack.data() + base;
  vtop = base + fn->nregs;
  for (u32 i = 0; i < fn->nregs; i++)
    R[i] = TAG_NIL;
  for (u32 i = 0; i < fn->nparams && i < nargs; i++)
    R[i] = args[i];
  const u64* varargPtr = (nargs > fn->nparams) ? (args + fn->nparams) : nullptr;
  u64 nvarargs = (nargs > fn->nparams) ? (nargs - fn->nparams) : 0;

  // Ensure elemICs is sized to bytecode length on first run
  if (fn->elemICs.size() < fn->code.size())
    fn->elemICs.resize(fn->code.size());

  const BC* code = fn->code.data();
  const u64* K = fn->consts.data();
  auto finish = [&](u64 rv) -> u64 {
    closeUpvals(vstack.data() + base);
    vtop = base;
    return rv;
  };

  for (size_t pc = 0, n = fn->code.size(); pc < n;) {
    const BC& bc = code[pc++];
    R = vstack.data() + base;  // reload in case nested calls grew vstack
    switch (bc.op) {
    case OP_LOADK: R[bc.a] = K[bc.b]; break;
    case OP_MOVE: R[bc.a] = R[bc.b]; break;
    case OP_GETGLOBAL: R[bc.a] = globalVals[bc.b]; break;
    case OP_SETGLOBAL: globalVals[bc.b] = R[bc.a]; break;
    case OP_GETUPVAL: R[bc.a] = *cl->upvals[bc.b]->loc; break;
    case OP_SETUPVAL: *cl->upvals[bc.b]->loc = R[bc.a]; break;
    case OP_CLOSE: closeUpvals(R + bc.a); break;
    case OP_CLOSURE: {
      LuaProto* sub = fn->subProtos[bc.b];
      LuaClosure* nc = makeClosure(sub);
      for (size_t i = 0; i < sub->upvalDescs.size(); i++) {
        const UpvalDesc& d = sub->upvalDescs[i];
        nc->upvals[i] = d.inStack ? findOrAddOpenUpval(R + d.idx) : cl->upvals[d.idx];
      }
      R[bc.a] = valClosure(nc);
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
      R[bc.a] = getTable(R[bc.b], R[(u32)bc.c], &fn->elemICs[pc - 1]);
      break;
    case OP_SETTABLE:
      setTable(R[bc.a], R[bc.b], R[(u32)bc.c], &fn->elemICs[pc - 1]);
      break;
    case OP_GETI:
      R[bc.a] = getTable(R[bc.b], valNum((double)bc.c), &fn->elemICs[pc - 1]);
      break;
    case OP_SETI:
      setTable(R[bc.a], valNum((double)bc.b), R[(u32)bc.c], &fn->elemICs[pc - 1]);
      break;
    case OP_GETFIELD:
      R[bc.a] = getField(R[bc.b], &fn->propICs[(size_t)bc.c]);
      break;
    case OP_SETFIELD:
      setField(R[bc.a], &fn->propICs[bc.b], R[(u32)bc.c]);
      break;
    case OP_SELF: {
      u64 obj = R[bc.b];
      R[bc.a + 1] = obj;
      R[bc.a] = getField(obj, &fn->propICs[(size_t)bc.c]);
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
    case OP_LEN: R[bc.a] = doLen(R[bc.b]); break;
    case OP_ADD:
    case OP_SUB:
    case OP_MUL:
    case OP_DIV:
    case OP_MOD:
    case OP_POW: {
      u64 x = R[bc.b], y = R[(u32)bc.c];
      if (isNum(x) && isNum(y)) {
        double a = asNum(x), b = asNum(y);
        R[bc.a] = valNum(bc.op == OP_ADD ? a + b : bc.op == OP_SUB ? a - b
                                               : bc.op == OP_MUL   ? a * b
                                               : bc.op == OP_DIV   ? a / b
                                               : bc.op == OP_MOD   ? luaMod(a, b)
                                                                   : std::pow(a, b));
      } else
        R[bc.a] = doArith(bc.op, x, y);
      break;
    }
    case OP_CONCAT: R[bc.a] = doConcat(R[bc.b], R[(u32)bc.c]); break;
    case OP_NEG:
      R[bc.a] = isNum(R[bc.b]) ? valNum(-asNum(R[bc.b])) : doNeg(R[bc.b]);
      break;
    case OP_NOT: R[bc.a] = valBool(!isTruthy(R[bc.b])); break;
    case OP_EQ: R[bc.a] = valBool(doEq(R[bc.b], R[(u32)bc.c])); break;
    case OP_NE: R[bc.a] = valBool(!doEq(R[bc.b], R[(u32)bc.c])); break;
    case OP_LT: R[bc.a] = valBool(doLt(R[bc.b], R[(u32)bc.c])); break;
    case OP_LE: R[bc.a] = valBool(doLe(R[bc.b], R[(u32)bc.c])); break;
    case OP_JMP: pc = (size_t)((ptrdiff_t)pc + bc.c); break;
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
      if (st > 0 ? i <= lim : i >= lim)
        pc = (size_t)((ptrdiff_t)pc + bc.c);
      break;
    }
    case OP_TFORLOOP: {
      u64 args2[2] = {R[bc.a + 1], R[bc.a + 2]};
      u64 first = call(R[bc.a], args2, 2, bc.b);
      R = vstack.data() + base;
      if (!isNil(first)) {
        R[bc.a + 2] = first;
        R[bc.a + 3] = first;
        for (u16 k = 1; k < bc.b; k++)
          R[bc.a + 3 + k] = k < nret ? retBuf[k] : TAG_NIL;
        pc = (size_t)((ptrdiff_t)pc + bc.c);
      }
      break;
    }
    case OP_CALL: {
      CallIC& ic = fn->callICs[(size_t)bc.c];
      u64 callee = R[bc.a];
      recordCallIC(&ic, callee);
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
      u64 first = call(callee, argPtr, totalArgs, ic.nwant);
      R = vstack.data() + base;
      if (ic.nwant == 1) {
        R[bc.a] = first;
      } else if (ic.nwant > 1 && ic.nwant != MULTRET) {
        R[bc.a] = nret > 0 ? first : TAG_NIL;
        for (u16 k = 1; k < ic.nwant; k++)
          R[bc.a + k] = k < nret ? retBuf[k] : TAG_NIL;
      }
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
      double x = 0, y = 0;
      if (!toNumberVal(R[bc.b], x) || ((bc.c == IN_MIN || bc.c == IN_MAX) && !toNumberVal(R[bc.b + 1], y)))
        raiseError("bad argument to math intrinsic");
      double r = bc.c == IN_SQRT ? std::sqrt(x) : bc.c == IN_ABS ? std::fabs(x)
                                              : bc.c == IN_FLOOR ? std::floor(x)
                                              : bc.c == IN_MIN   ? (x < y ? x : y)
                                                                 : (x > y ? x : y);
      R[bc.a] = valNum(r);
      break;
    }
    case OP_RET: {
      if (bc.b == 0) {
        nret = 0;
        return finish(TAG_NIL);
      }
      if (bc.b == 1) {
        u64 r = R[bc.a];
        setRet(r);
        return finish(r);
      }
      if (bc.b == MULTRET) {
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
        return finish(total ? retBuf[0] : TAG_NIL);
      }
      ensureRet(bc.b);
      for (u16 k = 0; k < bc.b; k++)
        retBuf[k] = R[bc.a + k];
      nret = bc.b;
      return finish(retBuf[0]);
    }
    }
  }
  nret = 0;
  return finish(TAG_NIL);
}

u64 VM::call(u64 callee, u64* args, u64 nargs, u16 nwant) {
  (void)nwant;
  if (isCFunc(callee))
    return callCFunc(asCFunc(callee), args, nargs);
  if (isTbl(callee)) {
    u64 mm = getMetaEvent(callee, sCall);
    if (mm == TAG_NIL)
      raiseError("attempt to call a table value");
    std::vector<u64> ca(nargs + 1);
    ca[0] = callee;
    for (u64 i = 0; i < nargs; i++)
      ca[i + 1] = args[i];
    return call(mm, ca.data(), ca.size(), nwant);
  }
  if (!isFunc(callee))
    raiseError("attempt to call a non-function value");
  LuaClosure* cl = asClosure(callee);
  LuaProto* fn = cl->proto;
  fn->callCount++;
  if (!interpOnly && target && !fn->jitEntry && !fn->jitTried && !fn->capturesOwnLocals) {
    // Smart tier-up:
    // - Loop functions without GETFIELD/SETFIELD (fannkuch, mandelbrot, nsieve, spectralnorm) JIT on call #1!
    // - Functions with GETFIELD/SETFIELD or calls warm up ICs on call #1, JIT on call #2!
    // - Top-level chunk (`<chunk>` / script) stays interpreted (runs once).
    bool isTopChunk = (fn->name == "<chunk>" || (!fn->name.empty() && fn->name[0] == '@'));
    if (!isTopChunk) {
      bool ready = forceJit || (fn->hasLoops && !fn->hasFieldOpsInLoop) ||
                   (fn->hasLoops && fn->callCount >= jitThreshold) || fn->callCount >= 2500;
      if (ready)
        jitCompile(fn);
    }
  }
  if (!interpOnly && fn->jitEntry) {
    u64 rv = fn->jitEntry(this, cl, args, nargs);
    if (nret == 1)
      retBuf[0] = rv;
    return rv;
  }
  return execInterp(cl, args, nargs);
}

// ── Host Callbacks for JIT Code ─────────────────────────────────────────────
static u64* hostEnsureBoxLen(VM* vm, u64 tv, i64 sI, i64 lI) {
  if (!isTbl(tv) || sI < 1 || lI < sI)
    return nullptr;
  LuaTable* t = asTbl(tv);
  if ((t->flags & (TF_HAS_META | TF_NUM_MODE | TF_PROTO)) || t->extra)
    return nullptr;
  if (lI > t->boxLen) {
    vm->tblGrowBox(t, lI);
    for (i64 i = t->boxLen; i < lI; i++)
      t->boxArr[i] = TAG_NIL;
    t->boxLen = lI;
  }
  return t->boxArr;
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

static double hostGetTblNum(VM* vm, u64 t, double k) {
  u64 v = vm->getTable(t, valNum(k));
  double d = 0.0;
  return vm->toNumberVal(v, d) ? d : 0.0;
}
static void hostSetTblNum(VM* vm, u64 t, double k, double v) { vm->setTable(t, valNum(k), valNum(v)); }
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
  GcFrame gf{vm->gcTop, src, n};
  vm->gcTop = &gf;
  LuaTable* t = vm->makeTable();
  vm->gcTop = gf.prev;
  for (u64 k = 0; k < n; k++)
    vm->rawSet(t, valNum((double)(k + 1)), src[k]);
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
  for (size_t i = 0; i < sub->upvalDescs.size(); i++) {
    const UpvalDesc& d = sub->upvalDescs[i];
    nc->upvals[i] = parent->upvals[d.idx];
  }
  return valClosure(nc);
}
static u64 hostArith(VM* vm, u64 op, u64 a, u64 b) { return vm->doArith((u8)op, a, b); }
static u64 hostNeg(VM* vm, u64 a) { return vm->doNeg(a); }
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
  double x = 0, y = 0;
  if (!vm->toNumberVal(a, x) || ((id == IN_MIN || id == IN_MAX) && !vm->toNumberVal(b, y)))
    vm->raiseError("bad argument to math intrinsic");
  return valNum(id == IN_SQRT ? std::sqrt(x) : id == IN_ABS ? std::fabs(x)
                                           : id == IN_FLOOR ? std::floor(x)
                                           : id == IN_MIN   ? (x < y ? x : y)
                                                            : (x > y ? x : y));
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
struct IRBuilder {
  IRFunc* f;
  static const Loc L;
  Inst* arg(Block* b, u32 i, u8 ty) {
    Inst* a = f->emitEnd(b, Op::Arg, ty);
    a->imm = i;
    return a;
  }
  Inst* cW(Block* b, i64 v) { return f->emitConstEnd(b, v, IT_W); }
  Inst* cF(Block* b, double d) {
    i64 u = 0;
    std::memcpy(&u, &d, 8);
    return f->emitConstEnd(b, u, IT_F64);
  }
  Inst* slot(Block* b, u32 bytes = 8) {
    u32 idx = f->slots.n;
    f->slots.push(Slot{bytes, 8});
    Inst* s = f->emitEnd(b, Op::Slot, IT_W);
    s->imm = idx;
    return s;
  }
  Inst* ld(Block* b, Inst* p, u8 ty, u8 tc, u8 sz = 8) {
    Inst* i = f->emitEnd(b, Op::Load, ty, L, p);
    i->size = sz;
    i->tc = tc;
    return i;
  }
  void st(Block* b, Inst* p, Inst* v, u8 tc, u8 sz = 8) {
    Inst* i = f->emitEnd(b, Op::Store, IT_VOID, L, p, v);
    i->size = sz;
    i->tc = tc;
  }
  Inst* call(Block* b, u32 idx, u8 ret, std::initializer_list<Inst*> args) {
    Inst* c = f->emitEnd(b, Op::Call, ret);
    c->imm = idx;
    for (Inst* a : args)
      addArg(c, a);
    return c;
  }
  Inst* forCond(Block* b, Inst* iv, Inst* lim, Inst* step) {
    Inst* pos = f->emitEnd(b, Op::FLt, IT_W, L, cF(b, 0.0), step);
    Inst* le = f->emitEnd(b, Op::FLe, IT_W, L, iv, lim);
    Inst* ge = f->emitEnd(b, Op::FLe, IT_W, L, lim, iv);
    return f->emitEnd(b, Op::Select, IT_W, L, pos, le, ge);
  }
};
const Loc IRBuilder::L = IRFunc::zeroLoc;

static IRFunc* addIRFunc(IRModule& M, const std::string& name, u8 ret, std::initializer_list<u8> params, bool exp) {
  IRFunc* f = M.A.make<IRFunc>();
  f->name = strtab.intern(name.c_str());
  f->index = M.funcs.n;
  f->retTy = ret;
  f->retVal = ret != IT_VOID;
  f->exported = exp;
  for (u8 t : params)
    f->paramTy.push(t);
  f->nparams = f->paramTy.n;
  M.funcs.push(f);
  return f;
}

struct HostDecls {
  u32 pow, getTblNum, setTblNum, getTblVal, setTblVal, getFieldNum, setFieldNum, lenNum, callNum0, callNum, ensureBoxLen;
  u32 callInterp, newTbl, newArr1, newArr3, newArrN, getTbl, setTbl, getField, setField, setList;
  u32 len, concat, call, callMult, copyRets, storeRets, storeRetsMult, vararg, tforLoop, closure;
  u32 arith, neg, cmp, intrin, forPrepCheck;
};

static HostDecls declareHosts(IRModule& M, Vec<JitSym>& syms) {
  auto reg = [&](const char* n, void* p, u8 r, std::initializer_list<u8> ps) {
    syms.push(JitSym{n, p});
    return addIRFunc(M, n, r, ps, false)->index;
  };
  syms.push(JitSym{"__rv_floor", (void*)&hostFloor});
  return {
      reg("lua_pow", (void*)&hostPow, IT_F64, {IT_F64, IT_F64}),
      reg("lua_gettable_num", (void*)&hostGetTblNum, IT_F64, {IT_W, IT_W, IT_F64}),
      reg("lua_settable_num", (void*)&hostSetTblNum, IT_VOID, {IT_W, IT_W, IT_F64, IT_F64}),
      reg("lua_gettable_val", (void*)&hostGetTblVal, IT_W, {IT_W, IT_W, IT_F64}),
      reg("lua_settable_val", (void*)&hostSetTblVal, IT_VOID, {IT_W, IT_W, IT_F64, IT_W}),
      reg("lua_getfield_num", (void*)&hostGetFieldNum, IT_F64, {IT_W, IT_W, IT_W}),
      reg("lua_setfield_num", (void*)&hostSetFieldNum, IT_VOID, {IT_W, IT_W, IT_W, IT_F64}),
      reg("lua_len_num", (void*)&hostLenNum, IT_F64, {IT_W, IT_W}),
      reg("lua_call_num0", (void*)&hostCallNum0, IT_F64, {IT_W, IT_W}),
      reg("lua_call_num", (void*)&hostCallNum, IT_F64, {IT_W, IT_W, IT_W, IT_W, IT_W}),
      reg("lua_ensure_boxlen", (void*)&hostEnsureBoxLen, IT_W, {IT_W, IT_W, IT_W, IT_W}),
      reg("lua_call_interp", (void*)&hostCallInterp, IT_W, {IT_W, IT_W, IT_W, IT_W}),
      reg("lua_newtable", (void*)&hostNewTbl, IT_W, {IT_W}),
      reg("lua_newarr1", (void*)&hostNewArr1, IT_W, {IT_W, IT_W}),
      reg("lua_newarr3", (void*)&hostNewArr3, IT_W, {IT_W, IT_W, IT_W, IT_W}),
      reg("lua_newarrn", (void*)&hostNewArrN, IT_W, {IT_W, IT_W, IT_W}),
      reg("lua_gettable", (void*)&hostGetTbl, IT_W, {IT_W, IT_W, IT_W, IT_W}),
      reg("lua_settable", (void*)&hostSetTbl, IT_VOID, {IT_W, IT_W, IT_W, IT_W, IT_W}),
      reg("lua_getfield", (void*)&hostGetField, IT_W, {IT_W, IT_W, IT_W}),
      reg("lua_setfield", (void*)&hostSetField, IT_VOID, {IT_W, IT_W, IT_W, IT_W}),
      reg("lua_setlist", (void*)&hostSetList, IT_VOID, {IT_W, IT_W, IT_W}),
      reg("lua_len", (void*)&hostLen, IT_W, {IT_W, IT_W}),
      reg("lua_concat", (void*)&hostConcat, IT_W, {IT_W, IT_W, IT_W}),
      reg("lua_call", (void*)&hostCall, IT_W, {IT_W, IT_W, IT_W, IT_W, IT_W}),
      reg("lua_call_mult", (void*)&hostCallMult, IT_W, {IT_W, IT_W, IT_W, IT_W, IT_W}),
      reg("lua_copy_rets", (void*)&hostCopyRets, IT_VOID, {IT_W, IT_W, IT_W}),
      reg("lua_store_rets", (void*)&hostStoreRets, IT_VOID, {IT_W, IT_W, IT_W}),
      reg("lua_store_rets_mult", (void*)&hostStoreRetsMult, IT_W, {IT_W, IT_W, IT_W}),
      reg("lua_vararg", (void*)&hostVararg, IT_VOID, {IT_W, IT_W, IT_W, IT_W, IT_W, IT_W}),
      reg("lua_tforloop", (void*)&hostTForLoop, IT_W, {IT_W, IT_W, IT_W}),
      reg("lua_closure", (void*)&hostClosure, IT_W, {IT_W, IT_W, IT_W}),
      reg("lua_arith", (void*)&hostArith, IT_W, {IT_W, IT_W, IT_W, IT_W}),
      reg("lua_neg", (void*)&hostNeg, IT_W, {IT_W, IT_W}),
      reg("lua_cmp", (void*)&hostCmp, IT_W, {IT_W, IT_W, IT_W, IT_W}),
      reg("lua_intrin", (void*)&hostIntrin, IT_W, {IT_W, IT_W, IT_W, IT_W}),
      reg("lua_forprep_check", (void*)&hostForPrepCheck, IT_VOID, {IT_W, IT_W}),
  };
}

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
    } else if (bc.op == OP_RET && pc + 1 < code.size())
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
  return id == CF_MATH_SQRT ? IN_SQRT : id == CF_MATH_ABS ? IN_ABS
                                    : id == CF_MATH_FLOOR ? IN_FLOOR
                                    : id == CF_MATH_MIN   ? IN_MIN
                                    : id == CF_MATH_MAX   ? IN_MAX
                                                          : -1;
}

// ── Unboxed Numeric Analyzer & Emitter ──────────────────────────────────────
enum RegKind : u8 { RK_UNDEF = 0,
                    RK_NUM = 1,
                    RK_TBL = 2,
                    RK_BOOL = 3,
                    RK_FN = 4,
                    RK_ANY = 5 };
struct NumCallSite {
  u32 pc;
  LuaClosure* calleeCl = nullptr;  // non-null for known numeric Lua call
  int intrinId = -1;               // >=0 for math intrinsic call
  bool anyCall = false;            // true for general boxed call (e.g. make_rng, rand, print, string.format)
  u8 retKind = RK_NUM;             // RK_UNDEF (discard), RK_NUM, or RK_ANY
  std::vector<u8> argKinds;
};
struct NumInfo {
  std::vector<u8> paramKind, usedMask, reached, moveKind, getTblKind, setTblKind, getFieldKind;
  std::vector<std::pair<u32, u64>> gGuards;
  std::vector<LuaClosure*> callees;
  bool retIsVoid = false, hasMultiRet = false, needsSingleCl = false, isPureLeaf = true, hasAnyCall = false;
  u32 maxRetRegs = 1, maxAnyArgs = 1;
};

static bool analyzeNumeric(VM& vm, LuaProto* fn, LuaClosure* cl,
                           std::unordered_map<LuaProto*, NumInfo>& allInfo,
                           std::unordered_map<LuaProto*, std::vector<NumCallSite>>& allCalls) {
  if (fn->isVararg || fn->capturesOwnLocals || fn->code.empty() || vm.anyArithMeta)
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

  // Detect table params and pure-leaf property
  std::vector<u8> usedAsTbl(n, 0);
  for (size_t pc = 0; pc < nc; pc++) {
    const BC& bc = fn->code[pc];
    if (bc.op == OP_GETTABLE || bc.op == OP_GETI || bc.op == OP_LEN)
      usedAsTbl[bc.b] = 1;
    else if (bc.op == OP_GETFIELD && bc.b < fn->nparams)
      usedAsTbl[bc.b] = 1;
    else if (bc.op == OP_SETTABLE || bc.op == OP_SETI || bc.op == OP_SETFIELD)
      usedAsTbl[bc.a] = 1;
    if (bc.op == OP_SETTABLE || bc.op == OP_SETI || bc.op == OP_SETFIELD || bc.op == OP_SETGLOBAL ||
        bc.op == OP_SETUPVAL || bc.op == OP_NEWTABLE || bc.op == OP_NEWARR || bc.op == OP_CALL)
      info.isPureLeaf = false;
  }
  for (u32 p = 0; p < fn->nparams; p++)
    if (usedAsTbl[p])
      info.paramKind[p] = RK_TBL;

  // Helper: scan ahead to infer how register `reg` written at `pc` is used
  auto inferDstKind = [&](size_t pc, u32 reg, u8 defKind) -> u8 {
    for (size_t j = pc + 1; j < nc; j++) {
      const BC& nb = fn->code[j];
      if ((nb.op == OP_GETTABLE || nb.op == OP_GETI || nb.op == OP_LEN) && nb.b == reg)
        return RK_TBL;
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
      if (nb.op == OP_MOVE && nb.b == reg) {
        reg = nb.a;
        continue;
      }
      if ((nb.op >= OP_ADD && nb.op <= OP_LE) && (nb.b == reg || (u32)nb.c == reg))
        return RK_NUM;
      if (nb.op == OP_NEG && nb.b == reg)
        return RK_NUM;
      if (nb.op == OP_SETTABLE && ((u32)nb.c == reg || nb.b == reg))
        return RK_NUM;
      if (nb.op == OP_SETI && (u32)nb.c == reg)
        return RK_NUM;
      if (nb.op == OP_RET && nb.b >= 1 && nb.b != MULTRET && reg >= nb.a && reg < nb.a + nb.b)
        return RK_NUM;
      if (nb.op == OP_LOADK || nb.op == OP_MOVE || nb.op == OP_GETTABLE || nb.op == OP_GETI ||
          nb.op == OP_GETFIELD || (nb.op >= OP_ADD && nb.op <= OP_LE)) {
        if (nb.a == reg)
          break;
      }
    }
    return defKind;
  };

  for (size_t pc = 0; pc < nc; pc++) {
    const BC& bc = fn->code[pc];
    if (bc.op == OP_GETTABLE || bc.op == OP_GETI) {
      u8 vk = (pc < fn->elemICs.size()) ? fn->elemICs[pc].valKind : 0;
      if (vk == 2)
        info.getTblKind[pc] = RK_TBL;
      else if (vk == 3)
        info.getTblKind[pc] = RK_BOOL;
      else if (vk == 1)
        info.getTblKind[pc] = RK_NUM;
      else
        info.getTblKind[pc] = inferDstKind(pc, bc.a, RK_NUM);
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
      } else if (st[dst][r] != RK_ANY) {
        st[dst][r] = RK_ANY;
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
        else
          cur[bc.a] = RK_ANY;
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
        if (!cl || bc.b >= cl->nupvals)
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
        } else if (isNum(v)) {
          cur[bc.a] = RK_NUM;
          cfn[bc.a] = 0;
        } else
          return false;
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
      } else if ((bc.op >= OP_ADD && bc.op <= OP_POW) || bc.op == OP_NEG || bc.op == OP_INTRIN ||
                 bc.op == OP_LEN || bc.op == OP_FORPREP || bc.op == OP_FORLOOP) {
        cur[bc.a] = RK_NUM;
        cfn[bc.a] = 0;
      } else if (bc.op == OP_CALL) {
        const CallIC& cic = fn->callICs[(size_t)bc.c];
        if (cur[bc.a] == RK_FN) {
          if (cic.hasMultArg || cic.nwant > 1)
            return false;
          cur[bc.a] = RK_NUM;
        } else if (cur[bc.a] == RK_ANY) {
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
      else if (bc.op == OP_JMPF || bc.op == OP_JMPT || bc.op == OP_FORPREP || bc.op == OP_FORLOOP) {
        chg |= merge((size_t)((ptrdiff_t)pc + 1 + bc.c), cur, cfn);
        chg |= merge(pc + 1, cur, cfn);
      } else if (bc.op != OP_RET)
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
      use(bc.a, isNum(v) ? RK_NUM : isBool(v) ? RK_BOOL
                                              : RK_ANY);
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
      u64 v = *cl->upvals[bc.b]->loc;
      if (!ud.mutated && fn->singleClosure == cl) {
        if (isNum(v))
          use(bc.a, RK_NUM);
        else if (isBool(v))
          use(bc.a, RK_BOOL);
        else if (isTbl(v))
          use(bc.a, RK_TBL);
        else if (cfuncToIntrin(v) < 0 && !(isFunc(v) && !asClosure(v)->proto->capturesOwnLocals))
          use(bc.a, RK_ANY);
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
    } else if ((bc.op >= OP_ADD && bc.op <= OP_POW) || (bc.op >= OP_EQ && bc.op <= OP_LE)) {
      if (cur[bc.b] != RK_NUM || cur[(u32)bc.c] != RK_NUM)
        return false;
      use(bc.a, bc.op <= OP_POW ? RK_NUM : RK_BOOL);
    } else if (bc.op == OP_NEG) {
      if (cur[bc.b] != RK_NUM)
        return false;
      use(bc.a, RK_NUM);
    } else if (bc.op == OP_NOT) {
      if (cur[bc.b] != RK_BOOL)
        return false;
      use(bc.a, RK_BOOL);
    } else if (bc.op == OP_INTRIN) {
      if (cur[bc.b] != RK_NUM || ((bc.c == IN_MIN || bc.c == IN_MAX) && cur[bc.b + 1u] != RK_NUM))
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
      if (cur[bc.a] != RK_BOOL)
        return false;
    } else if (bc.op == OP_FORPREP || bc.op == OP_FORLOOP) {
      if (cur[bc.a] != RK_NUM || cur[bc.a + 1u] != RK_NUM || cur[bc.a + 2u] != RK_NUM)
        return false;
      use(bc.a, RK_NUM);
      use(bc.a + 1u, RK_NUM);
      use(bc.a + 2u, RK_NUM);
    } else if (bc.op == OP_CALL) {
      const CallIC& cic = fn->callICs[(size_t)bc.c];
      if (cur[bc.a] == RK_FN) {
        u64 fv = fnSt[pc][bc.a];
        if (!fv)
          return false;
        int iid = cfuncToIntrin(fv);
        if (iid >= 0) {
          u32 want = (iid == IN_MIN || iid == IN_MAX) ? 2 : 1;
          if (bc.b != want)
            return false;
          for (u32 k = 0; k < want; k++)
            if (cur[bc.a + 1u + k] != RK_NUM)
              return false;
          calls.push_back({(u32)pc, nullptr, iid, false, RK_NUM, {}});
          use(bc.a, RK_NUM);
        } else if (isFunc(fv)) {
          LuaClosure* ccl = asClosure(fv);
          if (ccl->proto->nparams != bc.b)
            return false;
          calls.push_back({(u32)pc, ccl, -1, false, RK_NUM, {}});
          use(bc.a, RK_NUM);
          info.callees.push_back(ccl);
        } else
          return false;
      } else if (cur[bc.a] == RK_ANY) {
        if (cic.nwant > 1 && cic.nwant != MULTRET)
          return false;
        NumCallSite cs;
        cs.pc = (u32)pc;
        cs.anyCall = true;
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
      if (bc.b == MULTRET)
        return false;
      if (bc.b == 0) {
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

  allInfo[fn] = info;
  allCalls[fn] = calls;
  for (LuaClosure* ccl : info.callees)
    if (!allInfo.count(ccl->proto) && !analyzeNumeric(vm, ccl->proto, ccl, allInfo, allCalls))
      return false;
  for (const NumCallSite& cs : calls) {
    if (!cs.calleeCl)
      continue;
    const BC& bc = fn->code[cs.pc];
    const NumInfo& ci = allInfo[cs.calleeCl->proto];
    if (ci.hasMultiRet)
      return false;
    for (u32 k = 0; k < cs.calleeCl->proto->nparams; k++)
      if (st[cs.pc][bc.a + 1u + k] != ci.paramKind[k])
        return false;
  }
  return true;
}

static void emitNumericFunc(VM& vm, IRFunc* f, LuaProto* fn, LuaClosure* cl, const NumInfo& info,
                            const std::vector<NumCallSite>& calls,
                            const std::unordered_map<LuaProto*, NumInfo>& allInfo,
                            const std::unordered_map<LuaProto*, u32>& numIdx, const HostDecls& H) {
  IRBuilder B{f};
  Block* entry = f->newBlock(nullptr);
  Inst* vmArg = B.arg(entry, 0, IT_W);
  Inst* clArg = B.arg(entry, 1, IT_W);
  u32 bufSz = std::max(info.maxRetRegs, info.maxAnyArgs);
  Inst* retBufSlot = (info.hasMultiRet || info.hasAnyCall) ? B.slot(entry, bufSz * 8) : nullptr;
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
    gcFrameSlot = B.slot(entry, (u32)sizeof(GcFrame));
    rootBufSlot = B.slot(entry, (u32)gcRootRegs.size() * 16);
    Inst* gcTopAddr = B.cW(entry, (i64)(uintptr_t)&vm.gcTop);
    savedGcPrev = B.ld(entry, gcTopAddr, IT_W, TC_INT + 3);
    B.st(entry, f->emitEnd(entry, Op::Add, IT_W, B.L, gcFrameSlot, B.cW(entry, (i64)offsetof(GcFrame, prev))), savedGcPrev, TC_INT + 3);
    B.st(entry, f->emitEnd(entry, Op::Add, IT_W, B.L, gcFrameSlot, B.cW(entry, (i64)offsetof(GcFrame, roots))), rootBufSlot, TC_INT + 3);
    B.st(entry, f->emitEnd(entry, Op::Add, IT_W, B.L, gcFrameSlot, B.cW(entry, (i64)offsetof(GcFrame, nroots))), B.cW(entry, 0), TC_INT + 3);
    B.st(entry, gcTopAddr, gcFrameSlot, TC_INT + 3);
  }
  std::unordered_map<u32, NumCallSite> callAt;
  for (const NumCallSite& cs : calls)
    callAt[cs.pc] = cs;
  auto bmap = buildBlocks(f, fn->code);
  irEmitBr(f, entry, bmap[0], B.L);

  auto ldN = [&](Block* b, u32 r) { return B.ld(b, numS[r], IT_F64, TC_FLOAT + 3); };
  auto stN = [&](Block* b, u32 r, Inst* v) { B.st(b, numS[r], v, TC_FLOAT + 3); };
  auto ldB = [&](Block* b, u32 r) { return B.ld(b, boolS[r], IT_W, TC_INT + 3); };
  auto stB = [&](Block* b, u32 r, Inst* v) { B.st(b, boolS[r], v, TC_INT + 3); };
  auto ldT = [&](Block* b, u32 r) { return B.ld(b, tblS[r], IT_W, TC_INT + 3); };
  auto stT = [&](Block* b, u32 r, Inst* v) { B.st(b, tblS[r], v, TC_INT + 3); };
  auto ldA = [&](Block* b, u32 r) { return B.ld(b, anyS[r], IT_W, TC_INT + 3); };
  auto stA = [&](Block* b, u32 r, Inst* v) { B.st(b, anyS[r], v, TC_INT + 3); };
  auto flushNumRoots = [&](Block* b) {
    if (!gcFrameSlot)
      return;
    u32 idx = 0;
    for (u32 r : gcRootRegs) {
      if (tblS[r])
        B.st(b, f->emitEnd(b, Op::Add, IT_W, B.L, rootBufSlot, B.cW(b, (i64)(idx++) * 8)), ldT(b, r), TC_INT + 3);
      if (anyS[r])
        B.st(b, f->emitEnd(b, Op::Add, IT_W, B.L, rootBufSlot, B.cW(b, (i64)(idx++) * 8)), ldA(b, r), TC_INT + 3);
    }
    B.st(b, f->emitEnd(b, Op::Add, IT_W, B.L, gcFrameSlot, B.cW(b, (i64)offsetof(GcFrame, nroots))), B.cW(b, idx), TC_INT + 3);
  };
  auto emitNumRet = [&](Block* b, Inst* fv) {
    if (gcFrameSlot)
      B.st(b, B.cW(b, (i64)(uintptr_t)&vm.gcTop), savedGcPrev, TC_INT + 3);
    f->emitEnd(b, Op::Ret, IT_VOID, B.L, fv);
  };

  auto emitIntrinOp = [&](Block* b, u32 dst, int iid, Inst* x, Inst* y) {
    Inst* r = nullptr;
    if (iid == IN_SQRT)
      r = f->emitEnd(b, Op::FSqrt, IT_F64, B.L, x);
    else if (iid == IN_ABS)
      r = f->emitEnd(b, Op::FAbs, IT_F64, B.L, x);
    else if (iid == IN_FLOOR) {
      r = f->emitEnd(b, Op::FRound, IT_F64, B.L, x);
      r->imm = FR_FLOOR;
    } else {
      r = f->emitEnd(b, iid == IN_MIN ? Op::FMin : Op::FMax, IT_F64, B.L, x, y);
      r->imm = FMM_ORD;
    }
    stN(b, dst, r);
  };

  auto emitMath = [&](Block* b, const BC& bc, auto&& getN) {
    if (bc.op >= OP_ADD && bc.op <= OP_DIV) {
      Op op = bc.op == OP_ADD ? Op::FAdd : bc.op == OP_SUB ? Op::FSub
                                       : bc.op == OP_MUL   ? Op::FMul
                                                           : Op::FDiv;
      stN(b, bc.a, f->emitEnd(b, op, IT_F64, B.L, getN(bc.b), getN((u32)bc.c)));
    } else if (bc.op == OP_MOD) {
      Inst *x = getN(bc.b), *y = getN((u32)bc.c);
      Inst* q = f->emitEnd(b, Op::FRound, IT_F64, B.L, f->emitEnd(b, Op::FDiv, IT_F64, B.L, x, y));
      q->imm = FR_FLOOR;
      stN(b, bc.a, f->emitEnd(b, Op::FSub, IT_F64, B.L, x, f->emitEnd(b, Op::FMul, IT_F64, B.L, q, y)));
    } else if (bc.op == OP_POW) {
      stN(b, bc.a, B.call(b, H.pow, IT_F64, {getN(bc.b), getN((u32)bc.c)}));
    } else if (bc.op == OP_NEG) {
      stN(b, bc.a, f->emitEnd(b, Op::FNeg, IT_F64, B.L, getN(bc.b)));
    } else if (bc.op == OP_INTRIN) {
      emitIntrinOp(b, bc.a, bc.c, getN(bc.b), (bc.c == IN_MIN || bc.c == IN_MAX) ? getN(bc.b + 1) : nullptr);
    }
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
    // Also try hoisting write-only `for k = start, lim, step do t[k] = constBool end` (nsieve!)
    auto tryHoistBoolWrite = [&]() -> bool {
      if (lpc != pc + 3)
        return false;
      const BC& b1 = fn->code[pc + 1];
      const BC& b2 = fn->code[pc + 2];
      if (b1.op != OP_LOADK || !isBool(fn->consts[b1.b]))
        return false;
      if (b2.op != OP_SETTABLE || info.setTblKind[pc + 2] != RK_BOOL || b2.b != iv || (u32)b2.c != b1.a)
        return false;
      u32 tR = b2.a;
      u64 bval = fn->consts[b1.b];
      if (tR == iv || tR == iv + 1 || tR == iv + 2 || tR == b1.a)
        return false;
      Block *slowBB = f->newBlock(nullptr), *chkBB = f->newBlock(nullptr), *fPre = f->newBlock(nullptr), *fHead = f->newBlock(nullptr);
      Inst *sF = ldN(cur, iv), *lF = ldN(cur, iv + 1), *stF = ldN(cur, iv + 2), *c1 = B.cF(cur, 1.0);
      Inst *sI = f->emitEnd(cur, Op::FToI, IT_W, B.L, sF), *lI = f->emitEnd(cur, Op::FToI, IT_W, B.L, lF),
           *stI = f->emitEnd(cur, Op::FToI, IT_W, B.L, stF);
      sI->sign = lI->sign = stI->sign = true;
      Inst *sB = f->emitEnd(cur, Op::IToF, IT_F64, B.L, sI), *lB = f->emitEnd(cur, Op::IToF, IT_F64, B.L, lI),
           *stB = f->emitEnd(cur, Op::IToF, IT_F64, B.L, stI);
      sB->sign = lB->sign = stB->sign = true;
      Inst* ok = f->emitEnd(cur, Op::FLe, IT_W, B.L, c1, stF);
      ok = f->emitEnd(cur, Op::And, IT_W, B.L, ok, f->emitEnd(cur, Op::FLe, IT_W, B.L, c1, sF));
      ok = f->emitEnd(cur, Op::And, IT_W, B.L, ok, f->emitEnd(cur, Op::FLe, IT_W, B.L, sF, lF));
      ok = f->emitEnd(cur, Op::And, IT_W, B.L, ok, f->emitEnd(cur, Op::FEq, IT_W, B.L, sB, sF));
      ok = f->emitEnd(cur, Op::And, IT_W, B.L, ok, f->emitEnd(cur, Op::FEq, IT_W, B.L, lB, lF));
      ok = f->emitEnd(cur, Op::And, IT_W, B.L, ok, f->emitEnd(cur, Op::FEq, IT_W, B.L, stB, stF));
      irEmitCondBr(f, cur, ok, chkBB, slowBB, B.L);
      Inst* tv = ldT(chkBB, tR);
      Inst* isT = f->emitEnd(chkBB, Op::Eq, IT_W, B.L, f->emitEnd(chkBB, Op::And, IT_W, B.L, tv, B.cW(chkBB, (i64)TAG_MASK)), B.cW(chkBB, (i64)TAG_TBL));
      Block* chkT = f->newBlock(nullptr);
      irEmitCondBr(f, chkBB, isT, chkT, slowBB, B.L);
      Inst* tp = f->emitEnd(chkT, Op::And, IT_W, B.L, tv, B.cW(chkT, (i64)PAYLOAD));
      Inst* fl = B.ld(chkT, f->emitEnd(chkT, Op::Add, IT_W, B.L, tp, B.cW(chkT, (i64)offsetof(TableHdr, flags))), IT_W, TC_INT + 2, 4);
      Inst* ap = B.ld(chkT, f->emitEnd(chkT, Op::Add, IT_W, B.L, tp, B.cW(chkT, (i64)offsetof(TableHdr, boxArr))), IT_W, TC_INT + 3);
      Inst* al = B.ld(chkT, f->emitEnd(chkT, Op::Add, IT_W, B.L, tp, B.cW(chkT, (i64)offsetof(TableHdr, boxLen))), IT_W, TC_INT + 3);
      Inst* okA = f->emitEnd(chkT, Op::And, IT_W, B.L,
                             f->emitEnd(chkT, Op::Eq, IT_W, B.L, f->emitEnd(chkT, Op::And, IT_W, B.L, fl, B.cW(chkT, (i64)(TF_HAS_META | TF_NUM_MODE | TF_PROTO))), B.cW(chkT, 0)),
                             f->emitEnd(chkT, Op::And, IT_W, B.L, f->emitEnd(chkT, Op::Ne, IT_W, B.L, ap, B.cW(chkT, 0)), f->emitEnd(chkT, Op::LeS, IT_W, B.L, lI, al)));
      Block *growChk = f->newBlock(nullptr), *gotPtr = f->newBlock(nullptr);
      Inst* apSlot = B.slot(chkT);
      irEmitCondBr(f, chkT, okA, gotPtr, growChk, B.L);
      B.st(gotPtr, apSlot, ap, TC_INT + 3);
      irEmitBr(f, gotPtr, fPre, B.L);
      // If step == 1 and table is plain, pre-reserve boxArr[1..lI] once (fast init loop in nsieve!)
      Block* doGrow = f->newBlock(nullptr);
      irEmitCondBr(f, growChk, f->emitEnd(growChk, Op::Eq, IT_W, B.L, stI, B.cW(growChk, 1)), doGrow, slowBB, B.L);
      Inst* gp = B.call(doGrow, H.ensureBoxLen, IT_W, {vmArg, tv, sI, lI});
      Block* growOk = f->newBlock(nullptr);
      irEmitCondBr(f, doGrow, f->emitEnd(doGrow, Op::Ne, IT_W, B.L, gp, B.cW(doGrow, 0)), growOk, slowBB, B.L);
      B.st(growOk, apSlot, gp, TC_INT + 3);
      irEmitBr(f, growOk, fPre, B.L);
      Inst* idxS = B.slot(fPre);
      Inst* apFinal = B.ld(fPre, apSlot, IT_W, TC_INT + 3);
      B.st(fPre, idxS, f->emitEnd(fPre, Op::Sub, IT_W, B.L, sI, B.cW(fPre, 1)), TC_INT + 3);
      irEmitBr(f, fPre, fHead, B.L);
      Inst* idx = B.ld(fHead, idxS, IT_W, TC_INT + 3);
      Inst* el = f->emitEnd(fHead, Op::Add, IT_W, B.L, apFinal, f->emitEnd(fHead, Op::Shl, IT_W, B.L, idx, B.cW(fHead, 3)));
      B.st(fHead, el, B.cW(fHead, (i64)bval), TC_INT + 3);
      Inst* nxtI = f->emitEnd(fHead, Op::Add, IT_W, B.L, idx, stI);
      B.st(fHead, idxS, nxtI, TC_INT + 3);
      irEmitCondBr(f, fHead, f->emitEnd(fHead, Op::LtS, IT_W, B.L, nxtI, lI), fHead, bmap[after], B.L);
      cur = slowBB;
      return true;
    };
    if (tryHoistBoolWrite())
      return;
    std::vector<u32> tbls, indTbls;
    std::vector<u8> wr(fn->nregs, 0);
    bool hasStore = false;
    for (size_t k = pc + 1; k < lpc; k++) {
      const BC& ib = fn->code[k];
      if ((ib.op >= OP_JMP && ib.op <= OP_TFORLOOP) || ib.op == OP_RET || ib.op == OP_SETI ||
          ib.op == OP_SETFIELD || ib.op == OP_GETFIELD || ib.op == OP_SETGLOBAL || ib.op == OP_SETUPVAL ||
          ib.op == OP_NEWTABLE || ib.op == OP_NEWARR)
        return;
      if (ib.op == OP_SETTABLE) {
        if (info.setTblKind[k] != RK_NUM || ib.b != iv)
          return;
        hasStore = true;
        bool seen = false;
        for (u32 t : tbls)
          seen |= (t == ib.a);
        if (!seen)
          tbls.push_back(ib.a);
        continue;
      }
      if (ib.op == OP_CALL) {
        auto it = callAt.find((u32)k);
        if (it == callAt.end() || it->second.anyCall)
          return;
        if (it->second.calleeCl && !allInfo.at(it->second.calleeCl->proto).isPureLeaf)
          return;
      }
      if (ib.op == OP_GETTABLE && info.getTblKind[k] != RK_NUM)
        return;
      if (ib.op == OP_GETI)
        return;
      wr[ib.a] = 1;
      if (ib.op == OP_GETTABLE) {
        if ((u32)ib.c == iv) {
          bool seen = false;
          for (u32 t : tbls)
            seen |= (t == ib.b);
          if (!seen)
            tbls.push_back(ib.b);
        } else {
          bool seen = false;
          for (u32 t : indTbls)
            seen |= (t == ib.b);
          if (!seen)
            indTbls.push_back(ib.b);
        }
      }
    }
    if (tbls.empty() || wr[iv] || wr[iv + 1] || wr[iv + 2])
      return;
    for (u32 t : tbls)
      if (wr[t])
        return;
    for (u32 t : indTbls)
      if (wr[t])
        return;

    Block *slowBB = f->newBlock(nullptr), *chkBB = f->newBlock(nullptr), *fPre = f->newBlock(nullptr), *fHead = f->newBlock(nullptr);
    Inst *sF = ldN(cur, iv), *lF = ldN(cur, iv + 1), *stF = ldN(cur, iv + 2), *c1 = B.cF(cur, 1.0);
    Inst *sI = f->emitEnd(cur, Op::FToI, IT_W, B.L, sF), *lI = f->emitEnd(cur, Op::FToI, IT_W, B.L, lF);
    sI->sign = lI->sign = true;
    Inst *sB = f->emitEnd(cur, Op::IToF, IT_F64, B.L, sI), *lB = f->emitEnd(cur, Op::IToF, IT_F64, B.L, lI);
    sB->sign = lB->sign = true;
    Inst* ok = f->emitEnd(cur, Op::FEq, IT_W, B.L, stF, c1);
    ok = f->emitEnd(cur, Op::And, IT_W, B.L, ok, f->emitEnd(cur, Op::FLe, IT_W, B.L, c1, sF));
    ok = f->emitEnd(cur, Op::And, IT_W, B.L, ok, f->emitEnd(cur, Op::FLe, IT_W, B.L, sF, lF));
    ok = f->emitEnd(cur, Op::And, IT_W, B.L, ok, f->emitEnd(cur, Op::FEq, IT_W, B.L, sB, sF));
    ok = f->emitEnd(cur, Op::And, IT_W, B.L, ok, f->emitEnd(cur, Op::FEq, IT_W, B.L, lB, lF));
    irEmitCondBr(f, cur, ok, chkBB, slowBB, B.L);

    cur = chkBB;
    std::unordered_map<u32, Inst*> ptrs, indPtrs, indLens;
    for (u32 t : tbls) {
      Inst* tv = ldT(cur, t);
      Inst* isT = f->emitEnd(cur, Op::Eq, IT_W, B.L, f->emitEnd(cur, Op::And, IT_W, B.L, tv, B.cW(cur, (i64)TAG_MASK)), B.cW(cur, (i64)TAG_TBL));
      Block* okT = f->newBlock(nullptr);
      irEmitCondBr(f, cur, isT, okT, slowBB, B.L);
      cur = okT;
      Inst* tp = f->emitEnd(cur, Op::And, IT_W, B.L, tv, B.cW(cur, (i64)PAYLOAD));
      Inst* ap = B.ld(cur, f->emitEnd(cur, Op::Add, IT_W, B.L, tp, B.cW(cur, (i64)offsetof(TableHdr, numArr))), IT_W, TC_INT + 3);
      Inst* al = B.ld(cur, f->emitEnd(cur, Op::Add, IT_W, B.L, tp, B.cW(cur, (i64)offsetof(TableHdr, numLen))), IT_W, TC_INT + 3);
      Inst* okA = f->emitEnd(cur, Op::And, IT_W, B.L, f->emitEnd(cur, Op::Ne, IT_W, B.L, ap, B.cW(cur, 0)), f->emitEnd(cur, Op::LeS, IT_W, B.L, lI, al));
      if (hasStore) {
        Inst* fl = B.ld(cur, f->emitEnd(cur, Op::Add, IT_W, B.L, tp, B.cW(cur, (i64)offsetof(TableHdr, flags))), IT_W, TC_INT + 2, 4);
        okA = f->emitEnd(cur, Op::And, IT_W, B.L, okA, f->emitEnd(cur, Op::Eq, IT_W, B.L, f->emitEnd(cur, Op::And, IT_W, B.L, fl, B.cW(cur, (i64)(TF_HAS_META | TF_PROTO))), B.cW(cur, 0)));
      }
      Block* nxt = f->newBlock(nullptr);
      irEmitCondBr(f, cur, okA, nxt, slowBB, B.L);
      cur = nxt;
      ptrs[t] = ap;
    }
    for (u32 t : indTbls) {
      Inst* tv = ldT(cur, t);
      Inst* isT = f->emitEnd(cur, Op::Eq, IT_W, B.L, f->emitEnd(cur, Op::And, IT_W, B.L, tv, B.cW(cur, (i64)TAG_MASK)), B.cW(cur, (i64)TAG_TBL));
      Block* okT = f->newBlock(nullptr);
      irEmitCondBr(f, cur, isT, okT, slowBB, B.L);
      cur = okT;
      Inst* tp = f->emitEnd(cur, Op::And, IT_W, B.L, tv, B.cW(cur, (i64)PAYLOAD));
      Inst* ap = B.ld(cur, f->emitEnd(cur, Op::Add, IT_W, B.L, tp, B.cW(cur, (i64)offsetof(TableHdr, numArr))), IT_W, TC_INT + 3);
      Inst* al = B.ld(cur, f->emitEnd(cur, Op::Add, IT_W, B.L, tp, B.cW(cur, (i64)offsetof(TableHdr, numLen))), IT_W, TC_INT + 3);
      Block* nxt = f->newBlock(nullptr);
      irEmitCondBr(f, cur, f->emitEnd(cur, Op::Ne, IT_W, B.L, ap, B.cW(cur, 0)), nxt, slowBB, B.L);
      cur = nxt;
      indPtrs[t] = ap;
      indLens[t] = al;
    }
    irEmitBr(f, cur, fPre, B.L);

    Inst* idxS = B.slot(fPre);
    B.st(fPre, idxS, f->emitEnd(fPre, Op::Sub, IT_W, B.L, sI, B.cW(fPre, 1)), TC_INT + 3);
    irEmitBr(f, fPre, fHead, B.L);

    Block* fCur = fHead;
    Inst* idx = B.ld(fCur, idxS, IT_W, TC_INT + 3);
    auto getF = [&](u32 r) -> Inst* {
      if (r != iv)
        return ldN(fCur, r);
      Inst* fv = f->emitEnd(fCur, Op::IToF, IT_F64, B.L, f->emitEnd(fCur, Op::Add, IT_W, B.L, idx, B.cW(fCur, 1)));
      fv->sign = true;
      return fv;
    };
    for (size_t k = pc + 1; k < lpc; k++) {
      const BC& ib = fn->code[k];
      if (ib.op == OP_GETGLOBAL || ib.op == OP_GETUPVAL || ib.op == OP_CLOSE)
        continue;
      if (ib.op == OP_LOADK) {
        if (isNum(fn->consts[ib.b]))
          stN(fCur, ib.a, B.cF(fCur, asNum(fn->consts[ib.b])));
      } else if (ib.op == OP_MOVE) {
        if (info.moveKind[k] == RK_NUM)
          stN(fCur, ib.a, getF(ib.b));
        else if (info.moveKind[k] == RK_TBL)
          stT(fCur, ib.a, ldT(fCur, ib.b));
      } else if (ib.op == OP_SETTABLE && ib.b == iv && ptrs.count(ib.a)) {
        Inst* el = f->emitEnd(fCur, Op::Add, IT_W, B.L, ptrs[ib.a], f->emitEnd(fCur, Op::Shl, IT_W, B.L, idx, B.cW(fCur, 3)));
        B.st(fCur, el, getF((u32)ib.c), TC_FLOAT + 3);
      } else if (ib.op == OP_GETTABLE && (u32)ib.c == iv && ptrs.count(ib.b)) {
        Inst* el = f->emitEnd(fCur, Op::Add, IT_W, B.L, ptrs[ib.b], f->emitEnd(fCur, Op::Shl, IT_W, B.L, idx, B.cW(fCur, 3)));
        stN(fCur, ib.a, B.ld(fCur, el, IT_F64, TC_FLOAT + 3));
      } else if (ib.op == OP_GETTABLE && indPtrs.count(ib.b)) {
        // Indirect table read with hoisted numArr/numLen (e.g. `x[col[i]]` in scimark sparse!)
        Inst* kf = getF((u32)ib.c);
        Inst* ki = f->emitEnd(fCur, Op::FToI, IT_W, B.L, kf);
        ki->sign = true;
        Inst* kb = f->emitEnd(fCur, Op::IToF, IT_F64, B.L, ki);
        kb->sign = true;
        Inst* i0 = f->emitEnd(fCur, Op::Sub, IT_W, B.L, ki, B.cW(fCur, 1));
        Inst* okI = f->emitEnd(fCur, Op::And, IT_W, B.L, f->emitEnd(fCur, Op::FEq, IT_W, B.L, kb, kf), f->emitEnd(fCur, Op::LtU, IT_W, B.L, i0, indLens[ib.b]));
        Block *iHit = f->newBlock(nullptr), *iSlow = f->newBlock(nullptr), *iMrg = f->newBlock(nullptr);
        irEmitCondBr(f, fCur, okI, iHit, iSlow, B.L);
        Inst* el = f->emitEnd(iHit, Op::Add, IT_W, B.L, indPtrs[ib.b], f->emitEnd(iHit, Op::Shl, IT_W, B.L, i0, B.cW(iHit, 3)));
        stN(iHit, ib.a, B.ld(iHit, el, IT_F64, TC_FLOAT + 3));
        irEmitBr(f, iHit, iMrg, B.L);
        stN(iSlow, ib.a, B.call(iSlow, H.getTblNum, IT_F64, {vmArg, ldT(iSlow, ib.b), kf}));
        irEmitBr(f, iSlow, iMrg, B.L);
        fCur = iMrg;
      } else if (ib.op == OP_GETTABLE) {
        stN(fCur, ib.a, B.call(fCur, H.getTblNum, IT_F64, {vmArg, ldT(fCur, ib.b), getF((u32)ib.c)}));
      } else if (ib.op == OP_LEN) {
        stN(fCur, ib.a, B.call(fCur, H.lenNum, IT_F64, {vmArg, ldT(fCur, ib.b)}));
      } else if (ib.op == OP_CALL) {
        const NumCallSite& cs = callAt.at((u32)k);
        if (cs.intrinId >= 0) {
          emitIntrinOp(fCur, ib.a, cs.intrinId, getF(ib.a + 1u), (cs.intrinId == IN_MIN || cs.intrinId == IN_MAX) ? getF(ib.a + 2u) : nullptr);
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
      } else {
        emitMath(fCur, ib, getF);
      }
    }
    Inst* nxtI = f->emitEnd(fCur, Op::Add, IT_W, B.L, idx, B.cW(fCur, 1));
    B.st(fCur, idxS, nxtI, TC_INT + 3);
    irEmitCondBr(f, fCur, f->emitEnd(fCur, Op::LtS, IT_W, B.L, nxtI, lI), fHead, bmap[after], B.L);
    cur = slowBB;
  };

  auto emitTblAcc = [&](Block*& cur, bool isSt, u8 valKind, u32 tR, bool constIdx, i32 cKey, u32 kR, u32 vR) {
    Inst* tv = ldT(cur, tR);
    Inst* kf = constIdx ? B.cF(cur, (double)cKey) : ldN(cur, kR);
    Inst* i0 = nullptr;
    Block *chk = f->newBlock(nullptr), *fast = f->newBlock(nullptr), *slow = f->newBlock(nullptr), *mrg = f->newBlock(nullptr);
    if (constIdx) {
      Inst* isT = f->emitEnd(cur, Op::Eq, IT_W, B.L, f->emitEnd(cur, Op::And, IT_W, B.L, tv, B.cW(cur, (i64)TAG_MASK)), B.cW(cur, (i64)TAG_TBL));
      irEmitCondBr(f, cur, isT, chk, slow, B.L);
      i0 = B.cW(chk, (i64)(cKey - 1));
    } else {
      Inst* ki = f->emitEnd(cur, Op::FToI, IT_W, B.L, kf);
      ki->sign = true;
      Inst* kb = f->emitEnd(cur, Op::IToF, IT_F64, B.L, ki);
      kb->sign = true;
      Inst* ok1 = f->emitEnd(cur, Op::And, IT_W, B.L, f->emitEnd(cur, Op::FEq, IT_W, B.L, kb, kf),
                             f->emitEnd(cur, Op::Eq, IT_W, B.L, f->emitEnd(cur, Op::And, IT_W, B.L, tv, B.cW(cur, (i64)TAG_MASK)), B.cW(cur, (i64)TAG_TBL)));
      irEmitCondBr(f, cur, ok1, chk, slow, B.L);
      i0 = f->emitEnd(chk, Op::Sub, IT_W, B.L, ki, B.cW(chk, 1));
    }
    Inst* tp = f->emitEnd(chk, Op::And, IT_W, B.L, tv, B.cW(chk, (i64)PAYLOAD));
    if (valKind == RK_NUM) {
      Inst* ap = B.ld(chk, f->emitEnd(chk, Op::Add, IT_W, B.L, tp, B.cW(chk, (i64)offsetof(TableHdr, numArr))), IT_W, TC_INT + 3);
      Inst* al = B.ld(chk, f->emitEnd(chk, Op::Add, IT_W, B.L, tp, B.cW(chk, (i64)offsetof(TableHdr, numLen))), IT_W, TC_INT + 3);
      Inst* okA = f->emitEnd(chk, Op::And, IT_W, B.L, f->emitEnd(chk, Op::Ne, IT_W, B.L, ap, B.cW(chk, 0)), f->emitEnd(chk, Op::LtU, IT_W, B.L, i0, al));
      irEmitCondBr(f, chk, okA, fast, slow, B.L);
      Inst* el = f->emitEnd(fast, Op::Add, IT_W, B.L, ap, f->emitEnd(fast, Op::Shl, IT_W, B.L, i0, B.cW(fast, 3)));
      if (isSt)
        B.st(fast, el, ldN(fast, vR), TC_FLOAT + 3);
      else
        stN(fast, vR, B.ld(fast, el, IT_F64, TC_FLOAT + 3));
      irEmitBr(f, fast, mrg, B.L);
      if (isSt)
        B.call(slow, H.setTblNum, IT_VOID, {vmArg, tv, kf, ldN(slow, vR)});
      else
        stN(slow, vR, B.call(slow, H.getTblNum, IT_F64, {vmArg, tv, kf}));
      irEmitBr(f, slow, mrg, B.L);
    } else {
      // RK_TBL or RK_BOOL in boxArr
      Inst* ap = B.ld(chk, f->emitEnd(chk, Op::Add, IT_W, B.L, tp, B.cW(chk, (i64)offsetof(TableHdr, boxArr))), IT_W, TC_INT + 3);
      Inst* al = B.ld(chk, f->emitEnd(chk, Op::Add, IT_W, B.L, tp, B.cW(chk, (i64)offsetof(TableHdr, boxLen))), IT_W, TC_INT + 3);
      Inst* okA = f->emitEnd(chk, Op::And, IT_W, B.L, f->emitEnd(chk, Op::Ne, IT_W, B.L, ap, B.cW(chk, 0)), f->emitEnd(chk, Op::LtU, IT_W, B.L, i0, al));
      irEmitCondBr(f, chk, okA, fast, slow, B.L);
      Inst* el = f->emitEnd(fast, Op::Add, IT_W, B.L, ap, f->emitEnd(fast, Op::Shl, IT_W, B.L, i0, B.cW(fast, 3)));
      if (isSt) {
        Inst* bv = (valKind == RK_TBL) ? ldT(fast, vR) : f->emitEnd(fast, Op::Or, IT_W, B.L, B.cW(fast, (i64)TAG_BOOL), ldB(fast, vR));
        B.st(fast, el, bv, TC_INT + 3);
        irEmitBr(f, fast, mrg, B.L);
        // Fast 1-element append to boxArr when i0 == boxLen && boxLen < boxCap && no meta/extra!
        Block *appChk = f->newBlock(nullptr), *appFast = f->newBlock(nullptr);
        // Redirect chk's false edge from slow to appChk? Easier: re-check inside slow before C call!
        Inst* tp2 = f->emitEnd(slow, Op::And, IT_W, B.L, tv, B.cW(slow, (i64)PAYLOAD));
        Inst* isT2 = f->emitEnd(slow, Op::Eq, IT_W, B.L, f->emitEnd(slow, Op::And, IT_W, B.L, tv, B.cW(slow, (i64)TAG_MASK)), B.cW(slow, (i64)TAG_TBL));
        Block* slowCall = f->newBlock(nullptr);
        irEmitCondBr(f, slow, isT2, appChk, slowCall, B.L);
        Inst* ki2 = f->emitEnd(appChk, Op::FToI, IT_W, B.L, kf);
        ki2->sign = true;
        Inst* i02 = f->emitEnd(appChk, Op::Sub, IT_W, B.L, ki2, B.cW(appChk, 1));
        Inst* ap2 = B.ld(appChk, f->emitEnd(appChk, Op::Add, IT_W, B.L, tp2, B.cW(appChk, (i64)offsetof(TableHdr, boxArr))), IT_W, TC_INT + 3);
        Inst* al2 = B.ld(appChk, f->emitEnd(appChk, Op::Add, IT_W, B.L, tp2, B.cW(appChk, (i64)offsetof(TableHdr, boxLen))), IT_W, TC_INT + 3);
        Inst* ac2 = B.ld(appChk, f->emitEnd(appChk, Op::Add, IT_W, B.L, tp2, B.cW(appChk, (i64)offsetof(TableHdr, boxCap))), IT_W, TC_INT + 3);
        Inst* fl2 = B.ld(appChk, f->emitEnd(appChk, Op::Add, IT_W, B.L, tp2, B.cW(appChk, (i64)offsetof(TableHdr, flags))), IT_W, TC_INT + 2, 4);
        Inst* ex2 = B.ld(appChk, f->emitEnd(appChk, Op::Add, IT_W, B.L, tp2, B.cW(appChk, (i64)offsetof(TableHdr, extra))), IT_W, TC_INT + 3);
        Inst* okApp = f->emitEnd(appChk, Op::And, IT_W, B.L,
                                 f->emitEnd(appChk, Op::And, IT_W, B.L, f->emitEnd(appChk, Op::Ne, IT_W, B.L, ap2, B.cW(appChk, 0)), f->emitEnd(appChk, Op::Eq, IT_W, B.L, i02, al2)),
                                 f->emitEnd(appChk, Op::And, IT_W, B.L, f->emitEnd(appChk, Op::LtS, IT_W, B.L, al2, ac2),
                                            f->emitEnd(appChk, Op::And, IT_W, B.L,
                                                       f->emitEnd(appChk, Op::Eq, IT_W, B.L, f->emitEnd(appChk, Op::And, IT_W, B.L, fl2, B.cW(appChk, (i64)(TF_HAS_META | TF_NUM_MODE | TF_PROTO))), B.cW(appChk, 0)),
                                                       f->emitEnd(appChk, Op::Eq, IT_W, B.L, ex2, B.cW(appChk, 0)))));
        irEmitCondBr(f, appChk, okApp, appFast, slowCall, B.L);
        Inst* bv2 = (valKind == RK_TBL) ? ldT(appFast, vR) : f->emitEnd(appFast, Op::Or, IT_W, B.L, B.cW(appFast, (i64)TAG_BOOL), ldB(appFast, vR));
        B.st(appFast, f->emitEnd(appFast, Op::Add, IT_W, B.L, ap2, f->emitEnd(appFast, Op::Shl, IT_W, B.L, i02, B.cW(appFast, 3))), bv2, TC_INT + 3);
        B.st(appFast, f->emitEnd(appFast, Op::Add, IT_W, B.L, tp2, B.cW(appFast, (i64)offsetof(TableHdr, boxLen))), f->emitEnd(appFast, Op::Add, IT_W, B.L, al2, B.cW(appFast, 1)), TC_INT + 3);
        irEmitBr(f, appFast, mrg, B.L);
        Inst* sv = (valKind == RK_TBL) ? ldT(slowCall, vR) : f->emitEnd(slowCall, Op::Or, IT_W, B.L, B.cW(slowCall, (i64)TAG_BOOL), ldB(slowCall, vR));
        B.call(slowCall, H.setTblVal, IT_VOID, {vmArg, tv, kf, sv});
        irEmitBr(f, slowCall, mrg, B.L);
      } else {
        Inst* rv = B.ld(fast, el, IT_W, TC_INT + 3);
        if (valKind == RK_TBL) {
          stT(fast, vR, rv);
          irEmitBr(f, fast, mrg, B.L);
          stT(slow, vR, B.call(slow, H.getTblVal, IT_W, {vmArg, tv, kf}));
          irEmitBr(f, slow, mrg, B.L);
        } else {
          Inst* tr = f->emitEnd(fast, Op::And, IT_W, B.L, f->emitEnd(fast, Op::Ne, IT_W, B.L, rv, B.cW(fast, (i64)TAG_NIL)),
                                f->emitEnd(fast, Op::Ne, IT_W, B.L, rv, B.cW(fast, (i64)VAL_FALSE)));
          stB(fast, vR, tr);
          irEmitBr(f, fast, mrg, B.L);
          Inst* sv = B.call(slow, H.getTblVal, IT_W, {vmArg, tv, kf});
          Inst* str = f->emitEnd(slow, Op::And, IT_W, B.L, f->emitEnd(slow, Op::Ne, IT_W, B.L, sv, B.cW(slow, (i64)TAG_NIL)),
                                 f->emitEnd(slow, Op::Ne, IT_W, B.L, sv, B.cW(slow, (i64)VAL_FALSE)));
          stB(slow, vR, str);
          irEmitBr(f, slow, mrg, B.L);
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
      u32 tR, shapeId;
      LuaTable* proto;
      u64 epoch;
      bool hasWrite = false;
    };
    std::vector<TblReq> reqs;
    std::vector<std::pair<u32, u32>> readSlots;  // (reqIdx, slot)
    std::vector<u64> writtenMask;                // bitmask of slots written before read
    auto findOrAddReq = [&](u32 tR, const PropICEntry& e, bool isWr) -> int {
      for (size_t i = 0; i < reqs.size(); i++) {
        if (reqs[i].tR == tR) {
          if (reqs[i].shapeId != e.shapeId || reqs[i].proto != e.proto)
            return -1;
          reqs[i].hasWrite |= isWr;
          return (int)i;
        }
      }
      reqs.push_back({tR, e.shapeId, e.proto, e.epoch, isWr});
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
        // Ensure no tracked table register is overwritten
        bool clobTbl = false;
        for (const TblReq& tr : reqs)
          clobTbl |= (ib.a == tr.tR);
        if (clobTbl)
          break;
        if (ib.op == OP_GETUPVAL && (fn->upvalDescs[ib.b].mutated || fn->singleClosure != cl))
          break;
        endPc = k + 1;
      } else if (ib.op == OP_CALL) {
        auto it = callAt.find((u32)k);
        if (it == callAt.end() || it->second.intrinId < 0)
          break;
        bool clobTbl = false;
        for (const TblReq& tr : reqs)
          clobTbl |= (ib.a == tr.tR);
        if (clobTbl)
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
      Inst* tv = ldT(cur, tr.tR);
      Block* chk1 = f->newBlock(nullptr);
      Inst* isT = f->emitEnd(cur, Op::Eq, IT_W, B.L, f->emitEnd(cur, Op::And, IT_W, B.L, tv, B.cW(cur, (i64)TAG_MASK)), B.cW(cur, (i64)TAG_TBL));
      irEmitCondBr(f, cur, isT, chk1, slowB, B.L);
      cur = chk1;
      Inst* tp = f->emitEnd(cur, Op::And, IT_W, B.L, tv, B.cW(cur, (i64)PAYLOAD));
      Inst* sid = B.ld(cur, f->emitEnd(cur, Op::Add, IT_W, B.L, tp, B.cW(cur, (i64)offsetof(TableHdr, shapeId))), IT_W, TC_INT + 2, 4);
      Inst* ok = f->emitEnd(cur, Op::Eq, IT_W, B.L, sid, B.cW(cur, (i64)tr.shapeId));
      if (tr.hasWrite || tr.proto) {
        Inst* mt = B.ld(cur, f->emitEnd(cur, Op::Add, IT_W, B.L, tp, B.cW(cur, (i64)offsetof(TableHdr, metatable))), IT_W, TC_INT + 3);
        ok = f->emitEnd(cur, Op::And, IT_W, B.L, ok, f->emitEnd(cur, Op::Eq, IT_W, B.L, mt, B.cW(cur, (i64)(uintptr_t)tr.proto)));
      }
      if (tr.proto) {
        Inst* ep = B.ld(cur, B.cW(cur, (i64)(uintptr_t)&vm.protoEpoch), IT_W, TC_INT + 3);
        ok = f->emitEnd(cur, Op::And, IT_W, B.L, ok, f->emitEnd(cur, Op::Eq, IT_W, B.L, ep, B.cW(cur, (i64)tr.epoch)));
      }
      Block* okS = f->newBlock(nullptr);
      irEmitCondBr(f, cur, ok, okS, slowB, B.L);
      cur = okS;
      slotPtrs[i] = B.ld(cur, f->emitEnd(cur, Op::Add, IT_W, B.L, tp, B.cW(cur, (i64)offsetof(TableHdr, slots))), IT_W, TC_INT + 3);
    }
    // Guard every read field is numeric (< TAG_NIL) once before any store
    Inst* allNum = B.cW(cur, 1);
    for (auto& rs : readSlots) {
      Inst* raw = B.ld(cur, f->emitEnd(cur, Op::Add, IT_W, B.L, slotPtrs[rs.first], B.cW(cur, (i64)rs.second * 8)), IT_W, TC_INT + 3);
      allNum = f->emitEnd(cur, Op::And, IT_W, B.L, allNum, f->emitEnd(cur, Op::LtU, IT_W, B.L, raw, B.cW(cur, (i64)TAG_NIL)));
    }
    irEmitCondBr(f, cur, allNum, fastB, slowB, B.L);

    // Emit branchless fastB!
    auto getFN = [&](u32 r) { return ldN(fastB, r); };
    for (size_t k = startPc; k < endPc; k++) {
      const BC& ib = fn->code[k];
      if (ib.op == OP_GETGLOBAL)
        continue;
      if (ib.op == OP_GETUPVAL) {
        u64 v = *cl->upvals[ib.b]->loc;
        if (isNum(v))
          stN(fastB, ib.a, B.cF(fastB, asNum(v)));
        else if (isBool(v))
          stB(fastB, ib.a, B.cW(fastB, (v & 1) ? 1 : 0));
        else if (isTbl(v))
          stT(fastB, ib.a, B.cW(fastB, (i64)v));
      } else if (ib.op == OP_LOADK) {
        u64 v = fn->consts[ib.b];
        if (isNum(v))
          stN(fastB, ib.a, B.cF(fastB, asNum(v)));
        else if (isBool(v))
          stB(fastB, ib.a, B.cW(fastB, (v & 1) ? 1 : 0));
      } else if (ib.op == OP_MOVE) {
        u8 mk = info.moveKind[k];
        if (mk == RK_NUM)
          stN(fastB, ib.a, ldN(fastB, ib.b));
        else if (mk == RK_BOOL)
          stB(fastB, ib.a, ldB(fastB, ib.b));
        else if (mk == RK_TBL)
          stT(fastB, ib.a, ldT(fastB, ib.b));
      } else if (ib.op == OP_GETFIELD) {
        const PropICEntry& e = fn->propICs[(size_t)ib.c].entries[0];
        size_t ri = 0;
        while (reqs[ri].tR != ib.b)
          ri++;
        Inst* addr = f->emitEnd(fastB, Op::Add, IT_W, B.L, slotPtrs[ri], B.cW(fastB, (i64)e.slot * 8));
        stN(fastB, ib.a, B.ld(fastB, addr, IT_F64, TC_FLOAT + 3));
      } else if (ib.op == OP_SETFIELD) {
        const PropICEntry& e = fn->propICs[ib.b].entries[0];
        size_t ri = 0;
        while (reqs[ri].tR != ib.a)
          ri++;
        Inst* addr = f->emitEnd(fastB, Op::Add, IT_W, B.L, slotPtrs[ri], B.cW(fastB, (i64)e.slot * 8));
        B.st(fastB, addr, ldN(fastB, (u32)ib.c), TC_FLOAT + 3);
      } else if (ib.op == OP_CALL) {
        const NumCallSite& cs = callAt.at((u32)k);
        emitIntrinOp(fastB, ib.a, cs.intrinId, ldN(fastB, ib.a + 1u),
                     (cs.intrinId == IN_MIN || cs.intrinId == IN_MAX) ? ldN(fastB, ib.a + 2u) : nullptr);
      } else {
        emitMath(fastB, ib, getFN);
      }
    }
    irEmitBr(f, fastB, mrgB, B.L);

    // Emit slowB (per-op host calls — cold!)
    auto getSN = [&](u32 r) { return ldN(slowB, r); };
    for (size_t k = startPc; k < endPc; k++) {
      const BC& ib = fn->code[k];
      if (ib.op == OP_GETGLOBAL)
        continue;
      if (ib.op == OP_GETUPVAL) {
        u64 v = *cl->upvals[ib.b]->loc;
        if (isNum(v))
          stN(slowB, ib.a, B.cF(slowB, asNum(v)));
        else if (isBool(v))
          stB(slowB, ib.a, B.cW(slowB, (v & 1) ? 1 : 0));
        else if (isTbl(v))
          stT(slowB, ib.a, B.cW(slowB, (i64)v));
      } else if (ib.op == OP_LOADK) {
        u64 v = fn->consts[ib.b];
        if (isNum(v))
          stN(slowB, ib.a, B.cF(slowB, asNum(v)));
        else if (isBool(v))
          stB(slowB, ib.a, B.cW(slowB, (v & 1) ? 1 : 0));
      } else if (ib.op == OP_MOVE) {
        u8 mk = info.moveKind[k];
        if (mk == RK_NUM)
          stN(slowB, ib.a, ldN(slowB, ib.b));
        else if (mk == RK_BOOL)
          stB(slowB, ib.a, ldB(slowB, ib.b));
        else if (mk == RK_TBL)
          stT(slowB, ib.a, ldT(slowB, ib.b));
      } else if (ib.op == OP_GETFIELD) {
        PropIC* ic = &fn->propICs[(size_t)ib.c];
        stN(slowB, ib.a, B.call(slowB, H.getFieldNum, IT_F64, {vmArg, ldT(slowB, ib.b), B.cW(slowB, (i64)(uintptr_t)ic)}));
      } else if (ib.op == OP_SETFIELD) {
        PropIC* ic = &fn->propICs[ib.b];
        B.call(slowB, H.setFieldNum, IT_VOID, {vmArg, ldT(slowB, ib.a), B.cW(slowB, (i64)(uintptr_t)ic), ldN(slowB, (u32)ib.c)});
      } else if (ib.op == OP_CALL) {
        const NumCallSite& cs = callAt.at((u32)k);
        emitIntrinOp(slowB, ib.a, cs.intrinId, ldN(slowB, ib.a + 1u),
                     (cs.intrinId == IN_MIN || cs.intrinId == IN_MAX) ? ldN(slowB, ib.a + 2u) : nullptr);
      } else {
        emitMath(slowB, ib, getSN);
      }
    }
    irEmitBr(f, slowB, mrgB, B.L);
    cur = mrgB;
    return endPc;
  };

  Block* cur = bmap[0];
  for (size_t pc = 0; pc < fn->code.size(); pc++) {
    if (pc > 0 && bmap[pc]) {
      if (!cur->term())
        irEmitBr(f, cur, bmap[pc], B.L);
      cur = bmap[pc];
    }
    if (!info.reached[pc] || cur->term())
      continue;
    const BC& bc = fn->code[pc];
    if (bc.op == OP_CLOSE)
      continue;
    if ((bc.op == OP_GETFIELD && info.getFieldKind[pc] == RK_NUM) || bc.op == OP_SETFIELD) {
      size_t nxt = tryEmitFieldBurst(cur, pc);
      if (nxt > pc) {
        pc = nxt - 1;
        continue;
      }
    }
    auto getN = [&](u32 r) { return ldN(cur, r); };
    if (bc.op == OP_GETGLOBAL) {
      if (anyS[bc.a])
        stA(cur, bc.a, B.ld(cur, B.cW(cur, (i64)(uintptr_t)&vm.globalVals[bc.b]), IT_W, TC_INT + 3));
    } else if (bc.op == OP_LOADK) {
      u64 v = fn->consts[bc.b];
      if (isNum(v))
        stN(cur, bc.a, B.cF(cur, asNum(v)));
      else if (isBool(v))
        stB(cur, bc.a, B.cW(cur, (v & 1) ? 1 : 0));
      else if (anyS[bc.a])
        stA(cur, bc.a, B.cW(cur, (i64)v));
    } else if (bc.op == OP_MOVE) {
      u8 k = info.moveKind[pc];
      if (k == RK_NUM)
        stN(cur, bc.a, ldN(cur, bc.b));
      else if (k == RK_BOOL)
        stB(cur, bc.a, ldB(cur, bc.b));
      else if (k == RK_TBL)
        stT(cur, bc.a, ldT(cur, bc.b));
      else if (k == RK_ANY)
        stA(cur, bc.a, ldA(cur, bc.b));
    } else if (bc.op == OP_GETUPVAL) {
      const UpvalDesc& ud = fn->upvalDescs[bc.b];
      if (!ud.mutated && fn->singleClosure == cl) {
        u64 v = *cl->upvals[bc.b]->loc;
        if (isNum(v))
          stN(cur, bc.a, B.cF(cur, asNum(v)));
        else if (isBool(v))
          stB(cur, bc.a, B.cW(cur, (v & 1) ? 1 : 0));
        else if (isTbl(v))
          stT(cur, bc.a, B.cW(cur, (i64)v));
        else if (anyS[bc.a])
          stA(cur, bc.a, B.cW(cur, (i64)v));
      } else {
        Inst* uvs = B.ld(cur, f->emitEnd(cur, Op::Add, IT_W, B.L, clArg, B.cW(cur, (i64)offsetof(LuaClosure, upvals))), IT_W, TC_INT + 3);
        Inst* uv = B.ld(cur, f->emitEnd(cur, Op::Add, IT_W, B.L, uvs, B.cW(cur, (i64)bc.b * 8)), IT_W, TC_INT + 3);
        Inst* loc = B.ld(cur, f->emitEnd(cur, Op::Add, IT_W, B.L, uv, B.cW(cur, (i64)offsetof(Upval, loc))), IT_W, TC_INT + 3);
        stN(cur, bc.a, B.ld(cur, loc, IT_F64, TC_FLOAT + 3));
      }
    } else if (bc.op == OP_SETUPVAL) {
      Inst* uvs = B.ld(cur, f->emitEnd(cur, Op::Add, IT_W, B.L, clArg, B.cW(cur, (i64)offsetof(LuaClosure, upvals))), IT_W, TC_INT + 3);
      Inst* uv = B.ld(cur, f->emitEnd(cur, Op::Add, IT_W, B.L, uvs, B.cW(cur, (i64)bc.b * 8)), IT_W, TC_INT + 3);
      Inst* loc = B.ld(cur, f->emitEnd(cur, Op::Add, IT_W, B.L, uv, B.cW(cur, (i64)offsetof(Upval, loc))), IT_W, TC_INT + 3);
      B.st(cur, loc, ldN(cur, bc.a), TC_FLOAT + 3);
    } else if (bc.op == OP_NEWTABLE) {
      flushNumRoots(cur);
      stT(cur, bc.a, B.call(cur, H.newTbl, IT_W, {vmArg}));
    } else if (bc.op == OP_GETTABLE) {
      emitTblAcc(cur, false, info.getTblKind[pc], bc.b, false, 0, (u32)bc.c, bc.a);
    } else if (bc.op == OP_GETI) {
      emitTblAcc(cur, false, info.getTblKind[pc], bc.b, true, bc.c, 0, bc.a);
    } else if (bc.op == OP_SETTABLE) {
      emitTblAcc(cur, true, info.setTblKind[pc], bc.a, false, 0, bc.b, (u32)bc.c);
    } else if (bc.op == OP_SETI) {
      emitTblAcc(cur, true, info.setTblKind[pc], bc.a, true, (i32)bc.b, 0, (u32)bc.c);
    } else if (bc.op == OP_GETFIELD) {
      PropIC* ic = &fn->propICs[(size_t)bc.c];
      if (info.getFieldKind[pc] == RK_ANY) {
        stA(cur, bc.a, B.call(cur, H.getField, IT_W, {vmArg, ldA(cur, bc.b), B.cW(cur, (i64)(uintptr_t)ic)}));
      } else {
        const PropICEntry& e = ic->entries[0];
        Inst* tv = ldT(cur, bc.b);
        Block *chk = f->newBlock(nullptr), *fast = f->newBlock(nullptr), *slow = f->newBlock(nullptr), *mrg = f->newBlock(nullptr);
        Inst* isT = f->emitEnd(cur, Op::Eq, IT_W, B.L, f->emitEnd(cur, Op::And, IT_W, B.L, tv, B.cW(cur, (i64)TAG_MASK)), B.cW(cur, (i64)TAG_TBL));
        irEmitCondBr(f, cur, isT, chk, slow, B.L);
        Inst* tp = f->emitEnd(chk, Op::And, IT_W, B.L, tv, B.cW(chk, (i64)PAYLOAD));
        Inst* sid = B.ld(chk, f->emitEnd(chk, Op::Add, IT_W, B.L, tp, B.cW(chk, (i64)offsetof(TableHdr, shapeId))), IT_W, TC_INT + 2, 4);
        Inst* okS = f->emitEnd(chk, Op::Eq, IT_W, B.L, sid, B.cW(chk, (i64)e.shapeId));
        irEmitCondBr(f, chk, okS, fast, slow, B.L);
        Inst* sl = B.ld(fast, f->emitEnd(fast, Op::Add, IT_W, B.L, tp, B.cW(fast, (i64)offsetof(TableHdr, slots))), IT_W, TC_INT + 3);
        Inst* raw = B.ld(fast, f->emitEnd(fast, Op::Add, IT_W, B.L, sl, B.cW(fast, (i64)e.slot * 8)), IT_W, TC_INT + 3);
        Block* okNum = f->newBlock(nullptr);
        irEmitCondBr(f, fast, f->emitEnd(fast, Op::LtU, IT_W, B.L, raw, B.cW(fast, (i64)TAG_NIL)), okNum, slow, B.L);
        stN(okNum, bc.a, f->emitEnd(okNum, Op::Bitcast, IT_F64, B.L, raw));
        irEmitBr(f, okNum, mrg, B.L);
        stN(slow, bc.a, B.call(slow, H.getFieldNum, IT_F64, {vmArg, tv, B.cW(slow, (i64)(uintptr_t)ic)}));
        irEmitBr(f, slow, mrg, B.L);
        cur = mrg;
      }
    } else if (bc.op == OP_SETFIELD) {
      PropIC* ic = &fn->propICs[bc.b];
      const PropICEntry& e = ic->entries[0];
      Inst* tv = ldT(cur, bc.a);
      Inst* fv = ldN(cur, (u32)bc.c);
      Block *chk = f->newBlock(nullptr), *fast = f->newBlock(nullptr), *slow = f->newBlock(nullptr), *mrg = f->newBlock(nullptr);
      Inst* isT = f->emitEnd(cur, Op::Eq, IT_W, B.L, f->emitEnd(cur, Op::And, IT_W, B.L, tv, B.cW(cur, (i64)TAG_MASK)), B.cW(cur, (i64)TAG_TBL));
      irEmitCondBr(f, cur, isT, chk, slow, B.L);
      Inst* tp = f->emitEnd(chk, Op::And, IT_W, B.L, tv, B.cW(chk, (i64)PAYLOAD));
      Inst* sid = B.ld(chk, f->emitEnd(chk, Op::Add, IT_W, B.L, tp, B.cW(chk, (i64)offsetof(TableHdr, shapeId))), IT_W, TC_INT + 2, 4);
      Inst* mt = B.ld(chk, f->emitEnd(chk, Op::Add, IT_W, B.L, tp, B.cW(chk, (i64)offsetof(TableHdr, metatable))), IT_W, TC_INT + 3);
      Inst* okS = f->emitEnd(chk, Op::And, IT_W, B.L, f->emitEnd(chk, Op::Eq, IT_W, B.L, sid, B.cW(chk, (i64)e.shapeId)),
                             f->emitEnd(chk, Op::Eq, IT_W, B.L, mt, B.cW(chk, (i64)(uintptr_t)e.proto)));
      if (e.proto) {
        Inst* ep = B.ld(chk, B.cW(chk, (i64)(uintptr_t)&vm.protoEpoch), IT_W, TC_INT + 3);
        okS = f->emitEnd(chk, Op::And, IT_W, B.L, okS, f->emitEnd(chk, Op::Eq, IT_W, B.L, ep, B.cW(chk, (i64)e.epoch)));
      }
      irEmitCondBr(f, chk, okS, fast, slow, B.L);
      Inst* sl = B.ld(fast, f->emitEnd(fast, Op::Add, IT_W, B.L, tp, B.cW(fast, (i64)offsetof(TableHdr, slots))), IT_W, TC_INT + 3);
      B.st(fast, f->emitEnd(fast, Op::Add, IT_W, B.L, sl, B.cW(fast, (i64)e.slot * 8)), f->emitEnd(fast, Op::Bitcast, IT_W, B.L, fv), TC_INT + 3);
      irEmitBr(f, fast, mrg, B.L);
      B.call(slow, H.setFieldNum, IT_VOID, {vmArg, tv, B.cW(slow, (i64)(uintptr_t)ic), fv});
      irEmitBr(f, slow, mrg, B.L);
      cur = mrg;
    } else if (bc.op == OP_LEN) {
      // Inline fast length for tables without metatable or extra overflow
      Inst* tv = ldT(cur, bc.b);
      Block *chk = f->newBlock(nullptr), *numB = f->newBlock(nullptr), *boxB = f->newBlock(nullptr),
            *boxOk = f->newBlock(nullptr), *slow = f->newBlock(nullptr), *mrg = f->newBlock(nullptr);
      Inst* isT = f->emitEnd(cur, Op::Eq, IT_W, B.L, f->emitEnd(cur, Op::And, IT_W, B.L, tv, B.cW(cur, (i64)TAG_MASK)), B.cW(cur, (i64)TAG_TBL));
      irEmitCondBr(f, cur, isT, chk, slow, B.L);
      Inst* tp = f->emitEnd(chk, Op::And, IT_W, B.L, tv, B.cW(chk, (i64)PAYLOAD));
      Inst* fl = B.ld(chk, f->emitEnd(chk, Op::Add, IT_W, B.L, tp, B.cW(chk, (i64)offsetof(TableHdr, flags))), IT_W, TC_INT + 2, 4);
      Inst* ex = B.ld(chk, f->emitEnd(chk, Op::Add, IT_W, B.L, tp, B.cW(chk, (i64)offsetof(TableHdr, extra))), IT_W, TC_INT + 3);
      Inst* okF = f->emitEnd(chk, Op::And, IT_W, B.L,
                             f->emitEnd(chk, Op::Eq, IT_W, B.L, f->emitEnd(chk, Op::And, IT_W, B.L, fl, B.cW(chk, (i64)TF_HAS_META)), B.cW(chk, 0)),
                             f->emitEnd(chk, Op::Eq, IT_W, B.L, ex, B.cW(chk, 0)));
      Block* pick = f->newBlock(nullptr);
      irEmitCondBr(f, chk, okF, pick, slow, B.L);
      irEmitCondBr(f, pick, f->emitEnd(pick, Op::Ne, IT_W, B.L, f->emitEnd(pick, Op::And, IT_W, B.L, fl, B.cW(pick, (i64)TF_NUM_MODE)), B.cW(pick, 0)), numB, boxB, B.L);
      Inst* nl = B.ld(numB, f->emitEnd(numB, Op::Add, IT_W, B.L, tp, B.cW(numB, (i64)offsetof(TableHdr, numLen))), IT_W, TC_INT + 3);
      Inst* nlf = f->emitEnd(numB, Op::IToF, IT_F64, B.L, nl);
      nlf->sign = true;
      stN(numB, bc.a, nlf);
      irEmitBr(f, numB, mrg, B.L);
      Inst* bl = B.ld(boxB, f->emitEnd(boxB, Op::Add, IT_W, B.L, tp, B.cW(boxB, (i64)offsetof(TableHdr, boxLen))), IT_W, TC_INT + 3);
      Inst* bp = B.ld(boxB, f->emitEnd(boxB, Op::Add, IT_W, B.L, tp, B.cW(boxB, (i64)offsetof(TableHdr, boxArr))), IT_W, TC_INT + 3);
      irEmitCondBr(f, boxB, f->emitEnd(boxB, Op::LtS, IT_W, B.L, B.cW(boxB, 0), bl), boxOk, slow, B.L);
      Inst* last = B.ld(boxOk, f->emitEnd(boxOk, Op::Add, IT_W, B.L, bp, f->emitEnd(boxOk, Op::Shl, IT_W, B.L, f->emitEnd(boxOk, Op::Sub, IT_W, B.L, bl, B.cW(boxOk, 1)), B.cW(boxOk, 3))), IT_W, TC_INT + 3);
      Block* boxRet = f->newBlock(nullptr);
      irEmitCondBr(f, boxOk, f->emitEnd(boxOk, Op::Ne, IT_W, B.L, last, B.cW(boxOk, (i64)TAG_NIL)), boxRet, slow, B.L);
      Inst* blf = f->emitEnd(boxRet, Op::IToF, IT_F64, B.L, bl);
      blf->sign = true;
      stN(boxRet, bc.a, blf);
      irEmitBr(f, boxRet, mrg, B.L);
      stN(slow, bc.a, B.call(slow, H.lenNum, IT_F64, {vmArg, tv}));
      irEmitBr(f, slow, mrg, B.L);
      cur = mrg;
    } else if ((bc.op >= OP_ADD && bc.op <= OP_POW) || bc.op == OP_NEG || bc.op == OP_INTRIN) {
      emitMath(cur, bc, getN);
    } else if (bc.op == OP_NOT) {
      stB(cur, bc.a, f->emitEnd(cur, Op::Eq, IT_W, B.L, ldB(cur, bc.b), B.cW(cur, 0)));
    } else if (bc.op >= OP_EQ && bc.op <= OP_LE) {
      Op op = bc.op == OP_EQ ? Op::FEq : bc.op == OP_NE ? Op::FNe
                                     : bc.op == OP_LT   ? Op::FLt
                                                        : Op::FLe;
      stB(cur, bc.a, f->emitEnd(cur, op, IT_W, B.L, ldN(cur, bc.b), ldN(cur, (u32)bc.c)));
    } else if (bc.op == OP_JMP) {
      irEmitBr(f, cur, bmap[(size_t)((ptrdiff_t)pc + 1 + bc.c)], B.L);
    } else if (bc.op == OP_JMPF || bc.op == OP_JMPT) {
      Block *t = bmap[(size_t)((ptrdiff_t)pc + 1 + bc.c)], *fl = bmap[pc + 1];
      irEmitCondBr(f, cur, ldB(cur, bc.a), bc.op == OP_JMPT ? t : fl, bc.op == OP_JMPT ? fl : t, B.L);
    } else if (bc.op == OP_FORPREP) {
      tryHoistFor(cur, pc);
      irEmitCondBr(f, cur, B.forCond(cur, ldN(cur, bc.a), ldN(cur, bc.a + 1), ldN(cur, bc.a + 2)),
                   bmap[pc + 1], bmap[(size_t)((ptrdiff_t)pc + 1 + bc.c)], B.L);
    } else if (bc.op == OP_FORLOOP) {
      Inst *st = ldN(cur, bc.a + 2), *iv = f->emitEnd(cur, Op::FAdd, IT_F64, B.L, ldN(cur, bc.a), st);
      stN(cur, bc.a, iv);
      irEmitCondBr(f, cur, B.forCond(cur, iv, ldN(cur, bc.a + 1), st),
                   bmap[(size_t)((ptrdiff_t)pc + 1 + bc.c)], bmap[pc + 1], B.L);
    } else if (bc.op == OP_CALL) {
      const NumCallSite& cs = callAt.at((u32)pc);
      if (cs.anyCall) {
        flushNumRoots(cur);
        Inst* callee = ldA(cur, bc.a);
        if (bc.b == 0 && cs.retKind == RK_NUM) {
          stN(cur, bc.a, B.call(cur, H.callNum0, IT_F64, {vmArg, callee}));
        } else {
          for (u32 k = 0; k < bc.b; k++) {
            u8 ak = cs.argKinds[k];
            Inst* av = ak == RK_NUM    ? f->emitEnd(cur, Op::Bitcast, IT_W, B.L, ldN(cur, bc.a + 1u + k))
                       : ak == RK_TBL  ? ldT(cur, bc.a + 1u + k)
                       : ak == RK_BOOL ? f->emitEnd(cur, Op::Or, IT_W, B.L, B.cW(cur, (i64)TAG_BOOL), ldB(cur, bc.a + 1u + k))
                                       : ldA(cur, bc.a + 1u + k);
            B.st(cur, f->emitEnd(cur, Op::Add, IT_W, B.L, retBufSlot, B.cW(cur, (i64)k * 8)), av, TC_INT + 3);
          }
          CallIC* ic = &fn->callICs[(size_t)bc.c];
          if (cs.retKind == RK_NUM && !ic->hasMultArg)
            stN(cur, bc.a, B.call(cur, H.callNum, IT_F64, {vmArg, callee, retBufSlot, B.cW(cur, bc.b), B.cW(cur, (i64)(uintptr_t)ic)}));
          else {
            Inst* rv = B.call(cur, ic->hasMultArg ? H.callMult : H.call, IT_W,
                              {vmArg, callee, retBufSlot, B.cW(cur, bc.b), B.cW(cur, (i64)(uintptr_t)ic)});
            if (cs.retKind == RK_ANY)
              stA(cur, bc.a, rv);
          }
        }
      } else if (cs.intrinId >= 0) {
        emitIntrinOp(cur, bc.a, cs.intrinId, ldN(cur, bc.a + 1u),
                     (cs.intrinId == IN_MIN || cs.intrinId == IN_MAX) ? ldN(cur, bc.a + 2u) : nullptr);
      } else {
        LuaProto* ce = cs.calleeCl->proto;
        const NumInfo& ci = allInfo.at(ce);
        std::vector<Inst*> ca = {vmArg, B.cW(cur, (i64)(uintptr_t)cs.calleeCl)};
        for (u32 k = 0; k < ce->nparams; k++)
          ca.push_back(ci.paramKind[k] == RK_NUM ? ldN(cur, bc.a + 1u + k) : ldT(cur, bc.a + 1u + k));
        Inst* call = f->emitEnd(cur, Op::Call, IT_F64);
        call->imm = numIdx.at(ce);
        for (Inst* a : ca)
          addArg(call, a);
        stN(cur, bc.a, call);
      }
    } else if (bc.op == OP_RET) {
      if (bc.b == 0) {
        emitNumRet(cur, B.cF(cur, 0.0));
      } else if (bc.b == 1) {
        emitNumRet(cur, ldN(cur, bc.a));
      } else {
        for (u16 k = 0; k < bc.b; k++) {
          Inst* bv = f->emitEnd(cur, Op::Bitcast, IT_W, B.L, ldN(cur, bc.a + k));
          B.st(cur, f->emitEnd(cur, Op::Add, IT_W, B.L, retBufSlot, B.cW(cur, (i64)k * 8)), bv, TC_INT + 3);
        }
        B.call(cur, H.storeRets, IT_VOID, {vmArg, retBufSlot, B.cW(cur, bc.b)});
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

static void emitNumericWrapper(VM& vm, IRFunc* f, LuaProto* fn, LuaClosure* cl, const NumInfo& info,
                               const std::unordered_map<LuaProto*, NumInfo>& allInfo, u32 numIdx, const HostDecls& H) {
  IRBuilder B{f};
  Block *cur = f->newBlock(nullptr), *fb = f->newBlock(nullptr);
  Inst *vmA = B.arg(cur, 0, IT_W), *clA = B.arg(cur, 1, IT_W), *argsP = B.arg(cur, 2, IT_W), *nargs = B.arg(cur, 3, IT_W);
  f->emitEnd(fb, Op::Ret, IT_VOID, B.L, B.call(fb, H.callInterp, IT_W, {vmA, clA, argsP, nargs}));
  auto guard = [&](Inst* cond) { Block* nxt = f->newBlock(nullptr); irEmitCondBr(f, cur, cond, nxt, fb, B.L); cur = nxt; };

  // Guard no arithmetic metatables installed
  guard(f->emitEnd(cur, Op::Eq, IT_W, B.L, B.ld(cur, B.cW(cur, (i64)(uintptr_t)&vm.anyArithMeta), IT_W, TC_ANY, 1), B.cW(cur, 0)));
  if (info.needsSingleCl)
    guard(f->emitEnd(cur, Op::Eq, IT_W, B.L, clA, B.cW(cur, (i64)(uintptr_t)cl)));
  if (fn->nparams)
    guard(f->emitEnd(cur, Op::LeU, IT_W, B.L, B.cW(cur, fn->nparams), nargs));
  std::unordered_map<u32, u64> gg;
  for (auto& kv : allInfo)
    for (auto& g : kv.second.gGuards)
      gg[g.first] = g.second;
  for (auto& g : gg)
    guard(f->emitEnd(cur, Op::Eq, IT_W, B.L, B.ld(cur, B.cW(cur, (i64)(uintptr_t)&vm.globalVals[g.first]), IT_W, TC_INT + 3), B.cW(cur, (i64)g.second)));
  // Guard mutable numeric upvalues are currently numbers
  for (size_t u = 0; u < fn->upvalDescs.size(); u++) {
    if (fn->upvalDescs[u].mutated || fn->singleClosure != cl) {
      Inst* uvs = B.ld(cur, f->emitEnd(cur, Op::Add, IT_W, B.L, clA, B.cW(cur, (i64)offsetof(LuaClosure, upvals))), IT_W, TC_INT + 3);
      Inst* uv = B.ld(cur, f->emitEnd(cur, Op::Add, IT_W, B.L, uvs, B.cW(cur, (i64)u * 8)), IT_W, TC_INT + 3);
      Inst* loc = B.ld(cur, f->emitEnd(cur, Op::Add, IT_W, B.L, uv, B.cW(cur, (i64)offsetof(Upval, loc))), IT_W, TC_INT + 3);
      Inst* val = B.ld(cur, loc, IT_W, TC_INT + 3);
      guard(f->emitEnd(cur, Op::LtU, IT_W, B.L, val, B.cW(cur, (i64)TAG_NIL)));
    }
  }
  std::vector<Inst*> ca = {vmA, clA};
  for (u32 p = 0; p < fn->nparams; p++) {
    Inst* raw = B.ld(cur, f->emitEnd(cur, Op::Add, IT_W, B.L, argsP, B.cW(cur, (i64)p * 8)), IT_W, TC_INT + 3);
    if (info.paramKind[p] == RK_NUM) {
      guard(f->emitEnd(cur, Op::LtU, IT_W, B.L, raw, B.cW(cur, (i64)TAG_NIL)));
      ca.push_back(f->emitEnd(cur, Op::Bitcast, IT_F64, B.L, raw));
    } else {
      guard(f->emitEnd(cur, Op::Eq, IT_W, B.L, f->emitEnd(cur, Op::And, IT_W, B.L, raw, B.cW(cur, (i64)TAG_MASK)), B.cW(cur, (i64)TAG_TBL)));
      ca.push_back(raw);
    }
  }
  Inst* call = f->emitEnd(cur, Op::Call, IT_F64);
  call->imm = numIdx;
  for (Inst* a : ca)
    addArg(call, a);
  if (info.retIsVoid) {
    B.st(cur, B.cW(cur, (i64)(uintptr_t)&vm.nret), B.cW(cur, 0), TC_INT + 2, 4);
    f->emitEnd(cur, Op::Ret, IT_VOID, B.L, B.cW(cur, (i64)TAG_NIL));
  } else if (info.hasMultiRet) {
    f->emitEnd(cur, Op::Ret, IT_VOID, B.L, f->emitEnd(cur, Op::Bitcast, IT_W, B.L, call));
  } else {
    B.st(cur, B.cW(cur, (i64)(uintptr_t)&vm.nret), B.cW(cur, 1), TC_INT + 2, 4);
    f->emitEnd(cur, Op::Ret, IT_VOID, B.L, f->emitEnd(cur, Op::Bitcast, IT_W, B.L, call));
  }
}

// ── General Fast SSA Emitter (ICs, Batch Inlining, NaN-Box Fast Paths, GC) ─
struct BatchEntry {
  LuaProto* proto = nullptr;
  u32 fastIdx = 0;  // internal fast IRFunc index
  bool fixedArity = false;
};

// Compute live registers right before each PC for minimal GC shadow-root flushing.
static std::vector<std::vector<u32>> computeLiveRegs(const LuaProto* fn) {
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
  for (int it = 0, chg = 1; chg && it < 64; it++) {
    chg = 0;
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
      } else if (bc.op != OP_RET)
        addSucc(pc + 1);

      std::vector<u8> nin = nout;
      switch (bc.op) {
      case OP_LOADK:
      case OP_GETGLOBAL:
      case OP_GETUPVAL:
      case OP_NEWTABLE:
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
      case OP_MOD:
      case OP_POW:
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
      case OP_VARARG:
        if (bc.b != MULTRET)
          for (u32 k = 0; k < bc.b; k++)
            def(nin, bc.a + k);
        break;
      case OP_INTRIN:
        def(nin, bc.a);
        use(nin, bc.b);
        if (bc.c == IN_MIN || bc.c == IN_MAX)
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
        chg = 1;
      }
    }
  }
  // At a safepoint PC, live registers across the call are `out[pc]` (plus operands passed in,
  // which are also in `in[pc]`!). Flushing `in[pc]` keeps both operands AND post-call values rooted!
  std::vector<std::vector<u32>> res(nc);
  for (size_t pc = 0; pc < nc; pc++)
    for (u32 r = 0; r < n; r++)
      if (in[pc][r] || out[pc][r])
        res[pc].push_back(r);
  return res;
}

static void emitGeneralFunc(VM& vm, IRFunc* f, LuaProto* fn, bool fixedArity,
                            const std::unordered_map<LuaProto*, BatchEntry>& batchMap,
                            const std::unordered_map<LuaProto*, u32>& extJitSyms,
                            const HostDecls& H) {
  IRBuilder B{f};
  Block* entry = f->newBlock(nullptr);
  Inst* vmA = B.arg(entry, 0, IT_W);
  Inst* clA = B.arg(entry, 1, IT_W);
  Inst* argsP = fixedArity ? nullptr : B.arg(entry, 2, IT_W);
  Inst* nargs = fixedArity ? nullptr : B.arg(entry, 3, IT_W);

  u32 maxBuf = 4;
  bool hasSafepoint = false;
  for (const BC& bc : fn->code) {
    if (bc.op == OP_CALL) {
      if (bc.b > maxBuf)
        maxBuf = bc.b;
      u16 nw = fn->callICs[(size_t)bc.c].nwant;
      if (nw != MULTRET && nw > maxBuf)
        maxBuf = nw;
      hasSafepoint = true;
    } else if (bc.op == OP_NEWTABLE || bc.op == OP_NEWARR || bc.op == OP_CLOSURE ||
               bc.op == OP_TFORLOOP || bc.op == OP_CONCAT || bc.op == OP_SETLIST) {
      hasSafepoint = true;
    } else if (bc.op == OP_RET && bc.b != MULTRET && bc.b > maxBuf) {
      maxBuf = bc.b;
    } else if (bc.op == OP_RET && bc.b == MULTRET && (u32)bc.c > maxBuf) {
      maxBuf = (u32)bc.c;
    } else if (bc.op == OP_VARARG && bc.b != MULTRET && bc.b > maxBuf) {
      maxBuf = bc.b;
    } else if (bc.op == OP_TFORLOOP && (u32)(bc.b + 4) > maxBuf) {
      maxBuf = (u32)(bc.b + 4);
    }
  }
  Inst* callBuf = B.slot(entry, maxBuf * 8);
  Inst* cNil = B.cW(entry, (i64)TAG_NIL);

  // GC shadow frame (only if function can allocate or call)
  Inst *gcFrameSlot = nullptr, *rootBufSlot = nullptr, *savedGcPrev = nullptr;
  std::vector<std::vector<u32>> liveAt;
  if (hasSafepoint && fn->nregs > 0) {
    liveAt = computeLiveRegs(fn);
    gcFrameSlot = B.slot(entry, (u32)sizeof(GcFrame));
    rootBufSlot = B.slot(entry, fn->nregs * 8);
    Inst* gcTopAddr = B.cW(entry, (i64)(uintptr_t)&vm.gcTop);
    savedGcPrev = B.ld(entry, gcTopAddr, IT_W, TC_INT + 3);
    B.st(entry, f->emitEnd(entry, Op::Add, IT_W, B.L, gcFrameSlot, B.cW(entry, (i64)offsetof(GcFrame, prev))), savedGcPrev, TC_INT + 3);
    B.st(entry, f->emitEnd(entry, Op::Add, IT_W, B.L, gcFrameSlot, B.cW(entry, (i64)offsetof(GcFrame, roots))), rootBufSlot, TC_INT + 3);
    B.st(entry, f->emitEnd(entry, Op::Add, IT_W, B.L, gcFrameSlot, B.cW(entry, (i64)offsetof(GcFrame, nroots))), B.cW(entry, 0), TC_INT + 3);
    B.st(entry, gcTopAddr, gcFrameSlot, TC_INT + 3);
  }

  std::vector<Inst*> slots(fn->nregs);
  for (u32 r = 0; r < fn->nregs; r++) {
    slots[r] = B.slot(entry);
    B.st(entry, slots[r], cNil, TC_INT + 3);
  }
  Block* cur = entry;
  if (fixedArity) {
    for (u32 p = 0; p < fn->nparams; p++)
      B.st(cur, slots[p], B.arg(entry, 2 + p, IT_W), TC_INT + 3);
  } else {
    for (u32 p = 0; p < fn->nparams; p++) {
      Block *lb = f->newBlock(nullptr), *nb = f->newBlock(nullptr);
      irEmitCondBr(f, cur, f->emitEnd(cur, Op::LtU, IT_W, B.L, B.cW(cur, p), nargs), lb, nb, B.L);
      B.st(lb, slots[p], B.ld(lb, f->emitEnd(lb, Op::Add, IT_W, B.L, argsP, B.cW(lb, (i64)p * 8)), IT_W, TC_INT + 3), TC_INT + 3);
      irEmitBr(f, lb, nb, B.L);
      cur = nb;
    }
  }

  auto bmap = buildBlocks(f, fn->code);
  irEmitBr(f, cur, bmap[0], B.L);

  auto ld = [&](Block* b, u32 r) { return B.ld(b, slots[r], IT_W, TC_INT + 3); };
  auto st = [&](Block* b, u32 r, Inst* v) { B.st(b, slots[r], v, TC_INT + 3); };
  auto truthy = [&](Block* b, Inst* v) {
    return f->emitEnd(b, Op::And, IT_W, B.L, f->emitEnd(b, Op::Ne, IT_W, B.L, v, B.cW(b, (i64)TAG_NIL)),
                      f->emitEnd(b, Op::Ne, IT_W, B.L, v, B.cW(b, (i64)VAL_FALSE)));
  };
  auto flushRoots = [&](Block* b, size_t pc) {
    if (!gcFrameSlot)
      return;
    const auto& lr = liveAt[pc];
    for (size_t i = 0; i < lr.size(); i++)
      B.st(b, f->emitEnd(b, Op::Add, IT_W, B.L, rootBufSlot, B.cW(b, (i64)i * 8)), ld(b, lr[i]), TC_INT + 3);
    B.st(b, f->emitEnd(b, Op::Add, IT_W, B.L, gcFrameSlot, B.cW(b, (i64)offsetof(GcFrame, nroots))), B.cW(b, (i64)lr.size()), TC_INT + 3);
  };
  auto emitRetVal = [&](Block* b, Inst* val) {
    if (gcFrameSlot) {
      Inst* gcTopAddr = B.cW(b, (i64)(uintptr_t)&vm.gcTop);
      B.st(b, gcTopAddr, savedGcPrev, TC_INT + 3);
    }
    f->emitEnd(b, Op::Ret, IT_VOID, B.L, val);
  };

  auto emitGetFieldIC = [&](Block*& b, u32 objReg, PropIC* ic, u32 dstReg) {
    Inst* obj = ld(b, objReg);
    if (ic->mega || ic->count == 0) {
      st(b, dstReg, B.call(b, H.getField, IT_W, {vmA, obj, B.cW(b, (i64)(uintptr_t)ic)}));
      return;
    }
    Block *chk = f->newBlock(nullptr), *slow = f->newBlock(nullptr), *mrg = f->newBlock(nullptr);
    Inst* isT = f->emitEnd(b, Op::Eq, IT_W, B.L, f->emitEnd(b, Op::And, IT_W, B.L, obj, B.cW(b, (i64)TAG_MASK)), B.cW(b, (i64)TAG_TBL));
    irEmitCondBr(f, b, isT, chk, slow, B.L);
    Inst* tp = f->emitEnd(chk, Op::And, IT_W, B.L, obj, B.cW(chk, (i64)PAYLOAD));
    Inst* sid = B.ld(chk, f->emitEnd(chk, Op::Add, IT_W, B.L, tp, B.cW(chk, (i64)offsetof(TableHdr, shapeId))), IT_W, TC_INT + 2, 4);
    Inst* mt = B.ld(chk, f->emitEnd(chk, Op::Add, IT_W, B.L, tp, B.cW(chk, (i64)offsetof(TableHdr, metatable))), IT_W, TC_INT + 3);
    Block* curC = chk;
    for (u8 i = 0; i < ic->count; i++) {
      const PropICEntry& e = ic->entries[i];
      Block* hit = f->newBlock(nullptr);
      Block* miss = (i + 1 < ic->count) ? f->newBlock(nullptr) : slow;
      Inst* ok = f->emitEnd(curC, Op::And, IT_W, B.L,
                            f->emitEnd(curC, Op::Eq, IT_W, B.L, sid, B.cW(curC, (i64)e.shapeId)),
                            f->emitEnd(curC, Op::Eq, IT_W, B.L, mt, B.cW(curC, (i64)(uintptr_t)e.proto)));
      if (e.proto) {
        Inst* ep = B.ld(curC, B.cW(curC, (i64)(uintptr_t)&vm.protoEpoch), IT_W, TC_INT + 3);
        ok = f->emitEnd(curC, Op::And, IT_W, B.L, ok, f->emitEnd(curC, Op::Eq, IT_W, B.L, ep, B.cW(curC, (i64)e.epoch)));
      }
      irEmitCondBr(f, curC, ok, hit, miss, B.L);
      if (e.kind == PK_OWN) {
        Inst* sl = B.ld(hit, f->emitEnd(hit, Op::Add, IT_W, B.L, tp, B.cW(hit, (i64)offsetof(TableHdr, slots))), IT_W, TC_INT + 3);
        st(hit, dstReg, B.ld(hit, f->emitEnd(hit, Op::Add, IT_W, B.L, sl, B.cW(hit, (i64)e.slot * 8)), IT_W, TC_INT + 3));
      } else {
        st(hit, dstReg, B.cW(hit, (i64)e.cachedVal));
      }
      irEmitBr(f, hit, mrg, B.L);
      curC = miss;
    }
    st(slow, dstReg, B.call(slow, H.getField, IT_W, {vmA, obj, B.cW(slow, (i64)(uintptr_t)ic)}));
    irEmitBr(f, slow, mrg, B.L);
    b = mrg;
  };

  auto emitSetFieldIC = [&](Block*& b, u32 objReg, PropIC* ic, u32 valReg) {
    Inst *obj = ld(b, objReg), *val = ld(b, valReg);
    if (ic->mega || ic->count == 0) {
      B.call(b, H.setField, IT_VOID, {vmA, obj, B.cW(b, (i64)(uintptr_t)ic), val});
      return;
    }
    Block *chk = f->newBlock(nullptr), *slow = f->newBlock(nullptr), *mrg = f->newBlock(nullptr);
    Inst* isT = f->emitEnd(b, Op::Eq, IT_W, B.L, f->emitEnd(b, Op::And, IT_W, B.L, obj, B.cW(b, (i64)TAG_MASK)), B.cW(b, (i64)TAG_TBL));
    irEmitCondBr(f, b, isT, chk, slow, B.L);
    Inst* tp = f->emitEnd(chk, Op::And, IT_W, B.L, obj, B.cW(chk, (i64)PAYLOAD));
    Inst* sid = B.ld(chk, f->emitEnd(chk, Op::Add, IT_W, B.L, tp, B.cW(chk, (i64)offsetof(TableHdr, shapeId))), IT_W, TC_INT + 2, 4);
    Inst* mt = B.ld(chk, f->emitEnd(chk, Op::Add, IT_W, B.L, tp, B.cW(chk, (i64)offsetof(TableHdr, metatable))), IT_W, TC_INT + 3);
    Inst* fl = B.ld(chk, f->emitEnd(chk, Op::Add, IT_W, B.L, tp, B.cW(chk, (i64)offsetof(TableHdr, flags))), IT_W, TC_INT + 2, 4);
    Inst* notProto = f->emitEnd(chk, Op::Eq, IT_W, B.L, f->emitEnd(chk, Op::And, IT_W, B.L, fl, B.cW(chk, (i64)TF_PROTO)), B.cW(chk, 0));
    Block* chk2 = f->newBlock(nullptr);
    irEmitCondBr(f, chk, notProto, chk2, slow, B.L);
    Block* curC = chk2;
    for (u8 i = 0; i < ic->count; i++) {
      const PropICEntry& e = ic->entries[i];
      if (e.kind != PK_OWN)
        continue;
      Block* hit = f->newBlock(nullptr);
      Block* miss = (i + 1 < ic->count) ? f->newBlock(nullptr) : slow;
      Inst* ok = f->emitEnd(curC, Op::And, IT_W, B.L,
                            f->emitEnd(curC, Op::Eq, IT_W, B.L, sid, B.cW(curC, (i64)e.shapeId)),
                            f->emitEnd(curC, Op::Eq, IT_W, B.L, mt, B.cW(curC, (i64)(uintptr_t)e.proto)));
      if (e.proto) {
        Inst* ep = B.ld(curC, B.cW(curC, (i64)(uintptr_t)&vm.protoEpoch), IT_W, TC_INT + 3);
        ok = f->emitEnd(curC, Op::And, IT_W, B.L, ok, f->emitEnd(curC, Op::Eq, IT_W, B.L, ep, B.cW(curC, (i64)e.epoch)));
      }
      irEmitCondBr(f, curC, ok, hit, miss, B.L);
      Inst* sl = B.ld(hit, f->emitEnd(hit, Op::Add, IT_W, B.L, tp, B.cW(hit, (i64)offsetof(TableHdr, slots))), IT_W, TC_INT + 3);
      B.st(hit, f->emitEnd(hit, Op::Add, IT_W, B.L, sl, B.cW(hit, (i64)e.slot * 8)), val, TC_INT + 3);
      irEmitBr(f, hit, mrg, B.L);
      curC = miss;
    }
    if (curC != slow)
      irEmitBr(f, curC, slow, B.L);
    B.call(slow, H.setField, IT_VOID, {vmA, obj, B.cW(slow, (i64)(uintptr_t)ic), val});
    irEmitBr(f, slow, mrg, B.L);
    b = mrg;
  };

  auto emitGetElem = [&](Block*& b, size_t pc, u32 tReg, bool constIdx, i32 cKey, u32 kReg, u32 dstReg) {
    ElemIC* eic = (pc < fn->elemICs.size()) ? &fn->elemICs[pc] : nullptr;
    Inst* tv = ld(b, tReg);
    Inst* kv = constIdx ? B.cW(b, (i64)valNum((double)cKey)) : ld(b, kReg);
    Block *chk = f->newBlock(nullptr), *slow = f->newBlock(nullptr), *mrg = f->newBlock(nullptr);
    Inst* i0 = nullptr;
    if (constIdx) {
      Inst* isT = f->emitEnd(b, Op::Eq, IT_W, B.L, f->emitEnd(b, Op::And, IT_W, B.L, tv, B.cW(b, (i64)TAG_MASK)), B.cW(b, (i64)TAG_TBL));
      irEmitCondBr(f, b, isT, chk, slow, B.L);
      i0 = B.cW(chk, (i64)(cKey - 1));
    } else {
      Inst* ok1 = f->emitEnd(b, Op::And, IT_W, B.L,
                             f->emitEnd(b, Op::Eq, IT_W, B.L, f->emitEnd(b, Op::And, IT_W, B.L, tv, B.cW(b, (i64)TAG_MASK)), B.cW(b, (i64)TAG_TBL)),
                             f->emitEnd(b, Op::LtU, IT_W, B.L, kv, B.cW(b, (i64)TAG_NIL)));
      Block* kchk = f->newBlock(nullptr);
      irEmitCondBr(f, b, ok1, kchk, slow, B.L);
      Inst* kf = f->emitEnd(kchk, Op::Bitcast, IT_F64, B.L, kv);
      Inst* ki = f->emitEnd(kchk, Op::FToI, IT_W, B.L, kf);
      ki->sign = true;
      Inst* kb = f->emitEnd(kchk, Op::IToF, IT_F64, B.L, ki);
      kb->sign = true;
      irEmitCondBr(f, kchk, f->emitEnd(kchk, Op::FEq, IT_W, B.L, kb, kf), chk, slow, B.L);
      i0 = f->emitEnd(chk, Op::Sub, IT_W, B.L, ki, B.cW(chk, 1));
    }
    Inst* tp = f->emitEnd(chk, Op::And, IT_W, B.L, tv, B.cW(chk, (i64)PAYLOAD));
    Inst* fl = B.ld(chk, f->emitEnd(chk, Op::Add, IT_W, B.L, tp, B.cW(chk, (i64)offsetof(TableHdr, flags))), IT_W, TC_INT + 2, 4);
    Inst* noMeta = f->emitEnd(chk, Op::Eq, IT_W, B.L, f->emitEnd(chk, Op::And, IT_W, B.L, fl, B.cW(chk, (i64)TF_HAS_META)), B.cW(chk, 0));
    Block* chkArr = f->newBlock(nullptr);
    irEmitCondBr(f, chk, noMeta, chkArr, slow, B.L);
    Inst* isNumMode = f->emitEnd(chkArr, Op::Ne, IT_W, B.L, f->emitEnd(chkArr, Op::And, IT_W, B.L, fl, B.cW(chkArr, (i64)TF_NUM_MODE)), B.cW(chkArr, 0));
    Block *numBB = f->newBlock(nullptr), *boxBB = f->newBlock(nullptr);
    irEmitCondBr(f, chkArr, isNumMode, numBB, boxBB, B.L);
    // numArr path
    Inst* np = B.ld(numBB, f->emitEnd(numBB, Op::Add, IT_W, B.L, tp, B.cW(numBB, (i64)offsetof(TableHdr, numArr))), IT_W, TC_INT + 3);
    Inst* nl = B.ld(numBB, f->emitEnd(numBB, Op::Add, IT_W, B.L, tp, B.cW(numBB, (i64)offsetof(TableHdr, numLen))), IT_W, TC_INT + 3);
    Block* numHit = f->newBlock(nullptr);
    irEmitCondBr(f, numBB, f->emitEnd(numBB, Op::LtU, IT_W, B.L, i0, nl), numHit, slow, B.L);
    st(numHit, dstReg, B.ld(numHit, f->emitEnd(numHit, Op::Add, IT_W, B.L, np, f->emitEnd(numHit, Op::Shl, IT_W, B.L, i0, B.cW(numHit, 3))), IT_W, TC_INT + 3));
    irEmitBr(f, numHit, mrg, B.L);
    // boxArr path (with inline nil-on-OOB when extra == nullptr — crucial for ItemCheck leaf nodes!)
    Inst* bp = B.ld(boxBB, f->emitEnd(boxBB, Op::Add, IT_W, B.L, tp, B.cW(boxBB, (i64)offsetof(TableHdr, boxArr))), IT_W, TC_INT + 3);
    Inst* bl = B.ld(boxBB, f->emitEnd(boxBB, Op::Add, IT_W, B.L, tp, B.cW(boxBB, (i64)offsetof(TableHdr, boxLen))), IT_W, TC_INT + 3);
    Block *boxHit = f->newBlock(nullptr), *boxOob = f->newBlock(nullptr), *boxNil = f->newBlock(nullptr);
    irEmitCondBr(f, boxBB, f->emitEnd(boxBB, Op::And, IT_W, B.L, f->emitEnd(boxBB, Op::Ne, IT_W, B.L, bp, B.cW(boxBB, 0)), f->emitEnd(boxBB, Op::LtU, IT_W, B.L, i0, bl)), boxHit, boxOob, B.L);
    st(boxHit, dstReg, B.ld(boxHit, f->emitEnd(boxHit, Op::Add, IT_W, B.L, bp, f->emitEnd(boxHit, Op::Shl, IT_W, B.L, i0, B.cW(boxHit, 3))), IT_W, TC_INT + 3));
    irEmitBr(f, boxHit, mrg, B.L);
    Inst* ex = B.ld(boxOob, f->emitEnd(boxOob, Op::Add, IT_W, B.L, tp, B.cW(boxOob, (i64)offsetof(TableHdr, extra))), IT_W, TC_INT + 3);
    irEmitCondBr(f, boxOob, f->emitEnd(boxOob, Op::Eq, IT_W, B.L, ex, B.cW(boxOob, 0)), boxNil, slow, B.L);
    st(boxNil, dstReg, B.cW(boxNil, (i64)TAG_NIL));
    irEmitBr(f, boxNil, mrg, B.L);
    // Slow path
    st(slow, dstReg, B.call(slow, H.getTbl, IT_W, {vmA, tv, kv, B.cW(slow, (i64)(uintptr_t)eic)}));
    irEmitBr(f, slow, mrg, B.L);
    b = mrg;
  };

  auto emitSetElem = [&](Block*& b, size_t pc, u32 tReg, bool constIdx, i32 cKey, u32 kReg, u32 vReg) {
    ElemIC* eic = (pc < fn->elemICs.size()) ? &fn->elemICs[pc] : nullptr;
    Inst *tv = ld(b, tReg), *vv = ld(b, vReg);
    Inst* kv = constIdx ? B.cW(b, (i64)valNum((double)cKey)) : ld(b, kReg);
    Block *chk = f->newBlock(nullptr), *slow = f->newBlock(nullptr), *mrg = f->newBlock(nullptr);
    Inst* i0 = nullptr;
    if (constIdx) {
      Inst* isT = f->emitEnd(b, Op::Eq, IT_W, B.L, f->emitEnd(b, Op::And, IT_W, B.L, tv, B.cW(b, (i64)TAG_MASK)), B.cW(b, (i64)TAG_TBL));
      irEmitCondBr(f, b, isT, chk, slow, B.L);
      i0 = B.cW(chk, (i64)(cKey - 1));
    } else {
      Inst* ok1 = f->emitEnd(b, Op::And, IT_W, B.L,
                             f->emitEnd(b, Op::Eq, IT_W, B.L, f->emitEnd(b, Op::And, IT_W, B.L, tv, B.cW(b, (i64)TAG_MASK)), B.cW(b, (i64)TAG_TBL)),
                             f->emitEnd(b, Op::LtU, IT_W, B.L, kv, B.cW(b, (i64)TAG_NIL)));
      Block* kchk = f->newBlock(nullptr);
      irEmitCondBr(f, b, ok1, kchk, slow, B.L);
      Inst* kf = f->emitEnd(kchk, Op::Bitcast, IT_F64, B.L, kv);
      Inst* ki = f->emitEnd(kchk, Op::FToI, IT_W, B.L, kf);
      ki->sign = true;
      Inst* kb = f->emitEnd(kchk, Op::IToF, IT_F64, B.L, ki);
      kb->sign = true;
      irEmitCondBr(f, kchk, f->emitEnd(kchk, Op::FEq, IT_W, B.L, kb, kf), chk, slow, B.L);
      i0 = f->emitEnd(chk, Op::Sub, IT_W, B.L, ki, B.cW(chk, 1));
    }
    Inst* tp = f->emitEnd(chk, Op::And, IT_W, B.L, tv, B.cW(chk, (i64)PAYLOAD));
    Inst* fl = B.ld(chk, f->emitEnd(chk, Op::Add, IT_W, B.L, tp, B.cW(chk, (i64)offsetof(TableHdr, flags))), IT_W, TC_INT + 2, 4);
    Inst* noMetaProto = f->emitEnd(chk, Op::Eq, IT_W, B.L, f->emitEnd(chk, Op::And, IT_W, B.L, fl, B.cW(chk, (i64)(TF_HAS_META | TF_PROTO))), B.cW(chk, 0));
    Block* chkArr = f->newBlock(nullptr);
    irEmitCondBr(f, chk, noMetaProto, chkArr, slow, B.L);
    Inst* isNumMode = f->emitEnd(chkArr, Op::Ne, IT_W, B.L, f->emitEnd(chkArr, Op::And, IT_W, B.L, fl, B.cW(chkArr, (i64)TF_NUM_MODE)), B.cW(chkArr, 0));
    Block *numBB = f->newBlock(nullptr), *boxBB = f->newBlock(nullptr);
    irEmitCondBr(f, chkArr, isNumMode, numBB, boxBB, B.L);
    // numArr store (in-bounds and value is numeric)
    Inst* np = B.ld(numBB, f->emitEnd(numBB, Op::Add, IT_W, B.L, tp, B.cW(numBB, (i64)offsetof(TableHdr, numArr))), IT_W, TC_INT + 3);
    Inst* nl = B.ld(numBB, f->emitEnd(numBB, Op::Add, IT_W, B.L, tp, B.cW(numBB, (i64)offsetof(TableHdr, numLen))), IT_W, TC_INT + 3);
    Inst* okN = f->emitEnd(numBB, Op::And, IT_W, B.L, f->emitEnd(numBB, Op::LtU, IT_W, B.L, i0, nl), f->emitEnd(numBB, Op::LtU, IT_W, B.L, vv, B.cW(numBB, (i64)TAG_NIL)));
    Block* numHit = f->newBlock(nullptr);
    irEmitCondBr(f, numBB, okN, numHit, slow, B.L);
    B.st(numHit, f->emitEnd(numHit, Op::Add, IT_W, B.L, np, f->emitEnd(numHit, Op::Shl, IT_W, B.L, i0, B.cW(numHit, 3))), vv, TC_INT + 3);
    irEmitBr(f, numHit, mrg, B.L);
    // boxArr store (in-bounds OR 1-element append within cap!)
    Inst* bp = B.ld(boxBB, f->emitEnd(boxBB, Op::Add, IT_W, B.L, tp, B.cW(boxBB, (i64)offsetof(TableHdr, boxArr))), IT_W, TC_INT + 3);
    Inst* bl = B.ld(boxBB, f->emitEnd(boxBB, Op::Add, IT_W, B.L, tp, B.cW(boxBB, (i64)offsetof(TableHdr, boxLen))), IT_W, TC_INT + 3);
    Block *boxHit = f->newBlock(nullptr), *boxAppChk = f->newBlock(nullptr), *boxApp = f->newBlock(nullptr);
    irEmitCondBr(f, boxBB, f->emitEnd(boxBB, Op::And, IT_W, B.L, f->emitEnd(boxBB, Op::Ne, IT_W, B.L, bp, B.cW(boxBB, 0)), f->emitEnd(boxBB, Op::LtU, IT_W, B.L, i0, bl)), boxHit, boxAppChk, B.L);
    B.st(boxHit, f->emitEnd(boxHit, Op::Add, IT_W, B.L, bp, f->emitEnd(boxHit, Op::Shl, IT_W, B.L, i0, B.cW(boxHit, 3))), vv, TC_INT + 3);
    irEmitBr(f, boxHit, mrg, B.L);
    Inst* bcCap = B.ld(boxAppChk, f->emitEnd(boxAppChk, Op::Add, IT_W, B.L, tp, B.cW(boxAppChk, (i64)offsetof(TableHdr, boxCap))), IT_W, TC_INT + 3);
    Inst* ex = B.ld(boxAppChk, f->emitEnd(boxAppChk, Op::Add, IT_W, B.L, tp, B.cW(boxAppChk, (i64)offsetof(TableHdr, extra))), IT_W, TC_INT + 3);
    Inst* okApp = f->emitEnd(boxAppChk, Op::And, IT_W, B.L,
                             f->emitEnd(boxAppChk, Op::And, IT_W, B.L, f->emitEnd(boxAppChk, Op::Eq, IT_W, B.L, i0, bl), f->emitEnd(boxAppChk, Op::LtS, IT_W, B.L, bl, bcCap)),
                             f->emitEnd(boxAppChk, Op::Eq, IT_W, B.L, ex, B.cW(boxAppChk, 0)));
    irEmitCondBr(f, boxAppChk, okApp, boxApp, slow, B.L);
    B.st(boxApp, f->emitEnd(boxApp, Op::Add, IT_W, B.L, bp, f->emitEnd(boxApp, Op::Shl, IT_W, B.L, i0, B.cW(boxApp, 3))), vv, TC_INT + 3);
    B.st(boxApp, f->emitEnd(boxApp, Op::Add, IT_W, B.L, tp, B.cW(boxApp, (i64)offsetof(TableHdr, boxLen))), f->emitEnd(boxApp, Op::Add, IT_W, B.L, bl, B.cW(boxApp, 1)), TC_INT + 3);
    irEmitBr(f, boxApp, mrg, B.L);
    // Slow path
    B.call(slow, H.setTbl, IT_VOID, {vmA, tv, kv, vv, B.cW(slow, (i64)(uintptr_t)eic)});
    irEmitBr(f, slow, mrg, B.L);
    b = mrg;
  };

  cur = bmap[0];
  for (size_t pc = 0; pc < fn->code.size(); pc++) {
    if (pc > 0 && bmap[pc]) {
      if (!cur->term())
        irEmitBr(f, cur, bmap[pc], B.L);
      cur = bmap[pc];
    }
    if (cur->term())
      continue;
    const BC& bc = fn->code[pc];
    switch (bc.op) {
    case OP_LOADK:
      st(cur, bc.a, B.cW(cur, (i64)fn->consts[bc.b]));
      break;
    case OP_MOVE:
      st(cur, bc.a, ld(cur, bc.b));
      break;
    case OP_GETGLOBAL:
      st(cur, bc.a, B.ld(cur, B.cW(cur, (i64)(uintptr_t)&vm.globalVals[bc.b]), IT_W, TC_INT + 3));
      break;
    case OP_SETGLOBAL:
      B.st(cur, B.cW(cur, (i64)(uintptr_t)&vm.globalVals[bc.b]), ld(cur, bc.a), TC_INT + 3);
      break;
    case OP_GETUPVAL: {
      const UpvalDesc& ud = fn->upvalDescs[bc.b];
      if (!ud.mutated && fn->singleClosure) {
        st(cur, bc.a, B.cW(cur, (i64)*fn->singleClosure->upvals[bc.b]->loc));
      } else {
        Inst* uvs = B.ld(cur, f->emitEnd(cur, Op::Add, IT_W, B.L, clA, B.cW(cur, (i64)offsetof(LuaClosure, upvals))), IT_W, TC_INT + 3);
        Inst* uv = B.ld(cur, f->emitEnd(cur, Op::Add, IT_W, B.L, uvs, B.cW(cur, (i64)bc.b * 8)), IT_W, TC_INT + 3);
        Inst* loc = B.ld(cur, f->emitEnd(cur, Op::Add, IT_W, B.L, uv, B.cW(cur, (i64)offsetof(Upval, loc))), IT_W, TC_INT + 3);
        st(cur, bc.a, B.ld(cur, loc, IT_W, TC_INT + 3));
      }
      break;
    }
    case OP_SETUPVAL: {
      Inst* uvs = B.ld(cur, f->emitEnd(cur, Op::Add, IT_W, B.L, clA, B.cW(cur, (i64)offsetof(LuaClosure, upvals))), IT_W, TC_INT + 3);
      Inst* uv = B.ld(cur, f->emitEnd(cur, Op::Add, IT_W, B.L, uvs, B.cW(cur, (i64)bc.b * 8)), IT_W, TC_INT + 3);
      Inst* loc = B.ld(cur, f->emitEnd(cur, Op::Add, IT_W, B.L, uv, B.cW(cur, (i64)offsetof(Upval, loc))), IT_W, TC_INT + 3);
      B.st(cur, loc, ld(cur, bc.a), TC_INT + 3);
      break;
    }
    case OP_CLOSE:
      break;
    case OP_CLOSURE: {
      flushRoots(cur, pc);
      LuaProto* sub = fn->subProtos[bc.b];
      st(cur, bc.a, B.call(cur, H.closure, IT_W, {vmA, clA, B.cW(cur, (i64)(uintptr_t)sub)}));
      break;
    }
    case OP_NEWTABLE:
      flushRoots(cur, pc);
      st(cur, bc.a, B.call(cur, H.newTbl, IT_W, {vmA}));
      break;
    case OP_NEWARR: {
      flushRoots(cur, pc);
      u32 cnt = bc.b, src = (u32)bc.c;
      if (cnt == 1)
        st(cur, bc.a, B.call(cur, H.newArr1, IT_W, {vmA, ld(cur, src)}));
      else if (cnt == 3)
        st(cur, bc.a, B.call(cur, H.newArr3, IT_W, {vmA, ld(cur, src), ld(cur, src + 1), ld(cur, src + 2)}));
      else {
        for (u32 k = 0; k < cnt; k++)
          B.st(cur, f->emitEnd(cur, Op::Add, IT_W, B.L, callBuf, B.cW(cur, (i64)k * 8)), ld(cur, src + k), TC_INT + 3);
        st(cur, bc.a, B.call(cur, H.newArrN, IT_W, {vmA, callBuf, B.cW(cur, cnt)}));
      }
      break;
    }
    case OP_GETTABLE:
      emitGetElem(cur, pc, bc.b, false, 0, (u32)bc.c, bc.a);
      break;
    case OP_GETI:
      emitGetElem(cur, pc, bc.b, true, bc.c, 0, bc.a);
      break;
    case OP_SETTABLE:
      emitSetElem(cur, pc, bc.a, false, 0, bc.b, (u32)bc.c);
      break;
    case OP_SETI:
      emitSetElem(cur, pc, bc.a, true, (i32)bc.b, 0, (u32)bc.c);
      break;
    case OP_GETFIELD:
      emitGetFieldIC(cur, bc.b, &fn->propICs[(size_t)bc.c], bc.a);
      break;
    case OP_SETFIELD:
      emitSetFieldIC(cur, bc.a, &fn->propICs[bc.b], (u32)bc.c);
      break;
    case OP_SELF:
      st(cur, bc.a + 1u, ld(cur, bc.b));
      emitGetFieldIC(cur, bc.b, &fn->propICs[(size_t)bc.c], bc.a);
      break;
    case OP_SETLIST:
      flushRoots(cur, pc);
      B.call(cur, H.setList, IT_VOID, {vmA, ld(cur, bc.a), B.cW(cur, bc.b)});
      break;
    case OP_LEN:
      st(cur, bc.a, B.call(cur, H.len, IT_W, {vmA, ld(cur, bc.b)}));
      break;
    case OP_ADD:
    case OP_SUB:
    case OP_MUL:
    case OP_DIV:
    case OP_MOD:
    case OP_POW: {
      Inst *x = ld(cur, bc.b), *y = ld(cur, (u32)bc.c), *tag = B.cW(cur, (i64)TAG_NIL);
      Inst* ok = f->emitEnd(cur, Op::And, IT_W, B.L, f->emitEnd(cur, Op::LtU, IT_W, B.L, x, tag), f->emitEnd(cur, Op::LtU, IT_W, B.L, y, tag));
      Block *fast = f->newBlock(nullptr), *slow = f->newBlock(nullptr), *mrg = f->newBlock(nullptr);
      irEmitCondBr(f, cur, ok, fast, slow, B.L);
      Inst *fx = f->emitEnd(fast, Op::Bitcast, IT_F64, B.L, x), *fy = f->emitEnd(fast, Op::Bitcast, IT_F64, B.L, y);
      Inst* fr = nullptr;
      if (bc.op == OP_MOD) {
        Inst* q = f->emitEnd(fast, Op::FRound, IT_F64, B.L, f->emitEnd(fast, Op::FDiv, IT_F64, B.L, fx, fy));
        q->imm = FR_FLOOR;
        fr = f->emitEnd(fast, Op::FSub, IT_F64, B.L, fx, f->emitEnd(fast, Op::FMul, IT_F64, B.L, q, fy));
      } else if (bc.op == OP_POW) {
        fr = B.call(fast, H.pow, IT_F64, {fx, fy});
      } else {
        Op fop = bc.op == OP_ADD ? Op::FAdd : bc.op == OP_SUB ? Op::FSub
                                          : bc.op == OP_MUL   ? Op::FMul
                                                              : Op::FDiv;
        fr = f->emitEnd(fast, fop, IT_F64, B.L, fx, fy);
      }
      st(fast, bc.a, f->emitEnd(fast, Op::Bitcast, IT_W, B.L, fr));
      irEmitBr(f, fast, mrg, B.L);
      st(slow, bc.a, B.call(slow, H.arith, IT_W, {vmA, B.cW(slow, bc.op), x, y}));
      irEmitBr(f, slow, mrg, B.L);
      cur = mrg;
      break;
    }
    case OP_CONCAT:
      flushRoots(cur, pc);
      st(cur, bc.a, B.call(cur, H.concat, IT_W, {vmA, ld(cur, bc.b), ld(cur, (u32)bc.c)}));
      break;
    case OP_NEG: {
      Inst* x = ld(cur, bc.b);
      Block *fast = f->newBlock(nullptr), *slow = f->newBlock(nullptr), *mrg = f->newBlock(nullptr);
      irEmitCondBr(f, cur, f->emitEnd(cur, Op::LtU, IT_W, B.L, x, B.cW(cur, (i64)TAG_NIL)), fast, slow, B.L);
      st(fast, bc.a, f->emitEnd(fast, Op::Bitcast, IT_W, B.L, f->emitEnd(fast, Op::FNeg, IT_F64, B.L, f->emitEnd(fast, Op::Bitcast, IT_F64, B.L, x))));
      irEmitBr(f, fast, mrg, B.L);
      st(slow, bc.a, B.call(slow, H.neg, IT_W, {vmA, x}));
      irEmitBr(f, slow, mrg, B.L);
      cur = mrg;
      break;
    }
    case OP_NOT:
      st(cur, bc.a, f->emitEnd(cur, Op::Or, IT_W, B.L, B.cW(cur, (i64)TAG_BOOL), f->emitEnd(cur, Op::Eq, IT_W, B.L, truthy(cur, ld(cur, bc.b)), B.cW(cur, 0))));
      break;
    case OP_EQ:
    case OP_NE: {
      Inst *x = ld(cur, bc.b), *y = ld(cur, (u32)bc.c), *tag = B.cW(cur, (i64)TAG_NIL);
      Inst* bothNum = f->emitEnd(cur, Op::And, IT_W, B.L, f->emitEnd(cur, Op::LtU, IT_W, B.L, x, tag), f->emitEnd(cur, Op::LtU, IT_W, B.L, y, tag));
      Block *fnum = f->newBlock(nullptr), *other = f->newBlock(nullptr), *slow = f->newBlock(nullptr), *mrg = f->newBlock(nullptr);
      irEmitCondBr(f, cur, bothNum, fnum, other, B.L);
      Inst* fc = f->emitEnd(fnum, bc.op == OP_EQ ? Op::FEq : Op::FNe, IT_W, B.L,
                            f->emitEnd(fnum, Op::Bitcast, IT_F64, B.L, x), f->emitEnd(fnum, Op::Bitcast, IT_F64, B.L, y));
      st(fnum, bc.a, f->emitEnd(fnum, Op::Or, IT_W, B.L, B.cW(fnum, (i64)TAG_BOOL), fc));
      irEmitBr(f, fnum, mrg, B.L);
      // Non-numeric fast path: if x == y or not both tables, direct bit compare!
      Inst* same = f->emitEnd(other, Op::Eq, IT_W, B.L, x, y);
      Inst* bothTbl = f->emitEnd(other, Op::And, IT_W, B.L,
                                 f->emitEnd(other, Op::Eq, IT_W, B.L, f->emitEnd(other, Op::And, IT_W, B.L, x, B.cW(other, (i64)TAG_MASK)), B.cW(other, (i64)TAG_TBL)),
                                 f->emitEnd(other, Op::Eq, IT_W, B.L, f->emitEnd(other, Op::And, IT_W, B.L, y, B.cW(other, (i64)TAG_MASK)), B.cW(other, (i64)TAG_TBL)));
      Inst* needSlow = f->emitEnd(other, Op::And, IT_W, B.L, f->emitEnd(other, Op::Eq, IT_W, B.L, same, B.cW(other, 0)), bothTbl);
      Block* fastOther = f->newBlock(nullptr);
      irEmitCondBr(f, other, needSlow, slow, fastOther, B.L);
      Inst* oc = bc.op == OP_EQ ? same : f->emitEnd(fastOther, Op::Eq, IT_W, B.L, same, B.cW(fastOther, 0));
      st(fastOther, bc.a, f->emitEnd(fastOther, Op::Or, IT_W, B.L, B.cW(fastOther, (i64)TAG_BOOL), oc));
      irEmitBr(f, fastOther, mrg, B.L);
      st(slow, bc.a, B.call(slow, H.cmp, IT_W, {vmA, B.cW(slow, bc.op), x, y}));
      irEmitBr(f, slow, mrg, B.L);
      cur = mrg;
      break;
    }
    case OP_LT:
    case OP_LE: {
      Inst *x = ld(cur, bc.b), *y = ld(cur, (u32)bc.c), *tag = B.cW(cur, (i64)TAG_NIL);
      Inst* bothNum = f->emitEnd(cur, Op::And, IT_W, B.L, f->emitEnd(cur, Op::LtU, IT_W, B.L, x, tag), f->emitEnd(cur, Op::LtU, IT_W, B.L, y, tag));
      Block *fast = f->newBlock(nullptr), *slow = f->newBlock(nullptr), *mrg = f->newBlock(nullptr);
      irEmitCondBr(f, cur, bothNum, fast, slow, B.L);
      Inst* fc = f->emitEnd(fast, bc.op == OP_LT ? Op::FLt : Op::FLe, IT_W, B.L,
                            f->emitEnd(fast, Op::Bitcast, IT_F64, B.L, x), f->emitEnd(fast, Op::Bitcast, IT_F64, B.L, y));
      st(fast, bc.a, f->emitEnd(fast, Op::Or, IT_W, B.L, B.cW(fast, (i64)TAG_BOOL), fc));
      irEmitBr(f, fast, mrg, B.L);
      st(slow, bc.a, B.call(slow, H.cmp, IT_W, {vmA, B.cW(slow, bc.op), x, y}));
      irEmitBr(f, slow, mrg, B.L);
      cur = mrg;
      break;
    }
    case OP_JMP:
      irEmitBr(f, cur, bmap[(size_t)((ptrdiff_t)pc + 1 + bc.c)], B.L);
      break;
    case OP_JMPF:
    case OP_JMPT: {
      Block *t = bmap[(size_t)((ptrdiff_t)pc + 1 + bc.c)], *fl = bmap[pc + 1];
      irEmitCondBr(f, cur, truthy(cur, ld(cur, bc.a)), bc.op == OP_JMPT ? t : fl, bc.op == OP_JMPT ? fl : t, B.L);
      break;
    }
    case OP_FORPREP: {
      Inst *v0 = ld(cur, bc.a), *v1 = ld(cur, bc.a + 1u), *v2 = ld(cur, bc.a + 2u), *tag = B.cW(cur, (i64)TAG_NIL);
      Inst* ok = f->emitEnd(cur, Op::And, IT_W, B.L,
                            f->emitEnd(cur, Op::And, IT_W, B.L, f->emitEnd(cur, Op::LtU, IT_W, B.L, v0, tag), f->emitEnd(cur, Op::LtU, IT_W, B.L, v1, tag)),
                            f->emitEnd(cur, Op::LtU, IT_W, B.L, v2, tag));
      Block *slow = f->newBlock(nullptr), *go = f->newBlock(nullptr);
      irEmitCondBr(f, cur, ok, go, slow, B.L);
      B.st(slow, callBuf, v0, TC_INT + 3);
      B.st(slow, f->emitEnd(slow, Op::Add, IT_W, B.L, callBuf, B.cW(slow, 8)), v1, TC_INT + 3);
      B.st(slow, f->emitEnd(slow, Op::Add, IT_W, B.L, callBuf, B.cW(slow, 16)), v2, TC_INT + 3);
      B.call(slow, H.forPrepCheck, IT_VOID, {vmA, callBuf});
      st(slow, bc.a, B.ld(slow, callBuf, IT_W, TC_INT + 3));
      st(slow, bc.a + 1u, B.ld(slow, f->emitEnd(slow, Op::Add, IT_W, B.L, callBuf, B.cW(slow, 8)), IT_W, TC_INT + 3));
      st(slow, bc.a + 2u, B.ld(slow, f->emitEnd(slow, Op::Add, IT_W, B.L, callBuf, B.cW(slow, 16)), IT_W, TC_INT + 3));
      irEmitBr(f, slow, go, B.L);
      Inst *iv = f->emitEnd(go, Op::Bitcast, IT_F64, B.L, ld(go, bc.a)),
           *lim = f->emitEnd(go, Op::Bitcast, IT_F64, B.L, ld(go, bc.a + 1u)),
           *step = f->emitEnd(go, Op::Bitcast, IT_F64, B.L, ld(go, bc.a + 2u));
      irEmitCondBr(f, go, B.forCond(go, iv, lim, step), bmap[pc + 1], bmap[(size_t)((ptrdiff_t)pc + 1 + bc.c)], B.L);
      cur = go;
      break;
    }
    case OP_FORLOOP: {
      Inst *iv = f->emitEnd(cur, Op::Bitcast, IT_F64, B.L, ld(cur, bc.a)),
           *lim = f->emitEnd(cur, Op::Bitcast, IT_F64, B.L, ld(cur, bc.a + 1u)),
           *step = f->emitEnd(cur, Op::Bitcast, IT_F64, B.L, ld(cur, bc.a + 2u));
      iv = f->emitEnd(cur, Op::FAdd, IT_F64, B.L, iv, step);
      st(cur, bc.a, f->emitEnd(cur, Op::Bitcast, IT_W, B.L, iv));
      irEmitCondBr(f, cur, B.forCond(cur, iv, lim, step), bmap[(size_t)((ptrdiff_t)pc + 1 + bc.c)], bmap[pc + 1], B.L);
      break;
    }
    case OP_TFORLOOP: {
      flushRoots(cur, pc);
      for (u32 k = 0; k < 3; k++)
        B.st(cur, f->emitEnd(cur, Op::Add, IT_W, B.L, callBuf, B.cW(cur, (i64)k * 8)), ld(cur, bc.a + k), TC_INT + 3);
      Inst* cont = B.call(cur, H.tforLoop, IT_W, {vmA, callBuf, B.cW(cur, bc.b)});
      Block *body = f->newBlock(nullptr), *exitB = bmap[pc + 1];
      irEmitCondBr(f, cur, cont, body, exitB, B.L);
      st(body, bc.a + 2u, B.ld(body, f->emitEnd(body, Op::Add, IT_W, B.L, callBuf, B.cW(body, 16)), IT_W, TC_INT + 3));
      for (u16 k = 0; k < bc.b; k++)
        st(body, bc.a + 3u + k, B.ld(body, f->emitEnd(body, Op::Add, IT_W, B.L, callBuf, B.cW(body, (i64)(3 + k) * 8)), IT_W, TC_INT + 3));
      irEmitBr(f, body, bmap[(size_t)((ptrdiff_t)pc + 1 + bc.c)], B.L);
      cur = body;
      break;
    }
    case OP_CALL: {
      CallIC* ic = &fn->callICs[(size_t)bc.c];
      Inst* callee = ld(cur, bc.a);
      flushRoots(cur, pc);
      bool isTailRet = (ic->nwant == MULTRET && !ic->hasMultArg && pc + 1 < fn->code.size() && !bmap[pc + 1] &&
                        fn->code[pc + 1].op == OP_RET && fn->code[pc + 1].b == MULTRET && fn->code[pc + 1].c == 0);
      bool hasDispatch = false;
      if (!ic->hasMultArg && !ic->mega && ic->count > 0 && (ic->nwant <= 1 || isTailRet)) {
        for (u8 i = 0; i < ic->count; i++) {
          u64 tgt = ic->targets[i];
          int iid = cfuncToIntrin(tgt);
          if (iid >= 0 && bc.b == ((iid == IN_MIN || iid == IN_MAX) ? 2u : 1u))
            hasDispatch = true;
          else if (isFunc(tgt)) {
            LuaProto* tp = asClosure(tgt)->proto;
            if (batchMap.count(tp) || extJitSyms.count(tp))
              hasDispatch = true;
          }
        }
      }
      if (hasDispatch) {
        // Speculative polymorphic direct dispatch (up to 4 targets, including tail-return calls!)
        Block *slow = f->newBlock(nullptr), *mrg = isTailRet ? nullptr : f->newBlock(nullptr);
        Block* curC = cur;
        bool anyEmitted = false;
        for (u8 i = 0; i < ic->count; i++) {
          u64 tgt = ic->targets[i];
          int iid = cfuncToIntrin(tgt);
          if (iid >= 0 && bc.b == ((iid == IN_MIN || iid == IN_MAX) ? 2u : 1u)) {
            anyEmitted = true;
            Block *hit = f->newBlock(nullptr), *miss = (i + 1 < ic->count) ? f->newBlock(nullptr) : slow;
            Inst* a0 = ld(curC, bc.a + 1u);
            Inst* cond = f->emitEnd(curC, Op::And, IT_W, B.L, f->emitEnd(curC, Op::Eq, IT_W, B.L, callee, B.cW(curC, (i64)tgt)),
                                    f->emitEnd(curC, Op::LtU, IT_W, B.L, a0, B.cW(curC, (i64)TAG_NIL)));
            if (iid == IN_MIN || iid == IN_MAX)
              cond = f->emitEnd(curC, Op::And, IT_W, B.L, cond, f->emitEnd(curC, Op::LtU, IT_W, B.L, ld(curC, bc.a + 2u), B.cW(curC, (i64)TAG_NIL)));
            irEmitCondBr(f, curC, cond, hit, miss, B.L);
            Inst *fx = f->emitEnd(hit, Op::Bitcast, IT_F64, B.L, a0), *fr = nullptr;
            if (iid == IN_SQRT)
              fr = f->emitEnd(hit, Op::FSqrt, IT_F64, B.L, fx);
            else if (iid == IN_ABS)
              fr = f->emitEnd(hit, Op::FAbs, IT_F64, B.L, fx);
            else if (iid == IN_FLOOR) {
              fr = f->emitEnd(hit, Op::FRound, IT_F64, B.L, fx);
              fr->imm = FR_FLOOR;
            } else {
              fr = f->emitEnd(hit, iid == IN_MIN ? Op::FMin : Op::FMax, IT_F64, B.L, fx, f->emitEnd(hit, Op::Bitcast, IT_F64, B.L, ld(hit, bc.a + 2u)));
              fr->imm = FMM_ORD;
            }
            Inst* boxed = f->emitEnd(hit, Op::Bitcast, IT_W, B.L, fr);
            if (isTailRet) {
              B.st(hit, B.cW(hit, (i64)(uintptr_t)&vm.nret), B.cW(hit, 1), TC_INT + 2, 4);
              emitRetVal(hit, boxed);
            } else {
              if (ic->nwant == 1)
                st(hit, bc.a, boxed);
              irEmitBr(f, hit, mrg, B.L);
            }
            curC = miss;
            continue;
          }
          if (!isFunc(tgt))
            continue;
          LuaProto* tp = asClosure(tgt)->proto;
          auto bit = batchMap.find(tp);
          auto eit = extJitSyms.find(tp);
          if (bit == batchMap.end() && eit == extJitSyms.end())
            continue;
          anyEmitted = true;
          Block *chkP = f->newBlock(nullptr), *hit = f->newBlock(nullptr), *miss = (i + 1 < ic->count) ? f->newBlock(nullptr) : slow;
          Inst* isF = f->emitEnd(curC, Op::Eq, IT_W, B.L, f->emitEnd(curC, Op::And, IT_W, B.L, callee, B.cW(curC, (i64)TAG_MASK)), B.cW(curC, (i64)TAG_FUNC));
          irEmitCondBr(f, curC, isF, chkP, miss, B.L);
          Inst* clp = f->emitEnd(chkP, Op::And, IT_W, B.L, callee, B.cW(chkP, (i64)PAYLOAD));
          Inst* pr = B.ld(chkP, f->emitEnd(chkP, Op::Add, IT_W, B.L, clp, B.cW(chkP, (i64)offsetof(LuaClosure, proto))), IT_W, TC_INT + 3);
          irEmitCondBr(f, chkP, f->emitEnd(chkP, Op::Eq, IT_W, B.L, pr, B.cW(chkP, (i64)(uintptr_t)tp)), hit, miss, B.L);
          Inst* rv = nullptr;
          if (bit != batchMap.end() && bit->second.fixedArity) {
            std::vector<Inst*> ca = {vmA, clp};
            for (u32 k = 0; k < tp->nparams; k++)
              ca.push_back(k < bc.b ? ld(hit, bc.a + 1u + k) : B.cW(hit, (i64)TAG_NIL));
            Inst* call = f->emitEnd(hit, Op::Call, IT_W);
            call->imm = bit->second.fastIdx;
            for (Inst* a : ca)
              addArg(call, a);
            rv = call;
          } else {
            u32 calleeIdx = (bit != batchMap.end()) ? bit->second.fastIdx : eit->second;
            for (u32 k = 0; k < bc.b; k++)
              B.st(hit, f->emitEnd(hit, Op::Add, IT_W, B.L, callBuf, B.cW(hit, (i64)k * 8)), ld(hit, bc.a + 1u + k), TC_INT + 3);
            rv = B.call(hit, calleeIdx, IT_W, {vmA, clp, callBuf, B.cW(hit, bc.b)});
          }
          if (isTailRet) {
            emitRetVal(hit, rv);
          } else {
            if (ic->nwant == 1)
              st(hit, bc.a, rv);
            irEmitBr(f, hit, mrg, B.L);
          }
          curC = miss;
        }
        if (anyEmitted) {
          if (curC != slow)
            irEmitBr(f, curC, slow, B.L);
          for (u32 k = 0; k < bc.b; k++)
            B.st(slow, f->emitEnd(slow, Op::Add, IT_W, B.L, callBuf, B.cW(slow, (i64)k * 8)), ld(slow, bc.a + 1u + k), TC_INT + 3);
          Inst* srv = B.call(slow, H.call, IT_W, {vmA, callee, callBuf, B.cW(slow, bc.b), B.cW(slow, (i64)(uintptr_t)ic)});
          if (isTailRet) {
            emitRetVal(slow, srv);
            cur = slow;
            pc++;  // skip the following OP_RET *, MULTRET, 0
          } else {
            if (ic->nwant == 1)
              st(slow, bc.a, srv);
            irEmitBr(f, slow, mrg, B.L);
            cur = mrg;
          }
          break;
        }
      }
      // General call path (including MULTRET / multi-want / uncached)
      for (u32 k = 0; k < bc.b; k++)
        B.st(cur, f->emitEnd(cur, Op::Add, IT_W, B.L, callBuf, B.cW(cur, (i64)k * 8)), ld(cur, bc.a + 1u + k), TC_INT + 3);
      Inst* rv = B.call(cur, ic->hasMultArg ? H.callMult : H.call, IT_W,
                        {vmA, callee, callBuf, B.cW(cur, bc.b), B.cW(cur, (i64)(uintptr_t)ic)});
      if (ic->nwant == 1) {
        st(cur, bc.a, rv);
      } else if (ic->nwant > 1 && ic->nwant != MULTRET) {
        B.call(cur, H.copyRets, IT_VOID, {vmA, callBuf, B.cW(cur, ic->nwant)});
        for (u16 k = 0; k < ic->nwant; k++)
          st(cur, bc.a + k, B.ld(cur, f->emitEnd(cur, Op::Add, IT_W, B.L, callBuf, B.cW(cur, (i64)k * 8)), IT_W, TC_INT + 3));
      }
      break;
    }
    case OP_VARARG:
      if (!fixedArity) {
        if (bc.b == MULTRET) {
          B.call(cur, H.vararg, IT_VOID, {vmA, argsP, nargs, B.cW(cur, fn->nparams), callBuf, B.cW(cur, MULTRET)});
        } else {
          B.call(cur, H.vararg, IT_VOID, {vmA, argsP, nargs, B.cW(cur, fn->nparams), callBuf, B.cW(cur, bc.b)});
          for (u16 k = 0; k < bc.b; k++)
            st(cur, bc.a + k, B.ld(cur, f->emitEnd(cur, Op::Add, IT_W, B.L, callBuf, B.cW(cur, (i64)k * 8)), IT_W, TC_INT + 3));
        }
      }
      break;
    case OP_INTRIN: {
      Inst* a0 = ld(cur, bc.b);
      Inst* a1 = (bc.c == IN_MIN || bc.c == IN_MAX) ? ld(cur, bc.b + 1u) : B.cW(cur, (i64)TAG_NIL);
      Inst* ok = f->emitEnd(cur, Op::LtU, IT_W, B.L, a0, B.cW(cur, (i64)TAG_NIL));
      if (bc.c == IN_MIN || bc.c == IN_MAX)
        ok = f->emitEnd(cur, Op::And, IT_W, B.L, ok, f->emitEnd(cur, Op::LtU, IT_W, B.L, a1, B.cW(cur, (i64)TAG_NIL)));
      Block *fast = f->newBlock(nullptr), *slow = f->newBlock(nullptr), *mrg = f->newBlock(nullptr);
      irEmitCondBr(f, cur, ok, fast, slow, B.L);
      Inst *fx = f->emitEnd(fast, Op::Bitcast, IT_F64, B.L, a0), *fr = nullptr;
      if (bc.c == IN_SQRT)
        fr = f->emitEnd(fast, Op::FSqrt, IT_F64, B.L, fx);
      else if (bc.c == IN_ABS)
        fr = f->emitEnd(fast, Op::FAbs, IT_F64, B.L, fx);
      else if (bc.c == IN_FLOOR) {
        fr = f->emitEnd(fast, Op::FRound, IT_F64, B.L, fx);
        fr->imm = FR_FLOOR;
      } else {
        fr = f->emitEnd(fast, bc.c == IN_MIN ? Op::FMin : Op::FMax, IT_F64, B.L, fx, f->emitEnd(fast, Op::Bitcast, IT_F64, B.L, a1));
        fr->imm = FMM_ORD;
      }
      st(fast, bc.a, f->emitEnd(fast, Op::Bitcast, IT_W, B.L, fr));
      irEmitBr(f, fast, mrg, B.L);
      st(slow, bc.a, B.call(slow, H.intrin, IT_W, {vmA, B.cW(slow, bc.c), a0, a1}));
      irEmitBr(f, slow, mrg, B.L);
      cur = mrg;
      break;
    }
    case OP_RET:
      if (bc.b == 0) {
        B.st(cur, B.cW(cur, (i64)(uintptr_t)&vm.nret), B.cW(cur, 0), TC_INT + 2, 4);
        emitRetVal(cur, B.cW(cur, (i64)TAG_NIL));
      } else if (bc.b == 1) {
        Inst* r = ld(cur, bc.a);
        B.st(cur, B.cW(cur, (i64)(uintptr_t)&vm.nret), B.cW(cur, 1), TC_INT + 2, 4);
        emitRetVal(cur, r);
      } else if (bc.b == MULTRET) {
        u32 pre = (u32)bc.c;
        for (u32 k = 0; k < pre; k++)
          B.st(cur, f->emitEnd(cur, Op::Add, IT_W, B.L, callBuf, B.cW(cur, (i64)k * 8)), ld(cur, bc.a + k), TC_INT + 3);
        Inst* r = B.call(cur, H.storeRetsMult, IT_W, {vmA, callBuf, B.cW(cur, pre)});
        emitRetVal(cur, r);
      } else {
        for (u16 k = 0; k < bc.b; k++)
          B.st(cur, f->emitEnd(cur, Op::Add, IT_W, B.L, callBuf, B.cW(cur, (i64)k * 8)), ld(cur, bc.a + k), TC_INT + 3);
        B.call(cur, H.storeRets, IT_VOID, {vmA, callBuf, B.cW(cur, bc.b)});
        emitRetVal(cur, ld(cur, bc.a));
      }
      break;
    }
  }
  if (!cur->term()) {
    B.st(cur, B.cW(cur, (i64)(uintptr_t)&vm.nret), B.cW(cur, 0), TC_INT + 2, 4);
    emitRetVal(cur, B.cW(cur, (i64)TAG_NIL));
  }
  for (Block* bb : bmap)
    if (bb && !bb->term())
      emitRetVal(bb, B.cW(bb, (i64)TAG_NIL));
}

static void emitFixedWrapper(IRFunc* f, LuaProto* fn, u32 fastIdx) {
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
    irEmitCondBr(f, cur, f->emitEnd(cur, Op::LtU, IT_W, B.L, B.cW(cur, p), nargs), lb, nb, B.L);
    B.st(lb, pSlots[p], B.ld(lb, f->emitEnd(lb, Op::Add, IT_W, B.L, argsP, B.cW(lb, (i64)p * 8)), IT_W, TC_INT + 3), TC_INT + 3);
    irEmitBr(f, lb, nb, B.L);
    cur = nb;
  }
  std::vector<Inst*> ca = {vmA, clA};
  for (u32 p = 0; p < fn->nparams; p++)
    ca.push_back(B.ld(cur, pSlots[p], IT_W, TC_INT + 3));
  Inst* call = f->emitEnd(cur, Op::Call, IT_W);
  call->imm = fastIdx;
  for (Inst* a : ca)
    addArg(call, a);
  f->emitEnd(cur, Op::Ret, IT_VOID, B.L, call);
}

void VM::jitCompile(LuaProto* root) {
  root->jitTried = true;
  if (!target || root->capturesOwnLocals)
    return;
  IRModule M;
  M.wordBits = target->wordBits();
  M.ptrBits = target->ptrBits();
  M.bigEndian = target->bigEndian;
  M.cc = target->cc;
  Vec<JitSym> syms;
  std::deque<std::string> symNames;
  HostDecls H = declareHosts(M, syms);

  std::unordered_map<LuaProto*, NumInfo> allInfo;
  std::unordered_map<LuaProto*, std::vector<NumCallSite>> allCalls;
  std::unordered_map<LuaProto*, LuaClosure*> protoCl;
  LuaClosure* rootCl = root->singleClosure;
  // Find any closure of root if multiple exist (e.g., rand() in scimark)
  if (!rootCl) {
    for (LuaClosure* c : clPool.chunks)
      for (size_t i = 0; i < 1024; i++)
        if ((c[i].flags & 2u) && c[i].proto == root) {
          rootCl = &c[i];
          break;
        }
  }

  std::vector<std::pair<LuaProto*, std::string>> entries;
  if (rootCl && analyzeNumeric(*this, root, rootCl, allInfo, allCalls)) {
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
      IRFunc* nf = addIRFunc(M, "lua_num_" + std::to_string(i), IT_F64, {IT_W, IT_W}, false);
      for (u32 p = 0; p < fn->nparams; p++)
        nf->paramTy.push(allInfo[fn].paramKind[p] == RK_NUM ? IT_F64 : IT_W);
      nf->nparams = nf->paramTy.n;
      numIdx[fn] = nf->index;
    }
    for (size_t i = 0; i < batch.size(); i++) {
      LuaProto* fn = batch[i];
      LuaClosure* fcl = protoCl.count(fn) ? protoCl[fn] : fn->singleClosure;
      emitNumericFunc(*this, M.funcs[numIdx[fn]], fn, fcl, allInfo[fn], allCalls[fn], allInfo, numIdx, H);
      std::string en = "lua_entry_" + std::to_string(i);
      emitNumericWrapper(*this, addIRFunc(M, en, IT_W, {IT_W, IT_W, IT_W, IT_W}, true), fn, fcl, allInfo[fn], allInfo, numIdx[fn], H);
      entries.push_back({fn, en});
      fn->isNumeric = true;
    }
  } else {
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
          if (cp->capturesOwnLocals)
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
            extJitSyms[cp] = addIRFunc(M, sn, IT_W, {IT_W, IT_W, IT_W, IT_W}, false)->index;
          }
        }
      }
    }

    std::unordered_map<LuaProto*, BatchEntry> batchMap;
    for (size_t i = 0; i < batch.size(); i++) {
      LuaProto* fn = batch[i];
      bool fixed = !fn->isVararg && fn->nparams <= 6;
      if (fixed) {
        IRFunc* gf = addIRFunc(M, "lua_g_" + std::to_string(i), IT_W, {IT_W, IT_W}, false);
        for (u32 p = 0; p < fn->nparams; p++)
          gf->paramTy.push(IT_W);
        gf->nparams = gf->paramTy.n;
        batchMap[fn] = {fn, gf->index, true};
      } else {
        IRFunc* gf = addIRFunc(M, "lua_e_" + std::to_string(i), IT_W, {IT_W, IT_W, IT_W, IT_W}, true);
        batchMap[fn] = {fn, gf->index, false};
      }
    }
    for (size_t i = 0; i < batch.size(); i++) {
      LuaProto* fn = batch[i];
      const BatchEntry& be = batchMap[fn];
      emitGeneralFunc(*this, M.funcs[be.fastIdx], fn, be.fixedArity, batchMap, extJitSyms, H);
      if (i == 0 || !be.fixedArity) {
        std::string en = "lua_e_" + std::to_string(i);
        if (be.fixedArity)
          emitFixedWrapper(addIRFunc(M, en, IT_W, {IT_W, IT_W, IT_W, IT_W}, true), fn, be.fastIdx);
        entries.push_back({fn, en});
      }
    }
  }

  CompileOptions opt;
  opt.optLevel = 2;
  opt.assoc = 1;
  opt.contract = 0;
  opt.verifyIr = verifyIr;
  opt.dumpIr = dumpIr;
  auto img = std::make_unique<JitImage>();
  Obj o;
  StrBuf err;
  if (!jitCompileIR(M, *target, opt, *img, o, &err, &syms)) {
    std::fprintf(stderr, "luajit: JIT failed for '%s': %s\n", root->name.c_str(), err.c_str());
    return;
  }
  for (auto& e : entries)
    if (void* p = img->lookup(o, e.second.c_str())) {
      e.first->jitEntry = (JitEntryFn)p;
      e.first->jitTried = true;
      jitCompiled++;
    }
  jitImages.push_back(std::move(img));
}

// ── Built-in Verification & Benchmark Suite ─────────────────────────────────
static u64 runSource(VM& vm, const char* src, const char* name, bool& ok) {
  Parser P(vm, src, std::strlen(src));
  LuaProto* chunk = P.compileChunk(name);
  if (!chunk) {
    std::fprintf(stderr, "parse error in %s: %s\n", name, P.error.c_str());
    ok = false;
    return TAG_NIL;
  }
  ok = true;
  LuaClosure* cl = vm.makeClosure(chunk);
  return vm.call(valClosure(cl), nullptr, 0, MULTRET);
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
  local ok, err = pcall(function() error("boom") end)
  assert(not ok and err == "boom")
  -- string methods, format, find, gsub
  assert(("hello"):upper() == "HELLO")
  assert(string.format("%04d %.2f %x", 7, 3.5, 255) == "0007 3.50 ff")
  local fi, fj = string.find("abc123def", "%d+")
  assert(fi == 4 and fj == 6)
  local gs, gn = string.gsub("a1 b2 c3", "%d", "X")
  assert(gs == "aX bX cX" and gn == 3)
  -- table sort/concat/insert/remove
  local arr = {3, 1, 4, 1, 5}
  table.sort(arr)
  table.insert(arr, 9)
  assert(table.concat(arr, ",") == "1,1,3,4,5,9")
  -- bit ops
  assert(bit.bxor(0xFF, 0x0F) == 0xF0 and bit.lshift(1, 4) == 16)
  return sv + psum + msum + v3:len2()
end
)lua",
       "return feat_test()"},
  };

  std::printf("rivr Lua 5.1 JIT (%s)\n", hostTarget() ? hostTarget() : "interp-only");
  std::printf("%-18s %12s %12s %10s %14s %s\n", "benchmark", "interp (ms)", "rir-jit (ms)", "speedup", "result", "check");
  std::printf("------------------------------------------------------------------------------\n");
  bool allOk = true;
  for (const Case& c : cases) {
    VM vmI, vmJ;
    vmI.interpOnly = vmI.silentPrint = vmJ.forceJit = vmJ.silentPrint = true;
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
    auto t0 = std::chrono::steady_clock::now();
    u64 resI = vmI.call(valClosure(clI), nullptr, 0);
    auto t1 = std::chrono::steady_clock::now();
    resJ = vmJ.call(valClosure(clJ), nullptr, 0);
    auto t2 = std::chrono::steady_clock::now();
    double msI = std::chrono::duration<double, std::milli>(t1 - t0).count();
    double msJ = std::chrono::duration<double, std::milli>(t2 - t1).count();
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
    else {
      file = argv[i];
      fileIdx = i;
      break;
    }
  }
  if (runBench || !file)
    return runBenchSuite(verifyIr, dumpIr) ? 0 : 1;
  u32 len = 0;
  char* src = readFile(file, len);
  if (!src) {
    std::fprintf(stderr, "luajit: cannot open %s\n", file);
    return 1;
  }
  VM vm;
  vm.interpOnly = interpOnly;
  vm.forceJit = forceJit;
  vm.dumpIr = dumpIr;
  vm.verifyIr = verifyIr;
  vm.rawSet(vm.argTbl, valNum(0.0), valStr(vm.makeStr(file)));
  for (int i = fileIdx + 1; i < argc; i++)
    vm.rawSet(vm.argTbl, valNum((double)(i - fileIdx)), valStr(vm.makeStr(argv[i])));
  bool ok = false;
  std::string chunkName = std::string("@") + file;
  runSource(vm, src, chunkName.c_str(), ok);
  std::free(src);
  return ok ? 0 : 1;
}
