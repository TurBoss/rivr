// rivr - Java VM (.class loader + interpreter + GC + RIR method JIT)
// Copyright (C) 2026 René Rebe <rene@exactco.de>
// SPDX-License-Identifier: GPL-2.0-only
#include "codegen/jit.h"
#include "codegen/link.h"
#include "codegen/target.h"
#include "comp/compile.h"
#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <csetjmp>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

enum JType : uint8_t {
  JT_VOID,
  JT_INT,
  JT_LONG,
  JT_FLOAT,
  JT_DOUBLE,
  JT_REF,
};

static bool isCat2(JType t) { return t == JT_LONG || t == JT_DOUBLE; }
static u8 toIRType(JType t) {
  return t == JT_VOID ? IT_VOID : t == JT_FLOAT ? IT_F32
                              : t == JT_DOUBLE  ? IT_F64
                                                : IT_W;
}
static int irKind(u8 ty) { return ty == IT_F32 ? 1 : ty == IT_F64 ? 2
                                                                  : 0; }

struct JVal {
  uint64_t u = 0;
  JType ty = JT_VOID;
  static JVal ofInt(int32_t v) { return {(uint64_t)(int64_t)v, JT_INT}; }
  static JVal ofLong(int64_t v) { return {(uint64_t)v, JT_LONG}; }
  static JVal ofFloat(float v) {
    uint32_t b = 0;
    memcpy(&b, &v, 4);
    return {b, JT_FLOAT};
  }
  static JVal ofDouble(double v) {
    uint64_t b = 0;
    memcpy(&b, &v, 8);
    return {b, JT_DOUBLE};
  }
  static JVal ofRef(void* p) { return {(uint64_t)(uintptr_t)p, JT_REF}; }
  int32_t i() const { return (int32_t)u; }
  int64_t l() const { return (int64_t)u; }
  float f() const {
    float v = 0;
    uint32_t b = (uint32_t)u;
    memcpy(&v, &b, 4);
    return v;
  }
  double d() const {
    double v = 0;
    memcpy(&v, &u, 8);
    return v;
  }
  void* p() const { return (void*)(uintptr_t)u; }
};

enum HeapKind : uint32_t {
  HK_OBJ = 0,
  HK_STRING = 1,
  HK_STRBUF = 2,
  HK_CLASS = 3,
  // 4..11 = JVM newarray atype:
  // 4=T_BOOLEAN, 5=T_CHAR, 6=T_FLOAT, 7=T_DOUBLE, 8=T_BYTE, 9=T_SHORT, 10=T_INT, 11=T_LONG
  HK_REF_ARRAY = 12,
  HK_LAMBDA = 13,
};

struct JClass;
struct JLambdaInfo;

// 16-byte object/array header so double[] elements start 16-byte aligned for SIMD.
struct alignas(16) JHeader {
  uint32_t kind;  // HeapKind
  int32_t len;    // array length (offset 4) or string byte length
  JClass* cls;    // runtime class pointer (offset 8)
};
static_assert(offsetof(JHeader, len) == 4 && offsetof(JHeader, cls) == 8 && sizeof(JHeader) == 16, "JHeader layout");

struct JStrBufBody {
  JHeader* buf;  // managed T_BYTE array
  int32_t count;
  int32_t pad;
};
struct JClassObjBody {
  JClass* target;
};
struct JLambdaBody {
  JLambdaInfo* info;
  // Followed immediately by uint64_t caps[len] (offset 24)
};

struct ElemDesc {
  uint8_t shift;
  bool sign;
  JType ty;
};
static constexpr ElemDesc kArrElem[8] = {
    {2, true, JT_INT},     // iaload/iastore
    {3, true, JT_LONG},    // laload/lastore
    {2, true, JT_FLOAT},   // faload/fastore
    {3, true, JT_DOUBLE},  // daload/dastore
    {3, false, JT_REF},    // aaload/aastore
    {0, true, JT_INT},     // baload/bastore
    {1, false, JT_INT},    // caload/castore
    {1, true, JT_INT},     // saload/sastore
};
static constexpr JType kConvTy[15] = {
    JT_LONG,
    JT_FLOAT,
    JT_DOUBLE,
    JT_INT,
    JT_FLOAT,
    JT_DOUBLE,
    JT_INT,
    JT_LONG,
    JT_DOUBLE,
    JT_INT,
    JT_LONG,
    JT_FLOAT,
    JT_INT,
    JT_INT,
    JT_INT,
};
static uint32_t atypeSize(uint8_t a) {
  static constexpr uint8_t sz[] = {0, 0, 0, 0, 1, 2, 4, 8, 1, 2, 4, 8, 8};
  return a < countof(sz) && sz[a] ? sz[a] : 8;
}
static const char* atypeArrayName(uint8_t a) {
  static constexpr const char* nm[] = {
      "",
      "",
      "",
      "",
      "[Z",
      "[C",
      "[F",
      "[D",
      "[B",
      "[S",
      "[I",
      "[J",
      "[Ljava/lang/Object;",
  };
  return a < countof(nm) ? nm[a] : "[Ljava/lang/Object;";
}
static uint8_t descToAtype(char c) {
  switch (c) {
  case 'Z': return 4;
  case 'C': return 5;
  case 'F': return 6;
  case 'D': return 7;
  case 'B': return 8;
  case 'S': return 9;
  case 'I': return 10;
  case 'J': return 11;
  default: return HK_REF_ARRAY;
  }
}

// --- Standard JVM .class binary model ---

enum CpTag : uint8_t {
  CP_Utf8 = 1,
  CP_Integer = 3,
  CP_Float = 4,
  CP_Long = 5,
  CP_Double = 6,
  CP_Class = 7,
  CP_String = 8,
  CP_Fieldref = 9,
  CP_Methodref = 10,
  CP_InterfaceMethodref = 11,
  CP_NameAndType = 12,
  CP_MethodHandle = 15,
  CP_MethodType = 16,
  CP_Dynamic = 17,
  CP_InvokeDynamic = 18,
  CP_Module = 19,
  CP_Package = 20,
};

struct CpEntry {
  uint8_t tag = 0;
  uint32_t u1 = 0, u2 = 0;
  int64_t i64 = 0;
  float f32 = 0;
  double f64 = 0;
  std::string str;
};

struct BootstrapMethod {
  uint16_t methodHandleIdx = 0;
  std::vector<uint16_t> args;
};

struct JExceptionHandler {
  uint16_t startPc = 0, endPc = 0, handlerPc = 0, catchType = 0;
};

struct JField {
  uint16_t flags = 0;
  std::string name, desc;
  JType ty = JT_INT;
  uint8_t size = 4;
  bool isSigned = true, isStatic = false;
  uint32_t offset = 0;
  uint16_t constValIdx = 0;
};

struct JMethod {
  uint16_t flags = 0, maxStack = 0, maxLocals = 0;
  std::string name, desc, symName;
  std::vector<JType> params;
  std::vector<char> paramRaw;
  JType ret = JT_VOID;
  std::vector<uint8_t> code;
  std::vector<JExceptionHandler> exHandlers;
  bool isStatic = false, isAbstract = false, isPrivate = false;
  uint32_t vtableIdx = ~0u;
  uint32_t irFuncIdx = ~0u;
  void* jitFn = nullptr;
  JClass* owner = nullptr;
};

struct VTableEntry {
  std::string name, desc;
  JMethod* method = nullptr;
  JClass* owner = nullptr;
};

struct JClass {
  uint16_t flags = 0;
  std::string name, superName;
  std::vector<std::string> ifaceNames;
  JClass* superCls = nullptr;
  std::vector<JClass*> interfaces;
  std::vector<JClass*> subclasses;
  std::vector<CpEntry> cp;
  std::vector<BootstrapMethod> bootstrapMethods;
  std::vector<JField> fields;
  std::vector<JMethod> methods;
  std::vector<VTableEntry> vtable;
  std::vector<uint32_t> refFieldOffsets;
  std::vector<uint64_t> statics;
  std::vector<JType> staticTypes;
  uint32_t instSize = sizeof(JHeader);
  bool isBuiltin = false, isArray = false, isInterface = false, isAbstract = false;
  bool layoutDone = false, clinitDone = false, hasClinit = false, gapUsed = false;
  JClass* elemCls = nullptr;
  uint8_t elemAtype = 0;
  JHeader* classObj = nullptr;
  JLambdaInfo* lambdaInfo = nullptr;

  const std::string& utf8(uint16_t i) const {
    static const std::string empty;
    return i < cp.size() && cp[i].tag == CP_Utf8 ? cp[i].str : empty;
  }
  const std::string& className(uint16_t i) const {
    static const std::string empty;
    return i < cp.size() && cp[i].tag == CP_Class ? utf8((uint16_t)cp[i].u1) : empty;
  }
  void memberRef(uint16_t i, std::string& cls, std::string& nm, std::string& ds) const {
    if (i >= cp.size())
      return;
    cls = className((uint16_t)cp[i].u1);
    uint16_t nt = (uint16_t)cp[i].u2;
    if (nt < cp.size() && cp[nt].tag == CP_NameAndType) {
      nm = utf8((uint16_t)cp[nt].u1);
      ds = utf8((uint16_t)cp[nt].u2);
    }
  }
  void nameAndType(uint16_t nt, std::string& nm, std::string& ds) const {
    if (nt < cp.size() && cp[nt].tag == CP_NameAndType) {
      nm = utf8((uint16_t)cp[nt].u1);
      ds = utf8((uint16_t)cp[nt].u2);
    }
  }
};

struct JLambdaInfo {
  JClass* ifaceCls = nullptr;
  JClass* synthCls = nullptr;
  std::string samName, samDesc, instDesc;
  std::vector<JType> capTypes, samParams, instParams;
  std::vector<char> capRaw, samRaw, instRaw;
  JType samRet = JT_VOID, instRet = JT_VOID;
  char samRetRaw = 'V', instRetRaw = 'V';
  uint8_t implKind = 0;  // 5=virtual, 6=static, 7=special, 8=newSpecial, 9=interface
  std::string implClsName, implMethodName, implMethodDesc;
  JClass* implCls = nullptr;
  JMethod* implMethod = nullptr;
  bool directJitOk = false;
};

struct JvmRuntime;
static JvmRuntime* gRt = nullptr;

// --- Slab Heap & Conservative-Stack / Exact-Heap Mark-Sweep GC ---

static constexpr size_t kSlabSize = 65536;
static constexpr size_t kSlabMask = kSlabSize - 1;
static constexpr size_t kSlabDataOff = 2048;
static constexpr size_t kMaxSmallBytes = 512;
static constexpr size_t kNumSizeClasses = (kMaxSmallBytes >> 4) + 1;  // 1..32 -> 16..512 bytes
static constexpr size_t kSlabWords = 64;                              // 64 * 64 = 4096 slots max per slab

struct FreeNode {
  FreeNode* next;
  uint32_t slotIdx;
};

struct SlabHeader {
  uint32_t sizeClass;
  uint32_t slotSize;
  uint32_t capacity;
  uint32_t bump;
  uint64_t invSlotMul;  // fixed-point reciprocal for O(1) index calculation during GC
  uint64_t allocBits[kSlabWords];
  uint64_t markBits[kSlabWords];
};
static_assert(sizeof(SlabHeader) <= kSlabDataOff, "SlabHeader fits before payload");

struct LargeObj {
  JHeader* ptr;
  size_t bytes;
  bool marked;
};

struct InterpFrame {
  std::vector<JVal>* loc;
  std::vector<JVal>* stk;
  InterpFrame* prev;
};

struct ExcFrame {
  jmp_buf jb;
  ExcFrame* prev;
  InterpFrame* savedInterp;
};

static uintptr_t gStackBottom = 0;
static InterpFrame* gInterpTop = nullptr;
static ExcFrame* gExcTop = nullptr;
static JHeader* gPendingExc = nullptr;
static JHeader* gSystemOut = nullptr;
static JHeader* gSystemErr = nullptr;
static JHeader* gIntCache[256] = {};
static JHeader* gBoolCache[2] = {};

struct FastBump {
  uint8_t* ptr = nullptr;
  uint8_t* end = nullptr;
};

struct GcHeap {
  struct SizeClass {
    FreeNode* freeHead = nullptr;
    SlabHeader* activeSlab = nullptr;
  };
  FastBump fastBump[kNumSizeClasses];
  SizeClass classes[kNumSizeClasses];
  std::vector<SlabHeader*> slabs;  // sorted by address for O(log N) conservative lookup
  std::vector<SlabHeader*> emptySlabs;
  std::vector<LargeObj> largeObjs;
  std::unordered_map<std::string, JHeader*> internedStrings;
  size_t bytesSinceGc = 0;
  size_t gcThreshold = 32 * 1024 * 1024;
  size_t totalAllocBytes = 0;
  size_t gcRuns = 0;
  bool gcEnabled = true;

  void setAllocRange(SlabHeader* sh, uint32_t from, uint32_t to) {
    for (uint32_t i = from; i < to; i++)
      sh->allocBits[i >> 6] |= 1ULL << (i & 63);
  }

  void syncOneBump(uint32_t sc) {
    SlabHeader* sh = classes[sc].activeSlab;
    if (!sh || !fastBump[sc].ptr)
      return;
    uint8_t* dataBase = (uint8_t*)sh + kSlabDataOff;
    uint32_t newBump = (uint32_t)((fastBump[sc].ptr - dataBase) / sh->slotSize);
    if (newBump > sh->bump) {
      setAllocRange(sh, sh->bump, newBump);
      size_t added = (size_t)(newBump - sh->bump) * sh->slotSize;
      bytesSinceGc += added;
      totalAllocBytes += added;
      sh->bump = newBump;
    }
  }

  void syncFastBumps() {
    for (uint32_t sc = 1; sc < kNumSizeClasses; sc++)
      syncOneBump(sc);
  }

  void installBumpSlab(uint32_t sc, SlabHeader* sh) {
    classes[sc].activeSlab = sh;
    uint8_t* dataBase = (uint8_t*)sh + kSlabDataOff;
    fastBump[sc].ptr = dataBase + (size_t)sh->bump * sh->slotSize;
    fastBump[sc].end = dataBase + (size_t)sh->capacity * sh->slotSize;
  }

  SlabHeader* acquireSlab(uint32_t sc) {
    SlabHeader* sh = nullptr;
    if (!emptySlabs.empty()) {
      sh = emptySlabs.back();
      emptySlabs.pop_back();
    } else {
      void* mem = aligned_alloc(kSlabSize, kSlabSize);
      if (!mem)
        exit(1);
      sh = (SlabHeader*)mem;
      auto it = std::lower_bound(slabs.begin(), slabs.end(), sh);
      slabs.insert(it, sh);
    }
    sh->sizeClass = sc;
    sh->slotSize = sc << 4;
    sh->capacity = (uint32_t)((kSlabSize - kSlabDataOff) / sh->slotSize);
    sh->bump = 0;
    sh->invSlotMul = (0x100000000ULL + sh->slotSize - 1) / sh->slotSize;
    memset(sh->allocBits, 0, sizeof(sh->allocBits));
    memset(sh->markBits, 0, sizeof(sh->markBits));
    return sh;
  }

  void* allocRaw(size_t bytes, uint32_t kind = HK_OBJ) {
    size_t aligned = (bytes + 15u) & ~15u;
    if (aligned < 16)
      aligned = 16;

    if (aligned <= kMaxSmallBytes) {
      uint32_t sc = (uint32_t)(aligned >> 4);
      FastBump& fb = fastBump[sc];
      if (fb.ptr + aligned <= fb.end) {
        uint8_t* p = fb.ptr;
        fb.ptr = p + aligned;
        memset(p, 0, bytes);
        ((JHeader*)p)->kind = kind;
        return p;
      }
      syncOneBump(sc);
      if (gcEnabled && bytesSinceGc >= gcThreshold)
        collect();
      SizeClass& c = classes[sc];
      if (c.activeSlab && c.activeSlab->bump < c.activeSlab->capacity) {
        installBumpSlab(sc, c.activeSlab);
      } else if (!emptySlabs.empty() || slabs.size() < 768 || !c.freeHead) {
        installBumpSlab(sc, acquireSlab(sc));
      } else {
        FreeNode* fn = c.freeHead;
        c.freeHead = fn->next;
        SlabHeader* sh = (SlabHeader*)((uintptr_t)fn & ~kSlabMask);
        uint32_t idx = fn->slotIdx;
        sh->allocBits[idx >> 6] |= 1ULL << (idx & 63);
        bytesSinceGc += aligned;
        totalAllocBytes += aligned;
        memset(fn, 0, bytes);
        ((JHeader*)fn)->kind = kind;
        return fn;
      }
      uint8_t* p = fb.ptr;
      fb.ptr = p + aligned;
      memset(p, 0, bytes);
      ((JHeader*)p)->kind = kind;
      return p;
    }

    bytesSinceGc += aligned;
    totalAllocBytes += aligned;
    if (gcEnabled && bytesSinceGc >= gcThreshold)
      collect();
    void* mem = calloc(1, aligned);
    if (!mem)
      exit(1);
    ((JHeader*)mem)->kind = kLargeFlag | kind;
    largeObjs.push_back({(JHeader*)mem, aligned, false});
    return mem;
  }

  void markAddr(uintptr_t addr, std::vector<JHeader*>& wl) {
    if (addr < 4096)
      return;
    // Check small slabs first via O(log N) binary search.
    if (!slabs.empty()) {
      auto it = std::upper_bound(slabs.begin(), slabs.end(), (SlabHeader*)addr);
      if (it != slabs.begin()) {
        SlabHeader* sh = *(it - 1);
        uintptr_t base = (uintptr_t)sh;
        if (addr >= base + kSlabDataOff && addr < base + kSlabSize && sh->slotSize) {
          uint32_t idx = (uint32_t)((addr - (base + kSlabDataOff)) / sh->slotSize);
          if (idx < sh->bump) {
            uint64_t bit = 1ULL << (idx & 63);
            if ((sh->allocBits[idx >> 6] & bit) && !(sh->markBits[idx >> 6] & bit)) {
              sh->markBits[idx >> 6] |= bit;
              wl.push_back((JHeader*)(base + kSlabDataOff + (size_t)idx * sh->slotSize));
            }
          }
          return;
        }
      }
    }
    for (LargeObj& lo : largeObjs) {
      uintptr_t base = (uintptr_t)lo.ptr;
      if (addr >= base && addr < base + lo.bytes) {
        if (!lo.marked) {
          lo.marked = true;
          wl.push_back(lo.ptr);
        }
        return;
      }
    }
  }

  static constexpr uint32_t kLargeFlag = 1u << 31;

  void markExact(JHeader* h, std::vector<JHeader*>& wl) {
    if (!h)
      return;
    if (!(h->kind & kLargeFlag)) {
      SlabHeader* sh = (SlabHeader*)((uintptr_t)h & ~kSlabMask);
      uint32_t off = (uint32_t)((uintptr_t)h - ((uintptr_t)sh + kSlabDataOff));
      uint32_t idx = (uint32_t)(((uint64_t)off * sh->invSlotMul) >> 32);
      uint64_t bit = 1ULL << (idx & 63);
      if (!(sh->markBits[idx >> 6] & bit)) {
        sh->markBits[idx >> 6] |= bit;
        wl.push_back(h);
      }
      return;
    }
    markAddr((uintptr_t)h, wl);
  }

  __attribute__((noinline)) void collect();

  void freeAll() {
    for (SlabHeader* sh : slabs)
      free(sh);
    slabs.clear();
    emptySlabs.clear();
    for (LargeObj& lo : largeObjs)
      free(lo.ptr);
    largeObjs.clear();
    for (auto& c : classes) {
      c.freeHead = nullptr;
      c.activeSlab = nullptr;
    }
    for (auto& fb : fastBump) {
      fb.ptr = nullptr;
      fb.end = nullptr;
    }
    internedStrings.clear();
    bytesSinceGc = 0;
    gcThreshold = 32 * 1024 * 1024;
    totalAllocBytes = 0;
    gcRuns = 0;
    gSystemOut = nullptr;
    gSystemErr = nullptr;
    gPendingExc = nullptr;
    memset(gIntCache, 0, sizeof(gIntCache));
    memset(gBoolCache, 0, sizeof(gBoolCache));
  }
};

static GcHeap gHeap;

static uint32_t heapKind(const JHeader* h) { return h ? (h->kind & 0xffu) : 0; }
static const char* jstrData(const JHeader* s) {
  return s && heapKind(s) == HK_STRING ? (const char*)(s + 1) : nullptr;
}

static JHeader* jvmNewString(const char* s, size_t len);
static JHeader* jvmInternString(const std::string& s);
static void jvmThrowNew(const char* clsName, const std::string& msg);
static void jvmThrowObj(void* excObj);
static void jvmEnsureClinit(JvmRuntime& rt, JClass* cls);
static JVal interpret(JvmRuntime& rt, JClass& cls, JMethod& m, const std::vector<JVal>& args);

// --- Runtime class table & loader ---

static JType parseFieldType(const std::string& d, size_t& pos, uint8_t* sz = nullptr, bool* sgn = nullptr, char* raw = nullptr) {
  auto set = [&](uint8_t s, bool sg, char r) {
    if (sz)
      *sz = s;
    if (sgn)
      *sgn = sg;
    if (raw)
      *raw = r;
  };
  if (pos >= d.size())
    return set(0, false, 'V'), JT_VOID;
  char c = d[pos++];
  if (c == '[') {
    while (pos < d.size() && d[pos] == '[')
      pos++;
    if (pos < d.size() && d[pos] == 'L')
      while (pos < d.size() && d[pos] != ';')
        pos++;
    if (pos < d.size())
      pos++;
    return set(8, false, '['), JT_REF;
  }
  if (c == 'L') {
    while (pos < d.size() && d[pos] != ';')
      pos++;
    if (pos < d.size())
      pos++;
    return set(8, false, 'L'), JT_REF;
  }
  switch (c) {
  case 'B': return set(1, true, 'B'), JT_INT;
  case 'Z': return set(1, false, 'Z'), JT_INT;
  case 'C': return set(2, false, 'C'), JT_INT;
  case 'S': return set(2, true, 'S'), JT_INT;
  case 'I': return set(4, true, 'I'), JT_INT;
  case 'J': return set(8, true, 'J'), JT_LONG;
  case 'F': return set(4, true, 'F'), JT_FLOAT;
  case 'D': return set(8, true, 'D'), JT_DOUBLE;
  default: return set(0, false, 'V'), JT_VOID;
  }
}

static bool parseMethodDesc(const std::string& desc, std::vector<JType>& params, JType& ret, std::vector<char>* rawOut = nullptr) {
  if (desc.empty() || desc[0] != '(')
    return false;
  size_t pos = 1;
  while (pos < desc.size() && desc[pos] != ')') {
    char rc = 0;
    params.push_back(parseFieldType(desc, pos, nullptr, nullptr, &rc));
    if (rawOut)
      rawOut->push_back(rc);
  }
  if (pos >= desc.size() || desc[pos++] != ')')
    return false;
  ret = parseFieldType(desc, pos);
  return true;
}

struct BinReader {
  const uint8_t* p;
  size_t n, pos = 0;
  bool ok = true;
  uint8_t u1() { return pos < n ? p[pos++] : (ok = false, 0); }
  uint16_t u2() {
    uint16_t hi = u1();
    return (uint16_t)((hi << 8) | u1());
  }
  uint32_t u4() {
    uint32_t hi = u2();
    return (hi << 16) | u2();
  }
  uint64_t u8() {
    uint64_t hi = u4();
    return (hi << 32) | u4();
  }
  void skip(size_t k) {
    if (pos + k > n)
      ok = false;
    else
      pos += k;
  }
  std::string str(size_t k) {
    if (pos + k > n)
      return ok = false, std::string();
    std::string s((const char*)(p + pos), k);
    pos += k;
    return s;
  }
};

static bool parseClassFile(const uint8_t* data, size_t len, JClass& c) {
  BinReader r{data, len};
  if (r.u4() != 0xCAFEBABEu)
    return false;
  r.skip(4);  // minor, major
  uint16_t cpCount = r.u2();
  c.cp.assign(cpCount, CpEntry{});
  for (uint16_t i = 1; i < cpCount && r.ok; i++) {
    uint8_t tag = r.u1();
    c.cp[i].tag = tag;
    if (tag == CP_Utf8)
      c.cp[i].str = r.str(r.u2());
    else if (tag == CP_Integer)
      c.cp[i].i64 = (int32_t)r.u4();
    else if (tag == CP_Float) {
      uint32_t b = r.u4();
      memcpy(&c.cp[i].f32, &b, 4);
    } else if (tag == CP_Long) {
      c.cp[i].i64 = (int64_t)r.u8();
      i++;
    } else if (tag == CP_Double) {
      uint64_t b = r.u8();
      memcpy(&c.cp[i].f64, &b, 8);
      i++;
    } else if (tag == CP_Class || tag == CP_String || tag == CP_MethodType || tag == CP_Module || tag == CP_Package)
      c.cp[i].u1 = r.u2();
    else if ((tag >= CP_Fieldref && tag <= CP_NameAndType) || tag == CP_Dynamic || tag == CP_InvokeDynamic) {
      c.cp[i].u1 = r.u2();
      c.cp[i].u2 = r.u2();
    } else if (tag == CP_MethodHandle) {
      c.cp[i].u1 = r.u1();  // reference_kind
      c.cp[i].u2 = r.u2();  // reference_index
    } else
      return false;
  }
  c.flags = r.u2();
  c.isInterface = (c.flags & 0x0200u) != 0;
  c.isAbstract = (c.flags & 0x0400u) != 0 || c.isInterface;
  uint16_t thisCls = r.u2(), superCls = r.u2();
  c.name = c.className(thisCls);
  c.superName = superCls ? c.className(superCls) : "";
  for (uint16_t ni = r.u2(); ni-- && r.ok;)
    c.ifaceNames.push_back(c.className(r.u2()));

  for (uint16_t nf = r.u2(); nf-- && r.ok;) {
    JField f;
    f.flags = r.u2();
    f.name = c.utf8(r.u2());
    f.desc = c.utf8(r.u2());
    f.isStatic = (f.flags & 0x0008u) != 0;
    size_t p = 0;
    f.ty = parseFieldType(f.desc, p, &f.size, &f.isSigned);
    for (uint16_t na = r.u2(); na-- && r.ok;) {
      std::string an = c.utf8(r.u2());
      uint32_t alen = r.u4();
      size_t end = r.pos + alen;
      if (an == "ConstantValue" && alen == 2)
        f.constValIdx = r.u2();
      if (end <= r.n)
        r.pos = end;
      else
        r.ok = false;
    }
    c.fields.push_back(std::move(f));
  }

  for (uint16_t nm = r.u2(); nm-- && r.ok;) {
    JMethod m;
    m.flags = r.u2();
    m.name = c.utf8(r.u2());
    m.desc = c.utf8(r.u2());
    m.isStatic = (m.flags & 0x0008u) != 0;
    m.isAbstract = (m.flags & 0x0400u) != 0;
    m.isPrivate = (m.flags & 0x0002u) != 0;
    parseMethodDesc(m.desc, m.params, m.ret, &m.paramRaw);
    for (uint16_t na = r.u2(); na-- && r.ok;) {
      std::string an = c.utf8(r.u2());
      uint32_t alen = r.u4();
      size_t end = r.pos + alen;
      if (an == "Code") {
        m.maxStack = r.u2();
        m.maxLocals = r.u2();
        uint32_t clen = r.u4();
        if (r.pos + clen <= r.n) {
          m.code.assign(r.p + r.pos, r.p + r.pos + clen);
          r.pos += clen;
        } else
          r.ok = false;
        uint16_t exLen = r.u2();
        for (uint16_t ei = 0; ei < exLen && r.ok; ei++) {
          JExceptionHandler eh;
          eh.startPc = r.u2();
          eh.endPc = r.u2();
          eh.handlerPc = r.u2();
          eh.catchType = r.u2();
          m.exHandlers.push_back(eh);
        }
      }
      if (end <= r.n)
        r.pos = end;
      else
        r.ok = false;
    }
    if (m.name == "<clinit>" && m.desc == "()V" && !m.code.empty())
      c.hasClinit = true;
    c.methods.push_back(std::move(m));
  }

  // Class-level attributes (BootstrapMethods).
  for (uint16_t na = r.u2(); na-- && r.ok;) {
    std::string an = c.utf8(r.u2());
    uint32_t alen = r.u4();
    size_t end = r.pos + alen;
    if (an == "BootstrapMethods") {
      uint16_t nbm = r.u2();
      c.bootstrapMethods.resize(nbm);
      for (uint16_t bi = 0; bi < nbm && r.ok; bi++) {
        c.bootstrapMethods[bi].methodHandleIdx = r.u2();
        uint16_t nargs = r.u2();
        c.bootstrapMethods[bi].args.resize(nargs);
        for (uint16_t ai = 0; ai < nargs && r.ok; ai++)
          c.bootstrapMethods[bi].args[ai] = r.u2();
      }
    }
    if (end <= r.n)
      r.pos = end;
    else
      r.ok = false;
  }
  return r.ok;
}

struct JvmRuntime {
  std::vector<std::unique_ptr<JClass>> classes;
  std::unordered_map<std::string, JClass*> classMap;
  std::vector<std::string> classPaths;
  bool jitEnabled = false;

  // Cached built-in classes.
  JClass *clsObject = nullptr, *clsString = nullptr, *clsStringBuilder = nullptr, *clsClass = nullptr;
  JClass *clsPrintStream = nullptr, *clsSystem = nullptr, *clsMath = nullptr, *clsArrays = nullptr;
  JClass *clsInteger = nullptr, *clsLong = nullptr, *clsDouble = nullptr, *clsFloat = nullptr;
  JClass *clsBoolean = nullptr, *clsCharacter = nullptr, *clsEnum = nullptr;
  JClass *clsThrowable = nullptr, *clsException = nullptr, *clsRuntimeException = nullptr;
  JClass *clsIterable = nullptr, *clsCollection = nullptr, *clsList = nullptr, *clsSet = nullptr;
  JClass *clsMap = nullptr, *clsIterator = nullptr, *clsComparator = nullptr, *clsRunnable = nullptr;
  JClass *clsArrayList = nullptr, *clsItr = nullptr, *clsHashMap = nullptr, *clsHashSet = nullptr, *clsRandom = nullptr;
  std::vector<std::unique_ptr<JLambdaInfo>> lambdas;
  std::unordered_map<uint64_t, JLambdaInfo*> lambdaSiteMap;

  JvmRuntime() { initBuiltins(); }

  JClass* addBuiltin(const std::string& name, JClass* super, bool isIface = false) {
    auto c = std::make_unique<JClass>();
    c->name = name;
    c->superCls = super;
    c->superName = super ? super->name : "";
    c->isBuiltin = true;
    c->isInterface = isIface;
    c->isAbstract = isIface;
    c->clinitDone = true;
    c->layoutDone = true;
    c->gapUsed = true;
    c->instSize = super ? super->instSize : (uint32_t)sizeof(JHeader);
    if (super) {
      c->refFieldOffsets = super->refFieldOffsets;
      c->vtable = super->vtable;
    }
    JClass* ptr = c.get();
    if (super)
      super->subclasses.push_back(ptr);
    classMap[name] = ptr;
    classes.push_back(std::move(c));
    return ptr;
  }

  void addBuiltinField(JClass* c, const std::string& nm, const std::string& desc) {
    JField f;
    f.name = nm;
    f.desc = desc;
    size_t p = 0;
    f.ty = parseFieldType(desc, p, &f.size, &f.isSigned);
    uint32_t off = (c->instSize + f.size - 1u) & ~(uint32_t)(f.size - 1u);
    f.offset = off;
    c->instSize = (off + f.size + 7u) & ~7u;
    if (f.ty == JT_REF)
      c->refFieldOffsets.push_back(f.offset);
    c->fields.push_back(std::move(f));
  }

  void initBuiltins() {
    clsObject = addBuiltin("java/lang/Object", nullptr);
    clsString = addBuiltin("java/lang/String", clsObject);
    clsStringBuilder = addBuiltin("java/lang/StringBuilder", clsObject);
    clsStringBuilder->instSize = (uint32_t)(sizeof(JHeader) + sizeof(JStrBufBody));
    addBuiltin("java/lang/StringBuffer", clsObject)->instSize = clsStringBuilder->instSize;
    clsClass = addBuiltin("java/lang/Class", clsObject);
    clsClass->instSize = (uint32_t)(sizeof(JHeader) + sizeof(JClassObjBody));
    clsPrintStream = addBuiltin("java/io/PrintStream", clsObject);
    clsSystem = addBuiltin("java/lang/System", clsObject);
    clsMath = addBuiltin("java/lang/Math", clsObject);
    clsArrays = addBuiltin("java/util/Arrays", clsObject);
    addBuiltin("java/lang/CharSequence", clsObject, true);
    addBuiltin("java/lang/Comparable", clsObject, true);
    addBuiltin("java/io/Serializable", clsObject, true);
    addBuiltin("java/lang/Cloneable", clsObject, true);
    addBuiltin("java/lang/Number", clsObject);

    JClass* clsNumber = classMap["java/lang/Number"];
    clsInteger = addBuiltin("java/lang/Integer", clsNumber);
    addBuiltinField(clsInteger, "value", "I");
    clsLong = addBuiltin("java/lang/Long", clsNumber);
    addBuiltinField(clsLong, "value", "J");
    clsDouble = addBuiltin("java/lang/Double", clsNumber);
    addBuiltinField(clsDouble, "value", "D");
    clsFloat = addBuiltin("java/lang/Float", clsNumber);
    addBuiltinField(clsFloat, "value", "F");
    clsBoolean = addBuiltin("java/lang/Boolean", clsObject);
    addBuiltinField(clsBoolean, "value", "Z");
    clsCharacter = addBuiltin("java/lang/Character", clsObject);
    addBuiltinField(clsCharacter, "value", "C");

    clsThrowable = addBuiltin("java/lang/Throwable", clsObject);
    addBuiltinField(clsThrowable, "detailMessage", "Ljava/lang/String;");
    clsException = addBuiltin("java/lang/Exception", clsThrowable);
    clsRuntimeException = addBuiltin("java/lang/RuntimeException", clsException);
    addBuiltin("java/lang/NullPointerException", clsRuntimeException);
    JClass* ioobe = addBuiltin("java/lang/IndexOutOfBoundsException", clsRuntimeException);
    addBuiltin("java/lang/ArrayIndexOutOfBoundsException", ioobe);
    addBuiltin("java/lang/StringIndexOutOfBoundsException", ioobe);
    addBuiltin("java/lang/ArithmeticException", clsRuntimeException);
    addBuiltin("java/lang/ClassCastException", clsRuntimeException);
    JClass* iae = addBuiltin("java/lang/IllegalArgumentException", clsRuntimeException);
    addBuiltin("java/lang/NumberFormatException", iae);
    addBuiltin("java/lang/NegativeArraySizeException", clsRuntimeException);
    addBuiltin("java/lang/UnsupportedOperationException", clsRuntimeException);
    addBuiltin("java/lang/IllegalStateException", clsRuntimeException);
    addBuiltin("java/lang/Error", clsThrowable);
    addBuiltin("java/lang/AssertionError", classMap["java/lang/Error"]);
    addBuiltin("java/util/NoSuchElementException", clsRuntimeException);

    clsEnum = addBuiltin("java/lang/Enum", clsObject);
    addBuiltinField(clsEnum, "name", "Ljava/lang/String;");
    addBuiltinField(clsEnum, "ordinal", "I");

    clsIterable = addBuiltin("java/lang/Iterable", clsObject, true);
    clsCollection = addBuiltin("java/util/Collection", clsObject, true);
    clsCollection->interfaces.push_back(clsIterable);
    clsList = addBuiltin("java/util/List", clsObject, true);
    clsList->interfaces.push_back(clsCollection);
    clsSet = addBuiltin("java/util/Set", clsObject, true);
    clsSet->interfaces.push_back(clsCollection);
    clsMap = addBuiltin("java/util/Map", clsObject, true);
    clsIterator = addBuiltin("java/util/Iterator", clsObject, true);
    clsComparator = addBuiltin("java/util/Comparator", clsObject, true);
    clsRunnable = addBuiltin("java/lang/Runnable", clsObject, true);

    clsArrayList = addBuiltin("java/util/ArrayList", clsObject);
    clsArrayList->interfaces.push_back(clsList);
    clsArrayList->interfaces.push_back(clsSet);  // also backs HashMap.keySet()
    addBuiltinField(clsArrayList, "data", "[Ljava/lang/Object;");
    addBuiltinField(clsArrayList, "size", "I");

    clsItr = addBuiltin("java/util/ArrayList$Itr", clsObject);
    clsItr->interfaces.push_back(clsIterator);
    addBuiltinField(clsItr, "arr", "[Ljava/lang/Object;");
    addBuiltinField(clsItr, "idx", "I");
    addBuiltinField(clsItr, "len", "I");

    clsHashMap = addBuiltin("java/util/HashMap", clsObject);
    clsHashMap->interfaces.push_back(clsMap);
    addBuiltinField(clsHashMap, "keys", "[Ljava/lang/Object;");
    addBuiltinField(clsHashMap, "vals", "[Ljava/lang/Object;");
    addBuiltinField(clsHashMap, "hashes", "[I");
    addBuiltinField(clsHashMap, "states", "[B");
    addBuiltinField(clsHashMap, "size", "I");
    addBuiltinField(clsHashMap, "used", "I");

    clsHashSet = addBuiltin("java/util/HashSet", clsObject);
    clsHashSet->interfaces.push_back(clsSet);
    addBuiltinField(clsHashSet, "map", "Ljava/util/HashMap;");

    clsRandom = addBuiltin("java/util/Random", clsObject);
    addBuiltinField(clsRandom, "seed", "J");
  }

  void addClassPath(const std::string& cp) {
    size_t pos = 0;
    while (pos <= cp.size()) {
      size_t col = cp.find(':', pos);
      std::string dir = col == std::string::npos ? cp.substr(pos) : cp.substr(pos, col - pos);
      if (!dir.empty() && std::find(classPaths.begin(), classPaths.end(), dir) == classPaths.end())
        classPaths.push_back(dir);
      if (col == std::string::npos)
        break;
      pos = col + 1;
    }
  }

  void finalizeLayout(JClass* c) {
    if (!c || c->layoutDone)
      return;
    c->layoutDone = true;
    if (!c->superName.empty()) {
      c->superCls = resolveClass(c->superName);
      if (!c->superCls)
        c->superCls = clsObject;
    } else if (c != clsObject)
      c->superCls = clsObject;

    if (c->superCls) {
      finalizeLayout(c->superCls);
      c->superCls->subclasses.push_back(c);
    }
    for (const std::string& iname : c->ifaceNames) {
      JClass* ic = resolveClass(iname);
      if (!ic)
        ic = addBuiltin(iname, clsObject, true);
      c->interfaces.push_back(ic);
      ic->subclasses.push_back(c);
    }

    uint32_t off = c->superCls ? c->superCls->instSize : (uint32_t)sizeof(JHeader);
    c->gapUsed = c->superCls && c->superCls != clsObject ? c->superCls->gapUsed : false;
    if (c->superCls)
      c->refFieldOffsets = c->superCls->refFieldOffsets;

    for (JField& f : c->fields) {
      if (f.isStatic) {
        f.offset = (uint32_t)c->statics.size();
        uint64_t initVal = 0;
        if (f.constValIdx && f.constValIdx < c->cp.size()) {
          const CpEntry& ce = c->cp[f.constValIdx];
          if (ce.tag == CP_Integer)
            initVal = (uint64_t)(int64_t)(int32_t)ce.i64;
          else if (ce.tag == CP_Long)
            initVal = (uint64_t)ce.i64;
          else if (ce.tag == CP_Float) {
            uint32_t b = 0;
            memcpy(&b, &ce.f32, 4);
            initVal = b;
          } else if (ce.tag == CP_Double)
            memcpy(&initVal, &ce.f64, 8);
          else if (ce.tag == CP_String)
            initVal = (uint64_t)(uintptr_t)jvmInternString(c->utf8((uint16_t)ce.u1));
        }
        c->statics.push_back(initVal);
        c->staticTypes.push_back(f.ty);
      } else if (!c->gapUsed && f.size <= 4 && f.ty != JT_REF) {
        f.offset = 4;
        c->gapUsed = true;
      } else {
        off = (off + f.size - 1u) & ~(uint32_t)(f.size - 1u);
        f.offset = off;
        off += f.size;
        if (f.ty == JT_REF)
          c->refFieldOffsets.push_back(f.offset);
      }
    }
    c->instSize = (off + 7u) & ~7u;

    // Build vtable inheriting from superclass and default interface methods.
    if (c->superCls)
      c->vtable = c->superCls->vtable;
    auto addVtableMethod = [&](JMethod& m, JClass* owner, bool overrideExisting) {
      for (uint32_t i = 0; i < c->vtable.size(); i++) {
        if (c->vtable[i].name == m.name && c->vtable[i].desc == m.desc) {
          if (overrideExisting) {
            c->vtable[i].method = &m;
            c->vtable[i].owner = owner;
            m.vtableIdx = i;
          }
          return;
        }
      }
      m.vtableIdx = (uint32_t)c->vtable.size();
      c->vtable.push_back({m.name, m.desc, &m, owner});
    };
    for (JClass* ic : c->interfaces) {
      for (VTableEntry& ve : ic->vtable)
        if (ve.method && !ve.method->isAbstract && !ve.method->code.empty())
          addVtableMethod(*ve.method, ve.owner, false);
    }
    for (JMethod& m : c->methods) {
      m.owner = c;
      if (m.isStatic || m.isPrivate || m.name == "<init>" || m.name == "<clinit>")
        continue;
      addVtableMethod(m, c, true);
    }
  }

  JClass* loadBytes(const uint8_t* data, size_t len) {
    auto cls = std::make_unique<JClass>();
    if (!parseClassFile(data, len, *cls))
      return nullptr;
    if (auto it = classMap.find(cls->name); it != classMap.end())
      return it->second;
    JClass* ptr = cls.get();
    classMap[ptr->name] = ptr;
    classes.push_back(std::move(cls));
    finalizeLayout(ptr);
    return ptr;
  }

  JClass* loadFile(const char* path) {
    FILE* f = fopen(path, "rb");
    if (!f)
      return nullptr;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz <= 0)
      return fclose(f), nullptr;
    std::vector<uint8_t> buf((size_t)sz);
    size_t got = fread(buf.data(), 1, (size_t)sz, f);
    fclose(f);
    return got == (size_t)sz ? loadBytes(buf.data(), buf.size()) : nullptr;
  }

  JClass* resolveArrayClass(const std::string& name) {
    if (auto it = classMap.find(name); it != classMap.end())
      return it->second;
    auto c = std::make_unique<JClass>();
    c->name = name;
    c->superCls = clsObject;
    c->superName = "java/lang/Object";
    c->isBuiltin = true;
    c->isArray = true;
    c->clinitDone = true;
    c->layoutDone = true;
    c->gapUsed = true;
    c->instSize = sizeof(JHeader);
    std::string elem = name.substr(1);
    if (!elem.empty()) {
      if (elem[0] == '[') {
        c->elemAtype = HK_REF_ARRAY;
        c->elemCls = resolveArrayClass(elem);
      } else if (elem[0] == 'L' && elem.back() == ';') {
        c->elemAtype = HK_REF_ARRAY;
        std::string inner = elem.substr(1, elem.size() - 2);
        c->elemCls = resolveClass(inner);
        if (!c->elemCls)
          c->elemCls = clsObject;
      } else {
        c->elemAtype = descToAtype(elem[0]);
      }
    }
    JClass* ptr = c.get();
    classMap[name] = ptr;
    classes.push_back(std::move(c));
    return ptr;
  }

  JClass* resolveClass(const std::string& rawName) {
    if (rawName.empty())
      return nullptr;
    if (auto it = classMap.find(rawName); it != classMap.end())
      return it->second;
    if (rawName[0] == '[')
      return resolveArrayClass(rawName);
    for (const std::string& dir : classPaths) {
      std::string full = dir + "/" + rawName + ".class";
      if (JClass* loaded = loadFile(full.c_str()))
        return loaded;
    }
    return nullptr;
  }

  // Transitively load all user classes referenced by loaded classes' constant pools.
  void loadTransitive() {
    for (size_t i = 0; i < classes.size(); i++) {
      JClass* c = classes[i].get();
      if (c->isBuiltin)
        continue;
      std::vector<std::string> refs;
      for (const CpEntry& e : c->cp) {
        if (e.tag == CP_Class) {
          std::string nm = c->utf8((uint16_t)e.u1);
          if (!nm.empty())
            refs.push_back(nm);
        }
      }
      for (const std::string& nm : refs)
        resolveClass(nm);
    }
  }

  JClass* findClass(const std::string& n) { return resolveClass(n); }

  JMethod* findOwnMethod(JClass* c, const std::string& n, const std::string& d) {
    if (c)
      for (auto& m : c->methods)
        if (m.name == n && (d.empty() || m.desc == d))
          return &m;
    return nullptr;
  }

  JMethod* findMethod(JClass* c, const std::string& n, const std::string& d) {
    for (JClass* cur = c; cur; cur = cur->superCls)
      if (JMethod* m = findOwnMethod(cur, n, d))
        return m;
    return nullptr;
  }

  JMethod* findIfaceDefaultMethod(JClass* c, const std::string& n, const std::string& d) {
    if (!c)
      return nullptr;
    for (JClass* ic : c->interfaces) {
      if (JMethod* m = findOwnMethod(ic, n, d); m && !m->isAbstract && !m->code.empty())
        return m;
      if (JMethod* m = findIfaceDefaultMethod(ic, n, d))
        return m;
    }
    return c->superCls ? findIfaceDefaultMethod(c->superCls, n, d) : nullptr;
  }

  JMethod* findVirtualMethod(JClass* dynCls, const std::string& n, const std::string& d) {
    if (!dynCls)
      return nullptr;
    for (const VTableEntry& ve : dynCls->vtable)
      if (ve.name == n && ve.desc == d && ve.method && !ve.method->isAbstract)
        return ve.method;
    if (JMethod* m = findMethod(dynCls, n, d); m && !m->isAbstract)
      return m;
    return findIfaceDefaultMethod(dynCls, n, d);
  }

  JField* findField(JClass* c, const std::string& n, JClass** ownerOut = nullptr) {
    for (JClass* cur = c; cur; cur = cur->superCls) {
      for (auto& f : cur->fields)
        if (f.name == n) {
          if (ownerOut)
            *ownerOut = cur;
          return &f;
        }
      for (JClass* ic : cur->interfaces)
        if (JField* f = findField(ic, n, ownerOut))
          return f;
    }
    return nullptr;
  }

  bool isAssignableFrom(JClass* target, JClass* src) const {
    if (!target || !src)
      return false;
    if (target == src || target == clsObject)
      return true;
    if (target->isArray && src->isArray) {
      if (target->elemAtype != src->elemAtype)
        return false;
      if (target->elemAtype != HK_REF_ARRAY)
        return true;
      return isAssignableFrom(target->elemCls, src->elemCls);
    }
    for (JClass* cur = src; cur; cur = cur->superCls) {
      if (cur == target)
        return true;
      for (JClass* ic : cur->interfaces)
        if (isAssignableFrom(target, ic))
          return true;
    }
    return false;
  }

  // Synthesize or return cached JLambdaInfo for a LambdaMetafactory invokedynamic site.
  JLambdaInfo* getOrCreateLambdaInfo(JClass& cls, uint16_t cpIdx) {
    uint64_t key = ((uint64_t)(uintptr_t)&cls << 16) ^ (uint64_t)cpIdx;
    if (auto it = lambdaSiteMap.find(key); it != lambdaSiteMap.end())
      return it->second;
    if (cpIdx >= cls.cp.size() || cls.cp[cpIdx].tag != CP_InvokeDynamic)
      return nullptr;
    const CpEntry& indy = cls.cp[cpIdx];
    if (indy.u1 >= cls.bootstrapMethods.size())
      return nullptr;
    const BootstrapMethod& bm = cls.bootstrapMethods[indy.u1];
    std::string bCls, bNm, bDesc;
    if (bm.methodHandleIdx < cls.cp.size() && cls.cp[bm.methodHandleIdx].tag == CP_MethodHandle)
      cls.memberRef((uint16_t)cls.cp[bm.methodHandleIdx].u2, bCls, bNm, bDesc);
    if (bCls != "java/lang/invoke/LambdaMetafactory" || bm.args.size() < 3)
      return nullptr;

    auto info = std::make_unique<JLambdaInfo>();
    std::string indyDesc;
    cls.nameAndType((uint16_t)indy.u2, info->samName, indyDesc);
    JType indyRet = JT_VOID;
    parseMethodDesc(indyDesc, info->capTypes, indyRet, &info->capRaw);
    size_t rp = indyDesc.find(')');
    std::string ifaceName = "java/lang/Object";
    if (rp != std::string::npos && rp + 2 < indyDesc.size() && indyDesc[rp + 1] == 'L') {
      size_t semi = indyDesc.find(';', rp + 2);
      if (semi != std::string::npos)
        ifaceName = indyDesc.substr(rp + 2, semi - (rp + 2));
    }
    info->ifaceCls = resolveClass(ifaceName);
    if (!info->ifaceCls)
      info->ifaceCls = addBuiltin(ifaceName, clsObject, true);

    if (bm.args[0] < cls.cp.size() && cls.cp[bm.args[0]].tag == CP_MethodType)
      info->samDesc = cls.utf8((uint16_t)cls.cp[bm.args[0]].u1);
    if (bm.args[2] < cls.cp.size() && cls.cp[bm.args[2]].tag == CP_MethodType)
      info->instDesc = cls.utf8((uint16_t)cls.cp[bm.args[2]].u1);
    parseMethodDesc(info->samDesc, info->samParams, info->samRet, &info->samRaw);
    parseMethodDesc(info->instDesc, info->instParams, info->instRet, &info->instRaw);
    size_t sp = info->samDesc.find(')');
    if (sp != std::string::npos && sp + 1 < info->samDesc.size())
      info->samRetRaw = info->samDesc[sp + 1];
    size_t ip = info->instDesc.find(')');
    if (ip != std::string::npos && ip + 1 < info->instDesc.size())
      info->instRetRaw = info->instDesc[ip + 1];

    if (bm.args[1] < cls.cp.size() && cls.cp[bm.args[1]].tag == CP_MethodHandle) {
      info->implKind = (uint8_t)cls.cp[bm.args[1]].u1;
      cls.memberRef((uint16_t)cls.cp[bm.args[1]].u2, info->implClsName, info->implMethodName, info->implMethodDesc);
      info->implCls = resolveClass(info->implClsName);
      if (info->implCls)
        info->implMethod = findMethod(info->implCls, info->implMethodName, info->implMethodDesc);
    }

    // Create a unique concrete synthetic class implementing ifaceCls for CHA/PIC dispatch.
    std::string synthName = cls.name + "$$Lambda$" + std::to_string(lambdas.size());
    JClass* sc = addBuiltin(synthName, clsObject, false);
    sc->isBuiltin = false;  // participates in CHA/PIC
    sc->interfaces.push_back(info->ifaceCls);
    info->ifaceCls->subclasses.push_back(sc);
    sc->lambdaInfo = info.get();
    info->synthCls = sc;

    // Check if direct RIR devirtualization & inlining is possible (no boxing/unboxing needed).
    if (info->implMethod && (info->implKind == 5 || info->implKind == 6 || info->implKind == 7)) {
      size_t expectArgs = info->implMethod->params.size() + (info->implMethod->isStatic ? 0 : 1);
      if (info->capTypes.size() + info->samParams.size() == expectArgs && info->samRet == info->implMethod->ret) {
        bool match = true;
        size_t pos = 0;
        auto checkTy = [&](JType have) {
          JType want = (!info->implMethod->isStatic && pos == 0)
                           ? JT_REF
                           : info->implMethod->params[pos - (info->implMethod->isStatic ? 0 : 1)];
          if (have != want)
            match = false;
          pos++;
        };
        for (JType t : info->capTypes)
          checkTy(t);
        for (JType t : info->samParams)
          checkTy(t);
        info->directJitOk = match;
      }
    }

    JLambdaInfo* ptr = info.get();
    lambdas.push_back(std::move(info));
    lambdaSiteMap[key] = ptr;
    return ptr;
  }

  // Class Hierarchy Analysis: gather all concrete loaded subclasses of `target`
  // and the concrete JMethod* (or lambda target) each dispatches to for (name, desc).
  struct ChaTarget {
    JClass* cls;
    JMethod* method;
    JLambdaInfo* lambda = nullptr;
  };
  void collectChaTargets(JClass* target, const std::string& name, const std::string& desc, std::vector<ChaTarget>& out) {
    out.clear();
    if (!target)
      return;
    for (auto& up : classes) {
      JClass* c = up.get();
      if (c->isAbstract || c->isInterface)
        continue;
      if (c->lambdaInfo) {
        if (isAssignableFrom(target, c) && c->lambdaInfo->samName == name && c->lambdaInfo->samDesc == desc)
          out.push_back({c, c->lambdaInfo->implMethod, c->lambdaInfo});
        continue;
      }
      if (c->isBuiltin)
        continue;
      if (!isAssignableFrom(target, c))
        continue;
      if (JMethod* m = findVirtualMethod(c, name, desc))
        out.push_back({c, m, nullptr});
    }
  }

  bool hasConcreteSubclass(JClass* c) const {
    if (!c)
      return false;
    for (JClass* sub : c->subclasses) {
      if (!sub->isAbstract && !sub->isInterface)
        return true;
      if (hasConcreteSubclass(sub))
        return true;
    }
    return false;
  }

  bool needsClinit(JClass* c) const {
    for (JClass* cur = c; cur; cur = cur->superCls)
      if (cur->hasClinit && !cur->clinitDone)
        return true;
    return false;
  }
};

// --- GC Collect Implementation ---

__attribute__((noinline)) void GcHeap::collect() {
  syncFastBumps();
  gcRuns++;
  bytesSinceGc = 0;

  // Flush callee-saved registers onto C stack.
  jmp_buf regs;
  setjmp(regs);
  volatile uintptr_t sp = (uintptr_t)&regs;

  std::vector<JHeader*> wl;
  wl.reserve(4096);

  // 1. Conservative C stack scan.
  uintptr_t spVal = sp;
  uintptr_t lo = std::min<uintptr_t>(spVal, gStackBottom);
  uintptr_t hi = std::max<uintptr_t>(spVal, gStackBottom);
  lo &= ~(uintptr_t)(sizeof(uintptr_t) - 1);
  for (uintptr_t p = lo; p + sizeof(uintptr_t) <= hi; p += sizeof(uintptr_t)) {
    uintptr_t word = 0;
    memcpy(&word, (const void*)p, sizeof(word));
    markAddr(word, wl);
  }

  // 2. Exact roots: interpreter frames, globals, caches, statics, interned strings, Class objects.
  for (InterpFrame* f = gInterpTop; f; f = f->prev) {
    for (const JVal& v : *f->loc)
      if (v.ty == JT_REF)
        markAddr((uintptr_t)v.p(), wl);
    for (const JVal& v : *f->stk)
      if (v.ty == JT_REF)
        markAddr((uintptr_t)v.p(), wl);
  }
  markExact(gPendingExc, wl);
  markExact(gSystemOut, wl);
  markExact(gSystemErr, wl);
  for (JHeader* h : gIntCache)
    markExact(h, wl);
  for (JHeader* h : gBoolCache)
    markExact(h, wl);
  for (auto& kv : internedStrings)
    markExact(kv.second, wl);
  if (gRt) {
    for (auto& cp : gRt->classes) {
      JClass* c = cp.get();
      markExact(c->classObj, wl);
      for (size_t i = 0; i < c->statics.size(); i++)
        if (i < c->staticTypes.size() && c->staticTypes[i] == JT_REF)
          markAddr((uintptr_t)c->statics[i], wl);
    }
  }

  // 3. Exact heap tracing.
  while (!wl.empty()) {
    JHeader* h = wl.back();
    wl.pop_back();
    uint32_t k = h->kind & ~kLargeFlag;
    if (k == HK_OBJ) {
      if (JClass* c = h->cls) {
        uint8_t* base = (uint8_t*)h;
        for (uint32_t off : c->refFieldOffsets) {
          JHeader* child = nullptr;
          memcpy(&child, base + off, sizeof(child));
          markExact(child, wl);
        }
      }
    } else if (k == HK_REF_ARRAY) {
      JHeader** elems = (JHeader**)(h + 1);
      for (int32_t i = 0; i < h->len; i++)
        markExact(elems[i], wl);
    } else if (k == HK_STRBUF) {
      JStrBufBody* sb = (JStrBufBody*)(h + 1);
      markExact(sb->buf, wl);
    } else if (k == HK_LAMBDA) {
      JLambdaBody* lb = (JLambdaBody*)(h + 1);
      if (lb->info) {
        uint64_t* caps = (uint64_t*)(lb + 1);
        for (size_t i = 0; i < lb->info->capTypes.size(); i++)
          if (lb->info->capTypes[i] == JT_REF)
            markAddr((uintptr_t)caps[i], wl);
      }
    }
  }

  // 4. Sweep small slabs and rebuild size-class free lists & fast bumps.
  size_t liveBytes = 0;
  for (auto& c : classes) {
    c.freeHead = nullptr;
    c.activeSlab = nullptr;
  }
  for (auto& fb : fastBump) {
    fb.ptr = nullptr;
    fb.end = nullptr;
  }
  emptySlabs.clear();

  size_t maxCachedEmpty = std::max<size_t>(512, gcThreshold / kSlabSize + 64);
  std::vector<SlabHeader*> keptSlabs;
  keptSlabs.reserve(slabs.size());
  for (SlabHeader* sh : slabs) {
    if (!sh->slotSize) {
      if (emptySlabs.size() < maxCachedEmpty) {
        emptySlabs.push_back(sh);
        keptSlabs.push_back(sh);
      } else
        free(sh);
      continue;
    }
    uint32_t nWords = (sh->bump + 63u) >> 6;
    uint32_t liveSlots = 0;
    for (uint32_t w = 0; w < nWords; w++) {
      sh->allocBits[w] &= sh->markBits[w];
      sh->markBits[w] = 0;
      liveSlots += (uint32_t)__builtin_popcountll(sh->allocBits[w]);
    }
    if (liveSlots == 0) {
      sh->slotSize = 0;
      sh->bump = 0;
      if (emptySlabs.size() < maxCachedEmpty) {
        emptySlabs.push_back(sh);
        keptSlabs.push_back(sh);
      } else
        free(sh);
      continue;
    }
    keptSlabs.push_back(sh);
    liveBytes += (size_t)liveSlots * sh->slotSize;
    SizeClass& sc = classes[sh->sizeClass];
    if (!sc.activeSlab && sh->bump < sh->capacity)
      installBumpSlab(sh->sizeClass, sh);
    uint8_t* dataBase = (uint8_t*)sh + kSlabDataOff;
    for (uint32_t w = 0; w < nWords; w++) {
      uint64_t freeMask = ~sh->allocBits[w];
      uint32_t baseIdx = w << 6;
      if (baseIdx + 64 > sh->bump) {
        uint32_t rem = sh->bump - baseIdx;
        freeMask &= rem >= 64 ? ~0ULL : ((1ULL << rem) - 1ULL);
      }
      while (freeMask) {
        uint32_t bit = (uint32_t)__builtin_ctzll(freeMask);
        freeMask &= freeMask - 1;
        uint32_t idx = baseIdx + bit;
        FreeNode* fn = (FreeNode*)(dataBase + (size_t)idx * sh->slotSize);
        fn->next = sc.freeHead;
        fn->slotIdx = idx;
        sc.freeHead = fn;
      }
    }
  }
  slabs.swap(keptSlabs);

  // 5. Sweep large objects.
  size_t writeIdx = 0;
  for (size_t i = 0; i < largeObjs.size(); i++)
    if (largeObjs[i].marked) {
      largeObjs[i].marked = false;
      liveBytes += largeObjs[i].bytes;
      largeObjs[writeIdx++] = largeObjs[i];
    } else
      free(largeObjs[i].ptr);
  largeObjs.resize(writeIdx);

  gcThreshold = std::max<size_t>(32 * 1024 * 1024, liveBytes * 3);
}

// --- Allocation & Runtime Object Helpers ---

static JHeader* jvmNewObjRaw(JClass* cls) {
  JHeader* h = (JHeader*)gHeap.allocRaw(cls->instSize, HK_OBJ);
  h->len = 0;
  h->cls = cls;
  return h;
}
static void* jvmNewObj(void* clsPtr) { return jvmNewObjRaw((JClass*)clsPtr); }

static void* jvmNewArray(int32_t atype, int32_t len) {
  if (len < 0)
    jvmThrowNew("java/lang/NegativeArraySizeException", std::to_string(len));
  size_t total = sizeof(JHeader) + (size_t)len * atypeSize((uint8_t)atype);
  JHeader* h = (JHeader*)gHeap.allocRaw(total, (uint32_t)atype);
  h->len = len;
  h->cls = gRt ? gRt->resolveArrayClass(atypeArrayName((uint8_t)atype)) : nullptr;
  return h;
}

static void* jvmNewRefArray(void* arrClsPtr, int32_t len) {
  if (len < 0)
    jvmThrowNew("java/lang/NegativeArraySizeException", std::to_string(len));
  size_t total = sizeof(JHeader) + (size_t)len * sizeof(void*);
  JHeader* h = (JHeader*)gHeap.allocRaw(total, HK_REF_ARRAY);
  h->len = len;
  h->cls = (JClass*)arrClsPtr;
  return h;
}

static JHeader* jvmNewMultiArrayRec(JClass* arrCls, const int32_t* dims, int32_t ndims) {
  int32_t len = dims[0];
  if (ndims == 1) {
    if (arrCls->elemAtype != HK_REF_ARRAY)
      return (JHeader*)jvmNewArray((int32_t)arrCls->elemAtype, len);
    return (JHeader*)jvmNewRefArray(arrCls, len);
  }
  JHeader* arr = (JHeader*)jvmNewRefArray(arrCls, len);
  JHeader** elems = (JHeader**)(arr + 1);
  for (int32_t i = 0; i < len; i++)
    elems[i] = jvmNewMultiArrayRec(arrCls->elemCls, dims + 1, ndims - 1);
  return arr;
}

static void* jvmMultiNewArray(void* arrClsPtr, const int32_t* dims, int32_t ndims) {
  for (int32_t i = 0; i < ndims; i++)
    if (dims[i] < 0)
      jvmThrowNew("java/lang/NegativeArraySizeException", std::to_string(dims[i]));
  return jvmNewMultiArrayRec((JClass*)arrClsPtr, dims, ndims);
}

static JHeader* jvmNewString(const char* s, size_t len) {
  JHeader* h = (JHeader*)gHeap.allocRaw(sizeof(JHeader) + len + 1, HK_STRING);
  h->len = (int32_t)len;
  h->cls = gRt ? gRt->clsString : nullptr;
  if (len)
    memcpy(h + 1, s, len);
  ((char*)(h + 1))[len] = '\0';
  return h;
}

static JHeader* jvmInternString(const std::string& s) {
  auto it = gHeap.internedStrings.find(s);
  if (it != gHeap.internedStrings.end())
    return it->second;
  JHeader* h = jvmNewString(s.data(), s.size());
  gHeap.internedStrings.emplace(s, h);
  return h;
}

static JHeader* jvmClassObj(JClass* cls) {
  if (!cls)
    return nullptr;
  if (!cls->classObj) {
    JHeader* h = (JHeader*)gHeap.allocRaw(sizeof(JHeader) + sizeof(JClassObjBody));
    h->kind = HK_CLASS;
    h->cls = gRt ? gRt->clsClass : nullptr;
    ((JClassObjBody*)(h + 1))->target = cls;
    cls->classObj = h;
  }
  return cls->classObj;
}

static void* jvmBoxInt(int32_t v) {
  if (v >= -128 && v <= 127) {
    JHeader*& slot = gIntCache[v + 128];
    if (!slot) {
      slot = jvmNewObjRaw(gRt->clsInteger);
      memcpy((uint8_t*)slot + gRt->clsInteger->fields[0].offset, &v, 4);
    }
    return slot;
  }
  JHeader* h = jvmNewObjRaw(gRt->clsInteger);
  memcpy((uint8_t*)h + gRt->clsInteger->fields[0].offset, &v, 4);
  return h;
}
static void* jvmBoxLong(int64_t v) {
  JHeader* h = jvmNewObjRaw(gRt->clsLong);
  memcpy((uint8_t*)h + gRt->clsLong->fields[0].offset, &v, 8);
  return h;
}
static void* jvmBoxDouble(double v) {
  JHeader* h = jvmNewObjRaw(gRt->clsDouble);
  memcpy((uint8_t*)h + gRt->clsDouble->fields[0].offset, &v, 8);
  return h;
}
static void* jvmBoxFloat(float v) {
  JHeader* h = jvmNewObjRaw(gRt->clsFloat);
  memcpy((uint8_t*)h + gRt->clsFloat->fields[0].offset, &v, 4);
  return h;
}
static void* jvmBoxBool(int32_t v) {
  int idx = v ? 1 : 0;
  JHeader*& slot = gBoolCache[idx];
  if (!slot) {
    slot = jvmNewObjRaw(gRt->clsBoolean);
    *((uint8_t*)slot + gRt->clsBoolean->fields[0].offset) = (uint8_t)idx;
  }
  return slot;
}
static void* jvmBoxChar(int32_t v) {
  JHeader* h = jvmNewObjRaw(gRt->clsCharacter);
  uint16_t c = (uint16_t)v;
  memcpy((uint8_t*)h + gRt->clsCharacter->fields[0].offset, &c, 2);
  return h;
}

static int32_t jvmUnboxInt(void* p) {
  if (!p)
    jvmThrowNew("java/lang/NullPointerException", "");
  int32_t v = 0;
  memcpy(&v, (uint8_t*)p + gRt->clsInteger->fields[0].offset, 4);
  return v;
}
static int64_t jvmUnboxLong(void* p) {
  if (!p)
    jvmThrowNew("java/lang/NullPointerException", "");
  int64_t v = 0;
  memcpy(&v, (uint8_t*)p + gRt->clsLong->fields[0].offset, 8);
  return v;
}
static double jvmUnboxDouble(void* p) {
  if (!p)
    jvmThrowNew("java/lang/NullPointerException", "");
  double v = 0;
  memcpy(&v, (uint8_t*)p + gRt->clsDouble->fields[0].offset, 8);
  return v;
}
static float jvmUnboxFloat(void* p) {
  if (!p)
    jvmThrowNew("java/lang/NullPointerException", "");
  float v = 0;
  memcpy(&v, (uint8_t*)p + gRt->clsFloat->fields[0].offset, 4);
  return v;
}
static int32_t jvmUnboxBool(void* p) {
  if (!p)
    jvmThrowNew("java/lang/NullPointerException", "");
  return *((uint8_t*)p + gRt->clsBoolean->fields[0].offset) ? 1 : 0;
}
static int32_t jvmUnboxChar(void* p) {
  if (!p)
    jvmThrowNew("java/lang/NullPointerException", "");
  uint16_t v = 0;
  memcpy(&v, (uint8_t*)p + gRt->clsCharacter->fields[0].offset, 2);
  return v;
}

// --- Exception Throwing ---

static void jvmThrowObj(void* excObj) {
  if (!excObj)
    jvmThrowNew("java/lang/NullPointerException", "Cannot throw null exception");
  gPendingExc = (JHeader*)excObj;
  if (gExcTop) {
    gInterpTop = gExcTop->savedInterp;
    longjmp(gExcTop->jb, 1);
  }
  JHeader* h = gPendingExc;
  const char* cname = h->cls ? h->cls->name.c_str() : "java/lang/Throwable";
  JHeader* msg = nullptr;
  if (gRt && gRt->clsThrowable && h->cls && gRt->isAssignableFrom(gRt->clsThrowable, h->cls))
    memcpy(&msg, (uint8_t*)h + gRt->clsThrowable->fields[0].offset, sizeof(msg));
  if (msg && heapKind(msg) == HK_STRING && msg->len > 0)
    fprintf(stderr, "Exception in thread \"main\" %s: %s\n", cname, jstrData(msg));
  else
    fprintf(stderr, "Exception in thread \"main\" %s\n", cname);
  exit(1);
}

static void jvmThrowNew(const char* clsName, const std::string& msg) {
  JClass* cls = gRt ? gRt->resolveClass(clsName) : nullptr;
  if (!cls && gRt)
    cls = gRt->clsRuntimeException;
  JHeader* exc = cls ? jvmNewObjRaw(cls) : nullptr;
  if (exc && !msg.empty() && gRt && gRt->clsThrowable) {
    JHeader* ms = jvmNewString(msg.data(), msg.size());
    memcpy((uint8_t*)exc + gRt->clsThrowable->fields[0].offset, &ms, sizeof(ms));
  }
  jvmThrowObj(exc);
}

static void jvmThrowOob(int32_t kind, int32_t idx, int32_t len) {
  if (kind == 0)
    jvmThrowNew("java/lang/NullPointerException", "");
  else if (kind == 1)
    jvmThrowNew("java/lang/ArrayIndexOutOfBoundsException", "Index " + std::to_string(idx) + " out of bounds for length " + std::to_string(len));
  else if (kind == 2)
    jvmThrowNew("java/lang/ArithmeticException", "/ by zero");
  else
    jvmThrowNew("java/lang/ClassCastException", "");
}

// --- Type Checks (checkcast / instanceof) ---

static int32_t jvmInstanceOf(void* obj, void* targetClsPtr) {
  if (!obj || !targetClsPtr || !gRt)
    return 0;
  JHeader* h = (JHeader*)obj;
  return gRt->isAssignableFrom((JClass*)targetClsPtr, h->cls) ? 1 : 0;
}

static void* jvmCheckCast(void* obj, void* targetClsPtr) {
  if (!obj)
    return nullptr;
  if (!jvmInstanceOf(obj, targetClsPtr)) {
    JHeader* h = (JHeader*)obj;
    std::string msg = (h->cls ? h->cls->name : "?") + " cannot be cast to " + ((JClass*)targetClsPtr)->name;
    jvmThrowNew("java/lang/ClassCastException", msg);
  }
  return obj;
}

// --- String / StringBuilder / Formatting / JDK Intrinsics ---

static std::string javaDoubleToString(double v) {
  if (std::isnan(v))
    return "NaN";
  if (std::isinf(v))
    return v < 0 ? "-Infinity" : "Infinity";
  char buf[64];
  if (v == 0.0)
    return std::signbit(v) ? "-0.0" : "0.0";
  snprintf(buf, sizeof(buf), "%.15g", v);
  std::string s(buf);
  if (s.find('.') == std::string::npos && s.find('e') == std::string::npos && s.find('E') == std::string::npos)
    s += ".0";
  return s;
}

static std::string javaFloatToString(float v) {
  if (std::isnan(v))
    return "NaN";
  if (std::isinf(v))
    return v < 0 ? "-Infinity" : "Infinity";
  if (v == 0.0f)
    return std::signbit(v) ? "-0.0" : "0.0";
  char buf[64];
  snprintf(buf, sizeof(buf), "%.7g", (double)v);
  std::string s(buf);
  if (s.find('.') == std::string::npos && s.find('e') == std::string::npos && s.find('E') == std::string::npos)
    s += ".0";
  return s;
}

static std::string objectToStdString(void* obj);

static JHeader* jvmObjectToString(void* obj) {
  std::string s = objectToStdString(obj);
  return jvmNewString(s.data(), s.size());
}

static std::string objectToStdString(void* obj) {
  if (!obj)
    return "null";
  JHeader* h = (JHeader*)obj;
  if (heapKind(h) == HK_STRING)
    return std::string(jstrData(h), (size_t)h->len);
  if (heapKind(h) == HK_STRBUF) {
    JStrBufBody* sb = (JStrBufBody*)(h + 1);
    if (!sb->buf || sb->count <= 0)
      return "";
    return std::string((const char*)(sb->buf + 1), (size_t)sb->count);
  }
  if (gRt && h->cls) {
    if (h->cls == gRt->clsInteger)
      return std::to_string(jvmUnboxInt(h));
    if (h->cls == gRt->clsLong)
      return std::to_string((long long)jvmUnboxLong(h));
    if (h->cls == gRt->clsDouble)
      return javaDoubleToString(jvmUnboxDouble(h));
    if (h->cls == gRt->clsFloat)
      return javaFloatToString(jvmUnboxFloat(h));
    if (h->cls == gRt->clsBoolean)
      return jvmUnboxBool(h) ? "true" : "false";
    if (h->cls == gRt->clsCharacter) {
      char c = (char)jvmUnboxChar(h);
      return std::string(1, c);
    }
    if (gRt->isAssignableFrom(gRt->clsThrowable, h->cls)) {
      JHeader* msg = nullptr;
      memcpy(&msg, (uint8_t*)h + gRt->clsThrowable->fields[0].offset, sizeof(msg));
      std::string s = h->cls->name;
      for (char& ch : s)
        if (ch == '/')
          ch = '.';
      if (msg && heapKind(msg) == HK_STRING)
        s += ": " + std::string(jstrData(msg), (size_t)msg->len);
      return s;
    }
    if (gRt->isAssignableFrom(gRt->clsEnum, h->cls)) {
      JHeader* nm = nullptr;
      memcpy(&nm, (uint8_t*)h + gRt->clsEnum->fields[0].offset, sizeof(nm));
      if (nm && heapKind(nm) == HK_STRING)
        return std::string(jstrData(nm), (size_t)nm->len);
    }
    if (h->cls == gRt->clsClass && heapKind(h) == HK_CLASS) {
      JClass* tc = ((JClassObjBody*)(h + 1))->target;
      std::string s = tc ? tc->name : "?";
      for (char& ch : s)
        if (ch == '/')
          ch = '.';
      return (tc && tc->isInterface ? "interface " : "class ") + s;
    }
    if (!h->cls->isBuiltin) {
      if (JMethod* m = gRt->findVirtualMethod(h->cls, "toString", "()Ljava/lang/String;")) {
        JVal r = interpret(*gRt, *m->owner, *m, {JVal::ofRef(h)});
        if (r.p() && heapKind((JHeader*)r.p()) == HK_STRING)
          return std::string(jstrData((JHeader*)r.p()), (size_t)((JHeader*)r.p())->len);
        return "null";
      }
    }
  }
  char buf[64];
  snprintf(buf, sizeof(buf), "%s@%lx", h->cls ? h->cls->name.c_str() : "Object", (unsigned long)(uintptr_t)h);
  return buf;
}

static int32_t jvmObjectEquals(void* a, void* b) {
  if (!a)
    jvmThrowNew("java/lang/NullPointerException", "");
  if (a == b)
    return 1;
  if (!b)
    return 0;
  JHeader *ha = (JHeader*)a, *hb = (JHeader*)b;
  if (heapKind(ha) == HK_STRING && heapKind(hb) == HK_STRING)
    return ha->len == hb->len && memcmp(ha + 1, hb + 1, (size_t)ha->len) == 0 ? 1 : 0;
  if (gRt && ha->cls && ha->cls == hb->cls) {
    if (ha->cls == gRt->clsInteger)
      return jvmUnboxInt(a) == jvmUnboxInt(b) ? 1 : 0;
    if (ha->cls == gRt->clsLong)
      return jvmUnboxLong(a) == jvmUnboxLong(b) ? 1 : 0;
    if (ha->cls == gRt->clsDouble)
      return jvmUnboxDouble(a) == jvmUnboxDouble(b) ? 1 : 0;
    if (ha->cls == gRt->clsFloat)
      return jvmUnboxFloat(a) == jvmUnboxFloat(b) ? 1 : 0;
    if (ha->cls == gRt->clsBoolean)
      return jvmUnboxBool(a) == jvmUnboxBool(b) ? 1 : 0;
    if (ha->cls == gRt->clsCharacter)
      return jvmUnboxChar(a) == jvmUnboxChar(b) ? 1 : 0;
  }
  if (gRt && ha->cls && !ha->cls->isBuiltin) {
    if (JMethod* m = gRt->findVirtualMethod(ha->cls, "equals", "(Ljava/lang/Object;)Z"))
      return interpret(*gRt, *m->owner, *m, {JVal::ofRef(a), JVal::ofRef(b)}).i() ? 1 : 0;
  }
  return 0;
}

static int32_t jvmObjectHashCode(void* a) {
  if (!a)
    jvmThrowNew("java/lang/NullPointerException", "");
  JHeader* ha = (JHeader*)a;
  if (heapKind(ha) == HK_STRING) {
    uint32_t h = 0;
    const uint8_t* p = (const uint8_t*)(ha + 1);
    for (int32_t i = 0; i < ha->len; i++)
      h = h * 31u + p[i];
    return (int32_t)h;
  }
  if (gRt && ha->cls) {
    if (ha->cls == gRt->clsInteger)
      return jvmUnboxInt(a);
    if (ha->cls == gRt->clsLong) {
      uint64_t v = (uint64_t)jvmUnboxLong(a);
      return (int32_t)(v ^ (v >> 32));
    }
    if (ha->cls == gRt->clsDouble) {
      double d = jvmUnboxDouble(a);
      uint64_t v = 0;
      memcpy(&v, &d, 8);
      return (int32_t)(v ^ (v >> 32));
    }
    if (ha->cls == gRt->clsFloat) {
      float f = jvmUnboxFloat(a);
      uint32_t v = 0;
      memcpy(&v, &f, 4);
      return (int32_t)v;
    }
    if (ha->cls == gRt->clsBoolean)
      return jvmUnboxBool(a) ? 1231 : 1237;
    if (ha->cls == gRt->clsCharacter)
      return jvmUnboxChar(a);
    if (!ha->cls->isBuiltin) {
      if (JMethod* m = gRt->findVirtualMethod(ha->cls, "hashCode", "()I"))
        return interpret(*gRt, *m->owner, *m, {JVal::ofRef(a)}).i();
    }
  }
  uintptr_t u = (uintptr_t)a;
  return (int32_t)(u ^ (u >> 32));
}

static void* jvmObjectGetClass(void* a) {
  if (!a)
    jvmThrowNew("java/lang/NullPointerException", "");
  return jvmClassObj(((JHeader*)a)->cls);
}

static void* jvmStrValChars(void* charArr) {
  if (!charArr)
    jvmThrowNew("java/lang/NullPointerException", "");
  JHeader* h = (JHeader*)charArr;
  const uint16_t* src = (const uint16_t*)(h + 1);
  std::string tmp((size_t)h->len, '\0');
  for (int32_t i = 0; i < h->len; i++)
    tmp[(size_t)i] = (char)src[i];
  return jvmNewString(tmp.data(), tmp.size());
}

static void* jvmArrayClone(void* arr) {
  if (!arr)
    jvmThrowNew("java/lang/NullPointerException", "");
  JHeader* h = (JHeader*)arr;
  uint32_t hk = heapKind(h);
  size_t elemBytes = (size_t)h->len * atypeSize((uint8_t)hk);
  JHeader* cp = (JHeader*)gHeap.allocRaw(sizeof(JHeader) + elemBytes, hk);
  cp->len = h->len;
  cp->cls = h->cls;
  if (elemBytes)
    memcpy(cp + 1, h + 1, elemBytes);
  return cp;
}

static void* jvmNewLambda(void* infoPtr, const uint64_t* caps, int32_t ncaps) {
  JLambdaInfo* info = (JLambdaInfo*)infoPtr;
  size_t total = sizeof(JHeader) + sizeof(JLambdaBody) + (size_t)ncaps * 8;
  JHeader* h = (JHeader*)gHeap.allocRaw(total, HK_LAMBDA);
  h->len = ncaps;
  h->cls = info->synthCls;
  JLambdaBody* lb = (JLambdaBody*)(h + 1);
  lb->info = info;
  if (ncaps > 0 && caps)
    memcpy(lb + 1, caps, (size_t)ncaps * 8);
  return h;
}

// Class & Enum helpers
static void* jvmClassGetName(void* clsObj) {
  if (!clsObj)
    jvmThrowNew("java/lang/NullPointerException", "");
  JClass* tc = ((JClassObjBody*)((JHeader*)clsObj + 1))->target;
  std::string s = tc ? tc->name : "";
  for (char& ch : s)
    if (ch == '/')
      ch = '.';
  return jvmNewString(s.data(), s.size());
}
static void* jvmClassGetSimpleName(void* clsObj) {
  if (!clsObj)
    jvmThrowNew("java/lang/NullPointerException", "");
  JClass* tc = ((JClassObjBody*)((JHeader*)clsObj + 1))->target;
  std::string s = tc ? tc->name : "";
  size_t p = s.find_last_of("/$");
  if (p != std::string::npos)
    s = s.substr(p + 1);
  return jvmNewString(s.data(), s.size());
}
static void jvmEnumInit(void* e, void* nm, int32_t ord) {
  if (!e)
    jvmThrowNew("java/lang/NullPointerException", "");
  memcpy((uint8_t*)e + gRt->clsEnum->fields[0].offset, &nm, sizeof(nm));
  memcpy((uint8_t*)e + gRt->clsEnum->fields[1].offset, &ord, 4);
}
static void* jvmEnumName(void* e) {
  if (!e)
    jvmThrowNew("java/lang/NullPointerException", "");
  void* nm = nullptr;
  memcpy(&nm, (uint8_t*)e + gRt->clsEnum->fields[0].offset, sizeof(nm));
  return nm;
}
static int32_t jvmEnumOrdinal(void* e) {
  if (!e)
    jvmThrowNew("java/lang/NullPointerException", "");
  int32_t ord = 0;
  memcpy(&ord, (uint8_t*)e + gRt->clsEnum->fields[1].offset, 4);
  return ord;
}
static int32_t jvmEnumCompareTo(void* a, void* b) {
  if (!a || !b)
    jvmThrowNew("java/lang/NullPointerException", "");
  return jvmEnumOrdinal(a) - jvmEnumOrdinal(b);
}

// String methods
static int32_t jvmStrLen(void* s) {
  if (!s)
    jvmThrowNew("java/lang/NullPointerException", "");
  return ((JHeader*)s)->len;
}
static int32_t jvmStrCharAt(void* s, int32_t idx) {
  if (!s)
    jvmThrowNew("java/lang/NullPointerException", "");
  JHeader* h = (JHeader*)s;
  if ((uint32_t)idx >= (uint32_t)h->len)
    jvmThrowNew("java/lang/StringIndexOutOfBoundsException", std::to_string(idx));
  return ((const uint8_t*)(h + 1))[idx];
}
static void* jvmStrConcat(void* a, void* b) {
  if (!a || !b)
    jvmThrowNew("java/lang/NullPointerException", "");
  JHeader *ha = (JHeader*)a, *hb = (JHeader*)b;
  size_t la = (size_t)ha->len, lb = (size_t)hb->len;
  JHeader* r = (JHeader*)gHeap.allocRaw(sizeof(JHeader) + la + lb + 1, HK_STRING);
  r->len = (int32_t)(la + lb);
  r->cls = gRt->clsString;
  char* dst = (char*)(r + 1);
  if (la)
    memcpy(dst, ha + 1, la);
  if (lb)
    memcpy(dst + la, hb + 1, lb);
  dst[la + lb] = '\0';
  return r;
}
static void* jvmStrSub1(void* s, int32_t begin) {
  if (!s)
    jvmThrowNew("java/lang/NullPointerException", "");
  JHeader* h = (JHeader*)s;
  if (begin < 0 || begin > h->len)
    jvmThrowNew("java/lang/StringIndexOutOfBoundsException", std::to_string(begin));
  return jvmNewString((const char*)(h + 1) + begin, (size_t)(h->len - begin));
}
static void* jvmStrSub2(void* s, int32_t begin, int32_t end) {
  if (!s)
    jvmThrowNew("java/lang/NullPointerException", "");
  JHeader* h = (JHeader*)s;
  if (begin < 0 || end > h->len || begin > end)
    jvmThrowNew("java/lang/StringIndexOutOfBoundsException", std::to_string(begin));
  return jvmNewString((const char*)(h + 1) + begin, (size_t)(end - begin));
}
static void* jvmStrValI(int32_t v) {
  std::string s = std::to_string(v);
  return jvmNewString(s.data(), s.size());
}
static void* jvmStrValL(int64_t v) {
  std::string s = std::to_string((long long)v);
  return jvmNewString(s.data(), s.size());
}
static void* jvmStrValF(float v) {
  std::string s = javaFloatToString(v);
  return jvmNewString(s.data(), s.size());
}
static void* jvmStrValD(double v) {
  std::string s = javaDoubleToString(v);
  return jvmNewString(s.data(), s.size());
}
static void* jvmStrValZ(int32_t v) { return v ? jvmNewString("true", 4) : jvmNewString("false", 5); }
static void* jvmStrValC(int32_t v) {
  char c = (char)v;
  return jvmNewString(&c, 1);
}
static void* jvmStrValObj(void* o) { return jvmObjectToString(o); }
static int32_t jvmStrIndexOfC(void* s, int32_t ch, int32_t from) {
  if (!s)
    jvmThrowNew("java/lang/NullPointerException", "");
  JHeader* h = (JHeader*)s;
  const uint8_t* p = (const uint8_t*)(h + 1);
  if (from < 0)
    from = 0;
  for (int32_t i = from; i < h->len; i++)
    if (p[i] == (uint8_t)ch)
      return i;
  return -1;
}
static int32_t jvmStrLastIndexOfC(void* s, int32_t ch, int32_t from) {
  if (!s)
    jvmThrowNew("java/lang/NullPointerException", "");
  JHeader* h = (JHeader*)s;
  const uint8_t* p = (const uint8_t*)(h + 1);
  if (from >= h->len)
    from = h->len - 1;
  for (int32_t i = from; i >= 0; i--)
    if (p[i] == (uint8_t)ch)
      return i;
  return -1;
}
static int32_t jvmStrIndexOfS(void* s, void* sub, int32_t from) {
  if (!s || !sub)
    jvmThrowNew("java/lang/NullPointerException", "");
  std::string_view sv(jstrData((JHeader*)s), (size_t)((JHeader*)s)->len);
  std::string_view needle(jstrData((JHeader*)sub), (size_t)((JHeader*)sub)->len);
  if (from < 0)
    from = 0;
  if ((size_t)from > sv.size())
    return needle.empty() ? (int32_t)sv.size() : -1;
  size_t pos = sv.find(needle, (size_t)from);
  return pos == std::string_view::npos ? -1 : (int32_t)pos;
}
static int32_t jvmStrLastIndexOfS(void* s, void* sub) {
  if (!s || !sub)
    jvmThrowNew("java/lang/NullPointerException", "");
  std::string_view sv(jstrData((JHeader*)s), (size_t)((JHeader*)s)->len);
  std::string_view needle(jstrData((JHeader*)sub), (size_t)((JHeader*)sub)->len);
  size_t pos = sv.rfind(needle);
  return pos == std::string_view::npos ? -1 : (int32_t)pos;
}
static int32_t jvmStrStartsWith(void* s, void* pfx, int32_t off) {
  if (!s || !pfx)
    jvmThrowNew("java/lang/NullPointerException", "");
  JHeader *hs = (JHeader*)s, *hp = (JHeader*)pfx;
  if (off < 0 || off + hp->len > hs->len)
    return 0;
  return memcmp((const char*)(hs + 1) + off, hp + 1, (size_t)hp->len) == 0 ? 1 : 0;
}
static int32_t jvmStrEndsWith(void* s, void* sfx) {
  if (!s || !sfx)
    jvmThrowNew("java/lang/NullPointerException", "");
  JHeader *hs = (JHeader*)s, *hp = (JHeader*)sfx;
  if (hp->len > hs->len)
    return 0;
  return memcmp((const char*)(hs + 1) + (hs->len - hp->len), hp + 1, (size_t)hp->len) == 0 ? 1 : 0;
}
static void* jvmStrTrim(void* s) {
  if (!s)
    jvmThrowNew("java/lang/NullPointerException", "");
  JHeader* h = (JHeader*)s;
  const uint8_t* p = (const uint8_t*)(h + 1);
  int32_t lo = 0, hi = h->len;
  while (lo < hi && p[lo] <= 0x20)
    lo++;
  while (hi > lo && p[hi - 1] <= 0x20)
    hi--;
  return (lo == 0 && hi == h->len) ? s : jvmNewString((const char*)p + lo, (size_t)(hi - lo));
}
static void* jvmStrToCase(void* s, int32_t upper) {
  if (!s)
    jvmThrowNew("java/lang/NullPointerException", "");
  JHeader* h = (JHeader*)s;
  std::string out(jstrData(h), (size_t)h->len);
  for (char& ch : out)
    if (upper && ch >= 'a' && ch <= 'z')
      ch = (char)(ch - 'a' + 'A');
    else if (!upper && ch >= 'A' && ch <= 'Z')
      ch = (char)(ch - 'A' + 'a');
  return jvmNewString(out.data(), out.size());
}
static void* jvmStrReplaceC(void* s, int32_t oldC, int32_t newC) {
  if (!s)
    jvmThrowNew("java/lang/NullPointerException", "");
  JHeader* h = (JHeader*)s;
  std::string out(jstrData(h), (size_t)h->len);
  for (char& ch : out)
    if ((uint8_t)ch == (uint8_t)oldC)
      ch = (char)newC;
  return jvmNewString(out.data(), out.size());
}
static void* jvmStrReplaceS(void* s, void* tgt, void* rep) {
  if (!s || !tgt || !rep)
    jvmThrowNew("java/lang/NullPointerException", "");
  std::string src(jstrData((JHeader*)s), (size_t)((JHeader*)s)->len);
  std::string t = objectToStdString(tgt), r = objectToStdString(rep);
  if (t.empty())
    return s;
  std::string out;
  size_t pos = 0;
  while (pos < src.size()) {
    size_t f = src.find(t, pos);
    if (f == std::string::npos) {
      out.append(src, pos, src.size() - pos);
      break;
    }
    out.append(src, pos, f - pos);
    out.append(r);
    pos = f + t.size();
  }
  return jvmNewString(out.data(), out.size());
}
static void* jvmStrSplit(void* s, void* delimObj) {
  if (!s || !delimObj)
    jvmThrowNew("java/lang/NullPointerException", "");
  std::string src(jstrData((JHeader*)s), (size_t)((JHeader*)s)->len);
  std::string delim(jstrData((JHeader*)delimObj), (size_t)((JHeader*)delimObj)->len);
  std::vector<std::string> parts;
  if (delim == "\\s+") {
    size_t i = 0;
    while (i < src.size()) {
      while (i < src.size() && (src[i] == ' ' || src[i] == '\t' || src[i] == '\n' || src[i] == '\r'))
        i++;
      size_t st = i;
      while (i < src.size() && src[i] != ' ' && src[i] != '\t' && src[i] != '\n' && src[i] != '\r')
        i++;
      if (i > st)
        parts.push_back(src.substr(st, i - st));
    }
  } else if (delim.empty()) {
    for (char ch : src)
      parts.emplace_back(1, ch);
  } else {
    size_t pos = 0;
    while (true) {
      size_t f = src.find(delim, pos);
      if (f == std::string::npos) {
        parts.push_back(src.substr(pos));
        break;
      }
      parts.push_back(src.substr(pos, f - pos));
      pos = f + delim.size();
    }
    while (!parts.empty() && parts.back().empty())
      parts.pop_back();
  }
  JHeader* arr = (JHeader*)jvmNewRefArray(gRt->resolveArrayClass("[Ljava/lang/String;"), (int32_t)parts.size());
  JHeader** el = (JHeader**)(arr + 1);
  for (size_t i = 0; i < parts.size(); i++)
    el[i] = jvmNewString(parts[i].data(), parts[i].size());
  return arr;
}
static void* jvmStrToCharArray(void* s) {
  if (!s)
    jvmThrowNew("java/lang/NullPointerException", "");
  JHeader* h = (JHeader*)s;
  JHeader* arr = (JHeader*)jvmNewArray(5, h->len);
  uint16_t* dst = (uint16_t*)(arr + 1);
  const uint8_t* src = (const uint8_t*)(h + 1);
  for (int32_t i = 0; i < h->len; i++)
    dst[i] = src[i];
  return arr;
}
static int32_t jvmStrCompareTo(void* a, void* b) {
  if (!a || !b)
    jvmThrowNew("java/lang/NullPointerException", "");
  JHeader *ha = (JHeader*)a, *hb = (JHeader*)b;
  int32_t n = std::min(ha->len, hb->len);
  int c = memcmp(ha + 1, hb + 1, (size_t)n);
  return c != 0 ? c : (ha->len - hb->len);
}

// StringBuilder
static void* jvmSbNew() {
  JHeader* h = (JHeader*)gHeap.allocRaw(sizeof(JHeader) + sizeof(JStrBufBody));
  h->kind = HK_STRBUF;
  h->len = 0;
  h->cls = gRt ? gRt->clsStringBuilder : nullptr;
  return h;
}
static void jvmSbEnsure(JHeader* sbObj, size_t extra) {
  JStrBufBody* sb = (JStrBufBody*)(sbObj + 1);
  size_t need = (size_t)sb->count + extra;
  size_t curCap = sb->buf ? (size_t)sb->buf->len : 0;
  if (need <= curCap)
    return;
  size_t newCap = std::max<size_t>(std::max<size_t>(curCap * 2, 32), need);
  JHeader* nb = (JHeader*)jvmNewArray(8, (int32_t)newCap);
  if (sb->buf && sb->count > 0)
    memcpy(nb + 1, sb->buf + 1, (size_t)sb->count);
  sb->buf = nb;
}
static void* jvmSbAppendBytes(void* sbPtr, const char* data, size_t len) {
  if (!sbPtr)
    jvmThrowNew("java/lang/NullPointerException", "");
  JHeader* sbObj = (JHeader*)sbPtr;
  if (len) {
    jvmSbEnsure(sbObj, len);
    JStrBufBody* sb = (JStrBufBody*)(sbObj + 1);
    memcpy((char*)(sb->buf + 1) + sb->count, data, len);
    sb->count += (int32_t)len;
  }
  return sbPtr;
}
static void* jvmSbInitStr(void* sbPtr, void* strPtr) {
  if (!sbPtr)
    jvmThrowNew("java/lang/NullPointerException", "");
  JHeader* h = (JHeader*)sbPtr;
  h->kind = HK_STRBUF;
  JStrBufBody* sb = (JStrBufBody*)(h + 1);
  sb->buf = nullptr;
  sb->count = 0;
  if (strPtr) {
    std::string s = objectToStdString(strPtr);
    jvmSbAppendBytes(sbPtr, s.data(), s.size());
  }
  return sbPtr;
}
static void* jvmSbAppendObj(void* sbPtr, void* obj) {
  std::string s = objectToStdString(obj);
  return jvmSbAppendBytes(sbPtr, s.data(), s.size());
}
static void* jvmSbAppendI(void* sbPtr, int32_t v) {
  char buf[32];
  int n = snprintf(buf, sizeof(buf), "%d", v);
  return jvmSbAppendBytes(sbPtr, buf, (size_t)n);
}
static void* jvmSbAppendL(void* sbPtr, int64_t v) {
  char buf[32];
  int n = snprintf(buf, sizeof(buf), "%lld", (long long)v);
  return jvmSbAppendBytes(sbPtr, buf, (size_t)n);
}
static void* jvmSbAppendF(void* sbPtr, float v) {
  std::string s = javaFloatToString(v);
  return jvmSbAppendBytes(sbPtr, s.data(), s.size());
}
static void* jvmSbAppendD(void* sbPtr, double v) {
  std::string s = javaDoubleToString(v);
  return jvmSbAppendBytes(sbPtr, s.data(), s.size());
}
static void* jvmSbAppendZ(void* sbPtr, int32_t v) {
  return jvmSbAppendBytes(sbPtr, v ? "true" : "false", v ? 4 : 5);
}
static void* jvmSbAppendC(void* sbPtr, int32_t v) {
  char c = (char)v;
  return jvmSbAppendBytes(sbPtr, &c, 1);
}
static void* jvmSbToString(void* sbPtr) {
  if (!sbPtr)
    jvmThrowNew("java/lang/NullPointerException", "");
  JStrBufBody* sb = (JStrBufBody*)((JHeader*)sbPtr + 1);
  if (!sb->buf || sb->count <= 0)
    return jvmNewString("", 0);
  return jvmNewString((const char*)(sb->buf + 1), (size_t)sb->count);
}
static void* jvmSbAppendChars(void* sbPtr, void* charArr) {
  if (!charArr)
    return jvmSbAppendBytes(sbPtr, "null", 4);
  JHeader* h = (JHeader*)charArr;
  const uint16_t* src = (const uint16_t*)(h + 1);
  std::string tmp((size_t)h->len, '\0');
  for (int32_t i = 0; i < h->len; i++)
    tmp[(size_t)i] = (char)src[i];
  return jvmSbAppendBytes(sbPtr, tmp.data(), tmp.size());
}
static int32_t jvmSbLen(void* sbPtr) {
  if (!sbPtr)
    jvmThrowNew("java/lang/NullPointerException", "");
  return ((JStrBufBody*)((JHeader*)sbPtr + 1))->count;
}
static void jvmSbSetLen(void* sbPtr, int32_t n) {
  if (!sbPtr)
    jvmThrowNew("java/lang/NullPointerException", "");
  if (n < 0)
    jvmThrowNew("java/lang/StringIndexOutOfBoundsException", std::to_string(n));
  JStrBufBody* sb = (JStrBufBody*)((JHeader*)sbPtr + 1);
  if (n > sb->count) {
    jvmSbEnsure((JHeader*)sbPtr, (size_t)(n - sb->count));
    memset((char*)(sb->buf + 1) + sb->count, 0, (size_t)(n - sb->count));
  }
  sb->count = n;
}
static int32_t jvmSbCharAt(void* sbPtr, int32_t idx) {
  if (!sbPtr)
    jvmThrowNew("java/lang/NullPointerException", "");
  JStrBufBody* sb = (JStrBufBody*)((JHeader*)sbPtr + 1);
  if ((uint32_t)idx >= (uint32_t)sb->count)
    jvmThrowNew("java/lang/StringIndexOutOfBoundsException", std::to_string(idx));
  return ((const uint8_t*)(sb->buf + 1))[idx];
}

// Java Formatter (for PrintStream.printf/format and String.format)
static std::string javaFormat(const char* fmt, size_t fmtLen, JHeader* argsArr) {
  std::string out;
  out.reserve(fmtLen + 32);
  int32_t nArgs = argsArr ? argsArr->len : 0;
  JHeader** args = argsArr ? (JHeader**)(argsArr + 1) : nullptr;
  int32_t argIdx = 0;

  for (size_t i = 0; i < fmtLen;) {
    if (fmt[i] != '%') {
      out.push_back(fmt[i++]);
      continue;
    }
    i++;
    if (i >= fmtLen)
      break;
    if (fmt[i] == '%') {
      out.push_back('%');
      i++;
      continue;
    }
    if (fmt[i] == 'n') {
      out.push_back('\n');
      i++;
      continue;
    }
    // Parse optional arg index (e.g. 1$), flags, width, .precision, conversion.
    std::string spec = "%";
    int32_t explicitIdx = -1;
    size_t save = i;
    while (i < fmtLen && fmt[i] >= '0' && fmt[i] <= '9')
      i++;
    if (i > save && i < fmtLen && fmt[i] == '$') {
      explicitIdx = (int32_t)strtol(fmt + save, nullptr, 10) - 1;
      i++;
    } else
      i = save;

    while (i < fmtLen && (fmt[i] == '-' || fmt[i] == '+' || fmt[i] == ' ' || fmt[i] == '0' || fmt[i] == '#' || fmt[i] == ',')) {
      if (fmt[i] != ',')
        spec.push_back(fmt[i]);
      i++;
    }
    while (i < fmtLen && fmt[i] >= '0' && fmt[i] <= '9')
      spec.push_back(fmt[i++]);
    if (i < fmtLen && fmt[i] == '.') {
      spec.push_back(fmt[i++]);
      while (i < fmtLen && fmt[i] >= '0' && fmt[i] <= '9')
        spec.push_back(fmt[i++]);
    }
    if (i >= fmtLen)
      break;
    char conv = fmt[i++];
    int32_t idx = explicitIdx >= 0 ? explicitIdx : argIdx++;
    JHeader* arg = (idx >= 0 && idx < nArgs) ? args[idx] : nullptr;

    char buf[256];
    if (conv == 'd' || conv == 'x' || conv == 'X' || conv == 'o') {
      long long val = 0;
      if (arg && gRt) {
        if (arg->cls == gRt->clsInteger)
          val = jvmUnboxInt(arg);
        else if (arg->cls == gRt->clsLong)
          val = (long long)jvmUnboxLong(arg);
        else if (arg->cls == gRt->clsCharacter)
          val = jvmUnboxChar(arg);
      }
      spec += "ll";
      spec.push_back(conv);
      int n = snprintf(buf, sizeof(buf), spec.c_str(), val);
      if (n > 0)
        out.append(buf, (size_t)std::min<int>(n, (int)sizeof(buf) - 1));
    } else if (conv == 'f' || conv == 'e' || conv == 'E' || conv == 'g' || conv == 'G') {
      double val = 0.0;
      if (arg && gRt) {
        if (arg->cls == gRt->clsDouble)
          val = jvmUnboxDouble(arg);
        else if (arg->cls == gRt->clsFloat)
          val = (double)jvmUnboxFloat(arg);
        else if (arg->cls == gRt->clsInteger)
          val = (double)jvmUnboxInt(arg);
        else if (arg->cls == gRt->clsLong)
          val = (double)jvmUnboxLong(arg);
      }
      spec.push_back(conv);
      int n = snprintf(buf, sizeof(buf), spec.c_str(), val);
      if (n > 0)
        out.append(buf, (size_t)std::min<int>(n, (int)sizeof(buf) - 1));
    } else if (conv == 'c' || conv == 'C') {
      int ch = arg && gRt && arg->cls == gRt->clsCharacter ? jvmUnboxChar(arg)
               : arg && gRt && arg->cls == gRt->clsInteger ? jvmUnboxInt(arg)
                                                           : '?';
      spec.push_back('c');
      int n = snprintf(buf, sizeof(buf), spec.c_str(), ch);
      if (n > 0)
        out.append(buf, (size_t)std::min<int>(n, (int)sizeof(buf) - 1));
    } else if (conv == 'b' || conv == 'B') {
      bool b = false;
      if (arg)
        b = (gRt && arg->cls == gRt->clsBoolean) ? (jvmUnboxBool(arg) != 0) : true;
      std::string s = b ? (conv == 'B' ? "TRUE" : "true") : (conv == 'B' ? "FALSE" : "false");
      spec.push_back('s');
      int n = snprintf(buf, sizeof(buf), spec.c_str(), s.c_str());
      if (n > 0)
        out.append(buf, (size_t)std::min<int>(n, (int)sizeof(buf) - 1));
    } else {
      std::string s = objectToStdString(arg);
      if (conv == 'S')
        for (char& ch : s)
          if (ch >= 'a' && ch <= 'z')
            ch = (char)(ch - 'a' + 'A');
      spec.push_back('s');
      if (spec == "%s")
        out += s;
      else {
        int n = snprintf(buf, sizeof(buf), spec.c_str(), s.c_str());
        if (n > 0)
          out.append(buf, (size_t)std::min<int>(n, (int)sizeof(buf) - 1));
      }
    }
  }
  return out;
}

static FILE* psStream(void* ps) {
  if (!ps)
    jvmThrowNew("java/lang/NullPointerException", "");
  return ps == gSystemErr ? stderr : stdout;
}
static void jvmPrintI(void* ps, int32_t v) { fprintf(psStream(ps), "%d", v); }
static void jvmPrintL(void* ps, int64_t v) { fprintf(psStream(ps), "%lld", (long long)v); }
static void jvmPrintF(void* ps, float v) { fputs(javaFloatToString(v).c_str(), psStream(ps)); }
static void jvmPrintD(void* ps, double v) { fputs(javaDoubleToString(v).c_str(), psStream(ps)); }
static void jvmPrintZ(void* ps, int32_t v) { fputs(v ? "true" : "false", psStream(ps)); }
static void jvmPrintC(void* ps, int32_t v) { fputc((char)v, psStream(ps)); }
static void jvmPrintObj(void* ps, void* o) { fputs(objectToStdString(o).c_str(), psStream(ps)); }
static void jvmPrintlnI(void* ps, int32_t v) { fprintf(psStream(ps), "%d\n", v); }
static void jvmPrintlnL(void* ps, int64_t v) { fprintf(psStream(ps), "%lld\n", (long long)v); }
static void jvmPrintlnF(void* ps, float v) { fprintf(psStream(ps), "%s\n", javaFloatToString(v).c_str()); }
static void jvmPrintlnD(void* ps, double v) { fprintf(psStream(ps), "%s\n", javaDoubleToString(v).c_str()); }
static void jvmPrintlnZ(void* ps, int32_t v) { fprintf(psStream(ps), "%s\n", v ? "true" : "false"); }
static void jvmPrintlnC(void* ps, int32_t v) { fprintf(psStream(ps), "%c\n", (char)v); }
static void jvmPrintlnObj(void* ps, void* o) { fprintf(psStream(ps), "%s\n", objectToStdString(o).c_str()); }
static void jvmPrintlnV(void* ps) { fputc('\n', psStream(ps)); }
static void* jvmPrintf(void* ps, void* fmtObj, void* argsObj) {
  if (!fmtObj)
    jvmThrowNew("java/lang/NullPointerException", "");
  JHeader* fh = (JHeader*)fmtObj;
  std::string s = javaFormat(jstrData(fh), (size_t)fh->len, (JHeader*)argsObj);
  fwrite(s.data(), 1, s.size(), psStream(ps));
  return ps;
}
static void* jvmStringFormat(void* fmtObj, void* argsObj) {
  if (!fmtObj)
    jvmThrowNew("java/lang/NullPointerException", "");
  JHeader* fh = (JHeader*)fmtObj;
  std::string s = javaFormat(jstrData(fh), (size_t)fh->len, (JHeader*)argsObj);
  return jvmNewString(s.data(), s.size());
}

// System / Arrays / Parse / Math helpers
static void jvmArrayCopy(void* src, int32_t srcPos, void* dst, int32_t dstPos, int32_t length) {
  if (!src || !dst)
    jvmThrowNew("java/lang/NullPointerException", "");
  JHeader *hs = (JHeader*)src, *hd = (JHeader*)dst;
  if (srcPos < 0 || dstPos < 0 || length < 0 || srcPos + length > hs->len || dstPos + length > hd->len)
    jvmThrowNew("java/lang/ArrayIndexOutOfBoundsException", "arraycopy");
  uint32_t esz = atypeSize((uint8_t)heapKind(hs));
  memmove((uint8_t*)(hd + 1) + (size_t)dstPos * esz, (uint8_t*)(hs + 1) + (size_t)srcPos * esz, (size_t)length * esz);
}
static int64_t jvmNanoTime() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
static int64_t jvmCurrentTimeMillis() {
  return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch()).count();
}

static void jvmArraysFillB(void* arr, int32_t val) {
  if (!arr)
    jvmThrowNew("java/lang/NullPointerException", "");
  JHeader* h = (JHeader*)arr;
  if (h->len > 0)
    memset(h + 1, val & 0xff, (size_t)h->len);
}
static void jvmArraysFillS(void* arr, int32_t val) {
  if (!arr)
    jvmThrowNew("java/lang/NullPointerException", "");
  JHeader* h = (JHeader*)arr;
  uint16_t* p = (uint16_t*)(h + 1);
  for (int32_t i = 0; i < h->len; i++)
    p[i] = (uint16_t)val;
}
static void jvmArraysFillI(void* arr, int32_t val) {
  if (!arr)
    jvmThrowNew("java/lang/NullPointerException", "");
  JHeader* h = (JHeader*)arr;
  int32_t* p = (int32_t*)(h + 1);
  for (int32_t i = 0; i < h->len; i++)
    p[i] = val;
}
static void jvmArraysFillL(void* arr, int64_t val) {
  if (!arr)
    jvmThrowNew("java/lang/NullPointerException", "");
  JHeader* h = (JHeader*)arr;
  int64_t* p = (int64_t*)(h + 1);
  for (int32_t i = 0; i < h->len; i++)
    p[i] = val;
}
static void jvmArraysFillF(void* arr, float val) {
  if (!arr)
    jvmThrowNew("java/lang/NullPointerException", "");
  JHeader* h = (JHeader*)arr;
  float* p = (float*)(h + 1);
  for (int32_t i = 0; i < h->len; i++)
    p[i] = val;
}
static void jvmArraysFillD(void* arr, double val) {
  if (!arr)
    jvmThrowNew("java/lang/NullPointerException", "");
  JHeader* h = (JHeader*)arr;
  double* p = (double*)(h + 1);
  for (int32_t i = 0; i < h->len; i++)
    p[i] = val;
}
static void jvmArraysFillRef(void* arr, void* val) {
  if (!arr)
    jvmThrowNew("java/lang/NullPointerException", "");
  JHeader* h = (JHeader*)arr;
  void** p = (void**)(h + 1);
  for (int32_t i = 0; i < h->len; i++)
    p[i] = val;
}
static void jvmArraysFillRangeI(void* arr, int32_t from, int32_t to, int32_t val) {
  if (!arr)
    jvmThrowNew("java/lang/NullPointerException", "");
  JHeader* h = (JHeader*)arr;
  if (from < 0 || to > h->len || from > to)
    jvmThrowNew("java/lang/ArrayIndexOutOfBoundsException", "fill");
  int32_t* p = (int32_t*)(h + 1);
  for (int32_t i = from; i < to; i++)
    p[i] = val;
}
static void jvmArraysFillRangeB(void* arr, int32_t from, int32_t to, int32_t val) {
  if (!arr)
    jvmThrowNew("java/lang/NullPointerException", "");
  JHeader* h = (JHeader*)arr;
  if (from < 0 || to > h->len || from > to)
    jvmThrowNew("java/lang/ArrayIndexOutOfBoundsException", "fill");
  if (to > from)
    memset((uint8_t*)(h + 1) + from, val & 0xff, (size_t)(to - from));
}
static void jvmArraysFillRangeD(void* arr, int32_t from, int32_t to, double val) {
  if (!arr)
    jvmThrowNew("java/lang/NullPointerException", "");
  JHeader* h = (JHeader*)arr;
  if (from < 0 || to > h->len || from > to)
    jvmThrowNew("java/lang/ArrayIndexOutOfBoundsException", "fill");
  double* p = (double*)(h + 1);
  for (int32_t i = from; i < to; i++)
    p[i] = val;
}
static void* jvmArraysCopyOf(void* arr, int32_t newLen) {
  if (!arr)
    jvmThrowNew("java/lang/NullPointerException", "");
  if (newLen < 0)
    jvmThrowNew("java/lang/NegativeArraySizeException", std::to_string(newLen));
  JHeader* h = (JHeader*)arr;
  uint32_t hk = heapKind(h);
  uint32_t esz = atypeSize((uint8_t)hk);
  JHeader* dst = (JHeader*)gHeap.allocRaw(sizeof(JHeader) + (size_t)newLen * esz, hk);
  dst->len = newLen;
  dst->cls = h->cls;
  int32_t copyN = std::min(h->len, newLen);
  if (copyN > 0)
    memcpy(dst + 1, h + 1, (size_t)copyN * esz);
  return dst;
}
static void jvmArraysSortI(void* arr) {
  if (!arr)
    jvmThrowNew("java/lang/NullPointerException", "");
  JHeader* h = (JHeader*)arr;
  int32_t* p = (int32_t*)(h + 1);
  std::sort(p, p + h->len);
}
static void jvmArraysSortRangeI(void* arr, int32_t from, int32_t to) {
  if (!arr)
    jvmThrowNew("java/lang/NullPointerException", "");
  JHeader* h = (JHeader*)arr;
  if (from < 0 || to > h->len || from > to)
    jvmThrowNew("java/lang/ArrayIndexOutOfBoundsException", "sort");
  int32_t* p = (int32_t*)(h + 1);
  std::sort(p + from, p + to);
}
static void jvmArraysSortL(void* arr) {
  if (!arr)
    jvmThrowNew("java/lang/NullPointerException", "");
  JHeader* h = (JHeader*)arr;
  int64_t* p = (int64_t*)(h + 1);
  std::sort(p, p + h->len);
}
static void jvmArraysSortD(void* arr) {
  if (!arr)
    jvmThrowNew("java/lang/NullPointerException", "");
  JHeader* h = (JHeader*)arr;
  double* p = (double*)(h + 1);
  std::sort(p, p + h->len);
}
static void jvmArraysSortF(void* arr) {
  if (!arr)
    jvmThrowNew("java/lang/NullPointerException", "");
  JHeader* h = (JHeader*)arr;
  float* p = (float*)(h + 1);
  std::sort(p, p + h->len);
}
static void jvmArraysSortC(void* arr) {
  if (!arr)
    jvmThrowNew("java/lang/NullPointerException", "");
  JHeader* h = (JHeader*)arr;
  uint16_t* p = (uint16_t*)(h + 1);
  std::sort(p, p + h->len);
}
static void jvmArraysSortB(void* arr) {
  if (!arr)
    jvmThrowNew("java/lang/NullPointerException", "");
  JHeader* h = (JHeader*)arr;
  int8_t* p = (int8_t*)(h + 1);
  std::sort(p, p + h->len);
}
static void jvmArraysSortS(void* arr) {
  if (!arr)
    jvmThrowNew("java/lang/NullPointerException", "");
  JHeader* h = (JHeader*)arr;
  int16_t* p = (int16_t*)(h + 1);
  std::sort(p, p + h->len);
}
static int32_t jvmArraysEquals(void* a, void* b) {
  if (a == b)
    return 1;
  if (!a || !b)
    return 0;
  JHeader *ha = (JHeader*)a, *hb = (JHeader*)b;
  uint32_t hka = heapKind(ha);
  if (hka != heapKind(hb) || ha->len != hb->len)
    return 0;
  if (hka == HK_REF_ARRAY) {
    void **pa = (void**)(ha + 1), **pb = (void**)(hb + 1);
    for (int32_t i = 0; i < ha->len; i++) {
      if (pa[i] == pb[i])
        continue;
      if (!pa[i] || !pb[i] || !jvmObjectEquals(pa[i], pb[i]))
        return 0;
    }
    return 1;
  }
  return memcmp(ha + 1, hb + 1, (size_t)ha->len * atypeSize((uint8_t)hka)) == 0 ? 1 : 0;
}
static void* jvmArraysToString(void* arr) {
  if (!arr)
    return jvmNewString("null", 4);
  JHeader* h = (JHeader*)arr;
  uint32_t hk = heapKind(h);
  std::string out = "[";
  for (int32_t i = 0; i < h->len; i++) {
    if (i)
      out += ", ";
    if (hk == 4)
      out += ((const uint8_t*)(h + 1))[i] ? "true" : "false";
    else if (hk == 5)
      out.push_back((char)((const uint16_t*)(h + 1))[i]);
    else if (hk == 6)
      out += javaFloatToString(((const float*)(h + 1))[i]);
    else if (hk == 7)
      out += javaDoubleToString(((const double*)(h + 1))[i]);
    else if (hk == 8)
      out += std::to_string(((const int8_t*)(h + 1))[i]);
    else if (hk == 9)
      out += std::to_string(((const int16_t*)(h + 1))[i]);
    else if (hk == 10)
      out += std::to_string(((const int32_t*)(h + 1))[i]);
    else if (hk == 11)
      out += std::to_string((long long)((const int64_t*)(h + 1))[i]);
    else
      out += objectToStdString(((void**)(h + 1))[i]);
  }
  out.push_back(']');
  return jvmNewString(out.data(), out.size());
}

// --- java/util/ArrayList & java/util/Iterator ---
struct JArrayListFields {
  JHeader* data;
  int32_t size;
};
struct JItrFields {
  JHeader* arr;
  int32_t idx;
  int32_t len;
};
static JArrayListFields* alBody(void* p) {
  if (!p)
    jvmThrowNew("java/lang/NullPointerException", "");
  return (JArrayListFields*)((JHeader*)p + 1);
}
static void jvmAlInit(void* al, int32_t cap) {
  if (cap < 0)
    jvmThrowNew("java/lang/IllegalArgumentException", std::to_string(cap));
  JArrayListFields* b = alBody(al);
  b->size = 0;
  b->data = cap > 0 ? (JHeader*)jvmNewRefArray(gRt->resolveArrayClass("[Ljava/lang/Object;"), cap) : nullptr;
}
static void jvmAlEnsure(void* al, int32_t need) {
  JArrayListFields* b = alBody(al);
  int32_t cap = b->data ? b->data->len : 0;
  if (need <= cap)
    return;
  int32_t newCap = std::max(std::max(cap * 2, 10), need);
  JHeader* na = (JHeader*)jvmNewRefArray(gRt->resolveArrayClass("[Ljava/lang/Object;"), newCap);
  if (b->data && b->size > 0)
    memcpy(na + 1, b->data + 1, (size_t)b->size * sizeof(void*));
  b->data = na;
}
static int32_t jvmAlAdd(void* al, void* elem) {
  JArrayListFields* b = alBody(al);
  jvmAlEnsure(al, b->size + 1);
  ((void**)(b->data + 1))[b->size++] = elem;
  return 1;
}
static void jvmAlAddAt(void* al, int32_t idx, void* elem) {
  JArrayListFields* b = alBody(al);
  if (idx < 0 || idx > b->size)
    jvmThrowNew("java/lang/IndexOutOfBoundsException", std::to_string(idx));
  jvmAlEnsure(al, b->size + 1);
  void** el = (void**)(b->data + 1);
  if (idx < b->size)
    memmove(el + idx + 1, el + idx, (size_t)(b->size - idx) * sizeof(void*));
  el[idx] = elem;
  b->size++;
}
static void* jvmAlGet(void* al, int32_t idx) {
  JArrayListFields* b = alBody(al);
  if ((uint32_t)idx >= (uint32_t)b->size)
    jvmThrowNew("java/lang/IndexOutOfBoundsException", std::to_string(idx));
  return ((void**)(b->data + 1))[idx];
}
static void* jvmAlSet(void* al, int32_t idx, void* elem) {
  JArrayListFields* b = alBody(al);
  if ((uint32_t)idx >= (uint32_t)b->size)
    jvmThrowNew("java/lang/IndexOutOfBoundsException", std::to_string(idx));
  void** el = (void**)(b->data + 1);
  void* old = el[idx];
  el[idx] = elem;
  return old;
}
static int32_t jvmAlSize(void* al) { return alBody(al)->size; }
static int32_t jvmAlIsEmpty(void* al) { return alBody(al)->size == 0 ? 1 : 0; }
static void jvmAlClear(void* al) {
  JArrayListFields* b = alBody(al);
  if (b->data && b->size > 0)
    memset(b->data + 1, 0, (size_t)b->size * sizeof(void*));
  b->size = 0;
}
static void* jvmAlRemoveAt(void* al, int32_t idx) {
  JArrayListFields* b = alBody(al);
  if ((uint32_t)idx >= (uint32_t)b->size)
    jvmThrowNew("java/lang/IndexOutOfBoundsException", std::to_string(idx));
  void** el = (void**)(b->data + 1);
  void* old = el[idx];
  if (idx + 1 < b->size)
    memmove(el + idx, el + idx + 1, (size_t)(b->size - idx - 1) * sizeof(void*));
  el[--b->size] = nullptr;
  return old;
}
static int32_t jvmAlIndexOf(void* al, void* elem) {
  JArrayListFields* b = alBody(al);
  if (!b->data)
    return -1;
  void** el = (void**)(b->data + 1);
  for (int32_t i = 0; i < b->size; i++) {
    if (el[i] == elem)
      return i;
    if (elem && el[i] && jvmObjectEquals(elem, el[i]))
      return i;
  }
  return -1;
}
static int32_t jvmAlContains(void* al, void* elem) { return jvmAlIndexOf(al, elem) >= 0 ? 1 : 0; }
static int32_t jvmAlRemoveObj(void* al, void* elem) {
  int32_t idx = jvmAlIndexOf(al, elem);
  if (idx < 0)
    return 0;
  jvmAlRemoveAt(al, idx);
  return 1;
}
static void* jvmAlToArray(void* al) {
  JArrayListFields* b = alBody(al);
  JHeader* res = (JHeader*)jvmNewRefArray(gRt->resolveArrayClass("[Ljava/lang/Object;"), b->size);
  if (b->data && b->size > 0)
    memcpy(res + 1, b->data + 1, (size_t)b->size * sizeof(void*));
  return res;
}
static void* jvmAlToArrayT(void* al, void* dstObj) {
  JArrayListFields* b = alBody(al);
  JHeader* dst = (JHeader*)dstObj;
  if (!dst)
    jvmThrowNew("java/lang/NullPointerException", "");
  if (dst->len < b->size)
    dst = (JHeader*)jvmNewRefArray(dst->cls, b->size);
  if (b->data && b->size > 0)
    memcpy(dst + 1, b->data + 1, (size_t)b->size * sizeof(void*));
  if (dst->len > b->size)
    ((void**)(dst + 1))[b->size] = nullptr;
  return dst;
}
static void* jvmMakeItr(JHeader* arr, int32_t len) {
  JHeader* itr = jvmNewObjRaw(gRt->clsItr);
  JItrFields* f = (JItrFields*)(itr + 1);
  f->arr = arr;
  f->idx = 0;
  f->len = len;
  return itr;
}
static void* jvmAlIterator(void* al) {
  JArrayListFields* b = alBody(al);
  return jvmMakeItr(b->data, b->size);
}
static int32_t jvmItrHasNext(void* itr) {
  if (!itr)
    jvmThrowNew("java/lang/NullPointerException", "");
  JItrFields* f = (JItrFields*)((JHeader*)itr + 1);
  return f->idx < f->len ? 1 : 0;
}
static void* jvmItrNext(void* itr) {
  if (!itr)
    jvmThrowNew("java/lang/NullPointerException", "");
  JItrFields* f = (JItrFields*)((JHeader*)itr + 1);
  if (f->idx >= f->len || !f->arr)
    jvmThrowNew("java/util/NoSuchElementException", "");
  return ((void**)(f->arr + 1))[f->idx++];
}

// --- java/util/HashMap & java/util/HashSet ---
struct JHashMapFields {
  JHeader* keys;
  JHeader* vals;
  JHeader* hashes;
  JHeader* states;
  int32_t size;
  int32_t used;
};
struct JHashSetFields {
  JHeader* map;
};
static JHashMapFields* hmBody(void* p) {
  if (!p)
    jvmThrowNew("java/lang/NullPointerException", "");
  return (JHashMapFields*)((JHeader*)p + 1);
}
static uint32_t hmKeyHash(void* k) {
  if (!k)
    return 0;
  uint32_t h = (uint32_t)jvmObjectHashCode(k);
  return h ^ (h >> 16);
}
static bool hmKeyEq(void* a, void* b) {
  if (a == b)
    return true;
  if (!a || !b)
    return false;
  return jvmObjectEquals(a, b) != 0;
}
static void jvmHmAllocTable(void* hm, int32_t cap) {
  int32_t p2 = 16;
  while (p2 < cap && p2 < (1 << 28))
    p2 <<= 1;
  JHashMapFields* b = hmBody(hm);
  b->keys = (JHeader*)jvmNewRefArray(gRt->resolveArrayClass("[Ljava/lang/Object;"), p2);
  b->vals = (JHeader*)jvmNewRefArray(gRt->resolveArrayClass("[Ljava/lang/Object;"), p2);
  b->hashes = (JHeader*)jvmNewArray(10, p2);
  b->states = (JHeader*)jvmNewArray(8, p2);
  b->size = 0;
  b->used = 0;
}
static void jvmHmInit(void* hm, int32_t cap) {
  JHashMapFields* b = hmBody(hm);
  b->keys = b->vals = b->hashes = b->states = nullptr;
  b->size = b->used = 0;
  if (cap > 0)
    jvmHmAllocTable(hm, cap);
}
static void jvmHmRehash(void* hm, int32_t newCap) {
  JHashMapFields* b = hmBody(hm);
  JHeader *ok = b->keys, *ov = b->vals, *oh = b->hashes, *os = b->states;
  int32_t oldCap = ok ? ok->len : 0;
  jvmHmAllocTable(hm, newCap);
  if (!ok)
    return;
  uint32_t mask = (uint32_t)b->keys->len - 1u;
  void **nk = (void**)(b->keys + 1), **nv = (void**)(b->vals + 1);
  int32_t* nh = (int32_t*)(b->hashes + 1);
  uint8_t* ns = (uint8_t*)(b->states + 1);
  void **pk = (void**)(ok + 1), **pv = (void**)(ov + 1);
  int32_t* ph = (int32_t*)(oh + 1);
  uint8_t* ps = (uint8_t*)(os + 1);
  for (int32_t i = 0; i < oldCap; i++) {
    if (ps[i] != 1)
      continue;
    uint32_t h = (uint32_t)ph[i];
    uint32_t slot = h & mask;
    while (ns[slot] == 1)
      slot = (slot + 1) & mask;
    nk[slot] = pk[i];
    nv[slot] = pv[i];
    nh[slot] = (int32_t)h;
    ns[slot] = 1;
    b->size++;
    b->used++;
  }
}
static void* jvmHmPut(void* hm, void* k, void* v) {
  JHashMapFields* b = hmBody(hm);
  if (!b->keys)
    jvmHmAllocTable(hm, 16);
  else if ((b->used + 1) * 4 >= b->keys->len * 3)
    jvmHmRehash(hm, b->keys->len * 2);
  uint32_t h = hmKeyHash(k);
  uint32_t mask = (uint32_t)b->keys->len - 1u;
  void **ks = (void**)(b->keys + 1), **vs = (void**)(b->vals + 1);
  int32_t* hs = (int32_t*)(b->hashes + 1);
  uint8_t* st = (uint8_t*)(b->states + 1);
  uint32_t slot = h & mask;
  int32_t firstTomb = -1;
  while (true) {
    uint8_t s = st[slot];
    if (s == 0) {
      uint32_t dst = firstTomb >= 0 ? (uint32_t)firstTomb : slot;
      if (firstTomb < 0)
        b->used++;
      ks[dst] = k;
      vs[dst] = v;
      hs[dst] = (int32_t)h;
      st[dst] = 1;
      b->size++;
      return nullptr;
    }
    if (s == 1 && (uint32_t)hs[slot] == h && hmKeyEq(ks[slot], k)) {
      void* old = vs[slot];
      vs[slot] = v;
      return old;
    }
    if (s == 2 && firstTomb < 0)
      firstTomb = (int32_t)slot;
    slot = (slot + 1) & mask;
  }
}
static int32_t jvmHmFindSlot(void* hm, void* k) {
  JHashMapFields* b = hmBody(hm);
  if (!b->keys || b->size == 0)
    return -1;
  uint32_t h = hmKeyHash(k);
  uint32_t mask = (uint32_t)b->keys->len - 1u;
  void** ks = (void**)(b->keys + 1);
  int32_t* hs = (int32_t*)(b->hashes + 1);
  uint8_t* st = (uint8_t*)(b->states + 1);
  uint32_t slot = h & mask;
  while (true) {
    uint8_t s = st[slot];
    if (s == 0)
      return -1;
    if (s == 1 && (uint32_t)hs[slot] == h && hmKeyEq(ks[slot], k))
      return (int32_t)slot;
    slot = (slot + 1) & mask;
  }
}
static void* jvmHmGet(void* hm, void* k) {
  int32_t slot = jvmHmFindSlot(hm, k);
  return slot >= 0 ? ((void**)(hmBody(hm)->vals + 1))[slot] : nullptr;
}
static void* jvmHmGetOrDefault(void* hm, void* k, void* def) {
  int32_t slot = jvmHmFindSlot(hm, k);
  return slot >= 0 ? ((void**)(hmBody(hm)->vals + 1))[slot] : def;
}
static int32_t jvmHmContainsKey(void* hm, void* k) { return jvmHmFindSlot(hm, k) >= 0 ? 1 : 0; }
static void* jvmHmRemove(void* hm, void* k) {
  int32_t slot = jvmHmFindSlot(hm, k);
  if (slot < 0)
    return nullptr;
  JHashMapFields* b = hmBody(hm);
  void* old = ((void**)(b->vals + 1))[slot];
  ((void**)(b->keys + 1))[slot] = nullptr;
  ((void**)(b->vals + 1))[slot] = nullptr;
  ((uint8_t*)(b->states + 1))[slot] = 2;
  b->size--;
  return old;
}
static int32_t jvmHmSize(void* hm) { return hmBody(hm)->size; }
static int32_t jvmHmIsEmpty(void* hm) { return hmBody(hm)->size == 0 ? 1 : 0; }
static void jvmHmClear(void* hm) {
  JHashMapFields* b = hmBody(hm);
  if (b->keys) {
    int32_t n = b->keys->len;
    memset(b->keys + 1, 0, (size_t)n * sizeof(void*));
    memset(b->vals + 1, 0, (size_t)n * sizeof(void*));
    memset(b->states + 1, 0, (size_t)n);
  }
  b->size = 0;
  b->used = 0;
}
static void* jvmHmExtractList(void* hm, bool takeVals) {
  JHashMapFields* b = hmBody(hm);
  JHeader* list = jvmNewObjRaw(gRt->clsArrayList);
  jvmAlInit(list, b->size);
  if (b->keys && b->size > 0) {
    int32_t n = b->keys->len;
    void** src = (void**)((takeVals ? b->vals : b->keys) + 1);
    uint8_t* st = (uint8_t*)(b->states + 1);
    for (int32_t i = 0; i < n; i++)
      if (st[i] == 1)
        jvmAlAdd(list, src[i]);
  }
  return list;
}
static void* jvmHmKeySet(void* hm) { return jvmHmExtractList(hm, false); }
static void* jvmHmValues(void* hm) { return jvmHmExtractList(hm, true); }

static JHeader* hsMap(void* hs) {
  if (!hs)
    jvmThrowNew("java/lang/NullPointerException", "");
  JHashSetFields* f = (JHashSetFields*)((JHeader*)hs + 1);
  if (!f->map) {
    f->map = jvmNewObjRaw(gRt->clsHashMap);
    jvmHmInit(f->map, 16);
  }
  return f->map;
}
static void jvmHsInit(void* hs, int32_t cap) {
  if (!hs)
    jvmThrowNew("java/lang/NullPointerException", "");
  JHashSetFields* f = (JHashSetFields*)((JHeader*)hs + 1);
  f->map = jvmNewObjRaw(gRt->clsHashMap);
  jvmHmInit(f->map, cap);
}
static int32_t jvmHsAdd(void* hs, void* elem) {
  JHeader* m = hsMap(hs);
  int32_t prev = hmBody(m)->size;
  jvmHmPut(m, elem, m);
  return hmBody(m)->size > prev ? 1 : 0;
}
static int32_t jvmHsContains(void* hs, void* elem) { return jvmHmContainsKey(hsMap(hs), elem); }
static int32_t jvmHsRemove(void* hs, void* elem) {
  JHeader* m = hsMap(hs);
  int32_t prev = hmBody(m)->size;
  jvmHmRemove(m, elem);
  return hmBody(m)->size < prev ? 1 : 0;
}
static int32_t jvmHsSize(void* hs) { return jvmHmSize(hsMap(hs)); }
static int32_t jvmHsIsEmpty(void* hs) { return jvmHmIsEmpty(hsMap(hs)); }
static void jvmHsClear(void* hs) { jvmHmClear(hsMap(hs)); }
static void* jvmHsIterator(void* hs) { return jvmAlIterator(jvmHmKeySet(hsMap(hs))); }

// Generic Collection/Iterable/Set/List interface dispatchers
static int32_t jvmCollAdd(void* c, void* e) {
  if (!c)
    jvmThrowNew("java/lang/NullPointerException", "");
  return ((JHeader*)c)->cls == gRt->clsHashSet ? jvmHsAdd(c, e) : jvmAlAdd(c, e);
}
static int32_t jvmCollContains(void* c, void* e) {
  if (!c)
    jvmThrowNew("java/lang/NullPointerException", "");
  return ((JHeader*)c)->cls == gRt->clsHashSet ? jvmHsContains(c, e) : jvmAlContains(c, e);
}
static int32_t jvmCollRemoveObj(void* c, void* e) {
  if (!c)
    jvmThrowNew("java/lang/NullPointerException", "");
  return ((JHeader*)c)->cls == gRt->clsHashSet ? jvmHsRemove(c, e) : jvmAlRemoveObj(c, e);
}
static int32_t jvmCollSize(void* c) {
  if (!c)
    jvmThrowNew("java/lang/NullPointerException", "");
  return ((JHeader*)c)->cls == gRt->clsHashSet ? jvmHsSize(c) : jvmAlSize(c);
}
static int32_t jvmCollIsEmpty(void* c) {
  if (!c)
    jvmThrowNew("java/lang/NullPointerException", "");
  return ((JHeader*)c)->cls == gRt->clsHashSet ? jvmHsIsEmpty(c) : jvmAlIsEmpty(c);
}
static void jvmCollClear(void* c) {
  if (!c)
    jvmThrowNew("java/lang/NullPointerException", "");
  if (((JHeader*)c)->cls == gRt->clsHashSet)
    jvmHsClear(c);
  else
    jvmAlClear(c);
}
static void* jvmCollIterator(void* c) {
  if (!c)
    jvmThrowNew("java/lang/NullPointerException", "");
  return ((JHeader*)c)->cls == gRt->clsHashSet ? jvmHsIterator(c) : jvmAlIterator(c);
}

// --- java/util/Random (exact Java SE 48-bit LCG specification) ---
static uint64_t& rngSeed(void* r) {
  if (!r)
    jvmThrowNew("java/lang/NullPointerException", "");
  return *(uint64_t*)((uint8_t*)r + gRt->clsRandom->fields[0].offset);
}
static void jvmRngSetSeed(void* r, int64_t seed) {
  rngSeed(r) = ((uint64_t)seed ^ 0x5DEECE66DULL) & ((1ULL << 48) - 1ULL);
}
static void jvmRngInitDefault(void* r) {
  static uint64_t uniq = 8682522807148012ULL;
  uniq *= 1181783497276652981ULL;
  jvmRngSetSeed(r, (int64_t)(uniq ^ (uint64_t)jvmNanoTime()));
}
static int32_t jvmRngNext(void* r, int32_t bits) {
  uint64_t& s = rngSeed(r);
  s = (s * 0x5DEECE66DULL + 0xBULL) & ((1ULL << 48) - 1ULL);
  return (int32_t)(s >> (48 - bits));
}
static int32_t jvmRngNextInt(void* r) { return jvmRngNext(r, 32); }
static int32_t jvmRngNextIntBound(void* r, int32_t bound) {
  if (bound <= 0)
    jvmThrowNew("java/lang/IllegalArgumentException", "bound must be positive");
  if ((bound & -bound) == bound)
    return (int32_t)(((int64_t)bound * (int64_t)jvmRngNext(r, 31)) >> 31);
  int32_t bits, val;
  do {
    bits = jvmRngNext(r, 31);
    val = bits % bound;
  } while (bits - val + (bound - 1) < 0);
  return val;
}
static int64_t jvmRngNextLong(void* r) {
  int64_t hi = (int64_t)jvmRngNext(r, 32);
  int64_t lo = (int64_t)jvmRngNext(r, 32);
  return (hi << 32) + lo;
}
static double jvmRngNextDouble(void* r) {
  int64_t hi = (int64_t)jvmRngNext(r, 26);
  int64_t lo = (int64_t)jvmRngNext(r, 27);
  return (double)((hi << 27) + lo) * (1.0 / (double)(1ULL << 53));
}
static float jvmRngNextFloat(void* r) { return (float)jvmRngNext(r, 24) / (float)(1u << 24); }
static int32_t jvmRngNextBool(void* r) { return jvmRngNext(r, 1) != 0 ? 1 : 0; }

static int32_t jvmParseInt(void* sObj) {
  if (!sObj)
    jvmThrowNew("java/lang/NumberFormatException", "null");
  const char* s = jstrData((JHeader*)sObj);
  char* end = nullptr;
  long v = strtol(s, &end, 10);
  if (!s || s == end || *end != '\0')
    jvmThrowNew("java/lang/NumberFormatException", s ? s : "null");
  return (int32_t)v;
}
static int64_t jvmParseLong(void* sObj) {
  if (!sObj)
    jvmThrowNew("java/lang/NumberFormatException", "null");
  const char* s = jstrData((JHeader*)sObj);
  char* end = nullptr;
  long long v = strtoll(s, &end, 10);
  if (!s || s == end || *end != '\0')
    jvmThrowNew("java/lang/NumberFormatException", s ? s : "null");
  return (int64_t)v;
}
static double jvmParseDouble(void* sObj) {
  if (!sObj)
    jvmThrowNew("java/lang/NumberFormatException", "null");
  const char* s = jstrData((JHeader*)sObj);
  char* end = nullptr;
  double v = strtod(s, &end);
  if (!s || s == end || *end != '\0')
    jvmThrowNew("java/lang/NumberFormatException", s ? s : "null");
  return v;
}

static float jvmFrem(float a, float b) { return fmodf(a, b); }
static double jvmDrem(double a, double b) { return fmod(a, b); }
static double jvmSin(double x) { return sin(x); }
static double jvmCos(double x) { return cos(x); }
static double jvmTan(double x) { return tan(x); }
static double jvmPow(double a, double b) { return pow(a, b); }
static double jvmLog(double x) { return log(x); }
static double jvmExp(double x) { return exp(x); }
static double jvmAtan2(double y, double x) { return atan2(y, x); }
static int64_t jvmMathRoundD(double x) { return std::isnan(x) ? 0 : (int64_t)floor(x + 0.5); }
static int32_t jvmMathRoundF(float x) { return std::isnan(x) ? 0 : (int32_t)floorf(x + 0.5f); }
static double jvmMathMinD(double a, double b) {
  if (std::isnan(a) || std::isnan(b))
    return NAN;
  if (a == 0.0 && b == 0.0)
    return (std::signbit(a) || std::signbit(b)) ? -0.0 : 0.0;
  return a < b ? a : b;
}
static double jvmMathMaxD(double a, double b) {
  if (std::isnan(a) || std::isnan(b))
    return NAN;
  if (a == 0.0 && b == 0.0)
    return (std::signbit(a) && std::signbit(b)) ? -0.0 : 0.0;
  return a > b ? a : b;
}
static float jvmMathMinF(float a, float b) {
  if (std::isnan(a) || std::isnan(b))
    return NAN;
  if (a == 0.0f && b == 0.0f)
    return (std::signbit(a) || std::signbit(b)) ? -0.0f : 0.0f;
  return a < b ? a : b;
}
static float jvmMathMaxF(float a, float b) {
  if (std::isnan(a) || std::isnan(b))
    return NAN;
  if (a == 0.0f && b == 0.0f)
    return (std::signbit(a) && std::signbit(b)) ? -0.0f : 0.0f;
  return a > b ? a : b;
}

static void jvmHostClinit(void* clsPtr) {
  if (gRt && clsPtr)
    jvmEnsureClinit(*gRt, (JClass*)clsPtr);
}

// --- Dispatch helpers (Interpreter <-> JIT bridge & dynamic virtual dispatch) ---

static bool callJitFn(JMethod* m, const std::vector<JVal>& args, JVal& out) {
  if (!m || !m->jitFn)
    return false;
  size_t n = args.size();
  bool allIntRef = true;
  for (const JVal& a : args)
    if (a.ty == JT_FLOAT || a.ty == JT_DOUBLE)
      allIntRef = false;
  if (allIntRef && n <= 6) {
    intptr_t a[6] = {};
    for (size_t i = 0; i < n; i++)
      a[i] = (intptr_t)args[i].u;
    if (m->ret == JT_VOID) {
      ((void (*)(intptr_t, intptr_t, intptr_t, intptr_t, intptr_t, intptr_t))m->jitFn)(a[0], a[1], a[2], a[3], a[4], a[5]);
      out = {};
    } else if (m->ret == JT_DOUBLE) {
      double r = ((double (*)(intptr_t, intptr_t, intptr_t, intptr_t, intptr_t, intptr_t))m->jitFn)(a[0], a[1], a[2], a[3], a[4], a[5]);
      out = JVal::ofDouble(r);
    } else if (m->ret == JT_FLOAT) {
      float r = ((float (*)(intptr_t, intptr_t, intptr_t, intptr_t, intptr_t, intptr_t))m->jitFn)(a[0], a[1], a[2], a[3], a[4], a[5]);
      out = JVal::ofFloat(r);
    } else {
      intptr_t r = ((intptr_t (*)(intptr_t, intptr_t, intptr_t, intptr_t, intptr_t, intptr_t))m->jitFn)(a[0], a[1], a[2], a[3], a[4], a[5]);
      out = m->ret == JT_INT ? JVal::ofInt((int32_t)r) : m->ret == JT_LONG ? JVal::ofLong((int64_t)r)
                                                                           : JVal::ofRef((void*)r);
    }
    return true;
  }
  return false;
}

static JVal invokeMethod(JvmRuntime& rt, JClass& cls, JMethod& m, const std::vector<JVal>& args) {
  JVal r;
  if (rt.jitEnabled && m.jitFn && callJitFn(&m, args, r))
    return r;
  return interpret(rt, cls, m, args);
}

static void jvmEnsureClinit(JvmRuntime& rt, JClass* cls) {
  if (!cls || cls->clinitDone)
    return;
  cls->clinitDone = true;
  if (cls->superCls)
    jvmEnsureClinit(rt, cls->superCls);
  if (JMethod* cm = rt.findOwnMethod(cls, "<clinit>", "()V"))
    if (!cm->code.empty())
      invokeMethod(rt, *cls, *cm, {});
}

// Universal JIT -> runtime trampoline for un-devirtualized virtual/interface or interpreted calls.
static uint64_t jvmInvokeMethodRaw(void* clsPtr, void* methodPtr, uint64_t* rawArgs, int32_t nargs) {
  JClass* cls = (JClass*)clsPtr;
  JMethod* m = (JMethod*)methodPtr;
  std::vector<JVal> args((size_t)nargs);
  size_t off = 0;
  if (!m->isStatic)
    args[off++] = JVal::ofRef((void*)(uintptr_t)rawArgs[0]);
  for (size_t i = 0; i < m->params.size() && off + i < (size_t)nargs; i++) {
    JType t = m->params[i];
    uint64_t raw = rawArgs[off + i];
    args[off + i] = JVal{raw, t};
  }
  JVal res = interpret(*gRt, *cls, *m, args);
  return res.u;
}

static bool tryBuiltinCall(JvmRuntime& rt, const std::string& cn, const std::string& mn, const std::string& md,
                           const std::vector<JVal>& ca, const std::vector<char>& pRaw, JVal& out);

static JVal invokeLambda(JvmRuntime& rt, JHeader* lambdaObj, const std::vector<JVal>& samArgs) {
  JLambdaBody* lb = (JLambdaBody*)(lambdaObj + 1);
  JLambdaInfo* info = lb->info;
  uint64_t* caps = (uint64_t*)(lb + 1);

  std::vector<JType> implParams;
  std::vector<char> implRaw;
  JType implRet = JT_VOID;
  parseMethodDesc(info->implMethodDesc, implParams, implRet, &implRaw);

  std::vector<JVal> callArgs;
  JHeader* newInst = nullptr;
  if (info->implKind == 8) {
    if (!info->implCls)
      info->implCls = rt.resolveClass(info->implClsName);
    newInst = jvmNewObjRaw(info->implCls);
    callArgs.push_back(JVal::ofRef(newInst));
  }
  for (size_t i = 0; i < info->capTypes.size(); i++)
    callArgs.push_back(JVal{caps[i], info->capTypes[i]});

  bool implHasRecv = (info->implKind != 6 && info->implKind != 8);
  size_t capOffset = info->capTypes.size();
  for (size_t i = 0; i < samArgs.size(); i++) {
    JVal v = samArgs[i];
    size_t pos = capOffset + i;
    char wantRaw = (implHasRecv && pos == 0) ? 'L' : (pos - (implHasRecv ? 1 : 0) < implRaw.size() ? implRaw[pos - (implHasRecv ? 1 : 0)] : 'L');
    // Unbox if SAM parameter was erased Object and target expects a primitive.
    if (v.ty == JT_REF && wantRaw != 'L' && wantRaw != '[') {
      if (wantRaw == 'I')
        v = JVal::ofInt(jvmUnboxInt(v.p()));
      else if (wantRaw == 'J')
        v = JVal::ofLong(jvmUnboxLong(v.p()));
      else if (wantRaw == 'D')
        v = JVal::ofDouble(jvmUnboxDouble(v.p()));
      else if (wantRaw == 'F')
        v = JVal::ofFloat(jvmUnboxFloat(v.p()));
      else if (wantRaw == 'Z')
        v = JVal::ofInt(jvmUnboxBool(v.p()));
      else if (wantRaw == 'C')
        v = JVal::ofInt(jvmUnboxChar(v.p()));
    } else if (v.ty != JT_REF && (wantRaw == 'L' || wantRaw == '[')) {
      char haveRaw = i < info->samRaw.size() ? info->samRaw[i] : 'I';
      if (haveRaw == 'Z')
        v = JVal::ofRef(jvmBoxBool(v.i()));
      else if (haveRaw == 'C')
        v = JVal::ofRef(jvmBoxChar(v.i()));
      else if (v.ty == JT_INT)
        v = JVal::ofRef(jvmBoxInt(v.i()));
      else if (v.ty == JT_LONG)
        v = JVal::ofRef(jvmBoxLong(v.l()));
      else if (v.ty == JT_DOUBLE)
        v = JVal::ofRef(jvmBoxDouble(v.d()));
      else if (v.ty == JT_FLOAT)
        v = JVal::ofRef(jvmBoxFloat(v.f()));
    }
    callArgs.push_back(v);
  }

  JVal res;
  JMethod* targetM = info->implMethod;
  if ((info->implKind == 5 || info->implKind == 9) && !callArgs.empty() && callArgs[0].p()) {
    JClass* dc = ((JHeader*)callArgs[0].p())->cls;
    if (dc && !dc->isBuiltin)
      if (JMethod* vm = rt.findVirtualMethod(dc, info->implMethodName, info->implMethodDesc))
        targetM = vm;
  }
  if (targetM) {
    res = invokeMethod(rt, *targetM->owner, *targetM, callArgs);
  } else {
    bool ok = tryBuiltinCall(rt, info->implClsName, info->implMethodName, info->implMethodDesc, callArgs, implRaw, res);
    if (!ok) {
      fprintf(stderr, "jvm: unresolved lambda target %s.%s%s\n", info->implClsName.c_str(), info->implMethodName.c_str(), info->implMethodDesc.c_str());
      exit(1);
    }
  }
  if (info->implKind == 8)
    return JVal::ofRef(newInst);

  // Box or unbox return value if SAM return differs from implMethod return.
  if (info->samRet == JT_REF && implRet != JT_REF && implRet != JT_VOID) {
    char retRaw = info->implMethodDesc.back();
    if (retRaw == 'Z')
      res = JVal::ofRef(jvmBoxBool(res.i()));
    else if (retRaw == 'C')
      res = JVal::ofRef(jvmBoxChar(res.i()));
    else if (implRet == JT_INT)
      res = JVal::ofRef(jvmBoxInt(res.i()));
    else if (implRet == JT_LONG)
      res = JVal::ofRef(jvmBoxLong(res.l()));
    else if (implRet == JT_DOUBLE)
      res = JVal::ofRef(jvmBoxDouble(res.d()));
    else if (implRet == JT_FLOAT)
      res = JVal::ofRef(jvmBoxFloat(res.f()));
  } else if (info->samRet != JT_REF && info->samRet != JT_VOID && implRet == JT_REF) {
    if (info->samRetRaw == 'Z')
      res = JVal::ofInt(jvmUnboxBool(res.p()));
    else if (info->samRetRaw == 'C')
      res = JVal::ofInt(jvmUnboxChar(res.p()));
    else if (info->samRet == JT_INT)
      res = JVal::ofInt(jvmUnboxInt(res.p()));
    else if (info->samRet == JT_LONG)
      res = JVal::ofLong(jvmUnboxLong(res.p()));
    else if (info->samRet == JT_DOUBLE)
      res = JVal::ofDouble(jvmUnboxDouble(res.p()));
    else if (info->samRet == JT_FLOAT)
      res = JVal::ofFloat(jvmUnboxFloat(res.p()));
  }
  return res;
}

static uint64_t jvmInvokeVirtualRaw(void* obj, const char* name, const char* desc, uint64_t* rawArgs, int32_t nargs) {
  if (!obj)
    jvmThrowNew("java/lang/NullPointerException", "");
  JHeader* h = (JHeader*)obj;
  if (h->kind == HK_LAMBDA) {
    JLambdaBody* lb = (JLambdaBody*)(h + 1);
    if (lb->info && lb->info->samName == name && lb->info->samDesc == desc) {
      std::vector<JVal> samArgs;
      for (size_t i = 0; i < lb->info->samParams.size() && (int32_t)(i + 1) < nargs; i++)
        samArgs.push_back(JVal{rawArgs[i + 1], lb->info->samParams[i]});
      return invokeLambda(*gRt, h, samArgs).u;
    }
  }
  JClass* dynCls = h->cls;
  if (!dynCls)
    jvmThrowNew("java/lang/NullPointerException", "");
  if (dynCls->isArray && std::string_view(name) == "clone")
    return (uint64_t)(uintptr_t)jvmArrayClone(obj);
  if (JMethod* m = gRt->findVirtualMethod(dynCls, name, desc))
    return jvmInvokeMethodRaw(m->owner, m, rawArgs, nargs);
  // Check built-in hierarchy (ArrayList, HashMap, HashSet, Iterator, Enum, String, etc.)
  std::vector<JType> pty;
  std::vector<char> pRaw;
  JType rty = JT_VOID;
  parseMethodDesc(desc, pty, rty, &pRaw);
  std::vector<JVal> ca((size_t)nargs);
  ca[0] = JVal::ofRef(obj);
  for (size_t i = 0; i < pty.size() && (int32_t)(i + 1) < nargs; i++)
    ca[i + 1] = JVal{rawArgs[i + 1], pty[i]};
  JVal out;
  for (JClass* cur = dynCls; cur; cur = cur->superCls)
    if (tryBuiltinCall(*gRt, cur->name, name, desc, ca, pRaw, out))
      return out.u;
  fprintf(stderr, "jvm: AbstractMethodError: %s.%s%s\n", dynCls->name.c_str(), name, desc);
  exit(1);
}

// --- Built-in JDK Call Dispatch (Interpreter) ---

static bool tryBuiltinCall(JvmRuntime& rt, const std::string& cn, const std::string& mn, const std::string& md,
                           const std::vector<JVal>& ca, const std::vector<char>& pRaw, JVal& out) {
  if (cn == "java/lang/Object") {
    if (mn == "<init>")
      return true;
    if (mn == "equals")
      return out = JVal::ofInt(jvmObjectEquals(ca[0].p(), ca[1].p())), true;
    if (mn == "hashCode")
      return out = JVal::ofInt(jvmObjectHashCode(ca[0].p())), true;
    if (mn == "toString")
      return out = JVal::ofRef(jvmObjectToString(ca[0].p())), true;
    if (mn == "getClass") {
      if (!ca[0].p())
        jvmThrowNew("java/lang/NullPointerException", "");
      return out = JVal::ofRef(jvmClassObj(((JHeader*)ca[0].p())->cls)), true;
    }
    if (mn == "clone" && ca[0].p() && ((JHeader*)ca[0].p())->cls && ((JHeader*)ca[0].p())->cls->isArray)
      return out = JVal::ofRef(jvmArrayClone(ca[0].p())), true;
  } else if (!cn.empty() && cn[0] == '[' && mn == "clone") {
    return out = JVal::ofRef(jvmArrayClone(ca[0].p())), true;
  } else if (cn == "java/lang/Class") {
    if (mn == "getName")
      return out = JVal::ofRef(jvmClassGetName(ca[0].p())), true;
    if (mn == "getSimpleName")
      return out = JVal::ofRef(jvmClassGetSimpleName(ca[0].p())), true;
    if (mn == "toString")
      return out = JVal::ofRef(jvmObjectToString(ca[0].p())), true;
  } else if (cn == "java/lang/Enum") {
    if (mn == "<init>")
      return jvmEnumInit(ca[0].p(), ca[1].p(), ca[2].i()), true;
    if (mn == "name" || mn == "toString")
      return out = JVal::ofRef(jvmEnumName(ca[0].p())), true;
    if (mn == "ordinal")
      return out = JVal::ofInt(jvmEnumOrdinal(ca[0].p())), true;
    if (mn == "compareTo")
      return out = JVal::ofInt(jvmEnumCompareTo(ca[0].p(), ca[1].p())), true;
    if (mn == "equals")
      return out = JVal::ofInt(ca[0].p() == ca[1].p() ? 1 : 0), true;
    if (mn == "hashCode")
      return out = JVal::ofInt(jvmObjectHashCode(ca[0].p())), true;
  } else if (cn == "java/io/PrintStream") {
    if (mn == "println") {
      if (pRaw.empty())
        jvmPrintlnV(ca[0].p());
      else if (pRaw[0] == 'Z')
        jvmPrintlnZ(ca[0].p(), ca[1].i());
      else if (pRaw[0] == 'C')
        jvmPrintlnC(ca[0].p(), ca[1].i());
      else if (pRaw[0] == 'I' || pRaw[0] == 'B' || pRaw[0] == 'S')
        jvmPrintlnI(ca[0].p(), ca[1].i());
      else if (pRaw[0] == 'J')
        jvmPrintlnL(ca[0].p(), ca[1].l());
      else if (pRaw[0] == 'F')
        jvmPrintlnF(ca[0].p(), ca[1].f());
      else if (pRaw[0] == 'D')
        jvmPrintlnD(ca[0].p(), ca[1].d());
      else
        jvmPrintlnObj(ca[0].p(), ca[1].p());
      return true;
    }
    if (mn == "print") {
      if (pRaw[0] == 'Z')
        jvmPrintZ(ca[0].p(), ca[1].i());
      else if (pRaw[0] == 'C')
        jvmPrintC(ca[0].p(), ca[1].i());
      else if (pRaw[0] == 'I' || pRaw[0] == 'B' || pRaw[0] == 'S')
        jvmPrintI(ca[0].p(), ca[1].i());
      else if (pRaw[0] == 'J')
        jvmPrintL(ca[0].p(), ca[1].l());
      else if (pRaw[0] == 'F')
        jvmPrintF(ca[0].p(), ca[1].f());
      else if (pRaw[0] == 'D')
        jvmPrintD(ca[0].p(), ca[1].d());
      else
        jvmPrintObj(ca[0].p(), ca[1].p());
      return true;
    }
    if (mn == "printf" || mn == "format")
      return out = JVal::ofRef(pRaw.size() == 3 ? jvmPrintf(ca[0].p(), ca[2].p(), ca[3].p()) : jvmPrintf(ca[0].p(), ca[1].p(), ca[2].p())), true;
  } else if (cn == "java/lang/String") {
    if (mn == "length")
      return out = JVal::ofInt(jvmStrLen(ca[0].p())), true;
    if (mn == "isEmpty")
      return out = JVal::ofInt(jvmStrLen(ca[0].p()) == 0 ? 1 : 0), true;
    if (mn == "charAt")
      return out = JVal::ofInt(jvmStrCharAt(ca[0].p(), ca[1].i())), true;
    if (mn == "equals")
      return out = JVal::ofInt(jvmObjectEquals(ca[0].p(), ca[1].p())), true;
    if (mn == "hashCode")
      return out = JVal::ofInt(jvmObjectHashCode(ca[0].p())), true;
    if (mn == "toString")
      return out = ca[0], true;
    if (mn == "concat")
      return out = JVal::ofRef(jvmStrConcat(ca[0].p(), ca[1].p())), true;
    if (mn == "substring") {
      if (pRaw.size() == 1)
        return out = JVal::ofRef(jvmStrSub1(ca[0].p(), ca[1].i())), true;
      return out = JVal::ofRef(jvmStrSub2(ca[0].p(), ca[1].i(), ca[2].i())), true;
    }
    if (mn == "indexOf") {
      if (pRaw[0] == 'I')
        return out = JVal::ofInt(jvmStrIndexOfC(ca[0].p(), ca[1].i(), pRaw.size() >= 2 ? ca[2].i() : 0)), true;
      return out = JVal::ofInt(jvmStrIndexOfS(ca[0].p(), ca[1].p(), pRaw.size() >= 2 ? ca[2].i() : 0)), true;
    }
    if (mn == "lastIndexOf") {
      if (pRaw[0] == 'I')
        return out = JVal::ofInt(jvmStrLastIndexOfC(ca[0].p(), ca[1].i(), pRaw.size() >= 2 ? ca[2].i() : INT32_MAX)), true;
      return out = JVal::ofInt(jvmStrLastIndexOfS(ca[0].p(), ca[1].p())), true;
    }
    if (mn == "startsWith")
      return out = JVal::ofInt(jvmStrStartsWith(ca[0].p(), ca[1].p(), pRaw.size() >= 2 ? ca[2].i() : 0)), true;
    if (mn == "endsWith")
      return out = JVal::ofInt(jvmStrEndsWith(ca[0].p(), ca[1].p())), true;
    if (mn == "trim")
      return out = JVal::ofRef(jvmStrTrim(ca[0].p())), true;
    if (mn == "toLowerCase")
      return out = JVal::ofRef(jvmStrToCase(ca[0].p(), 0)), true;
    if (mn == "toUpperCase")
      return out = JVal::ofRef(jvmStrToCase(ca[0].p(), 1)), true;
    if (mn == "replace") {
      if (pRaw[0] == 'C')
        return out = JVal::ofRef(jvmStrReplaceC(ca[0].p(), ca[1].i(), ca[2].i())), true;
      return out = JVal::ofRef(jvmStrReplaceS(ca[0].p(), ca[1].p(), ca[2].p())), true;
    }
    if (mn == "split")
      return out = JVal::ofRef(jvmStrSplit(ca[0].p(), ca[1].p())), true;
    if (mn == "toCharArray")
      return out = JVal::ofRef(jvmStrToCharArray(ca[0].p())), true;
    if (mn == "compareTo")
      return out = JVal::ofInt(jvmStrCompareTo(ca[0].p(), ca[1].p())), true;
    if (mn == "format")
      return out = JVal::ofRef(jvmStringFormat(ca[0].p(), ca[1].p())), true;
    if (mn == "valueOf" && pRaw.size() == 1) {
      char r = pRaw[0];
      if (r == 'Z')
        return out = JVal::ofRef(jvmStrValZ(ca[0].i())), true;
      if (r == 'C')
        return out = JVal::ofRef(jvmStrValC(ca[0].i())), true;
      if (r == 'I' || r == 'B' || r == 'S')
        return out = JVal::ofRef(jvmStrValI(ca[0].i())), true;
      if (r == 'J')
        return out = JVal::ofRef(jvmStrValL(ca[0].l())), true;
      if (r == 'F')
        return out = JVal::ofRef(jvmStrValF(ca[0].f())), true;
      if (r == 'D')
        return out = JVal::ofRef(jvmStrValD(ca[0].d())), true;
      if (r == '[')
        return out = JVal::ofRef(jvmStrValChars(ca[0].p())), true;
      return out = JVal::ofRef(jvmStrValObj(ca[0].p())), true;
    }
  } else if (cn == "java/lang/StringBuilder" || cn == "java/lang/StringBuffer") {
    if (mn == "<init>") {
      jvmSbInitStr(ca[0].p(), pRaw.size() == 1 && pRaw[0] == 'L' ? ca[1].p() : nullptr);
      return true;
    }
    if (mn == "append" && pRaw.size() == 1) {
      char r = pRaw[0];
      if (r == 'Z')
        out = JVal::ofRef(jvmSbAppendZ(ca[0].p(), ca[1].i()));
      else if (r == 'C')
        out = JVal::ofRef(jvmSbAppendC(ca[0].p(), ca[1].i()));
      else if (r == 'I' || r == 'B' || r == 'S')
        out = JVal::ofRef(jvmSbAppendI(ca[0].p(), ca[1].i()));
      else if (r == 'J')
        out = JVal::ofRef(jvmSbAppendL(ca[0].p(), ca[1].l()));
      else if (r == 'F')
        out = JVal::ofRef(jvmSbAppendF(ca[0].p(), ca[1].f()));
      else if (r == 'D')
        out = JVal::ofRef(jvmSbAppendD(ca[0].p(), ca[1].d()));
      else if (r == '[')
        out = JVal::ofRef(jvmSbAppendChars(ca[0].p(), ca[1].p()));
      else
        out = JVal::ofRef(jvmSbAppendObj(ca[0].p(), ca[1].p()));
      return true;
    }
    if (mn == "toString")
      return out = JVal::ofRef(jvmSbToString(ca[0].p())), true;
    if (mn == "length")
      return out = JVal::ofInt(jvmSbLen(ca[0].p())), true;
    if (mn == "setLength")
      return jvmSbSetLen(ca[0].p(), ca[1].i()), true;
    if (mn == "charAt")
      return out = JVal::ofInt(jvmSbCharAt(ca[0].p(), ca[1].i())), true;
  } else if (cn == "java/lang/Math" || cn == "java/lang/StrictMath") {
    if (mn == "sqrt")
      return out = JVal::ofDouble(sqrt(ca[0].d())), true;
    if (mn == "abs") {
      if (pRaw[0] == 'I')
        return out = JVal::ofInt(ca[0].i() == INT32_MIN ? INT32_MIN : (ca[0].i() < 0 ? -ca[0].i() : ca[0].i())), true;
      if (pRaw[0] == 'J')
        return out = JVal::ofLong(ca[0].l() == INT64_MIN ? INT64_MIN : (ca[0].l() < 0 ? -ca[0].l() : ca[0].l())), true;
      if (pRaw[0] == 'F')
        return out = JVal::ofFloat(fabsf(ca[0].f())), true;
      return out = JVal::ofDouble(fabs(ca[0].d())), true;
    }
    if (mn == "min") {
      if (pRaw[0] == 'I')
        return out = JVal::ofInt(std::min(ca[0].i(), ca[1].i())), true;
      if (pRaw[0] == 'J')
        return out = JVal::ofLong(std::min(ca[0].l(), ca[1].l())), true;
      if (pRaw[0] == 'F')
        return out = JVal::ofFloat(jvmMathMinF(ca[0].f(), ca[1].f())), true;
      return out = JVal::ofDouble(jvmMathMinD(ca[0].d(), ca[1].d())), true;
    }
    if (mn == "max") {
      if (pRaw[0] == 'I')
        return out = JVal::ofInt(std::max(ca[0].i(), ca[1].i())), true;
      if (pRaw[0] == 'J')
        return out = JVal::ofLong(std::max(ca[0].l(), ca[1].l())), true;
      if (pRaw[0] == 'F')
        return out = JVal::ofFloat(jvmMathMaxF(ca[0].f(), ca[1].f())), true;
      return out = JVal::ofDouble(jvmMathMaxD(ca[0].d(), ca[1].d())), true;
    }
    if (mn == "floor")
      return out = JVal::ofDouble(floor(ca[0].d())), true;
    if (mn == "ceil")
      return out = JVal::ofDouble(ceil(ca[0].d())), true;
    if (mn == "sin")
      return out = JVal::ofDouble(sin(ca[0].d())), true;
    if (mn == "cos")
      return out = JVal::ofDouble(cos(ca[0].d())), true;
    if (mn == "tan")
      return out = JVal::ofDouble(tan(ca[0].d())), true;
    if (mn == "pow")
      return out = JVal::ofDouble(pow(ca[0].d(), ca[1].d())), true;
    if (mn == "log")
      return out = JVal::ofDouble(log(ca[0].d())), true;
    if (mn == "exp")
      return out = JVal::ofDouble(exp(ca[0].d())), true;
    if (mn == "atan2")
      return out = JVal::ofDouble(atan2(ca[0].d(), ca[1].d())), true;
    if (mn == "round")
      return out = pRaw[0] == 'F' ? JVal::ofInt(jvmMathRoundF(ca[0].f())) : JVal::ofLong(jvmMathRoundD(ca[0].d())), true;
  } else if (cn == "java/util/Arrays") {
    if (mn == "fill" && pRaw.size() == 2) {
      char r = pRaw[1];
      if (r == 'Z' || r == 'B')
        jvmArraysFillB(ca[0].p(), ca[1].i());
      else if (r == 'C' || r == 'S')
        jvmArraysFillS(ca[0].p(), ca[1].i());
      else if (r == 'I')
        jvmArraysFillI(ca[0].p(), ca[1].i());
      else if (r == 'J')
        jvmArraysFillL(ca[0].p(), ca[1].l());
      else if (r == 'F')
        jvmArraysFillF(ca[0].p(), ca[1].f());
      else if (r == 'D')
        jvmArraysFillD(ca[0].p(), ca[1].d());
      else
        jvmArraysFillRef(ca[0].p(), ca[1].p());
      return true;
    }
    if (mn == "fill" && pRaw.size() == 4) {
      char r = pRaw[3];
      if (r == 'Z' || r == 'B')
        jvmArraysFillRangeB(ca[0].p(), ca[1].i(), ca[2].i(), ca[3].i());
      else if (r == 'D')
        jvmArraysFillRangeD(ca[0].p(), ca[1].i(), ca[2].i(), ca[3].d());
      else
        jvmArraysFillRangeI(ca[0].p(), ca[1].i(), ca[2].i(), ca[3].i());
      return true;
    }
    if (mn == "copyOf")
      return out = JVal::ofRef(jvmArraysCopyOf(ca[0].p(), ca[1].i())), true;
    if (mn == "sort") {
      if (md.size() >= 3 && md[1] == '[') {
        char et = md[2];
        if (et == 'I')
          if (pRaw.size() == 3)
            jvmArraysSortRangeI(ca[0].p(), ca[1].i(), ca[2].i());
          else
            jvmArraysSortI(ca[0].p());
        else if (et == 'J')
          jvmArraysSortL(ca[0].p());
        else if (et == 'D')
          jvmArraysSortD(ca[0].p());
        else if (et == 'F')
          jvmArraysSortF(ca[0].p());
        else if (et == 'C')
          jvmArraysSortC(ca[0].p());
        else if (et == 'B')
          jvmArraysSortB(ca[0].p());
        else if (et == 'S')
          jvmArraysSortS(ca[0].p());
        return true;
      }
    }
    if (mn == "equals")
      return out = JVal::ofInt(jvmArraysEquals(ca[0].p(), ca[1].p())), true;
    if (mn == "toString")
      return out = JVal::ofRef(jvmArraysToString(ca[0].p())), true;
  } else if (cn == "java/util/ArrayList" || cn == "java/util/List") {
    if (mn == "<init>")
      return jvmAlInit(ca[0].p(), pRaw.size() == 1 && pRaw[0] == 'I' ? ca[1].i() : 0), true;
    if (mn == "add") {
      if (pRaw.size() == 2)
        return jvmAlAddAt(ca[0].p(), ca[1].i(), ca[2].p()), true;
      return out = JVal::ofInt(jvmAlAdd(ca[0].p(), ca[1].p())), true;
    }
    if (mn == "get")
      return out = JVal::ofRef(jvmAlGet(ca[0].p(), ca[1].i())), true;
    if (mn == "set")
      return out = JVal::ofRef(jvmAlSet(ca[0].p(), ca[1].i(), ca[2].p())), true;
    if (mn == "size")
      return out = JVal::ofInt(jvmAlSize(ca[0].p())), true;
    if (mn == "isEmpty")
      return out = JVal::ofInt(jvmAlIsEmpty(ca[0].p())), true;
    if (mn == "clear")
      return jvmAlClear(ca[0].p()), true;
    if (mn == "remove") {
      if (pRaw[0] == 'I')
        return out = JVal::ofRef(jvmAlRemoveAt(ca[0].p(), ca[1].i())), true;
      return out = JVal::ofInt(jvmAlRemoveObj(ca[0].p(), ca[1].p())), true;
    }
    if (mn == "contains")
      return out = JVal::ofInt(jvmAlContains(ca[0].p(), ca[1].p())), true;
    if (mn == "indexOf")
      return out = JVal::ofInt(jvmAlIndexOf(ca[0].p(), ca[1].p())), true;
    if (mn == "toArray")
      return out = JVal::ofRef(pRaw.empty() ? jvmAlToArray(ca[0].p()) : jvmAlToArrayT(ca[0].p(), ca[1].p())), true;
    if (mn == "iterator")
      return out = JVal::ofRef(jvmAlIterator(ca[0].p())), true;
  } else if (cn == "java/util/ArrayList$Itr" || cn == "java/util/Iterator") {
    if (mn == "hasNext")
      return out = JVal::ofInt(jvmItrHasNext(ca[0].p())), true;
    if (mn == "next")
      return out = JVal::ofRef(jvmItrNext(ca[0].p())), true;
  } else if (cn == "java/util/HashMap" || cn == "java/util/Map") {
    if (mn == "<init>")
      return jvmHmInit(ca[0].p(), pRaw.size() == 1 && pRaw[0] == 'I' ? ca[1].i() : 0), true;
    if (mn == "put")
      return out = JVal::ofRef(jvmHmPut(ca[0].p(), ca[1].p(), ca[2].p())), true;
    if (mn == "get")
      return out = JVal::ofRef(jvmHmGet(ca[0].p(), ca[1].p())), true;
    if (mn == "getOrDefault")
      return out = JVal::ofRef(jvmHmGetOrDefault(ca[0].p(), ca[1].p(), ca[2].p())), true;
    if (mn == "containsKey")
      return out = JVal::ofInt(jvmHmContainsKey(ca[0].p(), ca[1].p())), true;
    if (mn == "remove")
      return out = JVal::ofRef(jvmHmRemove(ca[0].p(), ca[1].p())), true;
    if (mn == "size")
      return out = JVal::ofInt(jvmHmSize(ca[0].p())), true;
    if (mn == "isEmpty")
      return out = JVal::ofInt(jvmHmIsEmpty(ca[0].p())), true;
    if (mn == "clear")
      return jvmHmClear(ca[0].p()), true;
    if (mn == "keySet")
      return out = JVal::ofRef(jvmHmKeySet(ca[0].p())), true;
    if (mn == "values")
      return out = JVal::ofRef(jvmHmValues(ca[0].p())), true;
  } else if (cn == "java/util/HashSet") {
    if (mn == "<init>")
      return jvmHsInit(ca[0].p(), pRaw.size() == 1 && pRaw[0] == 'I' ? ca[1].i() : 16), true;
    if (mn == "add")
      return out = JVal::ofInt(jvmHsAdd(ca[0].p(), ca[1].p())), true;
    if (mn == "contains")
      return out = JVal::ofInt(jvmHsContains(ca[0].p(), ca[1].p())), true;
    if (mn == "remove")
      return out = JVal::ofInt(jvmHsRemove(ca[0].p(), ca[1].p())), true;
    if (mn == "size")
      return out = JVal::ofInt(jvmHsSize(ca[0].p())), true;
    if (mn == "isEmpty")
      return out = JVal::ofInt(jvmHsIsEmpty(ca[0].p())), true;
    if (mn == "clear")
      return jvmHsClear(ca[0].p()), true;
    if (mn == "iterator")
      return out = JVal::ofRef(jvmHsIterator(ca[0].p())), true;
  } else if (cn == "java/util/Set" || cn == "java/util/Collection" || cn == "java/lang/Iterable") {
    if (mn == "add")
      return out = JVal::ofInt(jvmCollAdd(ca[0].p(), ca[1].p())), true;
    if (mn == "contains")
      return out = JVal::ofInt(jvmCollContains(ca[0].p(), ca[1].p())), true;
    if (mn == "remove")
      return out = JVal::ofInt(jvmCollRemoveObj(ca[0].p(), ca[1].p())), true;
    if (mn == "size")
      return out = JVal::ofInt(jvmCollSize(ca[0].p())), true;
    if (mn == "isEmpty")
      return out = JVal::ofInt(jvmCollIsEmpty(ca[0].p())), true;
    if (mn == "clear")
      return jvmCollClear(ca[0].p()), true;
    if (mn == "iterator")
      return out = JVal::ofRef(jvmCollIterator(ca[0].p())), true;
  } else if (cn == "java/util/Random") {
    if (mn == "<init>") {
      if (pRaw.size() == 1 && pRaw[0] == 'J')
        jvmRngSetSeed(ca[0].p(), ca[1].l());
      else
        jvmRngInitDefault(ca[0].p());
      return true;
    }
    if (mn == "setSeed")
      return jvmRngSetSeed(ca[0].p(), ca[1].l()), true;
    if (mn == "nextInt")
      return out = JVal::ofInt(pRaw.empty() ? jvmRngNextInt(ca[0].p()) : jvmRngNextIntBound(ca[0].p(), ca[1].i())), true;
    if (mn == "nextLong")
      return out = JVal::ofLong(jvmRngNextLong(ca[0].p())), true;
    if (mn == "nextDouble")
      return out = JVal::ofDouble(jvmRngNextDouble(ca[0].p())), true;
    if (mn == "nextFloat")
      return out = JVal::ofFloat(jvmRngNextFloat(ca[0].p())), true;
    if (mn == "nextBoolean")
      return out = JVal::ofInt(jvmRngNextBool(ca[0].p())), true;
  } else if (cn == "java/lang/System") {
    if (mn == "arraycopy")
      return jvmArrayCopy(ca[0].p(), ca[1].i(), ca[2].p(), ca[3].i(), ca[4].i()), true;
    if (mn == "nanoTime")
      return out = JVal::ofLong(jvmNanoTime()), true;
    if (mn == "currentTimeMillis")
      return out = JVal::ofLong(jvmCurrentTimeMillis()), true;
    if (mn == "exit")
      exit(ca[0].i());
  } else if (cn == "java/lang/Integer") {
    if (mn == "parseInt")
      return out = JVal::ofInt(jvmParseInt(ca[0].p())), true;
    if (mn == "valueOf")
      return out = JVal::ofRef(jvmBoxInt(pRaw[0] == 'I' ? ca[0].i() : jvmParseInt(ca[0].p()))), true;
    if (mn == "intValue")
      return out = JVal::ofInt(jvmUnboxInt(ca[0].p())), true;
    if (mn == "toString")
      return out = JVal::ofRef(pRaw.empty() ? jvmStrValI(jvmUnboxInt(ca[0].p())) : jvmStrValI(ca[0].i())), true;
    if (mn == "compare")
      return out = JVal::ofInt(ca[0].i() < ca[1].i() ? -1 : (ca[0].i() > ca[1].i() ? 1 : 0)), true;
  } else if (cn == "java/lang/Long") {
    if (mn == "parseLong")
      return out = JVal::ofLong(jvmParseLong(ca[0].p())), true;
    if (mn == "valueOf")
      return out = JVal::ofRef(jvmBoxLong(pRaw[0] == 'J' ? ca[0].l() : jvmParseLong(ca[0].p()))), true;
    if (mn == "longValue")
      return out = JVal::ofLong(jvmUnboxLong(ca[0].p())), true;
    if (mn == "toString")
      return out = JVal::ofRef(pRaw.empty() ? jvmStrValL(jvmUnboxLong(ca[0].p())) : jvmStrValL(ca[0].l())), true;
    if (mn == "compare")
      return out = JVal::ofInt(ca[0].l() < ca[1].l() ? -1 : (ca[0].l() > ca[1].l() ? 1 : 0)), true;
  } else if (cn == "java/lang/Double") {
    if (mn == "parseDouble")
      return out = JVal::ofDouble(jvmParseDouble(ca[0].p())), true;
    if (mn == "valueOf")
      return out = JVal::ofRef(jvmBoxDouble(pRaw[0] == 'D' ? ca[0].d() : jvmParseDouble(ca[0].p()))), true;
    if (mn == "doubleValue")
      return out = JVal::ofDouble(jvmUnboxDouble(ca[0].p())), true;
    if (mn == "toString")
      return out = JVal::ofRef(pRaw.empty() ? jvmStrValD(jvmUnboxDouble(ca[0].p())) : jvmStrValD(ca[0].d())), true;
    if (mn == "isNaN")
      return out = JVal::ofInt(std::isnan(ca[0].d()) ? 1 : 0), true;
    if (mn == "doubleToLongBits" || mn == "doubleToRawLongBits")
      return out = JVal::ofLong((int64_t)ca[0].u), true;
    if (mn == "longBitsToDouble")
      return out = JVal{ca[0].u, JT_DOUBLE}, true;
  } else if (cn == "java/lang/Float") {
    if (mn == "valueOf")
      return out = JVal::ofRef(jvmBoxFloat(ca[0].f())), true;
    if (mn == "floatValue")
      return out = JVal::ofFloat(jvmUnboxFloat(ca[0].p())), true;
  } else if (cn == "java/lang/Boolean") {
    if (mn == "valueOf")
      return out = JVal::ofRef(jvmBoxBool(ca[0].i())), true;
    if (mn == "booleanValue")
      return out = JVal::ofInt(jvmUnboxBool(ca[0].p())), true;
  } else if (cn == "java/lang/Character") {
    if (mn == "valueOf")
      return out = JVal::ofRef(jvmBoxChar(ca[0].i())), true;
    if (mn == "charValue")
      return out = JVal::ofInt(jvmUnboxChar(ca[0].p())), true;
  } else if (JClass* tc = rt.resolveClass(cn); tc && tc->isBuiltin && rt.isAssignableFrom(rt.clsThrowable, tc)) {
    if (mn == "<init>") {
      if (pRaw.size() == 1 && pRaw[0] == 'L') {
        JHeader* msg = (JHeader*)ca[1].p();
        memcpy((uint8_t*)ca[0].p() + rt.clsThrowable->fields[0].offset, &msg, sizeof(msg));
      }
      return true;
    }
    if (mn == "getMessage") {
      JHeader* msg = nullptr;
      memcpy(&msg, (uint8_t*)ca[0].p() + rt.clsThrowable->fields[0].offset, sizeof(msg));
      return out = JVal::ofRef(msg), true;
    }
    if (mn == "toString")
      return out = JVal::ofRef(jvmObjectToString(ca[0].p())), true;
  }
  (void)md;
  return false;
}

static uint16_t rdU2(const uint8_t* c, size_t p) { return (uint16_t)((c[p] << 8) | c[p + 1]); }
static int16_t rdS2(const uint8_t* c, size_t p) { return (int16_t)rdU2(c, p); }
static int32_t rdS4(const uint8_t* c, size_t p) {
  return (int32_t)(((uint32_t)c[p] << 24) | ((uint32_t)c[p + 1] << 16) | ((uint32_t)c[p + 2] << 8) | c[p + 3]);
}
static int32_t f2iJava(double v) {
  return std::isnan(v) ? 0 : v >= (double)INT32_MAX ? INT32_MAX
                         : v <= (double)INT32_MIN   ? INT32_MIN
                                                    : (int32_t)v;
}
static int64_t f2lJava(double v) {
  return std::isnan(v) ? 0 : v >= 9223372036854775808.0 ? INT64_MAX
                         : v <= -9223372036854775808.0  ? INT64_MIN
                                                        : (int64_t)v;
}

// --- JVM Bytecode Interpreter ---

static JVal interpret(JvmRuntime& rt, JClass& cls, JMethod& m, const std::vector<JVal>& args) {
  std::vector<JVal> loc(std::max<size_t>(m.maxLocals + 2, 8)), stk;
  stk.reserve(m.maxStack + 4);
  for (size_t s = 0, i = 0; i < args.size(); i++) {
    loc[s] = args[i];
    s += isCat2(args[i].ty) ? 2 : 1;
  }

  InterpFrame iframe{&loc, &stk, gInterpTop};
  gInterpTop = &iframe;
  struct PopInterp {
    ~PopInterp() { gInterpTop = gInterpTop->prev; }
  } popInterp;

  volatile size_t pc = 0;
  ExcFrame* prevExc = gExcTop;
  std::unique_ptr<ExcFrame> eframe;
  bool hasEx = !m.exHandlers.empty();
  if (hasEx) {
    eframe = std::make_unique<ExcFrame>();
    eframe->prev = prevExc;
    eframe->savedInterp = &iframe;
    gExcTop = eframe.get();
  }
  struct ExcRestore {
    ExcFrame* saved;
    ~ExcRestore() { gExcTop = saved; }
  } excRestore{prevExc};

  if (hasEx && setjmp(eframe->jb) != 0) {
    JHeader* exc = gPendingExc;
    bool caught = false;
    for (const JExceptionHandler& eh : m.exHandlers) {
      if (pc >= eh.startPc && pc < eh.endPc) {
        if (eh.catchType == 0) {
          caught = true;
          pc = eh.handlerPc;
          break;
        }
        JClass* catchCls = rt.resolveClass(cls.className(eh.catchType));
        if (catchCls && exc && rt.isAssignableFrom(catchCls, exc->cls)) {
          caught = true;
          pc = eh.handlerPc;
          break;
        }
      }
    }
    if (!caught) {
      gExcTop = prevExc;
      jvmThrowObj(exc);
    }
    gPendingExc = nullptr;
    stk.clear();
    stk.push_back(JVal::ofRef(exc));
  }

  auto push = [&](JVal v) { stk.push_back(v); };
  auto pop = [&]() {
    JVal v = stk.back();
    stk.pop_back();
    return v;
  };
  auto checkArr = [](void* p, int32_t idx) -> uint8_t* {
    if (!p)
      jvmThrowOob(0, 0, 0);
    JHeader* h = (JHeader*)p;
    if ((uint32_t)idx >= (uint32_t)h->len)
      jvmThrowOob(1, idx, h->len);
    return (uint8_t*)(h + 1);
  };
  auto loadCp = [&](uint16_t idx) {
    const CpEntry& e = cls.cp[idx];
    if (e.tag == CP_Integer)
      push(JVal::ofInt((int32_t)e.i64));
    else if (e.tag == CP_Float)
      push(JVal::ofFloat(e.f32));
    else if (e.tag == CP_Long)
      push(JVal::ofLong(e.i64));
    else if (e.tag == CP_Double)
      push(JVal::ofDouble(e.f64));
    else if (e.tag == CP_String)
      push(JVal::ofRef(jvmInternString(cls.utf8((uint16_t)e.u1))));
    else if (e.tag == CP_Class)
      push(JVal::ofRef(jvmClassObj(rt.resolveClass(cls.utf8((uint16_t)e.u1)))));
  };

  const uint8_t* code = m.code.data();
  for (size_t len = m.code.size(); pc < len;) {
    uint8_t op = code[pc];
    if (op >= 0x02 && op <= 0x0f) {
      push(op <= 0x08 ? JVal::ofInt((int32_t)op - 3) : op <= 0x0a ? JVal::ofLong(op - 9)
                                                   : op <= 0x0d   ? JVal::ofFloat((float)(op - 0x0b))
                                                                  : JVal::ofDouble((double)(op - 0x0e)));
      pc++;
    } else if (op >= 0x15 && op <= 0x19) {
      push(loc[code[pc + 1]]);
      pc += 2;
    } else if (op >= 0x1a && op <= 0x2d) {
      push(loc[(op - 0x1a) & 3]);
      pc++;
    } else if (op >= 0x36 && op <= 0x3a) {
      loc[code[pc + 1]] = pop();
      pc += 2;
    } else if (op >= 0x3b && op <= 0x4e) {
      loc[(op - 0x3b) & 3] = pop();
      pc++;
    } else if (op >= 0x2e && op <= 0x35) {
      int32_t i = pop().i();
      const ElemDesc& e = kArrElem[op - 0x2e];
      uint8_t* a = checkArr(pop().p(), i) + ((size_t)i << e.shift);
      if (e.ty == JT_INT)
        push(JVal::ofInt(e.shift == 0 ? *(int8_t*)a : e.shift == 1 ? (e.sign ? *(int16_t*)a : *(uint16_t*)a)
                                                                   : *(int32_t*)a));
      else if (e.ty == JT_FLOAT) {
        float v = 0;
        memcpy(&v, a, 4);
        push(JVal::ofFloat(v));
      } else {
        uint64_t v = 0;
        memcpy(&v, a, 8);
        push(JVal{v, e.ty});
      }
      pc++;
    } else if (op >= 0x4f && op <= 0x56) {
      JVal v = pop();
      int32_t i = pop().i();
      uint32_t sh = kArrElem[op - 0x4f].shift;
      uint8_t* dst = checkArr(pop().p(), i) + ((size_t)i << sh);
      if (sh == 0)
        *(uint8_t*)dst = (uint8_t)v.u;
      else if (sh == 1)
        *(uint16_t*)dst = (uint16_t)v.u;
      else if (sh == 2) {
        uint32_t w = (uint32_t)v.u;
        memcpy(dst, &w, 4);
      } else
        memcpy(dst, &v.u, 8);
      pc++;
    } else if (op >= 0x60 && op <= 0x73) {
      int k = (op - 0x60) >> 2, s = (op - 0x60) & 3;
      JVal b = pop(), a = pop();
      if (s == 0) {
        uint32_t ua = (uint32_t)a.i(), ub = (uint32_t)b.i();
        int32_t r = 0;
        if (k == 0)
          r = (int32_t)(ua + ub);
        else if (k == 1)
          r = (int32_t)(ua - ub);
        else if (k == 2)
          r = (int32_t)(ua * ub);
        else {
          if (!b.i())
            jvmThrowOob(2, 0, 0);
          r = (a.i() == INT32_MIN && b.i() == -1) ? (k == 3 ? INT32_MIN : 0) : (k == 3 ? a.i() / b.i() : a.i() % b.i());
        }
        push(JVal::ofInt(r));
      } else if (s == 1) {
        uint64_t ua = (uint64_t)a.l(), ub = (uint64_t)b.l();
        int64_t r = 0;
        if (k == 0)
          r = (int64_t)(ua + ub);
        else if (k == 1)
          r = (int64_t)(ua - ub);
        else if (k == 2)
          r = (int64_t)(ua * ub);
        else {
          if (!b.l())
            jvmThrowOob(2, 0, 0);
          r = (a.l() == INT64_MIN && b.l() == -1) ? (k == 3 ? INT64_MIN : 0) : (k == 3 ? a.l() / b.l() : a.l() % b.l());
        }
        push(JVal::ofLong(r));
      } else if (s == 2)
        push(JVal::ofFloat(k == 0 ? a.f() + b.f() : k == 1 ? a.f() - b.f()
                                                : k == 2   ? a.f() * b.f()
                                                : k == 3   ? a.f() / b.f()
                                                           : fmodf(a.f(), b.f())));
      else
        push(JVal::ofDouble(k == 0 ? a.d() + b.d() : k == 1 ? a.d() - b.d()
                                                 : k == 2   ? a.d() * b.d()
                                                 : k == 3   ? a.d() / b.d()
                                                            : fmod(a.d(), b.d())));
      pc++;
    } else if (op >= 0x74 && op <= 0x77) {
      JVal a = pop();
      push(op == 0x74 ? JVal::ofInt((int32_t)(0u - (uint32_t)a.i())) : op == 0x75 ? JVal::ofLong((int64_t)(0ull - (uint64_t)a.l()))
                                                                   : op == 0x76   ? JVal::ofFloat(-a.f())
                                                                                  : JVal::ofDouble(-a.d()));
      pc++;
    } else if (op >= 0x78 && op <= 0x83) {
      JVal b = pop(), a = pop();
      if (!(op & 1)) {
        int32_t x = a.i(), y = b.i();
        int32_t r = op == 0x78 ? (int32_t)((uint32_t)x << (y & 31)) : op == 0x7a ? (x >> (y & 31))
                                                                  : op == 0x7c   ? (int32_t)((uint32_t)x >> (y & 31))
                                                                  : op == 0x7e   ? (x & y)
                                                                  : op == 0x80   ? (x | y)
                                                                                 : (x ^ y);
        push(JVal::ofInt(r));
      } else {
        int64_t x = a.l(), y = op <= 0x7d ? (int64_t)b.i() : b.l();
        int64_t r = op == 0x79 ? (int64_t)((uint64_t)x << (y & 63)) : op == 0x7b ? (x >> (y & 63))
                                                                  : op == 0x7d   ? (int64_t)((uint64_t)x >> (y & 63))
                                                                  : op == 0x7f   ? (x & y)
                                                                  : op == 0x81   ? (x | y)
                                                                                 : (x ^ y);
        push(JVal::ofLong(r));
      }
      pc++;
    } else if (op >= 0x85 && op <= 0x93) {
      JVal a = pop();
      JVal r = op == 0x85 ? JVal::ofLong(a.i()) : op == 0x86 ? JVal::ofFloat((float)a.i())
                                              : op == 0x87   ? JVal::ofDouble((double)a.i())
                                              : op == 0x88   ? JVal::ofInt((int32_t)a.l())
                                              : op == 0x89   ? JVal::ofFloat((float)a.l())
                                              : op == 0x8a   ? JVal::ofDouble((double)a.l())
                                              : op == 0x8b   ? JVal::ofInt(f2iJava(a.f()))
                                              : op == 0x8c   ? JVal::ofLong(f2lJava(a.f()))
                                              : op == 0x8d   ? JVal::ofDouble((double)a.f())
                                              : op == 0x8e   ? JVal::ofInt(f2iJava(a.d()))
                                              : op == 0x8f   ? JVal::ofLong(f2lJava(a.d()))
                                              : op == 0x90   ? JVal::ofFloat((float)a.d())
                                              : op == 0x91   ? JVal::ofInt((int8_t)a.i())
                                              : op == 0x92   ? JVal::ofInt((uint16_t)a.i())
                                                             : JVal::ofInt((int16_t)a.i());
      push(r);
      pc++;
    } else if (op >= 0x94 && op <= 0x98) {
      JVal b = pop(), a = pop();
      int32_t r = op == 0x94   ? (a.l() > b.l() ? 1 : a.l() < b.l() ? -1
                                                                    : 0)
                  : op == 0x95 ? (a.f() > b.f() ? 1 : a.f() == b.f() ? 0
                                                                     : -1)
                  : op == 0x96 ? (a.f() < b.f() ? -1 : a.f() == b.f() ? 0
                                                                      : 1)
                  : op == 0x97 ? (a.d() > b.d() ? 1 : a.d() == b.d() ? 0
                                                                     : -1)
                               : (a.d() < b.d() ? -1 : a.d() == b.d() ? 0
                                                                      : 1);
      push(JVal::ofInt(r));
      pc++;
    } else if ((op >= 0x99 && op <= 0xa6) || op == 0xc6 || op == 0xc7) {
      int32_t a = 0, b = 0;
      if (op <= 0x9e)
        a = pop().i();
      else if (op <= 0xa4) {
        b = pop().i();
        a = pop().i();
      } else if (op <= 0xa6) {
        void *pb = pop().p(), *pa = pop().p();
        a = (pa != pb);
      } else
        a = (pop().p() != nullptr);
      int k = op == 0xc6 ? 0 : op == 0xc7 ? 1
                           : op <= 0x9e   ? op - 0x99
                           : op <= 0xa4   ? op - 0x9f
                                          : op - 0xa5;
      bool t = k == 0 ? a == b : k == 1 ? a != b
                             : k == 2   ? a < b
                             : k == 3   ? a >= b
                             : k == 4   ? a > b
                                        : a <= b;
      pc = t ? (size_t)((intptr_t)pc + rdS2(code, pc + 1)) : pc + 3;
    } else if (op == 0x00) {
      pc++;
    } else if (op == 0x01) {
      push(JVal::ofRef(nullptr));
      pc++;
    } else if (op == 0x10) {
      push(JVal::ofInt((int8_t)code[pc + 1]));
      pc += 2;
    } else if (op == 0x11) {
      push(JVal::ofInt(rdS2(code, pc + 1)));
      pc += 3;
    } else if (op == 0x12) {
      loadCp(code[pc + 1]);
      pc += 2;
    } else if (op == 0x13 || op == 0x14) {
      loadCp(rdU2(code, pc + 1));
      pc += 3;
    } else if (op == 0x57) {
      pop();
      pc++;
    } else if (op == 0x58) {
      if (!isCat2(pop().ty))
        pop();
      pc++;
    } else if (op == 0x59) {
      push(stk.back());
      pc++;
    } else if (op == 0x5a) {
      JVal a = pop(), b = pop();
      push(a);
      push(b);
      push(a);
      pc++;
    } else if (op == 0x5b) {
      JVal v1 = pop(), v2 = pop();
      if (isCat2(v2.ty)) {
        push(v1);
        push(v2);
        push(v1);
      } else {
        JVal v3 = pop();
        push(v1);
        push(v3);
        push(v2);
        push(v1);
      }
      pc++;
    } else if (op == 0x5c) {
      if (isCat2(stk.back().ty))
        push(stk.back());
      else {
        JVal a = stk[stk.size() - 1], b = stk[stk.size() - 2];
        push(b);
        push(a);
      }
      pc++;
    } else if (op == 0x5d) {
      JVal v1 = pop(), v2 = pop();
      if (isCat2(v1.ty)) {
        push(v1);
        push(v2);
        push(v1);
      } else {
        JVal v3 = pop();
        push(v2);
        push(v1);
        push(v3);
        push(v2);
        push(v1);
      }
      pc++;
    } else if (op == 0x5e) {
      JVal v1 = pop(), v2 = pop();
      if (isCat2(v1.ty)) {
        if (isCat2(v2.ty)) {
          push(v1);
          push(v2);
          push(v1);
        } else {
          JVal v3 = pop();
          push(v1);
          push(v3);
          push(v2);
          push(v1);
        }
      } else {
        JVal v3 = pop();
        if (isCat2(v3.ty)) {
          push(v2);
          push(v1);
          push(v3);
          push(v2);
          push(v1);
        } else {
          JVal v4 = pop();
          push(v2);
          push(v1);
          push(v4);
          push(v3);
          push(v2);
          push(v1);
        }
      }
      pc++;
    } else if (op == 0x5f) {
      std::swap(stk[stk.size() - 1], stk[stk.size() - 2]);
      pc++;
    } else if (op == 0x84) {
      loc[code[pc + 1]] = JVal::ofInt((int32_t)((uint32_t)loc[code[pc + 1]].i() + (uint32_t)(int32_t)(int8_t)code[pc + 2]));
      pc += 3;
    } else if (op == 0xc4) {
      uint8_t sub = code[pc + 1];
      uint16_t idx = rdU2(code, pc + 2);
      if (sub == 0x84) {
        int16_t d = rdS2(code, pc + 4);
        loc[idx] = JVal::ofInt((int32_t)((uint32_t)loc[idx].i() + (uint32_t)(int32_t)d));
        pc += 6;
      } else if (sub >= 0x15 && sub <= 0x19) {
        push(loc[idx]);
        pc += 4;
      } else if (sub >= 0x36 && sub <= 0x3a) {
        loc[idx] = pop();
        pc += 4;
      } else {
        fprintf(stderr, "jvm: unsupported wide sub-opcode 0x%02x\n", sub);
        exit(1);
      }
    } else if (op == 0xa7 || op == 0xc8) {
      pc = (size_t)((intptr_t)pc + (op == 0xa7 ? rdS2(code, pc + 1) : rdS4(code, pc + 1)));
    } else if (op == 0xaa || op == 0xab) {
      size_t p = (pc + 4) & ~(size_t)3;
      int32_t def = rdS4(code, p), k = pop().i(), off = def;
      if (op == 0xaa) {
        int32_t lo = rdS4(code, p + 4), hi = rdS4(code, p + 8);
        if (k >= lo && k <= hi)
          off = rdS4(code, p + 12 + (size_t)(k - lo) * 4);
      } else {
        for (int32_t i = 0, np = rdS4(code, p + 4); i < np; i++)
          if (rdS4(code, p + 8 + (size_t)i * 8) == k) {
            off = rdS4(code, p + 12 + (size_t)i * 8);
            break;
          }
      }
      pc = (size_t)((intptr_t)pc + off);
    } else if (op >= 0xac && op <= 0xb0) {
      return pop();
    } else if (op == 0xb1) {
      return {};
    } else if (op == 0xb2 || op == 0xb3) {
      std::string cn, fn, fd;
      cls.memberRef(rdU2(code, pc + 1), cn, fn, fd);
      if (op == 0xb2 && cn == "java/lang/System" && fn == "out")
        push(JVal::ofRef(gSystemOut));
      else if (op == 0xb2 && cn == "java/lang/System" && fn == "err")
        push(JVal::ofRef(gSystemErr));
      else {
        JClass* tc = rt.resolveClass(cn);
        JClass* owner = nullptr;
        JField* jf = rt.findField(tc, fn, &owner);
        if (!owner || !jf) {
          fprintf(stderr, "jvm: unresolved static field %s.%s\n", cn.c_str(), fn.c_str());
          exit(1);
        }
        jvmEnsureClinit(rt, owner);
        if (op == 0xb2)
          push(JVal{owner->statics[jf->offset], jf->ty});
        else
          owner->statics[jf->offset] = pop().u;
      }
      pc += 3;
    } else if (op == 0xb4 || op == 0xb5) {
      std::string cn, fn, fd;
      cls.memberRef(rdU2(code, pc + 1), cn, fn, fd);
      JClass* tc = rt.resolveClass(cn);
      JField* jf = rt.findField(tc, fn);
      if (!tc || !jf) {
        fprintf(stderr, "jvm: unresolved field %s.%s\n", cn.c_str(), fn.c_str());
        exit(1);
      }
      if (op == 0xb4) {
        uint8_t* obj = (uint8_t*)pop().p();
        if (!obj)
          jvmThrowOob(0, 0, 0);
        uint8_t* a = obj + jf->offset;
        if (jf->ty == JT_INT)
          push(JVal::ofInt(jf->size == 1 ? (jf->isSigned ? *(int8_t*)a : *(uint8_t*)a) : jf->size == 2 ? (jf->isSigned ? *(int16_t*)a : *(uint16_t*)a)
                                                                                                       : *(int32_t*)a));
        else if (jf->ty == JT_FLOAT) {
          float v = 0;
          memcpy(&v, a, 4);
          push(JVal::ofFloat(v));
        } else {
          uint64_t v = 0;
          memcpy(&v, a, 8);
          push(JVal{v, jf->ty});
        }
      } else {
        JVal val = pop();
        uint8_t* obj = (uint8_t*)pop().p();
        if (!obj)
          jvmThrowOob(0, 0, 0);
        uint8_t* dst = obj + jf->offset;
        if (jf->size == 1)
          *(uint8_t*)dst = (uint8_t)val.u;
        else if (jf->size == 2)
          *(uint16_t*)dst = (uint16_t)val.u;
        else if (jf->size == 4) {
          uint32_t w = (uint32_t)val.u;
          memcpy(dst, &w, 4);
        } else
          memcpy(dst, &val.u, 8);
      }
      pc += 3;
    } else if (op >= 0xb6 && op <= 0xb9) {
      std::string cn, mn, md;
      cls.memberRef(rdU2(code, pc + 1), cn, mn, md);
      std::vector<JType> pty;
      std::vector<char> pRaw;
      JType rty = JT_VOID;
      parseMethodDesc(md, pty, rty, &pRaw);
      if (op == 0xb8) {
        if (JClass* tc = rt.resolveClass(cn))
          jvmEnsureClinit(rt, tc);
      }
      std::vector<JVal> ca(pty.size() + (op != 0xb8 ? 1 : 0));
      for (size_t k = ca.size(); k-- > 0;)
        ca[k] = pop();
      JVal res;
      bool handled = false;
      if (op == 0xb6 || op == 0xb9) {
        if (!ca[0].p())
          jvmThrowOob(0, 0, 0);
        JHeader* rh = (JHeader*)ca[0].p();
        if (rh->kind == HK_LAMBDA) {
          JLambdaBody* lb = (JLambdaBody*)(rh + 1);
          if (lb->info && lb->info->samName == mn && lb->info->samDesc == md) {
            std::vector<JVal> samArgs(ca.begin() + 1, ca.end());
            res = invokeLambda(rt, rh, samArgs);
            handled = true;
          }
        }
        JClass* dynCls = rh->cls;
        if (!handled && dynCls && dynCls->isArray && mn == "clone") {
          res = JVal::ofRef(jvmArrayClone(rh));
          handled = true;
        }
        if (!handled && dynCls && !dynCls->isBuiltin && !dynCls->lambdaInfo) {
          if (JMethod* tm = rt.findVirtualMethod(dynCls, mn, md)) {
            res = invokeMethod(rt, *tm->owner, *tm, ca);
            handled = true;
          }
        }
        if (!handled)
          for (JClass* cur = dynCls; cur && !handled; cur = cur->superCls)
            handled = tryBuiltinCall(rt, cur->name, mn, md, ca, pRaw, res);
        if (!handled)
          handled = tryBuiltinCall(rt, cn, mn, md, ca, pRaw, res);
      } else {
        handled = tryBuiltinCall(rt, cn, mn, md, ca, pRaw, res);
        if (!handled) {
          JClass* tc = rt.resolveClass(cn);
          JMethod* tm = rt.findMethod(tc, mn, md);
          if (!tc || !tm) {
            fprintf(stderr, "jvm: unresolved %s.%s%s\n", cn.c_str(), mn.c_str(), md.c_str());
            exit(1);
          }
          res = invokeMethod(rt, *tm->owner, *tm, ca);
          handled = true;
        }
      }
      if (!handled) {
        fprintf(stderr, "jvm: unresolved %s.%s%s\n", cn.c_str(), mn.c_str(), md.c_str());
        exit(1);
      }
      if (rty != JT_VOID)
        push(res);
      pc += (op == 0xb9 ? 5 : 3);
    } else if (op == 0xba) {
      // invokedynamic (StringConcatFactory.makeConcatWithConstants / makeConcat)
      uint16_t cpIdx = rdU2(code, pc + 1);
      const CpEntry& indy = cls.cp[cpIdx];
      std::string nm, md;
      cls.nameAndType((uint16_t)indy.u2, nm, md);
      std::vector<JType> pty;
      std::vector<char> pRaw;
      JType rty = JT_VOID;
      parseMethodDesc(md, pty, rty, &pRaw);
      std::vector<JVal> ca(pty.size());
      for (size_t k = ca.size(); k-- > 0;)
        ca[k] = pop();

      if (indy.u1 >= cls.bootstrapMethods.size()) {
        fprintf(stderr, "jvm: invalid bootstrap method index\n");
        exit(1);
      }
      const BootstrapMethod& bm = cls.bootstrapMethods[indy.u1];
      std::string bCls, bNm, bDesc;
      if (bm.methodHandleIdx < cls.cp.size() && cls.cp[bm.methodHandleIdx].tag == CP_MethodHandle)
        cls.memberRef((uint16_t)cls.cp[bm.methodHandleIdx].u2, bCls, bNm, bDesc);
      if (bCls == "java/lang/invoke/StringConcatFactory") {
        void* sb = jvmSbNew();
        auto appendArg = [&](size_t ai) {
          char r = pRaw[ai];
          if (r == 'Z')
            jvmSbAppendZ(sb, ca[ai].i());
          else if (r == 'C')
            jvmSbAppendC(sb, ca[ai].i());
          else if (r == 'I' || r == 'B' || r == 'S')
            jvmSbAppendI(sb, ca[ai].i());
          else if (r == 'J')
            jvmSbAppendL(sb, ca[ai].l());
          else if (r == 'F')
            jvmSbAppendF(sb, ca[ai].f());
          else if (r == 'D')
            jvmSbAppendD(sb, ca[ai].d());
          else
            jvmSbAppendObj(sb, ca[ai].p());
        };
        if (bNm == "makeConcatWithConstants" && !bm.args.empty()) {
          uint16_t recIdx = bm.args[0];
          std::string recipe = cls.utf8((uint16_t)cls.cp[recIdx].u1);
          size_t ai = 0, ci = 1;
          for (char ch : recipe) {
            if (ch == '\x01' && ai < ca.size())
              appendArg(ai++);
            else if (ch == '\x02' && ci < bm.args.size()) {
              const CpEntry& ce = cls.cp[bm.args[ci++]];
              if (ce.tag == CP_String) {
                const std::string& cs = cls.utf8((uint16_t)ce.u1);
                jvmSbAppendBytes(sb, cs.data(), cs.size());
              } else if (ce.tag == CP_Integer)
                jvmSbAppendI(sb, (int32_t)ce.i64);
              else if (ce.tag == CP_Long)
                jvmSbAppendL(sb, ce.i64);
              else if (ce.tag == CP_Float)
                jvmSbAppendF(sb, ce.f32);
              else if (ce.tag == CP_Double)
                jvmSbAppendD(sb, ce.f64);
            } else
              jvmSbAppendBytes(sb, &ch, 1);
          }
        } else {
          for (size_t ai = 0; ai < ca.size(); ai++)
            appendArg(ai);
        }
        push(JVal::ofRef(jvmSbToString(sb)));
      } else if (bCls == "java/lang/invoke/LambdaMetafactory") {
        JLambdaInfo* linfo = rt.getOrCreateLambdaInfo(cls, cpIdx);
        if (!linfo) {
          fprintf(stderr, "jvm: invalid LambdaMetafactory site\n");
          exit(1);
        }
        std::vector<uint64_t> caps(ca.size());
        for (size_t k = 0; k < ca.size(); k++)
          caps[k] = ca[k].u;
        push(JVal::ofRef(jvmNewLambda(linfo, caps.data(), (int32_t)caps.size())));
      } else {
        fprintf(stderr, "jvm: unsupported invokedynamic bootstrap %s.%s\n", bCls.c_str(), bNm.c_str());
        exit(1);
      }
      pc += 5;
    } else if (op == 0xbb) {
      std::string cn = cls.className(rdU2(code, pc + 1));
      JClass* tc = rt.resolveClass(cn);
      if (!tc) {
        fprintf(stderr, "jvm: unresolved class %s\n", cn.c_str());
        exit(1);
      }
      jvmEnsureClinit(rt, tc);
      if (tc == rt.clsStringBuilder || tc->name == "java/lang/StringBuffer")
        push(JVal::ofRef(jvmSbNew()));
      else
        push(JVal::ofRef(jvmNewObj(tc)));
      pc += 3;
    } else if (op == 0xbc) {
      push(JVal::ofRef(jvmNewArray(code[pc + 1], pop().i())));
      pc += 2;
    } else if (op == 0xbd) {
      std::string elemName = cls.className(rdU2(code, pc + 1));
      std::string arrName = (!elemName.empty() && elemName[0] == '[') ? ("[" + elemName) : ("[L" + elemName + ";");
      JClass* ac = rt.resolveArrayClass(arrName);
      push(JVal::ofRef(jvmNewRefArray(ac, pop().i())));
      pc += 3;
    } else if (op == 0xc5) {
      std::string arrName = cls.className(rdU2(code, pc + 1));
      int32_t ndims = code[pc + 3];
      std::vector<int32_t> dims((size_t)ndims);
      for (int32_t k = ndims; k-- > 0;)
        dims[(size_t)k] = pop().i();
      JClass* ac = rt.resolveArrayClass(arrName);
      push(JVal::ofRef(jvmMultiNewArray(ac, dims.data(), ndims)));
      pc += 4;
    } else if (op == 0xbe) {
      JHeader* h = (JHeader*)pop().p();
      if (!h)
        jvmThrowOob(0, 0, 0);
      push(JVal::ofInt(h->len));
      pc++;
    } else if (op == 0xbf) {
      jvmThrowObj(pop().p());
    } else if (op == 0xc0) {
      JClass* tc = rt.resolveClass(cls.className(rdU2(code, pc + 1)));
      JVal v = pop();
      push(JVal::ofRef(jvmCheckCast(v.p(), tc)));
      pc += 3;
    } else if (op == 0xc1) {
      JClass* tc = rt.resolveClass(cls.className(rdU2(code, pc + 1)));
      push(JVal::ofInt(jvmInstanceOf(pop().p(), tc)));
      pc += 3;
    } else if (op == 0xc2 || op == 0xc3) {
      if (!pop().p())
        jvmThrowOob(0, 0, 0);
      pc++;
    } else {
      fprintf(stderr, "jvm: unsupported opcode 0x%02x at pc=%zu in %s.%s\n", op, (size_t)pc, cls.name.c_str(), m.name.c_str());
      exit(1);
    }
  }
  return {};
}

// --- RIR Method JIT Compiler (librivr.a) ---

static size_t instrLen(const uint8_t* code, size_t pc) {
  uint8_t op = code[pc];
  if (op == 0x10 || op == 0x12 || op == 0xbc || (op >= 0x15 && op <= 0x19) || (op >= 0x36 && op <= 0x3a))
    return 2;
  if (op == 0x11 || op == 0x13 || op == 0x14 || op == 0x84 || (op >= 0x99 && op <= 0xa7) ||
      (op >= 0xb2 && op <= 0xb8) || op == 0xbb || op == 0xbd || op == 0xc0 || op == 0xc1 || op == 0xc6 || op == 0xc7)
    return 3;
  if (op == 0xc5)
    return 4;
  if (op == 0xb9 || op == 0xba || op == 0xc8)
    return 5;
  if (op == 0xc4)
    return code[pc + 1] == 0x84 ? 6 : 4;
  if (op == 0xaa) {
    size_t p = (pc + 4) & ~(size_t)3;
    return (p + 12 + (size_t)(rdS4(code, p + 8) - rdS4(code, p + 4) + 1) * 4) - pc;
  }
  if (op == 0xab) {
    size_t p = (pc + 4) & ~(size_t)3;
    return (p + 8 + (size_t)rdS4(code, p + 4) * 8) - pc;
  }
  return 1;
}

struct JvmJit {
  IRModule M;
  JitImage img;
  Obj obj;
  std::unordered_map<std::string, uint32_t> hostFnIdx;
  Vec<JitSym> hostSyms;
  std::vector<std::unique_ptr<std::string>> pinnedStrings;

  const char* pinStr(const std::string& s) {
    pinnedStrings.push_back(std::make_unique<std::string>(s));
    return pinnedStrings.back()->c_str();
  }

  uint32_t regHost(const char* name, void* fn, u8 retTy, std::initializer_list<u8> params) {
    IRFunc* f = M.A.make<IRFunc>();
    f->name = strtab.intern(name);
    f->index = M.funcs.n;
    f->retTy = retTy;
    f->retVal = retTy != IT_VOID;
    f->exported = false;
    for (u8 t : params)
      f->paramTy.push(t);
    f->nparams = f->paramTy.n;
    M.funcs.push(f);
    hostFnIdx[name] = f->index;
    hostSyms.push(JitSym{name, fn});
    return f->index;
  }

  uint32_t hIdx(const char* name) const {
    auto it = hostFnIdx.find(name);
    return it != hostFnIdx.end() ? it->second : ~0u;
  }

  void registerHosts() {
    regHost("jvm_newarray", (void*)&jvmNewArray, IT_W, {IT_W, IT_W});
    regHost("jvm_newrefarray", (void*)&jvmNewRefArray, IT_W, {IT_W, IT_W});
    regHost("jvm_multinewarray", (void*)&jvmMultiNewArray, IT_W, {IT_W, IT_W, IT_W});
    regHost("jvm_newobj", (void*)&jvmNewObj, IT_W, {IT_W});
    regHost("jvm_throw_oob", (void*)&jvmThrowOob, IT_VOID, {IT_W, IT_W, IT_W});
    regHost("jvm_throw_obj", (void*)&jvmThrowObj, IT_VOID, {IT_W});
    regHost("jvm_instanceof", (void*)&jvmInstanceOf, IT_W, {IT_W, IT_W});
    regHost("jvm_checkcast", (void*)&jvmCheckCast, IT_W, {IT_W, IT_W});
    regHost("jvm_clinit", (void*)&jvmHostClinit, IT_VOID, {IT_W});
    regHost("jvm_invoke_method", (void*)&jvmInvokeMethodRaw, IT_W, {IT_W, IT_W, IT_W, IT_W});
    regHost("jvm_invoke_virtual", (void*)&jvmInvokeVirtualRaw, IT_W, {IT_W, IT_W, IT_W, IT_W, IT_W});

    regHost("jvm_obj_equals", (void*)&jvmObjectEquals, IT_W, {IT_W, IT_W});
    regHost("jvm_obj_hashcode", (void*)&jvmObjectHashCode, IT_W, {IT_W});
    regHost("jvm_obj_tostring", (void*)&jvmObjectToString, IT_W, {IT_W});
    regHost("jvm_obj_getclass", (void*)&jvmObjectGetClass, IT_W, {IT_W});
    regHost("jvm_str_valchars", (void*)&jvmStrValChars, IT_W, {IT_W});
    regHost("jvm_arr_clone", (void*)&jvmArrayClone, IT_W, {IT_W});
    regHost("jvm_new_lambda", (void*)&jvmNewLambda, IT_W, {IT_W, IT_W, IT_W});
    regHost("jvm_cls_getname", (void*)&jvmClassGetName, IT_W, {IT_W});
    regHost("jvm_cls_getsimple", (void*)&jvmClassGetSimpleName, IT_W, {IT_W});
    regHost("jvm_enum_init", (void*)&jvmEnumInit, IT_VOID, {IT_W, IT_W, IT_W});
    regHost("jvm_enum_name", (void*)&jvmEnumName, IT_W, {IT_W});
    regHost("jvm_enum_ord", (void*)&jvmEnumOrdinal, IT_W, {IT_W});
    regHost("jvm_enum_cmp", (void*)&jvmEnumCompareTo, IT_W, {IT_W, IT_W});

    regHost("jvm_print_i", (void*)&jvmPrintI, IT_VOID, {IT_W, IT_W});
    regHost("jvm_print_l", (void*)&jvmPrintL, IT_VOID, {IT_W, IT_W});
    regHost("jvm_print_f", (void*)&jvmPrintF, IT_VOID, {IT_W, IT_F32});
    regHost("jvm_print_d", (void*)&jvmPrintD, IT_VOID, {IT_W, IT_F64});
    regHost("jvm_print_z", (void*)&jvmPrintZ, IT_VOID, {IT_W, IT_W});
    regHost("jvm_print_c", (void*)&jvmPrintC, IT_VOID, {IT_W, IT_W});
    regHost("jvm_print_obj", (void*)&jvmPrintObj, IT_VOID, {IT_W, IT_W});
    regHost("jvm_println_i", (void*)&jvmPrintlnI, IT_VOID, {IT_W, IT_W});
    regHost("jvm_println_l", (void*)&jvmPrintlnL, IT_VOID, {IT_W, IT_W});
    regHost("jvm_println_f", (void*)&jvmPrintlnF, IT_VOID, {IT_W, IT_F32});
    regHost("jvm_println_d", (void*)&jvmPrintlnD, IT_VOID, {IT_W, IT_F64});
    regHost("jvm_println_z", (void*)&jvmPrintlnZ, IT_VOID, {IT_W, IT_W});
    regHost("jvm_println_c", (void*)&jvmPrintlnC, IT_VOID, {IT_W, IT_W});
    regHost("jvm_println_obj", (void*)&jvmPrintlnObj, IT_VOID, {IT_W, IT_W});
    regHost("jvm_println_v", (void*)&jvmPrintlnV, IT_VOID, {IT_W});
    regHost("jvm_printf", (void*)&jvmPrintf, IT_W, {IT_W, IT_W, IT_W});
    regHost("jvm_str_format", (void*)&jvmStringFormat, IT_W, {IT_W, IT_W});

    regHost("jvm_str_len", (void*)&jvmStrLen, IT_W, {IT_W});
    regHost("jvm_str_charat", (void*)&jvmStrCharAt, IT_W, {IT_W, IT_W});
    regHost("jvm_str_concat", (void*)&jvmStrConcat, IT_W, {IT_W, IT_W});
    regHost("jvm_str_sub1", (void*)&jvmStrSub1, IT_W, {IT_W, IT_W});
    regHost("jvm_str_sub2", (void*)&jvmStrSub2, IT_W, {IT_W, IT_W, IT_W});
    regHost("jvm_str_vali", (void*)&jvmStrValI, IT_W, {IT_W});
    regHost("jvm_str_vall", (void*)&jvmStrValL, IT_W, {IT_W});
    regHost("jvm_str_valf", (void*)&jvmStrValF, IT_W, {IT_F32});
    regHost("jvm_str_vald", (void*)&jvmStrValD, IT_W, {IT_F64});
    regHost("jvm_str_valz", (void*)&jvmStrValZ, IT_W, {IT_W});
    regHost("jvm_str_valc", (void*)&jvmStrValC, IT_W, {IT_W});
    regHost("jvm_str_valobj", (void*)&jvmStrValObj, IT_W, {IT_W});
    regHost("jvm_str_idx_c", (void*)&jvmStrIndexOfC, IT_W, {IT_W, IT_W, IT_W});
    regHost("jvm_str_lidx_c", (void*)&jvmStrLastIndexOfC, IT_W, {IT_W, IT_W, IT_W});
    regHost("jvm_str_idx_s", (void*)&jvmStrIndexOfS, IT_W, {IT_W, IT_W, IT_W});
    regHost("jvm_str_lidx_s", (void*)&jvmStrLastIndexOfS, IT_W, {IT_W, IT_W});
    regHost("jvm_str_starts", (void*)&jvmStrStartsWith, IT_W, {IT_W, IT_W, IT_W});
    regHost("jvm_str_ends", (void*)&jvmStrEndsWith, IT_W, {IT_W, IT_W});
    regHost("jvm_str_trim", (void*)&jvmStrTrim, IT_W, {IT_W});
    regHost("jvm_str_case", (void*)&jvmStrToCase, IT_W, {IT_W, IT_W});
    regHost("jvm_str_repc", (void*)&jvmStrReplaceC, IT_W, {IT_W, IT_W, IT_W});
    regHost("jvm_str_reps", (void*)&jvmStrReplaceS, IT_W, {IT_W, IT_W, IT_W});
    regHost("jvm_str_split", (void*)&jvmStrSplit, IT_W, {IT_W, IT_W});
    regHost("jvm_str_chars", (void*)&jvmStrToCharArray, IT_W, {IT_W});
    regHost("jvm_str_cmp", (void*)&jvmStrCompareTo, IT_W, {IT_W, IT_W});

    regHost("jvm_sb_new", (void*)&jvmSbNew, IT_W, {});
    regHost("jvm_sb_initstr", (void*)&jvmSbInitStr, IT_W, {IT_W, IT_W});
    regHost("jvm_sb_appbytes", (void*)&jvmSbAppendBytes, IT_W, {IT_W, IT_W, IT_W});
    regHost("jvm_sb_appobj", (void*)&jvmSbAppendObj, IT_W, {IT_W, IT_W});
    regHost("jvm_sb_appi", (void*)&jvmSbAppendI, IT_W, {IT_W, IT_W});
    regHost("jvm_sb_appl", (void*)&jvmSbAppendL, IT_W, {IT_W, IT_W});
    regHost("jvm_sb_appf", (void*)&jvmSbAppendF, IT_W, {IT_W, IT_F32});
    regHost("jvm_sb_appd", (void*)&jvmSbAppendD, IT_W, {IT_W, IT_F64});
    regHost("jvm_sb_appz", (void*)&jvmSbAppendZ, IT_W, {IT_W, IT_W});
    regHost("jvm_sb_appc", (void*)&jvmSbAppendC, IT_W, {IT_W, IT_W});
    regHost("jvm_sb_appchars", (void*)&jvmSbAppendChars, IT_W, {IT_W, IT_W});
    regHost("jvm_sb_tostr", (void*)&jvmSbToString, IT_W, {IT_W});
    regHost("jvm_sb_len", (void*)&jvmSbLen, IT_W, {IT_W});
    regHost("jvm_sb_setlen", (void*)&jvmSbSetLen, IT_VOID, {IT_W, IT_W});
    regHost("jvm_sb_charat", (void*)&jvmSbCharAt, IT_W, {IT_W, IT_W});

    regHost("jvm_arraycopy", (void*)&jvmArrayCopy, IT_VOID, {IT_W, IT_W, IT_W, IT_W, IT_W});
    regHost("jvm_nanotime", (void*)&jvmNanoTime, IT_W, {});
    regHost("jvm_currenttimemillis", (void*)&jvmCurrentTimeMillis, IT_W, {});
    regHost("jvm_fill_b", (void*)&jvmArraysFillB, IT_VOID, {IT_W, IT_W});
    regHost("jvm_fill_s", (void*)&jvmArraysFillS, IT_VOID, {IT_W, IT_W});
    regHost("jvm_fill_i", (void*)&jvmArraysFillI, IT_VOID, {IT_W, IT_W});
    regHost("jvm_fill_l", (void*)&jvmArraysFillL, IT_VOID, {IT_W, IT_W});
    regHost("jvm_fill_f", (void*)&jvmArraysFillF, IT_VOID, {IT_W, IT_F32});
    regHost("jvm_fill_d", (void*)&jvmArraysFillD, IT_VOID, {IT_W, IT_F64});
    regHost("jvm_fill_ref", (void*)&jvmArraysFillRef, IT_VOID, {IT_W, IT_W});
    regHost("jvm_fill_ri", (void*)&jvmArraysFillRangeI, IT_VOID, {IT_W, IT_W, IT_W, IT_W});
    regHost("jvm_fill_rb", (void*)&jvmArraysFillRangeB, IT_VOID, {IT_W, IT_W, IT_W, IT_W});
    regHost("jvm_fill_rd", (void*)&jvmArraysFillRangeD, IT_VOID, {IT_W, IT_W, IT_W, IT_F64});
    regHost("jvm_arr_copyof", (void*)&jvmArraysCopyOf, IT_W, {IT_W, IT_W});
    regHost("jvm_sort_i", (void*)&jvmArraysSortI, IT_VOID, {IT_W});
    regHost("jvm_sort_ri", (void*)&jvmArraysSortRangeI, IT_VOID, {IT_W, IT_W, IT_W});
    regHost("jvm_sort_l", (void*)&jvmArraysSortL, IT_VOID, {IT_W});
    regHost("jvm_sort_d", (void*)&jvmArraysSortD, IT_VOID, {IT_W});
    regHost("jvm_sort_f", (void*)&jvmArraysSortF, IT_VOID, {IT_W});
    regHost("jvm_sort_c", (void*)&jvmArraysSortC, IT_VOID, {IT_W});
    regHost("jvm_sort_b", (void*)&jvmArraysSortB, IT_VOID, {IT_W});
    regHost("jvm_sort_s", (void*)&jvmArraysSortS, IT_VOID, {IT_W});
    regHost("jvm_arr_eq", (void*)&jvmArraysEquals, IT_W, {IT_W, IT_W});
    regHost("jvm_arr_tostr", (void*)&jvmArraysToString, IT_W, {IT_W});

    regHost("jvm_al_init", (void*)&jvmAlInit, IT_VOID, {IT_W, IT_W});
    regHost("jvm_al_add", (void*)&jvmAlAdd, IT_W, {IT_W, IT_W});
    regHost("jvm_al_addat", (void*)&jvmAlAddAt, IT_VOID, {IT_W, IT_W, IT_W});
    regHost("jvm_al_get", (void*)&jvmAlGet, IT_W, {IT_W, IT_W});
    regHost("jvm_al_set", (void*)&jvmAlSet, IT_W, {IT_W, IT_W, IT_W});
    regHost("jvm_al_size", (void*)&jvmAlSize, IT_W, {IT_W});
    regHost("jvm_al_empty", (void*)&jvmAlIsEmpty, IT_W, {IT_W});
    regHost("jvm_al_clear", (void*)&jvmAlClear, IT_VOID, {IT_W});
    regHost("jvm_al_remat", (void*)&jvmAlRemoveAt, IT_W, {IT_W, IT_W});
    regHost("jvm_al_remobj", (void*)&jvmAlRemoveObj, IT_W, {IT_W, IT_W});
    regHost("jvm_al_cont", (void*)&jvmAlContains, IT_W, {IT_W, IT_W});
    regHost("jvm_al_idxof", (void*)&jvmAlIndexOf, IT_W, {IT_W, IT_W});
    regHost("jvm_al_toarr", (void*)&jvmAlToArray, IT_W, {IT_W});
    regHost("jvm_al_toarrt", (void*)&jvmAlToArrayT, IT_W, {IT_W, IT_W});
    regHost("jvm_al_itr", (void*)&jvmAlIterator, IT_W, {IT_W});
    regHost("jvm_itr_has", (void*)&jvmItrHasNext, IT_W, {IT_W});
    regHost("jvm_itr_next", (void*)&jvmItrNext, IT_W, {IT_W});

    regHost("jvm_hm_init", (void*)&jvmHmInit, IT_VOID, {IT_W, IT_W});
    regHost("jvm_hm_put", (void*)&jvmHmPut, IT_W, {IT_W, IT_W, IT_W});
    regHost("jvm_hm_get", (void*)&jvmHmGet, IT_W, {IT_W, IT_W});
    regHost("jvm_hm_getdef", (void*)&jvmHmGetOrDefault, IT_W, {IT_W, IT_W, IT_W});
    regHost("jvm_hm_has", (void*)&jvmHmContainsKey, IT_W, {IT_W, IT_W});
    regHost("jvm_hm_rem", (void*)&jvmHmRemove, IT_W, {IT_W, IT_W});
    regHost("jvm_hm_size", (void*)&jvmHmSize, IT_W, {IT_W});
    regHost("jvm_hm_empty", (void*)&jvmHmIsEmpty, IT_W, {IT_W});
    regHost("jvm_hm_clear", (void*)&jvmHmClear, IT_VOID, {IT_W});
    regHost("jvm_hm_keys", (void*)&jvmHmKeySet, IT_W, {IT_W});
    regHost("jvm_hm_vals", (void*)&jvmHmValues, IT_W, {IT_W});

    regHost("jvm_hs_init", (void*)&jvmHsInit, IT_VOID, {IT_W, IT_W});
    regHost("jvm_hs_add", (void*)&jvmHsAdd, IT_W, {IT_W, IT_W});
    regHost("jvm_hs_cont", (void*)&jvmHsContains, IT_W, {IT_W, IT_W});
    regHost("jvm_hs_rem", (void*)&jvmHsRemove, IT_W, {IT_W, IT_W});
    regHost("jvm_hs_size", (void*)&jvmHsSize, IT_W, {IT_W});
    regHost("jvm_hs_empty", (void*)&jvmHsIsEmpty, IT_W, {IT_W});
    regHost("jvm_hs_clear", (void*)&jvmHsClear, IT_VOID, {IT_W});
    regHost("jvm_hs_itr", (void*)&jvmHsIterator, IT_W, {IT_W});

    regHost("jvm_coll_add", (void*)&jvmCollAdd, IT_W, {IT_W, IT_W});
    regHost("jvm_coll_cont", (void*)&jvmCollContains, IT_W, {IT_W, IT_W});
    regHost("jvm_coll_rem", (void*)&jvmCollRemoveObj, IT_W, {IT_W, IT_W});
    regHost("jvm_coll_size", (void*)&jvmCollSize, IT_W, {IT_W});
    regHost("jvm_coll_empty", (void*)&jvmCollIsEmpty, IT_W, {IT_W});
    regHost("jvm_coll_clear", (void*)&jvmCollClear, IT_VOID, {IT_W});
    regHost("jvm_coll_itr", (void*)&jvmCollIterator, IT_W, {IT_W});

    regHost("jvm_rng_def", (void*)&jvmRngInitDefault, IT_VOID, {IT_W});
    regHost("jvm_rng_seed", (void*)&jvmRngSetSeed, IT_VOID, {IT_W, IT_W});
    regHost("jvm_rng_int", (void*)&jvmRngNextInt, IT_W, {IT_W});
    regHost("jvm_rng_intb", (void*)&jvmRngNextIntBound, IT_W, {IT_W, IT_W});
    regHost("jvm_rng_long", (void*)&jvmRngNextLong, IT_W, {IT_W});
    regHost("jvm_rng_dbl", (void*)&jvmRngNextDouble, IT_F64, {IT_W});
    regHost("jvm_rng_flt", (void*)&jvmRngNextFloat, IT_F32, {IT_W});
    regHost("jvm_rng_bool", (void*)&jvmRngNextBool, IT_W, {IT_W});

    regHost("jvm_parse_i", (void*)&jvmParseInt, IT_W, {IT_W});
    regHost("jvm_parse_l", (void*)&jvmParseLong, IT_W, {IT_W});
    regHost("jvm_parse_d", (void*)&jvmParseDouble, IT_F64, {IT_W});
    regHost("jvm_box_i", (void*)&jvmBoxInt, IT_W, {IT_W});
    regHost("jvm_box_l", (void*)&jvmBoxLong, IT_W, {IT_W});
    regHost("jvm_box_d", (void*)&jvmBoxDouble, IT_W, {IT_F64});
    regHost("jvm_box_f", (void*)&jvmBoxFloat, IT_W, {IT_F32});
    regHost("jvm_box_z", (void*)&jvmBoxBool, IT_W, {IT_W});
    regHost("jvm_box_c", (void*)&jvmBoxChar, IT_W, {IT_W});
    regHost("jvm_unbox_i", (void*)&jvmUnboxInt, IT_W, {IT_W});
    regHost("jvm_unbox_l", (void*)&jvmUnboxLong, IT_W, {IT_W});
    regHost("jvm_unbox_d", (void*)&jvmUnboxDouble, IT_F64, {IT_W});
    regHost("jvm_unbox_f", (void*)&jvmUnboxFloat, IT_F32, {IT_W});
    regHost("jvm_unbox_z", (void*)&jvmUnboxBool, IT_W, {IT_W});
    regHost("jvm_unbox_c", (void*)&jvmUnboxChar, IT_W, {IT_W});

    regHost("jvm_frem", (void*)&jvmFrem, IT_F32, {IT_F32, IT_F32});
    regHost("jvm_drem", (void*)&jvmDrem, IT_F64, {IT_F64, IT_F64});
    regHost("jvm_sin", (void*)&jvmSin, IT_F64, {IT_F64});
    regHost("jvm_cos", (void*)&jvmCos, IT_F64, {IT_F64});
    regHost("jvm_tan", (void*)&jvmTan, IT_F64, {IT_F64});
    regHost("jvm_pow", (void*)&jvmPow, IT_F64, {IT_F64, IT_F64});
    regHost("jvm_log", (void*)&jvmLog, IT_F64, {IT_F64});
    regHost("jvm_exp", (void*)&jvmExp, IT_F64, {IT_F64});
    regHost("jvm_atan2", (void*)&jvmAtan2, IT_F64, {IT_F64, IT_F64});
    regHost("jvm_round_d", (void*)&jvmMathRoundD, IT_W, {IT_F64});
    regHost("jvm_round_f", (void*)&jvmMathRoundF, IT_W, {IT_F32});
  }

  bool lowerMethod(JvmRuntime& rt, JClass& cls, JMethod& m, IRFunc* f) {
    const uint8_t* code = m.code.data();
    size_t len = m.code.size();
    if (!len || !m.exHandlers.empty())
      return false;

    // 1. Discover basic block leaders.
    std::vector<uint8_t> isLeader(len, 0);
    isLeader[0] = 1;
    auto mark = [&](size_t t) {
      if (t < len)
        isLeader[t] = 1;
    };
    for (size_t pc = 0; pc < len;) {
      uint8_t op = code[pc];
      size_t nxt = pc + instrLen(code, pc);
      if ((op >= 0x99 && op <= 0xa7) || op == 0xc6 || op == 0xc7 || op == 0xc8) {
        mark((size_t)((intptr_t)pc + (op == 0xc8 ? rdS4(code, pc + 1) : rdS2(code, pc + 1))));
        mark(nxt);
      } else if (op == 0xaa || op == 0xab) {
        size_t p = (pc + 4) & ~(size_t)3;
        mark((size_t)((intptr_t)pc + rdS4(code, p)));
        if (op == 0xaa)
          for (int32_t i = 0, n = rdS4(code, p + 8) - rdS4(code, p + 4); i <= n; i++)
            mark((size_t)((intptr_t)pc + rdS4(code, p + 12 + (size_t)i * 4)));
        else
          for (int32_t i = 0, np = rdS4(code, p + 4); i < np; i++)
            mark((size_t)((intptr_t)pc + rdS4(code, p + 12 + (size_t)i * 8)));
        mark(nxt);
      } else if ((op >= 0xac && op <= 0xb1) || op == 0xbf)
        mark(nxt);
      pc = nxt;
    }

    std::vector<size_t> blkPc;
    std::vector<int> pcToBlk(len, -1);
    for (size_t pc = 0; pc < len; pc++)
      if (isLeader[pc]) {
        pcToBlk[pc] = (int)blkPc.size();
        blkPc.push_back(pc);
      }
    size_t nBlk = blkPc.size();

    // 2. Fixed-point abstract interpretation for entry stack depths and types.
    std::vector<uint8_t> visited(nBlk, 0), locUsed((size_t)(m.maxLocals + 2) * 3, 0), stkUsed((size_t)(m.maxStack + 2) * 3, 0);
    std::vector<std::vector<JType>> entryStk(nBlk);
    std::vector<size_t> wl = {0};
    visited[0] = 1;
    auto useLoc = [&](size_t idx, JType t) {
      size_t k = idx * 3 + (size_t)irKind(toIRType(t));
      if (k >= locUsed.size())
        locUsed.resize(k + 3, 0);
      locUsed[k] = 1;
    };
    {
      size_t s = 0;
      if (!m.isStatic)
        useLoc(s++, JT_REF);
      for (JType t : m.params) {
        useLoc(s, t);
        s += isCat2(t) ? 2 : 1;
      }
    }
    auto prop = [&](size_t targetPc, const std::vector<JType>& stk) -> bool {
      int bi = pcToBlk[targetPc];
      if (bi < 0)
        return false;
      for (size_t s = 0; s < stk.size(); s++) {
        size_t k = s * 3 + (size_t)irKind(toIRType(stk[s]));
        if (k >= stkUsed.size())
          stkUsed.resize(k + 3, 0);
        stkUsed[k] = 1;
      }
      if (!visited[(size_t)bi]) {
        visited[(size_t)bi] = 1;
        entryStk[(size_t)bi] = stk;
        wl.push_back((size_t)bi);
      } else if (entryStk[(size_t)bi].size() != stk.size())
        return false;
      return true;
    };

    while (!wl.empty()) {
      size_t bi = wl.back();
      wl.pop_back();
      std::vector<JType> stk = entryStk[bi];
      size_t pc = blkPc[bi], endPc = bi + 1 < nBlk ? blkPc[bi + 1] : len;
      bool term = false;
      auto popT = [&]() {
        JType t = stk.back();
        stk.pop_back();
        return t;
      };
      auto cpTy = [&](uint16_t idx) -> JType {
        uint8_t tg = cls.cp[idx].tag;
        return tg == CP_Float ? JT_FLOAT : tg == CP_Long                     ? JT_LONG
                                       : tg == CP_Double                     ? JT_DOUBLE
                                       : (tg == CP_String || tg == CP_Class) ? JT_REF
                                                                             : JT_INT;
      };
      while (pc < endPc && !term) {
        uint8_t op = code[pc];
        size_t nxt = pc + instrLen(code, pc);
        if (op == 0x00 || (op >= 0x74 && op <= 0x77) || op == 0xc0) {
        } else if (op == 0x01 || op == 0xbb)
          stk.push_back(JT_REF);
        else if (op >= 0x02 && op <= 0x11)
          stk.push_back(op <= 0x08 || op >= 0x10 ? JT_INT : op <= 0x0a ? JT_LONG
                                                        : op <= 0x0d   ? JT_FLOAT
                                                                       : JT_DOUBLE);
        else if (op >= 0x12 && op <= 0x14)
          stk.push_back(cpTy(op == 0x12 ? code[pc + 1] : rdU2(code, pc + 1)));
        else if (op >= 0x15 && op <= 0x2d) {
          bool w = op <= 0x19;
          JType t = (JType)(JT_INT + (w ? op - 0x15 : (op - 0x1a) / 4));
          useLoc(w ? code[pc + 1] : (size_t)((op - 0x1a) & 3), t);
          stk.push_back(t);
        } else if (op >= 0x2e && op <= 0x35) {
          popT();
          popT();
          stk.push_back(kArrElem[op - 0x2e].ty);
        } else if (op >= 0x36 && op <= 0x4e) {
          bool w = op <= 0x3a;
          popT();
          useLoc(w ? code[pc + 1] : (size_t)((op - 0x3b) & 3), (JType)(JT_INT + (w ? op - 0x36 : (op - 0x3b) / 4)));
        } else if (op >= 0x4f && op <= 0x56) {
          popT();
          popT();
          popT();
        } else if (op == 0x57 || op == 0xc2 || op == 0xc3)
          popT();
        else if (op == 0x58) {
          if (!isCat2(popT()))
            popT();
        } else if (op == 0x59)
          stk.push_back(stk.back());
        else if (op == 0x5a) {
          JType a = popT(), b = popT();
          stk.push_back(a);
          stk.push_back(b);
          stk.push_back(a);
        } else if (op == 0x5b) {
          JType v1 = popT(), v2 = popT();
          if (isCat2(v2)) {
            stk.push_back(v1);
            stk.push_back(v2);
            stk.push_back(v1);
          } else {
            JType v3 = popT();
            stk.push_back(v1);
            stk.push_back(v3);
            stk.push_back(v2);
            stk.push_back(v1);
          }
        } else if (op == 0x5c) {
          if (isCat2(stk.back()))
            stk.push_back(stk.back());
          else {
            JType a = stk[stk.size() - 1], b = stk[stk.size() - 2];
            stk.push_back(b);
            stk.push_back(a);
          }
        } else if (op == 0x5d) {
          JType v1 = popT(), v2 = popT();
          if (isCat2(v1)) {
            stk.push_back(v1);
            stk.push_back(v2);
            stk.push_back(v1);
          } else {
            JType v3 = popT();
            stk.push_back(v2);
            stk.push_back(v1);
            stk.push_back(v3);
            stk.push_back(v2);
            stk.push_back(v1);
          }
        } else if (op == 0x5e) {
          JType v1 = popT(), v2 = popT();
          if (isCat2(v1)) {
            if (isCat2(v2)) {
              stk.push_back(v1);
              stk.push_back(v2);
              stk.push_back(v1);
            } else {
              JType v3 = popT();
              stk.push_back(v1);
              stk.push_back(v3);
              stk.push_back(v2);
              stk.push_back(v1);
            }
          } else {
            JType v3 = popT();
            if (isCat2(v3)) {
              stk.push_back(v2);
              stk.push_back(v1);
              stk.push_back(v3);
              stk.push_back(v2);
              stk.push_back(v1);
            } else {
              JType v4 = popT();
              stk.push_back(v2);
              stk.push_back(v1);
              stk.push_back(v4);
              stk.push_back(v3);
              stk.push_back(v2);
              stk.push_back(v1);
            }
          }
        } else if (op == 0x5f)
          std::swap(stk[stk.size() - 1], stk[stk.size() - 2]);
        else if (op >= 0x60 && op <= 0x73) {
          popT();
          popT();
          stk.push_back((JType)(JT_INT + ((op - 0x60) & 3)));
        } else if (op >= 0x78 && op <= 0x83) {
          popT();
          popT();
          stk.push_back((op & 1) ? JT_LONG : JT_INT);
        } else if (op == 0x84)
          useLoc(code[pc + 1], JT_INT);
        else if (op == 0xc4) {
          uint8_t sub = code[pc + 1];
          uint16_t idx = rdU2(code, pc + 2);
          if (sub == 0x84)
            useLoc(idx, JT_INT);
          else if (sub >= 0x15 && sub <= 0x19) {
            JType t = (JType)(JT_INT + (sub - 0x15));
            useLoc(idx, t);
            stk.push_back(t);
          } else if (sub >= 0x36 && sub <= 0x3a) {
            popT();
            useLoc(idx, (JType)(JT_INT + (sub - 0x36)));
          } else
            return false;
        } else if (op >= 0x85 && op <= 0x93) {
          popT();
          stk.push_back(kConvTy[op - 0x85]);
        } else if (op >= 0x94 && op <= 0x98) {
          popT();
          popT();
          stk.push_back(JT_INT);
        } else if ((op >= 0x99 && op <= 0xa6) || op == 0xc6 || op == 0xc7) {
          popT();
          if (op >= 0x9f && op <= 0xa6)
            popT();
          if (!prop((size_t)((intptr_t)pc + rdS2(code, pc + 1)), stk) || !prop(nxt, stk))
            return false;
          term = true;
        } else if (op == 0xa7 || op == 0xc8) {
          if (!prop((size_t)((intptr_t)pc + (op == 0xa7 ? rdS2(code, pc + 1) : rdS4(code, pc + 1))), stk))
            return false;
          term = true;
        } else if (op == 0xaa || op == 0xab) {
          popT();
          size_t p = (pc + 4) & ~(size_t)3;
          if (!prop((size_t)((intptr_t)pc + rdS4(code, p)), stk))
            return false;
          if (op == 0xaa) {
            for (int32_t i = 0, n = rdS4(code, p + 8) - rdS4(code, p + 4); i <= n; i++)
              if (!prop((size_t)((intptr_t)pc + rdS4(code, p + 12 + (size_t)i * 4)), stk))
                return false;
          } else {
            for (int32_t i = 0, np = rdS4(code, p + 4); i < np; i++)
              if (!prop((size_t)((intptr_t)pc + rdS4(code, p + 12 + (size_t)i * 8)), stk))
                return false;
          }
          term = true;
        } else if ((op >= 0xac && op <= 0xb1) || op == 0xbf) {
          if (op != 0xb1)
            popT();
          term = true;
        } else if (op == 0xb2 || op == 0xb4) {
          std::string cn, fn, fd;
          cls.memberRef(rdU2(code, pc + 1), cn, fn, fd);
          if (op == 0xb4)
            popT();
          size_t p = 0;
          stk.push_back(parseFieldType(fd, p));
        } else if (op == 0xb3 || op == 0xb5) {
          popT();
          if (op == 0xb5)
            popT();
        } else if (op >= 0xb6 && op <= 0xb9) {
          std::string cn, mn, md;
          cls.memberRef(rdU2(code, pc + 1), cn, mn, md);
          std::vector<JType> pty;
          JType rty = JT_VOID;
          parseMethodDesc(md, pty, rty);
          for (size_t k = pty.size() + (op != 0xb8 ? 1 : 0); k--;)
            popT();
          if (rty != JT_VOID)
            stk.push_back(rty);
        } else if (op == 0xba) {
          uint16_t cpIdx = rdU2(code, pc + 1);
          std::string nm, md;
          cls.nameAndType((uint16_t)cls.cp[cpIdx].u2, nm, md);
          std::vector<JType> pty;
          JType rty = JT_VOID;
          parseMethodDesc(md, pty, rty);
          for (size_t k = pty.size(); k--;)
            popT();
          if (rty != JT_VOID)
            stk.push_back(rty);
        } else if (op == 0xbc || op == 0xbd || op == 0xbe || op == 0xc1) {
          popT();
          stk.push_back((op == 0xbc || op == 0xbd) ? JT_REF : JT_INT);
        } else if (op == 0xc5) {
          for (uint8_t k = code[pc + 3]; k--;)
            popT();
          stk.push_back(JT_REF);
        } else
          return false;
        pc = nxt;
      }
      if (!term && endPc < len && !prop(endPc, stk))
        return false;
    }

    // 3. Allocate RIR blocks and typed Op::Slots (SROA promotes all to SSA).
    Block* entry = f->newBlock(nullptr);
    std::vector<Block*> rirBlk(nBlk, nullptr);
    for (size_t i = 0; i < nBlk; i++)
      if (visited[i])
        rirBlk[i] = f->newBlock(nullptr);

    auto mkSlot = [&](u32 sz, u32 al) -> Inst* {
      u32 idx = f->slots.n;
      f->slots.push(Slot{sz, al});
      Inst* s = f->emitAt(entry, 0, Op::Slot, IT_W);
      s->imm = idx;
      return s;
    };
    auto mkValSlot = [&](int kind) -> Inst* {
      u32 sz = kind == 1 ? 4 : 8;
      return mkSlot(sz, sz);
    };
    std::vector<Inst*> locSlot(locUsed.size(), nullptr), stkSlot(stkUsed.size(), nullptr);
    for (size_t k = 0; k < locUsed.size(); k++)
      if (locUsed[k])
        locSlot[k] = mkValSlot((int)(k % 3));
    for (size_t k = 0; k < stkUsed.size(); k++)
      if (stkUsed[k])
        stkSlot[k] = mkValSlot((int)(k % 3));

    auto storeTo = [&](Block* b, Inst* slot, Inst* v) {
      f->emitEnd(b, Op::Store, IT_VOID, IRFunc::zeroLoc, slot, v)->size = v->ty == IT_F32 ? 4 : 8;
    };
    auto loadFrom = [&](Block* b, Inst* slot, u8 ty) -> Inst* {
      Inst* ld = f->emitEnd(b, Op::Load, ty, IRFunc::zeroLoc, slot);
      ld->size = ty == IT_F32 ? 4 : 8;
      return ld;
    };
    auto ext = [&](Block* b, Op op, Inst* v, i64 bits) -> Inst* {
      Inst* e = f->emitEnd(b, op, IT_W, IRFunc::zeroLoc, v);
      e->imm = bits;
      return e;
    };
    auto emitHostCall = [&](Block* b, const char* nm, u8 rty, std::initializer_list<Inst*> args) -> Inst* {
      Inst* c = f->emitEnd(b, Op::Call, rty);
      c->imm = hIdx(nm);
      for (Inst* a : args)
        addArg(c, a);
      return c;
    };

    {
      u32 ai = 0;
      size_t sl = 0;
      if (!m.isStatic) {
        Inst* a = f->emitEnd(entry, Op::Arg, IT_W);
        a->imm = ai++;
        storeTo(entry, locSlot[sl++ * 3], a);
      }
      for (JType t : m.params) {
        u8 ty = toIRType(t);
        Inst* a = f->emitEnd(entry, Op::Arg, ty);
        a->imm = ai++;
        if (t == JT_INT)
          a = ext(entry, Op::SExt, a, 32);
        storeTo(entry, locSlot[sl * 3 + (size_t)irKind(ty)], a);
        sl += isCat2(t) ? 2 : 1;
      }
      irEmitBr(f, entry, rirBlk[0], IRFunc::zeroLoc);
    }

    // 4. Lower every reachable bytecode block to RIR.
    struct SVal {
      Inst* v;
      JType ty;
    };
    for (size_t bi = 0; bi < nBlk; bi++) {
      if (!visited[bi])
        continue;
      Block* cur = rirBlk[bi];
      std::vector<SVal> stk;
      for (size_t s = 0; s < entryStk[bi].size(); s++) {
        JType t = entryStk[bi][s];
        u8 ty = toIRType(t);
        stk.push_back({loadFrom(cur, stkSlot[s * 3 + (size_t)irKind(ty)], ty), t});
      }
      auto pop = [&]() {
        SVal v = stk.back();
        stk.pop_back();
        return v;
      };
      auto spill = [&](Block* b) {
        for (size_t s = 0; s < stk.size(); s++)
          storeTo(b, stkSlot[s * 3 + (size_t)irKind(stk[s].v->ty)], stk[s].v);
      };
      auto emitTrap = [&](int32_t kind, Inst* idx, Inst* lenV) -> Block* {
        Block* tb = f->newBlock(nullptr);
        emitHostCall(tb, "jvm_throw_oob", IT_VOID,
                     {f->emitConstEnd(tb, kind, IT_W),
                      idx ? idx : f->emitConstEnd(tb, 0, IT_W),
                      lenV ? lenV : f->emitConstEnd(tb, 0, IT_W)});
        f->emitEnd(tb, Op::Ret, IT_VOID)->imm = RET_NEVER;
        return tb;
      };
      auto emitNullCheck = [&](Inst* ref) {
        Inst* eq = f->emitEnd(cur, Op::Eq, IT_W, IRFunc::zeroLoc, ref, f->emitConstEnd(cur, 0, IT_W));
        eq->ptr = true;
        Block* ok = f->newBlock(nullptr);
        Inst* br = irEmitCondBr(f, cur, eq, emitTrap(0, nullptr, nullptr), ok, IRFunc::zeroLoc);
        br->aux = 2;  // trap rarely taken
        cur = ok;
      };
      auto emitClinitCheck = [&](JClass* tc) {
        if (!tc || tc == &cls || rt.isAssignableFrom(tc, &cls) || !rt.needsClinit(tc))
          return;
        Inst* addr = f->emitConstEnd(cur, (intptr_t)&tc->clinitDone, IT_W);
        Inst* ld = f->emitEnd(cur, Op::Load, IT_W, IRFunc::zeroLoc, addr);
        ld->size = 1;
        ld->sign = false;
        Block* doInit = f->newBlock(nullptr);
        Block* ok = f->newBlock(nullptr);
        Inst* br = irEmitCondBr(f, cur, f->emitEnd(cur, Op::Eq, IT_W, IRFunc::zeroLoc, ld, f->emitConstEnd(cur, 0, IT_W)), doInit, ok, IRFunc::zeroLoc);
        br->aux = 2;
        emitHostCall(doInit, "jvm_clinit", IT_VOID, {f->emitConstEnd(doInit, (intptr_t)tc, IT_W)});
        irEmitBr(f, doInit, ok, IRFunc::zeroLoc);
        cur = ok;
      };
      auto emitElemAddr = [&](Inst* arr, Inst* idx, uint32_t shift) -> Inst* {
        emitNullCheck(arr);
        Inst* lp = f->emitEnd(cur, Op::Add, IT_W, IRFunc::zeroLoc, arr, f->emitConstEnd(cur, (i64)offsetof(JHeader, len), IT_W));
        Inst* alen = f->emitEnd(cur, Op::Load, IT_W, IRFunc::zeroLoc, lp);
        alen->size = 4;
        alen->sign = false;
        alen->tc = TC_RO;
        Block* ok = f->newBlock(nullptr);
        Inst* br = irEmitCondBr(f, cur, f->emitEnd(cur, Op::LtU, IT_W, IRFunc::zeroLoc, idx, alen), ok, emitTrap(1, idx, alen), IRFunc::zeroLoc);
        br->aux = 999;  // in-bounds overwhelmingly likely
        cur = ok;
        Inst* base = f->emitEnd(cur, Op::Add, IT_W, IRFunc::zeroLoc, arr, f->emitConstEnd(cur, (i64)sizeof(JHeader), IT_W));
        Inst* disp = shift ? f->emitEnd(cur, Op::Shl, IT_W, IRFunc::zeroLoc, idx, f->emitConstEnd(cur, shift, IT_W)) : idx;
        return f->emitEnd(cur, Op::Add, IT_W, IRFunc::zeroLoc, base, disp);
      };
      auto emitFConst = [&](float fv) {
        uint32_t b = 0;
        memcpy(&b, &fv, 4);
        return f->emitConstEnd(cur, (i64)b, IT_F32);
      };
      auto emitDConst = [&](double dv) {
        uint64_t b = 0;
        memcpy(&b, &dv, 8);
        return f->emitConstEnd(cur, (i64)b, IT_F64);
      };
      auto emitLdc = [&](uint16_t idx) {
        const CpEntry& e = cls.cp[idx];
        if (e.tag == CP_Integer)
          stk.push_back({f->emitConstEnd(cur, (int32_t)e.i64, IT_W), JT_INT});
        else if (e.tag == CP_Float)
          stk.push_back({emitFConst(e.f32), JT_FLOAT});
        else if (e.tag == CP_Long)
          stk.push_back({f->emitConstEnd(cur, e.i64, IT_W), JT_LONG});
        else if (e.tag == CP_Double)
          stk.push_back({emitDConst(e.f64), JT_DOUBLE});
        else if (e.tag == CP_String)
          stk.push_back({f->emitConstEnd(cur, (intptr_t)jvmInternString(cls.utf8((uint16_t)e.u1)), IT_W), JT_REF});
        else if (e.tag == CP_Class)
          stk.push_back({f->emitConstEnd(cur, (intptr_t)jvmClassObj(rt.resolveClass(cls.utf8((uint16_t)e.u1))), IT_W), JT_REF});
      };
      auto packArgsToSlot = [&](Block* b, const std::vector<Inst*>& ca) -> Inst* {
        if (ca.empty())
          return f->emitConstEnd(b, 0, IT_W);
        Inst* arrSlot = mkSlot((u32)(ca.size() * 8), 8);
        for (size_t k = 0; k < ca.size(); k++) {
          Inst* p = k ? f->emitEnd(b, Op::Add, IT_W, IRFunc::zeroLoc, arrSlot, f->emitConstEnd(b, (i64)(k * 8), IT_W)) : arrSlot;
          Inst* v = ca[k];
          if (v->ty == IT_F32)
            v = f->emitEnd(b, Op::Bitcast, IT_W, IRFunc::zeroLoc, v);
          f->emitEnd(b, Op::Store, IT_VOID, IRFunc::zeroLoc, p, v)->size = 8;
        }
        return arrSlot;
      };
      auto unpackRet = [&](Block* b, Inst* rawRet, JType rty) -> Inst* {
        if (rty == JT_INT)
          return ext(b, Op::SExt, rawRet, 32);
        if (rty == JT_FLOAT)
          return f->emitEnd(b, Op::Bitcast, IT_F32, IRFunc::zeroLoc, rawRet);
        if (rty == JT_DOUBLE)
          return f->emitEnd(b, Op::Bitcast, IT_F64, IRFunc::zeroLoc, rawRet);
        return rawRet;
      };
      auto emitRawVirtualCall = [&](Block* b, const std::string& mn, const std::string& md, const std::vector<Inst*>& ca, JType rty) -> Inst* {
        Inst* buf = packArgsToSlot(b, ca);
        Inst* raw = emitHostCall(b, "jvm_invoke_virtual", IT_W,
                                 {ca[0], f->emitConstEnd(b, (intptr_t)pinStr(mn), IT_W),
                                  f->emitConstEnd(b, (intptr_t)pinStr(md), IT_W), buf, f->emitConstEnd(b, (i64)ca.size(), IT_W)});
        return rty != JT_VOID ? unpackRet(b, raw, rty) : nullptr;
      };

      size_t pc = blkPc[bi], endPc = bi + 1 < nBlk ? blkPc[bi + 1] : len;
      bool term = false;
      while (pc < endPc && !term) {
        uint8_t op = code[pc];
        size_t nxt = pc + instrLen(code, pc);
        if (op == 0x00) {
        } else if (op == 0x01) {
          stk.push_back({f->emitConstEnd(cur, 0, IT_W), JT_REF});
        } else if (op >= 0x02 && op <= 0x0f) {
          if (op <= 0x08)
            stk.push_back({f->emitConstEnd(cur, (int32_t)op - 3, IT_W), JT_INT});
          else if (op <= 0x0a)
            stk.push_back({f->emitConstEnd(cur, op - 9, IT_W), JT_LONG});
          else if (op <= 0x0d)
            stk.push_back({emitFConst((float)(op - 0x0b)), JT_FLOAT});
          else
            stk.push_back({emitDConst((double)(op - 0x0e)), JT_DOUBLE});
        } else if (op == 0x10 || op == 0x11) {
          stk.push_back({f->emitConstEnd(cur, op == 0x10 ? (int8_t)code[pc + 1] : rdS2(code, pc + 1), IT_W), JT_INT});
        } else if (op >= 0x12 && op <= 0x14) {
          emitLdc(op == 0x12 ? code[pc + 1] : rdU2(code, pc + 1));
        } else if (op >= 0x15 && op <= 0x2d) {
          bool w = op <= 0x19;
          JType t = (JType)(JT_INT + (w ? op - 0x15 : (op - 0x1a) / 4));
          size_t idx = w ? code[pc + 1] : (size_t)((op - 0x1a) & 3);
          u8 ty = toIRType(t);
          stk.push_back({loadFrom(cur, locSlot[idx * 3 + (size_t)irKind(ty)], ty), t});
        } else if (op >= 0x36 && op <= 0x4e) {
          size_t idx = op <= 0x3a ? code[pc + 1] : (size_t)((op - 0x3b) & 3);
          SVal v = pop();
          storeTo(cur, locSlot[idx * 3 + (size_t)irKind(v.v->ty)], v.v);
        } else if (op >= 0x2e && op <= 0x35) {
          const ElemDesc& e = kArrElem[op - 0x2e];
          Inst *idx = pop().v, *arr = pop().v, *addr = emitElemAddr(arr, idx, e.shift);
          u8 rty = toIRType(e.ty);
          Inst* ld = f->emitEnd(cur, Op::Load, rty, IRFunc::zeroLoc, addr);
          ld->size = (u8)(1u << e.shift);
          ld->sign = e.sign;
          ld->tc = e.shift == 0 ? (u8)TC_ANY : isFloatTy(rty) ? (u8)(TC_FLOAT + e.shift)
                                                              : (u8)(TC_INT + e.shift);
          stk.push_back({ld, e.ty});
        } else if (op >= 0x4f && op <= 0x56) {
          const ElemDesc& e = kArrElem[op - 0x4f];
          SVal val = pop();
          Inst *idx = pop().v, *arr = pop().v, *addr = emitElemAddr(arr, idx, e.shift);
          Inst* st = f->emitEnd(cur, Op::Store, IT_VOID, IRFunc::zeroLoc, addr, val.v);
          st->size = (u8)(1u << e.shift);
          st->tc = e.shift == 0 ? (u8)TC_ANY : isFloatTy(val.v->ty) ? (u8)(TC_FLOAT + e.shift)
                                                                    : (u8)(TC_INT + e.shift);
        } else if (op == 0x57) {
          pop();
        } else if (op == 0x58) {
          if (!isCat2(pop().ty))
            pop();
        } else if (op == 0x59) {
          stk.push_back(stk.back());
        } else if (op == 0x5a) {
          SVal a = pop(), b = pop();
          stk.push_back(a);
          stk.push_back(b);
          stk.push_back(a);
        } else if (op == 0x5b) {
          SVal v1 = pop(), v2 = pop();
          if (isCat2(v2.ty)) {
            stk.push_back(v1);
            stk.push_back(v2);
            stk.push_back(v1);
          } else {
            SVal v3 = pop();
            stk.push_back(v1);
            stk.push_back(v3);
            stk.push_back(v2);
            stk.push_back(v1);
          }
        } else if (op == 0x5c) {
          if (isCat2(stk.back().ty))
            stk.push_back(stk.back());
          else {
            SVal a = stk[stk.size() - 1], b = stk[stk.size() - 2];
            stk.push_back(b);
            stk.push_back(a);
          }
        } else if (op == 0x5d) {
          SVal v1 = pop(), v2 = pop();
          if (isCat2(v1.ty)) {
            stk.push_back(v1);
            stk.push_back(v2);
            stk.push_back(v1);
          } else {
            SVal v3 = pop();
            stk.push_back(v2);
            stk.push_back(v1);
            stk.push_back(v3);
            stk.push_back(v2);
            stk.push_back(v1);
          }
        } else if (op == 0x5e) {
          SVal v1 = pop(), v2 = pop();
          if (isCat2(v1.ty)) {
            if (isCat2(v2.ty)) {
              stk.push_back(v1);
              stk.push_back(v2);
              stk.push_back(v1);
            } else {
              SVal v3 = pop();
              stk.push_back(v1);
              stk.push_back(v3);
              stk.push_back(v2);
              stk.push_back(v1);
            }
          } else {
            SVal v3 = pop();
            if (isCat2(v3.ty)) {
              stk.push_back(v2);
              stk.push_back(v1);
              stk.push_back(v3);
              stk.push_back(v2);
              stk.push_back(v1);
            } else {
              SVal v4 = pop();
              stk.push_back(v2);
              stk.push_back(v1);
              stk.push_back(v4);
              stk.push_back(v3);
              stk.push_back(v2);
              stk.push_back(v1);
            }
          }
        } else if (op == 0x5f) {
          std::swap(stk[stk.size() - 1], stk[stk.size() - 2]);
        } else if (op >= 0x60 && op <= 0x73) {
          static constexpr Op kIntOps[5] = {Op::Add, Op::Sub, Op::Mul, Op::DivS, Op::RemS};
          static constexpr Op kFltOps[4] = {Op::FAdd, Op::FSub, Op::FMul, Op::FDiv};
          int k = (op - 0x60) >> 2, sub = (op - 0x60) & 3;
          Inst *b = pop().v, *a = pop().v;
          if (sub >= 2) {
            if (k == 4) {
              Inst* r = emitHostCall(cur, sub == 2 ? "jvm_frem" : "jvm_drem", sub == 2 ? IT_F32 : IT_F64, {a, b});
              stk.push_back({r, sub == 2 ? JT_FLOAT : JT_DOUBLE});
            } else
              stk.push_back({f->emitEnd(cur, kFltOps[k], sub == 2 ? IT_F32 : IT_F64, IRFunc::zeroLoc, a, b), sub == 2 ? JT_FLOAT : JT_DOUBLE});
          } else {
            if (k >= 3) {
              Block* ok = f->newBlock(nullptr);
              Inst* br = irEmitCondBr(f, cur, f->emitEnd(cur, Op::Eq, IT_W, IRFunc::zeroLoc, b, f->emitConstEnd(cur, 0, IT_W)),
                                      emitTrap(2, nullptr, nullptr), ok, IRFunc::zeroLoc);
              br->aux = 2;
              cur = ok;
              if (sub == 1) {
                // Guard INT64_MIN / -1 and INT64_MIN % -1 against hardware SIGFPE.
                Inst* isMin = f->emitEnd(cur, Op::Eq, IT_W, IRFunc::zeroLoc, a, f->emitConstEnd(cur, INT64_MIN, IT_W));
                Inst* isM1 = f->emitEnd(cur, Op::Eq, IT_W, IRFunc::zeroLoc, b, f->emitConstEnd(cur, -1, IT_W));
                Inst* ovf = f->emitEnd(cur, Op::And, IT_W, IRFunc::zeroLoc, isMin, isM1);
                Block *ovfB = f->newBlock(nullptr), *normB = f->newBlock(nullptr), *joinB = f->newBlock(nullptr);
                Inst* resSlot = mkValSlot(0);
                Inst* br2 = irEmitCondBr(f, cur, ovf, ovfB, normB, IRFunc::zeroLoc);
                br2->aux = 2;
                storeTo(ovfB, resSlot, f->emitConstEnd(ovfB, k == 3 ? INT64_MIN : 0, IT_W));
                irEmitBr(f, ovfB, joinB, IRFunc::zeroLoc);
                storeTo(normB, resSlot, f->emitEnd(normB, kIntOps[k], IT_W, IRFunc::zeroLoc, a, b));
                irEmitBr(f, normB, joinB, IRFunc::zeroLoc);
                cur = joinB;
                stk.push_back({loadFrom(cur, resSlot, IT_W), JT_LONG});
                pc = nxt;
                continue;
              }
            }
            Inst* r = f->emitEnd(cur, kIntOps[k], IT_W, IRFunc::zeroLoc, a, b);
            stk.push_back({sub == 0 ? ext(cur, Op::SExt, r, 32) : r, sub == 0 ? JT_INT : JT_LONG});
          }
        } else if (op >= 0x74 && op <= 0x77) {
          Inst* a = pop().v;
          if (op == 0x74)
            stk.push_back({ext(cur, Op::SExt, f->emitEnd(cur, Op::Neg, IT_W, IRFunc::zeroLoc, a), 32), JT_INT});
          else if (op == 0x75)
            stk.push_back({f->emitEnd(cur, Op::Neg, IT_W, IRFunc::zeroLoc, a), JT_LONG});
          else
            stk.push_back({f->emitEnd(cur, Op::FNeg, op == 0x76 ? IT_F32 : IT_F64, IRFunc::zeroLoc, a), op == 0x76 ? JT_FLOAT : JT_DOUBLE});
        } else if (op >= 0x78 && op <= 0x83) {
          Inst *b = pop().v, *a = pop().v;
          bool isL = (op & 1) != 0;
          Op iop = op <= 0x79 ? Op::Shl : op <= 0x7b ? Op::ShrA
                                      : op <= 0x7d   ? Op::ShrL
                                      : op <= 0x7f   ? Op::And
                                      : op <= 0x81   ? Op::Or
                                                     : Op::Xor;
          if (op <= 0x7d) {
            b = f->emitEnd(cur, Op::And, IT_W, IRFunc::zeroLoc, b, f->emitConstEnd(cur, isL ? 63 : 31, IT_W));
            if (op == 0x7c)
              a = ext(cur, Op::ZExt, a, 32);
          }
          Inst* r = f->emitEnd(cur, iop, IT_W, IRFunc::zeroLoc, a, b);
          stk.push_back({isL ? r : ext(cur, Op::SExt, r, 32), isL ? JT_LONG : JT_INT});
        } else if (op == 0x84) {
          size_t idx = code[pc + 1];
          Inst* v = loadFrom(cur, locSlot[idx * 3], IT_W);
          storeTo(cur, locSlot[idx * 3], ext(cur, Op::SExt, f->emitEnd(cur, Op::Add, IT_W, IRFunc::zeroLoc, v, f->emitConstEnd(cur, (int8_t)code[pc + 2], IT_W)), 32));
        } else if (op == 0xc4) {
          uint8_t sub = code[pc + 1];
          uint16_t idx = rdU2(code, pc + 2);
          if (sub == 0x84) {
            Inst* v = loadFrom(cur, locSlot[(size_t)idx * 3], IT_W);
            storeTo(cur, locSlot[(size_t)idx * 3], ext(cur, Op::SExt, f->emitEnd(cur, Op::Add, IT_W, IRFunc::zeroLoc, v, f->emitConstEnd(cur, rdS2(code, pc + 4), IT_W)), 32));
          } else if (sub >= 0x15 && sub <= 0x19) {
            JType t = (JType)(JT_INT + (sub - 0x15));
            u8 ty = toIRType(t);
            stk.push_back({loadFrom(cur, locSlot[(size_t)idx * 3 + (size_t)irKind(ty)], ty), t});
          } else if (sub >= 0x36 && sub <= 0x3a) {
            SVal v = pop();
            storeTo(cur, locSlot[(size_t)idx * 3 + (size_t)irKind(v.v->ty)], v.v);
          } else
            return false;
        } else if (op >= 0x85 && op <= 0x93) {
          Inst* a = pop().v;
          JType dt = kConvTy[op - 0x85];
          Inst* r = a;
          if (op == 0x86 || op == 0x87 || op == 0x89 || op == 0x8a) {
            r = f->emitEnd(cur, Op::IToF, toIRType(dt), IRFunc::zeroLoc, a);
            r->sign = true;
          } else if (op == 0x8b || op == 0x8c || op == 0x8e || op == 0x8f) {
            r = f->emitEnd(cur, Op::FToI, IT_W, IRFunc::zeroLoc, a);
            r->sign = true;
            r->size = dt == JT_INT ? 4 : 8;
            if (dt == JT_INT)
              r = ext(cur, Op::SExt, r, 32);
          } else if (op == 0x8d || op == 0x90)
            r = f->emitEnd(cur, Op::FConv, toIRType(dt), IRFunc::zeroLoc, a);
          else if (op == 0x88)
            r = ext(cur, Op::SExt, a, 32);
          else if (op == 0x91)
            r = ext(cur, Op::SExt, a, 8);
          else if (op == 0x92)
            r = ext(cur, Op::ZExt, a, 16);
          else if (op == 0x93)
            r = ext(cur, Op::SExt, a, 16);
          stk.push_back({r, dt});
        } else if (op >= 0x94 && op <= 0x98) {
          Inst *b = pop().v, *a = pop().v;
          // Fuse lcmp/fcmpl/fcmpg/dcmpl/dcmpg + if{eq,ne,lt,le,gt,ge} in the same basic block.
          if (nxt < endPc && code[nxt] >= 0x99 && code[nxt] <= 0x9e) {
            uint8_t brOp = code[nxt];
            int k = brOp - 0x99;  // 0:eq, 1:ne, 2:lt, 3:ge, 4:gt, 5:le
            Block* tb = rirBlk[(size_t)pcToBlk[(size_t)((intptr_t)nxt + rdS2(code, nxt + 1))]];
            Block* fb = rirBlk[(size_t)pcToBlk[nxt + 3]];
            Inst* cond = nullptr;
            bool swapTgt = false;
            if (op == 0x94) {
              cond = k == 0   ? f->emitEnd(cur, Op::Eq, IT_W, IRFunc::zeroLoc, a, b)
                     : k == 1 ? f->emitEnd(cur, Op::Ne, IT_W, IRFunc::zeroLoc, a, b)
                     : k == 2 ? f->emitEnd(cur, Op::LtS, IT_W, IRFunc::zeroLoc, a, b)
                     : k == 3 ? f->emitEnd(cur, Op::LeS, IT_W, IRFunc::zeroLoc, b, a)
                     : k == 4 ? f->emitEnd(cur, Op::LtS, IT_W, IRFunc::zeroLoc, b, a)
                              : f->emitEnd(cur, Op::LeS, IT_W, IRFunc::zeroLoc, a, b);
            } else {
              bool isG = (op == 0x96 || op == 0x98);
              if (k == 0)
                cond = f->emitEnd(cur, Op::FEq, IT_W, IRFunc::zeroLoc, a, b);
              else if (k == 1)
                cond = f->emitEnd(cur, Op::FNe, IT_W, IRFunc::zeroLoc, a, b);
              else if (!isG) {
                // cmpl (NaN -> -1)
                if (k == 4)
                  cond = f->emitEnd(cur, Op::FLt, IT_W, IRFunc::zeroLoc, b, a);
                else if (k == 3)
                  cond = f->emitEnd(cur, Op::FLe, IT_W, IRFunc::zeroLoc, b, a);
                else if (k == 2) {
                  cond = f->emitEnd(cur, Op::FLe, IT_W, IRFunc::zeroLoc, b, a);
                  swapTgt = true;
                } else {
                  cond = f->emitEnd(cur, Op::FLt, IT_W, IRFunc::zeroLoc, b, a);
                  swapTgt = true;
                }
              } else {
                // cmpg (NaN -> +1)
                if (k == 2)
                  cond = f->emitEnd(cur, Op::FLt, IT_W, IRFunc::zeroLoc, a, b);
                else if (k == 5)
                  cond = f->emitEnd(cur, Op::FLe, IT_W, IRFunc::zeroLoc, a, b);
                else if (k == 4) {
                  cond = f->emitEnd(cur, Op::FLe, IT_W, IRFunc::zeroLoc, a, b);
                  swapTgt = true;
                } else {
                  cond = f->emitEnd(cur, Op::FLt, IT_W, IRFunc::zeroLoc, a, b);
                  swapTgt = true;
                }
              }
            }
            spill(cur);
            if (tb == fb)
              irEmitBr(f, cur, tb, IRFunc::zeroLoc);
            else
              irEmitCondBr(f, cur, cond, swapTgt ? fb : tb, swapTgt ? tb : fb, IRFunc::zeroLoc);
            term = true;
            pc = nxt + 3;
            continue;
          }
          if (op == 0x94) {
            Inst* s1 = f->emitEnd(cur, Op::Select, IT_W, IRFunc::zeroLoc, f->emitEnd(cur, Op::LtS, IT_W, IRFunc::zeroLoc, b, a), f->emitConstEnd(cur, 1, IT_W), f->emitConstEnd(cur, 0, IT_W));
            stk.push_back({f->emitEnd(cur, Op::Select, IT_W, IRFunc::zeroLoc, f->emitEnd(cur, Op::LtS, IT_W, IRFunc::zeroLoc, a, b), f->emitConstEnd(cur, -1, IT_W), s1), JT_INT});
          } else {
            bool isG = (op == 0x96 || op == 0x98);
            Inst* ord = f->emitEnd(cur, Op::FLt, IT_W, IRFunc::zeroLoc, isG ? a : b, isG ? b : a);
            Inst* eq = f->emitEnd(cur, Op::FEq, IT_W, IRFunc::zeroLoc, a, b);
            Inst* s1 = f->emitEnd(cur, Op::Select, IT_W, IRFunc::zeroLoc, eq, f->emitConstEnd(cur, 0, IT_W), f->emitConstEnd(cur, isG ? 1 : -1, IT_W));
            stk.push_back({f->emitEnd(cur, Op::Select, IT_W, IRFunc::zeroLoc, ord, f->emitConstEnd(cur, isG ? -1 : 1, IT_W), s1), JT_INT});
          }
        } else if ((op >= 0x99 && op <= 0xa6) || op == 0xc6 || op == 0xc7) {
          Inst *b = (op >= 0x9f && op <= 0xa6) ? pop().v : f->emitConstEnd(cur, 0, IT_W), *a = pop().v;
          int k = op == 0xc6 ? 0 : op == 0xc7 ? 1
                               : op <= 0x9e   ? op - 0x99
                               : op <= 0xa4   ? op - 0x9f
                                              : op - 0xa5;
          Inst* cond = k == 0   ? f->emitEnd(cur, Op::Eq, IT_W, IRFunc::zeroLoc, a, b)
                       : k == 1 ? f->emitEnd(cur, Op::Ne, IT_W, IRFunc::zeroLoc, a, b)
                       : k == 2 ? f->emitEnd(cur, Op::LtS, IT_W, IRFunc::zeroLoc, a, b)
                       : k == 3 ? f->emitEnd(cur, Op::LeS, IT_W, IRFunc::zeroLoc, b, a)
                       : k == 4 ? f->emitEnd(cur, Op::LtS, IT_W, IRFunc::zeroLoc, b, a)
                                : f->emitEnd(cur, Op::LeS, IT_W, IRFunc::zeroLoc, a, b);
          if (op == 0xa5 || op == 0xa6 || op == 0xc6 || op == 0xc7)
            cond->ptr = true;
          spill(cur);
          Block *tb = rirBlk[(size_t)pcToBlk[(size_t)((intptr_t)pc + rdS2(code, pc + 1))]], *fb = rirBlk[(size_t)pcToBlk[nxt]];
          if (tb == fb)
            irEmitBr(f, cur, tb, IRFunc::zeroLoc);
          else
            irEmitCondBr(f, cur, cond, tb, fb, IRFunc::zeroLoc);
          term = true;
        } else if (op == 0xa7 || op == 0xc8) {
          spill(cur);
          irEmitBr(f, cur, rirBlk[(size_t)pcToBlk[(size_t)((intptr_t)pc + (op == 0xa7 ? rdS2(code, pc + 1) : rdS4(code, pc + 1)))]], IRFunc::zeroLoc);
          term = true;
        } else if (op == 0xaa || op == 0xab) {
          Inst* key = pop().v;
          spill(cur);
          size_t p = (pc + 4) & ~(size_t)3;
          Block* defBlk = rirBlk[(size_t)pcToBlk[(size_t)((intptr_t)pc + rdS4(code, p))]];
          std::vector<std::pair<int32_t, Block*>> cases;
          if (op == 0xaa) {
            int32_t lo = rdS4(code, p + 4), hi = rdS4(code, p + 8);
            for (int32_t i = 0; i <= hi - lo; i++)
              cases.push_back({lo + i, rirBlk[(size_t)pcToBlk[(size_t)((intptr_t)pc + rdS4(code, p + 12 + (size_t)i * 4))]]});
          } else {
            for (int32_t i = 0, np = rdS4(code, p + 4); i < np; i++)
              cases.push_back({rdS4(code, p + 8 + (size_t)i * 8), rirBlk[(size_t)pcToBlk[(size_t)((intptr_t)pc + rdS4(code, p + 12 + (size_t)i * 8))]]});
          }
          std::vector<Inst*> ks;
          for (auto& kv : cases)
            ks.push_back(f->emitConstEnd(cur, kv.first, IT_W));
          Inst* sw = f->emitEnd(cur, Op::Switch, IT_VOID, IRFunc::zeroLoc, key);
          irAddEdge(cur, defBlk);
          for (size_t i = 0; i < cases.size(); i++) {
            addArg(sw, ks[i]);
            irAddEdge(cur, cases[i].second);
          }
          term = true;
        } else if (op >= 0xac && op <= 0xb1) {
          if (op == 0xb1)
            f->emitEnd(cur, Op::Ret, IT_VOID);
          else
            f->emitEnd(cur, Op::Ret, IT_VOID, IRFunc::zeroLoc, pop().v);
          term = true;
        } else if (op == 0xbf) {
          emitHostCall(cur, "jvm_throw_obj", IT_VOID, {pop().v});
          f->emitEnd(cur, Op::Ret, IT_VOID)->imm = RET_NEVER;
          term = true;
        } else if (op == 0xb2 || op == 0xb3) {
          std::string cn, fn, fd;
          cls.memberRef(rdU2(code, pc + 1), cn, fn, fd);
          if (op == 0xb2 && cn == "java/lang/System" && fn == "out")
            stk.push_back({f->emitConstEnd(cur, (intptr_t)gSystemOut, IT_W), JT_REF});
          else if (op == 0xb2 && cn == "java/lang/System" && fn == "err")
            stk.push_back({f->emitConstEnd(cur, (intptr_t)gSystemErr, IT_W), JT_REF});
          else {
            JClass* tc = rt.resolveClass(cn);
            JClass* owner = nullptr;
            JField* jf = rt.findField(tc, fn, &owner);
            if (!owner || !jf)
              return false;
            emitClinitCheck(owner);
            Inst* addr = f->emitConstEnd(cur, (intptr_t)&owner->statics[jf->offset], IT_W);
            u8 ty = toIRType(jf->ty), sz = ty == IT_F32 ? 4 : 8;
            if (op == 0xb2) {
              Inst* ld = f->emitEnd(cur, Op::Load, ty, IRFunc::zeroLoc, addr);
              ld->size = sz;
              stk.push_back({jf->ty == JT_INT ? ext(cur, Op::SExt, ld, 32) : ld, jf->ty});
            } else
              f->emitEnd(cur, Op::Store, IT_VOID, IRFunc::zeroLoc, addr, pop().v)->size = sz;
          }
        } else if (op == 0xb4 || op == 0xb5) {
          std::string cn, fn, fd;
          cls.memberRef(rdU2(code, pc + 1), cn, fn, fd);
          JClass* tc = rt.resolveClass(cn);
          JField* jf = rt.findField(tc, fn);
          if (!tc || !jf)
            return false;
          u8 ty = toIRType(jf->ty), sh = jf->size == 1 ? 0 : jf->size == 2 ? 1
                                                         : jf->size == 4   ? 2
                                                                           : 3;
          u8 tcCls = sh == 0 ? (u8)TC_ANY : isFloatTy(ty) ? (u8)(TC_FLOAT + sh)
                                                          : (u8)(TC_INT + sh);
          Inst *val = op == 0xb5 ? pop().v : nullptr, *objPtr = pop().v;
          emitNullCheck(objPtr);
          Inst* addr = f->emitEnd(cur, Op::Add, IT_W, IRFunc::zeroLoc, objPtr, f->emitConstEnd(cur, jf->offset, IT_W));
          if (op == 0xb4) {
            Inst* ld = f->emitEnd(cur, Op::Load, ty, IRFunc::zeroLoc, addr);
            ld->size = jf->size;
            ld->sign = jf->isSigned;
            ld->tc = tcCls;
            stk.push_back({ld, jf->ty});
          } else {
            Inst* st = f->emitEnd(cur, Op::Store, IT_VOID, IRFunc::zeroLoc, addr, val);
            st->size = jf->size;
            st->tc = tcCls;
          }
        } else if (op >= 0xb6 && op <= 0xb9) {
          std::string cn, mn, md;
          cls.memberRef(rdU2(code, pc + 1), cn, mn, md);
          std::vector<JType> pty;
          std::vector<char> pRaw;
          JType rty = JT_VOID;
          parseMethodDesc(md, pty, rty, &pRaw);
          std::vector<Inst*> ca(pty.size() + (op != 0xb8 ? 1 : 0));
          for (size_t k = ca.size(); k--;)
            ca[k] = pop().v;

          auto pushRes = [&](Inst* r) {
            if (rty != JT_VOID)
              stk.push_back({rty == JT_INT ? ext(cur, Op::SExt, r, 32) : r, rty});
          };
          auto lowerBuiltin = [&]() -> bool {
            if (cn == "java/lang/Object") {
              if (mn == "<init>")
                return true;
              if (mn == "equals")
                return pushRes(emitHostCall(cur, "jvm_obj_equals", IT_W, {ca[0], ca[1]})), true;
              if (mn == "hashCode")
                return pushRes(emitHostCall(cur, "jvm_obj_hashcode", IT_W, {ca[0]})), true;
              if (mn == "toString")
                return pushRes(emitHostCall(cur, "jvm_obj_tostring", IT_W, {ca[0]})), true;
              if (mn == "getClass")
                return pushRes(emitHostCall(cur, "jvm_obj_getclass", IT_W, {ca[0]})), true;
            } else if (!cn.empty() && cn[0] == '[' && mn == "clone") {
              return pushRes(emitHostCall(cur, "jvm_arr_clone", IT_W, {ca[0]})), true;
            } else if (cn == "java/lang/Class") {
              if (mn == "getName")
                return pushRes(emitHostCall(cur, "jvm_cls_getname", IT_W, {ca[0]})), true;
              if (mn == "getSimpleName")
                return pushRes(emitHostCall(cur, "jvm_cls_getsimple", IT_W, {ca[0]})), true;
              if (mn == "toString")
                return pushRes(emitHostCall(cur, "jvm_obj_tostring", IT_W, {ca[0]})), true;
              if (mn == "getClass")
                return pushRes(emitHostCall(cur, "jvm_obj_getclass", IT_W, {ca[0]})), true;
            } else if (cn == "java/lang/Enum") {
              if (mn == "<init>")
                return emitHostCall(cur, "jvm_enum_init", IT_VOID, {ca[0], ca[1], ca[2]}), true;
              if (mn == "name" || mn == "toString")
                return pushRes(emitHostCall(cur, "jvm_enum_name", IT_W, {ca[0]})), true;
              if (mn == "ordinal")
                return pushRes(emitHostCall(cur, "jvm_enum_ord", IT_W, {ca[0]})), true;
              if (mn == "compareTo")
                return pushRes(emitHostCall(cur, "jvm_enum_cmp", IT_W, {ca[0], ca[1]})), true;
              if (mn == "equals")
                return pushRes(f->emitEnd(cur, Op::Eq, IT_W, IRFunc::zeroLoc, ca[0], ca[1])), true;
              if (mn == "hashCode")
                return pushRes(emitHostCall(cur, "jvm_obj_hashcode", IT_W, {ca[0]})), true;
            } else if (cn == "java/io/PrintStream") {
              if (mn == "println") {
                if (pRaw.empty())
                  emitHostCall(cur, "jvm_println_v", IT_VOID, {ca[0]});
                else {
                  char r = pRaw[0];
                  const char* hn = r == 'Z' ? "jvm_println_z" : r == 'C'                         ? "jvm_println_c"
                                                            : (r == 'I' || r == 'B' || r == 'S') ? "jvm_println_i"
                                                            : r == 'J'                           ? "jvm_println_l"
                                                            : r == 'F'                           ? "jvm_println_f"
                                                            : r == 'D'                           ? "jvm_println_d"
                                                                                                 : "jvm_println_obj";
                  emitHostCall(cur, hn, IT_VOID, {ca[0], ca[1]});
                }
                return true;
              }
              if (mn == "print") {
                char r = pRaw[0];
                const char* hn = r == 'Z' ? "jvm_print_z" : r == 'C'                         ? "jvm_print_c"
                                                        : (r == 'I' || r == 'B' || r == 'S') ? "jvm_print_i"
                                                        : r == 'J'                           ? "jvm_print_l"
                                                        : r == 'F'                           ? "jvm_print_f"
                                                        : r == 'D'                           ? "jvm_print_d"
                                                                                             : "jvm_print_obj";
                emitHostCall(cur, hn, IT_VOID, {ca[0], ca[1]});
                return true;
              }
              if (mn == "printf" || mn == "format")
                return pushRes(pRaw.size() == 3 ? emitHostCall(cur, "jvm_printf", IT_W, {ca[0], ca[2], ca[3]})
                                                : emitHostCall(cur, "jvm_printf", IT_W, {ca[0], ca[1], ca[2]})),
                       true;
            } else if (cn == "java/lang/Math" || cn == "java/lang/StrictMath") {
              if (mn == "sqrt")
                return stk.push_back({f->emitEnd(cur, Op::FSqrt, IT_F64, IRFunc::zeroLoc, ca[0]), JT_DOUBLE}), true;
              if (mn == "abs") {
                if (pRaw[0] == 'I')
                  return stk.push_back({ext(cur, Op::SExt, f->emitEnd(cur, Op::Abs, IT_W, IRFunc::zeroLoc, ca[0]), 32), JT_INT}), true;
                if (pRaw[0] == 'J')
                  return stk.push_back({f->emitEnd(cur, Op::Abs, IT_W, IRFunc::zeroLoc, ca[0]), JT_LONG}), true;
                return stk.push_back({f->emitEnd(cur, Op::FAbs, pRaw[0] == 'F' ? IT_F32 : IT_F64, IRFunc::zeroLoc, ca[0]), pRaw[0] == 'F' ? JT_FLOAT : JT_DOUBLE}), true;
              }
              if (mn == "min" || mn == "max") {
                bool isMin = (mn == "min");
                if (pRaw[0] == 'I')
                  return stk.push_back({f->emitEnd(cur, isMin ? Op::SMin : Op::SMax, IT_W, IRFunc::zeroLoc, ca[0], ca[1]), JT_INT}), true;
                if (pRaw[0] == 'J')
                  return stk.push_back({f->emitEnd(cur, isMin ? Op::SMin : Op::SMax, IT_W, IRFunc::zeroLoc, ca[0], ca[1]), JT_LONG}), true;
                Inst* r = f->emitEnd(cur, isMin ? Op::FMin : Op::FMax, pRaw[0] == 'F' ? IT_F32 : IT_F64, IRFunc::zeroLoc, ca[0], ca[1]);
                r->imm = FMM_IEEE;
                return stk.push_back({r, pRaw[0] == 'F' ? JT_FLOAT : JT_DOUBLE}), true;
              }
              if (mn == "floor" || mn == "ceil") {
                Inst* r = f->emitEnd(cur, Op::FRound, IT_F64, IRFunc::zeroLoc, ca[0]);
                r->imm = mn == "floor" ? FR_FLOOR : FR_CEIL;
                return stk.push_back({r, JT_DOUBLE}), true;
              }
              if (mn == "sin")
                return stk.push_back({emitHostCall(cur, "jvm_sin", IT_F64, {ca[0]}), JT_DOUBLE}), true;
              if (mn == "cos")
                return stk.push_back({emitHostCall(cur, "jvm_cos", IT_F64, {ca[0]}), JT_DOUBLE}), true;
              if (mn == "tan")
                return stk.push_back({emitHostCall(cur, "jvm_tan", IT_F64, {ca[0]}), JT_DOUBLE}), true;
              if (mn == "pow")
                return stk.push_back({emitHostCall(cur, "jvm_pow", IT_F64, {ca[0], ca[1]}), JT_DOUBLE}), true;
              if (mn == "log")
                return stk.push_back({emitHostCall(cur, "jvm_log", IT_F64, {ca[0]}), JT_DOUBLE}), true;
              if (mn == "exp")
                return stk.push_back({emitHostCall(cur, "jvm_exp", IT_F64, {ca[0]}), JT_DOUBLE}), true;
              if (mn == "atan2")
                return stk.push_back({emitHostCall(cur, "jvm_atan2", IT_F64, {ca[0], ca[1]}), JT_DOUBLE}), true;
              if (mn == "round")
                return pushRes(emitHostCall(cur, pRaw[0] == 'F' ? "jvm_round_f" : "jvm_round_d", IT_W, {ca[0]})), true;
            } else if (cn == "java/lang/String") {
              if (mn == "length")
                return pushRes(emitHostCall(cur, "jvm_str_len", IT_W, {ca[0]})), true;
              if (mn == "isEmpty")
                return pushRes(f->emitEnd(cur, Op::Eq, IT_W, IRFunc::zeroLoc, emitHostCall(cur, "jvm_str_len", IT_W, {ca[0]}), f->emitConstEnd(cur, 0, IT_W))), true;
              if (mn == "charAt")
                return pushRes(emitHostCall(cur, "jvm_str_charat", IT_W, {ca[0], ca[1]})), true;
              if (mn == "equals")
                return pushRes(emitHostCall(cur, "jvm_obj_equals", IT_W, {ca[0], ca[1]})), true;
              if (mn == "hashCode")
                return pushRes(emitHostCall(cur, "jvm_obj_hashcode", IT_W, {ca[0]})), true;
              if (mn == "toString")
                return stk.push_back({ca[0], JT_REF}), true;
              if (mn == "concat")
                return pushRes(emitHostCall(cur, "jvm_str_concat", IT_W, {ca[0], ca[1]})), true;
              if (mn == "substring")
                return pushRes(pRaw.size() == 1 ? emitHostCall(cur, "jvm_str_sub1", IT_W, {ca[0], ca[1]}) : emitHostCall(cur, "jvm_str_sub2", IT_W, {ca[0], ca[1], ca[2]})), true;
              if (mn == "indexOf") {
                Inst* from = pRaw.size() >= 2 ? ca[2] : f->emitConstEnd(cur, 0, IT_W);
                return pushRes(emitHostCall(cur, pRaw[0] == 'I' ? "jvm_str_idx_c" : "jvm_str_idx_s", IT_W, {ca[0], ca[1], from})), true;
              }
              if (mn == "lastIndexOf") {
                if (pRaw[0] == 'I')
                  return pushRes(emitHostCall(cur, "jvm_str_lidx_c", IT_W, {ca[0], ca[1], pRaw.size() >= 2 ? ca[2] : f->emitConstEnd(cur, INT32_MAX, IT_W)})), true;
                return pushRes(emitHostCall(cur, "jvm_str_lidx_s", IT_W, {ca[0], ca[1]})), true;
              }
              if (mn == "startsWith")
                return pushRes(emitHostCall(cur, "jvm_str_starts", IT_W, {ca[0], ca[1], pRaw.size() >= 2 ? ca[2] : f->emitConstEnd(cur, 0, IT_W)})), true;
              if (mn == "endsWith")
                return pushRes(emitHostCall(cur, "jvm_str_ends", IT_W, {ca[0], ca[1]})), true;
              if (mn == "trim")
                return pushRes(emitHostCall(cur, "jvm_str_trim", IT_W, {ca[0]})), true;
              if (mn == "toLowerCase")
                return pushRes(emitHostCall(cur, "jvm_str_case", IT_W, {ca[0], f->emitConstEnd(cur, 0, IT_W)})), true;
              if (mn == "toUpperCase")
                return pushRes(emitHostCall(cur, "jvm_str_case", IT_W, {ca[0], f->emitConstEnd(cur, 1, IT_W)})), true;
              if (mn == "replace")
                return pushRes(emitHostCall(cur, pRaw[0] == 'C' ? "jvm_str_repc" : "jvm_str_reps", IT_W, {ca[0], ca[1], ca[2]})), true;
              if (mn == "split")
                return pushRes(emitHostCall(cur, "jvm_str_split", IT_W, {ca[0], ca[1]})), true;
              if (mn == "toCharArray")
                return pushRes(emitHostCall(cur, "jvm_str_chars", IT_W, {ca[0]})), true;
              if (mn == "compareTo")
                return pushRes(emitHostCall(cur, "jvm_str_cmp", IT_W, {ca[0], ca[1]})), true;
              if (mn == "format")
                return pushRes(emitHostCall(cur, "jvm_str_format", IT_W, {ca[0], ca[1]})), true;
              if (mn == "valueOf" && pRaw.size() == 1) {
                char r = pRaw[0];
                const char* hn = r == 'Z' ? "jvm_str_valz" : r == 'C'                         ? "jvm_str_valc"
                                                         : (r == 'I' || r == 'B' || r == 'S') ? "jvm_str_vali"
                                                         : r == 'J'                           ? "jvm_str_vall"
                                                         : r == 'F'                           ? "jvm_str_valf"
                                                         : r == 'D'                           ? "jvm_str_vald"
                                                         : r == '['                           ? "jvm_str_valchars"
                                                                                              : "jvm_str_valobj";
                return pushRes(emitHostCall(cur, hn, IT_W, {ca[0]})), true;
              }
            } else if (cn == "java/lang/StringBuilder" || cn == "java/lang/StringBuffer") {
              if (mn == "<init>") {
                emitHostCall(cur, "jvm_sb_initstr", IT_W, {ca[0], pRaw.size() == 1 && pRaw[0] == 'L' ? ca[1] : f->emitConstEnd(cur, 0, IT_W)});
                return true;
              }
              if (mn == "append" && pRaw.size() == 1) {
                char r = pRaw[0];
                const char* hn = r == 'Z' ? "jvm_sb_appz" : r == 'C'                         ? "jvm_sb_appc"
                                                        : (r == 'I' || r == 'B' || r == 'S') ? "jvm_sb_appi"
                                                        : r == 'J'                           ? "jvm_sb_appl"
                                                        : r == 'F'                           ? "jvm_sb_appf"
                                                        : r == 'D'                           ? "jvm_sb_appd"
                                                        : r == '['                           ? "jvm_sb_appchars"
                                                                                             : "jvm_sb_appobj";
                return pushRes(emitHostCall(cur, hn, IT_W, {ca[0], ca[1]})), true;
              }
              if (mn == "toString")
                return pushRes(emitHostCall(cur, "jvm_sb_tostr", IT_W, {ca[0]})), true;
              if (mn == "length")
                return pushRes(emitHostCall(cur, "jvm_sb_len", IT_W, {ca[0]})), true;
              if (mn == "setLength")
                return emitHostCall(cur, "jvm_sb_setlen", IT_VOID, {ca[0], ca[1]}), true;
              if (mn == "charAt")
                return pushRes(emitHostCall(cur, "jvm_sb_charat", IT_W, {ca[0], ca[1]})), true;
            } else if (cn == "java/util/Arrays") {
              if (mn == "fill" && pRaw.size() == 2) {
                char r = pRaw[1];
                const char* hn = (r == 'Z' || r == 'B') ? "jvm_fill_b" : (r == 'C' || r == 'S') ? "jvm_fill_s"
                                                                     : r == 'I'                 ? "jvm_fill_i"
                                                                     : r == 'J'                 ? "jvm_fill_l"
                                                                     : r == 'F'                 ? "jvm_fill_f"
                                                                     : r == 'D'                 ? "jvm_fill_d"
                                                                                                : "jvm_fill_ref";
                emitHostCall(cur, hn, IT_VOID, {ca[0], ca[1]});
                return true;
              }
              if (mn == "fill" && pRaw.size() == 4) {
                char r = pRaw[3];
                const char* hn = (r == 'Z' || r == 'B') ? "jvm_fill_rb" : r == 'D' ? "jvm_fill_rd"
                                                                                   : "jvm_fill_ri";
                emitHostCall(cur, hn, IT_VOID, {ca[0], ca[1], ca[2], ca[3]});
                return true;
              }
              if (mn == "copyOf")
                return pushRes(emitHostCall(cur, "jvm_arr_copyof", IT_W, {ca[0], ca[1]})), true;
              if (mn == "sort" && md.size() >= 3 && md[1] == '[') {
                char et = md[2];
                if (et == 'I' && pRaw.size() == 3)
                  return emitHostCall(cur, "jvm_sort_ri", IT_VOID, {ca[0], ca[1], ca[2]}), true;
                const char* hn = et == 'I' ? "jvm_sort_i" : et == 'J' ? "jvm_sort_l"
                                                        : et == 'D'   ? "jvm_sort_d"
                                                        : et == 'F'   ? "jvm_sort_f"
                                                        : et == 'C'   ? "jvm_sort_c"
                                                        : et == 'B'   ? "jvm_sort_b"
                                                                      : "jvm_sort_s";
                return emitHostCall(cur, hn, IT_VOID, {ca[0]}), true;
              }
              if (mn == "equals")
                return pushRes(emitHostCall(cur, "jvm_arr_eq", IT_W, {ca[0], ca[1]})), true;
              if (mn == "toString")
                return pushRes(emitHostCall(cur, "jvm_arr_tostr", IT_W, {ca[0]})), true;
            } else if (cn == "java/util/ArrayList" || cn == "java/util/List") {
              if (mn == "<init>")
                return emitHostCall(cur, "jvm_al_init", IT_VOID, {ca[0], pRaw.size() == 1 && pRaw[0] == 'I' ? ca[1] : f->emitConstEnd(cur, 0, IT_W)}), true;
              if (mn == "add") {
                if (pRaw.size() == 2)
                  return emitHostCall(cur, "jvm_al_addat", IT_VOID, {ca[0], ca[1], ca[2]}), true;
                return pushRes(emitHostCall(cur, "jvm_al_add", IT_W, {ca[0], ca[1]})), true;
              }
              if (mn == "get")
                return pushRes(emitHostCall(cur, "jvm_al_get", IT_W, {ca[0], ca[1]})), true;
              if (mn == "set")
                return pushRes(emitHostCall(cur, "jvm_al_set", IT_W, {ca[0], ca[1], ca[2]})), true;
              if (mn == "size")
                return pushRes(emitHostCall(cur, "jvm_al_size", IT_W, {ca[0]})), true;
              if (mn == "isEmpty")
                return pushRes(emitHostCall(cur, "jvm_al_empty", IT_W, {ca[0]})), true;
              if (mn == "clear")
                return emitHostCall(cur, "jvm_al_clear", IT_VOID, {ca[0]}), true;
              if (mn == "remove")
                return pushRes(emitHostCall(cur, pRaw[0] == 'I' ? "jvm_al_remat" : "jvm_al_remobj", IT_W, {ca[0], ca[1]})), true;
              if (mn == "contains")
                return pushRes(emitHostCall(cur, "jvm_al_cont", IT_W, {ca[0], ca[1]})), true;
              if (mn == "indexOf")
                return pushRes(emitHostCall(cur, "jvm_al_idxof", IT_W, {ca[0], ca[1]})), true;
              if (mn == "toArray")
                return pushRes(pRaw.empty() ? emitHostCall(cur, "jvm_al_toarr", IT_W, {ca[0]}) : emitHostCall(cur, "jvm_al_toarrt", IT_W, {ca[0], ca[1]})), true;
              if (mn == "iterator")
                return pushRes(emitHostCall(cur, "jvm_al_itr", IT_W, {ca[0]})), true;
            } else if (cn == "java/util/ArrayList$Itr" || cn == "java/util/Iterator") {
              if (mn == "hasNext")
                return pushRes(emitHostCall(cur, "jvm_itr_has", IT_W, {ca[0]})), true;
              if (mn == "next")
                return pushRes(emitHostCall(cur, "jvm_itr_next", IT_W, {ca[0]})), true;
            } else if (cn == "java/util/HashMap" || cn == "java/util/Map") {
              if (mn == "<init>")
                return emitHostCall(cur, "jvm_hm_init", IT_VOID, {ca[0], pRaw.size() == 1 && pRaw[0] == 'I' ? ca[1] : f->emitConstEnd(cur, 0, IT_W)}), true;
              if (mn == "put")
                return pushRes(emitHostCall(cur, "jvm_hm_put", IT_W, {ca[0], ca[1], ca[2]})), true;
              if (mn == "get")
                return pushRes(emitHostCall(cur, "jvm_hm_get", IT_W, {ca[0], ca[1]})), true;
              if (mn == "getOrDefault")
                return pushRes(emitHostCall(cur, "jvm_hm_getdef", IT_W, {ca[0], ca[1], ca[2]})), true;
              if (mn == "containsKey")
                return pushRes(emitHostCall(cur, "jvm_hm_has", IT_W, {ca[0], ca[1]})), true;
              if (mn == "remove")
                return pushRes(emitHostCall(cur, "jvm_hm_rem", IT_W, {ca[0], ca[1]})), true;
              if (mn == "size")
                return pushRes(emitHostCall(cur, "jvm_hm_size", IT_W, {ca[0]})), true;
              if (mn == "isEmpty")
                return pushRes(emitHostCall(cur, "jvm_hm_empty", IT_W, {ca[0]})), true;
              if (mn == "clear")
                return emitHostCall(cur, "jvm_hm_clear", IT_VOID, {ca[0]}), true;
              if (mn == "keySet")
                return pushRes(emitHostCall(cur, "jvm_hm_keys", IT_W, {ca[0]})), true;
              if (mn == "values")
                return pushRes(emitHostCall(cur, "jvm_hm_vals", IT_W, {ca[0]})), true;
            } else if (cn == "java/util/HashSet") {
              if (mn == "<init>")
                return emitHostCall(cur, "jvm_hs_init", IT_VOID, {ca[0], pRaw.size() == 1 && pRaw[0] == 'I' ? ca[1] : f->emitConstEnd(cur, 16, IT_W)}), true;
              if (mn == "add")
                return pushRes(emitHostCall(cur, "jvm_hs_add", IT_W, {ca[0], ca[1]})), true;
              if (mn == "contains")
                return pushRes(emitHostCall(cur, "jvm_hs_cont", IT_W, {ca[0], ca[1]})), true;
              if (mn == "remove")
                return pushRes(emitHostCall(cur, "jvm_hs_rem", IT_W, {ca[0], ca[1]})), true;
              if (mn == "size")
                return pushRes(emitHostCall(cur, "jvm_hs_size", IT_W, {ca[0]})), true;
              if (mn == "isEmpty")
                return pushRes(emitHostCall(cur, "jvm_hs_empty", IT_W, {ca[0]})), true;
              if (mn == "clear")
                return emitHostCall(cur, "jvm_hs_clear", IT_VOID, {ca[0]}), true;
              if (mn == "iterator")
                return pushRes(emitHostCall(cur, "jvm_hs_itr", IT_W, {ca[0]})), true;
            } else if (cn == "java/util/Set" || cn == "java/util/Collection" || cn == "java/lang/Iterable") {
              if (mn == "add")
                return pushRes(emitHostCall(cur, "jvm_coll_add", IT_W, {ca[0], ca[1]})), true;
              if (mn == "contains")
                return pushRes(emitHostCall(cur, "jvm_coll_cont", IT_W, {ca[0], ca[1]})), true;
              if (mn == "remove")
                return pushRes(emitHostCall(cur, "jvm_coll_rem", IT_W, {ca[0], ca[1]})), true;
              if (mn == "size")
                return pushRes(emitHostCall(cur, "jvm_coll_size", IT_W, {ca[0]})), true;
              if (mn == "isEmpty")
                return pushRes(emitHostCall(cur, "jvm_coll_empty", IT_W, {ca[0]})), true;
              if (mn == "clear")
                return emitHostCall(cur, "jvm_coll_clear", IT_VOID, {ca[0]}), true;
              if (mn == "iterator")
                return pushRes(emitHostCall(cur, "jvm_coll_itr", IT_W, {ca[0]})), true;
            } else if (cn == "java/util/Random") {
              if (mn == "<init>")
                return (pRaw.size() == 1 && pRaw[0] == 'J' ? emitHostCall(cur, "jvm_rng_seed", IT_VOID, {ca[0], ca[1]}) : emitHostCall(cur, "jvm_rng_def", IT_VOID, {ca[0]})), true;
              if (mn == "setSeed")
                return emitHostCall(cur, "jvm_rng_seed", IT_VOID, {ca[0], ca[1]}), true;
              if (mn == "nextInt")
                return pushRes(pRaw.empty() ? emitHostCall(cur, "jvm_rng_int", IT_W, {ca[0]}) : emitHostCall(cur, "jvm_rng_intb", IT_W, {ca[0], ca[1]})), true;
              if (mn == "nextLong")
                return stk.push_back({emitHostCall(cur, "jvm_rng_long", IT_W, {ca[0]}), JT_LONG}), true;
              if (mn == "nextDouble")
                return stk.push_back({emitHostCall(cur, "jvm_rng_dbl", IT_F64, {ca[0]}), JT_DOUBLE}), true;
              if (mn == "nextFloat")
                return stk.push_back({emitHostCall(cur, "jvm_rng_flt", IT_F32, {ca[0]}), JT_FLOAT}), true;
              if (mn == "nextBoolean")
                return pushRes(emitHostCall(cur, "jvm_rng_bool", IT_W, {ca[0]})), true;
            } else if (cn == "java/lang/System") {
              if (mn == "arraycopy")
                return emitHostCall(cur, "jvm_arraycopy", IT_VOID, {ca[0], ca[1], ca[2], ca[3], ca[4]}), true;
              if (mn == "nanoTime")
                return stk.push_back({emitHostCall(cur, "jvm_nanotime", IT_W, {}), JT_LONG}), true;
              if (mn == "currentTimeMillis")
                return stk.push_back({emitHostCall(cur, "jvm_currenttimemillis", IT_W, {}), JT_LONG}), true;
            } else if (cn == "java/lang/Integer") {
              if (mn == "parseInt")
                return pushRes(emitHostCall(cur, "jvm_parse_i", IT_W, {ca[0]})), true;
              if (mn == "valueOf") {
                Inst* iv = pRaw[0] == 'I' ? ca[0] : emitHostCall(cur, "jvm_parse_i", IT_W, {ca[0]});
                return pushRes(emitHostCall(cur, "jvm_box_i", IT_W, {iv})), true;
              }
              if (mn == "intValue")
                return pushRes(emitHostCall(cur, "jvm_unbox_i", IT_W, {ca[0]})), true;
              if (mn == "toString") {
                Inst* iv = pRaw.empty() ? emitHostCall(cur, "jvm_unbox_i", IT_W, {ca[0]}) : ca[0];
                return pushRes(emitHostCall(cur, "jvm_str_vali", IT_W, {iv})), true;
              }
              if (mn == "compare") {
                Inst* s1 = f->emitEnd(cur, Op::Select, IT_W, IRFunc::zeroLoc, f->emitEnd(cur, Op::LtS, IT_W, IRFunc::zeroLoc, ca[1], ca[0]), f->emitConstEnd(cur, 1, IT_W), f->emitConstEnd(cur, 0, IT_W));
                return stk.push_back({f->emitEnd(cur, Op::Select, IT_W, IRFunc::zeroLoc, f->emitEnd(cur, Op::LtS, IT_W, IRFunc::zeroLoc, ca[0], ca[1]), f->emitConstEnd(cur, -1, IT_W), s1), JT_INT}), true;
              }
            } else if (cn == "java/lang/Long") {
              if (mn == "parseLong")
                return stk.push_back({emitHostCall(cur, "jvm_parse_l", IT_W, {ca[0]}), JT_LONG}), true;
              if (mn == "valueOf") {
                Inst* lv = pRaw[0] == 'J' ? ca[0] : emitHostCall(cur, "jvm_parse_l", IT_W, {ca[0]});
                return pushRes(emitHostCall(cur, "jvm_box_l", IT_W, {lv})), true;
              }
              if (mn == "longValue")
                return stk.push_back({emitHostCall(cur, "jvm_unbox_l", IT_W, {ca[0]}), JT_LONG}), true;
              if (mn == "toString") {
                Inst* lv = pRaw.empty() ? emitHostCall(cur, "jvm_unbox_l", IT_W, {ca[0]}) : ca[0];
                return pushRes(emitHostCall(cur, "jvm_str_vall", IT_W, {lv})), true;
              }
              if (mn == "compare") {
                Inst* s1 = f->emitEnd(cur, Op::Select, IT_W, IRFunc::zeroLoc, f->emitEnd(cur, Op::LtS, IT_W, IRFunc::zeroLoc, ca[1], ca[0]), f->emitConstEnd(cur, 1, IT_W), f->emitConstEnd(cur, 0, IT_W));
                return stk.push_back({f->emitEnd(cur, Op::Select, IT_W, IRFunc::zeroLoc, f->emitEnd(cur, Op::LtS, IT_W, IRFunc::zeroLoc, ca[0], ca[1]), f->emitConstEnd(cur, -1, IT_W), s1), JT_INT}), true;
              }
            } else if (cn == "java/lang/Double") {
              if (mn == "parseDouble")
                return stk.push_back({emitHostCall(cur, "jvm_parse_d", IT_F64, {ca[0]}), JT_DOUBLE}), true;
              if (mn == "valueOf") {
                Inst* dv = pRaw[0] == 'D' ? ca[0] : emitHostCall(cur, "jvm_parse_d", IT_F64, {ca[0]});
                return pushRes(emitHostCall(cur, "jvm_box_d", IT_W, {dv})), true;
              }
              if (mn == "doubleValue")
                return stk.push_back({emitHostCall(cur, "jvm_unbox_d", IT_F64, {ca[0]}), JT_DOUBLE}), true;
              if (mn == "toString") {
                Inst* dv = pRaw.empty() ? emitHostCall(cur, "jvm_unbox_d", IT_F64, {ca[0]}) : ca[0];
                return pushRes(emitHostCall(cur, "jvm_str_vald", IT_W, {dv})), true;
              }
              if (mn == "doubleToLongBits" || mn == "doubleToRawLongBits")
                return stk.push_back({f->emitEnd(cur, Op::Bitcast, IT_W, IRFunc::zeroLoc, ca[0]), JT_LONG}), true;
              if (mn == "longBitsToDouble")
                return stk.push_back({f->emitEnd(cur, Op::Bitcast, IT_F64, IRFunc::zeroLoc, ca[0]), JT_DOUBLE}), true;
            } else if (cn == "java/lang/Float") {
              if (mn == "valueOf")
                return pushRes(emitHostCall(cur, "jvm_box_f", IT_W, {ca[0]})), true;
              if (mn == "floatValue")
                return stk.push_back({emitHostCall(cur, "jvm_unbox_f", IT_F32, {ca[0]}), JT_FLOAT}), true;
            } else if (cn == "java/lang/Boolean") {
              if (mn == "valueOf")
                return pushRes(emitHostCall(cur, "jvm_box_z", IT_W, {ca[0]})), true;
              if (mn == "booleanValue")
                return pushRes(emitHostCall(cur, "jvm_unbox_z", IT_W, {ca[0]})), true;
            } else if (cn == "java/lang/Character") {
              if (mn == "valueOf")
                return pushRes(emitHostCall(cur, "jvm_box_c", IT_W, {ca[0]})), true;
              if (mn == "charValue")
                return pushRes(emitHostCall(cur, "jvm_unbox_c", IT_W, {ca[0]})), true;
            } else if (JClass* etc = rt.resolveClass(cn); etc && rt.isAssignableFrom(rt.clsEnum, etc) &&
                                                          (mn == "name" || mn == "ordinal" || mn == "compareTo" || (mn == "toString" && etc->isBuiltin))) {
              if (mn == "name" || mn == "toString")
                return pushRes(emitHostCall(cur, "jvm_enum_name", IT_W, {ca[0]})), true;
              if (mn == "ordinal")
                return pushRes(emitHostCall(cur, "jvm_enum_ord", IT_W, {ca[0]})), true;
              if (mn == "compareTo")
                return pushRes(emitHostCall(cur, "jvm_enum_cmp", IT_W, {ca[0], ca[1]})), true;
            } else if (JClass* tc = rt.resolveClass(cn); tc && tc->isBuiltin && rt.isAssignableFrom(rt.clsThrowable, tc)) {
              if (mn == "<init>") {
                if (pRaw.size() == 1 && pRaw[0] == 'L') {
                  Inst* addr = f->emitEnd(cur, Op::Add, IT_W, IRFunc::zeroLoc, ca[0], f->emitConstEnd(cur, rt.clsThrowable->fields[0].offset, IT_W));
                  f->emitEnd(cur, Op::Store, IT_VOID, IRFunc::zeroLoc, addr, ca[1])->size = 8;
                }
                return true;
              }
              if (mn == "getMessage") {
                Inst* addr = f->emitEnd(cur, Op::Add, IT_W, IRFunc::zeroLoc, ca[0], f->emitConstEnd(cur, rt.clsThrowable->fields[0].offset, IT_W));
                Inst* ld = f->emitEnd(cur, Op::Load, IT_W, IRFunc::zeroLoc, addr);
                ld->size = 8;
                return stk.push_back({ld, JT_REF}), true;
              }
              if (mn == "toString")
                return pushRes(emitHostCall(cur, "jvm_obj_tostring", IT_W, {ca[0]})), true;
              if (mn == "getClass")
                return pushRes(emitHostCall(cur, "jvm_obj_getclass", IT_W, {ca[0]})), true;
            }
            return false;
          };

          if (!lowerBuiltin()) {
            JClass* tc = rt.resolveClass(cn);
            if (!tc)
              return false;
            if (op == 0xb8 || op == 0xb7) {
              // invokestatic or invokespecial
              if (op == 0xb8)
                emitClinitCheck(tc);
              else
                emitNullCheck(ca[0]);
              JMethod* tm = rt.findMethod(tc, mn, md);
              if (!tm)
                return false;
              if (tm->irFuncIdx != ~0u) {
                Inst* c = f->emitEnd(cur, Op::Call, toIRType(rty));
                c->imm = tm->irFuncIdx;
                for (Inst* a : ca)
                  addArg(c, a);
                pushRes(c);
              } else {
                // Callee fell back to interpreter (e.g., has try/catch): invoke via raw bridge.
                Inst* buf = packArgsToSlot(cur, ca);
                Inst* raw = emitHostCall(cur, "jvm_invoke_method", IT_W,
                                         {f->emitConstEnd(cur, (intptr_t)tm->owner, IT_W),
                                          f->emitConstEnd(cur, (intptr_t)tm, IT_W), buf, f->emitConstEnd(cur, (i64)ca.size(), IT_W)});
                if (rty != JT_VOID)
                  stk.push_back({unpackRet(cur, raw, rty), rty});
              }
            } else {
              // invokevirtual (0xb6) or invokeinterface (0xb9): Class Hierarchy Analysis (CHA)!
              emitNullCheck(ca[0]);
              std::vector<JvmRuntime::ChaTarget> targets;
              rt.collectChaTargets(tc, mn, md, targets);

              auto emitTargetCall = [&](Block* b, const JvmRuntime::ChaTarget& t) -> Inst* {
                if (t.lambda) {
                  std::vector<Inst*> args;
                  for (size_t ci = 0; ci < t.lambda->capTypes.size(); ci++) {
                    JType ct = t.lambda->capTypes[ci];
                    u8 irTy = toIRType(ct);
                    Inst* capAddr = f->emitEnd(b, Op::Add, IT_W, IRFunc::zeroLoc, ca[0],
                                               f->emitConstEnd(b, (i64)(sizeof(JHeader) + sizeof(JLambdaBody) + ci * 8), IT_W));
                    Inst* capVal = f->emitEnd(b, Op::Load, irTy, IRFunc::zeroLoc, capAddr);
                    capVal->size = irTy == IT_F32 ? 4 : 8;
                    if (ct == JT_INT)
                      capVal = ext(b, Op::SExt, capVal, 32);
                    args.push_back(capVal);
                  }
                  for (size_t ai = 1; ai < ca.size(); ai++)
                    args.push_back(ca[ai]);
                  Inst* c = f->emitEnd(b, Op::Call, toIRType(rty));
                  c->imm = t.method->irFuncIdx;
                  for (Inst* a : args)
                    addArg(c, a);
                  return c;
                }
                Inst* c = f->emitEnd(b, Op::Call, toIRType(rty));
                c->imm = t.method->irFuncIdx;
                for (Inst* a : ca)
                  addArg(c, a);
                return c;
              };

              // Check whether all CHA targets are directly callable in RIR.
              JMethod* uniqueM = nullptr;
              JLambdaInfo* uniqueL = nullptr;
              bool allSame = !targets.empty();
              bool allJitted = !targets.empty();
              for (const auto& t : targets) {
                if (!t.method || t.method->irFuncIdx == ~0u || (t.lambda && !t.lambda->directJitOk)) {
                  allJitted = false;
                  allSame = false;
                  break;
                }
                if (!uniqueM) {
                  uniqueM = t.method;
                  uniqueL = t.lambda;
                } else if (t.method != uniqueM || t.lambda != uniqueL)
                  allSame = false;
              }

              if (allSame && allJitted && uniqueM) {
                // Monomorphic CHA devirtualization (regular method OR direct lambda!).
                Inst* c = emitTargetCall(cur, targets[0]);
                pushRes(c);
              } else if (allJitted && targets.size() >= 2 && targets.size() <= 4) {
                // Polymorphic inline dispatch (PIC): guarded direct calls so RIR can inline subclasses & lambdas!
                Inst* clsPtrAddr = f->emitEnd(cur, Op::Add, IT_W, IRFunc::zeroLoc, ca[0], f->emitConstEnd(cur, (i64)offsetof(JHeader, cls), IT_W));
                Inst* dynCls = f->emitEnd(cur, Op::Load, IT_W, IRFunc::zeroLoc, clsPtrAddr);
                dynCls->size = 8;
                dynCls->tc = (u8)(TC_INT + 3);
                Inst* resSlot = rty != JT_VOID ? mkValSlot(irKind(toIRType(rty))) : nullptr;
                Block* joinB = f->newBlock(nullptr);
                for (size_t ti = 0; ti < targets.size(); ti++) {
                  Block* hitB = f->newBlock(nullptr);
                  Block* missB = f->newBlock(nullptr);
                  Inst* eq = f->emitEnd(cur, Op::Eq, IT_W, IRFunc::zeroLoc, dynCls, f->emitConstEnd(cur, (intptr_t)targets[ti].cls, IT_W));
                  eq->ptr = true;
                  Inst* br = irEmitCondBr(f, cur, eq, hitB, missB, IRFunc::zeroLoc);
                  if (ti + 1 == targets.size())
                    br->aux = 999;
                  Inst* c = emitTargetCall(hitB, targets[ti]);
                  if (resSlot)
                    storeTo(hitB, resSlot, rty == JT_INT ? ext(hitB, Op::SExt, c, 32) : c);
                  irEmitBr(f, hitB, joinB, IRFunc::zeroLoc);
                  cur = missB;
                }
                Inst* fbRes = emitRawVirtualCall(cur, mn, md, ca, rty);
                if (resSlot)
                  storeTo(cur, resSlot, fbRes);
                irEmitBr(f, cur, joinB, IRFunc::zeroLoc);
                cur = joinB;
                if (resSlot)
                  stk.push_back({loadFrom(cur, resSlot, toIRType(rty)), rty});
              } else {
                Inst* r = emitRawVirtualCall(cur, mn, md, ca, rty);
                if (rty != JT_VOID)
                  stk.push_back({r, rty});
              }
            }
          }
        } else if (op == 0xba) {
          // invokedynamic (StringConcatFactory)
          uint16_t cpIdx = rdU2(code, pc + 1);
          const CpEntry& indy = cls.cp[cpIdx];
          std::string nm, md;
          cls.nameAndType((uint16_t)indy.u2, nm, md);
          std::vector<JType> pty;
          std::vector<char> pRaw;
          JType rty = JT_VOID;
          parseMethodDesc(md, pty, rty, &pRaw);
          std::vector<Inst*> ca(pty.size());
          for (size_t k = ca.size(); k--;)
            ca[k] = pop().v;
          if (indy.u1 >= cls.bootstrapMethods.size())
            return false;
          const BootstrapMethod& bm = cls.bootstrapMethods[indy.u1];
          std::string bCls, bNm, bDesc;
          if (bm.methodHandleIdx < cls.cp.size() && cls.cp[bm.methodHandleIdx].tag == CP_MethodHandle)
            cls.memberRef((uint16_t)cls.cp[bm.methodHandleIdx].u2, bCls, bNm, bDesc);
          if (bCls == "java/lang/invoke/LambdaMetafactory") {
            JLambdaInfo* linfo = rt.getOrCreateLambdaInfo(cls, cpIdx);
            if (!linfo)
              return false;
            Inst* buf = packArgsToSlot(cur, ca);
            Inst* lam = emitHostCall(cur, "jvm_new_lambda", IT_W,
                                     {f->emitConstEnd(cur, (intptr_t)linfo, IT_W), buf, f->emitConstEnd(cur, (i64)ca.size(), IT_W)});
            stk.push_back({lam, JT_REF});
            pc = nxt;
            continue;
          }
          if (bCls != "java/lang/invoke/StringConcatFactory")
            return false;

          Inst* sb = emitHostCall(cur, "jvm_sb_new", IT_W, {});
          auto emitAppendArg = [&](size_t ai) {
            char r = pRaw[ai];
            const char* hn = r == 'Z' ? "jvm_sb_appz" : r == 'C'                         ? "jvm_sb_appc"
                                                    : (r == 'I' || r == 'B' || r == 'S') ? "jvm_sb_appi"
                                                    : r == 'J'                           ? "jvm_sb_appl"
                                                    : r == 'F'                           ? "jvm_sb_appf"
                                                    : r == 'D'                           ? "jvm_sb_appd"
                                                                                         : "jvm_sb_appobj";
            emitHostCall(cur, hn, IT_W, {sb, ca[ai]});
          };
          auto emitAppendLit = [&](const std::string& lit) {
            if (lit.empty())
              return;
            const char* p = pinStr(lit);
            emitHostCall(cur, "jvm_sb_appbytes", IT_W, {sb, f->emitConstEnd(cur, (intptr_t)p, IT_W), f->emitConstEnd(cur, (i64)lit.size(), IT_W)});
          };
          if (bNm == "makeConcatWithConstants" && !bm.args.empty()) {
            std::string recipe = cls.utf8((uint16_t)cls.cp[bm.args[0]].u1);
            std::string lit;
            size_t ai = 0, ci = 1;
            for (char ch : recipe) {
              if (ch == '\x01' && ai < ca.size()) {
                emitAppendLit(lit);
                lit.clear();
                emitAppendArg(ai++);
              } else if (ch == '\x02' && ci < bm.args.size()) {
                emitAppendLit(lit);
                lit.clear();
                const CpEntry& ce = cls.cp[bm.args[ci++]];
                if (ce.tag == CP_String)
                  emitAppendLit(cls.utf8((uint16_t)ce.u1));
                else if (ce.tag == CP_Integer)
                  emitAppendLit(std::to_string((int32_t)ce.i64));
                else if (ce.tag == CP_Long)
                  emitAppendLit(std::to_string((long long)ce.i64));
                else if (ce.tag == CP_Float)
                  emitAppendLit(javaFloatToString(ce.f32));
                else if (ce.tag == CP_Double)
                  emitAppendLit(javaDoubleToString(ce.f64));
              } else
                lit.push_back(ch);
            }
            emitAppendLit(lit);
          } else {
            for (size_t ai = 0; ai < ca.size(); ai++)
              emitAppendArg(ai);
          }
          stk.push_back({emitHostCall(cur, "jvm_sb_tostr", IT_W, {sb}), JT_REF});
        } else if (op == 0xbb) {
          JClass* tc = rt.resolveClass(cls.className(rdU2(code, pc + 1)));
          if (!tc)
            return false;
          emitClinitCheck(tc);
          if (tc == rt.clsStringBuilder || tc->name == "java/lang/StringBuffer") {
            stk.push_back({emitHostCall(cur, "jvm_sb_new", IT_W, {}), JT_REF});
          } else if (tc->instSize <= kMaxSmallBytes) {
            // Inline 7-instruction bump-pointer allocation fast path (DSE eliminates overwritten zero stores!).
            size_t aligned = (tc->instSize + 15u) & ~15u;
            if (aligned < 16)
              aligned = 16;
            uint32_t sc = (uint32_t)(aligned >> 4);
            Inst* ptrAddr = f->emitConstEnd(cur, (intptr_t)&gHeap.fastBump[sc].ptr, IT_W);
            Inst* endAddr = f->emitConstEnd(cur, (intptr_t)&gHeap.fastBump[sc].end, IT_W);
            Inst* p = f->emitEnd(cur, Op::Load, IT_W, IRFunc::zeroLoc, ptrAddr);
            p->size = 8;
            Inst* next = f->emitEnd(cur, Op::Add, IT_W, IRFunc::zeroLoc, p, f->emitConstEnd(cur, (i64)aligned, IT_W));
            Inst* endV = f->emitEnd(cur, Op::Load, IT_W, IRFunc::zeroLoc, endAddr);
            endV->size = 8;
            Inst* ok = f->emitEnd(cur, Op::LeU, IT_W, IRFunc::zeroLoc, next, endV);
            Inst* resSlot = mkValSlot(0);
            Block *fastB = f->newBlock(nullptr), *slowB = f->newBlock(nullptr), *joinB = f->newBlock(nullptr);
            Inst* br = irEmitCondBr(f, cur, ok, fastB, slowB, IRFunc::zeroLoc);
            br->aux = 999;

            f->emitEnd(fastB, Op::Store, IT_VOID, IRFunc::zeroLoc, ptrAddr, next)->size = 8;
            Inst* z = f->emitConstEnd(fastB, 0, IT_W);
            f->emitEnd(fastB, Op::Store, IT_VOID, IRFunc::zeroLoc, p, z)->size = 8;
            Inst* clsOff = f->emitEnd(fastB, Op::Add, IT_W, IRFunc::zeroLoc, p, f->emitConstEnd(fastB, (i64)offsetof(JHeader, cls), IT_W));
            Inst* clsSt = f->emitEnd(fastB, Op::Store, IT_VOID, IRFunc::zeroLoc, clsOff, f->emitConstEnd(fastB, (intptr_t)tc, IT_W));
            clsSt->size = 8;
            clsSt->tc = (u8)(TC_INT + 3);
            for (uint32_t off = (uint32_t)sizeof(JHeader); off < tc->instSize; off += 8) {
              Inst* fo = f->emitEnd(fastB, Op::Add, IT_W, IRFunc::zeroLoc, p, f->emitConstEnd(fastB, (i64)off, IT_W));
              f->emitEnd(fastB, Op::Store, IT_VOID, IRFunc::zeroLoc, fo, z)->size = 8;
            }
            storeTo(fastB, resSlot, p);
            irEmitBr(f, fastB, joinB, IRFunc::zeroLoc);

            Inst* sp = emitHostCall(slowB, "jvm_newobj", IT_W, {f->emitConstEnd(slowB, (intptr_t)tc, IT_W)});
            storeTo(slowB, resSlot, sp);
            irEmitBr(f, slowB, joinB, IRFunc::zeroLoc);

            cur = joinB;
            stk.push_back({loadFrom(cur, resSlot, IT_W), JT_REF});
          } else {
            stk.push_back({emitHostCall(cur, "jvm_newobj", IT_W, {f->emitConstEnd(cur, (intptr_t)tc, IT_W)}), JT_REF});
          }
        } else if (op == 0xbc) {
          Inst* c = emitHostCall(cur, "jvm_newarray", IT_W, {f->emitConstEnd(cur, code[pc + 1], IT_W), pop().v});
          stk.push_back({c, JT_REF});
        } else if (op == 0xbd) {
          std::string elemName = cls.className(rdU2(code, pc + 1));
          std::string arrName = (!elemName.empty() && elemName[0] == '[') ? ("[" + elemName) : ("[L" + elemName + ";");
          JClass* ac = rt.resolveArrayClass(arrName);
          Inst* c = emitHostCall(cur, "jvm_newrefarray", IT_W, {f->emitConstEnd(cur, (intptr_t)ac, IT_W), pop().v});
          stk.push_back({c, JT_REF});
        } else if (op == 0xc5) {
          std::string arrName = cls.className(rdU2(code, pc + 1));
          int32_t ndims = code[pc + 3];
          std::vector<Inst*> dims((size_t)ndims);
          for (int32_t k = ndims; k-- > 0;)
            dims[(size_t)k] = pop().v;
          JClass* ac = rt.resolveArrayClass(arrName);
          Inst* dSlot = mkSlot((u32)(ndims * 4), 4);
          for (int32_t k = 0; k < ndims; k++) {
            Inst* p = k ? f->emitEnd(cur, Op::Add, IT_W, IRFunc::zeroLoc, dSlot, f->emitConstEnd(cur, (i64)(k * 4), IT_W)) : dSlot;
            f->emitEnd(cur, Op::Store, IT_VOID, IRFunc::zeroLoc, p, dims[(size_t)k])->size = 4;
          }
          Inst* c = emitHostCall(cur, "jvm_multinewarray", IT_W,
                                 {f->emitConstEnd(cur, (intptr_t)ac, IT_W), dSlot, f->emitConstEnd(cur, ndims, IT_W)});
          stk.push_back({c, JT_REF});
        } else if (op == 0xbe) {
          Inst* arr = pop().v;
          emitNullCheck(arr);
          Inst* ld = f->emitEnd(cur, Op::Load, IT_W, IRFunc::zeroLoc,
                                f->emitEnd(cur, Op::Add, IT_W, IRFunc::zeroLoc, arr, f->emitConstEnd(cur, (i64)offsetof(JHeader, len), IT_W)));
          ld->size = 4;
          ld->sign = true;
          ld->tc = TC_RO;
          stk.push_back({ld, JT_INT});
        } else if (op == 0xc0) {
          // checkcast: fast leaf-class check or host call
          JClass* tc = rt.resolveClass(cls.className(rdU2(code, pc + 1)));
          Inst* objPtr = pop().v;
          if (tc && !tc->isInterface && !tc->isArray && !rt.hasConcreteSubclass(tc)) {
            Block *nonNullB = f->newBlock(nullptr), *okB = f->newBlock(nullptr);
            Inst* isNull = f->emitEnd(cur, Op::Eq, IT_W, IRFunc::zeroLoc, objPtr, f->emitConstEnd(cur, 0, IT_W));
            isNull->ptr = true;
            irEmitCondBr(f, cur, isNull, okB, nonNullB, IRFunc::zeroLoc);
            Inst* cp = f->emitEnd(nonNullB, Op::Add, IT_W, IRFunc::zeroLoc, objPtr, f->emitConstEnd(nonNullB, (i64)offsetof(JHeader, cls), IT_W));
            Inst* dc = f->emitEnd(nonNullB, Op::Load, IT_W, IRFunc::zeroLoc, cp);
            dc->size = 8;
            dc->tc = (u8)(TC_INT + 3);
            Inst* match = f->emitEnd(nonNullB, Op::Eq, IT_W, IRFunc::zeroLoc, dc, f->emitConstEnd(nonNullB, (intptr_t)tc, IT_W));
            match->ptr = true;
            Inst* br = irEmitCondBr(f, nonNullB, match, okB, emitTrap(3, nullptr, nullptr), IRFunc::zeroLoc);
            br->aux = 999;
            cur = okB;
            stk.push_back({objPtr, JT_REF});
          } else {
            Inst* c = emitHostCall(cur, "jvm_checkcast", IT_W, {objPtr, f->emitConstEnd(cur, (intptr_t)tc, IT_W)});
            stk.push_back({c, JT_REF});
          }
        } else if (op == 0xc1) {
          // instanceof: fast leaf-class check or host call
          JClass* tc = rt.resolveClass(cls.className(rdU2(code, pc + 1)));
          Inst* objPtr = pop().v;
          if (tc && !tc->isInterface && !tc->isArray && !rt.hasConcreteSubclass(tc)) {
            Inst* resSlot = mkValSlot(0);
            Block *nonNullB = f->newBlock(nullptr), *nullB = f->newBlock(nullptr), *joinB = f->newBlock(nullptr);
            Inst* isNull = f->emitEnd(cur, Op::Eq, IT_W, IRFunc::zeroLoc, objPtr, f->emitConstEnd(cur, 0, IT_W));
            isNull->ptr = true;
            irEmitCondBr(f, cur, isNull, nullB, nonNullB, IRFunc::zeroLoc);
            storeTo(nullB, resSlot, f->emitConstEnd(nullB, 0, IT_W));
            irEmitBr(f, nullB, joinB, IRFunc::zeroLoc);
            Inst* cp = f->emitEnd(nonNullB, Op::Add, IT_W, IRFunc::zeroLoc, objPtr, f->emitConstEnd(nonNullB, (i64)offsetof(JHeader, cls), IT_W));
            Inst* dc = f->emitEnd(nonNullB, Op::Load, IT_W, IRFunc::zeroLoc, cp);
            dc->size = 8;
            dc->tc = (u8)(TC_INT + 3);
            Inst* match = f->emitEnd(nonNullB, Op::Eq, IT_W, IRFunc::zeroLoc, dc, f->emitConstEnd(nonNullB, (intptr_t)tc, IT_W));
            match->ptr = true;
            storeTo(nonNullB, resSlot, match);
            irEmitBr(f, nonNullB, joinB, IRFunc::zeroLoc);
            cur = joinB;
            stk.push_back({loadFrom(cur, resSlot, IT_W), JT_INT});
          } else {
            Inst* c = emitHostCall(cur, "jvm_instanceof", IT_W, {objPtr, f->emitConstEnd(cur, (intptr_t)tc, IT_W)});
            stk.push_back({ext(cur, Op::SExt, c, 32), JT_INT});
          }
        } else if (op == 0xc2 || op == 0xc3) {
          emitNullCheck(pop().v);
        } else
          return false;
        pc = nxt;
      }
      if (!term && endPc < len) {
        spill(cur);
        irEmitBr(f, cur, rirBlk[(size_t)pcToBlk[endPc]], IRFunc::zeroLoc);
      }
    }
    return true;
  }

  bool compile(JvmRuntime& rt, bool verifyIr, bool dumpIr) {
    const char* host = hostTarget();
    Target* T = host ? targetByName(host) : nullptr;
    if (!T)
      return fprintf(stderr, "jvm: host target not supported for JIT\n"), false;
    enableHostExts(*T, true);
    M.wordBits = T->wordBits();
    M.ptrBits = T->ptrBits();
    M.bigEndian = T->bigEndian;
    M.cc = T->cc;

    registerHosts();

    // Pre-scan all LambdaMetafactory invokedynamic sites so CHA/PIC sees every lambda!
    size_t nLoaded = rt.classes.size();
    for (size_t ci = 0; ci < nLoaded; ci++) {
      JClass* c = rt.classes[ci].get();
      if (c->isBuiltin || c->lambdaInfo)
        continue;
      for (const JMethod& m : c->methods) {
        const uint8_t* code = m.code.data();
        for (size_t pc = 0, clen = m.code.size(); pc < clen; pc += instrLen(code, pc))
          if (code[pc] == 0xba)
            rt.getOrCreateLambdaInfo(*c, rdU2(code, pc + 1));
      }
    }

    // Register all eligible user methods into ONE IRModule so RIR can inline across classes.
    for (auto& c : rt.classes) {
      if (c->isBuiltin || c->lambdaInfo)
        continue;
      for (auto& m : c->methods) {
        if (m.code.empty() || !m.exHandlers.empty())
          continue;
        m.symName = c->name + "$" + m.name + "$" + m.desc;
        IRFunc* f = M.A.make<IRFunc>();
        f->name = strtab.intern(m.symName.c_str());
        f->index = M.funcs.n;
        f->retTy = toIRType(m.ret);
        f->retVal = f->retTy != IT_VOID;
        f->exported = true;
        if (!m.isStatic)
          f->paramTy.push(IT_W);
        for (JType p : m.params)
          f->paramTy.push(toIRType(p));
        f->nparams = f->paramTy.n;
        m.irFuncIdx = f->index;
        M.funcs.push(f);
      }
    }

    // Lower each method; any method that cannot be lowered cleanly falls back to interpreter.
    for (auto& c : rt.classes) {
      if (c->isBuiltin)
        continue;
      for (auto& m : c->methods) {
        if (m.irFuncIdx == ~0u)
          continue;
        IRFunc* f = M.funcs[m.irFuncIdx];
        if (!lowerMethod(rt, *c, m, f)) {
          releaseBody(f);
          f->exported = false;
          m.irFuncIdx = ~0u;
        }
      }
    }

    CompileOptions opt;
    opt.optLevel = 2;
    opt.contract = false;   // strict Java IEEE-754 (no FMA contraction)
    opt.assoc = 0;          // strict Java float sum order
    opt.mathErrno = false;  // direct hardware sqrtsd
    opt.strictAlias = 1;
    opt.verifyIr = verifyIr;
    opt.dumpIr = dumpIr;
    StrBuf err;
    if (!jitCompileIR(M, *T, opt, img, obj, &err, &hostSyms))
      return fprintf(stderr, "jvm: jitCompileIR failed: %s\n", err.c_str()), false;
    for (auto& c : rt.classes)
      for (auto& m : c->methods)
        if (m.irFuncIdx != ~0u)
          m.jitFn = img.lookup(obj, m.symName.c_str());
    rt.jitEnabled = true;
    return true;
  }
};

// --- Compact standard .class binary builder for built-in self-tests ---

struct ByteBuf {
  std::vector<uint8_t> b;
  void u1(uint8_t v) { b.push_back(v); }
  void u2(uint16_t v) {
    u1((uint8_t)(v >> 8));
    u1((uint8_t)v);
  }
  void u4(uint32_t v) {
    u2((uint16_t)(v >> 16));
    u2((uint16_t)v);
  }
  void u8(uint64_t v) {
    u4((uint32_t)(v >> 32));
    u4((uint32_t)v);
  }
  void put(std::initializer_list<uint8_t> xs) { b.insert(b.end(), xs); }
  void op2(uint8_t op, uint16_t idx) {
    u1(op);
    u2(idx);
  }
  void patchI2(size_t at, int16_t v) {
    b[at] = (uint8_t)((uint16_t)v >> 8);
    b[at + 1] = (uint8_t)v;
  }
  void patchI4(size_t at, int32_t v) {
    b[at] = (uint8_t)((uint32_t)v >> 24);
    b[at + 1] = (uint8_t)((uint32_t)v >> 16);
    b[at + 2] = (uint8_t)((uint32_t)v >> 8);
    b[at + 3] = (uint8_t)v;
  }
  size_t br(uint8_t op) {
    size_t pc = b.size();
    u1(op);
    u2(0);
    return pc;
  }
  void patchBr(size_t brPc, size_t tgt) { patchI2(brPc + 1, (int16_t)((intptr_t)tgt - (intptr_t)brPc)); }
};

struct ClassWriter {
  struct RawCp {
    uint8_t tag;
    uint16_t a = 0, b = 0;
    uint64_t v = 0;
    std::string s;
  };
  struct RawF {
    uint16_t fl, n, d, constVal = 0;
  };
  struct RawEx {
    uint16_t startPc, endPc, handlerPc, catchType;
  };
  struct RawM {
    uint16_t fl, n, d, ms, ml;
    std::vector<uint8_t> code;
    std::vector<RawEx> ex;
  };
  struct RawBm {
    uint16_t mh;
    std::vector<uint16_t> args;
  };
  std::vector<RawCp> cp;
  uint16_t accessFlags = 0x0021;
  uint16_t thisCls, superCls, codeName, constValName = 0, bsmName = 0;
  std::vector<uint16_t> ifaces;
  std::vector<RawF> fields;
  std::vector<RawM> methods;
  std::vector<RawBm> bsms;

  ClassWriter(const std::string& nm, const std::string& sup = "java/lang/Object", uint16_t fl = 0x0021)
      : accessFlags(fl) {
    thisCls = addClass(nm);
    superCls = addClass(sup);
    codeName = addUtf8("Code");
  }
  uint16_t addUtf8(const std::string& s) {
    for (size_t i = 0; i < cp.size(); i++)
      if (cp[i].tag == CP_Utf8 && cp[i].s == s)
        return (uint16_t)(i + 1);
    cp.push_back({CP_Utf8, 0, 0, 0, s});
    return (uint16_t)cp.size();
  }
  uint16_t addClass(const std::string& s) {
    uint16_t u = addUtf8(s);
    cp.push_back({CP_Class, u, 0, 0, ""});
    return (uint16_t)cp.size();
  }
  uint16_t addString(const std::string& s) {
    uint16_t u = addUtf8(s);
    cp.push_back({CP_String, u, 0, 0, ""});
    return (uint16_t)cp.size();
  }
  uint16_t addInt(int32_t v) {
    cp.push_back({CP_Integer, 0, 0, (uint32_t)v, ""});
    return (uint16_t)cp.size();
  }
  uint16_t addMember(uint8_t tg, const std::string& c, const std::string& n, const std::string& d) {
    uint16_t ci = addClass(c), nu = addUtf8(n), du = addUtf8(d);
    cp.push_back({CP_NameAndType, nu, du, 0, ""});
    uint16_t nt = (uint16_t)cp.size();
    cp.push_back({tg, ci, nt, 0, ""});
    return (uint16_t)cp.size();
  }
  uint16_t addMethodHandle(uint8_t kind, uint16_t refIdx) {
    cp.push_back({CP_MethodHandle, kind, refIdx, 0, ""});
    return (uint16_t)cp.size();
  }
  uint16_t addMethodType(const std::string& desc) {
    uint16_t du = addUtf8(desc);
    cp.push_back({CP_MethodType, du, 0, 0, ""});
    return (uint16_t)cp.size();
  }
  uint16_t addInvokeDynamic(uint16_t bsmIdx, const std::string& nm, const std::string& desc) {
    uint16_t nu = addUtf8(nm), du = addUtf8(desc);
    cp.push_back({CP_NameAndType, nu, du, 0, ""});
    uint16_t nt = (uint16_t)cp.size();
    cp.push_back({CP_InvokeDynamic, bsmIdx, nt, 0, ""});
    return (uint16_t)cp.size();
  }
  uint16_t addBootstrapMethod(uint16_t mh, std::vector<uint16_t> args) {
    if (!bsmName)
      bsmName = addUtf8("BootstrapMethods");
    uint16_t idx = (uint16_t)bsms.size();
    bsms.push_back({mh, std::move(args)});
    return idx;
  }
  uint16_t addDouble(double d) {
    uint64_t bits = 0;
    memcpy(&bits, &d, 8);
    cp.push_back({CP_Double, 0, 0, bits, ""});
    uint16_t idx = (uint16_t)cp.size();
    cp.push_back({0, 0, 0, 0, ""});
    return idx;
  }
  void addInterface(const std::string& s) { ifaces.push_back(addClass(s)); }
  void addField(uint16_t fl, const std::string& n, const std::string& d, uint16_t cv = 0) {
    if (cv && !constValName)
      constValName = addUtf8("ConstantValue");
    fields.push_back({fl, addUtf8(n), addUtf8(d), cv});
  }
  void addMethod(uint16_t fl, const std::string& n, const std::string& d, uint16_t ms, uint16_t ml,
                 std::vector<uint8_t> c, std::vector<RawEx> ex = {}) {
    methods.push_back({fl, addUtf8(n), addUtf8(d), ms, ml, std::move(c), std::move(ex)});
  }
  std::vector<uint8_t> finish() const {
    ByteBuf o;
    o.u4(0xCAFEBABEu);
    o.u2(0);
    o.u2(55);
    o.u2((uint16_t)(cp.size() + 1));
    for (const RawCp& e : cp) {
      if (!e.tag)
        continue;
      o.u1(e.tag);
      if (e.tag == CP_Utf8) {
        o.u2((uint16_t)e.s.size());
        for (char ch : e.s)
          o.u1((uint8_t)ch);
      } else if (e.tag == CP_Class || e.tag == CP_String || e.tag == CP_MethodType)
        o.u2(e.a);
      else if (e.tag == CP_Integer || e.tag == CP_Float)
        o.u4((uint32_t)e.v);
      else if (e.tag == CP_Double || e.tag == CP_Long)
        o.u8(e.v);
      else if (e.tag == CP_MethodHandle) {
        o.u1((uint8_t)e.a);
        o.u2(e.b);
      } else {
        o.u2(e.a);
        o.u2(e.b);
      }
    }
    o.u2(accessFlags);
    o.u2(thisCls);
    o.u2(superCls);
    o.u2((uint16_t)ifaces.size());
    for (uint16_t ic : ifaces)
      o.u2(ic);
    o.u2((uint16_t)fields.size());
    for (const RawF& f : fields) {
      o.u2(f.fl);
      o.u2(f.n);
      o.u2(f.d);
      if (f.constVal) {
        o.u2(1);
        o.u2(constValName);
        o.u4(2);
        o.u2(f.constVal);
      } else
        o.u2(0);
    }
    o.u2((uint16_t)methods.size());
    for (const RawM& m : methods) {
      o.u2(m.fl);
      o.u2(m.n);
      o.u2(m.d);
      if (m.code.empty()) {
        o.u2(0);
        continue;
      }
      o.u2(1);
      o.u2(codeName);
      o.u4((uint32_t)(12 + m.code.size() + m.ex.size() * 8));
      o.u2(m.ms);
      o.u2(m.ml);
      o.u4((uint32_t)m.code.size());
      for (uint8_t x : m.code)
        o.u1(x);
      o.u2((uint16_t)m.ex.size());
      for (const RawEx& eh : m.ex) {
        o.u2(eh.startPc);
        o.u2(eh.endPc);
        o.u2(eh.handlerPc);
        o.u2(eh.catchType);
      }
      o.u2(0);
    }
    if (!bsms.empty()) {
      o.u2(1);
      o.u2(bsmName);
      uint32_t blen = 2;
      for (const RawBm& bm : bsms)
        blen += 4 + (uint32_t)bm.args.size() * 2;
      o.u4(blen);
      o.u2((uint16_t)bsms.size());
      for (const RawBm& bm : bsms) {
        o.u2(bm.mh);
        o.u2((uint16_t)bm.args.size());
        for (uint16_t a : bm.args)
          o.u2(a);
      }
    } else
      o.u2(0);
    return o.b;
  }
};

// --- Built-in Self-Test Classes ---

static std::vector<uint8_t> buildPointClass() {
  ClassWriter w("Point");
  w.addField(0x0001, "x", "I");
  w.addField(0x0001, "y", "I");
  uint16_t fx = w.addMember(CP_Fieldref, "Point", "x", "I"), fy = w.addMember(CP_Fieldref, "Point", "y", "I");
  uint16_t oi = w.addMember(CP_Methodref, "java/lang/Object", "<init>", "()V");
  {
    ByteBuf c;
    c.u1(0x2a);
    c.op2(0xb7, oi);
    c.put({0x2a, 0x1b});
    c.op2(0xb5, fx);
    c.put({0x2a, 0x1c});
    c.op2(0xb5, fy);
    c.u1(0xb1);
    w.addMethod(0x0001, "<init>", "(II)V", 2, 3, std::move(c.b));
  }
  {
    ByteBuf c;
    c.put({0x1b, 0x06, 0x7e});  // dir & 3
    size_t swPc = c.b.size();
    c.u1(0xaa);
    while (c.b.size() & 3)
      c.u1(0);
    size_t defAt = c.b.size();
    c.u4(0);
    c.u4(0);
    c.u4(3);
    size_t t[4];
    for (int i = 0; i < 4; i++) {
      t[i] = c.b.size();
      c.u4(0);
    }
    auto emitD = [&](uint16_t fld, uint8_t op, uint8_t k) {
      size_t p = c.b.size();
      c.put({0x2a, 0x59});
      c.op2(0xb4, fld);
      c.put({k, op});
      c.op2(0xb5, fld);
      c.u1(0xb1);
      return p;
    };
    size_t cs[4] = {emitD(fx, 0x60, 0x06), emitD(fy, 0x60, 0x08), emitD(fx, 0x64, 0x04), emitD(fy, 0x64, 0x05)};
    size_t cDef = c.b.size();
    c.u1(0xb1);
    c.patchI4(defAt, (int32_t)(cDef - swPc));
    for (int i = 0; i < 4; i++)
      c.patchI4(t[i], (int32_t)(cs[i] - swPc));
    w.addMethod(0x0001, "step", "(I)V", 3, 2, std::move(c.b));
  }
  return w.finish();
}

// Abstract Shape base + 3 subclasses (Circle, Square, Tri) for inheritance, vtable, PIC devirt, instanceof, checkcast.
static std::vector<uint8_t> buildShapeBase() {
  ClassWriter w("Shape", "java/lang/Object", 0x0421);
  w.addField(0x0001, "scale", "I");
  uint16_t fScale = w.addMember(CP_Fieldref, "Shape", "scale", "I");
  uint16_t oi = w.addMember(CP_Methodref, "java/lang/Object", "<init>", "()V");
  {
    ByteBuf c;
    c.u1(0x2a);
    c.op2(0xb7, oi);
    c.put({0x2a, 0x1b});
    c.op2(0xb5, fScale);
    c.u1(0xb1);
    w.addMethod(0x0001, "<init>", "(I)V", 2, 2, std::move(c.b));
  }
  w.addMethod(0x0401, "eval", "(I)I", 0, 0, {});
  return w.finish();
}

static std::vector<uint8_t> buildShapeSub(const std::string& nm, int32_t mul, int32_t add) {
  ClassWriter w(nm, "Shape");
  uint16_t supInit = w.addMember(CP_Methodref, "Shape", "<init>", "(I)V");
  uint16_t fScale = w.addMember(CP_Fieldref, nm, "scale", "I");
  {
    ByteBuf c;
    c.put({0x2a, 0x1b});
    c.op2(0xb7, supInit);
    c.u1(0xb1);
    w.addMethod(0x0001, "<init>", "(I)V", 2, 2, std::move(c.b));
  }
  {  // eval(int x) { return this.scale * mul + x + add; }
    ByteBuf c;
    c.u1(0x2a);
    c.op2(0xb4, fScale);
    c.put({0x10, (uint8_t)mul, 0x68, 0x1b, 0x60, 0x10, (uint8_t)add, 0x60, 0xac});
    w.addMethod(0x0001, "eval", "(I)I", 3, 2, std::move(c.b));
  }
  return w.finish();
}

// TreeNode class for GC stress test (BinaryTrees)
static std::vector<uint8_t> buildTreeNodeClass() {
  ClassWriter w("TreeNode");
  w.addField(0x0001, "left", "LTreeNode;");
  w.addField(0x0001, "right", "LTreeNode;");
  w.addField(0x0001, "item", "I");
  uint16_t fL = w.addMember(CP_Fieldref, "TreeNode", "left", "LTreeNode;");
  uint16_t fR = w.addMember(CP_Fieldref, "TreeNode", "right", "LTreeNode;");
  uint16_t fI = w.addMember(CP_Fieldref, "TreeNode", "item", "I");
  uint16_t oi = w.addMember(CP_Methodref, "java/lang/Object", "<init>", "()V");
  uint16_t tnCls = w.addClass("TreeNode");
  uint16_t tnInit = w.addMember(CP_Methodref, "TreeNode", "<init>", "(LTreeNode;LTreeNode;I)V");
  uint16_t mkRef = w.addMember(CP_Methodref, "TreeNode", "make", "(II)LTreeNode;");
  uint16_t chkRef = w.addMember(CP_Methodref, "TreeNode", "check", "()I");
  {
    ByteBuf c;
    c.u1(0x2a);
    c.op2(0xb7, oi);
    c.put({0x2a, 0x2b});
    c.op2(0xb5, fL);
    c.put({0x2a, 0x2c});
    c.op2(0xb5, fR);
    c.put({0x2a, 0x1d});
    c.op2(0xb5, fI);
    c.u1(0xb1);
    w.addMethod(0x0001, "<init>", "(LTreeNode;LTreeNode;I)V", 2, 4, std::move(c.b));
  }
  {  // static TreeNode make(int item, int depth)
    ByteBuf c;
    c.u1(0x1b);
    size_t brLeaf = c.br(0x9e);  // ifle leaf
    c.op2(0xbb, tnCls);
    c.u1(0x59);
    c.put({0x1a, 0x05, 0x68, 0x04, 0x64, 0x1b, 0x04, 0x64});
    c.op2(0xb8, mkRef);
    c.put({0x1a, 0x05, 0x68, 0x1b, 0x04, 0x64});
    c.op2(0xb8, mkRef);
    c.u1(0x1a);
    c.op2(0xb7, tnInit);
    c.u1(0xb0);
    c.patchBr(brLeaf, c.b.size());
    c.op2(0xbb, tnCls);
    c.put({0x59, 0x01, 0x01, 0x1a});
    c.op2(0xb7, tnInit);
    c.u1(0xb0);
    w.addMethod(0x0009, "make", "(II)LTreeNode;", 6, 2, std::move(c.b));
  }
  {  // int check()
    ByteBuf c;
    c.u1(0x2a);
    c.op2(0xb4, fL);
    size_t brNull = c.br(0xc6);
    c.u1(0x2a);
    c.op2(0xb4, fI);
    c.u1(0x2a);
    c.op2(0xb4, fL);
    c.op2(0xb6, chkRef);
    c.u1(0x60);
    c.u1(0x2a);
    c.op2(0xb4, fR);
    c.op2(0xb6, chkRef);
    c.put({0x64, 0xac});
    c.patchBr(brNull, c.b.size());
    c.u1(0x2a);
    c.op2(0xb4, fI);
    c.u1(0xac);
    w.addMethod(0x0001, "check", "()I", 3, 1, std::move(c.b));
  }
  return w.finish();
}

// Enum class Color { RED, GREEN, BLUE } for testing java/lang/Enum & array.clone()
static std::vector<uint8_t> buildColorEnumClass() {
  ClassWriter w("Color", "java/lang/Enum");
  w.addField(0x4019, "RED", "LColor;");
  w.addField(0x4019, "GREEN", "LColor;");
  w.addField(0x4019, "BLUE", "LColor;");
  w.addField(0x101a, "$VALUES", "[LColor;");
  uint16_t cCls = w.addClass("Color");
  uint16_t cInit = w.addMember(CP_Methodref, "Color", "<init>", "(Ljava/lang/String;I)V");
  uint16_t eInit = w.addMember(CP_Methodref, "java/lang/Enum", "<init>", "(Ljava/lang/String;I)V");
  uint16_t fRed = w.addMember(CP_Fieldref, "Color", "RED", "LColor;");
  uint16_t fGrn = w.addMember(CP_Fieldref, "Color", "GREEN", "LColor;");
  uint16_t fBlu = w.addMember(CP_Fieldref, "Color", "BLUE", "LColor;");
  uint16_t fVals = w.addMember(CP_Fieldref, "Color", "$VALUES", "[LColor;");
  uint16_t arrClone = w.addMember(CP_Methodref, "[LColor;", "clone", "()Ljava/lang/Object;");
  uint16_t arrCls = w.addClass("[LColor;");
  uint16_t sRed = w.addString("RED"), sGrn = w.addString("GREEN"), sBlu = w.addString("BLUE");
  {
    ByteBuf c;
    c.put({0x2a, 0x2b, 0x1c});
    c.op2(0xb7, eInit);
    c.u1(0xb1);
    w.addMethod(0x0002, "<init>", "(Ljava/lang/String;I)V", 3, 3, std::move(c.b));
  }
  {
    ByteBuf c;
    c.op2(0xbb, cCls);
    c.u1(0x59);
    c.op2(0x13, sRed);
    c.u1(0x03);
    c.op2(0xb7, cInit);
    c.op2(0xb3, fRed);
    c.op2(0xbb, cCls);
    c.u1(0x59);
    c.op2(0x13, sGrn);
    c.u1(0x04);
    c.op2(0xb7, cInit);
    c.op2(0xb3, fGrn);
    c.op2(0xbb, cCls);
    c.u1(0x59);
    c.op2(0x13, sBlu);
    c.u1(0x05);
    c.op2(0xb7, cInit);
    c.op2(0xb3, fBlu);
    c.u1(0x06);
    c.op2(0xbd, cCls);
    c.put({0x59, 0x03});
    c.op2(0xb2, fRed);
    c.put({0x53, 0x59, 0x04});
    c.op2(0xb2, fGrn);
    c.put({0x53, 0x59, 0x05});
    c.op2(0xb2, fBlu);
    c.u1(0x53);
    c.op2(0xb3, fVals);
    c.u1(0xb1);
    w.addMethod(0x0008, "<clinit>", "()V", 5, 0, std::move(c.b));
  }
  {
    ByteBuf c;
    c.op2(0xb2, fVals);
    c.op2(0xb6, arrClone);
    c.op2(0xc0, arrCls);
    c.u1(0xb0);
    w.addMethod(0x0009, "values", "()[LColor;", 2, 0, std::move(c.b));
  }
  return w.finish();
}

static std::vector<uint8_t> buildBenchClass() {
  ClassWriter w("Bench");
  uint16_t cv42 = w.addInt(42);
  w.addField(0x0019, "CONST_VAL", "I", cv42);
  w.addField(0x0009, "INIT_VAL", "I");
  uint16_t fConst = w.addMember(CP_Fieldref, "Bench", "CONST_VAL", "I");
  uint16_t fInit = w.addMember(CP_Fieldref, "Bench", "INIT_VAL", "I");

  uint16_t fibRef = w.addMember(CP_Methodref, "Bench", "fib", "(I)I");
  uint16_t ptCls = w.addClass("Point");
  uint16_t ptInit = w.addMember(CP_Methodref, "Point", "<init>", "(II)V");
  uint16_t ptStep = w.addMember(CP_Methodref, "Point", "step", "(I)V");
  uint16_t ptX = w.addMember(CP_Fieldref, "Point", "x", "I"), ptY = w.addMember(CP_Fieldref, "Point", "y", "I");
  uint16_t halfConst = w.addDouble(0.5);

  uint16_t shapeCls = w.addClass("Shape");
  uint16_t shA = w.addClass("ShapeA"), shB = w.addClass("ShapeB"), shC = w.addClass("ShapeC");
  uint16_t shAInit = w.addMember(CP_Methodref, "ShapeA", "<init>", "(I)V");
  uint16_t shBInit = w.addMember(CP_Methodref, "ShapeB", "<init>", "(I)V");
  uint16_t shCInit = w.addMember(CP_Methodref, "ShapeC", "<init>", "(I)V");
  uint16_t shEval = w.addMember(CP_Methodref, "Shape", "eval", "(I)I");

  uint16_t sbCls = w.addClass("java/lang/StringBuilder");
  uint16_t sbInit = w.addMember(CP_Methodref, "java/lang/StringBuilder", "<init>", "()V");
  uint16_t sbAppS = w.addMember(CP_Methodref, "java/lang/StringBuilder", "append", "(Ljava/lang/String;)Ljava/lang/StringBuilder;");
  uint16_t sbAppI = w.addMember(CP_Methodref, "java/lang/StringBuilder", "append", "(I)Ljava/lang/StringBuilder;");
  uint16_t sbToStr = w.addMember(CP_Methodref, "java/lang/StringBuilder", "toString", "()Ljava/lang/String;");
  uint16_t strLen = w.addMember(CP_Methodref, "java/lang/String", "length", "()I");
  uint16_t strEq = w.addMember(CP_Methodref, "java/lang/String", "equals", "(Ljava/lang/Object;)Z");
  uint16_t strHello = w.addString("val=");
  uint16_t strExpect = w.addString("val=123");
  uint16_t strNum = w.addString("456");
  uint16_t parseIntRef = w.addMember(CP_Methodref, "java/lang/Integer", "parseInt", "(Ljava/lang/String;)I");
  uint16_t sqrtRef = w.addMember(CP_Methodref, "java/lang/Math", "sqrt", "(D)D");
  uint16_t floorRef = w.addMember(CP_Methodref, "java/lang/Math", "floor", "(D)D");
  uint16_t ceilRef = w.addMember(CP_Methodref, "java/lang/Math", "ceil", "(D)D");
  uint16_t absIRef = w.addMember(CP_Methodref, "java/lang/Math", "abs", "(I)I");
  uint16_t minIRef = w.addMember(CP_Methodref, "java/lang/Math", "min", "(II)I");
  uint16_t maxIRef = w.addMember(CP_Methodref, "java/lang/Math", "max", "(II)I");
  uint16_t maxDRef = w.addMember(CP_Methodref, "java/lang/Math", "max", "(DD)D");
  uint16_t matCls = w.addClass("[[I");
  uint16_t fillBRef = w.addMember(CP_Methodref, "java/util/Arrays", "fill", "([ZZ)V");
  uint16_t tnMake = w.addMember(CP_Methodref, "TreeNode", "make", "(II)LTreeNode;");
  uint16_t tnCheck = w.addMember(CP_Methodref, "TreeNode", "check", "()I");
  uint16_t reCls = w.addClass("java/lang/RuntimeException");
  uint16_t aeCls = w.addClass("java/lang/ArithmeticException");
  uint16_t reInit = w.addMember(CP_Methodref, "java/lang/RuntimeException", "<init>", "(Ljava/lang/String;)V");
  uint16_t strBoom = w.addString("boom");
  uint16_t divHelperRef = w.addMember(CP_Methodref, "Bench", "divHelper", "(II)I");

  // Bootstrap method for invokedynamic StringConcatFactory.makeConcatWithConstants
  uint16_t scfRef = w.addMember(CP_Methodref, "java/lang/invoke/StringConcatFactory", "makeConcatWithConstants",
                                "(Ljava/lang/invoke/MethodHandles$Lookup;Ljava/lang/String;Ljava/lang/invoke/MethodType;Ljava/lang/String;[Ljava/lang/Object;)Ljava/lang/invoke/CallSite;");
  uint16_t scfMh = w.addMethodHandle(6, scfRef);
  uint16_t recipeStr = w.addString("x=\x01,y=\x01");
  uint16_t bsmIdx = w.addBootstrapMethod(scfMh, {recipeStr});
  uint16_t indyConcat = w.addInvokeDynamic(bsmIdx, "makeConcatWithConstants", "(ILjava/lang/String;)Ljava/lang/String;");
  uint16_t strOk = w.addString("ok");
  uint16_t strIndyExpect = w.addString("x=7,y=ok");

  {  // <clinit>: INIT_VAL = CONST_VAL + 58 (= 100)
    ByteBuf c;
    c.op2(0xb2, fConst);
    c.put({0x10, 58, 0x60});
    c.op2(0xb3, fInit);
    c.u1(0xb1);
    w.addMethod(0x0008, "<clinit>", "()V", 2, 0, std::move(c.b));
  }
  {  // (a) fib(int n)
    ByteBuf c;
    c.put({0x1a, 0x05});
    size_t br = c.br(0xa2);
    c.put({0x1a, 0xac});
    c.patchBr(br, c.b.size());
    c.put({0x1a, 0x04, 0x64});
    c.op2(0xb8, fibRef);
    c.put({0x1a, 0x05, 0x64});
    c.op2(0xb8, fibRef);
    c.put({0x60, 0xac});
    w.addMethod(0x0009, "fib", "(I)I", 4, 1, std::move(c.b));
  }
  {  // (b) sieve(int n)
    ByteBuf c;
    c.put({0x1a, 0x04, 0x60, 0xbc, 8, 0x4c, 0x05, 0x3d});
    size_t l1 = c.b.size();
    c.put({0x1c, 0x1c, 0x68, 0x1a});
    size_t br1 = c.br(0xa3);
    c.put({0x2b, 0x1c, 0x33});
    size_t brS = c.br(0x9a);
    c.put({0x1c, 0x1c, 0x68, 0x3e});
    size_t l2 = c.b.size();
    c.put({0x1d, 0x1a});
    size_t br2 = c.br(0xa3);
    c.put({0x2b, 0x1d, 0x04, 0x54, 0x1d, 0x1c, 0x60, 0x3e});
    c.patchBr(c.br(0xa7), l2);
    c.patchBr(br2, c.b.size());
    c.patchBr(brS, c.b.size());
    c.put({0x84, 2, 1});
    c.patchBr(c.br(0xa7), l1);
    c.patchBr(br1, c.b.size());
    c.put({0x03, 0x36, 4, 0x05, 0x3d});
    size_t l3 = c.b.size();
    c.put({0x1c, 0x1a});
    size_t br3 = c.br(0xa3);
    c.put({0x2b, 0x1c, 0x33});
    size_t brC = c.br(0x9a);
    c.put({0x84, 4, 1});
    c.patchBr(brC, c.b.size());
    c.put({0x84, 2, 1});
    c.patchBr(c.br(0xa7), l3);
    c.patchBr(br3, c.b.size());
    c.put({0x15, 4, 0xac});
    w.addMethod(0x0009, "sieve", "(I)I", 4, 5, std::move(c.b));
  }
  {  // (c) dot(double[] a, double[] b, int n)
    ByteBuf c;
    c.put({0x0e, 0x4a, 0x03, 0x36, 5});
    size_t lp = c.b.size();
    c.put({0x15, 5, 0x1c});
    size_t br = c.br(0xa2);
    c.put({0x29, 0x2a, 0x15, 5, 0x31, 0x2b, 0x15, 5, 0x31, 0x6b, 0x63, 0x4a, 0x84, 5, 1});
    c.patchBr(c.br(0xa7), lp);
    c.patchBr(br, c.b.size());
    c.put({0x29, 0xaf});
    w.addMethod(0x0009, "dot", "([D[DI)D", 6, 6, std::move(c.b));
  }
  {  // (d) walk(int n)
    ByteBuf c;
    c.op2(0xbb, ptCls);
    c.put({0x59, 0x04, 0x05});
    c.op2(0xb7, ptInit);
    c.put({0x4c, 0x03, 0x3d});
    size_t lp = c.b.size();
    c.put({0x1c, 0x1a});
    size_t br = c.br(0xa2);
    c.put({0x2b, 0x1c});
    c.op2(0xb6, ptStep);
    c.put({0x84, 2, 1});
    c.patchBr(c.br(0xa7), lp);
    c.patchBr(br, c.b.size());
    c.u1(0x2b);
    c.op2(0xb4, ptX);
    c.put({0x10, 31, 0x68, 0x2b});
    c.op2(0xb4, ptY);
    c.put({0x60, 0xac});
    w.addMethod(0x0009, "walk", "(I)I", 4, 3, std::move(c.b));
  }
  {  // (e) arithTest(int x)
    ByteBuf c;
    c.put({0x1a, 0x85, 0x1a, 0x85, 0x69, 0x0a, 0x61, 0x8a});
    c.op2(0x14, halfConst);
    c.put({0x6b, 0x8e, 0x1a, 0x05, 0x7c, 0x82, 0x10, 7, 0x70, 0xac});
    w.addMethod(0x0009, "arithTest", "(I)I", 6, 1, std::move(c.b));
  }
  {  // (f) polyTest(int n): Shape[] anewarray + 3 subclasses invokevirtual PIC + instanceof + checkcast
    ByteBuf c;
    c.u1(0x06);
    c.op2(0xbd, shapeCls);
    c.u1(0x4c);  // loc1 = new Shape[3]
    c.put({0x2b, 0x03});
    c.op2(0xbb, shA);
    c.put({0x59, 0x05});
    c.op2(0xb7, shAInit);
    c.u1(0x53);  // arr[0] = new ShapeA(2)
    c.put({0x2b, 0x04});
    c.op2(0xbb, shB);
    c.put({0x59, 0x06});
    c.op2(0xb7, shBInit);
    c.u1(0x53);  // arr[1] = new ShapeB(3)
    c.put({0x2b, 0x05});
    c.op2(0xbb, shC);
    c.put({0x59, 0x07});
    c.op2(0xb7, shCInit);
    c.u1(0x53);  // arr[2] = new ShapeC(4)
    // Verify instanceof & checkcast: (arr[0] instanceof ShapeA) + (arr[1] instanceof ShapeA) + ((ShapeB)arr[1]).eval(1)
    c.put({0x2b, 0x03, 0x32});
    c.op2(0xc1, shA);  // 1
    c.put({0x2b, 0x04, 0x32});
    c.op2(0xc1, shA);  // 0
    c.u1(0x60);
    c.put({0x2b, 0x04, 0x32});
    c.op2(0xc0, shB);
    c.u1(0x04);
    c.op2(0xb6, shEval);
    c.put({0x60, 0x3d});  // loc2 = sum
    c.put({0x03, 0x3e});  // loc3 = i = 0
    size_t lp = c.b.size();
    c.put({0x1d, 0x1a});
    size_t br = c.br(0xa2);
    c.put({0x1c, 0x2b, 0x1d, 0x06, 0x70, 0x32, 0x1d});
    c.op2(0xb6, shEval);
    c.put({0x60, 0x3d, 0x84, 3, 1});
    c.patchBr(c.br(0xa7), lp);
    c.patchBr(br, c.b.size());
    c.put({0x1c, 0xac});
    w.addMethod(0x0009, "polyTest", "(I)I", 6, 4, std::move(c.b));
  }
  {  // (g) featureTest(): clinit + StringBuilder + invokedynamic + Math + Arrays.fill + Integer.parseInt
    ByteBuf c;
    c.op2(0xb2, fInit);  // 100
    // StringBuilder: "val=" + 123 equals "val=123" -> +1, length -> +7
    c.op2(0xbb, sbCls);
    c.u1(0x59);
    c.op2(0xb7, sbInit);
    c.op2(0x13, strHello);
    c.op2(0xb6, sbAppS);
    c.put({0x10, 123});
    c.op2(0xb6, sbAppI);
    c.op2(0xb6, sbToStr);
    c.u1(0x59);
    c.op2(0x13, strExpect);
    c.op2(0xb6, strEq);
    c.put({0x5f});
    c.op2(0xb6, strLen);
    c.put({0x60, 0x60});  // + 8
    // invokedynamic: "x=" + 7 + ",y=" + "ok" equals "x=7,y=ok" -> +1
    c.put({0x10, 7});
    c.op2(0x13, strOk);
    c.op2(0xba, indyConcat);
    c.u1(0);
    c.u1(0);
    c.op2(0x13, strIndyExpect);
    c.op2(0xb6, strEq);
    c.u1(0x60);  // + 1
    // Integer.parseInt("456") -> +456
    c.op2(0x13, strNum);
    c.op2(0xb8, parseIntRef);
    c.u1(0x60);
    // Math: (int)(floor(sqrt(81.0)) + ceil(2.1) + max(3.5, 5.5)) + abs(-11) = 9 + 3 + 5 + 11 = 28
    c.put({0x10, 81, 0x87});
    c.op2(0xb8, sqrtRef);
    c.op2(0xb8, floorRef);
    c.u1(0x8e);
    c.u1(0x60);
    c.op2(0x14, w.addDouble(2.1));
    c.op2(0xb8, ceilRef);
    c.u1(0x8e);
    c.u1(0x60);
    c.op2(0x14, w.addDouble(3.5));
    c.op2(0x14, w.addDouble(5.5));
    c.op2(0xb8, maxDRef);
    c.u1(0x8e);
    c.u1(0x60);
    c.put({0x10, (uint8_t)-11});
    c.op2(0xb8, absIRef);
    c.u1(0x60);
    // Arrays.fill(boolean[10], true) -> arr[9] == 1 -> +1
    c.put({0x10, 10, 0xbc, 4, 0x59, 0x04});
    c.op2(0xb8, fillBRef);
    c.put({0x10, 9, 0x33, 0x60});
    // Math.min(8, 3) + Math.max(4, 9) = 3 + 9 = 12
    c.put({0x10, 8, 0x06});
    c.op2(0xb8, minIRef);
    c.u1(0x60);
    c.put({0x07, 0x10, 9});
    c.op2(0xb8, maxIRef);
    c.u1(0x60);
    // multianewarray int[2][3]: m[1][2] = 5 -> +5
    c.put({0x05, 0x06, 0xc5});
    c.u2(matCls);
    c.put({2, 0x59, 0x04, 0x32, 0x05, 0x08, 0x4f, 0x04, 0x32, 0x05, 0x2e, 0x60, 0xac});
    w.addMethod(0x0009, "featureTest", "()I", 8, 1, std::move(c.b));
  }
  {  // (h) divHelper(int a, int b) -> JITted callee that throws ArithmeticException on b==0
    ByteBuf c;
    c.put({0x1a, 0x1b, 0x6c, 0xac});
    w.addMethod(0x0009, "divHelper", "(II)I", 2, 2, std::move(c.b));
  }
  {  // (i) tryCatchTest(): catches ArithmeticException thrown from JITted divHelper + explicit athrow RuntimeException
    ByteBuf c;
    c.put({0x03, 0x3b});  // loc0 = acc = 0
    // try { divHelper(10, 0); } catch (ArithmeticException e) { acc += 17; }
    uint16_t t1Start = (uint16_t)c.b.size();
    c.put({0x10, 10, 0x03});
    c.op2(0xb8, divHelperRef);
    c.u1(0x57);
    uint16_t t1End = (uint16_t)c.b.size();
    size_t skip1 = c.br(0xa7);
    uint16_t h1Pc = (uint16_t)c.b.size();
    c.put({0x57, 0x84, 0, 17});
    c.patchBr(skip1, c.b.size());
    // try { throw new RuntimeException("boom"); } catch (RuntimeException e) { acc += 25; }
    uint16_t t2Start = (uint16_t)c.b.size();
    c.op2(0xbb, reCls);
    c.u1(0x59);
    c.op2(0x13, strBoom);
    c.op2(0xb7, reInit);
    c.u1(0xbf);
    uint16_t t2End = (uint16_t)c.b.size();
    uint16_t h2Pc = (uint16_t)c.b.size();
    c.put({0x57, 0x84, 0, 25, 0x1a, 0xac});
    w.addMethod(0x0009, "tryCatchTest", "()I", 4, 1, std::move(c.b),
                {{t1Start, t1End, h1Pc, aeCls}, {t2Start, t2End, h2Pc, reCls}});
  }
  {  // (j) gcStress(int iters): allocates many depth-10 TreeNodes across GC cycles and returns sum of checks
    ByteBuf c;
    c.put({0x03, 0x3c, 0x03, 0x3d});  // loc1=sum=0, loc2=i=0
    size_t lp = c.b.size();
    c.put({0x1c, 0x1a});
    size_t br = c.br(0xa2);
    c.put({0x1b, 0x1c, 0x10, 10});
    c.op2(0xb8, tnMake);
    c.op2(0xb6, tnCheck);
    c.put({0x60, 0x3c, 0x84, 2, 1});
    c.patchBr(c.br(0xa7), lp);
    c.patchBr(br, c.b.size());
    c.put({0x1b, 0xac});
    w.addMethod(0x0009, "gcStress", "(I)I", 4, 3, std::move(c.b));
  }
  {  // (k) lambdaBody(int cap, int x) { return cap * x + 1; }
    ByteBuf c;
    c.put({0x1a, 0x1b, 0x68, 0x04, 0x60, 0xac});
    w.addMethod(0x000a, "lambdaBody", "(II)I", 2, 2, std::move(c.b));
  }
  {  // (l) round2Test(): LambdaMetafactory + ArrayList + Iterator + HashMap + HashSet + Arrays.sort + Enum + String + Random
    uint16_t lmfRef = w.addMember(CP_Methodref, "java/lang/invoke/LambdaMetafactory", "metafactory",
                                  "(Ljava/lang/invoke/MethodHandles$Lookup;Ljava/lang/String;Ljava/lang/invoke/MethodType;Ljava/lang/invoke/MethodType;Ljava/lang/invoke/MethodHandle;Ljava/lang/invoke/MethodType;)Ljava/lang/invoke/CallSite;");
    uint16_t lmfMh = w.addMethodHandle(6, lmfRef);
    uint16_t lamTargetRef = w.addMember(CP_Methodref, "Bench", "lambdaBody", "(II)I");
    uint16_t lamTargetMh = w.addMethodHandle(6, lamTargetRef);
    uint16_t samMt = w.addMethodType("(I)I");
    uint16_t lmfBsm = w.addBootstrapMethod(lmfMh, {samMt, lamTargetMh, samMt});
    uint16_t indyLam = w.addInvokeDynamic(lmfBsm, "applyAsInt", "(I)Ljava/util/function/IntUnaryOperator;");
    uint16_t applyRef = w.addMember(CP_InterfaceMethodref, "java/util/function/IntUnaryOperator", "applyAsInt", "(I)I");

    uint16_t alCls = w.addClass("java/util/ArrayList");
    uint16_t alInit = w.addMember(CP_Methodref, "java/util/ArrayList", "<init>", "()V");
    uint16_t alAdd = w.addMember(CP_Methodref, "java/util/ArrayList", "add", "(Ljava/lang/Object;)Z");
    uint16_t alItr = w.addMember(CP_Methodref, "java/util/ArrayList", "iterator", "()Ljava/util/Iterator;");
    uint16_t itrHas = w.addMember(CP_InterfaceMethodref, "java/util/Iterator", "hasNext", "()Z");
    uint16_t itrNext = w.addMember(CP_InterfaceMethodref, "java/util/Iterator", "next", "()Ljava/lang/Object;");
    uint16_t intCls = w.addClass("java/lang/Integer");
    uint16_t intBox = w.addMember(CP_Methodref, "java/lang/Integer", "valueOf", "(I)Ljava/lang/Integer;");
    uint16_t intUnbox = w.addMember(CP_Methodref, "java/lang/Integer", "intValue", "()I");

    uint16_t hmCls = w.addClass("java/util/HashMap");
    uint16_t hmInit = w.addMember(CP_Methodref, "java/util/HashMap", "<init>", "()V");
    uint16_t hmPut = w.addMember(CP_Methodref, "java/util/HashMap", "put", "(Ljava/lang/Object;Ljava/lang/Object;)Ljava/lang/Object;");
    uint16_t hmGet = w.addMember(CP_Methodref, "java/util/HashMap", "get", "(Ljava/lang/Object;)Ljava/lang/Object;");
    uint16_t hsCls = w.addClass("java/util/HashSet");
    uint16_t hsInit = w.addMember(CP_Methodref, "java/util/HashSet", "<init>", "()V");
    uint16_t hsAdd = w.addMember(CP_Methodref, "java/util/HashSet", "add", "(Ljava/lang/Object;)Z");
    uint16_t hsSize = w.addMember(CP_Methodref, "java/util/HashSet", "size", "()I");
    uint16_t sortI = w.addMember(CP_Methodref, "java/util/Arrays", "sort", "([I)V");
    uint16_t colVals = w.addMember(CP_Methodref, "Color", "values", "()[LColor;");
    uint16_t enumOrd = w.addMember(CP_Methodref, "java/lang/Enum", "ordinal", "()I");
    uint16_t sKey = w.addString("k1");
    uint16_t sDirty = w.addString("  hi,rivr  ");
    uint16_t sComma = w.addString(",");
    uint16_t sTrim = w.addMember(CP_Methodref, "java/lang/String", "trim", "()Ljava/lang/String;");
    uint16_t sSplit = w.addMember(CP_Methodref, "java/lang/String", "split", "(Ljava/lang/String;)[Ljava/lang/String;");

    ByteBuf c;
    // loc0 = acc = 0
    c.put({0x03, 0x3b});
    // 1. Capturing lambda: fn = x -> 3 * x + 1; acc += fn.applyAsInt(10) (= 31)
    c.u1(0x06);
    c.op2(0xba, indyLam);
    c.put({0, 0, 0x10, 10});
    c.op2(0xb9, applyRef);
    c.put({2, 0, 0x1a, 0x60, 0x3b});
    // 2. ArrayList + Iterator: [10, 20] -> sum = 30
    c.op2(0xbb, alCls);
    c.u1(0x59);
    c.op2(0xb7, alInit);
    c.u1(0x4c);  // loc1 = list
    c.put({0x2b, 0x10, 10});
    c.op2(0xb8, intBox);
    c.op2(0xb6, alAdd);
    c.put({0x57, 0x2b, 0x10, 20});
    c.op2(0xb8, intBox);
    c.op2(0xb6, alAdd);
    c.put({0x57, 0x2b});
    c.op2(0xb6, alItr);
    c.u1(0x4d);  // loc2 = itr
    size_t lp = c.b.size();
    c.u1(0x2c);
    c.op2(0xb9, itrHas);
    c.put({1, 0});
    size_t brEnd = c.br(0x99);
    c.put({0x1a, 0x2c});
    c.op2(0xb9, itrNext);
    c.put({1, 0});
    c.op2(0xc0, intCls);
    c.op2(0xb6, intUnbox);
    c.put({0x60, 0x3b});
    c.patchBr(c.br(0xa7), lp);
    c.patchBr(brEnd, c.b.size());
    // 3. HashMap: put("k1", 40) -> get("k1") = 40
    c.op2(0xbb, hmCls);
    c.u1(0x59);
    c.op2(0xb7, hmInit);
    c.u1(0x4e);  // loc3 = map
    c.u1(0x2d);
    c.op2(0x13, sKey);
    c.put({0x10, 40});
    c.op2(0xb8, intBox);
    c.op2(0xb6, hmPut);
    c.put({0x57, 0x1a, 0x2d});
    c.op2(0x13, sKey);
    c.op2(0xb6, hmGet);
    c.op2(0xc0, intCls);
    c.op2(0xb6, intUnbox);
    c.put({0x60, 0x3b});
    // 4. HashSet: add(1), add(1), add(2) -> size = 2
    c.op2(0xbb, hsCls);
    c.u1(0x59);
    c.op2(0xb7, hsInit);
    c.put({0x59, 0x04});
    c.op2(0xb8, intBox);
    c.op2(0xb6, hsAdd);
    c.put({0x57, 0x59, 0x04});
    c.op2(0xb8, intBox);
    c.op2(0xb6, hsAdd);
    c.put({0x57, 0x59, 0x05});
    c.op2(0xb8, intBox);
    c.op2(0xb6, hsAdd);
    c.u1(0x57);
    c.op2(0xb6, hsSize);
    c.put({0x1a, 0x60, 0x3b});
    // 5. Arrays.sort([9, 2, 5]) -> a[0] = 2
    c.put({0x06, 0xbc, 10, 0x59, 0x03, 0x10, 9, 0x4f, 0x59, 0x04, 0x05, 0x4f, 0x59, 0x05, 0x08, 0x4f, 0x59});
    c.op2(0xb8, sortI);
    c.put({0x03, 0x2e, 0x1a, 0x60, 0x3b});
    // 6. Enum Color.values()[2].ordinal() = 2
    c.op2(0xb8, colVals);
    c.put({0x05, 0x32});
    c.op2(0xb6, enumOrd);
    c.put({0x1a, 0x60, 0x3b});
    // 7. String trim + split: "  hi,rivr  ".trim().split(",")[1].length() = 4
    c.op2(0x13, sDirty);
    c.op2(0xb6, sTrim);
    c.op2(0x13, sComma);
    c.op2(0xb6, sSplit);
    c.put({0x04, 0x32});
    c.op2(0xb6, strLen);
    c.put({0x1a, 0x60, 0xac});
    // Total = 31 + 30 + 40 + 2 + 2 + 2 + 4 = 111
    w.addMethod(0x0009, "round2Test", "()I", 8, 5, std::move(c.b));
  }
  return w.finish();
}

static double nowMs() {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static void initRuntimeStreams(JvmRuntime& rt) {
  gRt = &rt;
  gSystemOut = jvmNewObjRaw(rt.clsPrintStream);
  gSystemErr = jvmNewObjRaw(rt.clsPrintStream);
}

static int runSelfTest(bool bench, bool verifyIr, bool dumpIr) {
  JvmRuntime rt;
  initRuntimeStreams(rt);
  auto ptB = buildPointClass();
  auto shBaseB = buildShapeBase();
  auto shAB = buildShapeSub("ShapeA", 3, 1);
  auto shBB = buildShapeSub("ShapeB", 5, 2);
  auto shCB = buildShapeSub("ShapeC", 7, 3);
  auto tnB = buildTreeNodeClass();
  auto colB = buildColorEnumClass();
  auto benchB = buildBenchClass();
  if (!rt.loadBytes(ptB.data(), ptB.size()) || !rt.loadBytes(shBaseB.data(), shBaseB.size()) ||
      !rt.loadBytes(shAB.data(), shAB.size()) || !rt.loadBytes(shBB.data(), shBB.size()) ||
      !rt.loadBytes(shCB.data(), shCB.size()) || !rt.loadBytes(tnB.data(), tnB.size()) ||
      !rt.loadBytes(colB.data(), colB.size()) || !rt.loadBytes(benchB.data(), benchB.size()))
    return fprintf(stderr, "jvm: failed to parse generated .class images\n"), 1;

  JClass* bc = rt.findClass("Bench");
  JMethod *mFib = rt.findMethod(bc, "fib", "(I)I"),
          *mSieve = rt.findMethod(bc, "sieve", "(I)I"),
          *mDot = rt.findMethod(bc, "dot", "([D[DI)D"),
          *mWalk = rt.findMethod(bc, "walk", "(I)I"),
          *mArith = rt.findMethod(bc, "arithTest", "(I)I"),
          *mPoly = rt.findMethod(bc, "polyTest", "(I)I"),
          *mFeat = rt.findMethod(bc, "featureTest", "()I"),
          *mTry = rt.findMethod(bc, "tryCatchTest", "()I"),
          *mGc = rt.findMethod(bc, "gcStress", "(I)I"),
          *mR2 = rt.findMethod(bc, "round2Test", "()I");

  double t0 = nowMs();
  JvmJit jit;
  if (!jit.compile(rt, verifyIr, dumpIr))
    return 1;
  double compileMs = nowMs() - t0;

  auto jitArith = (intptr_t (*)(intptr_t))mArith->jitFn;
  for (int x : {-1000, -7, 0, 13, 12345}) {
    int32_t iv = interpret(rt, *bc, *mArith, {JVal::ofInt(x)}).i(), jv = (int32_t)jitArith(x);
    if (iv != jv)
      return fprintf(stderr, "FAIL arithTest(%d): interp=%d jit=%d\n", x, iv, jv), 1;
  }

  // Test featureTest (<clinit>, ConstantValue, StringBuilder, invokedynamic, Math, Arrays.fill, Integer.parseInt)
  {
    int32_t iv = interpret(rt, *bc, *mFeat, {}).i();
    int32_t jv = (int32_t)((intptr_t (*)())mFeat->jitFn)();
    // 100 + 8 + 1 + 456 + (9 + 3 + 5 + 11) + 1 + 12 + 5 = 611
    if (iv != 611 || jv != 611)
      return fprintf(stderr, "FAIL featureTest: interp=%d jit=%d expected=611\n", iv, jv), 1;
  }

  // Test round2Test (LambdaMetafactory, ArrayList/Iterator, HashMap, HashSet, Arrays.sort, Enum, String)
  {
    bool savedJit = rt.jitEnabled;
    rt.jitEnabled = false;
    int32_t iv = interpret(rt, *bc, *mR2, {}).i();
    rt.jitEnabled = savedJit;
    int32_t jv = (int32_t)((intptr_t (*)())mR2->jitFn)();
    if (iv != 111 || jv != 111)
      return fprintf(stderr, "FAIL round2Test: interp=%d jit=%d expected=111\n", iv, jv), 1;
  }

  // Test try/catch + athrow + catching ArithmeticException thrown from JITted callee
  {
    int32_t v = interpret(rt, *bc, *mTry, {}).i();
    if (v != 42)
      return fprintf(stderr, "FAIL tryCatchTest: got=%d expected=42\n", v), 1;
  }

  // Test System.out.printf formatting helper directly
  {
    JHeader* fmt = jvmNewString("val=%8d %.3f %s%n", 17);
    JHeader* arr = (JHeader*)jvmNewRefArray(rt.resolveArrayClass("[Ljava/lang/Object;"), 3);
    JHeader** el = (JHeader**)(arr + 1);
    el[0] = (JHeader*)jvmBoxInt(42);
    el[1] = (JHeader*)jvmBoxDouble(3.14159);
    el[2] = jvmNewString("ok", 2);
    std::string out = javaFormat(jstrData(fmt), (size_t)fmt->len, arr);
    if (out != "val=      42 3.142 ok\n")
      return fprintf(stderr, "FAIL javaFormat: got='%s'\n", out.c_str()), 1;
  }

  const int dotN = 65536;
  void *arrA = jvmNewArray(7, dotN), *arrB = jvmNewArray(7, dotN);
  double *da = (double*)((JHeader*)arrA + 1), *db = (double*)((JHeader*)arrB + 1);
  for (int i = 0; i < dotN; i++) {
    da[i] = (double)((i & 7) - 3) * 0.25;
    db[i] = (double)(((i * 3) & 7) - 2) * 0.5;
  }

  printf("rivr JVM (.class loader + interpreter + GC + RIR JIT; compile=%.2f ms, verify-ir=%s)\n", compileMs, verifyIr ? "on" : "off");
  printf("%-24s %14s %11s %11s %10s\n", "Benchmark", "Result", "Interp(ms)", "JIT(ms)", "Speedup");
  printf("--------------------------------------------------------------------------\n");

  auto runI = [&](const char* label, JMethod* m, int n, int reps, int32_t expect) -> bool {
    bool savedJit = rt.jitEnabled;
    rt.jitEnabled = false;
    double ti0 = nowMs();
    int32_t iv = interpret(rt, *bc, *m, {JVal::ofInt(n)}).i();
    double ti = nowMs() - ti0;
    rt.jitEnabled = savedJit;
    auto fn = (intptr_t (*)(intptr_t))m->jitFn;
    int32_t jv = 0;
    double tj0 = nowMs();
    for (int r = 0; r < reps; r++)
      jv = (int32_t)fn(n);
    double tj = (nowMs() - tj0) / reps;
    if (iv != jv || (expect >= 0 && iv != expect))
      return fprintf(stderr, "FAIL %s: interp=%d jit=%d\n", label, iv, jv), false;
    printf("%-24s %14d %11.3f %11.3f %9.1fx\n", label, jv, ti, tj, ti / (tj > 1e-6 ? tj : 1e-6));
    return true;
  };
  if (!runI("fib(30)", mFib, 30, bench ? 20 : 1, 832040))
    return 1;
  if (!runI("sieve(100000)", mSieve, 100000, bench ? 50 : 1, 9592))
    return 1;
  {
    bool savedJit = rt.jitEnabled;
    rt.jitEnabled = false;
    double ti0 = nowMs();
    double iv = interpret(rt, *bc, *mDot, {JVal::ofRef(arrA), JVal::ofRef(arrB), JVal::ofInt(dotN)}).d();
    double ti = nowMs() - ti0;
    rt.jitEnabled = savedJit;
    auto fn = (double (*)(void*, void*, intptr_t))mDot->jitFn;
    int reps = bench ? 500 : 1;
    double jv = 0, tj0 = nowMs();
    for (int r = 0; r < reps; r++)
      jv = fn(arrA, arrB, dotN);
    double tj = (nowMs() - tj0) / reps;
    if (iv != jv)
      return fprintf(stderr, "FAIL dot(65536): interp=%.17g jit=%.17g\n", iv, jv), 1;
    printf("%-24s %14.3f %11.3f %11.3f %9.1fx\n", "dot(double[65536])", jv, ti, tj, ti / (tj > 1e-6 ? tj : 1e-6));
  }
  if (!runI("Point.walk(200000)", mWalk, 200000, bench ? 50 : 1, -1))
    return 1;
  if (!runI("Shape.poly(200000)", mPoly, 200000, bench ? 50 : 1, -1))
    return 1;
  if (!runI(bench ? "TreeNode.gc(800)" : "TreeNode.gc(400)", mGc, bench ? 800 : 400, 1, -1))
    return 1;

  printf("ALL TESTS PASSED (interpreter == RIR JIT; gcRuns=%zu, slabs=%zu)\n", gHeap.gcRuns, gHeap.slabs.size());
  gHeap.freeAll();
  return 0;
}

static int runClassTarget(const std::string& target, const std::vector<std::string>& classPaths,
                          const char* methodName, const std::vector<std::string>& cliArgs,
                          bool useJit, bool verifyIr, bool dumpIr) {
  JvmRuntime rt;
  initRuntimeStreams(rt);
  for (const std::string& cp : classPaths)
    rt.addClassPath(cp);

  JClass* cls = nullptr;
  if (target.size() > 6 && target.substr(target.size() - 6) == ".class") {
    size_t slash = target.find_last_of('/');
    rt.addClassPath(slash == std::string::npos ? "." : target.substr(0, slash));
    cls = rt.loadFile(target.c_str());
  } else {
    if (rt.classPaths.empty())
      rt.addClassPath(".");
    std::string norm = target;
    for (char& ch : norm)
      if (ch == '.')
        ch = '/';
    cls = rt.resolveClass(norm);
  }
  if (!cls)
    return fprintf(stderr, "jvm: failed to load %s\n", target.c_str()), 1;

  rt.loadTransitive();

  JMethod* m = nullptr;
  bool isMainEntry = false;
  if (methodName)
    m = rt.findMethod(cls, methodName, "");
  else {
    m = rt.findMethod(cls, "main", "([Ljava/lang/String;)V");
    if (m)
      isMainEntry = true;
    else if (!cliArgs.empty())
      m = rt.findMethod(cls, cliArgs[0], "");
  }
  if (!m) {
    for (auto& cand : cls->methods)
      if (cand.isStatic && !cand.code.empty() && cand.name != "<clinit>") {
        m = &cand;
        break;
      }
  }
  if (!m)
    return fprintf(stderr, "jvm: method not found in %s\n", target.c_str()), 1;

  JvmJit jit;
  if (useJit && !jit.compile(rt, verifyIr, dumpIr))
    return 1;

  jvmEnsureClinit(rt, cls);

  std::vector<JVal> args;
  if (isMainEntry) {
    JClass* strArrCls = rt.resolveArrayClass("[Ljava/lang/String;");
    JHeader* arr = (JHeader*)jvmNewRefArray(strArrCls, (int32_t)cliArgs.size());
    JHeader** elems = (JHeader**)(arr + 1);
    for (size_t i = 0; i < cliArgs.size(); i++)
      elems[i] = jvmNewString(cliArgs[i].data(), cliArgs[i].size());
    args.push_back(JVal::ofRef(arr));
  } else {
    size_t argOff = (!methodName && !cliArgs.empty() && m->name == cliArgs[0]) ? 1 : 0;
    for (size_t i = 0; i < m->params.size(); i++) {
      int32_t v = (argOff + i) < cliArgs.size() ? (int32_t)strtol(cliArgs[argOff + i].c_str(), nullptr, 0) : 0;
      JType t = m->params[i];
      args.push_back(t == JT_INT ? JVal::ofInt(v) : t == JT_LONG ? JVal::ofLong(v)
                                                : t == JT_FLOAT  ? JVal::ofFloat((float)v)
                                                : t == JT_DOUBLE ? JVal::ofDouble((double)v)
                                                                 : JVal::ofRef(nullptr));
    }
  }

  JVal r = invokeMethod(rt, *cls, *m, args);
  if (!isMainEntry) {
    if (m->ret == JT_INT)
      printf("%d\n", r.i());
    else if (m->ret == JT_LONG)
      printf("%lld\n", (long long)r.l());
    else if (m->ret == JT_FLOAT)
      printf("%s\n", javaFloatToString(r.f()).c_str());
    else if (m->ret == JT_DOUBLE)
      printf("%s\n", javaDoubleToString(r.d()).c_str());
  }
  gHeap.freeAll();
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  volatile int stackAnchor = 0;
  gStackBottom = (uintptr_t)&stackAnchor;

  bool useJit = true, bench = false, selfTest = false, verifyIr = false, dumpIr = false;
  std::vector<std::string> classPaths;
  std::string target;
  const char* methodName = nullptr;
  std::vector<std::string> cliArgs;

  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    if (target.empty()) {
      if (a == "--interp")
        useJit = false;
      else if (a == "--jit")
        useJit = true;
      else if (a == "--test")
        selfTest = true;
      else if (a == "--bench")
        bench = selfTest = true;
      else if (a == "--verify-ir")
        verifyIr = true;
      else if (a == "--dump-ir")
        dumpIr = true;
      else if ((a == "-cp" || a == "-classpath") && i + 1 < argc)
        classPaths.push_back(argv[++i]);
      else if (a == "--method" && i + 1 < argc)
        methodName = argv[++i];
      else
        target = a;
    } else
      cliArgs.push_back(a);
  }
  if (target.empty() || selfTest)
    return runSelfTest(bench, verifyIr || !bench, dumpIr);
  return runClassTarget(target, classPaths, methodName, cliArgs, useJit, verifyIr, dumpIr);
}
